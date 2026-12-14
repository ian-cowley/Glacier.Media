namespace Glacier.Media.Audio;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Mel frequency scale formulation used by <see cref="MelSpectrogram"/>.
/// </summary>
public enum MelScale
{
    /// <summary>
    /// Slaney piecewise linear-logarithmic mel scale (linear below 1000 Hz, log above 1000 Hz; matches OpenAI Whisper and librosa default).
    /// </summary>
    Slaney,

    /// <summary>
    /// Classic HTK logarithmic mel scale (<c>2595 * log10(1 + f / 700)</c>).
    /// </summary>
    Htk
}

/// <summary>
/// High-performance SIMD Log-Mel Spectrogram DSP processor for speech recognition (Whisper / SenseVoice / Gemma4).
/// Supports Whisper-exact <c>N_FFT = 400</c> with 200-sample reflect padding, Slaney mel scale + area normalization,
/// and <c>1e-10</c> dynamic-range floor, as well as fast half-size Real-FFT for power-of-2 transforms.
/// </summary>
public sealed unsafe class MelSpectrogram : IDisposable
{
    public const int DefaultSampleRate = 16000;
    public const int DefaultNfft = 512;
    public const int DefaultHopLength = 160;   // 10ms at 16kHz
    public const int DefaultWinLength = 400;   // 25ms at 16kHz
    public const int DefaultNMels = 80;        // 80 for Whisper base/small/medium, 128 for large-v3 / turbo

    public const int WhisperNfft = 400;
    public const int WhisperHopLength = 160;
    public const int WhisperWinLength = 400;
    public const float WhisperLogFloor = 1e-10f;

    public int SampleRate { get; }
    public int NFft { get; }
    public int HopLength { get; }
    public int WinLength { get; }
    public int NMels { get; }
    public int FftBins => NFft / 2 + 1;
    public MelScale Scale { get; }
    public bool CenterPad { get; }
    public bool DropLastFrame { get; }
    public float FMin { get; }
    public float FMax { get; }
    public float LogFloor { get; }

    private readonly StftProcessor _stft;
    private readonly float[] _melFilters; // [NMels, FftBins] flattened
    private readonly int[] _melStart;
    private readonly int[] _melEnd;
    private bool _disposed;

    public MelSpectrogram(
        int sampleRate = DefaultSampleRate,
        int nMels = DefaultNMels,
        int nFft = DefaultNfft,
        int hopLength = DefaultHopLength,
        int winLength = DefaultWinLength,
        MelScale scale = MelScale.Slaney,
        bool centerPad = false,
        bool dropLastFrame = false,
        float fMin = 0.0f,
        float? fMax = null,
        float logFloor = WhisperLogFloor)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nMels);
        ArgumentOutOfRangeException.ThrowIfLessThan(nFft, 2);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hopLength);
        if (winLength <= 0 || winLength > nFft)
            throw new ArgumentOutOfRangeException(nameof(winLength), $"winLength ({winLength}) must be in [1, {nFft}].");
        ArgumentOutOfRangeException.ThrowIfNegative(fMin);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(logFloor);

        float nyquist = sampleRate * 0.5f;
        float resolvedFMax = fMax ?? nyquist;
        if (resolvedFMax <= fMin || resolvedFMax > nyquist + 1e-3f)
            throw new ArgumentOutOfRangeException(nameof(fMax), $"fMax ({resolvedFMax}) must be in ({fMin}, {nyquist}].");

        SampleRate = sampleRate;
        NMels = nMels;
        NFft = nFft;
        HopLength = hopLength;
        WinLength = winLength;
        Scale = scale;
        CenterPad = centerPad;
        DropLastFrame = dropLastFrame;
        FMin = fMin;
        FMax = resolvedFMax;
        LogFloor = logFloor;

        _stft = new StftProcessor(nFft, hopLength, winLength, centerPad: centerPad, periodicHann: true);
        _melFilters = BuildMelFilterbank(NMels, FftBins, SampleRate, FMin, FMax, Scale);
        _melStart = new int[NMels];
        _melEnd = new int[NMels];
        for (int m = 0; m < NMels; m++)
        {
            int rowBase = m * FftBins;
            int first = 0;
            while (first < FftBins && _melFilters[rowBase + first] == 0.0f) first++;
            int last = FftBins - 1;
            while (last >= first && _melFilters[rowBase + last] == 0.0f) last--;
            _melStart[m] = first;
            _melEnd[m] = last >= first ? last + 1 : first;
        }
    }

    /// <summary>
    /// Creates an OpenAI Whisper-exact log-mel spectrogram extractor:
    /// 16 kHz, <c>N_FFT = 400</c>, <c>hop = 160</c>, <c>win = 400</c> periodic Hann,
    /// 200-sample reflect center padding with final frame dropped (<c>3,000</c> frames for 30 s audio),
    /// Slaney mel scale + Slaney area normalization, and <c>1e-10</c> log10 floor.
    /// </summary>
    public static MelSpectrogram CreateWhisper(int nMels = 80)
    {
        if (nMels != 80 && nMels != 128)
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nMels);

        return new MelSpectrogram(
            sampleRate: DefaultSampleRate,
            nMels: nMels,
            nFft: WhisperNfft,
            hopLength: WhisperHopLength,
            winLength: WhisperWinLength,
            scale: MelScale.Slaney,
            centerPad: true,
            dropLastFrame: true,
            fMin: 0.0f,
            fMax: 8000.0f,
            logFloor: WhisperLogFloor);
    }

    /// <summary>
    /// Returns the exact number of mel frames produced for an audio buffer of <paramref name="audioLength"/> samples.
    /// </summary>
    public int GetFrameCount(int audioLength)
    {
        if (audioLength <= 0) return 0;
        int rawFrames = _stft.GetFrameCount(audioLength);
        return DropLastFrame ? Math.Max(0, rawFrames - 1) : rawFrames;
    }

    /// <summary>
    /// Processes mono audio samples into a normalized log-mel spectrogram tensor <c>[nMels, nFrames]</c>.
    /// Computes frames in a cache-friendly frame-major scratch buffer before blocked transpose to avoid L1 strided thrash.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Process(ReadOnlySpan<float> audio, Span<float> outputMel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int nFrames = GetFrameCount(audio.Length);
        if (nFrames <= 0) return;

        int totalElements = checked(NMels * nFrames);
        if (outputMel.Length < totalElements)
        {
            throw new ArgumentException($"Output buffer length ({outputMel.Length}) is too small for {NMels}x{nFrames} = {totalElements} elements.");
        }

        // Frame-major scratch [nFrames, nMels] eliminates 12KB strided column writes per mel bin during parallel processing
        using var frameMajorBuf = AudioScratchPool.Rent(totalElements);
        Span<float> frameMajor = frameMajorBuf.Span;

        int padLeft = CenterPad ? NFft / 2 : 0;
        int winOffset = CenterPad ? (NFft - WinLength) / 2 : 0;
        int nFft = NFft;
        int hopLen = HopLength;
        int nMels = NMels;
        int fftBins = FftBins;
        float logFloor = LogFloor;
        bool reflectPad = CenterPad;
        int audioLen = audio.Length;

        float maxLogVal = -1e30f;

        fixed (float* pAudio = audio)
        fixed (float* pWindow = _stft.Window)
        fixed (float* pMelFilters = _melFilters)
        fixed (int* pMelStart = _melStart, pMelEnd = _melEnd)
        fixed (float* pFrameMajor = frameMajor)
        fixed (float* pOutMel = outputMel)
        {
            int winLen = WinLength;
            if (nFrames >= 48 && nFft <= 2048)
            {
                int numChunks = Math.Min(Environment.ProcessorCount, Math.Max(1, nFrames / 16));
                int framesPerChunk = (nFrames + numChunks - 1) / numChunks;
                float* pChunkMax = stackalloc float[numChunks];

                float* audioPtr = pAudio;
                float* winPtr = pWindow;
                float* melPtr = pMelFilters;
                int* melStartPtr = pMelStart;
                int* melEndPtr = pMelEnd;
                float* fmPtr = pFrameMajor;

                Parallel.For(0, numChunks, c =>
                {
                    float* timeFrame = stackalloc float[nFft];
                    float* specReal = stackalloc float[fftBins];
                    float* specImag = stackalloc float[fftBins];
                    float* powerSpec = stackalloc float[fftBins];

                    int fStart = c * framesPerChunk;
                    int fEnd = Math.Min(fStart + framesPerChunk, nFrames);
                    float localMax = -1e30f;

                    for (int f = fStart; f < fEnd; f++)
                    {
                        float frameMax = ProcessFrameFrameMajor(
                            audioPtr, audioLen, f * hopLen - padLeft,
                            winPtr, winLen, winOffset, reflectPad,
                            melPtr, melStartPtr, melEndPtr,
                            timeFrame, specReal, specImag, powerSpec,
                            fmPtr + (nint)f * nMels, nFft, nMels, fftBins, logFloor);
                        if (frameMax > localMax) localMax = frameMax;
                    }

                    pChunkMax[c] = localMax;
                });

                for (int c = 0; c < numChunks; c++)
                    if (pChunkMax[c] > maxLogVal) maxLogVal = pChunkMax[c];
            }
            else
            {
                using var timeBuf = AudioScratchPool.Rent(nFft);
                using var realBuf = AudioScratchPool.Rent(fftBins);
                using var imagBuf = AudioScratchPool.Rent(fftBins);
                using var powBuf = AudioScratchPool.Rent(fftBins);

                fixed (float* pTime = timeBuf.RawArray, pReal = realBuf.RawArray, pImag = imagBuf.RawArray, pPow = powBuf.RawArray)
                {
                    for (int f = 0; f < nFrames; f++)
                    {
                        float frameMax = ProcessFrameFrameMajor(
                            pAudio, audioLen, f * hopLen - padLeft,
                            pWindow, winLen, winOffset, reflectPad,
                            pMelFilters, pMelStart, pMelEnd,
                            pTime, pReal, pImag, pPow,
                            pFrameMajor + (nint)f * nMels, nFft, nMels, fftBins, logFloor);
                        if (frameMax > maxLogVal) maxLogVal = frameMax;
                    }
                }
            }

            // Normalize dynamic range in contiguous frame-major order: clamp to [max - 8.0, max] then (x + 4.0) / 4.0
            float clampMin = maxLogVal - 8.0f;
            NormalizeDynamicRangePtr(pFrameMajor, totalElements, clampMin);

            // Cache-blocked transpose [nFrames, nMels] -> [nMels, nFrames]
            const int Tile = 32;
            for (int f0 = 0; f0 < nFrames; f0 += Tile)
            {
                int fMax = Math.Min(f0 + Tile, nFrames);
                for (int m0 = 0; m0 < nMels; m0 += Tile)
                {
                    int mMax = Math.Min(m0 + Tile, nMels);
                    for (int f = f0; f < fMax; f++)
                    {
                        float* srcRow = pFrameMajor + (nint)f * nMels;
                        for (int m = m0; m < mMax; m++)
                        {
                            pOutMel[(nint)m * nFrames + f] = srcRow[m];
                        }
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private float ProcessFrameFrameMajor(
        float* pAudio,
        int audioLen,
        int srcStart,
        float* pWindow,
        int winLen,
        int winOffset,
        bool reflectPad,
        float* pMelFilters,
        int* pMelStart,
        int* pMelEnd,
        float* timeFrame,
        float* specReal,
        float* specImag,
        float* powerSpectrum,
        float* pOutFrame,
        int nFft,
        int nMels,
        int fftBins,
        float logFloor)
    {
        // 1. Window + pad into timeFrame[0..nFft)
        if (winOffset > 0)
            new Span<float>(timeFrame, winOffset).Clear();
        int tailStart = winOffset + winLen;
        if (tailStart < nFft)
            new Span<float>(timeFrame + tailStart, nFft - tailStart).Clear();

        StftProcessor.FillWindowedFrame(
            new ReadOnlySpan<float>(pAudio, audioLen),
            srcStart,
            new Span<float>(timeFrame, nFft),
            winOffset,
            new ReadOnlySpan<float>(pWindow, winLen),
            reflectPad);

        // 2. Real FFT (half-size pow2 unpack or exact Bluestein for N=400)
        _stft.ComputeRealFftPtr(timeFrame, specReal, specImag);

        // 3. Power spectrum |X|^2 = real^2 + imag^2
        int b = 0;
        if (Vector512.IsHardwareAccelerated && fftBins >= 16)
        {
            for (; b <= fftBins - 16; b += 16)
            {
                var vr = Vector512.Load(specReal + b);
                var vi = Vector512.Load(specImag + b);
                Vector512.FusedMultiplyAdd(vr, vr, vi * vi).Store(powerSpectrum + b);
            }
        }
        if (Vector256.IsHardwareAccelerated && b <= fftBins - 8)
        {
            for (; b <= fftBins - 8; b += 8)
            {
                var vr = Vector256.Load(specReal + b);
                var vi = Vector256.Load(specImag + b);
                Vector256.FusedMultiplyAdd(vr, vr, vi * vi).Store(powerSpectrum + b);
            }
        }
        for (; b < fftBins; b++)
        {
            float r = specReal[b];
            float im = specImag[b];
            powerSpectrum[b] = r * r + im * im;
        }

        // 4. Sparse Mel projection into contiguous pOutFrame[0..nMels)
        float maxLogVal = -1e30f;
        for (int m = 0; m < nMels; m++)
        {
            float* filterRow = pMelFilters + (nint)m * fftBins;
            int k = pMelStart[m];
            int kEnd = pMelEnd[m];
            float sum = 0.0f;

            if (Vector512.IsHardwareAccelerated && kEnd - k >= 16)
            {
                var vAcc = Vector512<float>.Zero;
                int vecLimit = kEnd - 16;
                for (; k <= vecLimit; k += 16)
                    vAcc = Vector512.FusedMultiplyAdd(Vector512.Load(filterRow + k), Vector512.Load(powerSpectrum + k), vAcc);
                sum += Vector512.Sum(vAcc);
            }
            if (Vector256.IsHardwareAccelerated && kEnd - k >= 8)
            {
                var vAcc = Vector256<float>.Zero;
                int vecLimit = kEnd - 8;
                for (; k <= vecLimit; k += 8)
                    vAcc = Vector256.FusedMultiplyAdd(Vector256.Load(filterRow + k), Vector256.Load(powerSpectrum + k), vAcc);
                sum += Vector256.Sum(vAcc);
            }
            for (; k < kEnd; k++)
                sum += filterRow[k] * powerSpectrum[k];

            float logVal = MathF.Log10(MathF.Max(sum, logFloor));
            pOutFrame[m] = logVal;
            if (logVal > maxLogVal) maxLogVal = logVal;
        }

        return maxLogVal;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NormalizeDynamicRangePtr(float* data, int totalElements, float clampMin)
    {
        int j = 0;
        if (Vector512.IsHardwareAccelerated && totalElements >= 16)
        {
            var vClampMin = Vector512.Create(clampMin);
            var vFour = Vector512.Create(4.0f);
            var vInvFour = Vector512.Create(0.25f);
            for (; j <= totalElements - 16; j += 16)
            {
                var v = Vector512.Load(data + j);
                ((Vector512.Max(v, vClampMin) + vFour) * vInvFour).Store(data + j);
            }
        }
        if (Vector256.IsHardwareAccelerated && j <= totalElements - 8)
        {
            var vClampMin = Vector256.Create(clampMin);
            var vFour = Vector256.Create(4.0f);
            var vInvFour = Vector256.Create(0.25f);
            for (; j <= totalElements - 8; j += 8)
            {
                var v = Vector256.Load(data + j);
                ((Vector256.Max(v, vClampMin) + vFour) * vInvFour).Store(data + j);
            }
        }
        for (; j < totalElements; j++)
        {
            float v = MathF.Max(data[j], clampMin);
            data[j] = (v + 4.0f) * 0.25f;
        }
    }

    private static double HzToMelHtk(double hz) => 2595.0 * Math.Log10(1.0 + hz / 700.0);
    private static double MelToHzHtk(double mel) => 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);

    private static double HzToMelSlaney(double hz)
    {
        const double FSp = 200.0 / 3.0;
        const double MinLogHz = 1000.0;
        const double MinLogMel = MinLogHz / FSp; // 15.0
        double logStep = Math.Log(6.4) / 27.0;
        return hz >= MinLogHz
            ? MinLogMel + Math.Log(hz / MinLogHz) / logStep
            : hz / FSp;
    }

    private static double MelToHzSlaney(double mel)
    {
        const double FSp = 200.0 / 3.0;
        const double MinLogHz = 1000.0;
        const double MinLogMel = MinLogHz / FSp; // 15.0
        double logStep = Math.Log(6.4) / 27.0;
        return mel >= MinLogMel
            ? MinLogHz * Math.Exp(logStep * (mel - MinLogMel))
            : mel * FSp;
    }

    private static float[] BuildMelFilterbank(int nMels, int nFftBins, int sampleRate, float fMin, float fMax, MelScale scale)
    {
        var filters = new float[nMels * nFftBins];
        double melMin = scale == MelScale.Slaney ? HzToMelSlaney(fMin) : HzToMelHtk(fMin);
        double melMax = scale == MelScale.Slaney ? HzToMelSlaney(fMax) : HzToMelHtk(fMax);

        var melPoints = new double[nMels + 2];
        for (int i = 0; i < nMels + 2; i++)
        {
            double mel = melMin + (melMax - melMin) * i / (nMels + 1);
            melPoints[i] = scale == MelScale.Slaney ? MelToHzSlaney(mel) : MelToHzHtk(mel);
        }

        var fftFreqs = new double[nFftBins];
        double nyquist = sampleRate * 0.5;
        for (int i = 0; i < nFftBins; i++)
        {
            fftFreqs[i] = nyquist * i / (nFftBins - 1);
        }

        for (int m = 0; m < nMels; m++)
        {
            double fPrev = melPoints[m];
            double fCurr = melPoints[m + 1];
            double fNext = melPoints[m + 2];
            double norm = scale == MelScale.Slaney && (fNext - fPrev) > 0.0
                ? 2.0 / (fNext - fPrev)
                : 1.0;

            for (int i = 0; i < nFftBins; i++)
            {
                double freq = fftFreqs[i];
                double weight = 0.0;

                if (freq >= fPrev && freq <= fCurr && fCurr > fPrev)
                {
                    weight = (freq - fPrev) / (fCurr - fPrev);
                }
                else if (freq > fCurr && freq <= fNext && fNext > fCurr)
                {
                    weight = (fNext - freq) / (fNext - fCurr);
                }

                filters[m * nFftBins + i] = (float)(weight * norm);
            }
        }

        return filters;
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
