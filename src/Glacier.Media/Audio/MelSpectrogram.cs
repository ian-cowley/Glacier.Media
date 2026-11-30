namespace Glacier.Media.Audio;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

/// <summary>
/// High-performance SIMD Log-Mel Spectrogram DSP processor for speech recognition (Whisper / SenseVoice).
/// Pure C# implementation with zero heap allocations on inner hot paths.
/// </summary>
public sealed unsafe class MelSpectrogram : IDisposable
{
    public const int DefaultSampleRate = 16000;
    public const int DefaultNfft = 512;
    public const int DefaultHopLength = 160;   // 10ms at 16kHz
    public const int DefaultWinLength = 400;   // 25ms at 16kHz
    public const int DefaultNMels = 80;        // 80 for Whisper base/small/medium/turbo, 128 for large-v3

    public int SampleRate { get; }
    public int NFft { get; }
    public int HopLength { get; }
    public int WinLength { get; }
    public int NMels { get; }
    public int FftBins => NFft / 2 + 1; // 257 bins

    private readonly float[] _window;
    private readonly float[] _melFilters; // [NMels, FftBins] flattened
    private readonly int[] _melStart;
    private readonly int[] _melEnd;
    private readonly int[] _bitReverse;
    private readonly float[] _twiddleCos;
    private readonly float[] _twiddleSin;
    private readonly float[] _stageCos;
    private readonly float[] _stageSin;

    // Preallocated scratch memory
    private float* _fftReal;
    private float* _fftImag;
    private float* _powerSpectrum;
    private bool _disposed;

    public MelSpectrogram(
        int sampleRate = DefaultSampleRate,
        int nMels = DefaultNMels,
        int nFft = DefaultNfft,
        int hopLength = DefaultHopLength,
        int winLength = DefaultWinLength)
    {
        SampleRate = sampleRate;
        NMels = nMels;
        NFft = nFft;
        HopLength = hopLength;
        WinLength = winLength;

        _window = BuildHannWindow(WinLength);
        _melFilters = BuildMelFilterbank(NMels, FftBins, SampleRate, 0.0f, 8000.0f);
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
        
        // Precompute FFT structures
        _bitReverse = BuildBitReverseTable(NFft);
        _twiddleCos = new float[NFft / 2];
        _twiddleSin = new float[NFft / 2];
        for (int i = 0; i < NFft / 2; i++)
        {
            double angle = -2.0 * Math.PI * i / NFft;
            _twiddleCos[i] = (float)Math.Cos(angle);
            _twiddleSin[i] = (float)Math.Sin(angle);
        }

        _stageCos = new float[NFft];
        _stageSin = new float[NFft];
        for (int len = 2; len <= NFft; len <<= 1)
        {
            int half = len >> 1;
            int step = NFft / len;
            for (int k = 0; k < half; k++)
            {
                _stageCos[half + k] = _twiddleCos[k * step];
                _stageSin[half + k] = _twiddleSin[k * step];
            }
        }

        // Allocate unmanaged 64-byte aligned scratch buffers
        _fftReal = (float*)NativeMemory.AlignedAlloc((nuint)(NFft * sizeof(float)), 64);
        _fftImag = (float*)NativeMemory.AlignedAlloc((nuint)(NFft * sizeof(float)), 64);
        _powerSpectrum = (float*)NativeMemory.AlignedAlloc((nuint)(FftBins * sizeof(float)), 64);
    }

    /// <summary>
    /// Processes a stream of 16kHz audio samples into a log-mel spectrogram tensor [nMels, nFrames].
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Process(ReadOnlySpan<float> audio, Span<float> outputMel)
    {
        int nFrames = (audio.Length - WinLength) / HopLength + 1;
        if (nFrames <= 0) return;
        if (outputMel.Length < NMels * nFrames)
        {
            throw new ArgumentException($"Output buffer length ({outputMel.Length}) is too small for {NMels}x{nFrames} = {NMels * nFrames} elements.");
        }

        fixed (float* pAudio = audio)
        fixed (float* pWindow = _window)
        fixed (float* pMelFilters = _melFilters)
        fixed (int* pMelStart = _melStart, pMelEnd = _melEnd, pBitRev = _bitReverse)
        fixed (float* pStageCos = _stageCos, pStageSin = _stageSin)
        fixed (float* pOutMel = outputMel)
        {
            float maxLogVal = -1e30f;

            if (nFrames >= 64 && NFft <= 2048)
            {
                int numChunks = Math.Min(Environment.ProcessorCount, Math.Max(1, nFrames / 16));
                int framesPerChunk = (nFrames + numChunks - 1) / numChunks;
                float* pChunkMax = stackalloc float[numChunks];

                float* audioPtr = pAudio;
                float* winPtr = pWindow;
                float* melPtr = pMelFilters;
                int* melStartPtr = pMelStart;
                int* melEndPtr = pMelEnd;
                int* bitRevPtr = pBitRev;
                float* stageCosPtr = pStageCos;
                float* stageSinPtr = pStageSin;
                float* outPtr = pOutMel;
                int audioLen = audio.Length;
                int nFft = NFft;
                int hopLen = HopLength;
                int winLen = WinLength;
                int nMels = NMels;
                int fftBins = FftBins;

                Parallel.For(0, numChunks, c =>
                {
                    float* fftReal = stackalloc float[nFft];
                    float* fftImag = stackalloc float[nFft];
                    float* powerSpec = stackalloc float[fftBins];

                    int fStart = c * framesPerChunk;
                    int fEnd = Math.Min(fStart + framesPerChunk, nFrames);
                    float localMax = -1e30f;

                    for (int f = fStart; f < fEnd; f++)
                    {
                        float frameMax = ProcessFrame(
                            audioPtr + f * hopLen,
                            Math.Min(winLen, audioLen - f * hopLen),
                            winPtr, melPtr, melStartPtr, melEndPtr,
                            bitRevPtr, stageCosPtr, stageSinPtr,
                            fftReal, fftImag, powerSpec,
                            outPtr + f, nFrames, nFft, nMels, fftBins);
                        if (frameMax > localMax) localMax = frameMax;
                    }

                    pChunkMax[c] = localMax;
                });

                for (int c = 0; c < numChunks; c++)
                {
                    if (pChunkMax[c] > maxLogVal) maxLogVal = pChunkMax[c];
                }
            }
            else
            {
                for (int f = 0; f < nFrames; f++)
                {
                    int audioOffset = f * HopLength;
                    int copyLen = Math.Min(WinLength, audio.Length - audioOffset);
                    float frameMax = ProcessFrame(
                        pAudio + audioOffset, copyLen,
                        pWindow, pMelFilters, pMelStart, pMelEnd,
                        pBitRev, pStageCos, pStageSin,
                        _fftReal, _fftImag, _powerSpectrum,
                        pOutMel + f, nFrames, NFft, NMels, FftBins);
                    if (frameMax > maxLogVal) maxLogVal = frameMax;
                }
            }

            // Normalize dynamic range: clamp to [max - 8.0, max] then (x + 4.0) / 4.0
            float clampMin = maxLogVal - 8.0f;
            int totalElements = NMels * nFrames;
            int j = 0;
            if (Vector512.IsHardwareAccelerated && totalElements >= 16)
            {
                var vClampMin = Vector512.Create(clampMin);
                var vFour = Vector512.Create(4.0f);
                var vInvFour = Vector512.Create(0.25f);
                int vecLimit = totalElements - 16;
                for (; j <= vecLimit; j += 16)
                {
                    var v = Vector512.Load(pOutMel + j);
                    var vClamped = Vector512.Max(v, vClampMin);
                    ((vClamped + vFour) * vInvFour).Store(pOutMel + j);
                }
            }
            if (Vector256.IsHardwareAccelerated && j <= totalElements - 8)
            {
                var vClampMin = Vector256.Create(clampMin);
                var vFour = Vector256.Create(4.0f);
                var vInvFour = Vector256.Create(0.25f);
                int vecLimit = totalElements - 8;
                for (; j <= vecLimit; j += 8)
                {
                    var v = Vector256.Load(pOutMel + j);
                    var vClamped = Vector256.Max(v, vClampMin);
                    ((vClamped + vFour) * vInvFour).Store(pOutMel + j);
                }
            }
            for (; j < totalElements; j++)
            {
                float v = Math.Max(pOutMel[j], clampMin);
                pOutMel[j] = (v + 4.0f) * 0.25f;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float ProcessFrame(
        float* pFrameAudio,
        int copyLen,
        float* pWindow,
        float* pMelFilters,
        int* pMelStart,
        int* pMelEnd,
        int* pBitRev,
        float* pStageCos,
        float* pStageSin,
        float* fftReal,
        float* fftImag,
        float* powerSpectrum,
        float* pOutCol,
        int nFrames,
        int nFft,
        int nMels,
        int fftBins)
    {
        // 1. Apply Hann window and zero pad to NFft
        new Span<float>(fftReal, nFft).Clear();
        new Span<float>(fftImag, nFft).Clear();

        int i = 0;
        if (Vector512.IsHardwareAccelerated && copyLen >= 16)
        {
            int vecLimit = copyLen - 16;
            for (; i <= vecLimit; i += 16)
            {
                (Vector512.Load(pFrameAudio + i) * Vector512.Load(pWindow + i)).Store(fftReal + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= copyLen - 8)
        {
            int vecLimit = copyLen - 8;
            for (; i <= vecLimit; i += 8)
            {
                (Vector256.Load(pFrameAudio + i) * Vector256.Load(pWindow + i)).Store(fftReal + i);
            }
        }
        for (; i < copyLen; i++)
        {
            fftReal[i] = pFrameAudio[i] * pWindow[i];
        }

        // 2. Perform in-place Radix-2 FFT
        ComputeFftPtr(fftReal, fftImag, pBitRev, pStageCos, pStageSin, nFft);

        // 3. Compute Power Spectrum: |X|^2 = real^2 + imag^2
        int b = 0;
        if (Vector512.IsHardwareAccelerated && fftBins >= 16)
        {
            int vecLimit = fftBins - 16;
            for (; b <= vecLimit; b += 16)
            {
                var vr = Vector512.Load(fftReal + b);
                var vi = Vector512.Load(fftImag + b);
                Vector512.FusedMultiplyAdd(vr, vr, vi * vi).Store(powerSpectrum + b);
            }
        }
        if (Vector256.IsHardwareAccelerated && b <= fftBins - 8)
        {
            int vecLimit = fftBins - 8;
            for (; b <= vecLimit; b += 8)
            {
                var vr = Vector256.Load(fftReal + b);
                var vi = Vector256.Load(fftImag + b);
                Vector256.FusedMultiplyAdd(vr, vr, vi * vi).Store(powerSpectrum + b);
            }
        }
        for (; b < fftBins; b++)
        {
            float r = fftReal[b];
            float im = fftImag[b];
            powerSpectrum[b] = r * r + im * im;
        }

        // 4. Sparse Mel filterbank projection using precomputed [melStart, melEnd) bounds
        float maxLogVal = -1e30f;
        for (int m = 0; m < nMels; m++)
        {
            float* filterRow = pMelFilters + m * fftBins;
            int k = pMelStart[m];
            int kEnd = pMelEnd[m];
            float sum = 0.0f;

            if (Vector512.IsHardwareAccelerated && kEnd - k >= 16)
            {
                var vAcc = Vector512<float>.Zero;
                int vecLimit = kEnd - 16;
                for (; k <= vecLimit; k += 16)
                {
                    vAcc = Vector512.FusedMultiplyAdd(Vector512.Load(filterRow + k), Vector512.Load(powerSpectrum + k), vAcc);
                }
                sum += Vector512.Sum(vAcc);
            }
            if (Vector256.IsHardwareAccelerated && kEnd - k >= 8)
            {
                var vAcc = Vector256<float>.Zero;
                int vecLimit = kEnd - 8;
                for (; k <= vecLimit; k += 8)
                {
                    vAcc = Vector256.FusedMultiplyAdd(Vector256.Load(filterRow + k), Vector256.Load(powerSpectrum + k), vAcc);
                }
                sum += Vector256.Sum(vAcc);
            }
            for (; k < kEnd; k++)
            {
                sum += filterRow[k] * powerSpectrum[k];
            }

            float logVal = MathF.Log10(Math.Max(sum, 1e-5f));
            pOutCol[m * nFrames] = logVal;
            if (logVal > maxLogVal) maxLogVal = logVal;
        }

        return maxLogVal;
    }

    /// <summary>
    /// Computes in-place Radix-2 Cooley-Tukey FFT with vectorized SIMD butterfly stages.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeFftPtr(float* real, float* imag, int* bitRev, float* stageCos, float* stageSin, int n)
    {
        // 1. Bit-reversal permutation
        for (int i = 0; i < n; i++)
        {
            int j = bitRev[i];
            if (i < j)
            {
                float tempR = real[i]; real[i] = real[j]; real[j] = tempR;
                float tempI = imag[i]; imag[i] = imag[j]; imag[j] = tempI;
            }
        }

        // 2. Butterfly stages
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            float* twCos = stageCos + half;
            float* twSin = stageSin + half;

            if (Vector512.IsHardwareAccelerated && half >= 16)
            {
                for (int i = 0; i < n; i += len)
                {
                    for (int k = 0; k < half; k += 16)
                    {
                        int uIdx = i + k;
                        int vIdx = uIdx + half;
                        var vc = Vector512.Load(twCos + k);
                        var vs = Vector512.Load(twSin + k);
                        var vr = Vector512.Load(real + vIdx);
                        var vi = Vector512.Load(imag + vIdx);

                        var tr = vr * vc - vi * vs;
                        var ti = vr * vs + vi * vc;

                        var ur = Vector512.Load(real + uIdx);
                        var ui = Vector512.Load(imag + uIdx);

                        (ur + tr).Store(real + uIdx);
                        (ui + ti).Store(imag + uIdx);
                        (ur - tr).Store(real + vIdx);
                        (ui - ti).Store(imag + vIdx);
                    }
                }
            }
            else if (Vector256.IsHardwareAccelerated && half >= 8)
            {
                for (int i = 0; i < n; i += len)
                {
                    for (int k = 0; k < half; k += 8)
                    {
                        int uIdx = i + k;
                        int vIdx = uIdx + half;
                        var vc = Vector256.Load(twCos + k);
                        var vs = Vector256.Load(twSin + k);
                        var vr = Vector256.Load(real + vIdx);
                        var vi = Vector256.Load(imag + vIdx);

                        var tr = vr * vc - vi * vs;
                        var ti = vr * vs + vi * vc;

                        var ur = Vector256.Load(real + uIdx);
                        var ui = Vector256.Load(imag + uIdx);

                        (ur + tr).Store(real + uIdx);
                        (ui + ti).Store(imag + uIdx);
                        (ur - tr).Store(real + vIdx);
                        (ui - ti).Store(imag + vIdx);
                    }
                }
            }
            else
            {
                for (int i = 0; i < n; i += len)
                {
                    for (int k = 0; k < half; k++)
                    {
                        float c = twCos[k];
                        float s = twSin[k];

                        int uIdx = i + k;
                        int vIdx = uIdx + half;

                        float vReal = real[vIdx];
                        float vImag = imag[vIdx];

                        float tReal = vReal * c - vImag * s;
                        float tImag = vReal * s + vImag * c;

                        float uReal = real[uIdx];
                        float uImag = imag[uIdx];

                        real[uIdx] = uReal + tReal;
                        imag[uIdx] = uImag + tImag;
                        real[vIdx] = uReal - tReal;
                        imag[vIdx] = uImag - tImag;
                    }
                }
            }
        }
    }

    private static float[] BuildHannWindow(int length)
    {
        var win = new float[length];
        double factor = 2.0 * Math.PI / length;
        for (int i = 0; i < length; i++)
        {
            win[i] = (float)(0.5 * (1.0 - Math.Cos(factor * i)));
        }
        return win;
    }

    private static int[] BuildBitReverseTable(int n)
    {
        int bits = (int)Math.Log2(n);
        var table = new int[n];
        for (int i = 0; i < n; i++)
        {
            int rev = 0;
            int val = i;
            for (int b = 0; b < bits; b++)
            {
                rev = (rev << 1) | (val & 1);
                val >>= 1;
            }
            table[i] = rev;
        }
        return table;
    }

    private static float HzToMel(float hz) => 2595.0f * MathF.Log10(1.0f + hz / 700.0f);
    private static float MelToHz(float mel) => 700.0f * (MathF.Pow(10.0f, mel / 2595.0f) - 1.0f);

    private static float[] BuildMelFilterbank(int nMels, int nFftBins, int sampleRate, float fMin, float fMax)
    {
        var filters = new float[nMels * nFftBins];
        float melMin = HzToMel(fMin);
        float melMax = HzToMel(fMax);

        var melPoints = new float[nMels + 2];
        for (int i = 0; i < nMels + 2; i++)
        {
            melPoints[i] = MelToHz(melMin + (melMax - melMin) * i / (nMels + 1));
        }

        var fftFreqs = new float[nFftBins];
        for (int i = 0; i < nFftBins; i++)
        {
            fftFreqs[i] = (float)i * sampleRate / ((nFftBins - 1) * 2);
        }

        for (int m = 0; m < nMels; m++)
        {
            float fPrev = melPoints[m];
            float fCurr = melPoints[m + 1];
            float fNext = melPoints[m + 2];

            for (int i = 0; i < nFftBins; i++)
            {
                float freq = fftFreqs[i];
                float weight = 0.0f;

                if (freq >= fPrev && freq <= fCurr)
                {
                    weight = (freq - fPrev) / (fCurr - fPrev);
                }
                else if (freq > fCurr && freq <= fNext)
                {
                    weight = (fNext - freq) / (fNext - fCurr);
                }

                // Slaney normalization: 2 / (fNext - fPrev)
                float norm = 2.0f / (fNext - fPrev);
                filters[m * nFftBins + i] = weight * norm;
            }
        }

        return filters;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_fftReal != null) { NativeMemory.AlignedFree(_fftReal); _fftReal = null; }
            if (_fftImag != null) { NativeMemory.AlignedFree(_fftImag); _fftImag = null; }
            if (_powerSpectrum != null) { NativeMemory.AlignedFree(_powerSpectrum); _powerSpectrum = null; }
        }
    }
}
