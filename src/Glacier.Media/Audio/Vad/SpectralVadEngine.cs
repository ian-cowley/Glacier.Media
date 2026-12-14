namespace Glacier.Media.Audio.Vad;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Zero-weight deterministic adaptive spectral Voice Activity Detector (VAD) for on-device speech detection
/// when Silero neural weights are not loaded.
/// Combines speech-band (300–3400 Hz) energy ratio, Wiener spectral flatness (tonality vs white noise),
/// zero-crossing rate, and adaptive minimum-statistics noise floor tracking with zero per-chunk GC allocations.
/// </summary>
public sealed class SpectralVadEngine : IVoiceActivityDetector
{
    private readonly StftProcessor _stft;
    private readonly float[] _windowed;
    private readonly float[] _specReal;
    private readonly float[] _specImag;
    private readonly int _speechBinStart;
    private readonly int _speechBinEnd;

    private float _noiseFloorEnergy = 1e-6f;
    private float _smoothedProb;
    private int _framesProcessed;
    private bool _disposed;

    public int SampleRate { get; }
    public int ChunkSamples { get; }
    public bool IsNeural => false;

    public SpectralVadEngine(int sampleRate = 16000, int chunkSamples = 512)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfLessThan(chunkSamples, 64);

        SampleRate = sampleRate;
        ChunkSamples = chunkSamples;

        int nFft = (int)BitOperations.RoundUpToPowerOf2((uint)chunkSamples);
        _stft = new StftProcessor(nFft, chunkSamples, chunkSamples, centerPad: false, periodicHann: true);
        _windowed = new float[nFft];
        _specReal = new float[_stft.FftBins];
        _specImag = new float[_stft.FftBins];

        float binHz = (float)sampleRate / nFft;
        _speechBinStart = Math.Clamp((int)MathF.Floor(250.0f / binHz), 1, _stft.FftBins - 2);
        _speechBinEnd = Math.Clamp((int)MathF.Ceiling(3600.0f / binHz), _speechBinStart + 1, _stft.FftBins - 1);
    }

    /// <inheritdoc />
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float ProcessChunk(ReadOnlySpan<float> pcmChunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (pcmChunk.Length != ChunkSamples)
            throw new ArgumentException($"SpectralVadEngine expects {ChunkSamples} samples, got {pcmChunk.Length}.", nameof(pcmChunk));

        // 1. Time-domain RMS energy & zero-crossing rate
        double sumSq = 0.0;
        int zcrCount = 0;
        float prev = pcmChunk[0];
        for (int i = 0; i < ChunkSamples; i++)
        {
            float s = pcmChunk[i];
            sumSq += s * s;
            if ((s >= 0.0f && prev < 0.0f) || (s < 0.0f && prev >= 0.0f))
                zcrCount++;
            prev = s;
        }
        float frameEnergy = (float)(sumSq / ChunkSamples);
        float zcr = (float)zcrCount / ChunkSamples;

        // 2. Windowed Real-FFT for speech-band energy ratio and Wiener spectral flatness
        Array.Clear(_windowed);
        ReadOnlySpan<float> win = _stft.Window;
        for (int i = 0; i < ChunkSamples; i++)
            _windowed[i] = pcmChunk[i] * win[i];

        _stft.ComputeRealFft(_windowed, _specReal, _specImag);

        double totalPow = 0.0;
        double speechPow = 0.0;
        double logSum = 0.0;
        int speechBins = _speechBinEnd - _speechBinStart;

        for (int b = 1; b < _stft.FftBins; b++)
        {
            double p = (double)_specReal[b] * _specReal[b] + (double)_specImag[b] * _specImag[b] + 1e-12;
            totalPow += p;
            if (b >= _speechBinStart && b < _speechBinEnd)
            {
                speechPow += p;
                logSum += Math.Log(p);
            }
        }

        float bandRatio = totalPow > 1e-10 ? (float)(speechPow / totalPow) : 0.0f;
        double arithMean = speechPow / Math.Max(1, speechBins);
        double geomMean = Math.Exp(logSum / Math.Max(1, speechBins));
        // Spectral flatness in [0, 1]: near 1.0 for white noise, near 0.0 for harmonic speech formants
        float flatness = arithMean > 1e-12 ? Math.Clamp((float)(geomMean / arithMean), 0.0f, 1.0f) : 1.0f;
        float tonality = 1.0f - flatness;

        // 3. Adaptive minimum-statistics noise floor tracking
        if (_framesProcessed == 0)
        {
            _noiseFloorEnergy = MathF.Max(frameEnergy, 1e-7f);
        }
        else if (frameEnergy < _noiseFloorEnergy)
        {
            // Track downward quickly to capture true background floor
            _noiseFloorEnergy = 0.80f * _noiseFloorEnergy + 0.20f * frameEnergy;
        }
        else if (tonality < 0.35f)
        {
            // Adapt upward slowly only during broadband non-tonal frames (stationary noise)
            _noiseFloorEnergy = 0.96f * _noiseFloorEnergy + 0.04f * frameEnergy;
        }
        _noiseFloorEnergy = MathF.Max(_noiseFloorEnergy, 1e-7f);
        _framesProcessed++;

        // 4. Combine SNR, speech-band concentration, harmonic tonality, and ZCR gate into speech probability
        float snrDb = 10.0f * MathF.Log10((frameEnergy + 1e-9f) / (_noiseFloorEnergy + 1e-9f));
        float energyGate = frameEnergy > 1e-5f ? 1.0f : Math.Clamp(frameEnergy / 1e-5f, 0.0f, 1.0f);

        // White noise has flatness ~0.6-0.9 (tonality ~0.1-0.4) and high ZCR (~0.5); voiced speech has tonality >0.65
        float snrScore = Sigmoid((snrDb - 5.0f) * 0.45f);
        float toneScore = Sigmoid((tonality - 0.52f) * 9.0f);
        float bandScore = Math.Clamp((bandRatio - 0.25f) / 0.45f, 0.0f, 1.0f);
        float zcrPenalty = zcr > 0.38f ? Math.Clamp(1.0f - (zcr - 0.38f) * 4.0f, 0.1f, 1.0f) : 1.0f;

        float rawProb = energyGate * zcrPenalty * (0.45f * toneScore + 0.35f * snrScore + 0.20f * bandScore);
        // Require strong tonal/harmonic structure when SNR is moderate so stationary white noise stays rejected
        if (tonality < 0.45f && snrDb < 12.0f)
            rawProb *= 0.25f;

        _smoothedProb = 0.65f * rawProb + 0.35f * _smoothedProb;
        return Math.Clamp(_smoothedProb, 0.0f, 1.0f);
    }

    public void Reset()
    {
        _noiseFloorEnergy = 1e-6f;
        _smoothedProb = 0.0f;
        _framesProcessed = 0;
    }

    public void Dispose()
    {
        _disposed = true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));
}
