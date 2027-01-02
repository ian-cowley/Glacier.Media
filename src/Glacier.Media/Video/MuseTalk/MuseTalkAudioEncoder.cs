namespace Glacier.Media.Video.MuseTalk;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Whisper;

/// <summary>
/// Pure .NET 10 MuseTalk 1.5 audio conditioning encoder backed by <see cref="WhisperModel"/> (<c>whisper-tiny</c>).
/// Matches TMElyralab's <c>AudioProcessor.get_whisper_chunk</c> + <c>PositionalEncoding(d_model=384)</c> bit-for-bit:
/// <list type="bullet">
/// <item>Mixes stereo→mono and resamples to <c>16 kHz</c>.</item>
/// <item>Processes 30 s windows through <see cref="WhisperModel.EncodeAllHiddenStates"/> (all 5 hidden states stacked per 50 fps audio frame).</item>
/// <item>Pads and slices <c>10</c> audio frames (<c>audio_padding_length_left=2</c>, <c>right=2</c>) per video frame → <c>[50, 384]</c>.</item>
/// <item>Adds exact sinusoidal <c>PositionalEncoding(d_model=384)</c> over the 50 audio tokens.</item>
/// </list>
/// </summary>
public sealed class MuseTalkAudioEncoder : IDisposable
{
    public const int TargetSampleRate = 16000;
    public const int AudioFps = 50;
    public const int DefaultHiddenDim = 384;
    public const int DefaultNumHiddenLayers = 5; // whisper-tiny: emb + 4 encoder layers
    public const int DefaultSeqLen = 50;         // 2 * (2 + 2 + 1) * 5

    private readonly WhisperModel _whisper;
    private readonly bool _ownsWhisper;
    private readonly int _dModel;
    private readonly int _numStates;
    private readonly float[] _posEnc; // [maxLen, dModel]
    private bool _disposed;

    public int HiddenDim => _dModel;
    public int NumHiddenStates => _numStates;

    public MuseTalkAudioEncoder(WhisperModel whisper, bool ownsWhisper = true, int maxPeLen = 256)
    {
        ArgumentNullException.ThrowIfNull(whisper);
        _whisper = whisper;
        _ownsWhisper = ownsWhisper;
        _dModel = whisper.Config.DModel;
        _numStates = whisper.Config.EncoderLayers + 1;
        _posEnc = BuildSinusoidalPositionalEncoding(Math.Max(64, maxPeLen), _dModel);
    }

    public static MuseTalkAudioEncoder LoadFromDirectory(string whisperTinyDir)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(whisperTinyDir);
        string modelPath = File.Exists(whisperTinyDir)
            ? whisperTinyDir
            : Path.Combine(whisperTinyDir, "model.safetensors");
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Whisper-tiny weights not found at '{modelPath}'.", modelPath);

        string cfgPath = Path.Combine(Path.GetDirectoryName(modelPath)!, "config.json");
        WhisperConfig cfg = File.Exists(cfgPath) ? WhisperConfig.Load(cfgPath) : WhisperConfig.CreateTiny();
        var model = WhisperModel.OpenSafetensors(modelPath, cfg);
        return new MuseTalkAudioEncoder(model, ownsWhisper: true);
    }

    /// <summary>
    /// Builds exact MuseTalk <c>PositionalEncoding</c>:
    /// <c>pe[pos, 2i] = sin(pos * exp(-ln(10000) * 2i / dModel))</c>,
    /// <c>pe[pos, 2i+1] = cos(pos * exp(-ln(10000) * 2i / dModel))</c>.
    /// </summary>
    public static float[] BuildSinusoidalPositionalEncoding(int maxLen, int dModel)
    {
        var pe = new float[checked(maxLen * dModel)];
        double logScale = -Math.Log(10000.0) / dModel;
        for (int pos = 0; pos < maxLen; pos++)
        {
            int row = pos * dModel;
            for (int i = 0; i < dModel; i += 2)
            {
                double divTerm = Math.Exp(i * logScale);
                double arg = pos * divTerm;
                pe[row + i] = (float)Math.Sin(arg);
                if (i + 1 < dModel)
                    pe[row + i + 1] = (float)Math.Cos(arg);
            }
        }
        return pe;
    }

    /// <summary>
    /// Extracts MuseTalk per-frame audio conditioning prompts <c>[numFrames][seqLen * dModel]</c>
    /// with sinusoidal positional encoding already added.
    /// </summary>
    public float[][] ExtractFrameAudioPrompts(
        ReadOnlySpan<float> interleavedPcm,
        int sampleRate,
        int channels,
        int fps = 24,
        int targetFrameCount = -1,
        int audioPaddingLeft = 2,
        int audioPaddingRight = 2)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fps);

        int framesPerWindow = 2 * (audioPaddingLeft + audioPaddingRight + 1); // 10
        int seqLen = framesPerWindow * _numStates;                             // 50
        int promptFloats = seqLen * _dModel;                                   // 19,200

        float[] mono = ToMono(interleavedPcm, channels);
        float[] pcm16k = sampleRate == TargetSampleRate
            ? mono
            : AudioResampler.Resample(mono, sampleRate, TargetSampleRate);

        int segSamples = 30 * TargetSampleRate;
        int actualAudioFrames = (int)Math.Floor((pcm16k.Length / (double)TargetSampleRate) * AudioFps);
        int rawVideoFrames = (int)Math.Floor((pcm16k.Length / (double)TargetSampleRate) * fps);
        int numFrames = targetFrameCount > 0 ? targetFrameCount : Math.Max(1, rawVideoFrames);

        if (actualAudioFrames <= 0)
        {
            var emptyPrompts = new float[numFrames][];
            for (int f = 0; f < numFrames; f++)
            {
                var p = new float[promptFloats];
                Array.Copy(_posEnc, 0, p, 0, Math.Min(promptFloats, _posEnc.Length));
                emptyPrompts[f] = p;
            }
            return emptyPrompts;
        }

        // Encode 30 s segments and concatenate all 50 fps audio frames [totalEncFrames, numStates, dModel]
        var segmentStates = new List<(float[][] States, int EncLen)>();
        int totalEncFrames = 0;
        for (int off = 0; off < pcm16k.Length; off += segSamples)
        {
            int len = Math.Min(segSamples, pcm16k.Length - off);
            var (mel, melFrames) = _whisper.ExtractMel(pcm16k.AsSpan(off, len), TargetSampleRate, padToWindow: true);
            var (states, encLen) = _whisper.EncodeAllHiddenStates(mel, melFrames);
            segmentStates.Add((states, encLen));
            totalEncFrames += encLen;
        }

        double multiplier = AudioFps / (double)fps;
        // Exact continuous centering: 2 * audioPaddingLeft = 4 left-context frames at 50 fps
        // (avoids Ceil(50/24)=3 shifting the window +40ms late at 24 fps!)
        int padLeft = 2 * audioPaddingLeft;
        int padRight = 2 * audioPaddingRight + 4;
        int keptAudioFrames = Math.Min(actualAudioFrames, totalEncFrames);

        // Compute required padded length so every targetFrameCount index fits cleanly without out-of-bounds
        int maxNeededAudioIdx = (int)Math.Round(Math.Max(0, numFrames - 1) * multiplier) + framesPerWindow;
        int paddedFrames = Math.Max(padLeft + keptAudioFrames + padRight, maxNeededAudioIdx);
        int frameStride = _numStates * _dModel;

        var padded = new float[checked(paddedFrames * frameStride)];
        int writeFrame = padLeft;
        int copied = 0;
        foreach (var (states, encLen) in segmentStates)
        {
            int take = Math.Min(encLen, keptAudioFrames - copied);
            for (int t = 0; t < take; t++, writeFrame++)
            {
                int dstBase = writeFrame * frameStride;
                int srcRow = t * _dModel;
                for (int s = 0; s < _numStates; s++)
                    Array.Copy(states[s], srcRow, padded, dstBase + s * _dModel, _dModel);
            }
            copied += take;
            if (copied >= keptAudioFrames) break;
        }

        var prompts = new float[numFrames][];
        int maxValidAIdx = Math.Max(0, paddedFrames - framesPerWindow);
        for (int f = 0; f < numFrames; f++)
        {
            int aIdx = Math.Clamp((int)Math.Round(f * multiplier), 0, maxValidAIdx);
            var p = new float[promptFloats];
            int srcOff = aIdx * frameStride;
            Array.Copy(padded, srcOff, p, 0, promptFloats);
            for (int i = 0; i < promptFloats; i++)
                p[i] += _posEnc[i];
            prompts[f] = p;
        }

        return prompts;
    }

    private static float[] ToMono(ReadOnlySpan<float> interleavedPcm, int channels)
    {
        int frames = interleavedPcm.Length / channels;
        var mono = new float[frames];
        if (channels == 1)
        {
            for (int i = 0; i < frames; i++)
            {
                float s = interleavedPcm[i];
                mono[i] = float.IsFinite(s) ? Math.Clamp(s, -1f, 1f) : 0f;
            }
            return mono;
        }

        float invCh = 1f / channels;
        for (int i = 0; i < frames; i++)
        {
            float sum = 0f;
            int b = i * channels;
            for (int c = 0; c < channels; c++)
            {
                float s = interleavedPcm[b + c];
                if (float.IsFinite(s)) sum += s;
            }
            mono[i] = Math.Clamp(sum * invCh, -1f, 1f);
        }
        return mono;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_ownsWhisper) _whisper.Dispose();
    }
}
