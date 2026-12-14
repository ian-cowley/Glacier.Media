namespace Glacier.Media.Audio.Vad;

using System;
using System.Collections.Generic;

/// <summary>
/// Configuration parameters for <see cref="SpeechEndpointDetector"/> hysteresis and pre-roll capture.
/// </summary>
public sealed class SpeechEndpointOptions
{
    public float SpeechStartThreshold { get; init; } = 0.50f;
    public float SpeechEndThreshold { get; init; } = 0.35f;
    public int MinSpeechChunks { get; init; } = 3;      // ~96 ms @ 32 ms chunks
    public int HangoverSilenceChunks { get; init; } = 12; // ~384 ms trailing silence before end-of-turn
    public int PreRollMs { get; init; } = 300;          // 300 ms audio kept before onset so initial consonants aren't clipped
    public int MaxUtteranceSeconds { get; init; } = 30;
    public int BargeInMinChunks { get; init; } = 2;     // ~64 ms sustained speech to trigger instant barge-in
}

/// <summary>
/// Outcome of feeding one PCM chunk into <see cref="SpeechEndpointDetector"/>.
/// </summary>
public readonly struct EndpointStepResult
{
    public float SpeechProbability { get; init; }
    public bool IsSpeechActive { get; init; }
    public bool SpeechStarted { get; init; }
    public bool BargeInTriggered { get; init; }
    public float[]? CompletedUtterance { get; init; }
}

/// <summary>
/// Real-time dual-threshold hysteresis speech endpoint detector with pre-roll ring buffer and instant barge-in detection.
/// Wraps any <see cref="IVoiceActivityDetector"/> (e.g. <see cref="SileroVadEngine"/> or <see cref="SpectralVadEngine"/>).
/// </summary>
public sealed class SpeechEndpointDetector : IDisposable
{
    private readonly IVoiceActivityDetector _vad;
    private readonly bool _ownsVad;
    private readonly SpeechEndpointOptions _options;

    private readonly float[] _preRollBuffer;
    private int _preRollWritePos;
    private int _preRollFilled;

    private readonly List<float> _utterance = new(16000 * 4);
    private readonly int _maxUtteranceSamples;

    private bool _inSpeech;
    private int _consecutiveSpeechChunks;
    private int _consecutiveSilenceChunks;
    private bool _bargeInFiredForCurrentTurn;
    private bool _disposed;

    public int SampleRate => _vad.SampleRate;
    public int ChunkSamples => _vad.ChunkSamples;
    public bool IsSpeechActive => _inSpeech;

    public SpeechEndpointDetector(
        IVoiceActivityDetector vad,
        SpeechEndpointOptions? options = null,
        bool ownsVad = false)
    {
        ArgumentNullException.ThrowIfNull(vad);
        _vad = vad;
        _ownsVad = ownsVad;
        _options = options ?? new SpeechEndpointOptions();

        int preRollSamples = Math.Max(vad.ChunkSamples, (int)Math.Round(vad.SampleRate * (_options.PreRollMs / 1000.0)));
        _preRollBuffer = new float[preRollSamples];
        _maxUtteranceSamples = Math.Max(vad.SampleRate, vad.SampleRate * _options.MaxUtteranceSeconds);
    }

    /// <summary>
    /// Feeds one fixed-size PCM chunk (<see cref="ChunkSamples"/>) into the VAD + hysteresis endpoint state machine.
    /// </summary>
    public EndpointStepResult ProcessChunk(ReadOnlySpan<float> pcmChunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        float prob = _vad.ProcessChunk(pcmChunk);

        bool speechStarted = false;
        bool bargeIn = false;
        float[]? completed = null;

        if (!_inSpeech)
        {
            if (prob >= _options.SpeechStartThreshold)
            {
                _consecutiveSpeechChunks++;
                AppendPreRoll(pcmChunk);

                if (!_bargeInFiredForCurrentTurn && _consecutiveSpeechChunks >= _options.BargeInMinChunks)
                {
                    _bargeInFiredForCurrentTurn = true;
                    bargeIn = true;
                }

                if (_consecutiveSpeechChunks >= _options.MinSpeechChunks)
                {
                    _inSpeech = true;
                    speechStarted = true;
                    _consecutiveSilenceChunks = 0;
                    _utterance.Clear();
                    FlushPreRollIntoUtterance();
                }
            }
            else
            {
                _consecutiveSpeechChunks = 0;
                _bargeInFiredForCurrentTurn = false;
                AppendPreRoll(pcmChunk);
            }
        }
        else
        {
            AppendSpanToUtterance(pcmChunk);

            if (prob < _options.SpeechEndThreshold)
            {
                _consecutiveSilenceChunks++;
                if (_consecutiveSilenceChunks >= _options.HangoverSilenceChunks)
                {
                    completed = FinalizeUtterance();
                }
            }
            else
            {
                _consecutiveSilenceChunks = 0;
            }

            if (completed == null && _utterance.Count >= _maxUtteranceSamples)
            {
                completed = FinalizeUtterance();
            }
        }

        return new EndpointStepResult
        {
            SpeechProbability = prob,
            IsSpeechActive = _inSpeech,
            SpeechStarted = speechStarted,
            BargeInTriggered = bargeIn,
            CompletedUtterance = completed
        };
    }

    /// <summary>
    /// Forces emission of any currently accumulated speech utterance (e.g. on end-of-stream).
    /// </summary>
    public float[]? Flush()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_inSpeech || _utterance.Count == 0) return null;
        return FinalizeUtterance();
    }

    public void Reset()
    {
        _vad.Reset();
        _inSpeech = false;
        _consecutiveSpeechChunks = 0;
        _consecutiveSilenceChunks = 0;
        _bargeInFiredForCurrentTurn = false;
        _preRollWritePos = 0;
        _preRollFilled = 0;
        _utterance.Clear();
    }

    private float[] FinalizeUtterance()
    {
        float[] audio = _utterance.ToArray();
        _utterance.Clear();
        _inSpeech = false;
        _consecutiveSpeechChunks = 0;
        _consecutiveSilenceChunks = 0;
        _bargeInFiredForCurrentTurn = false;
        _preRollWritePos = 0;
        _preRollFilled = 0;
        return audio;
    }

    private void AppendPreRoll(ReadOnlySpan<float> chunk)
    {
        int cap = _preRollBuffer.Length;
        int pos = _preRollWritePos;
        for (int i = 0; i < chunk.Length; i++)
        {
            _preRollBuffer[pos] = chunk[i];
            pos++;
            if (pos == cap) pos = 0;
        }
        _preRollWritePos = pos;
        _preRollFilled = Math.Min(cap, _preRollFilled + chunk.Length);
    }

    private void FlushPreRollIntoUtterance()
    {
        int cap = _preRollBuffer.Length;
        int start = (_preRollWritePos - _preRollFilled + cap) % cap;
        for (int i = 0; i < _preRollFilled; i++)
        {
            _utterance.Add(_preRollBuffer[(start + i) % cap]);
        }
        _preRollWritePos = 0;
        _preRollFilled = 0;
    }

    private void AppendSpanToUtterance(ReadOnlySpan<float> chunk)
    {
        for (int i = 0; i < chunk.Length; i++)
            _utterance.Add(chunk[i]);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_ownsVad) _vad.Dispose();
        }
    }
}
