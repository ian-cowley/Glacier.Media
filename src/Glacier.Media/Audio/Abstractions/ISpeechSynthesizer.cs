namespace Glacier.Media.Audio;

using System;
using System.Collections.Generic;
using System.Threading;

/// <summary>
/// Optional prosody, voice-blending, and streaming chunk synthesis controls for neural and procedural TTS engines.
/// </summary>
public sealed class TtsSynthesisOptions
{
    public string Voice { get; init; } = "bella";
    public float Speed { get; init; } = 1.0f;

    /// <summary>
    /// Multiplicative pitch (F0) scale applied to neural F0 contours or procedural base pitch (1.0 = neutral).
    /// </summary>
    public float PitchScale { get; init; } = 1.0f;

    /// <summary>
    /// Multiplicative output amplitude / energy gain before soft saturation (1.0 = neutral).
    /// </summary>
    public float EnergyScale { get; init; } = 1.0f;

    /// <summary>
    /// Optional weighted blend of multiple voice IDs (e.g. ("bella", 0.6f), ("luna", 0.4f)).
    /// </summary>
    public IReadOnlyList<(string Voice, float Weight)>? VoiceBlend { get; init; }

    /// <summary>
    /// Maximum phoneme token budget per chunk when splitting long text (strictly below ALBERT's 512-token limit).
    /// </summary>
    public int MaxChunkPhonemes { get; init; } = 400;

    /// <summary>
    /// Equal-power cosine-squared overlap-add crossfade duration between adjacent synthesized chunks in milliseconds.
    /// </summary>
    public float CrossfadeMs { get; init; } = 20.0f;

    /// <summary>
    /// Optional natural-language delivery instructions (forward-compatible with Speech-LLM engines such as Qwen3-TTS).
    /// </summary>
    public string? Instructions { get; init; }

    /// <summary>
    /// Optional pronunciation locale hint (e.g. "en-GB" or "en-US"). When <see langword="null"/>, auto-detects from voice prefix.
    /// </summary>
    public string? Locale { get; init; }

    /// <summary>
    /// Optional reference WAV bytes for zero-shot voice cloning (e.g. 3–15 s clip for Qwen3-TTS-Base).
    /// </summary>
    public byte[]? ReferenceAudioWav { get; init; }

    /// <summary>
    /// Optional verbatim transcript of <see cref="ReferenceAudioWav"/> for in-context cloning.
    /// </summary>
    public string? ReferenceText { get; init; }
}

/// <summary>
/// Unified pure-C# Native AOT text-to-speech synthesizer contract supporting both batch and streaming clause synthesis.
/// </summary>
public interface ISpeechSynthesizer : IDisposable
{
    int SampleRate { get; }
    bool IsNeural { get; }
    string ActiveBackend { get; }
    IReadOnlyCollection<string> AvailableVoices { get; }

    float[] Synthesize(string text, string voice = "bella", float speed = 1.0f);

    float[] Synthesize(string text, TtsSynthesisOptions options);

    IAsyncEnumerable<ReadOnlyMemory<float>> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        CancellationToken cancellationToken = default);
}
