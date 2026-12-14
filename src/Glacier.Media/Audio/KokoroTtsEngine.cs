namespace Glacier.Media.Audio;

using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Predefined voice style presets matching official Kokoro-82M voices.
/// </summary>
public enum KokoroVoice
{
    // American Female Voices
    AfHeart,    // American Female: Warm, natural, expressive narrator
    AfBella,    // American Female: Bright, conversational, clear
    AfSarah,    // American Female: Calm, smooth, executive
    AfSky,      // American Female: Light, youthful, melodic

    // American Male Voices
    AmAdam,     // American Male: Deep broadcast baritone, authoritative
    AmMichael,  // American Male: Clear, engaging, professional
    AmEcho,     // American Male: Resonant, youthful conversational
    AmEric,     // American Male: Grounded, warm storyteller

    // British Female Voices
    BfEmma,     // British Female: Elegant, articulate Received Pronunciation (RP)
    BfIsabella, // British Female: Refined, classic BBC documentary style
    BfAlice,    // British Female: Gentle, conversational Southern English
    BfLily,     // British Female: Crisp, melodic modern English

    // British Male Voices
    BmGeorge,   // British Male: Authoritative, rich classical RP orator
    BmLewis,    // British Male: Warm, engaging British storyteller
    BmDaniel,   // British Male: Deep resonant theatrical narrator
    BmFable     // British Male: Conversational, friendly London gentleman
}

/// <summary>
/// Dual-mode Text-to-Speech (TTS) engine supporting both zero-dependency procedural Liljencrants-Fant vocal-tract
/// synthesis (parameterless constructor, <see cref="IsNeural"/> == <see langword="false"/>) AND official neural
/// Kokoro-82M v1.0 / StyleTTS 2 SafeTensors inference (weights constructor, <see cref="IsNeural"/> == <see langword="true"/>).
/// </summary>
public sealed class KokoroTtsEngine : ISpeechSynthesizer
{
    public const int DefaultSampleRate = ProceduralFormantTtsEngine.DefaultSampleRate;

    private readonly ProceduralFormantTtsEngine _proceduralEngine = new();
    private readonly KittenTtsEngine? _neuralEngine;
    private bool _disposed;

    public int SampleRate => _neuralEngine?.SampleRate ?? _proceduralEngine.SampleRate;
    public bool IsNeural => _neuralEngine != null;
    public bool SupportsModelWeights => _neuralEngine != null;
    public string ActiveBackend => _neuralEngine != null ? "KokoroNeuralCpuSimd" : _proceduralEngine.ActiveBackend;
    public IReadOnlyDictionary<KokoroVoice, VoiceProfile> VoiceProfiles => _proceduralEngine.VoiceProfiles;
    public IReadOnlyCollection<string> AvailableVoices => _neuralEngine?.AvailableVoices ?? _proceduralEngine.AvailableVoices;

    /// <summary>
    /// Creates a zero-dependency procedural formant synthesizer using Kokoro voice profiles.
    /// </summary>
    public KokoroTtsEngine()
    {
    }

    /// <summary>
    /// Creates a neural Kokoro-82M v1.0 / StyleTTS 2 synthesizer backed by SafeTensors model and voice-pack weights.
    /// </summary>
    public KokoroTtsEngine(string modelPath, string voicesPath, string? configPath = null)
    {
        KittenConfig cfg = !string.IsNullOrEmpty(configPath) && File.Exists(configPath)
            ? KittenConfig.Load(configPath)
            : KittenConfig.CreateKokoro82M();
        _neuralEngine = new KittenTtsEngine(modelPath, voicesPath, cfg);
    }

    /// <summary>
    /// Creates a neural Kokoro-82M / StyleTTS 2 synthesizer using an explicit <see cref="KittenConfig"/>.
    /// </summary>
    public KokoroTtsEngine(string modelPath, string voicesPath, KittenConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        _neuralEngine = new KittenTtsEngine(modelPath, voicesPath, config);
    }

    /// <summary>
    /// Synthesizes plain English text into 24 kHz single-channel float audio samples.
    /// </summary>
    public float[] Synthesize(string text, KokoroVoice voice = KokoroVoice.AfHeart, float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_neuralEngine != null)
        {
            string voiceName = _proceduralEngine.GetVoiceProfile(voice).Name;
            return _neuralEngine.Synthesize(text, voiceName, speed);
        }
        return _proceduralEngine.Synthesize(text, voice, speed);
    }

    public float[] Synthesize(string text, string voice, float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_neuralEngine != null)
            return _neuralEngine.Synthesize(text, voice, speed);
        return _proceduralEngine.Synthesize(text, voice, speed);
    }

    public float[] Synthesize(string text, TtsSynthesisOptions options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_neuralEngine != null)
            return _neuralEngine.Synthesize(text, options);
        return _proceduralEngine.Synthesize(text, options);
    }

    public IAsyncEnumerable<ReadOnlyMemory<float>> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_neuralEngine != null)
            return _neuralEngine.SynthesizeStreamAsync(text, options, cancellationToken);
        return _proceduralEngine.SynthesizeStreamAsync(text, options, cancellationToken);
    }

    /// <summary>
    /// Synthesizes speech and writes it directly to a 24 kHz 16-bit PCM WAV file on disk.
    /// </summary>
    public void SynthesizeToFile(string text, string outputPath, KokoroVoice voice = KokoroVoice.AfHeart, float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        float[] samples = Synthesize(text, voice, speed);
        WavWriter.WritePcm16(outputPath, samples, SampleRate, channels: 1);
    }

    /// <summary>
    /// Retrieves the procedural formant voice profile definition for a given preset enum.
    /// </summary>
    public VoiceProfile GetVoiceProfile(KokoroVoice voice) => _proceduralEngine.GetVoiceProfile(voice);

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _neuralEngine?.Dispose();
            _proceduralEngine.Dispose();
        }
    }
}
