namespace Glacier.Media.Audio;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Canonical pure C# procedural Liljencrants-Fant glottal formant Text-to-Speech (TTS) synthesizer.
/// Synthesizes 24 kHz speech using physical glottal flow dynamics, control-rate biquad vocal tract
/// resonators, rule-based G2P dialect phonology (USA &amp; British RP), pitch prosody contours, and
/// coarticulation smoothing with zero external runtime dependencies or neural model weights.
/// </summary>
public sealed class ProceduralFormantTtsEngine : ISpeechSynthesizer
{
    public const int DefaultSampleRate = 24000;
    public int SampleRate => DefaultSampleRate;
    public bool IsNeural => false;
    public bool SupportsModelWeights => false;
    public string ActiveBackend => "ProceduralFormant";

    private readonly VocalTractSynthesizer _synthesizer;
    private readonly Dictionary<KokoroVoice, VoiceProfile> _voiceProfiles;
    private readonly string[] _availableVoiceNames;
    private bool _disposed;

    public IReadOnlyDictionary<KokoroVoice, VoiceProfile> VoiceProfiles => _voiceProfiles;
    public IReadOnlyCollection<string> AvailableVoices => _availableVoiceNames;

    public ProceduralFormantTtsEngine()
    {
        _synthesizer = new VocalTractSynthesizer(DefaultSampleRate);
        _voiceProfiles = InitializeVoiceProfiles();
        var names = new List<string>(_voiceProfiles.Count);
        foreach (var p in _voiceProfiles.Values) names.Add(p.Name);
        _availableVoiceNames = names.ToArray();
    }

    /// <summary>
    /// Synthesizes plain English text into 24 kHz single-channel float audio samples using procedural vocal-tract synthesis.
    /// </summary>
    public float[] Synthesize(string text, KokoroVoice voice = KokoroVoice.AfHeart, float speed = 1.0f)
    {
        return SynthesizeInternal(text, voice, speed, pitchScale: 1.0f, energyScale: 1.0f);
    }

    public float[] Synthesize(string text, string voice, float speed = 1.0f)
    {
        return SynthesizeInternal(text, ResolveVoiceByName(voice), speed, pitchScale: 1.0f, energyScale: 1.0f);
    }

    public float[] Synthesize(string text, TtsSynthesisOptions options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(text)) return Array.Empty<float>();

        var chunks = TextChunker.SplitIntoChunks(text, options.MaxChunkPhonemes);
        if (chunks.Count <= 1)
            return SynthesizeInternal(text, ResolveVoiceByName(options.Voice), options.Speed, options.PitchScale, options.EnergyScale);

        var voice = ResolveVoiceByName(options.Voice);
        var audioChunks = new List<float[]>(chunks.Count);
        foreach (string chunk in chunks)
        {
            float[] part = SynthesizeInternal(chunk, voice, options.Speed, options.PitchScale, options.EnergyScale);
            if (part.Length > 0) audioChunks.Add(part);
        }

        return TextChunker.ConcatenateWithCrossfade(audioChunks, SampleRate, options.CrossfadeMs);
    }

    public async IAsyncEnumerable<ReadOnlyMemory<float>> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text)) yield break;

        var opts = options ?? new TtsSynthesisOptions { Voice = "af_heart" };
        var voice = ResolveVoiceByName(opts.Voice);
        var chunks = TextChunker.SplitIntoChunks(text, opts.MaxChunkPhonemes);

        foreach (string chunk in chunks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] audio = await Task.Run(
                () => SynthesizeInternal(chunk, voice, opts.Speed, opts.PitchScale, opts.EnergyScale),
                cancellationToken).ConfigureAwait(false);
            if (audio.Length > 0)
                yield return audio;
        }
    }

    private float[] SynthesizeInternal(string text, KokoroVoice voice, float speed, float pitchScale, float energyScale)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text)) return Array.Empty<float>();

        var profile = GetVoiceProfile(voice);
        float scaledF0 = profile.BaseF0 * Math.Clamp(pitchScale, 0.5f, 2.0f);
        var tokens = PhonemeEngine.ConvertTextToTokens(text, profile.Accent, scaledF0, speed);
        if (tokens.Count == 0) return Array.Empty<float>();

        float[] samples = _synthesizer.Render(tokens, profile, speed);
        if (MathF.Abs(energyScale - 1.0f) > 1e-4f)
        {
            for (int i = 0; i < samples.Length; i++)
                samples[i] = Math.Clamp(samples[i] * energyScale, -1.0f, 1.0f);
        }
        return samples;
    }

    /// <summary>
    /// Synthesizes speech and writes it directly to a 24 kHz 16-bit PCM WAV file on disk.
    /// </summary>
    public void SynthesizeToFile(string text, string outputPath, KokoroVoice voice = KokoroVoice.AfHeart, float speed = 1.0f)
    {
        float[] samples = Synthesize(text, voice, speed);
        WavWriter.WritePcm16(outputPath, samples, SampleRate, 1);
    }

    /// <summary>
    /// Retrieves the procedural formant voice profile definition for a given preset enum.
    /// </summary>
    public VoiceProfile GetVoiceProfile(KokoroVoice voice)
    {
        if (_voiceProfiles.TryGetValue(voice, out var profile))
            return profile;
        return _voiceProfiles[KokoroVoice.AfHeart];
    }

    internal static KokoroVoice ResolveVoiceByName(string? voice)
    {
        if (string.IsNullOrWhiteSpace(voice)) return KokoroVoice.AfHeart;
        return voice.Trim().ToLowerInvariant() switch
        {
            "af_heart" or "heart" => KokoroVoice.AfHeart,
            "af_bella" or "bella" => KokoroVoice.AfBella,
            "af_sarah" or "sarah" => KokoroVoice.AfSarah,
            "af_sky" or "sky" or "luna" => KokoroVoice.AfSky,
            "am_adam" or "adam" or "bruno" => KokoroVoice.AmAdam,
            "am_michael" or "michael" or "jasper" => KokoroVoice.AmMichael,
            "am_echo" or "echo" => KokoroVoice.AmEcho,
            "am_eric" or "eric" or "leo" => KokoroVoice.AmEric,
            "bf_emma" or "emma" or "kiki" => KokoroVoice.BfEmma,
            "bf_isabella" or "isabella" => KokoroVoice.BfIsabella,
            "bf_alice" or "alice" or "rosie" => KokoroVoice.BfAlice,
            "bf_lily" or "lily" => KokoroVoice.BfLily,
            "bm_george" or "george" or "hugo" => KokoroVoice.BmGeorge,
            "bm_lewis" or "lewis" => KokoroVoice.BmLewis,
            "bm_daniel" or "daniel" => KokoroVoice.BmDaniel,
            "bm_fable" or "fable" => KokoroVoice.BmFable,
            _ => KokoroVoice.AfHeart
        };
    }

    private static Dictionary<KokoroVoice, VoiceProfile> InitializeVoiceProfiles()
    {
        return new Dictionary<KokoroVoice, VoiceProfile>
        {
            [KokoroVoice.AfHeart] = new VoiceProfile
            {
                Name = "af_heart", DisplayName = "Heart (US Female)", Accent = EnglishAccent.American, Gender = VoiceGender.Female,
                BaseF0 = 215.0f, PitchRange = 45.0f, FormantScale = 1.15f, Breathiness = 0.05f, JitterAmount = 0.007f, ShimmerAmount = 0.035f,
                OpenQuotient = 0.58f, Warmth = 1.05f, VibratoRate = 5.2f, VibratoDepth = 1.3f,
                Description = "Warm, melodious, and highly natural American female narrator"
            },
            [KokoroVoice.AfBella] = new VoiceProfile
            {
                Name = "af_bella", DisplayName = "Bella (US Female)", Accent = EnglishAccent.American, Gender = VoiceGender.Female,
                BaseF0 = 230.0f, PitchRange = 55.0f, FormantScale = 1.18f, Breathiness = 0.04f, JitterAmount = 0.006f, ShimmerAmount = 0.030f,
                OpenQuotient = 0.55f, Warmth = 1.02f, VibratoRate = 5.5f, VibratoDepth = 1.4f,
                Description = "Bright, clear, and engaging American female voice for conversational UI"
            },
            [KokoroVoice.AfSarah] = new VoiceProfile
            {
                Name = "af_sarah", DisplayName = "Sarah (US Female)", Accent = EnglishAccent.American, Gender = VoiceGender.Female,
                BaseF0 = 195.0f, PitchRange = 40.0f, FormantScale = 1.12f, Breathiness = 0.06f, JitterAmount = 0.008f, ShimmerAmount = 0.040f,
                OpenQuotient = 0.60f, Warmth = 1.08f, VibratoRate = 5.0f, VibratoDepth = 1.1f,
                Description = "Calm, executive, authoritative American female voice with rich chest resonance"
            },
            [KokoroVoice.AfSky] = new VoiceProfile
            {
                Name = "af_sky", DisplayName = "Sky (US Female)", Accent = EnglishAccent.American, Gender = VoiceGender.Female,
                BaseF0 = 240.0f, PitchRange = 60.0f, FormantScale = 1.20f, Breathiness = 0.045f, JitterAmount = 0.006f, ShimmerAmount = 0.028f,
                OpenQuotient = 0.54f, Warmth = 1.00f, VibratoRate = 5.6f, VibratoDepth = 1.5f,
                Description = "Light, crisp, youthful American female voice with high clarity"
            },
            [KokoroVoice.AmAdam] = new VoiceProfile
            {
                Name = "am_adam", DisplayName = "Adam (US Male)", Accent = EnglishAccent.American, Gender = VoiceGender.Male,
                BaseF0 = 112.0f, PitchRange = 30.0f, FormantScale = 0.90f, Breathiness = 0.055f, JitterAmount = 0.008f, ShimmerAmount = 0.040f,
                OpenQuotient = 0.62f, Warmth = 1.12f, VibratoRate = 4.8f, VibratoDepth = 0.9f,
                Description = "Deep, resonant broadcast baritone American male narrator"
            },
            [KokoroVoice.AmMichael] = new VoiceProfile
            {
                Name = "am_michael", DisplayName = "Michael (US Male)", Accent = EnglishAccent.American, Gender = VoiceGender.Male,
                BaseF0 = 128.0f, PitchRange = 35.0f, FormantScale = 0.94f, Breathiness = 0.045f, JitterAmount = 0.007f, ShimmerAmount = 0.035f,
                OpenQuotient = 0.59f, Warmth = 1.06f, VibratoRate = 5.0f, VibratoDepth = 1.0f,
                Description = "Clear, articulate, engaging American male voice for technology & news"
            },
            [KokoroVoice.AmEcho] = new VoiceProfile
            {
                Name = "am_echo", DisplayName = "Echo (US Male)", Accent = EnglishAccent.American, Gender = VoiceGender.Male,
                BaseF0 = 142.0f, PitchRange = 42.0f, FormantScale = 0.97f, Breathiness = 0.040f, JitterAmount = 0.006f, ShimmerAmount = 0.030f,
                OpenQuotient = 0.56f, Warmth = 1.03f, VibratoRate = 5.2f, VibratoDepth = 1.2f,
                Description = "Dynamic, friendly, youthful American male conversational voice"
            },
            [KokoroVoice.AmEric] = new VoiceProfile
            {
                Name = "am_eric", DisplayName = "Eric (US Male)", Accent = EnglishAccent.American, Gender = VoiceGender.Male,
                BaseF0 = 118.0f, PitchRange = 32.0f, FormantScale = 0.92f, Breathiness = 0.060f, JitterAmount = 0.008f, ShimmerAmount = 0.042f,
                OpenQuotient = 0.61f, Warmth = 1.10f, VibratoRate = 4.9f, VibratoDepth = 0.95f,
                Description = "Grounded, warm American male storyteller with natural cadence"
            },
            [KokoroVoice.BfEmma] = new VoiceProfile
            {
                Name = "bf_emma", DisplayName = "Emma (UK Female)", Accent = EnglishAccent.British, Gender = VoiceGender.Female,
                BaseF0 = 205.0f, PitchRange = 50.0f, FormantScale = 1.14f, Breathiness = 0.045f, JitterAmount = 0.006f, ShimmerAmount = 0.032f,
                OpenQuotient = 0.57f, Warmth = 1.04f, VibratoRate = 5.3f, VibratoDepth = 1.3f,
                Description = "Elegant, articulate British female voice with standard Received Pronunciation (RP)"
            },
            [KokoroVoice.BfIsabella] = new VoiceProfile
            {
                Name = "bf_isabella", DisplayName = "Isabella (UK Female)", Accent = EnglishAccent.British, Gender = VoiceGender.Female,
                BaseF0 = 190.0f, PitchRange = 44.0f, FormantScale = 1.11f, Breathiness = 0.055f, JitterAmount = 0.007f, ShimmerAmount = 0.036f,
                OpenQuotient = 0.59f, Warmth = 1.07f, VibratoRate = 5.1f, VibratoDepth = 1.15f,
                Description = "Refined, cultured BBC narrator British female with classic cadence"
            },
            [KokoroVoice.BfAlice] = new VoiceProfile
            {
                Name = "bf_alice", DisplayName = "Alice (UK Female)", Accent = EnglishAccent.British, Gender = VoiceGender.Female,
                BaseF0 = 218.0f, PitchRange = 52.0f, FormantScale = 1.16f, Breathiness = 0.040f, JitterAmount = 0.006f, ShimmerAmount = 0.030f,
                OpenQuotient = 0.56f, Warmth = 1.02f, VibratoRate = 5.4f, VibratoDepth = 1.35f,
                Description = "Gentle, conversational modern London / Southern English female voice"
            },
            [KokoroVoice.BfLily] = new VoiceProfile
            {
                Name = "bf_lily", DisplayName = "Lily (UK Female)", Accent = EnglishAccent.British, Gender = VoiceGender.Female,
                BaseF0 = 228.0f, PitchRange = 58.0f, FormantScale = 1.18f, Breathiness = 0.042f, JitterAmount = 0.006f, ShimmerAmount = 0.029f,
                OpenQuotient = 0.55f, Warmth = 1.01f, VibratoRate = 5.5f, VibratoDepth = 1.4f,
                Description = "Crisp, melodic, contemporary British female voice with bright presence"
            },
            [KokoroVoice.BmGeorge] = new VoiceProfile
            {
                Name = "bm_george", DisplayName = "George (UK Male)", Accent = EnglishAccent.British, Gender = VoiceGender.Male,
                BaseF0 = 104.0f, PitchRange = 28.0f, FormantScale = 0.88f, Breathiness = 0.060f, JitterAmount = 0.008f, ShimmerAmount = 0.042f,
                OpenQuotient = 0.63f, Warmth = 1.14f, VibratoRate = 4.7f, VibratoDepth = 0.85f,
                Description = "Authoritative, rich British documentary narrator with prestigious RP accent"
            },
            [KokoroVoice.BmLewis] = new VoiceProfile
            {
                Name = "bm_lewis", DisplayName = "Lewis (UK Male)", Accent = EnglishAccent.British, Gender = VoiceGender.Male,
                BaseF0 = 122.0f, PitchRange = 34.0f, FormantScale = 0.92f, Breathiness = 0.048f, JitterAmount = 0.007f, ShimmerAmount = 0.036f,
                OpenQuotient = 0.60f, Warmth = 1.08f, VibratoRate = 5.0f, VibratoDepth = 1.0f,
                Description = "Warm, articulate British storyteller male with natural conversational inflection"
            },
            [KokoroVoice.BmDaniel] = new VoiceProfile
            {
                Name = "bm_daniel", DisplayName = "Daniel (UK Male)", Accent = EnglishAccent.British, Gender = VoiceGender.Male,
                BaseF0 = 110.0f, PitchRange = 30.0f, FormantScale = 0.89f, Breathiness = 0.055f, JitterAmount = 0.008f, ShimmerAmount = 0.038f,
                OpenQuotient = 0.62f, Warmth = 1.12f, VibratoRate = 4.8f, VibratoDepth = 0.9f,
                Description = "Deep, resonant British classical orator with rich chest timbre"
            },
            [KokoroVoice.BmFable] = new VoiceProfile
            {
                Name = "bm_fable", DisplayName = "Fable (UK Male)", Accent = EnglishAccent.British, Gender = VoiceGender.Male,
                BaseF0 = 132.0f, PitchRange = 38.0f, FormantScale = 0.95f, Breathiness = 0.042f, JitterAmount = 0.006f, ShimmerAmount = 0.032f,
                OpenQuotient = 0.57f, Warmth = 1.04f, VibratoRate = 5.1f, VibratoDepth = 1.1f,
                Description = "Conversational, modern London gentleman voice with expressive cadence"
            }
        };
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
