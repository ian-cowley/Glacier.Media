namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Security;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Unified pure-C# .NET 10 neural Text-to-Speech (TTS) engine executing StyleTTS 2 / KittenTTS Nano / Kokoro-82M v1.0
/// (ALBERT / PL-BERT transformer, dual-path Text Encoder, Duration/F0/N Predictor, and iSTFTNet HiFi-GAN Generator).
/// Supports streaming sentence/clause synthesis with equal-power OLA crossfade, voice blending, F0 pitch scaling,
/// F32/F16/BF16 weights, and WeightNorm fusion with zero external native dependencies.
/// </summary>
public sealed class KittenTtsEngine : ISpeechSynthesizer
{
    private readonly KittenVoiceStore _voiceStore;
    private readonly KittenConfig _config;

    private readonly AlbertEncoder _albert;
    private readonly KittenTextEncoder _textEncoder;
    private readonly KittenPredictor _predictor;
    private readonly KittenDecoder _decoder;

    private bool _disposed;

    public int SampleRate => _config.SampleRate;
    public bool IsNeural => true;
    public string ActiveBackend => "CpuSimd";
    public KittenConfig Config => _config;
    public IReadOnlyCollection<string> AvailableVoices => _voiceStore.AvailableVoices;

    public KittenTtsEngine(string modelPath, string voicesPath, string? configPath = null)
        : this(
            modelPath,
            voicesPath,
            !string.IsNullOrEmpty(configPath) && File.Exists(configPath)
                ? KittenConfig.Load(configPath)
                : KittenConfig.Default)
    {
    }

    public KittenTtsEngine(string modelPath, string voicesPath, KittenConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"KittenTTS model file not found: {modelPath}", modelPath);
        if (!File.Exists(voicesPath))
            throw new FileNotFoundException($"KittenTTS voices file not found: {voicesPath}", voicesPath);

        _config = config;

        KittenVoiceStore? voiceStore = null;
        try
        {
            // Eagerly load all model weights and immediately close the memory-mapped file handle
            using var modelFile = SafetensorsFile.Open(modelPath);
            voiceStore = KittenVoiceStore.Load(voicesPath, allowHalfPrecision: _config.AllowHalfPrecisionWeights);

            _albert = new AlbertEncoder(modelFile, _config);
            _textEncoder = new KittenTextEncoder(modelFile, _config);
            _predictor = new KittenPredictor(modelFile, _config);
            _decoder = new KittenDecoder(modelFile, _config);
            _voiceStore = voiceStore;
        }
        catch
        {
            voiceStore?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Attempts to create <see cref="KittenTtsEngine"/> by searching default repository and application model paths.
    /// </summary>
    public static KittenTtsEngine CreateDefault(string? baseDir = null)
    {
        baseDir ??= AppContext.BaseDirectory;
        string cwd = Directory.GetCurrentDirectory();
        string[] searchPaths =
        {
            baseDir,
            Path.Combine(baseDir, "models", "kitten"),
            Path.Combine(baseDir, "..", "..", "..", "..", "models", "kitten"),
            Path.Combine(baseDir, "..", "..", "..", "..", "..", "Glacier.Inference", "models", "kitten"),
            Path.Combine(baseDir, "..", "..", "..", "..", "..", "..", "Glacier.Inference", "models", "kitten"),
            Path.Combine(cwd, "models", "kitten"),
            Path.Combine(cwd, "..", "models", "kitten"),
            Path.Combine(cwd, "Glacier.Inference", "models", "kitten"),
            Path.Combine(cwd, "..", "Glacier.Inference", "models", "kitten")
        };

        string? foundModel = null;
        string? foundVoices = null;
        string? foundConfig = null;

        foreach (var dir in searchPaths)
        {
            try
            {
                var full = Path.GetFullPath(dir);
                string m = Path.Combine(full, "kitten-nano.safetensors");
                string v = Path.Combine(full, "kitten-voices.safetensors");
                string c = Path.Combine(full, "config.json");

                if (File.Exists(m) && File.Exists(v))
                {
                    foundModel = m;
                    foundVoices = v;
                    if (File.Exists(c)) foundConfig = c;
                    break;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException or SecurityException)
            {
                GlacierDiagnostics.LogWarning($"Skipped KittenTTS search path '{dir}': {ex.Message}", ex);
            }
        }

        if (foundModel == null || foundVoices == null)
        {
            throw new FileNotFoundException(
                "Could not locate KittenTTS model files (kitten-nano.safetensors, kitten-voices.safetensors). " +
                "Ensure they exist in models/kitten/ or Glacier.Inference/models/kitten/.");
        }

        return new KittenTtsEngine(foundModel, foundVoices, foundConfig);
    }

    /// <summary>
    /// Registers a custom voice style vector or length-bucket matrix.
    /// </summary>
    public void RegisterVoice(string voiceName, float[] styleData)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _voiceStore.RegisterVoice(voiceName, styleData);
    }

    /// <summary>
    /// Synthesizes 24 kHz audio from input English text, automatically chunking long utterances below ALBERT's
    /// 512-token limit with smooth cosine-squared overlap-add crossfade.
    /// </summary>
    public float[] Synthesize(string text, string voice = "bella", float speed = 1.0f)
    {
        return Synthesize(text, new TtsSynthesisOptions { Voice = voice, Speed = speed });
    }

    /// <summary>
    /// Synthesizes 24 kHz audio with full prosody, pitch, energy, voice-blending, and chunking controls.
    /// </summary>
    public float[] Synthesize(string text, TtsSynthesisOptions options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(text))
            return Array.Empty<float>();

        int maxPhonemes = Math.Min(options.MaxChunkPhonemes, Math.Max(24, _albert.MaxPos - 4));
        var chunks = TextChunker.SplitIntoChunks(text, maxPhonemes);
        if (chunks.Count == 0)
            return Array.Empty<float>();

        if (chunks.Count == 1)
            return SynthesizeSingleChunk(chunks[0], options);

        var audioChunks = new List<float[]>(chunks.Count);
        foreach (string chunk in chunks)
        {
            float[] part = SynthesizeSingleChunk(chunk, options);
            if (part.Length > 0) audioChunks.Add(part);
        }

        return TextChunker.ConcatenateWithCrossfade(audioChunks, SampleRate, options.CrossfadeMs);
    }

    /// <summary>
    /// Streams synthesized 24 kHz audio chunks sentence-by-sentence / clause-by-clause for low Time-To-First-Audio (TTFA).
    /// </summary>
    public async IAsyncEnumerable<ReadOnlyMemory<float>> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            yield break;

        var opts = options ?? new TtsSynthesisOptions();
        int maxPhonemes = Math.Min(opts.MaxChunkPhonemes, Math.Max(24, _albert.MaxPos - 4));
        var chunks = TextChunker.SplitIntoChunks(text, maxPhonemes);

        foreach (string chunk in chunks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] audio = await Task.Run(() => SynthesizeSingleChunk(chunk, opts), cancellationToken).ConfigureAwait(false);
            if (audio.Length > 0)
                yield return audio;
        }
    }

    private float[] SynthesizeSingleChunk(string text, TtsSynthesisOptions options)
    {
        string normalized = KittenTextPreprocess.Normalize(EnsurePunctuation(text));
        if (string.IsNullOrWhiteSpace(normalized))
            return Array.Empty<float>();

        bool britishRp = KittenPhonemizer.IsBritishVoice(options.Voice, options.Locale);
        string phonemes = KittenPhonemizer.Phonemize(normalized, britishRp);
        int[] tokenIds = KittenPhonemeMap.Map(phonemes);
        if (tokenIds.Length == 0)
            return Array.Empty<float>();

        // Index voice style by phoneme length (matching StyleTTS2 / Kokoro-82M) or blended style vector
        int styleBucket = _config.IndexVoiceByPhonemeLength
            ? Math.Max(0, tokenIds.Length - 2)
            : normalized.Length;

        float[]? blendedStyle = options.VoiceBlend is { Count: > 0 }
            ? _voiceStore.BlendVoices(options.VoiceBlend, styleBucket)
            : null;
        ReadOnlySpan<float> style = blendedStyle != null
            ? blendedStyle
            : _voiceStore.GetStyle(options.Voice, styleBucket);

        // 1. ALBERT Transformer forward pass -> [seqLen, OutputDim]
        float[] bertOut = _albert.Forward(tokenIds);

        // 2. Text Encoder forward pass -> (lstmFeatures [seqLen, HiddenDim+StyleHalf], cnnFeatures [HiddenDim, seqLen])
        var (lstmFeatures, cnnFeatures) = _textEncoder.Forward(bertOut, tokenIds, style);

        // 3. Predictor forward pass -> (durations, sharedLstmOut, f0, nAmp)
        float effectiveSpeed = options.Speed * _config.GetSpeedPrior(options.Voice);
        var (durations, _, f0, nAmp) = _predictor.Forward(lstmFeatures, style, effectiveSpeed);

        // Optional pitch modulation (F0 scale)
        if (MathF.Abs(options.PitchScale - 1.0f) > 1e-4f)
        {
            float pScale = Math.Clamp(options.PitchScale, 0.5f, 2.0f);
            for (int i = 0; i < f0.Length; i++)
            {
                if (f0[i] > 10.0f) f0[i] *= pScale;
            }
        }

        // 4. Duration expansion for CNN features: [HiddenDim, seqLen] -> [HiddenDim, totalFrames]
        int hiddenDim = _textEncoder.HiddenDim;
        int totalFrames = 0;
        foreach (int d in durations) totalFrames += d;
        if (totalFrames == 0) totalFrames = 1;

        using var expandedCnnBuf = AudioScratchPool.Rent(hiddenDim * totalFrames);
        Span<float> expandedCnn = expandedCnnBuf.Span;
        int frameIdx = 0;
        for (int s = 0; s < tokenIds.Length; s++)
        {
            int d = durations[s];
            for (int r = 0; r < d; r++)
            {
                int outT = frameIdx++;
                for (int c = 0; c < hiddenDim; c++)
                    expandedCnn[c * totalFrames + outT] = cnnFeatures[c * tokenIds.Length + s];
            }
        }

        // 5. Decoder + iSTFTNet Generator forward pass -> 24 kHz audio waveform
        return _decoder.Forward(expandedCnn, expandedCnn, f0, nAmp, style, options.EnergyScale);
    }

    /// <summary>
    /// Synthesizes text to a 16-bit PCM WAV file.
    /// </summary>
    public void SynthesizeToFile(string text, string outputPath, string voice = "bella", float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var samples = Synthesize(text, voice, speed);
        var dir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            Directory.CreateDirectory(dir);

        WavWriter.WritePcm16(outputPath, samples, SampleRate);
    }

    /// <summary>
    /// Synthesizes text and returns 16-bit PCM WAV file bytes via <see cref="WavWriter.ToPcm16Bytes"/>.
    /// </summary>
    public byte[] SynthesizeToWavBytes(string text, string voice = "bella", float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var samples = Synthesize(text, voice, speed);
        return WavWriter.ToPcm16Bytes(samples, SampleRate, channels: 1);
    }

    private static string EnsurePunctuation(string text)
    {
        string trimmed = text.Trim();
        if (trimmed.Length == 0) return trimmed;
        char last = trimmed[^1];
        if (last != '.' && last != '!' && last != '?' && last != ',' && last != ';' && last != ':')
            return trimmed + ".";
        return trimmed;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _voiceStore.Dispose();
            _disposed = true;
        }
    }
}
