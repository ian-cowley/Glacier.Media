namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;

/// <summary>
/// Options for native .NET 10 LTX-2 joint audio+video generation.
/// </summary>
public sealed record Ltx2GenerationOptions
{
    public int Width { get; init; } = 512;
    public int Height { get; init; } = 320;
    public float DurationSec { get; init; } = 2.0f;
    public int Fps { get; init; } = 24;
    public int NumSteps { get; init; } = 8;
    public float GuidanceScale { get; init; } = 1.0f;
    public int Seed { get; init; } = 42;
    public bool Upscale2x { get; init; } = false;
    public bool UseDistilledSchedule { get; init; } = true;
    public int MaxFrames { get; init; } = 49;
    public int PromptTokenCount { get; init; } = 8;
    public Ltx2WeightPrecision WeightPrecision { get; init; } = Ltx2WeightPrecision.Q4_K;
    public MediaDevicePreference DevicePreference { get; init; } = MediaDevicePreference.Auto;

    /// <summary>Optional 24-bit RGB first frame (<c>[FirstFrameHeight, FirstFrameWidth, 3]</c>) for I2V / FLF2V conditioning.</summary>
    public byte[]? FirstFrameRgb { get; init; }
    public int FirstFrameWidth { get; init; }
    public int FirstFrameHeight { get; init; }

    /// <summary>Optional 24-bit RGB last frame (<c>[LastFrameHeight, LastFrameWidth, 3]</c>) for FLF2V keyframe conditioning.</summary>
    public byte[]? LastFrameRgb { get; init; }
    public int LastFrameWidth { get; init; }
    public int LastFrameHeight { get; init; }

    /// <summary>Latent conditioning blend strength in <c>[0, 1]</c> applied to anchored I2V/FLF2V keyframe latents.</summary>
    public float ConditioningStrength { get; init; } = 1.0f;

    /// <summary>Opt-in Dual-Stream First-Block Cache (strictly OFF by default on 8-step distilled schedules).</summary>
    public bool EnableFirstBlockCache { get; init; } = false;

    /// <summary>Relative L1 residual drift threshold for Dual-Stream First-Block Cache.</summary>
    public float FirstBlockCacheThreshold { get; init; } = 0.05f;

    /// <summary>Optional runtime <c>.safetensors</c> LoRA path hot-swapped onto quantized base weights without re-quantizing.</summary>
    public string? LoraPath { get; init; }

    /// <summary>Additive multiplier applied to <see cref="LoraPath"/> (default <c>1.0</c>).</summary>
    public float LoraStrength { get; init; } = 1.0f;

    /// <summary>Target chunk duration in seconds for multi-chunk long-clip generation (<c>5–10 s</c> via I2V continuation).</summary>
    public float ChunkDurationSec { get; init; } = 2.0f;

    /// <summary>Raised-cosine stereo audio overlap-add crossfade duration (ms) between long-clip chunks.</summary>
    public int AudioCrossfadeMs { get; init; } = 60;

    /// <summary>Optional negative prompt encoded when <see cref="GuidanceScale"/> &gt; 1.01 for true 2-pass CFG.</summary>
    public string? NegativePrompt { get; init; }

    /// <summary>Optional variance-preserving CFG rescale factor in <c>[0, 1]</c> to prevent oversaturation (0 = disabled).</summary>
    public float CfgRescale { get; init; } = 0.0f;

    /// <summary>Runs official Lightricks Stage-2 3-step high-resolution latent refinement after <see cref="Upscale2x"/>.</summary>
    public bool EnableStage2Refinement { get; init; } = false;

    /// <summary>Scales the canonical Stage-2 sigma trajectory (<c>[0.909375, 0.725, 0.421875, 0.0]</c>) in <c>(0, 1]</c>.</summary>
    public float Stage2Strength { get; init; } = 1.0f;

    /// <summary>Optional explicit seed for Stage-2 refinement noise (defaults to <c>Seed + 1000</c>).</summary>
    public int? Stage2Seed { get; init; }

    /// <summary>Optional interleaved float PCM waveform for <c>t_audio = 0.0</c> Audio-to-Video (A2V) conditioning.</summary>
    public float[]? AudioConditioningPcm { get; init; }

    /// <summary>Sample rate (Hz) of <see cref="AudioConditioningPcm"/> (e.g. <c>16000</c>, <c>24000</c>, <c>48000</c>).</summary>
    public int AudioConditioningSampleRate { get; init; }

    /// <summary>Channel count of <see cref="AudioConditioningPcm"/> (<c>1</c> = mono, <c>2</c> = interleaved stereo).</summary>
    public int AudioConditioningChannels { get; init; }

    /// <summary>
    /// Audio conditioning strength in <c>[0, 1]</c>. At <c>&gt;= 0.999</c>, pins encoded audio latents cleanly
    /// at <c>t_audio = 0.0</c> with <c>denoise_mask_audio = 0</c> across both Stage 1 and Stage 2.
    /// </summary>
    public float AudioConditioningStrength { get; init; } = 1.0f;

    /// <summary>
    /// Official Lightricks A2V cross-modal guidance scale via <c>SKIP_A2V_CROSS_ATTN</c> in Stage 1.
    /// <c>1.0</c> disables the extra uncoupled pass; <c>3.0</c> is Lightricks' default for A2V lip-sync.
    /// </summary>
    public float ModalityGuidanceScale { get; init; } = 1.0f;

    public static Ltx2GenerationOptions Default { get; } = new();
}

/// <summary>
/// A single shot specification for multi-shot turn-taking / scripted video generation via
/// <see cref="Ltx2GenerationPipeline.GenerateScriptedVideo"/>.
/// </summary>
public sealed record Ltx2ShotSegment
{
    public required string Prompt { get; init; }
    public float DurationSec { get; init; } = 2.0f;
    public int? MaxFrames { get; init; }
    public int? Seed { get; init; }
    public string? NegativePrompt { get; init; }
    public float? GuidanceScale { get; init; }
    public float[]? AudioConditioningPcm { get; init; }
    public int AudioConditioningSampleRate { get; init; }
    public int AudioConditioningChannels { get; init; }
    public float AudioConditioningStrength { get; init; } = 1.0f;
    public float? ModalityGuidanceScale { get; init; }
    public byte[]? LastFrameRgb { get; init; }
    public int LastFrameWidth { get; init; }
    public int LastFrameHeight { get; init; }
}

/// <summary>
/// Thread-safe bounded LRU cache for prompt conditioning embeddings so repeated prompts / seed sweeps
/// pay <c>0 ms</c> encoding overhead.
/// </summary>
public sealed class Ltx2PromptEmbedCache
{
    private sealed record CacheNode(string Prompt, bool DoCfg, float[] VideoContext, float[] AudioContext);

    private readonly int _maxEntries;
    private readonly Lock _lock = new();
    private readonly Dictionary<(string Prompt, bool DoCfg), LinkedListNode<CacheNode>> _map = new();
    private readonly LinkedList<CacheNode> _lru = new();

    public int MaxEntries => _maxEntries;

    public int Count
    {
        get
        {
            lock (_lock) return _map.Count;
        }
    }

    public Ltx2PromptEmbedCache(int maxEntries = 16)
    {
        _maxEntries = Math.Max(1, maxEntries);
    }

    public bool TryGet(string prompt, bool doCfg, out float[] videoContext, out float[] audioContext)
    {
        var key = (prompt, doCfg);
        lock (_lock)
        {
            if (_map.TryGetValue(key, out var node))
            {
                _lru.Remove(node);
                _lru.AddFirst(node);
                videoContext = node.Value.VideoContext;
                audioContext = node.Value.AudioContext;
                return true;
            }
        }
        videoContext = [];
        audioContext = [];
        return false;
    }

    public void Put(string prompt, bool doCfg, float[] videoContext, float[] audioContext)
    {
        var key = (prompt, doCfg);
        lock (_lock)
        {
            if (_map.TryGetValue(key, out var existing))
            {
                _lru.Remove(existing);
                _map.Remove(key);
            }

            var node = new LinkedListNode<CacheNode>(new CacheNode(prompt, doCfg, videoContext, audioContext));
            _lru.AddFirst(node);
            _map[key] = node;

            while (_map.Count > _maxEntries && _lru.Last != null)
            {
                var tail = _lru.Last;
                _lru.RemoveLast();
                _map.Remove((tail.Value.Prompt, tail.Value.DoCfg));
            }
        }
    }
}

/// <summary>
/// Zero-Python Native AOT joint audio+video generation pipeline powered by <see cref="Ltx2DiT"/>,
/// <see cref="Ltx2Scheduler"/>, <see cref="Ltx2LatentUpsampler"/>, <see cref="Ltx2VideoVaeDecoder"/>,
/// and <see cref="Ltx2AudioVaeVocoder"/>.
/// </summary>
public sealed class Ltx2GenerationPipeline : IDisposable
{
    public Ltx2ModelConfig Config { get; }
    public Ltx2DiT DiT { get; }
    public Ltx2VideoVaeDecoder VideoDecoder { get; }
    public Ltx2LatentUpsampler Upsampler { get; }
    public Ltx2AudioVaeVocoder AudioVocoder { get; }
    public Ltx2PromptEmbedCache PromptCache { get; }

    public long LoadElapsedMilliseconds => DiT.LoadMilliseconds;
    public double LastImageEncodeMilliseconds { get; private set; }
    public double LastEncodeMilliseconds { get; private set; }
    public double LastGemmaEncodeMilliseconds { get; private set; }
    public double LastConnectorsMilliseconds { get; private set; }
    public double LastDenoiseMilliseconds { get; private set; }
    public double LastDecodeMilliseconds { get; private set; }
    public double LastVideoDecodeMilliseconds { get; private set; }
    public double LastAudioDecodeMilliseconds { get; private set; }
    public bool LastPromptCacheHit { get; private set; }
    public string ActiveBackend => DiT.ActiveBackend;
    public Ltx2WeightPrecision WeightPrecision => DiT.WeightPrecision;
    public ulong PeakStreamVramBytes => DiT.PeakStreamVramBytes;

    public bool HasTrainedDecoders => _realVideoVae != null && _realAudioVocoder != null;
    public bool HasTrainedTextEncoder => _gemma3 != null && _connectors != null;
    public bool HasTrainedImageEncoder => _realVideoVaeEncoder != null || (!string.IsNullOrWhiteSpace(_vaeDirForLazyEncoder) && Directory.Exists(_vaeDirForLazyEncoder));
    public bool HasTrainedUpscaler => _realUpscaler != null;
    public bool IsVideoVaeGpuIm2ColActive => _realVideoVae?.IsGpuIm2ColActive ?? false;
    public bool IsConnectorsGpuAccelerated => _connectors?.IsGpuAccelerated ?? false;
    public string ConnectorsBackend => _connectors?.ActiveBackend ?? "None";
    public bool IsAudioVocoderGpuAccelerated => _realAudioVocoder?.IsGpuAccelerated ?? false;
    public string AudioVocoderBackend => _realAudioVocoder?.ActiveBackend ?? "None";
    public bool IsUpscalerGpuAccelerated => _realUpscaler?.IsGpuAccelerated ?? false;
    public string UpscalerBackend => _realUpscaler?.ActiveBackend ?? "None";
    /// <summary>Default negative prompt used when <see cref="Ltx2GenerationOptions.GuidanceScale"/> &gt; 1.01 and none is provided.</summary>
    public const string DefaultNegativePrompt =
        "blurry faces, distorted anatomy, extra limbs, extra people, low quality, artifacts, noise, text, watermark";

    public double LastUpscaleMilliseconds { get; private set; }
    public double LastStage2Milliseconds { get; private set; }
    public double LastAudioEncodeMilliseconds { get; private set; }

    private readonly Ltx2Gemma3TextEncoder? _gemma3;
    private readonly Ltx2TextConnectors? _connectors;
    private readonly Ltx2RealVideoVaeDecoder? _realVideoVae;
    private readonly Ltx2RealAudioVaeVocoder? _realAudioVocoder;
    private readonly Ltx2SpatialLatentUpscaler? _realUpscaler;
    private readonly float[]? _vaeLatentsMean;
    private readonly float[]? _vaeLatentsStd;
    private Ltx2RealVideoVaeEncoder? _realVideoVaeEncoder;
    private Ltx2RealAudioVaeEncoder? _realAudioVaeEncoder;
    private readonly string? _vaeDirForLazyEncoder;
    private readonly string? _modelDirForLazyAudioEncoder;
    private readonly MediaDevicePreference _encoderDevicePreference;
    private readonly bool _ownsDiT;
    private bool _disposed;

    public Ltx2GenerationPipeline(
        Ltx2ModelConfig config,
        Ltx2DiT dit,
        Ltx2VideoVaeDecoder? videoDecoder = null,
        Ltx2LatentUpsampler? upsampler = null,
        Ltx2AudioVaeVocoder? audioVocoder = null,
        int promptCacheSize = 16,
        bool ownsDiT = true,
        Ltx2Gemma3TextEncoder? gemma3 = null,
        Ltx2TextConnectors? connectors = null,
        Ltx2RealVideoVaeDecoder? realVideoVae = null,
        Ltx2RealAudioVaeVocoder? realAudioVocoder = null,
        Ltx2RealVideoVaeEncoder? realVideoVaeEncoder = null,
        string? vaeDirForLazyEncoder = null,
        MediaDevicePreference encoderDevicePreference = MediaDevicePreference.Auto,
        Ltx2SpatialLatentUpscaler? realUpscaler = null,
        float[]? vaeLatentsMean = null,
        float[]? vaeLatentsStd = null,
        string? modelDirForLazyAudioEncoder = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(dit);
        Config = config;
        DiT = dit;
        VideoDecoder = videoDecoder ?? new Ltx2VideoVaeDecoder(config.VideoVae);
        Upsampler = upsampler ?? new Ltx2LatentUpsampler(hasTrainedWeights: realUpscaler != null);
        AudioVocoder = audioVocoder ?? new Ltx2AudioVaeVocoder(config.Vocoder);
        PromptCache = new Ltx2PromptEmbedCache(promptCacheSize);
        _ownsDiT = ownsDiT;
        _gemma3 = gemma3;
        _connectors = connectors;
        _realVideoVae = realVideoVae;
        _realAudioVocoder = realAudioVocoder;
        _realVideoVaeEncoder = realVideoVaeEncoder;
        _vaeDirForLazyEncoder = vaeDirForLazyEncoder;
        _encoderDevicePreference = encoderDevicePreference;
        _realUpscaler = realUpscaler;
        _vaeLatentsMean = vaeLatentsMean;
        _vaeLatentsStd = vaeLatentsStd;
        _modelDirForLazyAudioEncoder = modelDirForLazyAudioEncoder;
    }

    /// <summary>
    /// Opens a Hugging Face <c>Lightricks/LTX-2</c> snapshot directory using zero-copy sharded safetensors mmap,
    /// optionally fuses a distilled LoRA checkpoint in float32 prior to Q4_K/Q8_0/Q4_0/BF16 quantization,
    /// loads the real trained Gemma 3 12B text encoder, text connectors, video VAE, audio VAE, and HiFi-GAN vocoder
    /// when present on disk, and initializes the dual-stream <see cref="Ltx2DiT"/> across CUDA/HIP or CPU SIMD.
    /// </summary>
    public static Ltx2GenerationPipeline LoadFromDirectory(
        string modelDir,
        Ltx2WeightPrecision precision = Ltx2WeightPrecision.Q4_K,
        string? distilledLoraPath = null,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        int promptCacheSize = 16,
        string? slabCachePath = null,
        bool loadRealTextAndDecoders = true,
        string? gemmaCachePath = null)
        => LoadFromDirectory(
            modelDir, precision, distilledLoraPath, devicePreference, promptCacheSize,
            slabCachePath, loadRealTextAndDecoders, gemmaCachePath, fuseDistilledLora: true);

    /// <summary>
    /// Overload of <c>LoadFromDirectory</c> allowing <paramref name="fuseDistilledLora"/> = <see langword="false"/>
    /// to load un-distilled base 19B Dev weights for multi-step CFG generation.
    /// </summary>
    public static Ltx2GenerationPipeline LoadFromDirectory(
        string modelDir,
        Ltx2WeightPrecision precision,
        string? distilledLoraPath,
        MediaDevicePreference devicePreference,
        int promptCacheSize,
        string? slabCachePath,
        bool loadRealTextAndDecoders,
        string? gemmaCachePath,
        bool fuseDistilledLora)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        if (!Directory.Exists(modelDir))
            throw new DirectoryNotFoundException($"LTX-2 model directory not found: '{modelDir}'.");

        var cfg = Ltx2ModelConfig.LoadFromDirectory(modelDir);
        string txDir = Path.Combine(modelDir, "transformer");
        if (!Directory.Exists(txDir))
            throw new DirectoryNotFoundException($"LTX-2 transformer shard directory not found: '{txDir}'.");

        Ltx2DiT dit;
        if (!string.IsNullOrWhiteSpace(slabCachePath) && File.Exists(slabCachePath))
        {
            dit = Ltx2DiT.LoadFromSlabCache(cfg.Transformer, slabCachePath, precision, devicePreference);
        }
        else
        {
            string? resolvedLora = distilledLoraPath;
            if (fuseDistilledLora && string.IsNullOrWhiteSpace(resolvedLora))
            {
                string autoLora = Path.Combine(modelDir, "ltx-2-19b-distilled-lora-384.safetensors");
                if (File.Exists(autoLora))
                    resolvedLora = autoLora;
            }
            else if (!fuseDistilledLora)
            {
                resolvedLora = null;
            }

            using var store = ShardedSafetensorsStore.Open(txDir);
            using var loraStore = !string.IsNullOrWhiteSpace(resolvedLora) && File.Exists(resolvedLora)
                ? ShardedSafetensorsStore.Open(resolvedLora)
                : null;

            dit = Ltx2DiT.LoadFromStore(cfg.Transformer, store, precision, loraStore, devicePreference);
            if (!string.IsNullOrWhiteSpace(slabCachePath))
            {
                Ltx2SlabCacheFile.Save(slabCachePath, dit);
                dit.Dispose();
                dit = Ltx2DiT.LoadFromSlabCache(cfg.Transformer, slabCachePath, precision, devicePreference);
            }
        }

        Ltx2Gemma3TextEncoder? gemma3 = null;
        Ltx2TextConnectors? connectors = null;
        Ltx2RealVideoVaeDecoder? realVae = null;
        Ltx2RealAudioVaeVocoder? realAudio = null;
        Ltx2SpatialLatentUpscaler? realUpscaler = null;
        float[]? vaeLatentsMean = null;
        float[]? vaeLatentsStd = null;
        string? lazyVaeDir = null;
        if (loadRealTextAndDecoders)
        {
            string teDir = Path.Combine(modelDir, "text_encoder");
            string connDir = Path.Combine(modelDir, "connectors");
            string vaeDir = Path.Combine(modelDir, "vae");
            string aVaeDir = Path.Combine(modelDir, "audio_vae");
            string vocDir = Path.Combine(modelDir, "vocoder");
            string upDir = Path.Combine(modelDir, "latent_upsampler");

            if (Directory.Exists(teDir) && File.Exists(Path.Combine(modelDir, "tokenizer", "tokenizer.json")))
            {
                string? resolvedGemmaCache = gemmaCachePath;
                if (string.IsNullOrWhiteSpace(resolvedGemmaCache))
                    resolvedGemmaCache = Environment.GetEnvironmentVariable("GLACIER_LTX2_GEMMA_CACHE_PATH");
                if (string.IsNullOrWhiteSpace(resolvedGemmaCache) && !string.IsNullOrWhiteSpace(slabCachePath))
                {
                    string? cacheDir = Path.GetDirectoryName(Path.GetFullPath(slabCachePath));
                    if (!string.IsNullOrEmpty(cacheDir))
                        resolvedGemmaCache = Path.Combine(cacheDir, "gemma3_12b_text.gemma3q4k");
                }
                gemma3 = Ltx2Gemma3TextEncoder.LoadFromDirectory(modelDir, devicePreference, resolvedGemmaCache);
            }
            if (Directory.Exists(connDir))
                connectors = Ltx2TextConnectors.LoadFromDirectory(connDir, cfg.Connectors, devicePreference);
            if (Directory.Exists(vaeDir))
            {
                realVae = Ltx2RealVideoVaeDecoder.LoadFromDirectory(vaeDir, cfg.VideoVae, devicePreference);
                lazyVaeDir = vaeDir;
            }
            if (Directory.Exists(upDir) && File.Exists(Path.Combine(upDir, "diffusion_pytorch_model.safetensors")))
            {
                realUpscaler = Ltx2SpatialLatentUpscaler.LoadFromDirectory(upDir, devicePreference);
                if (Directory.Exists(vaeDir))
                {
                    using var vaeStatsStore = ShardedSafetensorsStore.Open(vaeDir);
                    vaeLatentsMean = vaeStatsStore.ReadAsFloat32Array("latents_mean");
                    vaeLatentsStd = vaeStatsStore.ReadAsFloat32Array("latents_std");
                }
            }
            if (Directory.Exists(aVaeDir) && Directory.Exists(vocDir))
                realAudio = Ltx2RealAudioVaeVocoder.LoadFromDirectories(aVaeDir, vocDir, cfg.AudioVae, cfg.Vocoder, devicePreference);
        }

        return new Ltx2GenerationPipeline(
            cfg, dit, promptCacheSize: promptCacheSize, ownsDiT: true,
            gemma3: gemma3, connectors: connectors, realVideoVae: realVae, realAudioVocoder: realAudio,
            vaeDirForLazyEncoder: lazyVaeDir, encoderDevicePreference: devicePreference,
            realUpscaler: realUpscaler, vaeLatentsMean: vaeLatentsMean, vaeLatentsStd: vaeLatentsStd,
            modelDirForLazyAudioEncoder: Directory.Exists(Path.Combine(modelDir, "audio_vae")) ? modelDir : null);
    }

    /// <summary>
    /// Creates a deterministic synthetic pipeline for unit, parity, and CI tests with zero external weights.
    /// </summary>
    public static Ltx2GenerationPipeline CreateSyntheticForTest(
        Ltx2ModelConfig? config = null,
        Ltx2WeightPrecision precision = Ltx2WeightPrecision.Bf16,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        int seed = 42)
    {
        var cfg = config ?? Ltx2ModelConfig.CreateTinyForTest();
        var dit = Ltx2DiT.CreateSyntheticForTest(cfg.Transformer, seed, precision, devicePreference);
        return new Ltx2GenerationPipeline(cfg, dit, ownsDiT: true);
    }

    /// <summary>
    /// Generates synchronized video frames and <c>24 kHz</c> stereo audio PCM in a single joint DiT pass.
    /// </summary>
    public VideoGenerationResult Generate(string prompt, Ltx2GenerationOptions? options = null)
        => GenerateCore(prompt, options, firstLatentCondOverride: null, out _);

    internal VideoGenerationResult GenerateCore(
        string prompt,
        Ltx2GenerationOptions? options,
        float[]? firstLatentCondOverride,
        out float[]? lastPreUpscaleLatentFrame)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(prompt))
            throw new ArgumentException("Prompt must be non-empty.", nameof(prompt));

        var opts = options ?? Ltx2GenerationOptions.Default;
        var totalSw = Stopwatch.StartNew();

        // Optional runtime LoRA hot-swap (cached by path so repeated calls pay 0 ms disk I/O)
        if (!string.IsNullOrWhiteSpace(opts.LoraPath))
        {
            if (DiT.ActiveLora == null || !string.Equals(DiT.ActiveLora.SourcePath, opts.LoraPath, StringComparison.Ordinal))
                DiT.SetLora(Ltx2LoraWeights.LoadFromSafetensors(opts.LoraPath), opts.LoraStrength);
            else
                DiT.SetLora(DiT.ActiveLora, opts.LoraStrength);
        }
        else if (DiT.ActiveLora != null && DiT.ActiveLora.SourcePath != null)
        {
            DiT.ClearLora();
        }

        int width = Ltx2Scheduler.ClampDimension(opts.Width, minVal: 64, maxVal: 1920, alignment: 32);
        int height = Ltx2Scheduler.ClampDimension(opts.Height, minVal: 64, maxVal: 1088, alignment: 32);
        int numFrames = Ltx2Scheduler.ClampNumFrames(opts.DurationSec, opts.Fps, opts.MaxFrames);
        float actualDuration = numFrames / (float)Math.Max(1, opts.Fps);

        int vFrames = Math.Max(1, (numFrames - 1) / Config.Transformer.TemporalCompression + 1);
        int vH = Math.Max(1, height / Config.Transformer.SpatialCompression);
        int vW = Math.Max(1, width / Config.Transformer.SpatialCompression);
        int aFrames = Math.Max(2, (int)MathF.Ceiling(actualDuration * Config.Transformer.AudioSamplingRate / Math.Max(1, Config.Transformer.AudioHopLength * Config.Transformer.AudioScaleFactor)));

        bool doCfg = opts.GuidanceScale > 1.01f;
        int txtTokens = Math.Max(1, opts.PromptTokenCount);

        // 1. Prompt conditioning encode (cached in bounded LRU; optional negative prompt for true 2-pass CFG)
        float[] vCtx, aCtx;
        bool cacheHit;
        double gemmaMs, connMs, encMs;
        (vCtx, aCtx, txtTokens, cacheHit, gemmaMs, connMs, encMs) = EncodeOrFetchPrompt(prompt, txtTokens, doCfg: false);
        LastPromptCacheHit = cacheHit;
        LastGemmaEncodeMilliseconds = gemmaMs;
        LastConnectorsMilliseconds = connMs;
        LastEncodeMilliseconds = encMs;

        float[]? vCtxNeg = null, aCtxNeg = null;
        int negTxtTokens = txtTokens;
        if (doCfg)
        {
            string negPrompt = string.IsNullOrWhiteSpace(opts.NegativePrompt) ? DefaultNegativePrompt : opts.NegativePrompt!;
            double nGemmaMs, nConnMs, nEncMs;
            (vCtxNeg, aCtxNeg, negTxtTokens, _, nGemmaMs, nConnMs, nEncMs) = EncodeOrFetchPrompt(negPrompt, Math.Max(1, opts.PromptTokenCount), doCfg: false);
            LastGemmaEncodeMilliseconds += nGemmaMs;
            LastConnectorsMilliseconds += nConnMs;
            LastEncodeMilliseconds += nEncMs;
        }

        // 2. Initialize joint video + audio Gaussian latents (+ optional I2V / FLF2V keyframe encoding)
        int frameLatFloats = checked(vH * vW * Config.Transformer.InChannels);
        float condStrength = Math.Clamp(opts.ConditioningStrength, 0f, 1f);
        float[]? firstCond = null;
        float[]? lastCond = null;
        LastImageEncodeMilliseconds = 0.0;

        if (firstLatentCondOverride != null && condStrength > 0f)
        {
            firstCond = firstLatentCondOverride;
            if (opts.LastFrameRgb != null)
            {
                var imgSw = Stopwatch.StartNew();
                Ltx2RealVideoVaeEncoder? enc = EnsureImageEncoder();
                byte[] rgb = ResizeRgb24Bilinear(opts.LastFrameRgb, opts.LastFrameWidth, opts.LastFrameHeight, width, height);
                lastCond = enc != null
                    ? enc.EncodeImage(rgb, width, height).LatentTHWC
                    : EncodeSyntheticKeyframe(rgb, width, height, vH, vW, Config.Transformer.InChannels);
                LastImageEncodeMilliseconds = imgSw.Elapsed.TotalMilliseconds;
            }
        }
        else if ((opts.FirstFrameRgb != null || opts.LastFrameRgb != null) && condStrength > 0f)
        {
            var imgSw = Stopwatch.StartNew();
            Ltx2RealVideoVaeEncoder? enc = EnsureImageEncoder();
            if (opts.FirstFrameRgb != null)
            {
                byte[] rgb = ResizeRgb24Bilinear(opts.FirstFrameRgb, opts.FirstFrameWidth, opts.FirstFrameHeight, width, height);
                firstCond = enc != null
                    ? enc.EncodeImage(rgb, width, height).LatentTHWC
                    : EncodeSyntheticKeyframe(rgb, width, height, vH, vW, Config.Transformer.InChannels);
            }
            if (opts.LastFrameRgb != null)
            {
                byte[] rgb = ResizeRgb24Bilinear(opts.LastFrameRgb, opts.LastFrameWidth, opts.LastFrameHeight, width, height);
                lastCond = enc != null
                    ? enc.EncodeImage(rgb, width, height).LatentTHWC
                    : EncodeSyntheticKeyframe(rgb, width, height, vH, vW, Config.Transformer.InChannels);
            }
            LastImageEncodeMilliseconds = imgSw.Elapsed.TotalMilliseconds;
        }

        var rng = new Random(opts.Seed);
        var vLatents = SampleGaussian(rng, checked(vFrames * frameLatFloats));
        var aLatents = SampleGaussian(rng, checked(aFrames * Config.Transformer.AudioInChannels));
        var vVel = new float[vLatents.Length];
        var aVel = new float[aLatents.Length];
        float[]? vVelUncond = doCfg ? new float[vLatents.Length] : null;
        float[]? aVelUncond = doCfg ? new float[aLatents.Length] : null;
        bool doMod = opts.ModalityGuidanceScale > 1.01f;
        float[]? vVelNoA2v = doMod ? new float[vLatents.Length] : null;
        float[]? aVelNoA2v = doMod ? new float[aLatents.Length] : null;

        // Optional Audio-to-Video (A2V) conditioning: encode PCM into normalized audio latents
        // and pin at t_audio = 0.0 (denoise_mask_audio = 0) when strength >= 0.999.
        float aCondStrength = Math.Clamp(opts.AudioConditioningStrength, 0f, 1f);
        float[]? audioCond = null;
        LastAudioEncodeMilliseconds = 0.0;
        if (opts.AudioConditioningPcm is { Length: > 0 } && aCondStrength > 0f)
        {
            if (opts.AudioConditioningSampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(options), "AudioConditioningSampleRate must be positive when AudioConditioningPcm is provided.");
            if (opts.AudioConditioningChannels <= 0)
                throw new ArgumentOutOfRangeException(nameof(options), "AudioConditioningChannels must be positive when AudioConditioningPcm is provided.");

            var aEncSw = Stopwatch.StartNew();
            audioCond = EncodeAudioConditioning(
                opts.AudioConditioningPcm,
                opts.AudioConditioningSampleRate,
                opts.AudioConditioningChannels,
                aFrames,
                Config.Transformer.AudioInChannels);
            LastAudioEncodeMilliseconds = aEncSw.Elapsed.TotalMilliseconds;
        }
        bool exactCleanAudio = audioCond != null && aCondStrength >= 0.999f;
        float[]? audioEps = (audioCond != null && !exactCleanAudio) ? (float[])aLatents.Clone() : null;

        // Official LTX-2 per-token t=0.0 conditioning: when condStrength >= 0.999, keep conditioned
        // frames 100% CLEAN from Step 0 onward with AdaLN timestep t=0.0 and zero Euler update
        // (denoise_mask = 0). Partial strength (< 0.999) uses Repaint decay fallback.
        bool exactCleanPrefix = firstCond != null && condStrength >= 0.999f;
        bool exactCleanSuffix = lastCond != null && vFrames > 1 && condStrength >= 0.999f;
        int condPrefixFrames = exactCleanPrefix ? 1 : 0;
        int condSuffixFrames = exactCleanSuffix ? 1 : 0;

        float[]? firstEps = (firstCond != null && !exactCleanPrefix) ? ExtractFrame(vLatents, 0, frameLatFloats) : null;
        float[]? lastEps = (lastCond != null && vFrames > 1 && !exactCleanSuffix) ? ExtractFrame(vLatents, vFrames - 1, frameLatFloats) : null;

        float[] sigmas = Ltx2Scheduler.BuildSigmas(opts.NumSteps, vFrames * vH * vW, Config.Scheduler, opts.UseDistilledSchedule);
        int totalSteps = sigmas.Length - 1;

        if (exactCleanPrefix)
            CopyFrame(firstCond!, vLatents, 0, frameLatFloats);
        else if (firstCond != null)
            ApplyKeyframeConditioning(vLatents, 0, firstCond, firstEps!, frameLatFloats, condStrength, sigmas[0], stepIdx: -1, totalSteps);

        if (exactCleanSuffix)
            CopyFrame(lastCond!, vLatents, vFrames - 1, frameLatFloats);
        else if (lastCond != null && vFrames > 1)
            ApplyKeyframeConditioning(vLatents, vFrames - 1, lastCond, lastEps!, frameLatFloats, condStrength, sigmas[0], stepIdx: -1, totalSteps);

        if (exactCleanAudio)
            Array.Copy(audioCond!, 0, aLatents, 0, Math.Min(audioCond!.Length, aLatents.Length));
        else if (audioCond != null)
            ApplyKeyframeConditioning(aLatents, 0, audioCond, audioEps!, aLatents.Length, aCondStrength, sigmas[0], stepIdx: -1, totalSteps);

        // 3. Flow-matching Euler denoising loop
        var denoiseSw = Stopwatch.StartNew();
        DiT.BeginDenoisingSchedule(
            totalSteps,
            enableFirstBlockCache: (doCfg || exactCleanAudio || doMod) ? false : (opts.EnableFirstBlockCache ? true : null),
            threshold: opts.FirstBlockCacheThreshold);
        for (int s = 0; s < totalSteps; s++)
        {
            PredictGuidedVelocity(
                vLatents, vFrames, vH, vW,
                aLatents, aFrames,
                sigmas[s],
                vCtx, txtTokens, aCtx, txtTokens,
                vCtxNeg, negTxtTokens, aCtxNeg, negTxtTokens,
                opts.GuidanceScale, opts.CfgRescale,
                vVel, aVel, vVelUncond, aVelUncond,
                condPrefixFrames, condSuffixFrames,
                condAudioClean: exactCleanAudio,
                modalityGuidanceScale: opts.ModalityGuidanceScale,
                vVelNoA2v: vVelNoA2v,
                aVelNoA2v: aVelNoA2v);

            Ltx2Scheduler.EulerStep(vLatents, vVel, sigmas[s], sigmas[s + 1]);
            if (!exactCleanAudio)
                Ltx2Scheduler.EulerStep(aLatents, aVel, sigmas[s], sigmas[s + 1]); // denoise_mask_audio = 0 when exact A2V active

            if (exactCleanPrefix)
                CopyFrame(firstCond!, vLatents, 0, frameLatFloats); // denoise_mask = 0
            else if (firstCond != null)
                ApplyKeyframeConditioning(vLatents, 0, firstCond, firstEps!, frameLatFloats, condStrength, sigmas[s + 1], s, totalSteps);

            if (exactCleanSuffix)
                CopyFrame(lastCond!, vLatents, vFrames - 1, frameLatFloats); // denoise_mask = 0
            else if (lastCond != null && vFrames > 1)
                ApplyKeyframeConditioning(vLatents, vFrames - 1, lastCond, lastEps!, frameLatFloats, condStrength, sigmas[s + 1], s, totalSteps);

            if (audioCond != null && !exactCleanAudio)
                ApplyKeyframeConditioning(aLatents, 0, audioCond, audioEps!, aLatents.Length, aCondStrength, sigmas[s + 1], s, totalSteps);
        }
        LastDenoiseMilliseconds = denoiseSw.Elapsed.TotalMilliseconds;

        // Capture pre-upscaled tail latent frame for drift-free latent-space continuation
        lastPreUpscaleLatentFrame = vFrames > 0 ? ExtractFrame(vLatents, vFrames - 1, frameLatFloats) : null;

        // 4. Optional 2x spatial latent upscale + video/audio decoding
        var decSw = Stopwatch.StartNew();
        int outW = width;
        int outH = height;
        float[] finalVLatents = vLatents;
        int decVH = vH;
        int decVW = vW;
        LastUpscaleMilliseconds = 0.0;
        if (opts.Upscale2x)
        {
            var upSw = Stopwatch.StartNew();
            int latCh = Config.Transformer.InChannels;
            if (_realUpscaler != null)
            {
                if (_vaeLatentsMean != null && _vaeLatentsStd != null && _vaeLatentsMean.Length >= latCh && _vaeLatentsStd.Length >= latCh)
                {
                    float scale = MathF.Max(1e-6f, Config.VideoVae.ScalingFactor);
                    float invScale = 1f / scale;
                    var denorm = new float[vLatents.Length];
                    int totalPos = vFrames * vH * vW;
                    for (int p = 0; p < totalPos; p++)
                    {
                        int off = p * latCh;
                        for (int ch = 0; ch < latCh; ch++)
                            denorm[off + ch] = vLatents[off + ch] * _vaeLatentsStd[ch] * invScale + _vaeLatentsMean[ch];
                    }
                    float[] upDenorm = _realUpscaler.Upsample2x(denorm, vFrames, vH, vW, latCh);
                    int upPos = vFrames * (vH * 2) * (vW * 2);
                    finalVLatents = new float[upDenorm.Length];
                    for (int p = 0; p < upPos; p++)
                    {
                        int off = p * latCh;
                        for (int ch = 0; ch < latCh; ch++)
                            finalVLatents[off + ch] = (upDenorm[off + ch] - _vaeLatentsMean[ch]) * scale / MathF.Max(1e-6f, _vaeLatentsStd[ch]);
                    }
                }
                else
                {
                    finalVLatents = _realUpscaler.Upsample2x(vLatents, vFrames, vH, vW, latCh);
                }
            }
            else
            {
                finalVLatents = Upsampler.Upsample2x(vLatents, vFrames, vH, vW, latCh);
            }
            LastUpscaleMilliseconds = upSw.Elapsed.TotalMilliseconds;
            decVH = vH * 2;
            decVW = vW * 2;
            outW = width * 2;
            outH = height * 2;
        }

        // 4b. Official Lightricks Stage-2 high-resolution latent refinement (3 distilled steps @ 2x spatial latent grid)
        LastStage2Milliseconds = 0.0;
        if (opts.EnableStage2Refinement && opts.Upscale2x)
        {
            var s2Sw = Stopwatch.StartNew();
            int latCh = Config.Transformer.InChannels;
            int s2FrameFloats = checked(decVH * decVW * latCh);
            float[] s2Sigmas = Ltx2Scheduler.BuildStage2Sigmas(opts.Stage2Strength);
            int s2Steps = s2Sigmas.Length - 1;
            float s0 = s2Sigmas[0];

            var s2Rng = new Random(opts.Stage2Seed ?? unchecked(opts.Seed + 1000));
            float[] vNoise = SampleGaussian(s2Rng, finalVLatents.Length);
            float[] aNoise = SampleGaussian(s2Rng, aLatents.Length);
            float oneMinusS0 = 1f - s0;
            for (int i = 0; i < finalVLatents.Length; i++)
                finalVLatents[i] = oneMinusS0 * finalVLatents[i] + s0 * vNoise[i];
            if (exactCleanAudio)
            {
                Array.Copy(audioCond!, 0, aLatents, 0, Math.Min(audioCond!.Length, aLatents.Length));
            }
            else if (audioCond != null)
            {
                for (int i = 0; i < aLatents.Length; i++)
                    aLatents[i] = oneMinusS0 * aLatents[i] + s0 * aNoise[i];
                ApplyKeyframeConditioning(aLatents, 0, audioCond, aNoise, aLatents.Length, aCondStrength, s0, stepIdx: -1, s2Steps);
            }
            else
            {
                for (int i = 0; i < aLatents.Length; i++)
                    aLatents[i] = oneMinusS0 * aLatents[i] + s0 * aNoise[i];
            }

            float[]? s2FirstCond = null, s2LastCond = null;
            if ((opts.FirstFrameRgb != null || opts.LastFrameRgb != null) && condStrength >= 0.999f)
            {
                Ltx2RealVideoVaeEncoder? enc = EnsureImageEncoder();
                if (opts.FirstFrameRgb != null)
                {
                    byte[] rgbHd = ResizeRgb24Bilinear(opts.FirstFrameRgb, opts.FirstFrameWidth, opts.FirstFrameHeight, outW, outH);
                    s2FirstCond = enc != null
                        ? enc.EncodeImage(rgbHd, outW, outH).LatentTHWC
                        : EncodeSyntheticKeyframe(rgbHd, outW, outH, decVH, decVW, latCh);
                }
                if (opts.LastFrameRgb != null && vFrames > 1)
                {
                    byte[] rgbHd = ResizeRgb24Bilinear(opts.LastFrameRgb, opts.LastFrameWidth, opts.LastFrameHeight, outW, outH);
                    s2LastCond = enc != null
                        ? enc.EncodeImage(rgbHd, outW, outH).LatentTHWC
                        : EncodeSyntheticKeyframe(rgbHd, outW, outH, decVH, decVW, latCh);
                }
            }

            int s2Pref = s2FirstCond != null ? 1 : 0;
            int s2Suff = s2LastCond != null ? 1 : 0;
            if (s2FirstCond != null) CopyFrame(s2FirstCond, finalVLatents, 0, s2FrameFloats);
            if (s2LastCond != null) CopyFrame(s2LastCond, finalVLatents, vFrames - 1, s2FrameFloats);

            var s2VVel = new float[finalVLatents.Length];
            var s2AVel = new float[aLatents.Length];
            float[]? s2VVelUncond = doCfg ? new float[finalVLatents.Length] : null;
            float[]? s2AVelUncond = doCfg ? new float[aLatents.Length] : null;

            // Keep FBCache strictly OFF for the 3-step high-res Stage-2 refinement schedule
            DiT.BeginDenoisingSchedule(s2Steps, enableFirstBlockCache: false, threshold: opts.FirstBlockCacheThreshold);
            for (int s = 0; s < s2Steps; s++)
            {
                PredictGuidedVelocity(
                    finalVLatents, vFrames, decVH, decVW,
                    aLatents, aFrames,
                    s2Sigmas[s],
                    vCtx, txtTokens, aCtx, txtTokens,
                    vCtxNeg, negTxtTokens, aCtxNeg, negTxtTokens,
                    opts.GuidanceScale, opts.CfgRescale,
                    s2VVel, s2AVel, s2VVelUncond, s2AVelUncond,
                    s2Pref, s2Suff,
                    condAudioClean: exactCleanAudio);

                Ltx2Scheduler.EulerStep(finalVLatents, s2VVel, s2Sigmas[s], s2Sigmas[s + 1]);
                if (!exactCleanAudio)
                    Ltx2Scheduler.EulerStep(aLatents, s2AVel, s2Sigmas[s], s2Sigmas[s + 1]); // denoise_mask_audio = 0 when exact A2V active

                if (s2FirstCond != null) CopyFrame(s2FirstCond, finalVLatents, 0, s2FrameFloats);
                if (s2LastCond != null) CopyFrame(s2LastCond, finalVLatents, vFrames - 1, s2FrameFloats);
                if (audioCond != null && !exactCleanAudio)
                    ApplyKeyframeConditioning(aLatents, 0, audioCond, aNoise, aLatents.Length, aCondStrength, s2Sigmas[s + 1], s, s2Steps);
            }
            LastStage2Milliseconds = s2Sw.Elapsed.TotalMilliseconds;
        }

        bool overlapDecode = _realVideoVae != null && _realAudioVocoder != null &&
                             !string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_OVERLAP_DECODE"), "1", StringComparison.Ordinal) &&
                             !OperatingSystem.IsMacOS(); // Metal shares a single non-concurrent command-buffer queue in pipeline

        List<byte[]> frames;
        float[] audioPcm = [];
        if (overlapDecode)
        {
            double audioMs = 0.0;
            var audioTask = System.Threading.Tasks.Task.Run(() =>
            {
                var aSw = Stopwatch.StartNew();
                float[] pcm = _realAudioVocoder!.Decode(aLatents, aFrames, Config.Transformer.AudioInChannels);
                audioMs = aSw.Elapsed.TotalMilliseconds;
                return pcm;
            });

            var vDecSw = Stopwatch.StartNew();
            try
            {
                frames = _realVideoVae!.Decode(finalVLatents, vFrames, decVH, decVW, Config.Transformer.InChannels);
                LastVideoDecodeMilliseconds = vDecSw.Elapsed.TotalMilliseconds;
            }
            finally
            {
                audioPcm = audioTask.GetAwaiter().GetResult();
                LastAudioDecodeMilliseconds = audioMs;
            }
        }
        else
        {
            var vDecSw = Stopwatch.StartNew();
            frames = _realVideoVae != null
                ? _realVideoVae.Decode(finalVLatents, vFrames, decVH, decVW, Config.Transformer.InChannels)
                : VideoDecoder.Decode(finalVLatents, vFrames, decVH, decVW, Config.Transformer.InChannels, numFrames, outW, outH);
            LastVideoDecodeMilliseconds = vDecSw.Elapsed.TotalMilliseconds;

            var aDecSw = Stopwatch.StartNew();
            audioPcm = _realAudioVocoder != null
                ? _realAudioVocoder.Decode(aLatents, aFrames, Config.Transformer.AudioInChannels)
                : AudioVocoder.Decode(aLatents, aFrames, Config.Transformer.AudioInChannels, actualDuration);
            LastAudioDecodeMilliseconds = aDecSw.Elapsed.TotalMilliseconds;
        }
        int outSampleRate = _realAudioVocoder?.SampleRate ?? AudioVocoder.SampleRate;
        int outChannels = _realAudioVocoder?.Channels ?? AudioVocoder.Channels;
        LastDecodeMilliseconds = decSw.Elapsed.TotalMilliseconds;

        return new VideoGenerationResult(
            frames,
            outW,
            outH,
            opts.Fps,
            totalSw.ElapsedMilliseconds,
            prompt,
            CameraMotion.Static,
            audioPcm,
            outSampleRate,
            outChannels);
    }

    /// <summary>
    /// Generates a seamless <c>5–10 s</c> (<c>121+</c> frame) joint audio+video clip by chaining overlapping
    /// <c>~2.0 s</c> (<c>49f</c>) chunks via last-frame I2V conditioning and raised-cosine stereo audio overlap-add
    /// crossfading, avoiding quadratic DiT self-attention OOM on <c>12 GB</c> GPUs.
    /// </summary>
    public VideoGenerationResult GenerateLongVideo(
        string prompt,
        Ltx2GenerationOptions? options = null,
        CancellationToken cancellationToken = default,
        IProgress<(int Chunk, int TotalChunks)>? progress = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
        ObjectDisposedException.ThrowIf(_disposed, this);

        var opts = options ?? Ltx2GenerationOptions.Default;
        int fps = Math.Max(1, opts.Fps);
        float targetDuration = Math.Max(0.25f, opts.DurationSec);
        int chunkMaxFrames = Math.Max(9, opts.MaxFrames);
        int targetTotalFrames = Math.Max(1, (int)MathF.Round(targetDuration * fps) + 1);
        float chunkDur = Math.Clamp(opts.ChunkDurationSec, 0.5f, 4.0f);
        int chunkFrames = Ltx2Scheduler.ClampNumFrames(chunkDur, fps, chunkMaxFrames);

        if (targetTotalFrames <= chunkFrames)
            return Generate(prompt, opts);

        var totalSw = Stopwatch.StartNew();
        int stepFrames = Math.Max(1, chunkFrames - 1); // 1-frame I2V anchor overlap
        int totalChunks = (targetTotalFrames - 1 + stepFrames - 1) / stepFrames;

        var stitchedFrames = new List<byte[]>(targetTotalFrames);
        float[]? stitchedAudio = null;
        int audioSampleRate = _realAudioVocoder?.SampleRate ?? AudioVocoder.SampleRate;
        int audioChannels = _realAudioVocoder?.Channels ?? AudioVocoder.Channels;
        int crossfadeFramesPerCh = Math.Max(0, (int)((long)Math.Clamp(opts.AudioCrossfadeMs, 0, 500) * audioSampleRate / 1000L));
        int outW = opts.Upscale2x ? opts.Width * 2 : opts.Width;
        int outH = opts.Upscale2x ? opts.Height * 2 : opts.Height;

        byte[]? prevLastRgb = opts.FirstFrameRgb;
        int prevW = opts.FirstFrameWidth;
        int prevH = opts.FirstFrameHeight;

        for (int ci = 0; ci < totalChunks; ci++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            progress?.Report((ci + 1, totalChunks));

            // Continuation chunks anchor strictly from the previous chunk's exact final RGB frame
            // via single-frame causal VAE EncodeImage (T_lat=1 matches LTX-2 frame-0 receptive field!)
            // with official t=0.0 clean conditioning (ConditioningStrength = 1.0, denoise_mask = 0).
            var chunkOpts = opts with
            {
                DurationSec = (chunkFrames - 1) / (float)fps,
                MaxFrames = chunkMaxFrames,
                Seed = unchecked(opts.Seed + ci),
                ConditioningStrength = ci == 0 ? opts.ConditioningStrength : 1.0f,
                FirstFrameRgb = prevLastRgb,
                FirstFrameWidth = prevW,
                FirstFrameHeight = prevH,
                LastFrameRgb = ci == totalChunks - 1 ? opts.LastFrameRgb : null,
                LastFrameWidth = ci == totalChunks - 1 ? opts.LastFrameWidth : 0,
                LastFrameHeight = ci == totalChunks - 1 ? opts.LastFrameHeight : 0,
            };

            VideoGenerationResult seg = Generate(prompt, chunkOpts);
            outW = seg.Width;
            outH = seg.Height;
            audioSampleRate = seg.AudioSampleRate;
            audioChannels = seg.AudioChannels;

            int startIdx = ci == 0 ? 0 : 1; // Drop duplicated I2V anchor frame on continuation chunks
            for (int fi = startIdx; fi < seg.Frames.Count && stitchedFrames.Count < targetTotalFrames; fi++)
                stitchedFrames.Add(seg.Frames[fi]);

            if (seg.Frames.Count > 0)
            {
                prevLastRgb = seg.Frames[^1];
                prevW = seg.Width;
                prevH = seg.Height;
            }

            if (seg.AudioSamples != null && seg.AudioSamples.Length > 0)
            {
                stitchedAudio = stitchedAudio == null
                    ? (float[])seg.AudioSamples.Clone()
                    : CrossfadeAppendAudio(stitchedAudio, seg.AudioSamples, crossfadeFramesPerCh, audioChannels);
            }
        }

        // Trim audio to match stitched video duration cleanly
        if (stitchedAudio != null)
        {
            long desiredSamples = (long)MathF.Round((stitchedFrames.Count / (float)fps) * audioSampleRate) * audioChannels;
            if (desiredSamples > 0 && stitchedAudio.Length > desiredSamples)
                Array.Resize(ref stitchedAudio, (int)desiredSamples);
        }

        return new VideoGenerationResult(
            stitchedFrames,
            outW,
            outH,
            fps,
            totalSw.ElapsedMilliseconds,
            prompt,
            CameraMotion.Static,
            stitchedAudio ?? [],
            audioSampleRate,
            audioChannels);
    }

    /// <summary>Async wrapper around <see cref="GenerateLongVideo"/>.</summary>
    public System.Threading.Tasks.Task<VideoGenerationResult> GenerateLongVideoAsync(
        string prompt,
        Ltx2GenerationOptions? options = null,
        CancellationToken cancellationToken = default,
        IProgress<(int Chunk, int TotalChunks)>? progress = null) =>
        System.Threading.Tasks.Task.Run(() => GenerateLongVideo(prompt, options, cancellationToken, progress), cancellationToken);

    /// <summary>
    /// Generates a multi-shot scripted video (e.g. two-actor turn-taking dialogue) where each
    /// <see cref="Ltx2ShotSegment"/> specifies its own prompt, duration, seed, and optional A2V audio slice.
    /// Chained seamlessly via exact <c>t = 0.0</c> last-frame I2V anchoring and raised-cosine audio crossfading.
    /// </summary>
    public VideoGenerationResult GenerateScriptedVideo(
        IReadOnlyList<Ltx2ShotSegment> shots,
        Ltx2GenerationOptions? baseOptions = null,
        CancellationToken cancellationToken = default,
        IProgress<(int Shot, int TotalShots)>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(shots);
        if (shots.Count == 0)
            throw new ArgumentException("At least one shot segment is required.", nameof(shots));
        ObjectDisposedException.ThrowIf(_disposed, this);

        var opts = baseOptions ?? Ltx2GenerationOptions.Default;
        int fps = Math.Max(1, opts.Fps);
        var totalSw = Stopwatch.StartNew();

        var stitchedFrames = new List<byte[]>();
        float[]? stitchedAudio = null;
        int audioSampleRate = _realAudioVocoder?.SampleRate ?? AudioVocoder.SampleRate;
        int audioChannels = _realAudioVocoder?.Channels ?? AudioVocoder.Channels;
        int crossfadeFramesPerCh = Math.Max(0, (int)((long)Math.Clamp(opts.AudioCrossfadeMs, 0, 500) * audioSampleRate / 1000L));
        int outW = opts.Upscale2x ? opts.Width * 2 : opts.Width;
        int outH = opts.Upscale2x ? opts.Height * 2 : opts.Height;

        byte[]? prevLastRgb = opts.FirstFrameRgb;
        int prevW = opts.FirstFrameWidth;
        int prevH = opts.FirstFrameHeight;
        var promptParts = new List<string>(shots.Count);

        for (int ci = 0; ci < shots.Count; ci++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Ltx2ShotSegment shot = shots[ci] ?? throw new ArgumentException($"Shot segment at index {ci} is null.", nameof(shots));
            if (string.IsNullOrWhiteSpace(shot.Prompt))
                throw new ArgumentException($"Shot segment at index {ci} must have a non-empty prompt.", nameof(shots));

            progress?.Report((ci + 1, shots.Count));
            promptParts.Add(shot.Prompt);

            int maxF = Math.Max(9, shot.MaxFrames ?? opts.MaxFrames);
            int shotFrames = Ltx2Scheduler.ClampNumFrames(Math.Max(0.1f, shot.DurationSec), fps, maxF);
            bool hasShotLast = shot.LastFrameRgb != null;
            bool isLast = ci == shots.Count - 1;

            var shotOpts = opts with
            {
                DurationSec = (shotFrames - 1) / (float)fps,
                MaxFrames = maxF,
                Seed = shot.Seed ?? unchecked(opts.Seed + ci),
                NegativePrompt = shot.NegativePrompt ?? opts.NegativePrompt,
                GuidanceScale = shot.GuidanceScale ?? opts.GuidanceScale,
                ModalityGuidanceScale = shot.ModalityGuidanceScale ?? opts.ModalityGuidanceScale,
                ConditioningStrength = ci == 0 ? opts.ConditioningStrength : 1.0f,
                FirstFrameRgb = prevLastRgb,
                FirstFrameWidth = prevW,
                FirstFrameHeight = prevH,
                LastFrameRgb = hasShotLast ? shot.LastFrameRgb : (isLast ? opts.LastFrameRgb : null),
                LastFrameWidth = hasShotLast ? shot.LastFrameWidth : (isLast ? opts.LastFrameWidth : 0),
                LastFrameHeight = hasShotLast ? shot.LastFrameHeight : (isLast ? opts.LastFrameHeight : 0),
                AudioConditioningPcm = shot.AudioConditioningPcm,
                AudioConditioningSampleRate = shot.AudioConditioningPcm != null ? shot.AudioConditioningSampleRate : 0,
                AudioConditioningChannels = shot.AudioConditioningPcm != null ? shot.AudioConditioningChannels : 0,
                AudioConditioningStrength = shot.AudioConditioningStrength,
            };

            VideoGenerationResult seg = Generate(shot.Prompt, shotOpts);
            outW = seg.Width;
            outH = seg.Height;
            audioSampleRate = seg.AudioSampleRate;
            audioChannels = seg.AudioChannels;

            int startIdx = ci == 0 ? 0 : 1; // Drop duplicated I2V anchor frame
            for (int fi = startIdx; fi < seg.Frames.Count; fi++)
                stitchedFrames.Add(seg.Frames[fi]);

            if (seg.Frames.Count > 0)
            {
                prevLastRgb = seg.Frames[^1];
                prevW = seg.Width;
                prevH = seg.Height;
            }

            if (seg.AudioSamples != null && seg.AudioSamples.Length > 0)
            {
                stitchedAudio = stitchedAudio == null
                    ? (float[])seg.AudioSamples.Clone()
                    : CrossfadeAppendAudio(stitchedAudio, seg.AudioSamples, crossfadeFramesPerCh, audioChannels);
            }
        }

        if (stitchedAudio != null)
        {
            long desiredSamples = (long)MathF.Round((stitchedFrames.Count / (float)fps) * audioSampleRate) * audioChannels;
            if (desiredSamples > 0 && stitchedAudio.Length > desiredSamples)
                Array.Resize(ref stitchedAudio, (int)desiredSamples);
        }

        return new VideoGenerationResult(
            stitchedFrames,
            outW,
            outH,
            fps,
            totalSw.ElapsedMilliseconds,
            string.Join(" | ", promptParts),
            CameraMotion.Static,
            stitchedAudio ?? [],
            audioSampleRate,
            audioChannels);
    }

    /// <summary>Async wrapper around <see cref="GenerateScriptedVideo"/>.</summary>
    public System.Threading.Tasks.Task<VideoGenerationResult> GenerateScriptedVideoAsync(
        IReadOnlyList<Ltx2ShotSegment> shots,
        Ltx2GenerationOptions? baseOptions = null,
        CancellationToken cancellationToken = default,
        IProgress<(int Shot, int TotalShots)>? progress = null) =>
        System.Threading.Tasks.Task.Run(() => GenerateScriptedVideo(shots, baseOptions, cancellationToken, progress), cancellationToken);

    /// <summary>
    /// Raised-cosine overlap-add crossfade for interleaved stereo/mono PCM chunks.
    /// </summary>
    public static float[] CrossfadeAppendAudio(float[] first, float[] second, int crossfadeFramesPerChannel, int channels)
    {
        ArgumentNullException.ThrowIfNull(first);
        ArgumentNullException.ThrowIfNull(second);
        int ch = Math.Max(1, channels);
        int firstFrames = first.Length / ch;
        int secondFrames = second.Length / ch;
        int fade = Math.Clamp(crossfadeFramesPerChannel, 0, Math.Min(firstFrames, secondFrames));
        if (fade == 0)
        {
            var cat = new float[first.Length + second.Length];
            Array.Copy(first, 0, cat, 0, first.Length);
            Array.Copy(second, 0, cat, first.Length, second.Length);
            return cat;
        }

        int fadeSamples = fade * ch;
        int outLen = first.Length + second.Length - fadeSamples;
        var outPcm = new float[outLen];
        int headLen = first.Length - fadeSamples;
        Array.Copy(first, 0, outPcm, 0, headLen);

        for (int i = 0; i < fade; i++)
        {
            float t = (i + 0.5f) / fade;
            // Raised-cosine equal-power-ish smooth transition: w1 + w2 == 1.0
            float w2 = 0.5f - 0.5f * MathF.Cos(MathF.PI * t);
            float w1 = 1f - w2;
            int fOff = headLen + i * ch;
            int sOff = i * ch;
            for (int c = 0; c < ch; c++)
                outPcm[fOff + c] = first[fOff + c] * w1 + second[sOff + c] * w2;
        }

        Array.Copy(second, fadeSamples, outPcm, first.Length, second.Length - fadeSamples);
        return outPcm;
    }

    private (float[] VCtx, float[] ACtx, int SeqLen, bool CacheHit, double GemmaMs, double ConnMs, double TotalMs) EncodeOrFetchPrompt(
        string prompt, int requestedTokens, bool doCfg)
    {
        if (PromptCache.TryGet(prompt, doCfg, out float[] vCtx, out float[] aCtx))
            return (vCtx, aCtx, vCtx.Length / Math.Max(1, Config.Transformer.CaptionChannels), true, 0.0, 0.0, 0.0);

        var encSw = Stopwatch.StartNew();
        double gemmaMs = 0.0, connMs = 0.0;
        int seqLen = Math.Max(1, requestedTokens);
        if (_gemma3 != null && _connectors != null)
        {
            seqLen = Math.Max(128, ((requestedTokens + 127) / 128) * 128);
            var gemmaSw = Stopwatch.StartNew();
            var (hiddenStates, attnMask) = _gemma3.Encode(prompt, seqLen);
            gemmaMs = gemmaSw.Elapsed.TotalMilliseconds;
            var connSw = Stopwatch.StartNew();
            (vCtx, aCtx) = _connectors.Forward(hiddenStates, seqLen, attnMask, leftPadded: true);
            connMs = connSw.Elapsed.TotalMilliseconds;
        }
        else
        {
            vCtx = EncodeDeterministicPrompt(prompt, seqLen, Config.Transformer.CaptionChannels, salt: 11);
            aCtx = EncodeDeterministicPrompt(prompt, seqLen, Config.Transformer.CaptionChannels, salt: 29);
        }
        PromptCache.Put(prompt, doCfg, vCtx, aCtx);
        return (vCtx, aCtx, seqLen, false, gemmaMs, connMs, encSw.Elapsed.TotalMilliseconds);
    }

    private void PredictGuidedVelocity(
        ReadOnlySpan<float> vLatents, int vFrames, int vH, int vW,
        ReadOnlySpan<float> aLatents, int aFrames,
        float sigma,
        ReadOnlySpan<float> vCtx, int vTxtTok, ReadOnlySpan<float> aCtx, int aTxtTok,
        ReadOnlySpan<float> vCtxNeg, int vNegTok, ReadOnlySpan<float> aCtxNeg, int aNegTok,
        float guidanceScale, float cfgRescale,
        Span<float> vVelOut, Span<float> aVelOut,
        float[]? vVelUncond, float[]? aVelUncond,
        int condPrefixFrames, int condSuffixFrames,
        bool condAudioClean = false,
        float modalityGuidanceScale = 1.0f,
        float[]? vVelNoA2v = null,
        float[]? aVelNoA2v = null)
    {
        bool doCfg = guidanceScale > 1.01f && vVelUncond != null && aVelUncond != null && vCtxNeg.Length > 0;
        bool doMod = modalityGuidanceScale > 1.01f && vVelNoA2v != null && aVelNoA2v != null;
        if (!doCfg && !doMod)
        {
            DiT.PredictVelocity(vLatents, vFrames, vH, vW, aLatents, aFrames, sigma, vCtx, vTxtTok, aCtx, aTxtTok, vVelOut, aVelOut, condPrefixFrames, condSuffixFrames, condAudioClean, skipA2vCrossAttn: false);
            return;
        }

        if (doCfg)
            DiT.PredictVelocity(vLatents, vFrames, vH, vW, aLatents, aFrames, sigma, vCtxNeg, vNegTok, aCtxNeg, aNegTok, vVelUncond!, aVelUncond!, condPrefixFrames, condSuffixFrames, condAudioClean, skipA2vCrossAttn: false);

        DiT.PredictVelocity(vLatents, vFrames, vH, vW, aLatents, aFrames, sigma, vCtx, vTxtTok, aCtx, aTxtTok, vVelOut, aVelOut, condPrefixFrames, condSuffixFrames, condAudioClean, skipA2vCrossAttn: false);

        if (doMod)
            DiT.PredictVelocity(vLatents, vFrames, vH, vW, aLatents, aFrames, sigma, vCtx, vTxtTok, aCtx, aTxtTok, vVelNoA2v!, aVelNoA2v!, condPrefixFrames, condSuffixFrames, condAudioClean, skipA2vCrossAttn: true);

        if (doCfg && doMod)
        {
            float modW = modalityGuidanceScale - 1.0f;
            float[] vCondRef = vVelOut.ToArray();
            for (int i = 0; i < vVelOut.Length; i++)
            {
                float c = vCondRef[i];
                vVelOut[i] = vVelUncond![i] + guidanceScale * (c - vVelUncond[i]) + modW * (c - vVelNoA2v![i]);
            }
            if (cfgRescale > 0f)
                RescaleVelocity(vVelOut, vCondRef, cfgRescale);
            CombineCfg(aVelOut, aVelUncond!, guidanceScale, cfgRescale);
        }
        else if (doCfg)
        {
            CombineCfg(vVelOut, vVelUncond!, guidanceScale, cfgRescale);
            CombineCfg(aVelOut, aVelUncond!, guidanceScale, cfgRescale);
        }
        else
        {
            float modW = modalityGuidanceScale - 1.0f;
            if (cfgRescale > 0f)
            {
                float[] vCondRef = vVelOut.ToArray();
                for (int i = 0; i < vVelOut.Length; i++)
                    vVelOut[i] = vCondRef[i] + modW * (vCondRef[i] - vVelNoA2v![i]);
                RescaleVelocity(vVelOut, vCondRef, cfgRescale);
            }
            else
            {
                for (int i = 0; i < vVelOut.Length; i++)
                    vVelOut[i] += modW * (vVelOut[i] - vVelNoA2v![i]);
            }
        }
    }

    private static void CombineCfg(Span<float> condOut, ReadOnlySpan<float> uncond, float guidanceScale, float cfgRescale)
    {
        int n = condOut.Length;
        if (cfgRescale <= 0f)
        {
            for (int i = 0; i < n; i++)
                condOut[i] = uncond[i] + guidanceScale * (condOut[i] - uncond[i]);
            return;
        }

        float[] condRef = condOut.ToArray();
        for (int i = 0; i < n; i++)
            condOut[i] = uncond[i] + guidanceScale * (condRef[i] - uncond[i]);
        RescaleVelocity(condOut, condRef, cfgRescale);
    }

    private static void RescaleVelocity(Span<float> guidedOut, ReadOnlySpan<float> condRef, float cfgRescale)
    {
        int n = guidedOut.Length;
        double sumCond = 0, sumCondSq = 0, sumCfg = 0, sumCfgSq = 0;
        for (int i = 0; i < n; i++)
        {
            float c = condRef[i];
            float g = guidedOut[i];
            sumCond += c; sumCondSq += (double)c * c;
            sumCfg += g; sumCfgSq += (double)g * g;
        }
        double stdCond = Math.Sqrt(Math.Max(0.0, sumCondSq / Math.Max(1, n) - Math.Pow(sumCond / Math.Max(1, n), 2)));
        double stdCfg = Math.Sqrt(Math.Max(1e-12, sumCfgSq / Math.Max(1, n) - Math.Pow(sumCfg / Math.Max(1, n), 2)));
        float scale = (float)(stdCond / stdCfg);
        float mix = Math.Clamp(cfgRescale, 0f, 1f);
        for (int i = 0; i < n; i++)
            guidedOut[i] = guidedOut[i] * (1f - mix) + (guidedOut[i] * scale) * mix;
    }

    private float[] EncodeAudioConditioning(
        ReadOnlySpan<float> interleavedPcm,
        int sampleRate,
        int channels,
        int targetAudioLatentFrames,
        int audioLatentChannels)
    {
        Ltx2RealAudioVaeEncoder? enc = EnsureAudioEncoder();
        if (enc != null)
            return enc.EncodeAudio(interleavedPcm, sampleRate, channels, targetAudioLatentFrames);

        if (!string.IsNullOrWhiteSpace(_modelDirForLazyAudioEncoder) && _realAudioVocoder != null)
            throw new InvalidOperationException($"Failed to load Ltx2RealAudioVaeEncoder from '{_modelDirForLazyAudioEncoder}'.");

        return EncodeSyntheticAudioLatents(interleavedPcm, sampleRate, channels, targetAudioLatentFrames, audioLatentChannels);
    }

    private Ltx2RealAudioVaeEncoder? EnsureAudioEncoder()
    {
        if (_realAudioVaeEncoder != null) return _realAudioVaeEncoder;
        if (string.IsNullOrWhiteSpace(_modelDirForLazyAudioEncoder)) return null;
        _realAudioVaeEncoder = Ltx2RealAudioVaeEncoder.TryLoad(_modelDirForLazyAudioEncoder, _encoderDevicePreference);
        return _realAudioVaeEncoder;
    }

    private static float[] EncodeSyntheticAudioLatents(
        ReadOnlySpan<float> interleavedPcm,
        int sampleRate,
        int channels,
        int targetAudioLatentFrames,
        int audioLatentChannels)
    {
        var outLat = new float[checked(targetAudioLatentFrames * audioLatentChannels)];
        int ch = Math.Max(1, channels);
        int totalFrames = interleavedPcm.Length / ch;
        if (totalFrames <= 0 || targetAudioLatentFrames <= 0 || audioLatentChannels <= 0)
            return outLat;

        _ = sampleRate;
        for (int t = 0; t < targetAudioLatentFrames; t++)
        {
            int s0 = (int)((long)t * totalFrames / targetAudioLatentFrames);
            int s1 = Math.Max(s0 + 1, (int)((long)(t + 1) * totalFrames / targetAudioLatentFrames));
            s1 = Math.Min(s1, totalFrames);
            double sum = 0.0, sumSq = 0.0;
            int cnt = 0;
            for (int i = s0; i < s1; i++)
            {
                for (int c = 0; c < ch; c++)
                {
                    float v = interleavedPcm[i * ch + c];
                    sum += v;
                    sumSq += (double)v * v;
                    cnt++;
                }
            }
            float mean = cnt > 0 ? (float)(sum / cnt) : 0f;
            float rms = cnt > 0 ? (float)Math.Sqrt(sumSq / cnt) : 0f;
            int rowOff = t * audioLatentChannels;
            for (int k = 0; k < audioLatentChannels; k++)
                outLat[rowOff + k] = (k & 1) == 0 ? mean : rms;
        }
        return outLat;
    }

    private Ltx2RealVideoVaeEncoder? EnsureImageEncoder()
    {
        if (_realVideoVaeEncoder != null) return _realVideoVaeEncoder;
        if (string.IsNullOrWhiteSpace(_vaeDirForLazyEncoder) || !Directory.Exists(_vaeDirForLazyEncoder)) return null;
        _realVideoVaeEncoder = Ltx2RealVideoVaeEncoder.LoadFromDirectory(_vaeDirForLazyEncoder, Config.VideoVae, _encoderDevicePreference);
        return _realVideoVaeEncoder;
    }

    private static void CopyFrame(float[] condFrame, float[] latents, int frameIndex, int frameFloats)
    {
        int len = Math.Min(frameFloats, condFrame.Length);
        Array.Copy(condFrame, 0, latents, frameIndex * frameFloats, len);
    }

    private static float[] ExtractFrame(float[] latents, int frameIndex, int frameFloats)
    {
        var copy = new float[frameFloats];
        Array.Copy(latents, frameIndex * frameFloats, copy, 0, frameFloats);
        return copy;
    }

    private static void ApplyKeyframeConditioning(
        float[] latents,
        int frameIndex,
        float[] condFrame,
        float[] epsFrame,
        int frameFloats,
        float strength,
        float sigmaNext,
        int stepIdx,
        int totalSteps)
    {
        int off = frameIndex * frameFloats;
        int len = Math.Min(frameFloats, Math.Min(condFrame.Length, epsFrame.Length));
        float s = Math.Clamp(strength, 0f, 1f);
        if (s <= 0f) return;

        // Flow-matching Repaint trajectory clamping: x_target = (1 - sigmaNext) * cond + sigmaNext * eps0.
        // At full strength (>= 0.999), clamp across every step so sigmaNext == 0 lands exactly on condFrame.
        // For partial strength, leave the final 2 clean steps unconstrained so the DiT harmonizes frame 0
        // with frames 1..T-1 without compounding high-frequency ringing across multi-chunk continuations.
        if (s < 0.999f && totalSteps >= 3 && stepIdx >= totalSteps - 2)
            return;

        float c1 = 1f - sigmaNext;
        float c0 = sigmaNext;
        float inv = 1f - s;
        for (int i = 0; i < len; i++)
        {
            float target = c1 * condFrame[i] + c0 * epsFrame[i];
            latents[off + i] = s >= 0.999f ? target : latents[off + i] * inv + target * s;
        }
    }

    private static byte[] ResizeRgb24Bilinear(byte[] src, int srcW, int srcH, int dstW, int dstH)
    {
        if (srcW == dstW && srcH == dstH && src.Length == dstW * dstH * 3)
            return src;
        if (srcW <= 0 || srcH <= 0)
            throw new ArgumentException("Source frame dimensions must be positive.");

        var dst = new byte[checked(dstW * dstH * 3)];
        float sxScale = srcW / (float)dstW;
        float syScale = srcH / (float)dstH;
        for (int y = 0; y < dstH; y++)
        {
            float fy = (y + 0.5f) * syScale - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, srcH - 1);
            int y1 = Math.Clamp(y0 + 1, 0, srcH - 1);
            float wy = Math.Clamp(fy - y0, 0f, 1f);
            for (int x = 0; x < dstW; x++)
            {
                float fx = (x + 0.5f) * sxScale - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, srcW - 1);
                int x1 = Math.Clamp(x0 + 1, 0, srcW - 1);
                float wx = Math.Clamp(fx - x0, 0f, 1f);
                int o = (y * dstW + x) * 3;
                int i00 = (y0 * srcW + x0) * 3, i01 = (y0 * srcW + x1) * 3;
                int i10 = (y1 * srcW + x0) * 3, i11 = (y1 * srcW + x1) * 3;
                for (int c = 0; c < 3; c++)
                {
                    float top = src[i00 + c] * (1f - wx) + src[i01 + c] * wx;
                    float bot = src[i10 + c] * (1f - wx) + src[i11 + c] * wx;
                    dst[o + c] = (byte)Math.Clamp((int)MathF.Round(top * (1f - wy) + bot * wy), 0, 255);
                }
            }
        }
        return dst;
    }

    private static float[] EncodeSyntheticKeyframe(byte[] rgb, int width, int height, int vH, int vW, int channels)
    {
        var outLat = new float[checked(vH * vW * channels)];
        for (int yi = 0; yi < vH; yi++)
        {
            int sy = Math.Clamp((yi * height) / Math.Max(1, vH), 0, height - 1);
            for (int xi = 0; xi < vW; xi++)
            {
                int sx = Math.Clamp((xi * width) / Math.Max(1, vW), 0, width - 1);
                int p = (sy * width + sx) * 3;
                float r = (rgb[p] / 255f) * 2f - 1f;
                float g = (rgb[p + 1] / 255f) * 2f - 1f;
                float b = (rgb[p + 2] / 255f) * 2f - 1f;
                int o = (yi * vW + xi) * channels;
                for (int c = 0; c < channels; c++)
                    outLat[o + c] = (c % 3) switch { 0 => r, 1 => g, _ => b };
            }
        }
        return outLat;
    }

    private static float[] SampleGaussian(Random rng, int count)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-7, rng.NextDouble());
            double u2 = rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            arr[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2));
            if (i + 1 < count)
                arr[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2));
        }
        return arr;
    }

    private static float[] EncodeDeterministicPrompt(string prompt, int tokens, int dim, int salt)
    {
        var outArr = new float[checked(tokens * dim)];
        uint hash = 2166136261u ^ (uint)salt;
        foreach (char ch in prompt)
        {
            hash ^= ch;
            hash *= 16777619u;
        }
        for (int i = 0; i < outArr.Length; i++)
        {
            hash ^= (uint)(i * 2654435761u);
            hash *= 16777619u;
            outArr[i] = ((hash & 0xFFFF) / 32768f - 1f) * 0.25f;
        }
        return outArr;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _gemma3?.Dispose();
        _connectors?.Dispose();
        _realVideoVae?.Dispose();
        _realVideoVaeEncoder?.Dispose();
        _realAudioVaeEncoder?.Dispose();
        _realAudioVocoder?.Dispose();
        _realUpscaler?.Dispose();
        if (_ownsDiT)
            DiT.Dispose();
    }
}
