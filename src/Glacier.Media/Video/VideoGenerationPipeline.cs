namespace Glacier.Media.Video;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Media.Image;
using Glacier.Media.Image.Flux;
using Glacier.Media.Video.Wan;

/// <summary>
/// Configuration options for Wan 2.1 video diffusion generation, Image-to-Video (I2V),
/// and First-Last-Frame (FLF2V) trajectories in <see cref="VideoGenerationPipeline"/>.
/// </summary>
public sealed record VideoGenerationOptions
{
    public const string DefaultNegativePrompt = "blurry, distorted, deformed, low quality, cartoon, static, bad anatomy";

    /// <summary>Numerical Flow-Matching ODE solver (default: 1-NFE/step <see cref="FlowSolverKind.UniPc2M"/>).</summary>
    public FlowSolverKind Solver { get; init; } = FlowSolverKind.UniPc2M;

    /// <summary>Classifier-Free Guidance strategy (Standard CFG, CFG-Zero*, or APG).</summary>
    public FlowGuidanceMode GuidanceMode { get; init; } = FlowGuidanceMode.CfgZeroStar;

    /// <summary>Options when <see cref="GuidanceMode"/> is <see cref="FlowGuidanceMode.CfgZeroStar"/>.</summary>
    public CfgZeroStarOptions CfgZeroStar { get; init; } = CfgZeroStarOptions.Default;

    /// <summary>Options when <see cref="GuidanceMode"/> is <see cref="FlowGuidanceMode.AdaptiveProjectedGuidance"/>.</summary>
    public ApgOptions Apg { get; init; } = ApgOptions.Default;

    /// <summary>Optional training-free DiT step accelerator (FirstBlockCache, TeaCache, or TaylorSeer).</summary>
    public DiTStepForecasterOptions? Forecaster { get; init; }

    /// <summary>Flow-matching timestep shift (Wan 2.1 default: 3.0 for 480p, 5.0 for 720p).</summary>
    public float TimeShift { get; init; } = 3.0f;

    /// <summary>Negative prompt used when guidance scale &gt; 1.0.</summary>
    public string NegativePrompt { get; init; } = DefaultNegativePrompt;

    /// <summary>Evicts resident WanDiT GPU weights before tiled 3D VAE decoding to preserve 8 GB WDDM VRAM headroom.</summary>
    public bool EvictDiTBeforeVaeDecode { get; init; } = true;

    /// <summary>Enables RIFLEx (ICML 2025) intrinsic temporal RoPE extrapolation when latent frames exceed trained length.</summary>
    public bool EnableRiflexExtrapolation { get; init; } = true;

    /// <summary>Native trained temporal latent length of Wan 2.1 (21 latent frames = 81 video frames).</summary>
    public int RiflexTrainedTemporalLength { get; init; } = 21;

    /// <summary>RIFLEx safety factor <c>s in (0, 1)</c> preventing temporal phase wraparound.</summary>
    public float RiflexSafetyFactor { get; init; } = 0.9f;

    /// <summary>SDEdit Flow-Matching denoising strength in (0, 1] for I2V / FLF2V (lower preserves more of the source frames).</summary>
    public float Strength { get; init; } = 0.75f;

    /// <summary>Re-anchors known clean start (I2V) and end (FLF2V) latent frames along the rectified-flow path on every step.</summary>
    public bool AnchorConditionedFrames { get; init; } = true;

    /// <summary>Forces 36-channel Wan I2V mask-concatenation tensor assembly when calling custom/I2V backbones.</summary>
    public bool ForceI2v36ChannelMaskConcat { get; init; }

    /// <summary>Padded text conditioning token sequence length (Wan 2.1 standard: 512).</summary>
    public int TextSequenceLength { get; init; } = 512;

    public static VideoGenerationOptions Default { get; } = new();
}

/// <summary>
/// Velocity predictor delegate for <see cref="VideoGenerationPipeline.RunFlowMatchingTrajectory"/>.
/// </summary>
public delegate void VideoVelocityPredictor(
    ReadOnlySpan<float> latents,
    int temporalLatentFrames,
    int latentH,
    int latentW,
    float timestep,
    ReadOnlySpan<float> textContext,
    int numTxtTokens,
    Span<float> velocityOut,
    DiTStepForecaster? stepForecaster,
    int forecasterStreamIndex);

/// <summary>
/// End-to-End Generative Video Production Pipeline powered by Wan2.1 Spatio-Temporal Diffusion Transformer GGUF weights,
/// T5-XXL or Plato's Key LLM prompt conditioning (<see cref="IPromptConditioningProvider"/>),
/// real 3D Causal VAE Encoder &amp; Decoder (<see cref="Wan3DVaeEncoder"/> / <see cref="Wan3DVaeDecoder"/>),
/// higher-order Flow-Matching ODE solvers (DPM++2M / UniPC-2M), CFG-Zero* / APG guidance,
/// TeaCache / TaylorSeer step forecasting, RIFLEx temporal RoPE extrapolation, and zero-dependency export (APNG, GIF, AVI, Y4M).
/// </summary>
public sealed class VideoGenerationPipeline : IDisposable
{
    public const int WanT2vInputChannels = 16;
    public const int WanI2vInputChannels = 36; // 16 noisy + 4 binary mask + 16 VAE-encoded conditioning latents

    private readonly WanDiT? _wanDit;
    private readonly FluxT5Encoder? _t5Encoder;
    private readonly IPromptConditioningProvider? _conditioningProvider;
    private readonly bool _ownsConditioningProvider;
    private readonly string? _resolvedWanVaePath;
    private readonly int _latentChannels;
    private readonly int _detectedModelInputChannels;
    private Wan3DVaeEncoder? _wanVaeEncoder;
#pragma warning disable GLACIER_EXP001
    private readonly Lazy<SpatioTemporalDiT> _ditLazy;
    private readonly TemporalLatentVaeDecoder _vae;
#pragma warning restore GLACIER_EXP001
    private bool _disposed;

    public WanDiT? WanDiT => _wanDit;
    public FluxT5Encoder? T5Encoder => _t5Encoder;
    public IPromptConditioningProvider? ConditioningProvider => _conditioningProvider;
    public Wan3DVaeEncoder? WanVaeEncoder => _wanVaeEncoder;
    public bool HasWanVaeEncoder => _wanVaeEncoder != null || (!string.IsNullOrEmpty(_resolvedWanVaePath) && File.Exists(_resolvedWanVaePath));
    public int DetectedModelInputChannels => _detectedModelInputChannels;
    public bool SupportsNativeI2vMaskConcat => _detectedModelInputChannels == WanI2vInputChannels;
    public bool IsProceduralDiTInitialized => _ditLazy.IsValueCreated;
    public VideoRoPE? LastTemporalRoPE { get; private set; }

    [Experimental("GLACIER_EXP001")]
    public SpatioTemporalDiT DiT => _ditLazy.Value;

    [Experimental("GLACIER_EXP001")]
    public TemporalLatentVaeDecoder VAE => _vae;

    public string ActiveBackend => (_wanDit != null && _wanDit.IsGpuAccelerated) ? _wanDit.ActiveBackend : "Cpu";
    public Exception? FallbackException { get; private set; }

#pragma warning disable GLACIER_EXP001
    public VideoGenerationPipeline(
        string? modelPath = null,
        string? t5Path = null,
        string? vaePath = null,
        int numLayers = 3,
        int hiddenDim = SpatioTemporalDiT.DefaultHiddenDim,
        int numHeads = SpatioTemporalDiT.DefaultNumHeads,
        int latentChannels = SpatioTemporalDiT.DefaultLatentChannels,
        IPromptConditioningProvider? conditioningProvider = null,
        bool ownsConditioningProvider = false)
    {
        _latentChannels = latentChannels;
        _conditioningProvider = conditioningProvider;
        _ownsConditioningProvider = ownsConditioningProvider;

        // Lazy-allocate the 64 MB procedural SpatioTemporalDiT ONLY if explicitly accessed via the experimental DiT property
        _ditLazy = new Lazy<SpatioTemporalDiT>(() => new SpatioTemporalDiT(numLayers, hiddenDim, numHeads, latentChannels));

        string? resolvedWanVae = vaePath ?? FindModelFile("wan_2.1_vae.safetensors");
        Wan3DVaeDecoder? wanVae = null;
        if (!string.IsNullOrEmpty(resolvedWanVae) && File.Exists(resolvedWanVae))
        {
            _resolvedWanVaePath = resolvedWanVae;
            try
            {
                wanVae = Wan3DVaeDecoder.Open(resolvedWanVae, enableGpu: true);
                GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] Loaded Wan 2.1 3D Causal VAE Decoder: {Path.GetFileName(resolvedWanVae)}");
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"[GLACIER VIDEO] Wan 3D VAE load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                FallbackException ??= ex;
                wanVae = null;
            }
        }

        string? resolvedFluxVae = (wanVae == null) ? (vaePath ?? FindModelFile("ae.safetensors")) : null;
        FluxVaeDecoder? neuralVae = null;
        if (!string.IsNullOrEmpty(resolvedFluxVae) && File.Exists(resolvedFluxVae))
        {
            try
            {
                neuralVae = FluxVaeDecoder.Open(resolvedFluxVae, enableGpu: true);
                GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] Loaded Neural VAE Decoder: {Path.GetFileName(resolvedFluxVae)} on GPU");
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"[GLACIER VIDEO] Neural VAE load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                FallbackException ??= ex;
            }
        }
        _vae = new TemporalLatentVaeDecoder(latentChannels, neuralVae, wanVae);

        string? resolvedModel = modelPath ?? FindModelFile("Wan2.1-T2V-1.3B-Q4_K_M.gguf");
        _detectedModelInputChannels = WanT2vInputChannels;
        if (!string.IsNullOrEmpty(resolvedModel) && File.Exists(resolvedModel))
        {
            _detectedModelInputChannels = DetectModelInputChannels(resolvedModel);
            try
            {
                _wanDit = WanDiT.Open(resolvedModel, enableGpu: true);
                string mode = _wanDit.IsGpuAccelerated
                    ? $"{_wanDit.GpuDeviceName ?? _wanDit.ActiveBackend} ({_wanDit.ActiveBackend})"
                    : "CPU SIMD";
                GlacierDiagnostics.LogInformation(
                    $"[GLACIER VIDEO] Loaded pre-trained Video DiT: {Path.GetFileName(resolvedModel)} (30 blocks, inCh={_detectedModelInputChannels}) on {mode}");
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"[GLACIER VIDEO] WanDiT load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                FallbackException ??= ex;
                _wanDit = null;
            }
        }

        string? resolvedT5 = t5Path ?? (_conditioningProvider == null ? FindModelFile("t5xxl.gguf") : null);
        if (!string.IsNullOrEmpty(resolvedT5) && File.Exists(resolvedT5))
        {
            try
            {
                _t5Encoder = FluxT5Encoder.Open(resolvedT5);
                GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] Loaded T5-XXL text encoder: {Path.GetFileName(resolvedT5)}");
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"[GLACIER VIDEO] T5 load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                FallbackException ??= ex;
                _t5Encoder = null;
            }
        }
    }
#pragma warning restore GLACIER_EXP001

    /// <summary>
    /// Inspects a Wan 2.1 GGUF header (<c>patch_embedding.weight</c>) to auto-detect whether the checkpoint
    /// is a standard 16-channel T2V backbone or a 36-channel native I2V / FLF2V mask-concatenation backbone.
    /// </summary>
    public static int DetectModelInputChannels(string ggufPath)
    {
        if (string.IsNullOrEmpty(ggufPath) || !File.Exists(ggufPath))
            return WanT2vInputChannels;

        try
        {
            using var gguf = GgufFile.Open(ggufPath);
            if (!gguf.Tensors.TryGetValue("patch_embedding.weight", out var patchW))
                return WanT2vInputChannels;

            long nCols = 1;
            int rank = patchW.Dimensions.Length;
            if (rank <= 1) return WanT2vInputChannels;
            for (int i = 0; i < rank - 1; i++)
                nCols *= (long)patchW.Dimensions[i];

            const int patchArea = WanDiT.PatchSize * WanDiT.PatchSize; // 2x2 = 4
            int channels = (int)(nCols / patchArea);
            return channels == WanI2vInputChannels ? WanI2vInputChannels : WanT2vInputChannels;
        }
        catch
        {
            return WanT2vInputChannels;
        }
    }

    /// <summary>
    /// Creates a 3D <see cref="VideoRoPE"/> configured for the requested temporal latent length,
    /// automatically enabling RIFLEx (ICML 2025) intrinsic frequency extrapolation when
    /// <paramref name="temporalLatentFrames"/> exceeds <see cref="VideoGenerationOptions.RiflexTrainedTemporalLength"/>.
    /// </summary>
    public static VideoRoPE CreateTemporalRoPE(int temporalLatentFrames, VideoGenerationOptions? options = null)
    {
        var opts = options ?? VideoGenerationOptions.Default;
        if (opts.EnableRiflexExtrapolation && temporalLatentFrames > opts.RiflexTrainedTemporalLength)
        {
            return VideoRoPE.CreateWithRiflex(
                headDim: WanDiT.HeadDim,
                ropeTheta: 10000.0f,
                trainedTemporalLength: opts.RiflexTrainedTemporalLength,
                targetTemporalLength: temporalLatentFrames,
                safetyFactor: opts.RiflexSafetyFactor);
        }

        return new VideoRoPE(headDim: WanDiT.HeadDim, ropeTheta: 10000.0f);
    }

    /// <summary>
    /// Lazily loads and returns the real 3D Causal <see cref="Wan3DVaeEncoder"/> backed by <c>wan_2.1_vae.safetensors</c>.
    /// </summary>
    public Wan3DVaeEncoder GetOrLoadWanVaeEncoder()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_wanVaeEncoder != null)
            return _wanVaeEncoder;

        if (string.IsNullOrEmpty(_resolvedWanVaePath) || !File.Exists(_resolvedWanVaePath))
        {
            throw new FileNotFoundException(
                "Wan 2.1 3D Causal VAE weights (wan_2.1_vae.safetensors) are required for neural Image-to-Video / First-Last-Frame encoding.",
                FallbackException);
        }

        _wanVaeEncoder = Wan3DVaeEncoder.Open(_resolvedWanVaePath);
        GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] Loaded Wan 2.1 3D Causal VAE Encoder: {Path.GetFileName(_resolvedWanVaePath)}");
        return _wanVaeEncoder;
    }

    private static string? FindModelFile(string filename)
    {
        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string[] candidates = [
            filename,
            Path.Combine("models", filename),
            Path.Combine("Glacier.Inference", "models", filename),
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", filename),
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "..", "models", filename),
            Path.Combine(userProfile, ".cache", "glacier", "models", filename)
        ];
        foreach (var c in candidates)
        {
            if (File.Exists(c)) return Path.GetFullPath(c);
        }
        return null;
    }

#pragma warning disable GLACIER_EXP001
    private void EnsureWanComponentsLoaded()
    {
        if (_wanDit == null)
        {
            throw new FileNotFoundException(
                "Wan2.1 Video DiT weights (e.g., Wan2.1-T2V-1.3B-Q4_K_M.gguf) were not found or failed to load. Procedural SpatioTemporalDiT fallback has been disabled.",
                FallbackException);
        }

        if (_t5Encoder == null && _conditioningProvider == null)
        {
            throw new FileNotFoundException(
                "Text conditioning weights (t5xxl.gguf or an IPromptConditioningProvider such as LlmPlatoConditioningProvider) are required for Wan2.1 video generation. ASCII prompt hashing fallback has been disabled.",
                FallbackException);
        }

        if (!_vae.HasNeuralVae)
        {
            throw new FileNotFoundException(
                "Neural 3D VAE weights (wan_2.1_vae.safetensors or ae.safetensors) are required for Wan2.1 video generation. Procedural VAE fallback has been disabled.",
                FallbackException);
        }
    }
#pragma warning restore GLACIER_EXP001

    internal (float[] Context, int ValidCount) EncodePromptContext(string prompt, int targetSeqLen)
    {
        if (_conditioningProvider != null)
        {
            if (_conditioningProvider.EmbeddingDim != FluxT5Encoder.HiddenDim)
            {
                throw new InvalidOperationException(
                    $"Conditioning provider EmbeddingDim ({_conditioningProvider.EmbeddingDim}) must match Wan 2.1 text dimension ({FluxT5Encoder.HiddenDim}).");
            }

            var (seqEmbeds, seqLen, _) = _conditioningProvider.EncodePrompt(prompt, targetSeqLen);
            float[] padded = new float[targetSeqLen * FluxT5Encoder.HiddenDim];
            int copyFloats = Math.Min(seqEmbeds.Length, Math.Min(seqLen, targetSeqLen) * FluxT5Encoder.HiddenDim);
            Array.Copy(seqEmbeds, 0, padded, 0, copyFloats);
            return (padded, Math.Min(seqLen, targetSeqLen));
        }

        var (promptEmbeds, validCount) = _t5Encoder!.EncodeWithCount(prompt, maxSeqLen: targetSeqLen);
        float[] contextTxt = new float[targetSeqLen * FluxT5Encoder.HiddenDim];
        Array.Copy(promptEmbeds, contextTxt, Math.Min(promptEmbeds.Length, contextTxt.Length));
        return (contextTxt, validCount);
    }

    /// <summary>
    /// Generates a cinematic video sequence from a textual prompt with Wan2.1 Flow Matching inference.
    /// </summary>
    public VideoGenerationResult Generate(
        string prompt,
        int width = 832,
        int height = 480,
        int numFrames = 17,
        int fps = 16,
        int numSteps = 25,
        CameraMotion motion = CameraMotion.PanRight,
        int? seed = null,
        float guidanceScale = 5.0f)
        => Generate(prompt, width, height, numFrames, fps, numSteps, motion, seed, guidanceScale, VideoGenerationOptions.Default);

    /// <summary>
    /// Generates a cinematic video sequence from a textual prompt with configurable Wave 1/2
    /// solvers (UniPC-2M / DPM++2M / Heun / Midpoint / Euler), CFG-Zero* / APG guidance,
    /// TeaCache / TaylorSeer step forecasting, RIFLEx temporal RoPE, and VRAM eviction before 3D VAE decode.
    /// </summary>
    public VideoGenerationResult Generate(
        string prompt,
        int width,
        int height,
        int numFrames,
        int fps,
        int numSteps,
        CameraMotion motion,
        int? seed,
        float guidanceScale,
        VideoGenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDimensions(width, height, numFrames);

        var opts = options ?? VideoGenerationOptions.Default;
        EnsureWanComponentsLoaded();
        var wanDit = _wanDit!;

        var sw = Stopwatch.StartNew();

#pragma warning disable GLACIER_EXP001
        int latentH = height / TemporalLatentVaeDecoder.SpatialScaleFactor;
        int latentW = width / TemporalLatentVaeDecoder.SpatialScaleFactor;
#pragma warning restore GLACIER_EXP001
        int latentChannels = _latentChannels;

        // Compute keyframe latent count: for Wan 3D causal VAE, N_frames = 1 + 4 * (K - 1)
        int spatialTokens = (latentH / 2) * (latentW / 2);
        int maxWanKeyframes = spatialTokens > 0 ? Math.Max(1, wanDit.MaxTokens / spatialTokens) : 8;
        int requestedLatentFrames = numFrames == 1 ? 1 : 1 + ((numFrames - 1) + 3) / 4;
        int temporalLatentFrames = Math.Clamp(requestedLatentFrames, 1, maxWanKeyframes);

        LastTemporalRoPE = CreateTemporalRoPE(temporalLatentFrames, opts);
        if (LastTemporalRoPE.RiflexEnabled)
        {
            GlacierDiagnostics.LogInformation(
                $"[GLACIER VIDEO] RIFLEx temporal extrapolation active: trained={LastTemporalRoPE.TrainedTemporalLength} -> target={temporalLatentFrames}, intrinsicPair={LastTemporalRoPE.IntrinsicFrequencyIndex}.");
        }

        int frameLatentSize = latentChannels * latentH * latentW;
        int totalLatentSize = temporalLatentFrames * frameLatentSize;

        int textSeqLen = Math.Max(1, opts.TextSequenceLength);
        GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] Encoding prompt text context (padded to {textSeqLen} tokens)...");
        var (contextTxt, validCount) = EncodePromptContext(prompt, textSeqLen);

        float[]? uncondTxt = null;
        if (guidanceScale > 1.0f)
        {
            var (negEmbeds, _) = EncodePromptContext(opts.NegativePrompt, textSeqLen);
            uncondTxt = negEmbeds;
        }
        GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] Text context encoded ({validCount} active tokens padded to {textSeqLen}).");

        float[] latents = SampleGaussianNoise(totalLatentSize, seed);
        var scheduler = new FlowMatchingScheduler(numSteps, timeShift: opts.TimeShift);

        RunFlowMatchingTrajectory(
            latents: latents,
            temporalLatentFrames: temporalLatentFrames,
            latentH: latentH,
            latentW: latentW,
            timesteps: scheduler.Timesteps,
            condTxt: contextTxt,
            uncondTxt: uncondTxt,
            textSeqLen: textSeqLen,
            guidanceScale: guidanceScale,
            options: opts,
            predictor: (lat, tf, lh, lw, t, txt, txtLen, velOut, forecaster, streamIdx) =>
                wanDit.PredictVelocity(lat, tf, lh, lw, t, txt, txtLen, velOut,
                    stepForecaster: forecaster, forecasterStreamIndex: streamIdx));

        if (opts.EvictDiTBeforeVaeDecode)
        {
            GlacierDiagnostics.LogInformation("[GLACIER VIDEO] Evicting WanDiT VRAM weights prior to tiled 3D VAE decoding...");
            wanDit.EvictGpuWeights();
        }

        GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] Decoding {temporalLatentFrames} latent keyframes into {numFrames} RGB frames via 3D Causal VAE...");
#pragma warning disable GLACIER_EXP001
        var frames = _vae.DecodeVideo(latents, temporalLatentFrames, numFrames, latentH, latentW);
#pragma warning restore GLACIER_EXP001
        GlacierDiagnostics.LogInformation($"[GLACIER VIDEO] 3D VAE decoding complete ({frames.Count} frames).");
        sw.Stop();

        return new VideoGenerationResult(frames, width, height, fps, sw.ElapsedMilliseconds, prompt, motion);
    }

    /// <summary>
    /// Generates video via real neural Image-to-Video (I2V) Wan2.1 Flow-Matching SDEdit inference.
    /// Encodes the reference RGB image through the official 3D Causal <see cref="Wan3DVaeEncoder"/>
    /// (<c>wan_2.1_vae.safetensors</c>), initializes a Flow-Matching SDEdit trajectory anchored on frame 0
    /// (with automatic 36-channel Wan I2V mask-concatenation detection), and decodes via 3D Causal VAE.
    /// </summary>
    public VideoGenerationResult GenerateFromImage(
        byte[] rgbPixels,
        int sourceWidth,
        int sourceHeight,
        string prompt = "cinematic camera animation",
        int width = 256,
        int height = 256,
        int numFrames = 16,
        int fps = 8,
        int numSteps = 4,
        CameraMotion motion = CameraMotion.PanRight,
        int? seed = null)
        => GenerateFromImage(
            rgbPixels, sourceWidth, sourceHeight, prompt, width, height,
            numFrames, fps, numSteps, motion, seed, guidanceScale: 5.0f, options: VideoGenerationOptions.Default);

    /// <summary>
    /// Generates video via real neural Image-to-Video (I2V) Wan2.1 Flow-Matching SDEdit inference
    /// with configurable <see cref="VideoGenerationOptions"/> (solver, CFG-Zero*/APG, TeaCache/TaylorSeer, strength, anchoring).
    /// </summary>
    public VideoGenerationResult GenerateFromImage(
        byte[] rgbPixels,
        int sourceWidth,
        int sourceHeight,
        string prompt,
        int width,
        int height,
        int numFrames,
        int fps,
        int numSteps,
        CameraMotion motion,
        int? seed,
        float guidanceScale,
        VideoGenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(rgbPixels);
        ValidateDimensions(width, height, numFrames);

        var opts = options ?? VideoGenerationOptions.Default;
        EnsureWanComponentsLoaded();
        var wanDit = _wanDit!;
        var vaeEncoder = GetOrLoadWanVaeEncoder();

        var sw = Stopwatch.StartNew();

#pragma warning disable GLACIER_EXP001
        int latentH = height / TemporalLatentVaeDecoder.SpatialScaleFactor;
        int latentW = width / TemporalLatentVaeDecoder.SpatialScaleFactor;
#pragma warning restore GLACIER_EXP001
        int spatialTokens = (latentH / 2) * (latentW / 2);
        int maxWanKeyframes = spatialTokens > 0 ? Math.Max(1, wanDit.MaxTokens / spatialTokens) : 8;
        int requestedLatentFrames = numFrames == 1 ? 1 : 1 + ((numFrames - 1) + 3) / 4;
        int temporalLatentFrames = Math.Clamp(requestedLatentFrames, 1, maxWanKeyframes);

        LastTemporalRoPE = CreateTemporalRoPE(temporalLatentFrames, opts);

        var (cleanLatents, anchorMask) = PrepareI2vOrFlf2vConditioningLatents(
            vaeEncoder,
            rgbPixels, sourceWidth, sourceHeight,
            lastRgbPixels: null, lastWidth: 0, lastHeight: 0,
            targetWidth: width, targetHeight: height,
            temporalLatentFrames: temporalLatentFrames,
            motion: motion);

        return ExecuteConditionedVideoDiffusion(
            wanDit, cleanLatents, anchorMask,
            temporalLatentFrames, latentH, latentW,
            width, height, numFrames, fps, numSteps,
            prompt, motion, seed, guidanceScale, opts, sw);
    }

    /// <summary>
    /// Generates a coherent video bridging a reference start frame and reference end frame
    /// (First-Last-Frame-to-Video / FLF2V) using real <see cref="Wan3DVaeEncoder"/> latent encoding,
    /// Flow-Matching SDEdit interpolation, and dual-boundary rectified-flow anchoring.
    /// </summary>
    public VideoGenerationResult GenerateFromFirstLastFrames(
        byte[] firstFrameRgb,
        int firstWidth,
        int firstHeight,
        byte[] lastFrameRgb,
        int lastWidth,
        int lastHeight,
        string prompt = "smooth cinematic transition",
        int width = 256,
        int height = 256,
        int numFrames = 17,
        int fps = 16,
        int numSteps = 16,
        CameraMotion motion = CameraMotion.Static,
        int? seed = null,
        float guidanceScale = 5.0f,
        VideoGenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(firstFrameRgb);
        ArgumentNullException.ThrowIfNull(lastFrameRgb);
        ValidateDimensions(width, height, numFrames);

        var opts = options ?? VideoGenerationOptions.Default;
        EnsureWanComponentsLoaded();
        var wanDit = _wanDit!;
        var vaeEncoder = GetOrLoadWanVaeEncoder();

        var sw = Stopwatch.StartNew();

#pragma warning disable GLACIER_EXP001
        int latentH = height / TemporalLatentVaeDecoder.SpatialScaleFactor;
        int latentW = width / TemporalLatentVaeDecoder.SpatialScaleFactor;
#pragma warning restore GLACIER_EXP001
        int spatialTokens = (latentH / 2) * (latentW / 2);
        int maxWanKeyframes = spatialTokens > 0 ? Math.Max(1, wanDit.MaxTokens / spatialTokens) : 8;
        int requestedLatentFrames = numFrames == 1 ? 1 : 1 + ((numFrames - 1) + 3) / 4;
        int temporalLatentFrames = Math.Clamp(requestedLatentFrames, 1, maxWanKeyframes);

        LastTemporalRoPE = CreateTemporalRoPE(temporalLatentFrames, opts);

        var (cleanLatents, anchorMask) = PrepareI2vOrFlf2vConditioningLatents(
            vaeEncoder,
            firstFrameRgb, firstWidth, firstHeight,
            lastFrameRgb, lastWidth, lastHeight,
            targetWidth: width, targetHeight: height,
            temporalLatentFrames: temporalLatentFrames,
            motion: motion);

        return ExecuteConditionedVideoDiffusion(
            wanDit, cleanLatents, anchorMask,
            temporalLatentFrames, latentH, latentW,
            width, height, numFrames, fps, numSteps,
            prompt, motion, seed, guidanceScale, opts, sw);
    }

    private VideoGenerationResult ExecuteConditionedVideoDiffusion(
        WanDiT wanDit,
        float[] cleanLatents,
        bool[] anchorMask,
        int temporalLatentFrames,
        int latentH,
        int latentW,
        int width,
        int height,
        int numFrames,
        int fps,
        int numSteps,
        string prompt,
        CameraMotion motion,
        int? seed,
        float guidanceScale,
        VideoGenerationOptions opts,
        Stopwatch sw)
    {
        int textSeqLen = Math.Max(1, opts.TextSequenceLength);
        var (contextTxt, _) = EncodePromptContext(prompt, textSeqLen);
        float[]? uncondTxt = null;
        if (guidanceScale > 1.0f)
        {
            var (negEmbeds, _) = EncodePromptContext(opts.NegativePrompt, textSeqLen);
            uncondTxt = negEmbeds;
        }

        int totalLatentSize = cleanLatents.Length;
        float[] initNoise = SampleGaussianNoise(totalLatentSize, seed);
        var scheduler = new FlowMatchingScheduler(numSteps, timeShift: opts.TimeShift);
        float strength = Math.Clamp(opts.Strength, 0.05f, 1.0f);
        ReadOnlySpan<float> subTimesteps = scheduler.SliceForStrength(strength);

        // SDEdit rectified-flow initialization: x_{t0} = (1 - t0) * z_clean + t0 * eps
        float[] latents = new float[totalLatentSize];
        FlowMatchingScheduler.AddFlowNoise(cleanLatents, initNoise, subTimesteps[0], latents);

        bool use36ChMaskConcat = SupportsNativeI2vMaskConcat || opts.ForceI2v36ChannelMaskConcat;
        if (use36ChMaskConcat)
        {
            GlacierDiagnostics.LogInformation(
                "[GLACIER VIDEO] Detected 36-channel Wan I2V/FLF2V mask-concatenation model; preparing [16 noisy + 4 mask + 16 VAE cond] conditioning.");
        }

        RunFlowMatchingTrajectory(
            latents: latents,
            temporalLatentFrames: temporalLatentFrames,
            latentH: latentH,
            latentW: latentW,
            timesteps: subTimesteps,
            condTxt: contextTxt,
            uncondTxt: uncondTxt,
            textSeqLen: textSeqLen,
            guidanceScale: guidanceScale,
            options: opts,
            predictor: (lat, tf, lh, lw, t, txt, txtLen, velOut, forecaster, streamIdx) =>
                wanDit.PredictVelocity(lat, tf, lh, lw, t, txt, txtLen, velOut,
                    stepForecaster: forecaster, forecasterStreamIndex: streamIdx),
            anchorCleanLatents: opts.AnchorConditionedFrames ? cleanLatents : default,
            anchorNoise: opts.AnchorConditionedFrames ? initNoise : default,
            anchoredLatentFrames: opts.AnchorConditionedFrames ? anchorMask : default);

        if (opts.EvictDiTBeforeVaeDecode)
        {
            wanDit.EvictGpuWeights();
        }

#pragma warning disable GLACIER_EXP001
        var frames = _vae.DecodeVideo(latents, temporalLatentFrames, numFrames, latentH, latentW);
#pragma warning restore GLACIER_EXP001

        sw.Stop();
        return new VideoGenerationResult(frames, width, height, fps, sw.ElapsedMilliseconds, prompt, motion);
    }

    /// <summary>
    /// Encodes a reference first frame (I2V) or both first &amp; last frames (FLF2V) via real
    /// causal 3D <see cref="Wan3DVaeEncoder"/> encoding so both chunk-0 and temporal chunks <c>1..T_lat-1</c>
    /// lie strictly inside Wan 2.1's 3D causal <c>time_conv</c> latent manifold, and returns the
    /// clean multi-frame latent prior plus per-latent-frame anchor mask.
    /// </summary>
    public static (float[] CleanLatents, bool[] AnchorMask) PrepareI2vOrFlf2vConditioningLatents(
        Wan3DVaeEncoder encoder,
        byte[] firstRgbPixels,
        int firstWidth,
        int firstHeight,
        byte[]? lastRgbPixels,
        int lastWidth,
        int lastHeight,
        int targetWidth,
        int targetHeight,
        int temporalLatentFrames,
        CameraMotion motion = CameraMotion.Static)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(firstRgbPixels);
        if (temporalLatentFrames < 1) throw new ArgumentOutOfRangeException(nameof(temporalLatentFrames));

        byte[] resizedFirst = ResizeRgbIfNeeded(firstRgbPixels, firstWidth, firstHeight, targetWidth, targetHeight);
        bool[] anchorMask = new bool[temporalLatentFrames];
        anchorMask[0] = true;

        if (temporalLatentFrames == 1)
        {
            float[] zSingle = encoder.EncodeImage(resizedFirst, targetWidth, targetHeight);
            return (zSingle, anchorMask);
        }

        int totalVideoFrames = 1 + Wan3DVaeEncoder.TemporalScaleFactor * (temporalLatentFrames - 1);
        var priorFrames = new List<byte[]>(totalVideoFrames) { resizedFirst };

        if (lastRgbPixels != null)
        {
            byte[] resizedLast = ResizeRgbIfNeeded(lastRgbPixels, lastWidth, lastHeight, targetWidth, targetHeight);
            anchorMask[temporalLatentFrames - 1] = true;

            for (int f = 1; f < totalVideoFrames; f++)
            {
                if (f == totalVideoFrames - 1)
                {
                    priorFrames.Add(resizedLast);
                }
                else
                {
                    float alpha = (float)f / (totalVideoFrames - 1);
                    priorFrames.Add(BlendRgbFrames(resizedFirst, resizedLast, alpha));
                }
            }
        }
        else
        {
            for (int f = 1; f < totalVideoFrames; f++)
            {
                if (motion == CameraMotion.Static)
                {
                    priorFrames.Add(resizedFirst);
                }
                else
                {
                    float u = (float)f / (totalVideoFrames - 1);
                    var (offX, offY, zoom, _) = GetCameraTransform(motion, u);
                    priorFrames.Add(WarpRgbFrame(resizedFirst, targetWidth, targetHeight, offX, offY, zoom));
                }
            }
        }

        float[] cleanLatents = encoder.EncodeVideo(priorFrames, targetWidth, targetHeight, out _, out _, out _);
        return (cleanLatents, anchorMask);
    }

    private static byte[] BlendRgbFrames(byte[] a, byte[] b, float alpha)
    {
        byte[] dst = new byte[a.Length];
        float oneMinus = 1.0f - alpha;
        for (int i = 0; i < a.Length; i++)
        {
            dst[i] = (byte)Math.Clamp((int)MathF.Round(a[i] * oneMinus + b[i] * alpha), 0, 255);
        }
        return dst;
    }

    private static byte[] WarpRgbFrame(byte[] src, int width, int height, float offX, float offY, float zoom)
    {
        byte[] dst = new byte[checked(width * height * 3)];
        for (int y = 0; y < height; y++)
        {
            float ny = height > 1 ? (float)y / (height - 1) : 0.5f;
            float sy = (ny - 0.5f) / zoom + 0.5f + offY;
            float srcY = sy * Math.Max(1, height - 1);
            int y0 = Math.Clamp((int)MathF.Floor(srcY), 0, height - 1);
            int y1 = Math.Clamp(y0 + 1, 0, height - 1);
            float fy = srcY - y0;

            for (int x = 0; x < width; x++)
            {
                float nx = width > 1 ? (float)x / (width - 1) : 0.5f;
                float sx = (nx - 0.5f) / zoom + 0.5f + offX;
                float srcX = sx * Math.Max(1, width - 1);
                int x0 = Math.Clamp((int)MathF.Floor(srcX), 0, width - 1);
                int x1 = Math.Clamp(x0 + 1, 0, width - 1);
                float fx = srcX - x0;

                int o00 = (y0 * width + x0) * 3;
                int o10 = (y0 * width + x1) * 3;
                int o01 = (y1 * width + x0) * 3;
                int o11 = (y1 * width + x1) * 3;
                int dOff = (y * width + x) * 3;

                for (int c = 0; c < 3; c++)
                {
                    float top = src[o00 + c] * (1f - fx) + src[o10 + c] * fx;
                    float bot = src[o01 + c] * (1f - fx) + src[o11 + c] * fx;
                    dst[dOff + c] = (byte)Math.Clamp((int)MathF.Round(top * (1f - fy) + bot * fy), 0, 255);
                }
            }
        }
        return dst;
    }

    /// <summary>
    /// Assembles the official 36-channel Wan 2.1 I2V / FLF2V input tensor <c>[T_lat, 36, H_lat, W_lat]</c>
    /// concatenating <c>[16 noisy latents | 4 binary temporal mask channels | 16 VAE-encoded condition latents]</c>.
    /// Unanchored frames have mask channels = 0 and condition latent channels = 0.
    /// </summary>
    public static void BuildWanI2v36ChannelInput(
        ReadOnlySpan<float> noisyLatents16,
        ReadOnlySpan<float> condLatents16,
        ReadOnlySpan<bool> anchoredLatentFrames,
        int temporalLatentFrames,
        int latentH,
        int latentW,
        Span<float> out36)
    {
        int spatial = checked(latentH * latentW);
        int frame16 = 16 * spatial;
        int frame36 = WanI2vInputChannels * spatial;

        if (noisyLatents16.Length < temporalLatentFrames * frame16)
            throw new ArgumentException("noisyLatents16 buffer too small.", nameof(noisyLatents16));
        if (condLatents16.Length < temporalLatentFrames * frame16)
            throw new ArgumentException("condLatents16 buffer too small.", nameof(condLatents16));
        if (anchoredLatentFrames.Length < temporalLatentFrames)
            throw new ArgumentException("anchoredLatentFrames length < temporalLatentFrames.", nameof(anchoredLatentFrames));
        if (out36.Length < temporalLatentFrames * frame36)
            throw new ArgumentException("out36 buffer too small.", nameof(out36));

        for (int f = 0; f < temporalLatentFrames; f++)
        {
            int srcOff = f * frame16;
            int dstOff = f * frame36;
            bool anchored = anchoredLatentFrames[f];

            // Channels 0..15: noisy latents
            noisyLatents16.Slice(srcOff, frame16).CopyTo(out36.Slice(dstOff, frame16));

            // Channels 16..19: 4-channel binary temporal mask (1.0 for conditioned anchor frames, 0.0 for generated frames)
            Span<float> maskSpan = out36.Slice(dstOff + 16 * spatial, 4 * spatial);
            if (anchored)
                maskSpan.Fill(1.0f);
            else
                maskSpan.Clear();

            // Channels 20..35: 16-channel VAE-encoded conditioning latents (zeroed for unanchored frames)
            Span<float> condDst = out36.Slice(dstOff + 20 * spatial, frame16);
            if (anchored)
                condLatents16.Slice(srcOff, frame16).CopyTo(condDst);
            else
                condDst.Clear();
        }
    }

    /// <summary>
    /// Executes the Flow-Matching ODE integration loop supporting Euler, Heun, Midpoint, DPM++2M, and UniPC-2M
    /// solvers, Standard CFG / CFG-Zero* / APG guidance, <see cref="DiTStepForecaster"/> dual-stream acceleration,
    /// and rectified-flow anchor clamping for I2V / FLF2V.
    /// </summary>
    public static void RunFlowMatchingTrajectory(
        Span<float> latents,
        int temporalLatentFrames,
        int latentH,
        int latentW,
        ReadOnlySpan<float> timesteps,
        ReadOnlySpan<float> condTxt,
        ReadOnlySpan<float> uncondTxt,
        int textSeqLen,
        float guidanceScale,
        VideoGenerationOptions options,
        VideoVelocityPredictor predictor,
        ReadOnlySpan<float> anchorCleanLatents = default,
        ReadOnlySpan<float> anchorNoise = default,
        ReadOnlySpan<bool> anchoredLatentFrames = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(predictor);

        int numSteps = timesteps.Length - 1;
        if (numSteps < 1) return;

        int totalLatentSize = latents.Length;
        int frameLatentSize = totalLatentSize / Math.Max(1, temporalLatentFrames);
        bool useCfg = guidanceScale > 1.0f && !uncondTxt.IsEmpty;
        bool hasAnchors = !anchorCleanLatents.IsEmpty && !anchorNoise.IsEmpty && !anchoredLatentFrames.IsEmpty;

        var velocity = new float[totalLatentSize];
        var uncondVel = useCfg ? new float[totalLatentSize] : null;
        var guidedVel = useCfg ? new float[totalLatentSize] : velocity;

        // 2nd-order RK2 scratch buffers when Heun or Midpoint is selected
        bool isRk2 = options.Solver is FlowSolverKind.Heun or FlowSolverKind.Midpoint;
        float[]? rkScratchLat = isRk2 ? new float[totalLatentSize] : null;
        float[]? rkSecondVel = isRk2 ? new float[totalLatentSize] : null;

        FlowMultistepSolver? multistep = !isRk2
            ? FlowMatchingScheduler.CreateMultistepSolver(options.Solver, totalLatentSize)
            : null;

        ApgMomentumState? apgState = (useCfg && options.GuidanceMode == FlowGuidanceMode.AdaptiveProjectedGuidance)
            ? new ApgMomentumState(totalLatentSize)
            : null;

        DiTStepForecaster? forecaster = null;
        if (options.Forecaster != null && options.Forecaster.Mode != DiTForecastMode.Disabled)
        {
            var fcOpts = new DiTStepForecasterOptions
            {
                Mode = options.Forecaster.Mode,
                Preset = options.Forecaster.Preset,
                Threshold = options.Forecaster.Threshold,
                TaylorOrder = options.Forecaster.TaylorOrder,
                TaylorInterval = options.Forecaster.TaylorInterval,
                WarmupSteps = options.Forecaster.WarmupSteps,
                MaxConsecutiveSkips = options.Forecaster.MaxConsecutiveSkips,
                StreamCount = useCfg ? Math.Max(2, options.Forecaster.StreamCount) : Math.Max(1, options.Forecaster.StreamCount),
                ForceFinalStepFull = options.Forecaster.ForceFinalStepFull
            };
            forecaster = new DiTStepForecaster(fcOpts);
            int totalTokens = temporalLatentFrames * (latentH / WanDiT.PatchSize) * (latentW / WanDiT.PatchSize);
            forecaster.BeginTrajectory(numSteps, Math.Max(1, totalTokens * WanDiT.HiddenDim));
        }

        for (int step = 0; step < numSteps; step++)
        {
            float currentT = timesteps[step];
            float nextT = timesteps[step + 1];

            EvaluateGuidedVelocity(
                latents, temporalLatentFrames, latentH, latentW, currentT, step,
                condTxt, uncondTxt, textSeqLen, guidanceScale, useCfg, options,
                predictor, forecaster, apgState, velocity, uncondVel, guidedVel);

            if (options.Solver == FlowSolverKind.Heun)
            {
                FlowMatchingScheduler.StepHeunPredict(latents, guidedVel, currentT, nextT, rkScratchLat!);
                if (nextT > 1e-6f)
                {
                    EvaluateGuidedVelocity(
                        rkScratchLat!, temporalLatentFrames, latentH, latentW, nextT, step,
                        condTxt, uncondTxt, textSeqLen, guidanceScale, useCfg, options,
                        predictor, forecaster, apgState, velocity, uncondVel, rkSecondVel!);
                    FlowMatchingScheduler.StepHeunCorrect(latents, guidedVel, rkSecondVel!, currentT, nextT);
                }
                else
                {
                    rkScratchLat!.AsSpan().CopyTo(latents);
                }
            }
            else if (options.Solver == FlowSolverKind.Midpoint)
            {
                float tMid = 0.5f * (currentT + nextT);
                FlowMatchingScheduler.StepMidpointPredict(latents, guidedVel, currentT, nextT, rkScratchLat!);
                EvaluateGuidedVelocity(
                    rkScratchLat!, temporalLatentFrames, latentH, latentW, tMid, step,
                    condTxt, uncondTxt, textSeqLen, guidanceScale, useCfg, options,
                    predictor, forecaster, apgState, velocity, uncondVel, rkSecondVel!);
                FlowMatchingScheduler.StepMidpointCorrect(latents, rkSecondVel!, currentT, nextT);
            }
            else
            {
                multistep!.Step(latents, guidedVel, currentT, nextT);
            }

            // Re-anchor known clean start/end frames along the rectified-flow trajectory
            if (hasAnchors)
            {
                for (int f = 0; f < temporalLatentFrames; f++)
                {
                    if (!anchoredLatentFrames[f]) continue;
                    int off = f * frameLatentSize;
                    if (nextT <= 1e-6f)
                    {
                        anchorCleanLatents.Slice(off, frameLatentSize).CopyTo(latents.Slice(off, frameLatentSize));
                    }
                    else
                    {
                        FlowMatchingScheduler.AddFlowNoise(
                            anchorCleanLatents.Slice(off, frameLatentSize),
                            anchorNoise.Slice(off, frameLatentSize),
                            nextT,
                            latents.Slice(off, frameLatentSize));
                    }
                }
            }
        }
    }

    private static void EvaluateGuidedVelocity(
        ReadOnlySpan<float> state,
        int temporalLatentFrames,
        int latentH,
        int latentW,
        float t,
        int stepIdx,
        ReadOnlySpan<float> condTxt,
        ReadOnlySpan<float> uncondTxt,
        int textSeqLen,
        float guidanceScale,
        bool useCfg,
        VideoGenerationOptions options,
        VideoVelocityPredictor predictor,
        DiTStepForecaster? forecaster,
        ApgMomentumState? apgState,
        float[] velocity,
        float[]? uncondVel,
        Span<float> dstVel)
    {
        // CFG-Zero* zero-init skips DiT evaluations entirely on initial step(s)
        if (useCfg && options.GuidanceMode == FlowGuidanceMode.CfgZeroStar &&
            FlowGuidance.ShouldZeroInitStep(stepIdx, options.CfgZeroStar.ZeroInitSteps))
        {
            dstVel.Clear();
            return;
        }

        predictor(state, temporalLatentFrames, latentH, latentW, t, condTxt, textSeqLen, velocity, forecaster, 0);

        if (!useCfg)
        {
            if (!dstVel.Overlaps(velocity))
                velocity.AsSpan().CopyTo(dstVel);
            return;
        }

        predictor(state, temporalLatentFrames, latentH, latentW, t, uncondTxt, textSeqLen, uncondVel!, forecaster, 1);

        switch (options.GuidanceMode)
        {
            case FlowGuidanceMode.CfgZeroStar:
                FlowGuidance.ApplyCfgZeroStar(velocity, uncondVel!, guidanceScale, stepIdx, dstVel, out _, options.CfgZeroStar);
                break;
            case FlowGuidanceMode.AdaptiveProjectedGuidance:
                FlowGuidance.ApplyAdaptiveProjectedGuidance(velocity, uncondVel!, guidanceScale, dstVel, options.Apg, apgState);
                break;
            default:
                FlowGuidance.ApplyStandardCfg(velocity, uncondVel!, guidanceScale, dstVel);
                break;
        }
    }

    private static byte[] ResizeRgbIfNeeded(byte[] rgbPixels, int srcW, int srcH, int dstW, int dstH)
    {
        if (srcW == dstW && srcH == dstH)
            return rgbPixels;

        byte[] resized = new byte[checked(dstW * dstH * 3)];
        MediaKernels.ResizeBicubic(rgbPixels, srcW, srcH, channels: 3, resized, dstW, dstH);
        return resized;
    }

    private static float[] SampleGaussianNoise(int count, int? seed)
    {
        var noise = new float[count];
        var rnd = seed.HasValue ? new Random(seed.Value) : new Random();
        for (int i = 0; i < count; i++)
        {
            double u1 = Math.Max(1e-7, rnd.NextDouble());
            double u2 = rnd.NextDouble();
            noise[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }
        return noise;
    }

    private static void ValidateDimensions(int width, int height, int numFrames)
    {
        if (width % 16 != 0 || height % 16 != 0)
            throw new ArgumentException($"Width ({width}) and Height ({height}) must be divisible by 16.");
        if (numFrames < 1)
            throw new ArgumentException("NumFrames must be at least 1.", nameof(numFrames));
    }

    /// <summary>
    /// Infers camera motion dynamically from natural language prompt semantics.
    /// </summary>
    public static CameraMotion InferMotionFromPrompt(string prompt, CameraMotion defaultMotion = CameraMotion.PanRight)
    {
        if (string.IsNullOrWhiteSpace(prompt)) return defaultMotion;

        string p = prompt.ToLowerInvariant();

        if (p.Contains("toward the camera") || p.Contains("towards the camera") ||
            p.Contains("toward camera") || p.Contains("towards camera") ||
            p.Contains("walking toward") || p.Contains("walking towards") ||
            p.Contains("approaching") || p.Contains("coming closer") ||
            p.Contains("static") || p.Contains("tripod") || p.Contains("steady") || p.Contains("locked shot"))
        {
            return CameraMotion.Static;
        }

        if (p.Contains("push in") || p.Contains("push-in") || p.Contains("zoom in") ||
            p.Contains("zooming in") || p.Contains("dolly in"))
        {
            return CameraMotion.ZoomIn;
        }

        if (p.Contains("walking away") || p.Contains("receding") || p.Contains("pull back") ||
            p.Contains("pull-back") || p.Contains("zoom out") || p.Contains("zooming out") || p.Contains("dolly out"))
        {
            return CameraMotion.ZoomOut;
        }

        if (p.Contains("orbit") || p.Contains("orbiting") || p.Contains("circle") || p.Contains("circling") ||
            p.Contains("rotat") || p.Contains("around"))
        {
            return CameraMotion.Orbit;
        }

        if (p.Contains("tilt up") || p.Contains("tilting up") || p.Contains("rising") || p.Contains("looking up") ||
            p.Contains("ascending") || p.Contains("crane up"))
        {
            return CameraMotion.TiltUp;
        }

        if (p.Contains("tilt down") || p.Contains("tilting down") || p.Contains("looking down") ||
            p.Contains("descending") || p.Contains("crane down"))
        {
            return CameraMotion.TiltDown;
        }

        if (p.Contains("pan left") || p.Contains("panning left") || p.Contains("sweep left") || p.Contains("drift left"))
        {
            return CameraMotion.PanLeft;
        }

        if (p.Contains("pan right") || p.Contains("panning right") || p.Contains("sweep right") || p.Contains("drift right"))
        {
            return CameraMotion.PanRight;
        }

        if (p.Contains("drone") || p.Contains("aerial") || p.Contains("fly-through") || p.Contains("fpv") ||
            p.Contains("handheld camera"))
        {
            return CameraMotion.DynamicFluid;
        }

        return defaultMotion;
    }

    /// <summary>
    /// Computes the camera transformation vector (offsetX, offsetY, zoom, roll) along the timeline u in [0, 1].
    /// </summary>
    public static (float offX, float offY, float zoom, float roll) GetCameraTransform(CameraMotion motion, float u)
    {
        float t = u * u * (3.0f - 2.0f * u);

        return motion switch
        {
            CameraMotion.PanRight => (
                -0.075f + t * 0.150f,
                MathF.Sin(u * MathF.PI) * 0.008f,
                1.25f + t * 0.03f,
                -MathF.Sin(u * MathF.PI) * 0.010f
            ),
            CameraMotion.PanLeft => (
                0.075f - t * 0.150f,
                MathF.Sin(u * MathF.PI) * 0.008f,
                1.25f + t * 0.03f,
                MathF.Sin(u * MathF.PI) * 0.010f
            ),
            CameraMotion.TiltUp => (0.0f, 0.065f - t * 0.130f, 1.25f, 0.0f),
            CameraMotion.TiltDown => (0.0f, -0.065f + t * 0.130f, 1.25f, 0.0f),
            CameraMotion.ZoomIn => (0.0f, 0.0f, 1.12f + t * 0.30f, 0.0f),
            CameraMotion.ZoomOut => (0.0f, 0.0f, 1.42f - t * 0.30f, 0.0f),
            CameraMotion.Orbit => (
                MathF.Sin((u - 0.5f) * MathF.PI * 0.70f) * 0.060f,
                (MathF.Cos((u - 0.5f) * MathF.PI * 0.70f) - 1.0f) * 0.035f,
                1.24f + MathF.Sin(u * MathF.PI) * 0.05f,
                -MathF.Sin((u - 0.5f) * MathF.PI * 0.70f) * 0.018f
            ),
            CameraMotion.DynamicFluid => (
                MathF.Sin(u * MathF.PI * 2.0f) * 0.040f,
                MathF.Cos(u * MathF.PI * 2.0f) * 0.025f,
                1.22f + MathF.Sin(u * MathF.PI) * 0.03f,
                MathF.Sin(u * MathF.PI * 2.0f) * 0.012f
            ),
            _ => (0.0f, 0.0f, 1.15f, 0.0f)
        };
    }

    /// <summary>
    /// Procedural heuristic RGB-to-latent projection retained for backward compatibility with synthetic tests.
    /// Production I2V / FLF2V uses <see cref="Wan3DVaeEncoder.EncodeImage"/>.
    /// </summary>
    public static float[] EncodeRgbToLatents(
        byte[] rgbPixels,
        int sourceWidth,
        int sourceHeight,
        int latentH,
        int latentW,
        int channels = 16)
    {
        var latents = new float[channels * latentH * latentW];
        int hw = latentH * latentW;

        float blockW = (float)sourceWidth / latentW;
        float blockH = (float)sourceHeight / latentH;

        var avgR = new float[hw];
        var avgG = new float[hw];
        var avgB = new float[hw];
        var lum = new float[hw];

        for (int ly = 0; ly < latentH; ly++)
        {
            int startY = Math.Clamp((int)(ly * blockH), 0, sourceHeight - 1);
            int endY = Math.Clamp((int)((ly + 1) * blockH), startY + 1, sourceHeight);

            for (int lx = 0; lx < latentW; lx++)
            {
                int startX = Math.Clamp((int)(lx * blockW), 0, sourceWidth - 1);
                int endX = Math.Clamp((int)((lx + 1) * blockW), startX + 1, sourceWidth);

                float rSum = 0f, gSum = 0f, bSum = 0f;
                int count = 0;

                for (int y = startY; y < endY; y++)
                {
                    int rowOff = y * sourceWidth * 3;
                    for (int x = startX; x < endX; x++)
                    {
                        int px = rowOff + x * 3;
                        rSum += rgbPixels[px] / 255.0f;
                        gSum += rgbPixels[px + 1] / 255.0f;
                        bSum += rgbPixels[px + 2] / 255.0f;
                        count++;
                    }
                }

                int sIdx = ly * latentW + lx;
                float r = (count > 0) ? (rSum / count) : 0.5f;
                float g = (count > 0) ? (gSum / count) : 0.5f;
                float b = (count > 0) ? (bSum / count) : 0.5f;

                avgR[sIdx] = r;
                avgG[sIdx] = g;
                avgB[sIdx] = b;
                lum[sIdx] = 0.299f * r + 0.587f * g + 0.114f * b;
            }
        }

        for (int ly = 0; ly < latentH; ly++)
        {
            for (int lx = 0; lx < latentW; lx++)
            {
                int sIdx = ly * latentW + lx;
                float r = avgR[sIdx];
                float g = avgG[sIdx];
                float b = avgB[sIdx];
                float l = lum[sIdx];

                latents[0 * hw + sIdx] = r;
                latents[1 * hw + sIdx] = g;
                latents[2 * hw + sIdx] = b;
                latents[3 * hw + sIdx] = l;
                latents[4 * hw + sIdx] = Math.Clamp(r - b, -1.0f, 1.0f) * 0.5f;
                latents[5 * hw + sIdx] = l > 0.8f ? (l - 0.8f) * 2.0f : 0.0f;
                latents[6 * hw + sIdx] = (1.0f - l) * 0.30f;

                int leftIdx = ly * latentW + Math.Max(0, lx - 1);
                int rightIdx = ly * latentW + Math.Min(latentW - 1, lx + 1);
                latents[7 * hw + sIdx] = (lum[rightIdx] - lum[leftIdx]) * 0.5f;

                int topIdx = Math.Max(0, ly - 1) * latentW + lx;
                int botIdx = Math.Min(latentH - 1, ly + 1) * latentW + lx;
                latents[8 * hw + sIdx] = (lum[botIdx] - lum[topIdx]) * 0.5f;

                for (int c = 9; c < channels; c++)
                {
                    latents[c * hw + sIdx] = 0.0f;
                }
            }
        }

        return latents;
    }

    /// <summary>
    /// Applies continuous sub-pixel perspective transformation to latent channels with bilinear resampling.
    /// </summary>
    public static void WarpLatents(
        ReadOnlySpan<float> srcLatents,
        Span<float> dstLatents,
        int latentH,
        int latentW,
        int channels,
        float offX,
        float offY,
        float zoom)
    {
        int hw = latentH * latentW;
        for (int y = 0; y < latentH; y++)
        {
            float ny = latentH > 1 ? (float)y / (latentH - 1) : 0.5f;
            float sy = (ny - 0.5f) / zoom + 0.5f + offY;
            float srcY = sy * Math.Max(1, latentH - 1);

            int y0 = Math.Clamp((int)MathF.Floor(srcY), 0, latentH - 1);
            int y1 = Math.Clamp(y0 + 1, 0, latentH - 1);
            float fy = srcY - y0;

            for (int x = 0; x < latentW; x++)
            {
                float nx = latentW > 1 ? (float)x / (latentW - 1) : 0.5f;
                float sx = (nx - 0.5f) / zoom + 0.5f + offX;
                float srcX = sx * Math.Max(1, latentW - 1);

                int x0 = Math.Clamp((int)MathF.Floor(srcX), 0, latentW - 1);
                int x1 = Math.Clamp(x0 + 1, 0, latentW - 1);
                float fx = srcX - x0;

                int dstIdx = y * latentW + x;

                for (int c = 0; c < channels; c++)
                {
                    int chOff = c * hw;
                    float v00 = srcLatents[chOff + y0 * latentW + x0];
                    float v10 = srcLatents[chOff + y0 * latentW + x1];
                    float v01 = srcLatents[chOff + y1 * latentW + x0];
                    float v11 = srcLatents[chOff + y1 * latentW + x1];

                    float top = v00 * (1f - fx) + v10 * fx;
                    float bot = v01 * (1f - fx) + v11 * fx;
                    dstLatents[chOff + dstIdx] = top * (1f - fy) + bot * fy;
                }
            }
        }
    }

#pragma warning disable GLACIER_EXP001
    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _wanDit?.Dispose();
            _t5Encoder?.Dispose();
            if (_ownsConditioningProvider)
            {
                _conditioningProvider?.Dispose();
            }
            _wanVaeEncoder?.Dispose();
            if (_ditLazy.IsValueCreated)
            {
                _ditLazy.Value.Dispose();
            }
            _vae.Dispose();
        }
    }
#pragma warning restore GLACIER_EXP001
}
