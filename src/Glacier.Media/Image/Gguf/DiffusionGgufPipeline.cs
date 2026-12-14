namespace Glacier.Media.Image.Gguf;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Model;
using Glacier.Media.Image;
using Glacier.Media.Image.Flux;

/// <summary>
/// Configuration options for FLUX.1 text-to-image, image-to-image (SDEdit), soft-mask inpainting,
/// and RF-Inversion workflows executed by <see cref="DiffusionGgufPipeline"/>.
/// </summary>
public sealed class FluxGenerationOptions
{
    public int? Width { get; init; }
    public int? Height { get; init; }
    public int? NumSteps { get; init; }
    public float GuidanceScale { get; init; } = 3.5f;
    public int? Seed { get; init; }

    /// <summary>
    /// Optional negative prompt. When non-null (including <see cref="string.Empty"/>) and
    /// <see cref="GuidanceScale"/> &gt; 1.0, activates explicit two-stream Classifier-Free Guidance
    /// using <see cref="GuidanceMode"/> (Standard CFG, CFG-Zero*, or APG).
    /// When null on guidance-distilled models (FLUX.1-dev), uses single-pass guidance embedding.
    /// </summary>
    public string? NegativePrompt { get; init; }

    /// <summary>Numerical ODE integration solver for the rectified flow trajectory.</summary>
    public FlowSolverKind Solver { get; init; } = FlowSolverKind.Euler;

    /// <summary>
    /// Enables FLUX.1-dev / FLUX.2 resolution-dependent dynamic exponential mu time-shifting
    /// (<see cref="FlowMatchingScheduler.CreateFluxDynamic"/>) for multi-step trajectories (&gt; 4 steps)
    /// or guidance-distilled checkpoints.
    /// </summary>
    public bool UseDynamicTimeShift { get; init; } = true;

    /// <summary>Optional fixed rational time-shift override; takes precedence over <see cref="UseDynamicTimeShift"/>.</summary>
    public float? ExplicitTimeShift { get; init; }

    /// <summary>Guidance operator used when two-stream CFG is active.</summary>
    public FlowGuidanceMode GuidanceMode { get; init; } = FlowGuidanceMode.StandardCfg;

    /// <summary>Optional parameters for <see cref="FlowGuidanceMode.CfgZeroStar"/>.</summary>
    public CfgZeroStarOptions? CfgZeroStar { get; init; }

    /// <summary>Optional parameters for <see cref="FlowGuidanceMode.AdaptiveProjectedGuidance"/>.</summary>
    public ApgOptions? Apg { get; init; }

    /// <summary>
    /// Optional training-free DiT acceleration (FirstBlockCache, TeaCache, or TaylorSeer).
    /// </summary>
    public DiTStepForecasterOptions? Forecaster { get; init; }

    /// <summary>
    /// When true (default), calls <see cref="FluxDiT.EvictGpuWeights"/> after denoising completes and
    /// before VAE decoding so 8 GB GPUs (e.g. RTX 4060) reclaim DiT VRAM prior to 512-channel VAE decoding.
    /// </summary>
    public bool EvictDiTBeforeVaeDecode { get; init; } = true;

    /// <summary>Maximum text conditioning token sequence length passed to T5-XXL or the conditioning provider.</summary>
    public int NumTextTokens { get; init; } = 64;

    /// <summary>
    /// Optional per-generation <see cref="FluxLoraStack"/> overriding <see cref="DiffusionGgufPipeline.LoraStack"/>.
    /// Zero overhead when <see langword="null"/>.
    /// </summary>
    public FluxLoraStack? LoraStack { get; init; }
}

/// <summary>
/// Production Text-to-Image, Image-to-Image (SDEdit), Soft-Mask Inpainting, and RF-Inversion pipeline
/// driven by pre-trained FLUX.1 Diffusion GGUF weights with hardware SIMD and CUDA / ROCm GPU acceleration.
/// </summary>
public sealed class DiffusionGgufPipeline : IDisposable
{
    private readonly DiffusionGgufModel _model;
    private readonly DiffusionGgufModel? _vaeModel;
    private readonly FluxVaeDecoder? _neuralVae;
    private readonly FluxVaeEncoder? _neuralVaeEncoder;
    private readonly FluxDiT? _fluxDit;
    private readonly FluxClipEncoder? _clipEncoder;
    private readonly FluxT5Encoder? _t5Encoder;
    private readonly IPromptConditioningProvider? _conditioningProvider;
    private readonly bool _ownsConditioningProvider;
    private FluxLoraStack? _loraStack;
    private bool _disposed;

    public DiffusionGgufModel Model => _model;
    public DiffusionGgufModel? VaeModel => _vaeModel;
    public FluxVaeDecoder? NeuralVae => _neuralVae;
    public FluxVaeEncoder? NeuralVaeEncoder => _neuralVaeEncoder;
    public FluxDiT? FluxDiT => _fluxDit;
    public FluxClipEncoder? ClipEncoder => _clipEncoder;
    public FluxT5Encoder? T5Encoder => _t5Encoder;
    public IPromptConditioningProvider? ConditioningProvider => _conditioningProvider;

    /// <summary>
    /// Optional runtime multi-LoRA stack applied to <see cref="FluxDiT"/> projections without dequantizing base GGUF weights.
    /// </summary>
    public FluxLoraStack? LoraStack
    {
        get => _loraStack;
        set
        {
            _loraStack = value;
            if (_fluxDit != null)
                _fluxDit.LoraStack = value;
        }
    }

    public string ActiveBackend => (_fluxDit != null && _fluxDit.IsGpuAccelerated) ? "Cuda" : "Cpu";
    public Exception? FallbackException { get; private set; }

    public DiffusionGgufPipeline(
        DiffusionGgufModel model,
        DiffusionGgufModel? vaeModel = null,
        string? vaeSafetensorsPath = null,
        string? clipSafetensorsPath = null,
        string? t5GgufPath = null,
        IPromptConditioningProvider? conditioningProvider = null,
        bool ownsConditioningProvider = false,
        FluxLoraStack? loraStack = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        _vaeModel = vaeModel;
        _conditioningProvider = conditioningProvider;
        _ownsConditioningProvider = ownsConditioningProvider;
        _loraStack = loraStack;

        string? vaePath = vaeSafetensorsPath;
        if (string.IsNullOrEmpty(vaePath))
        {
            if (File.Exists("models/ae.safetensors")) vaePath = "models/ae.safetensors";
            else if (File.Exists(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", "ae.safetensors")))
                vaePath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", "ae.safetensors");
        }

        if (!string.IsNullOrEmpty(vaePath) && File.Exists(vaePath))
        {
            try
            {
                _neuralVae = FluxVaeDecoder.Open(vaePath);
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"Neural VAE decoder load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                _neuralVae = null;
                FallbackException ??= ex;
            }

            try
            {
                _neuralVaeEncoder = FluxVaeEncoder.Open(vaePath);
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"Neural VAE encoder load skipped: {ex.GetType().FullName}: {ex.Message}", ex);
                _neuralVaeEncoder = null;
            }
        }

        string? clipPath = clipSafetensorsPath;
        if (string.IsNullOrEmpty(clipPath))
        {
            if (File.Exists("models/clip_l.safetensors")) clipPath = "models/clip_l.safetensors";
            else if (File.Exists(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", "clip_l.safetensors")))
                clipPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", "clip_l.safetensors");
        }

        if (!string.IsNullOrEmpty(clipPath) && File.Exists(clipPath))
        {
            try
            {
                _clipEncoder = FluxClipEncoder.Open(clipPath);
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"CLIP encoder load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                _clipEncoder = null;
                FallbackException ??= ex;
            }
        }

        if (_conditioningProvider == null)
        {
            string? t5Path = t5GgufPath;
            if (string.IsNullOrEmpty(t5Path))
            {
                if (File.Exists("models/t5xxl.gguf")) t5Path = "models/t5xxl.gguf";
                else if (File.Exists(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", "t5xxl.gguf")))
                    t5Path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", "t5xxl.gguf");
            }

            if (!string.IsNullOrEmpty(t5Path) && File.Exists(t5Path))
            {
                try
                {
                    _t5Encoder = FluxT5Encoder.Open(t5Path);
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"T5 encoder load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                    _t5Encoder = null;
                    FallbackException ??= ex;
                }
            }
        }

        if (_model.DiffusionArch == UniversalArchitecture.Flux)
        {
            try
            {
                _fluxDit = FluxDiT.Open(_model.Gguf.FilePath);
                if (_loraStack != null)
                    _fluxDit.LoraStack = _loraStack;
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning($"Flux DiT load failed: {ex.GetType().FullName}: {ex.Message}", ex);
                _fluxDit = null;
                FallbackException ??= ex;
            }
        }
    }

    private void EnsureFluxComponentsLoaded(bool requireVaeEncoder = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_model.DiffusionArch != UniversalArchitecture.Flux)
        {
            throw new NotSupportedException(
                $"Diffusion architecture '{_model.DiffusionArch}' is not supported by DiffusionGgufPipeline. " +
                "Only UniversalArchitecture.Flux (Flux.1) is currently implemented; procedural fallback has been disabled.");
        }

        if (_fluxDit == null)
        {
            throw new FileNotFoundException(
                "Flux.1 DiT weights failed to load from the GGUF model.",
                FallbackException);
        }

        if (_clipEncoder == null && _conditioningProvider == null)
        {
            throw new FileNotFoundException(
                "Flux CLIP-L text encoder weights (clip_l.safetensors) or an IPromptConditioningProvider are required for Flux.1 generation. Weightless fallback has been disabled.",
                FallbackException);
        }

        if (_t5Encoder == null && _conditioningProvider == null)
        {
            throw new FileNotFoundException(
                "Flux T5-XXL text encoder weights (t5xxl.gguf) or an IPromptConditioningProvider are required for Flux.1 generation. Weightless ASCII fallback has been disabled.",
                FallbackException);
        }

        if (_neuralVae == null)
        {
            throw new FileNotFoundException(
                "Flux neural VAE decoder weights (ae.safetensors) are required for Flux.1 generation. Procedural VAE fallback has been disabled.",
                FallbackException);
        }

        if (requireVaeEncoder && _neuralVaeEncoder == null)
        {
            throw new FileNotFoundException(
                "Flux neural VAE encoder weights (encoder.* tensors inside ae.safetensors) are required for Img2Img, Inpainting, and RF-Inversion.",
                FallbackException);
        }
    }

    /// <summary>
    /// Executes end-to-end text-to-image generation from prompt using pre-trained Flux.1 GGUF weights.
    /// </summary>
    public ImageGenerationResult Generate(
        string prompt,
        int? width = null,
        int? height = null,
        int? numSteps = null,
        float cfgScale = 3.5f,
        int? seed = null)
    {
        return Generate(
            prompt,
            new FluxGenerationOptions
            {
                Width = width,
                Height = height,
                NumSteps = numSteps,
                GuidanceScale = cfgScale,
                Seed = seed,
                Solver = FlowSolverKind.Euler,
                UseDynamicTimeShift = true,
                EvictDiTBeforeVaeDecode = true
            });
    }

    /// <summary>
    /// Executes end-to-end text-to-image generation with full Wave 1+2 controls:
    /// multi-order ODE solvers (Euler, Heun, Midpoint, DPM-Solver++ 2M, UniPC-2M), FLUX dynamic mu time-shift,
    /// guidance distillation or two-stream CFG / CFG-Zero* / APG, training-free DiT step forecasting
    /// (FirstBlockCache / TeaCache / TaylorSeer), and pre-VAE GPU weight eviction for 8 GB VRAM budgets.
    /// </summary>
    public ImageGenerationResult Generate(string prompt, FluxGenerationOptions options)
    {
        EnsureFluxComponentsLoaded();
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(options);

        var sw = Stopwatch.StartNew();

        int targetW = options.Width ?? _model.RecommendedResolution;
        int targetH = options.Height ?? _model.RecommendedResolution;
        ValidateImageDimensions(targetW, targetH);

        int steps = options.NumSteps ?? _model.RecommendedSteps;
        int channels = _model.InChannels;
        int latentW = targetW / 8;
        int latentH = targetH / 8;
        int latentSize = checked(channels * latentH * latentW);

        var latents = new float[latentSize];
        FillGaussianNoise(latents, options.Seed);

        var scheduler = BuildScheduler(
            steps,
            targetW,
            targetH,
            _fluxDit!.HasGuidanceEmbedding,
            options.UseDynamicTimeShift,
            options.ExplicitTimeShift);

        RunFluxDenoisingPipeline(
            latents,
            latentH,
            latentW,
            channels,
            scheduler.Timesteps,
            prompt,
            options,
            knownCleanLatents: ReadOnlySpan<float>.Empty,
            inpaintNoise: ReadOnlySpan<float>.Empty,
            inpaintLatentMask: ReadOnlySpan<float>.Empty);

        byte[] rgbPixels = DecodeLatentsWithVramHygiene(latents, latentH, latentW, targetW, targetH, options.EvictDiTBeforeVaeDecode);

        sw.Stop();
        float pxPerSec = (targetW * targetH) / (float)Math.Max(sw.Elapsed.TotalSeconds, 1e-6);

        return new ImageGenerationResult(
            Width: targetW,
            Height: targetH,
            Steps: steps,
            ElapsedMilliseconds: sw.ElapsedMilliseconds,
            PixelsPerSecond: pxPerSec,
            RgbPixels: rgbPixels);
    }

    /// <summary>
    /// Executes Image-to-Image (SDEdit) generation by encoding <paramref name="sourceRgb"/> through
    /// <see cref="FluxVaeEncoder"/>, interpolating flow noise to <paramref name="strength"/> in <c>(0, 1]</c>,
    /// denoising along the sliced rectified-flow trajectory, and decoding back to RGB24.
    /// </summary>
    public ImageGenerationResult GenerateImg2Img(
        string prompt,
        ReadOnlySpan<byte> sourceRgb,
        int width,
        int height,
        float strength = 0.75f,
        FluxGenerationOptions? options = null)
    {
        EnsureFluxComponentsLoaded(requireVaeEncoder: true);
        ArgumentNullException.ThrowIfNull(prompt);
        ValidateImageDimensions(width, height);
        if (!float.IsFinite(strength) || strength <= 0f || strength > 1f)
            throw new ArgumentOutOfRangeException(nameof(strength), "strength must be in (0, 1].");

        options ??= new FluxGenerationOptions();
        var sw = Stopwatch.StartNew();

        int steps = options.NumSteps ?? _model.RecommendedSteps;
        int channels = _model.InChannels;
        int latentW = width / 8;
        int latentH = height / 8;
        int latentSize = checked(channels * latentH * latentW);

        var cleanLatents = new float[latentSize];
        var swEnc = Stopwatch.StartNew();
        _neuralVaeEncoder!.Encode(sourceRgb, height, width, cleanLatents);
        GlacierDiagnostics.LogInformation(
            $"[PIPELINE TIMING] VAE Latent Encode ({width}x{height} -> {latentW}x{latentH}): {swEnc.ElapsedMilliseconds} ms");

        var scheduler = BuildScheduler(
            steps,
            width,
            height,
            _fluxDit!.HasGuidanceEmbedding,
            options.UseDynamicTimeShift,
            options.ExplicitTimeShift);
        ReadOnlySpan<float> subTimesteps = scheduler.SliceForStrength(strength);

        var noise = new float[latentSize];
        FillGaussianNoise(noise, options.Seed);

        var latents = new float[latentSize];
        FlowMatchingScheduler.AddFlowNoise(cleanLatents, noise, subTimesteps[0], latents);

        RunFluxDenoisingPipeline(
            latents,
            latentH,
            latentW,
            channels,
            subTimesteps,
            prompt,
            options,
            knownCleanLatents: ReadOnlySpan<float>.Empty,
            inpaintNoise: ReadOnlySpan<float>.Empty,
            inpaintLatentMask: ReadOnlySpan<float>.Empty);

        byte[] rgbPixels = DecodeLatentsWithVramHygiene(latents, latentH, latentW, width, height, options.EvictDiTBeforeVaeDecode);

        sw.Stop();
        float pxPerSec = (width * height) / (float)Math.Max(sw.Elapsed.TotalSeconds, 1e-6);

        return new ImageGenerationResult(
            Width: width,
            Height: height,
            Steps: subTimesteps.Length - 1,
            ElapsedMilliseconds: sw.ElapsedMilliseconds,
            PixelsPerSecond: pxPerSec,
            RgbPixels: rgbPixels);
    }

    /// <summary>
    /// Executes soft-mask Flow-Matching inpainting. <paramref name="mask"/> may be supplied at either
    /// pixel resolution (<c>height * width</c>) or latent resolution (<c>(height / 8) * (width / 8)</c>),
    /// where <c>1.0</c> denotes regions to generate/inpaint and <c>0.0</c> preserves the known source image.
    /// </summary>
    public ImageGenerationResult Inpaint(
        string prompt,
        ReadOnlySpan<byte> sourceRgb,
        ReadOnlySpan<float> mask,
        int width,
        int height,
        float strength = 1.0f,
        FluxGenerationOptions? options = null)
    {
        EnsureFluxComponentsLoaded(requireVaeEncoder: true);
        ArgumentNullException.ThrowIfNull(prompt);
        ValidateImageDimensions(width, height);
        if (!float.IsFinite(strength) || strength <= 0f || strength > 1f)
            throw new ArgumentOutOfRangeException(nameof(strength), "strength must be in (0, 1].");

        options ??= new FluxGenerationOptions();
        var sw = Stopwatch.StartNew();

        int steps = options.NumSteps ?? _model.RecommendedSteps;
        int channels = _model.InChannels;
        int latentW = width / 8;
        int latentH = height / 8;
        int latentSpatial = checked(latentH * latentW);
        int latentSize = checked(channels * latentSpatial);

        float[] latentMask;
        int pixelCount = checked(height * width);
        if (mask.Length == latentSpatial)
        {
            latentMask = new float[latentSpatial];
            for (int i = 0; i < latentSpatial; i++)
                latentMask[i] = Math.Clamp(mask[i], 0f, 1f);
        }
        else if (mask.Length == pixelCount)
        {
            latentMask = DownsamplePixelMaskToLatent(mask, height, width, downsampleFactor: 8);
        }
        else
        {
            throw new ArgumentException(
                $"mask length ({mask.Length}) must match either pixel resolution ({pixelCount}) or latent resolution ({latentSpatial}).",
                nameof(mask));
        }

        var knownClean = new float[latentSize];
        _neuralVaeEncoder!.Encode(sourceRgb, height, width, knownClean);

        var scheduler = BuildScheduler(
            steps,
            width,
            height,
            _fluxDit!.HasGuidanceEmbedding,
            options.UseDynamicTimeShift,
            options.ExplicitTimeShift);
        ReadOnlySpan<float> subTimesteps = scheduler.SliceForStrength(strength);

        var noise = new float[latentSize];
        FillGaussianNoise(noise, options.Seed);

        var latents = new float[latentSize];
        FlowMatchingScheduler.AddFlowNoise(knownClean, noise, subTimesteps[0], latents);
        FlowMatchingScheduler.ApplyInpaintMask(latents, knownClean, noise, latentMask, channels, latentSpatial, subTimesteps[0]);

        RunFluxDenoisingPipeline(
            latents,
            latentH,
            latentW,
            channels,
            subTimesteps,
            prompt,
            options,
            knownCleanLatents: knownClean,
            inpaintNoise: noise,
            inpaintLatentMask: latentMask);

        byte[] rgbPixels = DecodeLatentsWithVramHygiene(latents, latentH, latentW, width, height, options.EvictDiTBeforeVaeDecode);

        sw.Stop();
        float pxPerSec = (width * height) / (float)Math.Max(sw.Elapsed.TotalSeconds, 1e-6);

        return new ImageGenerationResult(
            Width: width,
            Height: height,
            Steps: subTimesteps.Length - 1,
            ElapsedMilliseconds: sw.ElapsedMilliseconds,
            PixelsPerSecond: pxPerSec,
            RgbPixels: rgbPixels);
    }

    /// <summary>
    /// Performs deterministic controlled RF-Inversion (Rout et al., ICLR 2025) from a real RGB image
    /// (<c>t = 0 -&gt; t = 1</c>), returning the inverted latent noise field <c>x_1</c> ready for semantic editing
    /// via <see cref="EditFromInvertedLatents"/>.
    /// </summary>
    public float[] InvertLatents(
        ReadOnlySpan<byte> sourceRgb,
        int width,
        int height,
        string? sourcePrompt = null,
        int numSteps = 20,
        float eta = 0.7f,
        int? seed = null,
        FluxGenerationOptions? options = null)
    {
        EnsureFluxComponentsLoaded(requireVaeEncoder: true);
        ValidateImageDimensions(width, height);
        if (numSteps < 1) throw new ArgumentOutOfRangeException(nameof(numSteps));
        if (!float.IsFinite(eta) || eta < 0f || eta > 1f)
            throw new ArgumentOutOfRangeException(nameof(eta), "eta must be in [0, 1].");

        options ??= new FluxGenerationOptions();
        int channels = _model.InChannels;
        int latentW = width / 8;
        int latentH = height / 8;
        int latentSize = checked(channels * latentH * latentW);

        var latents = new float[latentSize];
        _neuralVaeEncoder!.Encode(sourceRgb, height, width, latents);

        var targetNoise = new float[latentSize];
        FillGaussianNoise(targetNoise, seed ?? options.Seed);

        var forwardTimesteps = BuildForwardInversionSchedule(
            numSteps,
            width,
            height,
            _fluxDit!.HasGuidanceEmbedding,
            options.UseDynamicTimeShift,
            options.ExplicitTimeShift);

        int numTxtTokens = Math.Max(1, options.NumTextTokens);
        var (contextTxt, actualTxtTokens, pooledY) = EncodeConditioning(sourcePrompt ?? string.Empty, numTxtTokens);

        FluxLoraStack? previousLora = _fluxDit!.LoraStack;
        if (options.LoraStack != null)
            _fluxDit.LoraStack = options.LoraStack;

        try
        {
        RunRfInversionTrajectory(
            latents,
            targetNoise,
            forwardTimesteps,
            eta,
            (curLatents, t, _, modelVel) =>
            {
                _fluxDit.PredictVelocity(
                    curLatents,
                    latentH,
                    latentW,
                    t,
                    pooledY,
                    contextTxt,
                    actualTxtTokens,
                    modelVel,
                    guidanceScale: 1.0f);
            });
        }
        finally
        {
            if (options.LoraStack != null)
                _fluxDit.LoraStack = previousLora;
        }

        return latents;
    }

    /// <summary>
    /// Runs reverse denoising from previously inverted RF-Inversion latents (<see cref="InvertLatents"/>)
    /// under a new <paramref name="targetPrompt"/> to perform structure-preserving semantic editing.
    /// </summary>
    public ImageGenerationResult EditFromInvertedLatents(
        ReadOnlySpan<float> invertedLatents,
        string targetPrompt,
        int width,
        int height,
        FluxGenerationOptions? options = null)
    {
        EnsureFluxComponentsLoaded();
        ArgumentNullException.ThrowIfNull(targetPrompt);
        ValidateImageDimensions(width, height);

        options ??= new FluxGenerationOptions();
        var sw = Stopwatch.StartNew();

        int steps = options.NumSteps ?? _model.RecommendedSteps;
        int channels = _model.InChannels;
        int latentW = width / 8;
        int latentH = height / 8;
        int latentSize = checked(channels * latentH * latentW);
        if (invertedLatents.Length < latentSize)
            throw new ArgumentException($"invertedLatents length ({invertedLatents.Length}) < expected ({latentSize}).", nameof(invertedLatents));

        var latents = new float[latentSize];
        invertedLatents.Slice(0, latentSize).CopyTo(latents);

        var scheduler = BuildScheduler(
            steps,
            width,
            height,
            _fluxDit!.HasGuidanceEmbedding,
            options.UseDynamicTimeShift,
            options.ExplicitTimeShift);

        RunFluxDenoisingPipeline(
            latents,
            latentH,
            latentW,
            channels,
            scheduler.Timesteps,
            targetPrompt,
            options,
            knownCleanLatents: ReadOnlySpan<float>.Empty,
            inpaintNoise: ReadOnlySpan<float>.Empty,
            inpaintLatentMask: ReadOnlySpan<float>.Empty);

        byte[] rgbPixels = DecodeLatentsWithVramHygiene(latents, latentH, latentW, width, height, options.EvictDiTBeforeVaeDecode);

        sw.Stop();
        float pxPerSec = (width * height) / (float)Math.Max(sw.Elapsed.TotalSeconds, 1e-6);

        return new ImageGenerationResult(
            Width: width,
            Height: height,
            Steps: steps,
            ElapsedMilliseconds: sw.ElapsedMilliseconds,
            PixelsPerSecond: pxPerSec,
            RgbPixels: rgbPixels);
    }

    /// <summary>
    /// Box-averages a pixel-space soft mask <c>[height, width]</c> into latent resolution
    /// <c>[height / downsampleFactor, width / downsampleFactor]</c>, clamped to <c>[0, 1]</c>.
    /// </summary>
    public static float[] DownsamplePixelMaskToLatent(
        ReadOnlySpan<float> pixelMask,
        int height,
        int width,
        int downsampleFactor = 8)
    {
        if (downsampleFactor <= 0) throw new ArgumentOutOfRangeException(nameof(downsampleFactor));
        if (height < downsampleFactor || (height % downsampleFactor) != 0)
            throw new ArgumentOutOfRangeException(nameof(height), $"height ({height}) must be a positive multiple of {downsampleFactor}.");
        if (width < downsampleFactor || (width % downsampleFactor) != 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"width ({width}) must be a positive multiple of {downsampleFactor}.");
        if (pixelMask.Length < checked(height * width))
            throw new ArgumentException($"pixelMask length ({pixelMask.Length}) < height * width ({height * width}).", nameof(pixelMask));

        int latentH = height / downsampleFactor;
        int latentW = width / downsampleFactor;
        var latentMask = new float[checked(latentH * latentW)];
        float invArea = 1.0f / (downsampleFactor * downsampleFactor);

        for (int ly = 0; ly < latentH; ly++)
        {
            int py0 = ly * downsampleFactor;
            for (int lx = 0; lx < latentW; lx++)
            {
                int px0 = lx * downsampleFactor;
                float sum = 0f;
                for (int dy = 0; dy < downsampleFactor; dy++)
                {
                    int rowBase = (py0 + dy) * width + px0;
                    for (int dx = 0; dx < downsampleFactor; dx++)
                    {
                        sum += Math.Clamp(pixelMask[rowBase + dx], 0f, 1f);
                    }
                }
                latentMask[ly * latentW + lx] = Math.Clamp(sum * invArea, 0f, 1f);
            }
        }

        return latentMask;
    }

    internal static FlowMatchingScheduler BuildScheduler(
        int steps,
        int width,
        int height,
        bool hasGuidanceEmbedding,
        bool useDynamicTimeShift,
        float? explicitTimeShift)
    {
        if (explicitTimeShift.HasValue)
            return new FlowMatchingScheduler(steps, explicitTimeShift.Value);

        if (useDynamicTimeShift && (steps > 4 || hasGuidanceEmbedding))
            return FlowMatchingScheduler.CreateFluxDynamic(steps, width, height);

        return new FlowMatchingScheduler(steps, timeShift: 1.0f);
    }

    internal static float[] BuildForwardInversionSchedule(
        int numSteps,
        int width,
        int height,
        bool hasGuidanceEmbedding,
        bool useDynamicTimeShift,
        float? explicitTimeShift)
    {
        if (!explicitTimeShift.HasValue && useDynamicTimeShift && (numSteps > 4 || hasGuidanceEmbedding))
        {
            var rev = FlowMatchingScheduler.CreateFluxDynamic(numSteps, width, height).Timesteps;
            var fwd = new float[rev.Length];
            for (int i = 0; i < rev.Length; i++)
                fwd[i] = rev[rev.Length - 1 - i];
            return fwd;
        }

        return FlowMatchingScheduler.BuildInversionTimesteps(numSteps, explicitTimeShift ?? 1.0f);
    }

    internal delegate void VelocityEvaluator(
        ReadOnlySpan<float> currentLatents,
        float timestep,
        int stepIndex,
        bool isPrimaryStage,
        Span<float> outputVelocity);

    internal static void RunDenoisingTrajectory(
        Span<float> latents,
        ReadOnlySpan<float> timesteps,
        FlowSolverKind solver,
        VelocityEvaluator evaluateVelocity,
        ReadOnlySpan<float> knownCleanLatents,
        ReadOnlySpan<float> inpaintNoise,
        ReadOnlySpan<float> inpaintLatentMask,
        int channels,
        int spatialCount)
    {
        int steps = timesteps.Length - 1;
        if (steps <= 0) return;

        int latentSize = latents.Length;
        bool hasInpaint = !inpaintLatentMask.IsEmpty;

        var velocity = new float[latentSize];
        float[]? velocityStage2 = (solver is FlowSolverKind.Heun or FlowSolverKind.Midpoint) ? new float[latentSize] : null;
        float[]? scratchLatents = (solver is FlowSolverKind.Heun or FlowSolverKind.Midpoint) ? new float[latentSize] : null;
        FlowMultistepSolver? multistep = (solver is FlowSolverKind.DpmSolverPlusPlus2M or FlowSolverKind.UniPc2M)
            ? FlowMatchingScheduler.CreateMultistepSolver(solver, latentSize)
            : null;

        for (int step = 0; step < steps; step++)
        {
            float currentT = timesteps[step];
            float nextT = timesteps[step + 1];

            evaluateVelocity(latents, currentT, step, isPrimaryStage: true, velocity);

            switch (solver)
            {
                case FlowSolverKind.Euler:
                    FlowMatchingScheduler.Step(latents, velocity, currentT, nextT);
                    break;

                case FlowSolverKind.Heun:
                    FlowMatchingScheduler.StepHeunPredict(latents, velocity, currentT, nextT, scratchLatents!);
                    evaluateVelocity(scratchLatents!, nextT, step, isPrimaryStage: false, velocityStage2!);
                    FlowMatchingScheduler.StepHeunCorrect(latents, velocity, velocityStage2!, currentT, nextT);
                    break;

                case FlowSolverKind.Midpoint:
                    FlowMatchingScheduler.StepMidpointPredict(latents, velocity, currentT, nextT, scratchLatents!);
                    float midT = 0.5f * (currentT + nextT);
                    evaluateVelocity(scratchLatents!, midT, step, isPrimaryStage: false, velocityStage2!);
                    FlowMatchingScheduler.StepMidpointCorrect(latents, velocityStage2!, currentT, nextT);
                    break;

                case FlowSolverKind.DpmSolverPlusPlus2M:
                case FlowSolverKind.UniPc2M:
                    multistep!.Step(latents, velocity, currentT, nextT);
                    break;

                default:
                    throw new NotSupportedException($"Unsupported flow solver '{solver}'.");
            }

            if (hasInpaint)
            {
                FlowMatchingScheduler.ApplyInpaintMask(
                    latents,
                    knownCleanLatents,
                    inpaintNoise,
                    inpaintLatentMask,
                    channels,
                    spatialCount,
                    nextT);
            }
        }
    }

    internal static void RunRfInversionTrajectory(
        Span<float> latents,
        ReadOnlySpan<float> targetNoise,
        ReadOnlySpan<float> forwardTimesteps,
        float eta,
        Action<ReadOnlySpan<float>, float, int, Span<float>> predictModelVelocity)
    {
        int steps = forwardTimesteps.Length - 1;
        if (steps <= 0) return;

        var modelVel = new float[latents.Length];
        var controlledVel = new float[latents.Length];

        for (int step = 0; step < steps; step++)
        {
            float currentT = forwardTimesteps[step];
            float nextT = forwardTimesteps[step + 1];

            predictModelVelocity(latents, currentT, step, modelVel);
            FlowMatchingScheduler.ComputeRfInversionVelocity(latents, modelVel, targetNoise, currentT, eta, controlledVel);
            FlowMatchingScheduler.Step(latents, controlledVel, currentT, nextT);
        }
    }

    private void RunFluxDenoisingPipeline(
        Span<float> latents,
        int latentH,
        int latentW,
        int channels,
        ReadOnlySpan<float> timesteps,
        string prompt,
        FluxGenerationOptions options,
        ReadOnlySpan<float> knownCleanLatents,
        ReadOnlySpan<float> inpaintNoise,
        ReadOnlySpan<float> inpaintLatentMask)
    {
        int steps = timesteps.Length - 1;
        int latentSize = latents.Length;
        int numTxtTokens = Math.Max(1, options.NumTextTokens);

        var (contextTxt, actualTxtTokens, pooledY) = EncodeConditioning(prompt, numTxtTokens);

        bool useTrueCfg = options.GuidanceScale > 1.0f &&
                          (options.NegativePrompt != null ||
                           (!_fluxDit!.HasGuidanceEmbedding && options.GuidanceMode != FlowGuidanceMode.StandardCfg));

        float[]? negContextTxt = null;
        int negTxtTokens = 0;
        float[]? negPooledY = null;
        float[]? condVelocity = null;
        float[]? uncondVelocity = null;
        ApgMomentumState? apgState = null;

        if (useTrueCfg)
        {
            (negContextTxt, negTxtTokens, negPooledY) = EncodeConditioning(options.NegativePrompt ?? string.Empty, numTxtTokens);
            condVelocity = new float[latentSize];
            uncondVelocity = new float[latentSize];
            if (options.GuidanceMode == FlowGuidanceMode.AdaptiveProjectedGuidance)
            {
                apgState = new ApgMomentumState(latentSize);
            }
        }

        DiTStepForecaster? forecaster = null;
        if (options.Forecaster != null && options.Forecaster.Mode != DiTForecastMode.Disabled)
        {
            DiTStepForecasterOptions fcOpts = options.Forecaster;
            if (useTrueCfg && fcOpts.StreamCount < 2)
            {
                fcOpts = new DiTStepForecasterOptions
                {
                    Mode = fcOpts.Mode,
                    Preset = fcOpts.Preset,
                    Threshold = fcOpts.Threshold,
                    TaylorOrder = fcOpts.TaylorOrder,
                    TaylorInterval = fcOpts.TaylorInterval,
                    WarmupSteps = fcOpts.WarmupSteps,
                    MaxConsecutiveSkips = fcOpts.MaxConsecutiveSkips,
                    StreamCount = 2,
                    ForceFinalStepFull = fcOpts.ForceFinalStepFull
                };
            }

            forecaster = new DiTStepForecaster(fcOpts);
            int tokenH = latentH / _model.PatchSize;
            int tokenW = latentW / _model.PatchSize;
            int imgElemCount = checked(tokenH * tokenW * FluxDiT.HiddenDim);
            forecaster.BeginTrajectory(Math.Max(1, steps), imgElemCount, imgElemCount);
        }

        CfgZeroStarOptions cfgZeroOpts = options.CfgZeroStar ?? CfgZeroStarOptions.Default;
        ApgOptions apgOpts = options.Apg ?? ApgOptions.Default;

        FluxLoraStack? previousLora = _fluxDit!.LoraStack;
        if (options.LoraStack != null)
            _fluxDit.LoraStack = options.LoraStack;

        var swStep = Stopwatch.StartNew();
        try
        {
        RunDenoisingTrajectory(
            latents,
            timesteps,
            options.Solver,
            (curLatents, t, stepIdx, isPrimaryStage, outVel) =>
            {
                var swS = Stopwatch.StartNew();
                DiTStepForecaster? activeFc = isPrimaryStage ? forecaster : null;

                if (!useTrueCfg)
                {
                    _fluxDit!.PredictVelocity(
                        curLatents,
                        latentH,
                        latentW,
                        t,
                        pooledY,
                        contextTxt,
                        actualTxtTokens,
                        outVel,
                        guidanceScale: options.GuidanceScale,
                        stepForecaster: activeFc,
                        forecasterStreamIndex: 0);
                }
                else if (options.GuidanceMode == FlowGuidanceMode.CfgZeroStar &&
                         FlowGuidance.ShouldZeroInitStep(stepIdx, cfgZeroOpts.ZeroInitSteps))
                {
                    outVel.Clear();
                }
                else
                {
                    // Pass guidanceScale=1.0 into DiT when external two-stream CFG is active
                    // so distilled guidance is not double-applied on FLUX.1-dev checkpoints.
                    // Keep condVelocity disjoint from outVel so APG reads intact v_c across passes.
                    _fluxDit!.PredictVelocity(
                        curLatents,
                        latentH,
                        latentW,
                        t,
                        pooledY,
                        contextTxt,
                        actualTxtTokens,
                        condVelocity!,
                        guidanceScale: 1.0f,
                        stepForecaster: activeFc,
                        forecasterStreamIndex: 0);

                    _fluxDit.PredictVelocity(
                        curLatents,
                        latentH,
                        latentW,
                        t,
                        negPooledY!,
                        negContextTxt!,
                        negTxtTokens,
                        uncondVelocity!,
                        guidanceScale: 1.0f,
                        stepForecaster: activeFc,
                        forecasterStreamIndex: 1);

                    switch (options.GuidanceMode)
                    {
                        case FlowGuidanceMode.StandardCfg:
                            FlowGuidance.ApplyStandardCfg(condVelocity!, uncondVelocity!, options.GuidanceScale, outVel);
                            break;
                        case FlowGuidanceMode.CfgZeroStar:
                            FlowGuidance.ApplyCfgZeroStar(condVelocity!, uncondVelocity!, options.GuidanceScale, stepIdx, outVel, out _, cfgZeroOpts);
                            break;
                        case FlowGuidanceMode.AdaptiveProjectedGuidance:
                            FlowGuidance.ApplyAdaptiveProjectedGuidance(condVelocity!, uncondVelocity!, options.GuidanceScale, outVel, apgOpts, apgState);
                            break;
                        default:
                            throw new NotSupportedException($"Unsupported guidance mode '{options.GuidanceMode}'.");
                    }
                }

                GlacierDiagnostics.LogInformation(
                    $"[PIPELINE TIMING] Step {stepIdx + 1}/{steps} (stage={(isPrimaryStage ? 1 : 2)}, solver={options.Solver}): {swS.ElapsedMilliseconds} ms");
            },
            knownCleanLatents,
            inpaintNoise,
            inpaintLatentMask,
            channels,
            latentH * latentW);
        }
        finally
        {
            if (options.LoraStack != null)
                _fluxDit.LoraStack = previousLora;
        }

        swStep.Stop();
        if (forecaster != null)
        {
            GlacierDiagnostics.LogInformation(
                $"[PIPELINE TIMING] Total DiT Trajectory ({steps} steps, solver={options.Solver}, forecaster={forecaster.Mode} hits={forecaster.CacheHits}/{forecaster.TotalSteps}): {swStep.ElapsedMilliseconds} ms");
        }
        else
        {
            GlacierDiagnostics.LogInformation(
                $"[PIPELINE TIMING] Total DiT Trajectory ({steps} steps, solver={options.Solver}): {swStep.ElapsedMilliseconds} ms");
        }
    }

    private (float[] ContextTxt, int NumTxtTokens, float[] PooledY) EncodeConditioning(string prompt, int numTxtTokens)
    {
        if (_conditioningProvider != null)
        {
            var (seqEmbeds, seqLen, pooled) = _conditioningProvider.EncodePrompt(prompt, numTxtTokens);
            float[] pooledY = pooled ?? (_clipEncoder != null ? _clipEncoder.EncodePrompt(prompt) : new float[768]);
            return (seqEmbeds, seqLen, pooledY);
        }

        float[] clipPooled = _clipEncoder!.EncodePrompt(prompt);
        float[] t5Embeds = _t5Encoder!.Encode(prompt, seqLen: numTxtTokens);
        return (t5Embeds, numTxtTokens, clipPooled);
    }

    private byte[] DecodeLatentsWithVramHygiene(
        ReadOnlySpan<float> latents,
        int latentH,
        int latentW,
        int targetW,
        int targetH,
        bool evictDiTBeforeVaeDecode)
    {
        if (evictDiTBeforeVaeDecode)
        {
            _fluxDit?.EvictGpuWeights();
        }

        var rgbPixels = new byte[checked(targetW * targetH * 3)];
        var swVae = Stopwatch.StartNew();
        _neuralVae!.Decode(latents, latentH, latentW, rgbPixels);
        GlacierDiagnostics.LogInformation(
            $"[PIPELINE TIMING] VAE Latent Decode ({latentW}x{latentH} -> {targetW}x{targetH}): {swVae.ElapsedMilliseconds} ms");
        return rgbPixels;
    }

    private static void ValidateImageDimensions(int width, int height)
    {
        if (width < 16 || (width % 16) != 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"width ({width}) must be a positive multiple of 16 for FLUX.1.");
        if (height < 16 || (height % 16) != 0)
            throw new ArgumentOutOfRangeException(nameof(height), $"height ({height}) must be a positive multiple of 16 for FLUX.1.");
    }

    private static void FillGaussianNoise(Span<float> dst, int? seed)
    {
        var rng = seed.HasValue ? new Random(seed.Value) : new Random();
        int len = dst.Length;
        for (int i = 0; i < len; i += 2)
        {
            float u1 = MathF.Max(1e-7f, (float)rng.NextDouble());
            float u2 = (float)rng.NextDouble();
            float mag = MathF.Sqrt(-2.0f * MathF.Log(u1));
            float z0 = mag * MathF.Cos(2.0f * MathF.PI * u2);
            float z1 = mag * MathF.Sin(2.0f * MathF.PI * u2);

            dst[i] = z0;
            if (i + 1 < len) dst[i + 1] = z1;
        }
    }

    /// <summary>
    /// Generates a multi-frame video sequence via keyframe Flux.1 DiT inference and Neural Flux VAE decoding.
    /// </summary>
    public Glacier.Media.Video.VideoGenerationResult GenerateVideo(
        string prompt,
        int? width = null,
        int? height = null,
        int numFrames = 8,
        int fps = 8,
        int? numSteps = null,
        int? seed = null)
    {
        EnsureFluxComponentsLoaded();
        ArgumentNullException.ThrowIfNull(prompt);

        var sw = Stopwatch.StartNew();

        int targetW = width ?? 256;
        int targetH = height ?? 256;
        ValidateImageDimensions(targetW, targetH);

        int steps = numSteps ?? 4;
        int channels = _model.InChannels;

        int latentW = targetW / 8;
        int latentH = targetH / 8;
        int frameLatentSize = checked(channels * latentH * latentW);

        int keyframeCount = Math.Clamp((numFrames + 2) / 3, 2, 4);

        const int numTxtTokens = 64;
        var (contextTxt, actualTxtTokens, pooledY) = EncodeConditioning(prompt, numTxtTokens);

        var keyframeLatents = new List<float[]>(keyframeCount);
        var rng = seed.HasValue ? new Random(seed.Value) : new Random();

        var baseNoise = new float[frameLatentSize];
        for (int i = 0; i < frameLatentSize; i += 2)
        {
            float u1 = MathF.Max(1e-7f, (float)rng.NextDouble());
            float u2 = (float)rng.NextDouble();
            float mag = MathF.Sqrt(-2.0f * MathF.Log(u1));
            baseNoise[i] = mag * MathF.Cos(2.0f * MathF.PI * u2);
            if (i + 1 < frameLatentSize) baseNoise[i + 1] = mag * MathF.Sin(2.0f * MathF.PI * u2);
        }

        for (int k = 0; k < keyframeCount; k++)
        {
            float u = (keyframeCount <= 1) ? 0.0f : (float)k / (keyframeCount - 1);
            GlacierDiagnostics.LogInformation($"[NEURAL VIDEO] Denoising Keyframe {k + 1}/{keyframeCount} (progression={u:F2})...");

            var currentLatents = new float[frameLatentSize];
            float correlation = MathF.Cos(u * 0.40f);
            float innovation = MathF.Sin(u * 0.40f);

            for (int i = 0; i < frameLatentSize; i += 2)
            {
                float u1 = MathF.Max(1e-7f, (float)rng.NextDouble());
                float u2 = (float)rng.NextDouble();
                float mag = MathF.Sqrt(-2.0f * MathF.Log(u1));
                float z0 = mag * MathF.Cos(2.0f * MathF.PI * u2);
                float z1 = mag * MathF.Sin(2.0f * MathF.PI * u2);

                currentLatents[i] = baseNoise[i] * correlation + z0 * innovation;
                if (i + 1 < frameLatentSize)
                {
                    currentLatents[i + 1] = baseNoise[i + 1] * correlation + z1 * innovation;
                }
            }

            var scheduler = new FlowMatchingScheduler(steps);
            var timesteps = scheduler.Timesteps;
            var velocity = new float[frameLatentSize];

            for (int step = 0; step < steps; step++)
            {
                float currentT = timesteps[step];
                float nextT = timesteps[step + 1];

                _fluxDit!.PredictVelocity(currentLatents, latentH, latentW, currentT, pooledY, contextTxt, actualTxtTokens, velocity);
                FlowMatchingScheduler.Step(currentLatents, velocity, currentT, nextT);
            }

            keyframeLatents.Add(currentLatents);
        }

        // Evict DiT GPU weights before decoding all interpolated frames through the VAE
        _fluxDit?.EvictGpuWeights();

        var frames = new List<byte[]>(numFrames);
        int frameRgbBytes = checked(targetW * targetH * 3);
        var interpolatedLatent = new float[frameLatentSize];

        for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
        {
            float u = (numFrames <= 1) ? 0.0f : (float)frameIdx / (numFrames - 1);
            float tKey = u * (keyframeCount - 1);
            int k1 = (int)MathF.Floor(tKey);
            int k2 = Math.Min(k1 + 1, keyframeCount - 1);
            int k0 = Math.Max(0, k1 - 1);
            int k3 = Math.Min(keyframeCount - 1, k2 + 1);
            float s = tKey - k1;

            float s2 = s * s;
            float s3 = s2 * s;
            float w0 = 0.5f * (-s + 2.0f * s2 - s3);
            float w1 = 0.5f * (2.0f - 5.0f * s2 + 3.0f * s3);
            float w2 = 0.5f * (s + 4.0f * s2 - 3.0f * s3);
            float w3 = 0.5f * (-s2 + s3);

            var p0 = keyframeLatents[k0];
            var p1 = keyframeLatents[k1];
            var p2 = keyframeLatents[k2];
            var p3 = keyframeLatents[k3];

            for (int i = 0; i < frameLatentSize; i++)
            {
                interpolatedLatent[i] = w0 * p0[i] + w1 * p1[i] + w2 * p2[i] + w3 * p3[i];
            }

            byte[] frameBytes = new byte[frameRgbBytes];
            _neuralVae!.Decode(interpolatedLatent, latentH, latentW, frameBytes);
            frames.Add(frameBytes);
        }

        sw.Stop();

        return new Glacier.Media.Video.VideoGenerationResult(
            frames,
            targetW,
            targetH,
            fps,
            sw.ElapsedMilliseconds,
            prompt,
            Glacier.Media.Video.CameraMotion.ZoomIn);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _model.Dispose();
            _vaeModel?.Dispose();
            _neuralVae?.Dispose();
            _neuralVaeEncoder?.Dispose();
            _fluxDit?.Dispose();
            _clipEncoder?.Dispose();
            _t5Encoder?.Dispose();
            if (_ownsConditioningProvider)
            {
                _conditioningProvider?.Dispose();
            }
            _disposed = true;
        }
    }
}
