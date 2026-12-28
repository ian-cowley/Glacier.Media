namespace Glacier.Media.Image.Flux;

using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;

/// <summary>
/// Pure C# .NET 10 Diffusion Transformer (DiT) backbone executing FLUX.1-schnell and FLUX.1-dev.
/// Maps 19 DoubleStreamBlocks and 38 SingleStreamBlocks directly from GGUF weights
/// with 3D-RoPE, QK-Norm, AdaLN modulation, optional guidance distillation embedding,
/// dual-vendor GPU acceleration (NVIDIA CUDA + AMD ROCm/HIP via <see cref="MediaGpuRuntime"/>),
/// hardware WMMA/MMA_Q8 quantized GEMM, and AVX-512 SIMD CPU fallback.
/// </summary>
public sealed unsafe partial class FluxDiT : IDisposable
{
    public const int HiddenDim = 3072;
    public const int NumHeads = 24;
    public const int HeadDim = 128;
    public const int InChannels = 16;
    public const int PatchSize = 2;
    public const int PatchDim = PatchSize * PatchSize * InChannels; // 64
    public const int DoubleBlocksCount = 19;
    public const int SingleBlocksCount = 38;

    private readonly GgufFile _gguf;

    // Prelude weights
    private readonly GgufTensorInfo _imgInW, _imgInB;
    private readonly GgufTensorInfo _txtInW, _txtInB;
    private readonly GgufTensorInfo _timeIn1W, _timeIn1B, _timeIn2W, _timeIn2B;
    private readonly GgufTensorInfo? _vecIn1W, _vecIn1B, _vecIn2W, _vecIn2B;
    private readonly GgufTensorInfo? _guidanceIn1W, _guidanceIn1B, _guidanceIn2W, _guidanceIn2B;

    // Double stream blocks
    private readonly DoubleBlockWeights[] _doubleBlocks = new DoubleBlockWeights[DoubleBlocksCount];

    // Single stream blocks
    private readonly SingleBlockWeights[] _singleBlocks = new SingleBlockWeights[SingleBlocksCount];

    // Final layer weights
    private readonly GgufTensorInfo _finalAdaLnW, _finalAdaLnB;
    private readonly GgufTensorInfo _finalLinearW, _finalLinearB;

    // Modulation and vector scratch memory
    private readonly float* _imgModBuffer;    // [18432]
    private readonly float* _txtModBuffer;    // [18432]
    private readonly float* _singleModBuffer; // [9216]
    private readonly float* _finalModBuffer;  // [6144]
    private readonly float* _vecBuffer;       // [3072]
    private readonly float* _siluVecBuffer;   // [3072]

    // Max capacity & lazy host scratch memory
    private readonly int _maxTokens;
    private float* _scratchBuffer;
    private nuint _scratchSizeBytes;
    private bool _scratchFullCpuAllocated;
    private float* _cpuAttnQ;
    private float* _cpuAttnK;
    private float* _cpuAttnV;
    private int _cpuAttnCapacityTokens;
    private bool _disposed;

    // Cached 3D RoPE tables across diffusion steps
    private float[]? _cachedRopeCos;
    private float[]? _cachedRopeSin;
    private int _cachedRopeTxt = -1;
    private int _cachedRopeH = -1;
    private int _cachedRopeW = -1;
    private bool _cachedRopeUploadedToGpu;

    // Reusable steady-state DiTStepForecaster scratch arrays (allocated lazily only when forecasting is enabled)
    private float[]? _forecasterInputImg;
    private float[]? _forecasterBlock0Img;
    private float[]? _forecasterScratch;

    // Dual-vendor GPU Hardware Acceleration (CUDA + ROCm/HIP)
    private readonly MediaGpuRuntime? _gpu;
    private readonly IntPtr _fnAttnBidirectionalBatch;
    private readonly IntPtr _fnQkvPrep;
    private readonly IntPtr _fnGeluConcat;
    private readonly IntPtr _fnGelu;
    private readonly IntPtr _fnAdaLn;
    private readonly IntPtr _fnResidualGated;
    private IntPtr _dFinalLinearW = IntPtr.Zero, _dFinalLinearB = IntPtr.Zero;
    private IntPtr _dXDevice = IntPtr.Zero;
    private IntPtr _dYDevice = IntPtr.Zero;
    private nuint _dXDeviceCapacity = 0;
    private nuint _dYDeviceCapacity = 0;

    // GPU In-VRAM Activation Resident Pipeline Buffers
    // Note: _dQ/_dK/_dV alias _dConcatBuf (3 * 3072 = 9216 <= 15360 floats/token) since their live ranges are disjoint.
    private IntPtr _dSingleStream = IntPtr.Zero;
    private IntPtr _dNormBuf = IntPtr.Zero;
    private IntPtr _dQkvMlpBuf = IntPtr.Zero;
    private IntPtr _dAttnOut = IntPtr.Zero;
    private IntPtr _dConcatBuf = IntPtr.Zero;
    private IntPtr _dQ = IntPtr.Zero;
    private IntPtr _dK = IntPtr.Zero;
    private IntPtr _dV = IntPtr.Zero;
    private IntPtr _dRopeCos = IntPtr.Zero;
    private IntPtr _dRopeSin = IntPtr.Zero;
    private IntPtr _dSingleMod = IntPtr.Zero;
    private IntPtr _dDoubleModImg = IntPtr.Zero;
    private IntPtr _dDoubleModTxt = IntPtr.Zero;
    private IntPtr _dFinalOut = IntPtr.Zero;
    private int _allocatedGpuTokens = 0;

    private bool _fullGpuMode = false;
    private bool _doubleBlocksLoaded = false;
    private bool _singleBlocksLoaded = false;

    public bool IsGpuAccelerated => _gpu != null;
    public string? GpuDeviceName => _gpu?.DeviceName;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : "Cpu";
    public bool HasGuidanceEmbedding =>
        _guidanceIn1W != null && _guidanceIn1B != null &&
        _guidanceIn2W != null && _guidanceIn2B != null;

    /// <summary>
    /// Optional runtime multi-LoRA stack applied to FLUX double-block, single-block, and prelude/final
    /// linear projections without dequantizing base GGUF weights. Zero overhead when <see langword="null"/>.
    /// </summary>
    public FluxLoraStack? LoraStack { get; set; }

    /// <summary>
    /// Optional SVDQuant (<c>W4A4</c> INT4 Tensor Core + FP16 Rank-32 residual) layer weights applied
    /// via <see cref="Glacier.Inference.Gpu.CudaSvdQuantRunner.ForwardFp32"/> on SM80+ NVIDIA CUDA GPUs.
    /// Composes cleanly with <see cref="LoraStack"/> and falls back gracefully to GGUF weights when unset
    /// or on non-CUDA / HIP / pre-SM80 backends.
    /// </summary>
    public FluxSvdQuantWeights? SvdQuantWeights { get; set; }

    private sealed class DoubleBlockWeights
    {
        public string ImgModKey = "", TxtModKey = "";
        public string ImgQkvKey = "", TxtQkvKey = "";
        public string ImgProjKey = "", TxtProjKey = "";
        public string ImgMlp0Key = "", ImgMlp2Key = "";
        public string TxtMlp0Key = "", TxtMlp2Key = "";

        public GgufTensorInfo ImgModW = null!, ImgModB = null!;
        public GgufTensorInfo TxtModW = null!, TxtModB = null!;
        public GgufTensorInfo ImgQkvW = null!, ImgQkvB = null!;
        public GgufTensorInfo TxtQkvW = null!, TxtQkvB = null!;
        public GgufTensorInfo ImgQueryNorm = null!, ImgKeyNorm = null!;
        public GgufTensorInfo TxtQueryNorm = null!, TxtKeyNorm = null!;
        public GgufTensorInfo ImgProjW = null!, ImgProjB = null!;
        public GgufTensorInfo TxtProjW = null!, TxtProjB = null!;
        public GgufTensorInfo ImgMlp0W = null!, ImgMlp0B = null!;
        public GgufTensorInfo ImgMlp2W = null!, ImgMlp2B = null!;
        public GgufTensorInfo TxtMlp0W = null!, TxtMlp0B = null!;
        public GgufTensorInfo TxtMlp2W = null!, TxtMlp2B = null!;

        // GPU VRAM Pointers
        public IntPtr D_ImgQkvW, D_ImgQkvB;
        public IntPtr D_TxtQkvW, D_TxtQkvB;
        public IntPtr D_ImgProjW, D_ImgProjB;
        public IntPtr D_TxtProjW, D_TxtProjB;
        public IntPtr D_ImgMlp0W, D_ImgMlp0B;
        public IntPtr D_ImgMlp2W, D_ImgMlp2B;
        public IntPtr D_TxtMlp0W, D_TxtMlp0B;
        public IntPtr D_TxtMlp2W, D_TxtMlp2B;

        public IntPtr D_ImgQueryNorm, D_ImgKeyNorm;
        public IntPtr D_TxtQueryNorm, D_TxtKeyNorm;
    }

    private sealed class SingleBlockWeights
    {
        public string ModKey = "", Lin1Key = "", Lin2Key = "";
        public GgufTensorInfo ModW = null!, ModB = null!;
        public GgufTensorInfo Lin1W = null!, Lin1B = null!;
        public GgufTensorInfo QueryNorm = null!, KeyNorm = null!;
        public GgufTensorInfo Lin2W = null!, Lin2B = null!;

        // GPU VRAM Pointers
        public IntPtr D_Lin1W, D_Lin1B;
        public IntPtr D_Lin2W, D_Lin2B;
        public IntPtr D_QueryNorm, D_KeyNorm;
    }

    private FluxDiT(GgufFile gguf, int maxTokens = 4608, MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        _gguf = gguf;
        _maxTokens = Math.Max(maxTokens, 64);

        _imgInW = gguf.Tensors["img_in.weight"];
        _imgInB = gguf.Tensors["img_in.bias"];
        _txtInW = gguf.Tensors["txt_in.weight"];
        _txtInB = gguf.Tensors["txt_in.bias"];

        _timeIn1W = gguf.Tensors["time_in.in_layer.weight"];
        _timeIn1B = gguf.Tensors["time_in.in_layer.bias"];
        _timeIn2W = gguf.Tensors["time_in.out_layer.weight"];
        _timeIn2B = gguf.Tensors["time_in.out_layer.bias"];

        gguf.TryGetTensor("vector_in.in_layer.weight", out _vecIn1W);
        gguf.TryGetTensor("vector_in.in_layer.bias", out _vecIn1B);
        gguf.TryGetTensor("vector_in.out_layer.weight", out _vecIn2W);
        gguf.TryGetTensor("vector_in.out_layer.bias", out _vecIn2B);

        gguf.TryGetTensor("guidance_in.in_layer.weight", out _guidanceIn1W);
        gguf.TryGetTensor("guidance_in.in_layer.bias", out _guidanceIn1B);
        gguf.TryGetTensor("guidance_in.out_layer.weight", out _guidanceIn2W);
        gguf.TryGetTensor("guidance_in.out_layer.bias", out _guidanceIn2B);

        for (int i = 0; i < DoubleBlocksCount; i++)
        {
            string p = $"double_blocks.{i}.";
            _doubleBlocks[i] = new DoubleBlockWeights
            {
                ImgModKey = p + "img_mod.lin",
                TxtModKey = p + "txt_mod.lin",
                ImgQkvKey = p + "img_attn.qkv",
                TxtQkvKey = p + "txt_attn.qkv",
                ImgProjKey = p + "img_attn.proj",
                TxtProjKey = p + "txt_attn.proj",
                ImgMlp0Key = p + "img_mlp.0",
                ImgMlp2Key = p + "img_mlp.2",
                TxtMlp0Key = p + "txt_mlp.0",
                TxtMlp2Key = p + "txt_mlp.2",
                ImgModW = gguf.Tensors[p + "img_mod.lin.weight"],
                ImgModB = gguf.Tensors[p + "img_mod.lin.bias"],
                TxtModW = gguf.Tensors[p + "txt_mod.lin.weight"],
                TxtModB = gguf.Tensors[p + "txt_mod.lin.bias"],
                ImgQkvW = gguf.Tensors[p + "img_attn.qkv.weight"],
                ImgQkvB = gguf.Tensors[p + "img_attn.qkv.bias"],
                TxtQkvW = gguf.Tensors[p + "txt_attn.qkv.weight"],
                TxtQkvB = gguf.Tensors[p + "txt_attn.qkv.bias"],
                ImgQueryNorm = gguf.Tensors[p + "img_attn.norm.query_norm.scale"],
                ImgKeyNorm = gguf.Tensors[p + "img_attn.norm.key_norm.scale"],
                TxtQueryNorm = gguf.Tensors[p + "txt_attn.norm.query_norm.scale"],
                TxtKeyNorm = gguf.Tensors[p + "txt_attn.norm.key_norm.scale"],
                ImgProjW = gguf.Tensors[p + "img_attn.proj.weight"],
                ImgProjB = gguf.Tensors[p + "img_attn.proj.bias"],
                TxtProjW = gguf.Tensors[p + "txt_attn.proj.weight"],
                TxtProjB = gguf.Tensors[p + "txt_attn.proj.bias"],
                ImgMlp0W = gguf.Tensors[p + "img_mlp.0.weight"],
                ImgMlp0B = gguf.Tensors[p + "img_mlp.0.bias"],
                ImgMlp2W = gguf.Tensors[p + "img_mlp.2.weight"],
                ImgMlp2B = gguf.Tensors[p + "img_mlp.2.bias"],
                TxtMlp0W = gguf.Tensors[p + "txt_mlp.0.weight"],
                TxtMlp0B = gguf.Tensors[p + "txt_mlp.0.bias"],
                TxtMlp2W = gguf.Tensors[p + "txt_mlp.2.weight"],
                TxtMlp2B = gguf.Tensors[p + "txt_mlp.2.bias"]
            };
        }

        for (int i = 0; i < SingleBlocksCount; i++)
        {
            string p = $"single_blocks.{i}.";
            _singleBlocks[i] = new SingleBlockWeights
            {
                ModKey = p + "modulation.lin",
                Lin1Key = p + "linear1",
                Lin2Key = p + "linear2",
                ModW = gguf.Tensors[p + "modulation.lin.weight"],
                ModB = gguf.Tensors[p + "modulation.lin.bias"],
                Lin1W = gguf.Tensors[p + "linear1.weight"],
                Lin1B = gguf.Tensors[p + "linear1.bias"],
                QueryNorm = gguf.Tensors[p + "norm.query_norm.scale"],
                KeyNorm = gguf.Tensors[p + "norm.key_norm.scale"],
                Lin2W = gguf.Tensors[p + "linear2.weight"],
                Lin2B = gguf.Tensors[p + "linear2.bias"]
            };
        }

        _finalAdaLnW = gguf.Tensors["final_layer.adaLN_modulation.1.weight"];
        _finalAdaLnB = gguf.Tensors["final_layer.adaLN_modulation.1.bias"];
        _finalLinearW = gguf.Tensors["final_layer.linear.weight"];
        _finalLinearB = gguf.Tensors["final_layer.linear.bias"];

        // Preallocate modulation buffers (small, fixed size)
        _imgModBuffer = (float*)NativeMemory.AlignedAlloc(18432 * sizeof(float), 64);
        _txtModBuffer = (float*)NativeMemory.AlignedAlloc(18432 * sizeof(float), 64);
        _singleModBuffer = (float*)NativeMemory.AlignedAlloc(9216 * sizeof(float), 64);
        _finalModBuffer = (float*)NativeMemory.AlignedAlloc(6144 * sizeof(float), 64);
        _vecBuffer = (float*)NativeMemory.AlignedAlloc(HiddenDim * sizeof(float), 64);
        _siluVecBuffer = (float*)NativeMemory.AlignedAlloc(HiddenDim * sizeof(float), 64);

        if (devicePreference != MediaDevicePreference.Cpu)
        {
            MediaGpuRuntime? runtime = MediaGpuRuntime.TryAcquire(devicePreference);
            if (runtime != null)
            {
                try
                {
                    _gpu = runtime;
                    _fnAttnBidirectionalBatch = _gpu.GetFunction("attention_bidirectional_batch");
                    _fnQkvPrep = _gpu.GetFunction("flux_qkv_prep");
                    _fnGeluConcat = _gpu.GetFunction("flux_fused_gelu_concat");
                    _fnAdaLn = _gpu.GetFunction("flux_adaln_kernel");
                    _fnResidualGated = _gpu.GetFunction("flux_residual_gated");
                    _fnGelu = _gpu.GetFunction("flux_gelu_kernel");

                    var headroom = _gpu.QueryVramHeadroom();
                    ulong safeAvailMb = headroom.SafeAvailableBytes / (1024UL * 1024UL);
                    ulong doubleWeightBytes = EstimateDoubleBlockWeightBytes();
                    ulong singleWeightBytes = EstimateSingleBlockWeightBytes();
                    ulong finalWeightBytes = (ulong)_finalLinearW.GetByteSize() + (ulong)(PatchDim * sizeof(float));
                    ulong totalWeightBytes = doubleWeightBytes + singleWeightBytes + finalWeightBytes;
                    ulong maxPhaseBytes = Math.Max(doubleWeightBytes, singleWeightBytes) + finalWeightBytes;

                    GlacierDiagnostics.LogInformation(
                        $"[GLACIER GPU] Detected {_gpu.DeviceName} ({_gpu.ActiveBackend} {_gpu.ArchString}, WMMA={_gpu.IsWmmaAvailable}, MmaQ8={_gpu.IsMmaQ8Available}) with {safeAvailMb} MiB safe VRAM headroom.");

                    const ulong fullActivationReserve = 640UL * 1024 * 1024;
                    const ulong phaseActivationReserve = 448UL * 1024 * 1024;

                    if (headroom.SafeAvailableBytes >= totalWeightBytes + fullActivationReserve)
                    {
                        GlacierDiagnostics.LogInformation("[GLACIER GPU] Uploading FLUX.1 DiT weights into GPU VRAM for zero-transfer inference...");
                        UploadDoubleBlocks();
                        UploadSingleBlocks();
                        UploadFinalLinearIfNeeded();
                        if (_doubleBlocksLoaded && _singleBlocksLoaded)
                        {
                            _fullGpuMode = true;
                            GlacierDiagnostics.LogInformation("[GLACIER GPU] DiT weights resident in GPU VRAM (Full VRAM Mode).");
                        }
                        else
                        {
                            GlacierDiagnostics.LogWarning("[GLACIER GPU] Some FLUX.1 block weight formats are unsupported on GPU; falling back to CPU SIMD.");
                            FreeDoubleBlocks();
                            FreeSingleBlocks();
                            FreeWeightAndBias(ref _dFinalLinearW, ref _dFinalLinearB);
                            _gpu.Dispose();
                            _gpu = null;
                        }
                    }
                    else if (headroom.SafeAvailableBytes >= maxPhaseBytes + phaseActivationReserve)
                    {
                        GlacierDiagnostics.LogInformation("[GLACIER GPU] Operating in two-phase dynamic GPU offload mode.");
                        _fullGpuMode = false;
                        UploadFinalLinearIfNeeded();
                    }
                    else
                    {
                        GlacierDiagnostics.LogInformation("[GLACIER GPU] Insufficient safe VRAM headroom for GPU offload, falling back to CPU SIMD.");
                        _gpu.Dispose();
                        _gpu = null;
                    }
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning($"[GLACIER GPU] GPU initialization skipped [{ex.GetType().Name}]: {ex.Message}, falling back to CPU SIMD.", ex);
                    FreeDoubleBlocks();
                    FreeSingleBlocks();
                    FreeWeightAndBias(ref _dFinalLinearW, ref _dFinalLinearB);
                    _gpu?.Dispose();
                    _gpu = null;
                }
            }
        }
    }

    public static FluxDiT Open(string ggufPath, int maxTokens = 4608, bool enableGpu = true)
    {
        var gguf = GgufFile.Open(ggufPath);
        try
        {
            return new FluxDiT(gguf, maxTokens, enableGpu ? MediaDevicePreference.Auto : MediaDevicePreference.Cpu);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    public static FluxDiT Open(string ggufPath, int maxTokens, MediaDevicePreference devicePreference)
    {
        var gguf = GgufFile.Open(ggufPath);
        try
        {
            return new FluxDiT(gguf, maxTokens, devicePreference);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Evicts resident DiT weights and activation buffers from GPU VRAM (for example before VAE decoding)
    /// while preserving the runtime so subsequent <c>PredictVelocity</c> calls re-upload on demand.
    /// </summary>
    public void EvictGpuWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_gpu == null) return;

        LoraStack?.EvictGpuCache(_gpu);
        FreeDoubleBlocks();
        FreeSingleBlocks();
        FreeGpuActivationBuffers();
        FreeWeightAndBias(ref _dFinalLinearW, ref _dFinalLinearB);

        if (_dXDevice != IntPtr.Zero) { _gpu.FreeDevice(_dXDevice); _dXDevice = IntPtr.Zero; _dXDeviceCapacity = 0; }
        if (_dYDevice != IntPtr.Zero) { _gpu.FreeDevice(_dYDevice); _dYDevice = IntPtr.Zero; _dYDeviceCapacity = 0; }
        _gpu.BufferPool.Trim();
    }

    /// <summary>
    /// Predicts the flow velocity field v_theta(x_t, t, c, g) using the full 57-block Flux DiT backbone,
    /// with optional FLUX.1-dev guidance distillation scale and training-free <see cref="DiTStepForecaster"/>
    /// acceleration (FirstBlockCache / TeaCache / TaylorSeer).
    /// </summary>
    public void PredictVelocity(
        ReadOnlySpan<float> latents,
        int latentH,
        int latentW,
        float timestep,
        ReadOnlySpan<float> pooledY,
        ReadOnlySpan<float> contextTxt,
        int numTxtTokens,
        Span<float> outputVelocity,
        float guidanceScale = 3.5f,
        DiTStepForecaster? stepForecaster = null,
        int forecasterStreamIndex = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int tokenH = latentH / PatchSize;
        int tokenW = latentW / PatchSize;
        int numImgTokens = tokenH * tokenW;
        int numTotalTokens = numTxtTokens + numImgTokens;

        if (numTotalTokens > _maxTokens)
        {
            throw new ArgumentException($"Total tokens ({numTotalTokens}) exceeds allocated capacity ({_maxTokens}).");
        }

        // 1. Timestep, Guidance (FLUX.1-dev), & Vector Embeddings -> vec [3072]
        ComputeConditioningVector(timestep, guidanceScale, pooledY, _vecBuffer);
        for (int i = 0; i < HiddenDim; i++) _siluVecBuffer[i] = _vecBuffer[i] / (1.0f + MathF.Exp(-_vecBuffer[i]));

        // Lazy host scratch allocation: compact in GPU mode, full scratch only if CPU blocks run
        bool startFullCpu = _gpu == null;
        EnsureHostScratchBuffer(numTotalTokens, needFullCpuScratch: startFullCpu, preserveTokens: 0);

        float* txtTokens = _scratchBuffer;
        float* imgTokens = txtTokens + (long)numTxtTokens * HiddenDim;
        float* singleStream = _scratchBuffer;

        // 2. Patchify & Project latents -> imgTokens [numImgTokens, 3072]
        PatchifyAndProject(latents, latentH, latentW, imgTokens);

        // 3. Project contextTxt -> txtTokens [numTxtTokens, 3072]
        ProjectTextContext(contextTxt, numTxtTokens, txtTokens);

        // 4. Cached 3D RoPE cos/sin tables across steps
        Ensure3DRoPECache(numTxtTokens, tokenH, tokenW);

        bool useForecaster = stepForecaster != null && stepForecaster.Mode != DiTForecastMode.Disabled;
        int imgElemCount = numImgTokens * HiddenDim;
        int forecasterStepIndex = useForecaster
            ? stepForecaster!.TotalSteps / Math.Max(1, stepForecaster.StreamCount)
            : 0;

        if (useForecaster)
        {
            EnsureForecasterScratch(imgElemCount);
            new ReadOnlySpan<float>(imgTokens, imgElemCount).CopyTo(_forecasterInputImg);
        }

        fixed (float* ropeCos = _cachedRopeCos)
        fixed (float* ropeSin = _cachedRopeSin)
        {
            if (_gpu != null)
            {
                EnsureGpuActivationBuffers(numTotalTokens);
                if (!_cachedRopeUploadedToGpu)
                {
                    nuint ropeBytes = (nuint)((long)numTotalTokens * 64 * sizeof(float));
                    _gpu.CopyToDevice(_dRopeCos, (IntPtr)ropeCos, ropeBytes);
                    _gpu.CopyToDevice(_dRopeSin, (IntPtr)ropeSin, ropeBytes);
                    _cachedRopeUploadedToGpu = true;
                }
            }

            // 5. 19 DoubleStreamBlocks (with optional block-0 forecaster short-circuit)
            var swDouble = Stopwatch.StartNew();
            PrepareDoubleStreamGpu();
            bool doubleRanOnGpu = _gpu != null && _doubleBlocksLoaded;
            bool skippedRemainingBlocks = false;

            if (doubleRanOnGpu)
            {
                ExecuteDoubleBlocksGpu(
                    txtTokens, imgTokens, numTxtTokens, numImgTokens, ropeCos, ropeSin,
                    useForecaster, stepForecaster, forecasterStreamIndex, forecasterStepIndex, timestep,
                    out skippedRemainingBlocks);
            }
            else
            {
                EnsureHostScratchBuffer(numTotalTokens, needFullCpuScratch: true, preserveTokens: numTotalTokens);
                GetHostScratchPointers(numTxtTokens, numTotalTokens, out txtTokens, out imgTokens, out singleStream, out float* normBuf, out float* qkvBuf, out float* attnOut);

                for (int b = 0; b < DoubleBlocksCount; b++)
                {
                    var blk = _doubleBlocks[b];

                    // Modulation vectors: [3072] -> [18432]
                    DispatchLinearVec(blk.ImgModW, blk.ImgModB, _siluVecBuffer, _imgModBuffer);
                    DispatchLinearVec(blk.TxtModW, blk.TxtModB, _siluVecBuffer, _txtModBuffer);
                    if (LoraStack is { IsEmpty: false } cpuLoraDouble)
                    {
                        cpuLoraDouble.ApplyToCpu(blk.ImgModKey, _siluVecBuffer, _imgModBuffer, HiddenDim, 18432, 1);
                        cpuLoraDouble.ApplyToCpu(blk.TxtModKey, _siluVecBuffer, _txtModBuffer, HiddenDim, 18432, 1);
                    }

                    float* imgShift1 = _imgModBuffer;
                    float* imgScale1 = _imgModBuffer + 3072;
                    float* imgGate1 = _imgModBuffer + 6144;

                    float* txtShift1 = _txtModBuffer;
                    float* txtScale1 = _txtModBuffer + 3072;
                    float* txtGate1 = _txtModBuffer + 6144;

                    // Modulate txt & img into normBuf (txt first, img second)
                    if (numTxtTokens > 0)
                        ApplyAdaLN(txtTokens, normBuf, txtShift1, txtScale1, numTxtTokens, HiddenDim);
                    ApplyAdaLN(imgTokens, normBuf + (long)numTxtTokens * HiddenDim, imgShift1, imgScale1, numImgTokens, HiddenDim);

                    // QKV projections
                    if (numTxtTokens > 0)
                        DispatchMatMulBatch(blk.TxtQkvW, blk.TxtQkvB, blk.D_TxtQkvW, blk.D_TxtQkvB, normBuf, qkvBuf, HiddenDim, 9216, numTxtTokens, blk.TxtQkvKey);
                    DispatchMatMulBatch(blk.ImgQkvW, blk.ImgQkvB, blk.D_ImgQkvW, blk.D_ImgQkvB, normBuf + (long)numTxtTokens * HiddenDim, qkvBuf + (long)numTxtTokens * 9216, HiddenDim, 9216, numImgTokens, blk.ImgQkvKey);

                    // QK-Norm & RoPE & Joint Attention (txt first, img second)
                    JointAttentionDouble(
                        qkvBuf, qkvBuf + (long)numTxtTokens * 9216,
                        blk,
                        ropeCos, ropeSin,
                        numTxtTokens, numImgTokens,
                        attnOut);

                    // Projections & Residual 1 with gate
                    if (numTxtTokens > 0)
                    {
                        DispatchMatMulBatch(blk.TxtProjW, blk.TxtProjB, blk.D_TxtProjW, blk.D_TxtProjB, attnOut, normBuf, HiddenDim, HiddenDim, numTxtTokens, blk.TxtProjKey);
                        ApplyResidualGated(txtTokens, normBuf, txtGate1, numTxtTokens, HiddenDim);
                    }

                    DispatchMatMulBatch(blk.ImgProjW, blk.ImgProjB, blk.D_ImgProjW, blk.D_ImgProjB, attnOut + (long)numTxtTokens * HiddenDim, normBuf + (long)numTxtTokens * HiddenDim, HiddenDim, HiddenDim, numImgTokens, blk.ImgProjKey);
                    ApplyResidualGated(imgTokens, normBuf + (long)numTxtTokens * HiddenDim, imgGate1, numImgTokens, HiddenDim);

                    // MLP 2 with gate 2
                    float* txtShift2 = _txtModBuffer + 9216;
                    float* txtScale2 = _txtModBuffer + 12288;
                    float* txtGate2 = _txtModBuffer + 15360;

                    float* imgShift2 = _imgModBuffer + 9216;
                    float* imgScale2 = _imgModBuffer + 12288;
                    float* imgGate2 = _imgModBuffer + 15360;

                    if (numTxtTokens > 0)
                        ApplyAdaLN(txtTokens, normBuf, txtShift2, txtScale2, numTxtTokens, HiddenDim);
                    ApplyAdaLN(imgTokens, normBuf + (long)numTxtTokens * HiddenDim, imgShift2, imgScale2, numImgTokens, HiddenDim);

                    // txt mlp
                    if (numTxtTokens > 0)
                    {
                        DispatchMatMulBatch(blk.TxtMlp0W, blk.TxtMlp0B, blk.D_TxtMlp0W, blk.D_TxtMlp0B, normBuf, qkvBuf, HiddenDim, 12288, numTxtTokens, blk.TxtMlp0Key);
                        ApplyGelu(qkvBuf, numTxtTokens * 12288);
                        DispatchMatMulBatch(blk.TxtMlp2W, blk.TxtMlp2B, blk.D_TxtMlp2W, blk.D_TxtMlp2B, qkvBuf, normBuf, 12288, HiddenDim, numTxtTokens, blk.TxtMlp2Key);
                        ApplyResidualGated(txtTokens, normBuf, txtGate2, numTxtTokens, HiddenDim);
                    }

                    // img mlp
                    DispatchMatMulBatch(blk.ImgMlp0W, blk.ImgMlp0B, blk.D_ImgMlp0W, blk.D_ImgMlp0B, normBuf + (long)numTxtTokens * HiddenDim, qkvBuf + (long)numTxtTokens * 12288, HiddenDim, 12288, numImgTokens, blk.ImgMlp0Key);
                    ApplyGelu(qkvBuf + (long)numTxtTokens * 12288, numImgTokens * 12288);
                    DispatchMatMulBatch(blk.ImgMlp2W, blk.ImgMlp2B, blk.D_ImgMlp2W, blk.D_ImgMlp2B, qkvBuf + (long)numTxtTokens * 12288, normBuf + (long)numTxtTokens * HiddenDim, 12288, HiddenDim, numImgTokens, blk.ImgMlp2Key);
                    ApplyResidualGated(imgTokens, normBuf + (long)numTxtTokens * HiddenDim, imgGate2, numImgTokens, HiddenDim);

                    // Block-0 forecaster drift gate (CPU path)
                    if (b == 0 && useForecaster)
                    {
                        new ReadOnlySpan<float>(imgTokens, imgElemCount).CopyTo(_forecasterBlock0Img);
                        SubtractVectors(_forecasterBlock0Img!, _forecasterInputImg!, _forecasterScratch!, imgElemCount);
                        if (stepForecaster!.ShouldSkipRemainingBlocks(
                            forecasterStepIndex, timestep, _forecasterScratch.AsSpan(0, imgElemCount), forecasterStreamIndex))
                        {
                            stepForecaster.ForecastAndAdd(
                                _forecasterBlock0Img.AsSpan(0, imgElemCount),
                                timestep,
                                new Span<float>(imgTokens, imgElemCount),
                                forecasterStreamIndex);
                            skippedRemainingBlocks = true;
                            break;
                        }
                    }
                }
            }
            swDouble.Stop();

            // 6. SingleStreamBlocks (skipped completely on forecaster cache hit)
            var swSingle = Stopwatch.StartNew();
            bool singleRanOnGpu = false;
            if (!skippedRemainingBlocks)
            {
                PrepareSingleStreamGpu();
                singleRanOnGpu = _gpu != null && _singleBlocksLoaded;
                if (singleRanOnGpu)
                {
                    ExecuteSingleBlocksGpu(singleStream, numTotalTokens, alreadyOnGpu: doubleRanOnGpu && _fullGpuMode);
                }
                else
                {
                    EnsureHostScratchBuffer(numTotalTokens, needFullCpuScratch: true, preserveTokens: numTotalTokens);
                    GetHostScratchPointers(numTxtTokens, numTotalTokens, out txtTokens, out imgTokens, out singleStream, out float* normBuf, out float* qkvBuf, out float* attnOut);

                    for (int b = 0; b < SingleBlocksCount; b++)
                    {
                        var blk = _singleBlocks[b];

                        // Modulation: [3072] -> [9216] (shift, scale, gate)
                        DispatchLinearVec(blk.ModW, blk.ModB, _siluVecBuffer, _singleModBuffer);
                        if (LoraStack is { IsEmpty: false } cpuLoraSingle)
                        {
                            cpuLoraSingle.ApplyToCpu(blk.ModKey, _siluVecBuffer, _singleModBuffer, HiddenDim, 9216, 1);
                        }
                        float* shift = _singleModBuffer;
                        float* scale = _singleModBuffer + 3072;
                        float* gate = _singleModBuffer + 6144;

                        ApplyAdaLN(singleStream, normBuf, shift, scale, numTotalTokens, HiddenDim);

                        // Fused Linear1: [3072] -> [21504] (QKV 9216 + MLP 12288)
                        DispatchMatMulBatch(blk.Lin1W, blk.Lin1B, blk.D_Lin1W, blk.D_Lin1B, normBuf, qkvBuf, HiddenDim, 21504, numTotalTokens, blk.Lin1Key);

                        // Single Stream Attention + MLP
                        SingleAttentionAndMlp(
                            qkvBuf,
                            blk.QueryNorm, blk.KeyNorm,
                            ropeCos, ropeSin,
                            numTotalTokens,
                            attnOut);

                        // Fused Linear2: [15360] -> [3072]
                        DispatchMatMulBatch(blk.Lin2W, blk.Lin2B, blk.D_Lin2W, blk.D_Lin2B, attnOut, normBuf, 15360, HiddenDim, numTotalTokens, blk.Lin2Key);

                        // Residual with gate
                        ApplyResidualGated(singleStream, normBuf, gate, numTotalTokens, HiddenDim);
                    }
                }
            }
            swSingle.Stop();

            // Record macro block-stack residual (h_final_img - h_after_block0_img) after full evaluation
            if (useForecaster && !skippedRemainingBlocks)
            {
                if (singleRanOnGpu && _dFinalLinearW != IntPtr.Zero)
                {
                    nuint txtBytes = (nuint)((long)numTxtTokens * HiddenDim * sizeof(float));
                    nuint imgBytes = (nuint)((long)imgElemCount * sizeof(float));
                    _gpu!.Synchronize();
                    fixed (float* pFinalImg = _forecasterInputImg)
                    {
                        _gpu.CopyToHost((IntPtr)pFinalImg, _dSingleStream + (nint)txtBytes, imgBytes);
                    }
                    SubtractVectors(_forecasterInputImg!, _forecasterBlock0Img!, _forecasterScratch!, imgElemCount);
                }
                else
                {
                    float* finalImgHost = singleStream + (long)numTxtTokens * HiddenDim;
                    SubtractPointerToBuffer(finalImgHost, _forecasterBlock0Img!, _forecasterScratch!, imgElemCount);
                }

                stepForecaster!.RecordFullResidual(timestep, _forecasterScratch.AsSpan(0, imgElemCount), forecasterStreamIndex);
            }

            GlacierDiagnostics.LogInformation(
                $"    [DIT STEP BREAKDOWN] {_doubleBlocks.Length} DoubleBlocks: {swDouble.ElapsedMilliseconds} ms, {_singleBlocks.Length} SingleBlocks: {swSingle.ElapsedMilliseconds} ms{(skippedRemainingBlocks ? " [FORECAST SKIP]" : string.Empty)}");

            // 7. Final Layer
            float* patchifiedVel;
            bool runFinalOnGpu = _gpu != null && (singleRanOnGpu || (skippedRemainingBlocks && doubleRanOnGpu));
            if (runFinalOnGpu)
            {
                UploadFinalLinearIfNeeded();
            }

            if (runFinalOnGpu && _dFinalLinearW != IntPtr.Zero)
            {
                patchifiedVel = singleStream + (long)numTotalTokens * HiddenDim;
                ExecuteFinalLayerGpu(numTxtTokens, numImgTokens, patchifiedVel);
            }
            else
            {
                EnsureHostScratchBuffer(numTotalTokens, needFullCpuScratch: true, preserveTokens: numTotalTokens);
                GetHostScratchPointers(numTxtTokens, numTotalTokens, out txtTokens, out imgTokens, out singleStream, out float* normBuf, out float* qkvBuf, out _);
                patchifiedVel = qkvBuf; // [numImgTokens, 64]

                float* finalImgTokens = singleStream + (long)numTxtTokens * HiddenDim;
                DispatchLinearVec(_finalAdaLnW, _finalAdaLnB, _siluVecBuffer, _finalModBuffer);
                float* fShift = _finalModBuffer;
                float* fScale = _finalModBuffer + 3072;

                ApplyAdaLN(finalImgTokens, normBuf, fShift, fScale, numImgTokens, HiddenDim);
                DispatchMatMulBatch(_finalLinearW, _finalLinearB, _dFinalLinearW, _dFinalLinearB, normBuf, patchifiedVel, HiddenDim, PatchDim, numImgTokens, "final_layer.linear");
            }

            // 8. Unpatchify velocity: [numImgTokens, 64] -> outputVelocity [16, latentH, latentW]
            Unpatchify(patchifiedVel, latentH, latentW, outputVelocity);
        }
    }

    private void EnsureForecasterScratch(int elemCount)
    {
        if (_forecasterInputImg == null || _forecasterInputImg.Length < elemCount)
            _forecasterInputImg = new float[elemCount];
        if (_forecasterBlock0Img == null || _forecasterBlock0Img.Length < elemCount)
            _forecasterBlock0Img = new float[elemCount];
        if (_forecasterScratch == null || _forecasterScratch.Length < elemCount)
            _forecasterScratch = new float[elemCount];
    }

    private static void SubtractVectors(float[] a, float[] b, float[] dst, int count)
    {
        for (int i = 0; i < count; i++) dst[i] = a[i] - b[i];
    }

    private static void SubtractPointerToBuffer(float* a, float[] b, float[] dst, int count)
    {
        for (int i = 0; i < count; i++) dst[i] = a[i] - b[i];
    }

    private void EnsureHostScratchBuffer(int numTotalTokens, bool needFullCpuScratch, int preserveTokens)
    {
        nuint neededBytes = needFullCpuScratch
            ? (nuint)((long)numTotalTokens * 44000L * sizeof(float) + 16L * 1024 * 1024)
            : (nuint)(((long)numTotalTokens * (HiddenDim + PatchDim) + 4096L) * sizeof(float));

        if (_scratchBuffer != null && _scratchSizeBytes >= neededBytes && (!needFullCpuScratch || _scratchFullCpuAllocated))
            return;

        float* newBuf = (float*)NativeMemory.AlignedAlloc(neededBytes, 64);
        if (_scratchBuffer != null)
        {
            if (preserveTokens > 0)
            {
                nuint copyBytes = (nuint)((long)preserveTokens * HiddenDim * sizeof(float));
                if (copyBytes <= _scratchSizeBytes && copyBytes <= neededBytes)
                {
                    Buffer.MemoryCopy(_scratchBuffer, newBuf, neededBytes, copyBytes);
                }
            }
            NativeMemory.AlignedFree(_scratchBuffer);
        }

        _scratchBuffer = newBuf;
        _scratchSizeBytes = neededBytes;
        if (needFullCpuScratch) _scratchFullCpuAllocated = true;
    }

    private void GetHostScratchPointers(
        int numTxtTokens,
        int numTotalTokens,
        out float* txtTokens,
        out float* imgTokens,
        out float* singleStream,
        out float* normBuf,
        out float* qkvBuf,
        out float* attnOut)
    {
        txtTokens = _scratchBuffer;
        imgTokens = txtTokens + (long)numTxtTokens * HiddenDim;
        singleStream = _scratchBuffer;
        normBuf = singleStream + (long)numTotalTokens * HiddenDim;
        qkvBuf = normBuf + (long)numTotalTokens * HiddenDim;
        attnOut = qkvBuf + (long)numTotalTokens * 21504L;
    }

    private void Ensure3DRoPECache(int numTxtTokens, int tokenH, int tokenW)
    {
        if (_cachedRopeCos != null &&
            _cachedRopeSin != null &&
            _cachedRopeTxt == numTxtTokens &&
            _cachedRopeH == tokenH &&
            _cachedRopeW == tokenW)
        {
            return;
        }

        int numTotalTokens = numTxtTokens + tokenH * tokenW;
        int ropeElems = numTotalTokens * (HeadDim / 2);
        if (_cachedRopeCos == null || _cachedRopeCos.Length < ropeElems)
        {
            _cachedRopeCos = new float[ropeElems];
            _cachedRopeSin = new float[ropeElems];
        }

        fixed (float* ropeCos = _cachedRopeCos)
        fixed (float* ropeSin = _cachedRopeSin)
        {
            Compute3DRoPE(numTxtTokens, tokenH, tokenW, ropeCos, ropeSin);
        }

        _cachedRopeTxt = numTxtTokens;
        _cachedRopeH = tokenH;
        _cachedRopeW = tokenW;
        _cachedRopeUploadedToGpu = false;
    }

    private void ComputeConditioningVector(float timestep, float guidanceScale, ReadOnlySpan<float> pooledY, float* vecOut)
    {
        // 1. Timestep embedding (256 floats)
        float* tSinCos = stackalloc float[256];
        FillSinusoidalEmbedding(timestep * 1000.0f, tSinCos);

        float* tInt = stackalloc float[HiddenDim];
        DispatchLinearVec(_timeIn1W, _timeIn1B, tSinCos, tInt);
        for (int i = 0; i < HiddenDim; i++) tInt[i] = tInt[i] / (1.0f + MathF.Exp(-tInt[i]));
        DispatchLinearVec(_timeIn2W, _timeIn2B, tInt, vecOut);

        // 2. Optional Guidance embedding (FLUX.1-dev guidance_in)
        if (HasGuidanceEmbedding)
        {
            float* gSinCos = stackalloc float[256];
            FillSinusoidalEmbedding(guidanceScale * 1000.0f, gSinCos);

            float* gInt = stackalloc float[HiddenDim];
            DispatchLinearVec(_guidanceIn1W!, _guidanceIn1B!, gSinCos, gInt);
            for (int i = 0; i < HiddenDim; i++) gInt[i] = gInt[i] / (1.0f + MathF.Exp(-gInt[i]));

            float* gOut = stackalloc float[HiddenDim];
            DispatchLinearVec(_guidanceIn2W!, _guidanceIn2B!, gInt, gOut);
            for (int i = 0; i < HiddenDim; i++) vecOut[i] += gOut[i];
        }

        // 3. Vector embedding (CLIP pooled y: 768 floats)
        if (_vecIn1W != null && _vecIn2W != null && pooledY.Length >= 768)
        {
            fixed (float* pY = pooledY)
            {
                float* vInt = stackalloc float[HiddenDim];
                DispatchLinearVec(_vecIn1W, _vecIn1B!, pY, vInt);
                for (int i = 0; i < HiddenDim; i++) vInt[i] = vInt[i] / (1.0f + MathF.Exp(-vInt[i]));
                float* vOut = stackalloc float[HiddenDim];
                DispatchLinearVec(_vecIn2W, _vecIn2B!, vInt, vOut);

                for (int i = 0; i < HiddenDim; i++) vecOut[i] += vOut[i];
            }
        }
    }

    private static void FillSinusoidalEmbedding(float scaledValue, float* dst256)
    {
        const int half = 128;
        float log10000 = MathF.Log(10000.0f);
        for (int i = 0; i < half; i++)
        {
            float freq = MathF.Exp(-log10000 * i / half);
            float arg = scaledValue * freq;
            dst256[i] = MathF.Cos(arg);
            dst256[i + half] = MathF.Sin(arg);
        }
    }

    private void PatchifyAndProject(ReadOnlySpan<float> latents, int H, int W, float* imgTokens)
    {
        int tokenH = H / PatchSize;
        int tokenW = W / PatchSize;
        int numTokens = tokenH * tokenW;

        // Patchify: rearrange [16, H, W] -> [tokenH * tokenW, 64]
        float* patches = (float*)NativeMemory.AlignedAlloc((nuint)((long)numTokens * PatchDim * sizeof(float)), 64);
        try
        {
            fixed (float* pLat = latents)
            {
                for (int th = 0; th < tokenH; th++)
                {
                    for (int tw = 0; tw < tokenW; tw++)
                    {
                        int tokenIdx = th * tokenW + tw;
                        float* patchRow = patches + (long)tokenIdx * PatchDim;

                        int pIdx = 0;
                        for (int c = 0; c < InChannels; c++)
                        {
                            for (int ph = 0; ph < PatchSize; ph++)
                            {
                                for (int pw = 0; pw < PatchSize; pw++)
                                {
                                    int y = th * PatchSize + ph;
                                    int x = tw * PatchSize + pw;
                                    patchRow[pIdx++] = pLat[c * H * W + y * W + x];
                                }
                            }
                        }
                    }
                }
            }

            // Project: [numTokens, 64] * img_in.weight [64, 3072] -> [numTokens, 3072]
            DispatchMatMulBatch(_imgInW, _imgInB, patches, imgTokens, PatchDim, HiddenDim, numTokens, "img_in");
        }
        finally
        {
            NativeMemory.AlignedFree(patches);
        }
    }

    private void ProjectTextContext(ReadOnlySpan<float> contextTxt, int numTxtTokens, float* txtTokens)
    {
        if (numTxtTokens <= 0) return;

        fixed (float* pCtx = contextTxt)
        {
            // contextTxt is [numTxtTokens, 4096]. Project: [numTxtTokens, 4096] * txt_in.weight [4096, 3072]
            DispatchMatMulBatch(_txtInW, _txtInB, pCtx, txtTokens, 4096, HiddenDim, numTxtTokens, "txt_in");
        }
    }

    private void Unpatchify(float* patches, int H, int W, Span<float> output)
    {
        int tokenH = H / PatchSize;
        int tokenW = W / PatchSize;

        fixed (float* pOut = output)
        {
            for (int th = 0; th < tokenH; th++)
            {
                for (int tw = 0; tw < tokenW; tw++)
                {
                    int tokenIdx = th * tokenW + tw;
                    float* patchRow = patches + (long)tokenIdx * PatchDim;

                    int pIdx = 0;
                    for (int c = 0; c < InChannels; c++)
                    {
                        for (int ph = 0; ph < PatchSize; ph++)
                        {
                            for (int pw = 0; pw < PatchSize; pw++)
                            {
                                int y = th * PatchSize + ph;
                                int x = tw * PatchSize + pw;
                                pOut[c * H * W + y * W + x] = patchRow[pIdx++];
                            }
                        }
                    }
                }
            }
        }
    }

    private ulong EstimateDoubleBlockWeightBytes()
    {
        ulong total = 0;
        for (int i = 0; i < DoubleBlocksCount; i++)
        {
            var b = _doubleBlocks[i];
            total += (ulong)b.ImgQkvW.GetByteSize() + (ulong)b.TxtQkvW.GetByteSize()
                   + (ulong)b.ImgProjW.GetByteSize() + (ulong)b.TxtProjW.GetByteSize()
                   + (ulong)b.ImgMlp0W.GetByteSize() + (ulong)b.ImgMlp2W.GetByteSize()
                   + (ulong)b.TxtMlp0W.GetByteSize() + (ulong)b.TxtMlp2W.GetByteSize()
                   + 256UL * 1024; // biases + norms
        }
        return total;
    }

    private ulong EstimateSingleBlockWeightBytes()
    {
        ulong total = 0;
        for (int i = 0; i < SingleBlocksCount; i++)
        {
            var b = _singleBlocks[i];
            total += (ulong)b.Lin1W.GetByteSize() + (ulong)b.Lin2W.GetByteSize()
                   + 128UL * 1024; // biases + norms
        }
        return total;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            SvdQuantWeights?.EvictGpuCache(_gpu);
            LoraStack?.EvictGpuCache(_gpu);
            FreeDoubleBlocks();
            FreeSingleBlocks();
            FreeGpuActivationBuffers();
            FreeWeightAndBias(ref _dFinalLinearW, ref _dFinalLinearB);

            if (_dXDevice != IntPtr.Zero) { _gpu?.FreeDevice(_dXDevice); _dXDevice = IntPtr.Zero; }
            if (_dYDevice != IntPtr.Zero) { _gpu?.FreeDevice(_dYDevice); _dYDevice = IntPtr.Zero; }
            _gpu?.Dispose();

            if (_scratchBuffer != null) { NativeMemory.AlignedFree(_scratchBuffer); _scratchBuffer = null; }
            if (_cpuAttnQ != null) { NativeMemory.AlignedFree(_cpuAttnQ); _cpuAttnQ = null; }
            if (_cpuAttnK != null) { NativeMemory.AlignedFree(_cpuAttnK); _cpuAttnK = null; }
            if (_cpuAttnV != null) { NativeMemory.AlignedFree(_cpuAttnV); _cpuAttnV = null; }
            if (_imgModBuffer != null) NativeMemory.AlignedFree(_imgModBuffer);
            if (_txtModBuffer != null) NativeMemory.AlignedFree(_txtModBuffer);
            if (_singleModBuffer != null) NativeMemory.AlignedFree(_singleModBuffer);
            if (_finalModBuffer != null) NativeMemory.AlignedFree(_finalModBuffer);
            if (_vecBuffer != null) NativeMemory.AlignedFree(_vecBuffer);
            if (_siluVecBuffer != null) NativeMemory.AlignedFree(_siluVecBuffer);

            _gguf.Dispose();
        }
    }
}
