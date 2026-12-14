namespace Glacier.Media.Video.Wan;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;

/// <summary>
/// Pre-trained Video Diffusion Transformer (Wan2.1-T2V-1.3B) executing flow-matching velocity prediction.
/// Maps 30 Spatio-Temporal Transformer blocks directly from GGUF weights with 3D patch embedding,
/// across-head QK-Norm, 3D-RoPE, cross-attention with T5-XXL embeddings, AdaLN modulation,
/// dual-vendor GPU acceleration (NVIDIA CUDA + AMD ROCm/HIP via <see cref="MediaGpuRuntime"/>),
/// hardware WMMA/MMA_Q8 quantized GEMM, and AVX-512 CPU SIMD fallback.
/// </summary>
public sealed unsafe partial class WanDiT : IDisposable
{
    public const int HiddenDim = 1536;
    public const int NumHeads = 12;
    public const int HeadDim = 128; // 1536 / 12 = 128
    public const int InChannels = 16;
    public const int PatchSize = 2; // 2x2 spatial patch
    public const int PatchDim = PatchSize * PatchSize * InChannels; // 64
    public const int FfnDim = 8960;
    public const int NumBlocks = 30;

    private readonly GgufFile _gguf;

    // Patch embedding weights: [2, 2, 1, 16, 1536]
    private readonly GgufTensorInfo _patchEmbedW;
    private readonly GgufTensorInfo _patchEmbedB;

    // Text embedding weights
    private readonly GgufTensorInfo _textEmbed0W, _textEmbed0B;
    private readonly GgufTensorInfo _textEmbed2W, _textEmbed2B;

    // Time embedding weights
    private readonly GgufTensorInfo _timeEmbed0W, _timeEmbed0B;
    private readonly GgufTensorInfo _timeEmbed2W, _timeEmbed2B;
    private readonly GgufTensorInfo _timeProj1W, _timeProj1B;

    // 30 Transformer Blocks
    private readonly WanBlockWeights[] _blocks = new WanBlockWeights[NumBlocks];

    // Final Head
    private readonly GgufTensorInfo _headMod;
    private readonly GgufTensorInfo _headW, _headB;

    // Dual-vendor GPU Acceleration (CUDA + ROCm/HIP)
    private readonly MediaGpuRuntime? _gpu;
    private readonly IntPtr _fnAttnBidirectionalBatch;
    private readonly IntPtr _fnAttnCrossBatch;
    private readonly IntPtr _fnGelu;
    private readonly IntPtr _fnRmsNormBatch;
    private readonly IntPtr _fnLayerNormAffine;
    private readonly IntPtr _fnAdaLn;
    private readonly IntPtr _fnResidualGated;
    private readonly IntPtr _fnVecAdd;
    private readonly IntPtr _fnRoPE3D;

    private IntPtr _dXDevice = IntPtr.Zero;
    private IntPtr _dYDevice = IntPtr.Zero;
    private IntPtr _dQDevice = IntPtr.Zero;
    private IntPtr _dKDevice = IntPtr.Zero;
    private IntPtr _dVDevice = IntPtr.Zero;
    private IntPtr _dAttnOut = IntPtr.Zero;
    private IntPtr _dFfnInter = IntPtr.Zero;
    private IntPtr _dTxtDevice = IntPtr.Zero;

    private IntPtr _dRoPECos = IntPtr.Zero;
    private IntPtr _dRoPESin = IntPtr.Zero;

    // Single coalesced modulation buffer [6 * HiddenDim] uploaded in 1 H2D transfer per block
    private IntPtr _dBlockModAll = IntPtr.Zero;

    private nuint _dXCapacity = 0;
    private nuint _dFfnCapacity = 0;
    private nuint _dTxtCapacity = 0;
    private nuint _dRoPECapacity = 0;
    private bool _gpuWeightsUploaded = false;

    // Cached 3D RoPE state across denoising steps
    private int _cachedRopeFrames = -1;
    private int _cachedRopeH = -1;
    private int _cachedRopeW = -1;
    private bool _cachedRopeUploadedToGpu = false;

    // 2-slot exact cache for projected T5 text embeddings (conditional + unconditional CFG passes)
    private sealed class ProjectedTextCacheEntry
    {
        public float[] InputCopy = Array.Empty<float>();
        public float[] ProjectedCopy = Array.Empty<float>();
        public int NumTokens;
        public ulong Hash;
        public long Generation;
    }

    private readonly ProjectedTextCacheEntry?[] _txtCache = new ProjectedTextCacheEntry?[2];
    private int _txtCacheNextSlot = 0;
    private long _txtCacheGeneration = 0;
    private long _uploadedTxtGeneration = -1;

    // Host scratch buffers (compact in GPU mode; full CPU block scratch allocated lazily)
    private readonly int _maxTokens;
    private float* _timeVec;          // [1536]
    private float* _timeModAll;       // [9216]
    private float* _blockModHost;     // [9216]
    private float* _tokenBufferA;     // [hostTokenCap * 1536]
    private float* _ropeCos;          // [hostTokenCap * 64]
    private float* _ropeSin;          // [hostTokenCap * 64]
    private int _hostTokenCapacity;

    // Lazy CPU-only block scratch buffers
    private float* _tokenBufferB;     // [cpuScratchCap * 1536]
    private float* _tokenBufferC;     // [cpuScratchCap * 1536]
    private float* _qBuffer;          // [cpuScratchCap * 1536]
    private float* _kBuffer;          // [cpuScratchCap * 1536]
    private float* _vBuffer;          // [cpuScratchCap * 1536]
    private float* _ffnIntermediate;  // [cpuScratchCap * 8960]
    private int _cpuScratchCapacity;

    // Reusable steady-state DiTStepForecaster scratch arrays (allocated lazily only when forecasting is enabled)
    private float[]? _forecasterInput;
    private float[]? _forecasterBlock0;
    private float[]? _forecasterScratch;

    private bool _disposed;

    public int MaxTokens => _maxTokens;
    public bool IsGpuAccelerated => _gpu != null && _gpuWeightsUploaded;
    public string? GpuDeviceName => _gpu?.DeviceName;
    public string ActiveBackend => IsGpuAccelerated ? _gpu!.ActiveBackend : "Cpu";

    public sealed class WanBlockWeights
    {
        public GgufTensorInfo SelfQ_W = null!, SelfQ_B = null!;
        public GgufTensorInfo SelfK_W = null!, SelfK_B = null!;
        public GgufTensorInfo SelfV_W = null!, SelfV_B = null!;
        public GgufTensorInfo SelfO_W = null!, SelfO_B = null!;
        public GgufTensorInfo SelfNormQ = null!, SelfNormK = null!;

        public GgufTensorInfo CrossQ_W = null!, CrossQ_B = null!;
        public GgufTensorInfo CrossK_W = null!, CrossK_B = null!;
        public GgufTensorInfo CrossV_W = null!, CrossV_B = null!;
        public GgufTensorInfo CrossO_W = null!, CrossO_B = null!;
        public GgufTensorInfo CrossNormQ = null!, CrossNormK = null!;

        public GgufTensorInfo Ffn0_W = null!, Ffn0_B = null!;
        public GgufTensorInfo Ffn2_W = null!, Ffn2_B = null!;
        public GgufTensorInfo Norm3_W = null!, Norm3_B = null!;
        public GgufTensorInfo Modulation = null!;

        // GPU VRAM Pointers
        public IntPtr D_SelfQ_W, D_SelfQ_B;
        public IntPtr D_SelfK_W, D_SelfK_B;
        public IntPtr D_SelfV_W, D_SelfV_B;
        public IntPtr D_SelfO_W, D_SelfO_B;
        public IntPtr D_SelfNormQ, D_SelfNormK;

        public IntPtr D_CrossQ_W, D_CrossQ_B;
        public IntPtr D_CrossK_W, D_CrossK_B;
        public IntPtr D_CrossV_W, D_CrossV_B;
        public IntPtr D_CrossO_W, D_CrossO_B;
        public IntPtr D_CrossNormQ, D_CrossNormK;

        public IntPtr D_Ffn0_W, D_Ffn0_B;
        public IntPtr D_Ffn2_W, D_Ffn2_B;
        public IntPtr D_Norm3_W, D_Norm3_B;
    }

    private WanDiT(GgufFile gguf, int maxTokens = 16384, MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        _gguf = gguf;
        _maxTokens = Math.Max(maxTokens, 64);

        _patchEmbedW = gguf.Tensors["patch_embedding.weight"];
        _patchEmbedB = gguf.Tensors["patch_embedding.bias"];

        _textEmbed0W = gguf.Tensors["text_embedding.0.weight"];
        _textEmbed0B = gguf.Tensors["text_embedding.0.bias"];
        _textEmbed2W = gguf.Tensors["text_embedding.2.weight"];
        _textEmbed2B = gguf.Tensors["text_embedding.2.bias"];

        _timeEmbed0W = gguf.Tensors["time_embedding.0.weight"];
        _timeEmbed0B = gguf.Tensors["time_embedding.0.bias"];
        _timeEmbed2W = gguf.Tensors["time_embedding.2.weight"];
        _timeEmbed2B = gguf.Tensors["time_embedding.2.bias"];
        _timeProj1W = gguf.Tensors["time_projection.1.weight"];
        _timeProj1B = gguf.Tensors["time_projection.1.bias"];

        _headMod = gguf.Tensors["head.modulation"];
        _headW = gguf.Tensors["head.head.weight"];
        _headB = gguf.Tensors["head.head.bias"];

        for (int i = 0; i < NumBlocks; i++)
        {
            string p = $"blocks.{i}.";
            _blocks[i] = new WanBlockWeights
            {
                SelfQ_W = gguf.Tensors[p + "self_attn.q.weight"],
                SelfQ_B = gguf.Tensors[p + "self_attn.q.bias"],
                SelfK_W = gguf.Tensors[p + "self_attn.k.weight"],
                SelfK_B = gguf.Tensors[p + "self_attn.k.bias"],
                SelfV_W = gguf.Tensors[p + "self_attn.v.weight"],
                SelfV_B = gguf.Tensors[p + "self_attn.v.bias"],
                SelfO_W = gguf.Tensors[p + "self_attn.o.weight"],
                SelfO_B = gguf.Tensors[p + "self_attn.o.bias"],
                SelfNormQ = gguf.Tensors[p + "self_attn.norm_q.weight"],
                SelfNormK = gguf.Tensors[p + "self_attn.norm_k.weight"],

                CrossQ_W = gguf.Tensors[p + "cross_attn.q.weight"],
                CrossQ_B = gguf.Tensors[p + "cross_attn.q.bias"],
                CrossK_W = gguf.Tensors[p + "cross_attn.k.weight"],
                CrossK_B = gguf.Tensors[p + "cross_attn.k.bias"],
                CrossV_W = gguf.Tensors[p + "cross_attn.v.weight"],
                CrossV_B = gguf.Tensors[p + "cross_attn.v.bias"],
                CrossO_W = gguf.Tensors[p + "cross_attn.o.weight"],
                CrossO_B = gguf.Tensors[p + "cross_attn.o.bias"],
                CrossNormQ = gguf.Tensors[p + "cross_attn.norm_q.weight"],
                CrossNormK = gguf.Tensors[p + "cross_attn.norm_k.weight"],

                Ffn0_W = gguf.Tensors[p + "ffn.0.weight"],
                Ffn0_B = gguf.Tensors[p + "ffn.0.bias"],
                Ffn2_W = gguf.Tensors[p + "ffn.2.weight"],
                Ffn2_B = gguf.Tensors[p + "ffn.2.bias"],
                Norm3_W = gguf.Tensors[p + "norm3.weight"],
                Norm3_B = gguf.Tensors[p + "norm3.bias"],
                Modulation = gguf.Tensors[p + "modulation"]
            };
        }

        // Fixed tiny per-step host buffers
        _timeVec = (float*)NativeMemory.AlignedAlloc(HiddenDim * sizeof(float), 64);
        _timeModAll = (float*)NativeMemory.AlignedAlloc(6 * HiddenDim * sizeof(float), 64);
        _blockModHost = (float*)NativeMemory.AlignedAlloc(6 * HiddenDim * sizeof(float), 64);

        // Dual-vendor GPU Acceleration Initialization (NVIDIA CUDA + AMD ROCm/HIP)
        if (devicePreference != MediaDevicePreference.Cpu)
        {
            MediaGpuRuntime? runtime = MediaGpuRuntime.TryAcquire(devicePreference);
            if (runtime != null)
            {
                try
                {
                    _gpu = runtime;
                    _fnAttnBidirectionalBatch = _gpu.GetFunction("attention_bidirectional_batch");
                    _fnAttnCrossBatch = _gpu.GetFunction("attention_cross_batch");
                    _fnGelu = _gpu.GetFunction("flux_gelu_kernel");
                    _fnRmsNormBatch = _gpu.GetFunction("rms_norm_batch");
                    _fnLayerNormAffine = _gpu.GetFunction("layer_norm_affine_kernel");
                    _fnAdaLn = _gpu.GetFunction("flux_adaln_kernel");
                    _fnResidualGated = _gpu.GetFunction("flux_residual_gated");
                    _fnVecAdd = _gpu.GetFunction("vec_add_kernel");
                    _fnRoPE3D = _gpu.GetFunction("rope_3d_in_vram");

                    _dBlockModAll = _gpu.AllocateDevice((nuint)(6 * HiddenDim * sizeof(float)));

                    UploadGpuBlockWeights();
                    if (_gpuWeightsUploaded)
                    {
                        GlacierDiagnostics.LogInformation(
                            $"[GLACIER GPU] Accelerated Wan2.1 Video DiT on {_gpu.DeviceName} ({_gpu.ActiveBackend} {_gpu.ArchString}, WMMA={_gpu.IsWmmaAvailable}, MmaQ8={_gpu.IsMmaQ8Available}). {_blocks.Length} blocks resident in VRAM.");
                    }
                    else
                    {
                        GlacierDiagnostics.LogWarning("[GLACIER GPU] Wan2.1 GGUF contains weight types unsupported on GPU; falling back to CPU SIMD.");
                        FreeDevicePtr(ref _dBlockModAll);
                        _gpu.Dispose();
                        _gpu = null;
                    }
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning(
                        $"[GLACIER GPU] Wan2.1 GPU init skipped [{ex.GetType().Name}]: {ex.Message}, falling back to CPU SIMD.", ex);
                    FreeGpuBlockWeights();
                    FreeDevicePtr(ref _dBlockModAll);
                    _gpu?.Dispose();
                    _gpu = null;
                }
            }
        }
    }

    public static WanDiT Open(string ggufPath, int maxTokens = 16384, bool enableGpu = true)
        => Open(ggufPath, maxTokens, enableGpu ? MediaDevicePreference.Auto : MediaDevicePreference.Cpu);

    public static WanDiT Open(string ggufPath, int maxTokens, MediaDevicePreference devicePreference)
    {
        var gguf = GgufFile.Open(ggufPath);
        try
        {
            return new WanDiT(gguf, maxTokens, devicePreference);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Evicts resident Wan2.1 DiT weights and activation buffers from GPU VRAM (e.g. before 3D VAE decoding)
    /// while preserving the runtime so subsequent <see cref="PredictVelocity"/> calls re-upload transparently.
    /// </summary>
    public void EvictGpuWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_gpu == null) return;

        FreeGpuBlockWeights();
        FreeGpuActivationBuffers();
        _gpu.BufferPool.Trim();
    }

    private void UploadGpuBlockWeights()
    {
        if (_gpu == null || _gpuWeightsUploaded) return;
        bool allUploaded = true;

        for (int i = 0; i < NumBlocks; i++)
        {
            var blk = _blocks[i];
            (blk.D_SelfQ_W, blk.D_SelfQ_B) = UploadWeightAndBias(blk.SelfQ_W, blk.SelfQ_B, HiddenDim);
            (blk.D_SelfK_W, blk.D_SelfK_B) = UploadWeightAndBias(blk.SelfK_W, blk.SelfK_B, HiddenDim);
            (blk.D_SelfV_W, blk.D_SelfV_B) = UploadWeightAndBias(blk.SelfV_W, blk.SelfV_B, HiddenDim);
            (blk.D_SelfO_W, blk.D_SelfO_B) = UploadWeightAndBias(blk.SelfO_W, blk.SelfO_B, HiddenDim);
            blk.D_SelfNormQ = UploadVector(blk.SelfNormQ, HiddenDim);
            blk.D_SelfNormK = UploadVector(blk.SelfNormK, HiddenDim);

            (blk.D_CrossQ_W, blk.D_CrossQ_B) = UploadWeightAndBias(blk.CrossQ_W, blk.CrossQ_B, HiddenDim);
            (blk.D_CrossK_W, blk.D_CrossK_B) = UploadWeightAndBias(blk.CrossK_W, blk.CrossK_B, HiddenDim);
            (blk.D_CrossV_W, blk.D_CrossV_B) = UploadWeightAndBias(blk.CrossV_W, blk.CrossV_B, HiddenDim);
            (blk.D_CrossO_W, blk.D_CrossO_B) = UploadWeightAndBias(blk.CrossO_W, blk.CrossO_B, HiddenDim);
            blk.D_CrossNormQ = UploadVector(blk.CrossNormQ, HiddenDim);
            blk.D_CrossNormK = UploadVector(blk.CrossNormK, HiddenDim);

            (blk.D_Ffn0_W, blk.D_Ffn0_B) = UploadWeightAndBias(blk.Ffn0_W, blk.Ffn0_B, FfnDim);
            (blk.D_Ffn2_W, blk.D_Ffn2_B) = UploadWeightAndBias(blk.Ffn2_W, blk.Ffn2_B, HiddenDim);
            blk.D_Norm3_W = UploadVector(blk.Norm3_W, HiddenDim);
            blk.D_Norm3_B = UploadVector(blk.Norm3_B, HiddenDim);

            if (blk.D_SelfQ_W == IntPtr.Zero || blk.D_SelfK_W == IntPtr.Zero ||
                blk.D_SelfV_W == IntPtr.Zero || blk.D_SelfO_W == IntPtr.Zero ||
                blk.D_CrossQ_W == IntPtr.Zero || blk.D_CrossK_W == IntPtr.Zero ||
                blk.D_CrossV_W == IntPtr.Zero || blk.D_CrossO_W == IntPtr.Zero ||
                blk.D_Ffn0_W == IntPtr.Zero || blk.D_Ffn2_W == IntPtr.Zero ||
                blk.D_SelfNormQ == IntPtr.Zero || blk.D_SelfNormK == IntPtr.Zero ||
                blk.D_CrossNormQ == IntPtr.Zero || blk.D_CrossNormK == IntPtr.Zero ||
                blk.D_Norm3_W == IntPtr.Zero || blk.D_Norm3_B == IntPtr.Zero)
            {
                GlacierDiagnostics.LogWarning($"[GLACIER GPU] Unsupported weight dtype in Wan2.1 block {i}.");
                allUploaded = false;
                break;
            }
        }

        if (allUploaded)
        {
            _gpuWeightsUploaded = true;
        }
        else
        {
            _gpuWeightsUploaded = true; // allow FreeGpuBlockWeights to clean up partial allocations
            FreeGpuBlockWeights();
        }
    }

    private void FreeGpuBlockWeights()
    {
        if (_gpu == null || !_gpuWeightsUploaded) return;

        for (int i = 0; i < NumBlocks; i++)
        {
            var blk = _blocks[i];
            FreeDevicePtr(ref blk.D_SelfQ_W); FreeDevicePtr(ref blk.D_SelfQ_B);
            FreeDevicePtr(ref blk.D_SelfK_W); FreeDevicePtr(ref blk.D_SelfK_B);
            FreeDevicePtr(ref blk.D_SelfV_W); FreeDevicePtr(ref blk.D_SelfV_B);
            FreeDevicePtr(ref blk.D_SelfO_W); FreeDevicePtr(ref blk.D_SelfO_B);
            FreeDevicePtr(ref blk.D_SelfNormQ); FreeDevicePtr(ref blk.D_SelfNormK);

            FreeDevicePtr(ref blk.D_CrossQ_W); FreeDevicePtr(ref blk.D_CrossQ_B);
            FreeDevicePtr(ref blk.D_CrossK_W); FreeDevicePtr(ref blk.D_CrossK_B);
            FreeDevicePtr(ref blk.D_CrossV_W); FreeDevicePtr(ref blk.D_CrossV_B);
            FreeDevicePtr(ref blk.D_CrossO_W); FreeDevicePtr(ref blk.D_CrossO_B);
            FreeDevicePtr(ref blk.D_CrossNormQ); FreeDevicePtr(ref blk.D_CrossNormK);

            FreeDevicePtr(ref blk.D_Ffn0_W); FreeDevicePtr(ref blk.D_Ffn0_B);
            FreeDevicePtr(ref blk.D_Ffn2_W); FreeDevicePtr(ref blk.D_Ffn2_B);
            FreeDevicePtr(ref blk.D_Norm3_W); FreeDevicePtr(ref blk.D_Norm3_B);
        }

        _gpuWeightsUploaded = false;
    }

    private void FreeGpuActivationBuffers()
    {
        FreeDevicePtr(ref _dXDevice);
        FreeDevicePtr(ref _dYDevice);
        FreeDevicePtr(ref _dQDevice);
        FreeDevicePtr(ref _dKDevice);
        FreeDevicePtr(ref _dVDevice);
        FreeDevicePtr(ref _dAttnOut);
        FreeDevicePtr(ref _dFfnInter);
        FreeDevicePtr(ref _dTxtDevice);
        FreeDevicePtr(ref _dRoPECos);
        FreeDevicePtr(ref _dRoPESin);
        _dXCapacity = 0;
        _dFfnCapacity = 0;
        _dTxtCapacity = 0;
        _dRoPECapacity = 0;
        _cachedRopeUploadedToGpu = false;
        _uploadedTxtGeneration = -1;
    }

    private void EnsureGpuBuffers(int numTokens, int numTxtTokens = 0)
    {
        if (_gpu == null) return;
        int maxTokens = Math.Max(numTokens, numTxtTokens);
        nuint xBytes = (nuint)((long)maxTokens * HiddenDim * sizeof(float));
        nuint ffnBytes = (nuint)((long)numTokens * FfnDim * sizeof(float));

        if (xBytes > _dXCapacity)
        {
            FreeDevicePtr(ref _dXDevice);
            FreeDevicePtr(ref _dYDevice);
            FreeDevicePtr(ref _dQDevice);
            FreeDevicePtr(ref _dKDevice);
            FreeDevicePtr(ref _dVDevice);
            FreeDevicePtr(ref _dAttnOut);

            _dXCapacity = xBytes * 12 / 10 + 1024 * 1024;
            _dXDevice = _gpu.AllocateDevice(_dXCapacity);
            _dYDevice = _gpu.AllocateDevice(_dXCapacity);
            _dQDevice = _gpu.AllocateDevice(_dXCapacity);
            _dKDevice = _gpu.AllocateDevice(_dXCapacity);
            _dVDevice = _gpu.AllocateDevice(_dXCapacity);
            _dAttnOut = _gpu.AllocateDevice(_dXCapacity);
        }

        if (ffnBytes > _dFfnCapacity)
        {
            FreeDevicePtr(ref _dFfnInter);
            _dFfnCapacity = ffnBytes * 12 / 10 + 1024 * 1024;
            _dFfnInter = _gpu.AllocateDevice(_dFfnCapacity);
        }

        if (numTxtTokens > 0)
        {
            nuint txtBytes = (nuint)((long)numTxtTokens * HiddenDim * sizeof(float));
            if (txtBytes > _dTxtCapacity)
            {
                FreeDevicePtr(ref _dTxtDevice);
                _dTxtCapacity = txtBytes * 12 / 10 + 256 * 1024;
                _dTxtDevice = _gpu.AllocateDevice(_dTxtCapacity);
                _uploadedTxtGeneration = -1;
            }
        }

        nuint ropeBytes = (nuint)((long)numTokens * 64 * sizeof(float));
        if (ropeBytes > _dRoPECapacity)
        {
            FreeDevicePtr(ref _dRoPECos);
            FreeDevicePtr(ref _dRoPESin);
            _dRoPECapacity = ropeBytes * 12 / 10 + 256 * 1024;
            _dRoPECos = _gpu.AllocateDevice(_dRoPECapacity);
            _dRoPESin = _gpu.AllocateDevice(_dRoPECapacity);
            _cachedRopeUploadedToGpu = false;
        }
    }

    private IntPtr UploadVector(GgufTensorInfo t, int count)
    {
        if (_gpu == null) return IntPtr.Zero;
        nuint bytes = (nuint)((long)count * sizeof(float));
        IntPtr d = _gpu.AllocateDevice(bytes);

        if (t.Type == GgufType.F32)
        {
            _gpu.CopyToDevice(d, (IntPtr)_gguf.GetTensorPointer(t), bytes);
            return d;
        }

        float[] tmp = new float[count];
        byte* raw = _gguf.GetTensorPointer(t);
        if (t.Type == GgufType.F16)
        {
            Half* hPtr = (Half*)raw;
            for (int i = 0; i < count; i++) tmp[i] = (float)hPtr[i];
        }
        else if (t.Type == GgufType.BF16)
        {
            ushort* uPtr = (ushort*)raw;
            for (int i = 0; i < count; i++) tmp[i] = BitConverter.UInt32BitsToSingle((uint)uPtr[i] << 16);
        }
        else
        {
            _gpu.FreeDevice(d);
            return IntPtr.Zero;
        }

        fixed (float* pTmp = tmp)
        {
            _gpu.CopyToDevice(d, (IntPtr)pTmp, bytes);
        }
        return d;
    }

    private (IntPtr dW, IntPtr dB) UploadWeightAndBias(GgufTensorInfo w, GgufTensorInfo? b, int nRows)
    {
        if (_gpu == null || !_gpu.SupportsGpuMatMul(w.Type))
            return (IntPtr.Zero, IntPtr.Zero);

        nuint wBytes = (nuint)w.GetByteSize();
        IntPtr dW = _gpu.AllocateDevice(wBytes);
        IntPtr dB = IntPtr.Zero;
        try
        {
            _gpu.CopyToDevice(dW, (IntPtr)_gguf.GetTensorPointer(w), wBytes);
            if (b != null)
            {
                dB = UploadVector(b, nRows);
                if (dB == IntPtr.Zero)
                {
                    _gpu.FreeDevice(dW);
                    return (IntPtr.Zero, IntPtr.Zero);
                }
            }
            return (dW, dB);
        }
        catch
        {
            if (dW != IntPtr.Zero) _gpu.FreeDevice(dW);
            if (dB != IntPtr.Zero) _gpu.FreeDevice(dB);
            throw;
        }
    }

    private void FreeDevicePtr(ref IntPtr ptr)
    {
        if (_gpu != null && ptr != IntPtr.Zero)
        {
            _gpu.FreeDevice(ptr);
            ptr = IntPtr.Zero;
        }
    }

    private void EnsureHostTokenBuffers(int totalTokens)
    {
        if (_hostTokenCapacity >= totalTokens && _tokenBufferA != null)
            return;

        if (_tokenBufferA != null) NativeMemory.AlignedFree(_tokenBufferA);
        if (_ropeCos != null) NativeMemory.AlignedFree(_ropeCos);
        if (_ropeSin != null) NativeMemory.AlignedFree(_ropeSin);

        _tokenBufferA = (float*)NativeMemory.AlignedAlloc((nuint)((long)totalTokens * HiddenDim * sizeof(float)), 64);
        _ropeCos = (float*)NativeMemory.AlignedAlloc((nuint)((long)totalTokens * 64 * sizeof(float)), 64);
        _ropeSin = (float*)NativeMemory.AlignedAlloc((nuint)((long)totalTokens * 64 * sizeof(float)), 64);
        _hostTokenCapacity = totalTokens;
        _cachedRopeFrames = -1;
        _cachedRopeUploadedToGpu = false;
    }

    private void EnsureCpuBlockScratch(int totalTokens, int numTxtTokens)
    {
        int needed = Math.Max(totalTokens, numTxtTokens);
        if (_cpuScratchCapacity >= needed && _tokenBufferB != null)
            return;

        if (_tokenBufferB != null) NativeMemory.AlignedFree(_tokenBufferB);
        if (_tokenBufferC != null) NativeMemory.AlignedFree(_tokenBufferC);
        if (_qBuffer != null) NativeMemory.AlignedFree(_qBuffer);
        if (_kBuffer != null) NativeMemory.AlignedFree(_kBuffer);
        if (_vBuffer != null) NativeMemory.AlignedFree(_vBuffer);
        if (_ffnIntermediate != null) NativeMemory.AlignedFree(_ffnIntermediate);

        nuint tokBytes = (nuint)((long)needed * HiddenDim * sizeof(float));
        _tokenBufferB = (float*)NativeMemory.AlignedAlloc(tokBytes, 64);
        _tokenBufferC = (float*)NativeMemory.AlignedAlloc(tokBytes, 64);
        _qBuffer = (float*)NativeMemory.AlignedAlloc(tokBytes, 64);
        _kBuffer = (float*)NativeMemory.AlignedAlloc(tokBytes, 64);
        _vBuffer = (float*)NativeMemory.AlignedAlloc(tokBytes, 64);
        _ffnIntermediate = (float*)NativeMemory.AlignedAlloc((nuint)((long)needed * FfnDim * sizeof(float)), 64);
        _cpuScratchCapacity = needed;
    }

    private ProjectedTextCacheEntry? GetOrProjectText(ReadOnlySpan<float> textContext, int numTxtTokens)
    {
        if (numTxtTokens <= 0)
            return null;

        int inputLen = numTxtTokens * 4096;
        ReadOnlySpan<float> slice = textContext.Slice(0, inputLen);
        ulong hash = HashFloatSpan(slice);

        for (int i = 0; i < _txtCache.Length; i++)
        {
            var entry = _txtCache[i];
            if (entry != null &&
                entry.NumTokens == numTxtTokens &&
                entry.Hash == hash &&
                entry.InputCopy.AsSpan().SequenceEqual(slice))
            {
                return entry;
            }
        }

        float[] inputCopy = slice.ToArray();
        float[] projectedCopy = new float[numTxtTokens * HiddenDim];
        fixed (float* pProj = projectedCopy)
        {
            ProjectText(slice, numTxtTokens, pProj);
        }

        var created = new ProjectedTextCacheEntry
        {
            InputCopy = inputCopy,
            ProjectedCopy = projectedCopy,
            NumTokens = numTxtTokens,
            Hash = hash,
            Generation = ++_txtCacheGeneration
        };

        _txtCache[_txtCacheNextSlot] = created;
        _txtCacheNextSlot = (_txtCacheNextSlot + 1) % _txtCache.Length;
        return created;
    }

    private static ulong HashFloatSpan(ReadOnlySpan<float> data)
    {
        ReadOnlySpan<ulong> qwords = MemoryMarshal.Cast<float, ulong>(data);
        ulong h = 14695981039346656037UL;
        // Stride by 8 qwords for ultra-fast prefilter (exact equality is verified via SequenceEqual)
        for (int i = 0; i < qwords.Length; i += 8)
        {
            h ^= qwords[i];
            h *= 1099511628211UL;
        }
        if (qwords.Length > 0)
        {
            h ^= qwords[^1];
            h *= 1099511628211UL;
        }
        return h ^ (ulong)data.Length;
    }

    /// <summary>
    /// Evaluates the full 30-block Wan2.1 Diffusion Transformer to predict the flow velocity field,
    /// with optional training-free <see cref="DiTStepForecaster"/> acceleration (FirstBlockCache / TeaCache / TaylorSeer).
    /// Hardware accelerated on CUDA or ROCm/HIP with seamless CPU fallback.
    /// </summary>
    public void PredictVelocity(
        ReadOnlySpan<float> latents,
        int temporalFrames,
        int latentH,
        int latentW,
        float timestep,
        ReadOnlySpan<float> textContext,
        int numTxtTokens,
        Span<float> velocityOut,
        DiTStepForecaster? stepForecaster = null,
        int forecasterStreamIndex = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int tokenH = latentH / PatchSize;
        int tokenW = latentW / PatchSize;
        int spatialTokens = tokenH * tokenW;
        int totalImgTokens = temporalFrames * spatialTokens;

        if (totalImgTokens > _maxTokens)
        {
            throw new ArgumentException($"Total image tokens ({totalImgTokens}) exceeds capacity ({_maxTokens}).");
        }

        EnsureHostTokenBuffers(totalImgTokens);

        // 1. Cached 3D RoPE lookup table across steps
        if (_cachedRopeFrames != temporalFrames || _cachedRopeH != tokenH || _cachedRopeW != tokenW)
        {
            Precompute3DRoPE(temporalFrames, tokenH, tokenW, _ropeCos, _ropeSin);
            _cachedRopeFrames = temporalFrames;
            _cachedRopeH = tokenH;
            _cachedRopeW = tokenW;
            _cachedRopeUploadedToGpu = false;
        }

        // 2. Timestep Embedding
        ComputeTimeEmbedding(timestep, _timeVec, _timeModAll);

        // 3. Cached Text Context Projection: [numTxtTokens, 4096] -> [numTxtTokens, 1536]
        ProjectedTextCacheEntry? txtEntry = GetOrProjectText(textContext, numTxtTokens);
        float[] projectedTxtArr = txtEntry?.ProjectedCopy ?? Array.Empty<float>();

        // 4. Patchify & Project input latents to hidden dimension: [totalImgTokens, 64] -> [totalImgTokens, 1536]
        PatchifyAndProject(latents, temporalFrames, latentH, latentW, _tokenBufferA);

        // 5. Evaluate 30 Transformer Blocks with AdaLN Modulation, 3D RoPE, Gating, and optional DiTStepForecaster
        float* currentTokens = _tokenBufferA;
        int elemCount = totalImgTokens * HiddenDim;
        nuint elemBytes = (nuint)((long)elemCount * sizeof(float));

        bool useForecaster = stepForecaster != null && stepForecaster.Mode != DiTForecastMode.Disabled;
        int forecasterStepIndex = useForecaster
            ? stepForecaster!.TotalSteps / Math.Max(1, stepForecaster.StreamCount)
            : 0;

        if (useForecaster)
        {
            EnsureForecasterScratch(elemCount);
            new ReadOnlySpan<float>(currentTokens, elemCount).CopyTo(_forecasterInput);
        }

        // Re-upload weights transparently if previously evicted via EvictGpuWeights()
        if (_gpu != null && !_gpuWeightsUploaded)
        {
            UploadGpuBlockWeights();
        }

        fixed (float* projectedTxt = projectedTxtArr)
        {
            if (IsGpuAccelerated)
            {
                _gpu!.MakeCurrent();
                EnsureGpuBuffers(totalImgTokens, numTxtTokens);
                _gpu.CopyToDevice(_dXDevice, (IntPtr)currentTokens, elemBytes);

                if (!_cachedRopeUploadedToGpu)
                {
                    nuint ropeBytes = (nuint)((long)totalImgTokens * 64 * sizeof(float));
                    _gpu.CopyToDevice(_dRoPECos, (IntPtr)_ropeCos, ropeBytes);
                    _gpu.CopyToDevice(_dRoPESin, (IntPtr)_ropeSin, ropeBytes);
                    _cachedRopeUploadedToGpu = true;
                }

                if (numTxtTokens > 0 && txtEntry != null && _uploadedTxtGeneration != txtEntry.Generation)
                {
                    _gpu.CopyToDevice(_dTxtDevice, (IntPtr)projectedTxt, (nuint)((long)numTxtTokens * HiddenDim * sizeof(float)));
                    _uploadedTxtGeneration = txtEntry.Generation;
                }

                bool skipped = false;
                for (int blkIdx = 0; blkIdx < NumBlocks; blkIdx++)
                {
                    var blk = _blocks[blkIdx];
                    ExecuteBlockGpu(blk, totalImgTokens, temporalFrames, tokenH, tokenW, _ropeCos, _ropeSin, projectedTxt, numTxtTokens, _timeModAll);

                    if (blkIdx == 0 && useForecaster)
                    {
                        _gpu.Synchronize();
                        fixed (float* pB0 = _forecasterBlock0)
                        {
                            _gpu.CopyToHost((IntPtr)pB0, _dXDevice, elemBytes);
                        }
                        for (int i = 0; i < elemCount; i++) _forecasterScratch![i] = _forecasterBlock0![i] - _forecasterInput![i];

                        if (stepForecaster!.ShouldSkipRemainingBlocks(
                            forecasterStepIndex, timestep, _forecasterScratch.AsSpan(0, elemCount), forecasterStreamIndex))
                        {
                            stepForecaster.ForecastAndAdd(
                                _forecasterBlock0.AsSpan(0, elemCount),
                                timestep,
                                new Span<float>(currentTokens, elemCount),
                                forecasterStreamIndex);
                            skipped = true;
                            break;
                        }
                    }
                }

                if (!skipped)
                {
                    _gpu.Synchronize();
                    _gpu.CopyToHost((IntPtr)currentTokens, _dXDevice, elemBytes);
                    if (useForecaster)
                    {
                        for (int i = 0; i < elemCount; i++) _forecasterScratch![i] = currentTokens[i] - _forecasterBlock0![i];
                        stepForecaster!.RecordFullResidual(timestep, _forecasterScratch.AsSpan(0, elemCount), forecasterStreamIndex);
                    }
                }
            }
            else
            {
                EnsureCpuBlockScratch(totalImgTokens, numTxtTokens);
                bool skipped = false;
                for (int blkIdx = 0; blkIdx < NumBlocks; blkIdx++)
                {
                    var blk = _blocks[blkIdx];
                    ExecuteBlockCpu(currentTokens, totalImgTokens, temporalFrames, tokenH, tokenW, _ropeCos, _ropeSin, projectedTxt, numTxtTokens, blk, _timeModAll);

                    if (blkIdx == 0 && useForecaster)
                    {
                        new ReadOnlySpan<float>(currentTokens, elemCount).CopyTo(_forecasterBlock0);
                        for (int i = 0; i < elemCount; i++) _forecasterScratch![i] = _forecasterBlock0![i] - _forecasterInput![i];

                        if (stepForecaster!.ShouldSkipRemainingBlocks(
                            forecasterStepIndex, timestep, _forecasterScratch.AsSpan(0, elemCount), forecasterStreamIndex))
                        {
                            stepForecaster.ForecastAndAdd(
                                _forecasterBlock0.AsSpan(0, elemCount),
                                timestep,
                                new Span<float>(currentTokens, elemCount),
                                forecasterStreamIndex);
                            skipped = true;
                            break;
                        }
                    }
                }

                if (!skipped && useForecaster)
                {
                    for (int i = 0; i < elemCount; i++) _forecasterScratch![i] = currentTokens[i] - _forecasterBlock0![i];
                    stepForecaster!.RecordFullResidual(timestep, _forecasterScratch.AsSpan(0, elemCount), forecasterStreamIndex);
                }
            }
        }

        // 6. Final Head Layer: AdaLN Modulate (head.modulation + _timeVec), Project [1536 -> 64], and Unpatchify to velocity field
        UnpatchifyAndOutput(currentTokens, temporalFrames, latentH, latentW, velocityOut);
    }

    private void EnsureForecasterScratch(int elemCount)
    {
        if (_forecasterInput == null || _forecasterInput.Length < elemCount)
            _forecasterInput = new float[elemCount];
        if (_forecasterBlock0 == null || _forecasterBlock0.Length < elemCount)
            _forecasterBlock0 = new float[elemCount];
        if (_forecasterScratch == null || _forecasterScratch.Length < elemCount)
            _forecasterScratch = new float[elemCount];
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            FreeGpuBlockWeights();
            FreeGpuActivationBuffers();
            FreeDevicePtr(ref _dBlockModAll);

            _gpu?.Dispose();

            if (_timeVec != null) { NativeMemory.AlignedFree(_timeVec); _timeVec = null; }
            if (_timeModAll != null) { NativeMemory.AlignedFree(_timeModAll); _timeModAll = null; }
            if (_blockModHost != null) { NativeMemory.AlignedFree(_blockModHost); _blockModHost = null; }
            if (_tokenBufferA != null) { NativeMemory.AlignedFree(_tokenBufferA); _tokenBufferA = null; }
            if (_tokenBufferB != null) { NativeMemory.AlignedFree(_tokenBufferB); _tokenBufferB = null; }
            if (_tokenBufferC != null) { NativeMemory.AlignedFree(_tokenBufferC); _tokenBufferC = null; }
            if (_qBuffer != null) { NativeMemory.AlignedFree(_qBuffer); _qBuffer = null; }
            if (_kBuffer != null) { NativeMemory.AlignedFree(_kBuffer); _kBuffer = null; }
            if (_vBuffer != null) { NativeMemory.AlignedFree(_vBuffer); _vBuffer = null; }
            if (_ffnIntermediate != null) { NativeMemory.AlignedFree(_ffnIntermediate); _ffnIntermediate = null; }
            if (_ropeCos != null) { NativeMemory.AlignedFree(_ropeCos); _ropeCos = null; }
            if (_ropeSin != null) { NativeMemory.AlignedFree(_ropeSin); _ropeSin = null; }
            _gguf.Dispose();
        }
    }
}
