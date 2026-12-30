namespace Glacier.Media.Video.Ltx2;

using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

/// <summary>
/// Pure .NET 10 real-weight loader and forward pass matching Lightricks <c>LTX2TextConnectors</c>
/// (<c>connectors/diffusion_pytorch_model.safetensors</c>).
/// Implements exact <c>per_layer_masked_mean_norm(scale_factor=8)</c> over all 49 Gemma 3 hidden states,
/// zero-copy BF16 <c>text_proj_in</c> (<c>[3840, 188160]</c>), front-aligned <c>learnable_registers</c>
/// (<c>[128, 3840]</c>), 1D head-banded split RoPE (<c>base_seq_len=4096</c>), and 2 bidirectional
/// transformer blocks each for video and audio streams.
/// Accelerated across NVIDIA CUDA, AMD ROCm/HIP, and Apple Silicon Metal 3/4 with full CPU fallback.
/// </summary>
public sealed unsafe class Ltx2TextConnectors : IDisposable
{
    private const long MaxProjWeightChunkBytes = 64L * 1024 * 1024; // 64 MB per chunk (128 MB double-buffered)
    private const long MinGpuVramHeadroomBytes = 256L * 1024 * 1024; // 256 MB safety floor

    private readonly ShardedSafetensorsStore? _store;
    private readonly bool _ownsStore;
    private readonly Ltx2ConnectorsConfig _cfg;
    private readonly WeightTensor _textProjIn;

    private readonly ConnectorStream _video;
    private readonly ConnectorStream _audio;

    private MediaGpuRuntime? _gpu;
    private IntPtr _fnRmsNorm;
    private IntPtr _fnRmsNormRopeSplit;
    private IntPtr _fnAttnBiFlash;
    private IntPtr _fnAttnBi;
    private IntPtr _fnGelu;
    private IntPtr _fnVecAdd;

    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;
    private Ltx2MetalKernels? _metalLtx;
    private bool _disposed;

    public Ltx2ConnectorsConfig Config => _cfg;
    public bool HasTrainedWeights => _store != null;
    public bool IsGpuAccelerated => _gpu != null || IsMetalAccelerated;
    public bool IsMetalAccelerated => _metalCtx != null && _metalInf != null && _metalLtx != null;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : IsMetalAccelerated ? "Metal" : "Cpu";
    public double LastProjInMilliseconds { get; private set; }
    public double LastConnectorsMilliseconds { get; private set; }
    public ulong PeakVramBytes { get; private set; }

    private sealed class WeightTensor
    {
        public readonly byte* MmapPtr;
        public readonly ushort[]? OwnedBf16;
        public readonly float[]? OwnedF32;
        public readonly int Rows;
        public readonly int Cols;
        public readonly bool IsBf16;

        public int ElemBytes => IsBf16 ? 2 : 4;
        public long ByteLength => (long)Rows * Cols * ElemBytes;
        public GgufType GgufDtype => IsBf16 ? GgufType.BF16 : GgufType.F32;

        public WeightTensor(byte* mmapPtr, int rows, int cols, bool isBf16)
        {
            MmapPtr = mmapPtr;
            Rows = rows;
            Cols = cols;
            IsBf16 = isBf16;
        }

        public WeightTensor(ushort[] bf16, int rows, int cols)
        {
            OwnedBf16 = bf16;
            Rows = rows;
            Cols = cols;
            IsBf16 = true;
        }

        public WeightTensor(float[] f32, int rows, int cols)
        {
            OwnedF32 = f32;
            Rows = rows;
            Cols = cols;
            IsBf16 = false;
        }
    }

    private sealed class ConnectorBlock
    {
        public required WeightTensor Q_W, K_W, V_W, O_W;
        public required float[] Q_B, K_B, V_B, O_B;
        public required float[] NormQ, NormK;
        public required WeightTensor Ff0_W, Ff2_W;
        public required float[] Ff0_B, Ff2_B;
    }

    private sealed class ConnectorStream
    {
        public required int NumHeads;
        public required int HeadDim;
        public required int Dim;
        public required int FfnDim;
        public required float[] LearnableRegisters; // [NumRegisters * Dim]
        public required int NumRegisters;
        public required ConnectorBlock[] Blocks;
    }

    private Ltx2TextConnectors(
        ShardedSafetensorsStore? store,
        bool ownsStore,
        Ltx2ConnectorsConfig cfg,
        WeightTensor textProjIn,
        ConnectorStream video,
        ConnectorStream audio,
        MediaGpuRuntime? gpu,
        MetalContext? metalCtx = null,
        MetalInferenceKernels? metalInf = null,
        Ltx2MetalKernels? metalLtx = null)
    {
        _store = store;
        _ownsStore = ownsStore;
        _cfg = cfg;
        _textProjIn = textProjIn;
        _video = video;
        _audio = audio;
        _gpu = gpu;
        _metalCtx = metalCtx;
        _metalInf = metalInf;
        _metalLtx = metalLtx;

        if (_gpu != null)
        {
            _fnRmsNorm = _gpu.TryGetFunction("rms_norm_batch");
            _fnRmsNormRopeSplit = _gpu.TryGetFunction("rmsnorm_rope_split_headband_f32");
            _fnAttnBiFlash = _gpu.TryGetFunction("attention_bidirectional_flash_batch");
            _fnAttnBi = _gpu.TryGetFunction("attention_bidirectional_batch");
            _fnGelu = _gpu.TryGetFunction("flux_gelu_kernel");
            _fnVecAdd = _gpu.TryGetFunction("vec_add_kernel");

            if (_fnRmsNorm == IntPtr.Zero || _fnGelu == IntPtr.Zero || _fnVecAdd == IntPtr.Zero ||
                (_fnAttnBiFlash == IntPtr.Zero && _fnAttnBi == IntPtr.Zero))
            {
                GlacierDiagnostics.LogWarning("[Ltx2TextConnectors] Required GPU kernels missing; falling back to CPU.");
                _gpu.Dispose();
                _gpu = null;
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (MetalContext? Ctx, MetalInferenceKernels? Inf, Ltx2MetalKernels? Ltx) TryInitMetal()
    {
        if (!OperatingSystem.IsMacOS()) return (null, null, null);
        MetalContext? ctx = null;
        MetalInferenceKernels? inf = null;
        Ltx2MetalKernels? ltx = null;
        try
        {
            if (!MetalContext.IsSupported) return (null, null, null);
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            ltx = new Ltx2MetalKernels(ctx);
            return (ctx, inf, ltx);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Ltx2TextConnectors] Metal init skipped ({ex.Message}); using CPU.", ex);
            ltx?.Dispose();
            inf?.Dispose();
            ctx?.Dispose();
            return (null, null, null);
        }
    }

    private static (MediaGpuRuntime? Gpu, MetalContext? MetalCtx, MetalInferenceKernels? MetalInf, Ltx2MetalKernels? MetalLtx)
        AcquireDevice(MediaDevicePreference devicePreference)
    {
        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);
        MetalContext? metalCtx = null;
        MetalInferenceKernels? metalInf = null;
        Ltx2MetalKernels? metalLtx = null;
        if (gpu == null && (devicePreference == MediaDevicePreference.Metal ||
                            (devicePreference == MediaDevicePreference.Auto && OperatingSystem.IsMacOS())))
        {
            (metalCtx, metalInf, metalLtx) = TryInitMetal();
        }
        return (gpu, metalCtx, metalInf, metalLtx);
    }

    public static Ltx2TextConnectors LoadFromDirectory(
        string connectorsDir,
        Ltx2ConnectorsConfig? config = null,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(connectorsDir);
        if (!Directory.Exists(connectorsDir))
            throw new DirectoryNotFoundException($"LTX-2 connectors directory not found: '{connectorsDir}'.");

        var cfg = config ?? new Ltx2ConnectorsConfig();
        var (gpu, metalCtx, metalInf, metalLtx) = AcquireDevice(devicePreference);
        var store = ShardedSafetensorsStore.Open(connectorsDir);
        try
        {
            WeightTensor LoadWeight(string key)
            {
                if (!store.TryGetTensor(key, out SafetensorsTensorInfo info, out byte* ptr))
                    throw new InvalidDataException($"Missing '{key}' in '{connectorsDir}'.");
                int rows = (int)info.Shape[0];
                int cols = (int)info.Shape[1];
                if (string.Equals(info.Dtype, "BF16", StringComparison.Ordinal))
                    return new WeightTensor(ptr, rows, cols, isBf16: true);
                if (string.Equals(info.Dtype, "F32", StringComparison.Ordinal))
                    return new WeightTensor(ptr, rows, cols, isBf16: false);
                return new WeightTensor(store.ReadAsFloat32Array(key), rows, cols);
            }

            WeightTensor textProjIn = LoadWeight("text_proj_in.weight");

            ConnectorStream LoadStream(string prefix, int heads, int headDim, int numLayers, int numRegs)
            {
                int dim = heads * headDim;
                float[] regs = store.ReadAsFloat32Array($"{prefix}.learnable_registers");
                var blocks = new ConnectorBlock[numLayers];
                for (int i = 0; i < numLayers; i++)
                {
                    string bp = $"{prefix}.transformer_blocks.{i}.";
                    blocks[i] = new ConnectorBlock
                    {
                        Q_W = LoadWeight(bp + "attn1.to_q.weight"),
                        Q_B = store.ReadAsFloat32Array(bp + "attn1.to_q.bias"),
                        K_W = LoadWeight(bp + "attn1.to_k.weight"),
                        K_B = store.ReadAsFloat32Array(bp + "attn1.to_k.bias"),
                        V_W = LoadWeight(bp + "attn1.to_v.weight"),
                        V_B = store.ReadAsFloat32Array(bp + "attn1.to_v.bias"),
                        O_W = LoadWeight(bp + "attn1.to_out.0.weight"),
                        O_B = store.ReadAsFloat32Array(bp + "attn1.to_out.0.bias"),
                        NormQ = store.ReadAsFloat32Array(bp + "attn1.norm_q.weight"),
                        NormK = store.ReadAsFloat32Array(bp + "attn1.norm_k.weight"),
                        Ff0_W = LoadWeight(bp + "ff.net.0.proj.weight"),
                        Ff0_B = store.ReadAsFloat32Array(bp + "ff.net.0.proj.bias"),
                        Ff2_W = LoadWeight(bp + "ff.net.2.weight"),
                        Ff2_B = store.ReadAsFloat32Array(bp + "ff.net.2.bias")
                    };
                }
                return new ConnectorStream
                {
                    NumHeads = heads,
                    HeadDim = headDim,
                    Dim = dim,
                    FfnDim = blocks[0].Ff0_B.Length,
                    LearnableRegisters = regs,
                    NumRegisters = numRegs,
                    Blocks = blocks
                };
            }

            var video = LoadStream(
                "video_connector",
                cfg.VideoConnectorNumAttentionHeads,
                cfg.VideoConnectorAttentionHeadDim,
                cfg.VideoConnectorNumLayers,
                cfg.VideoConnectorNumLearnableRegisters);
            var audio = LoadStream(
                "audio_connector",
                cfg.AudioConnectorNumAttentionHeads,
                cfg.AudioConnectorAttentionHeadDim,
                cfg.AudioConnectorNumLayers,
                cfg.AudioConnectorNumLearnableRegisters);

            return new Ltx2TextConnectors(
                store, ownsStore: true, cfg, textProjIn, video, audio, gpu, metalCtx, metalInf, metalLtx);
        }
        catch
        {
            store.Dispose();
            gpu?.Dispose();
            metalLtx?.Dispose();
            metalInf?.Dispose();
            metalCtx?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a deterministic synthetic <see cref="Ltx2TextConnectors"/> instance for parity and
    /// benchmark tests without requiring external safetensors checkpoints.
    /// </summary>
    public static Ltx2TextConnectors CreateSyntheticForTest(
        Ltx2ConnectorsConfig? config = null,
        int ffnMult = 4,
        bool useBf16 = true,
        int seed = 42,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        var cfg = config ?? new Ltx2ConnectorsConfig
        {
            CaptionChannels = 256,
            VideoConnectorNumAttentionHeads = 4,
            VideoConnectorAttentionHeadDim = 64,
            VideoConnectorNumLayers = 2,
            VideoConnectorNumLearnableRegisters = 16,
            AudioConnectorNumAttentionHeads = 4,
            AudioConnectorAttentionHeadDim = 64,
            AudioConnectorNumLayers = 2,
            AudioConnectorNumLearnableRegisters = 16,
            TextProjInFactor = 4
        };

        var rng = new Random(seed);
        float NextScaled(float scale) => (float)((rng.NextDouble() * 2.0 - 1.0) * scale);

        WeightTensor MakeWeight(int rows, int cols, float scale)
        {
            int count = checked(rows * cols);
            if (useBf16)
            {
                var bf = new ushort[count];
                for (int i = 0; i < count; i++)
                    bf[i] = ShardedSafetensorsStore.FloatToBf16(NextScaled(scale));
                return new WeightTensor(bf, rows, cols);
            }
            var f = new float[count];
            for (int i = 0; i < count; i++)
                f[i] = NextScaled(scale);
            return new WeightTensor(f, rows, cols);
        }

        float[] MakeArray(int count, float scale, float offset = 0f)
        {
            var a = new float[count];
            for (int i = 0; i < count; i++)
                a[i] = offset + NextScaled(scale);
            return a;
        }

        int dim = cfg.CaptionChannels;
        int packedDim = checked(dim * cfg.TextProjInFactor);
        var textProjIn = MakeWeight(dim, packedDim, 1f / MathF.Sqrt(Math.Max(1, packedDim)));

        ConnectorStream BuildStream(int heads, int headDim, int numLayers, int numRegs)
        {
            int sDim = heads * headDim;
            int ffnDim = checked(sDim * ffnMult);
            float sAttn = 1f / MathF.Sqrt(Math.Max(1, sDim));
            float sFfn = 1f / MathF.Sqrt(Math.Max(1, ffnDim));
            var blocks = new ConnectorBlock[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                blocks[i] = new ConnectorBlock
                {
                    Q_W = MakeWeight(sDim, sDim, sAttn),
                    Q_B = MakeArray(sDim, 0.02f),
                    K_W = MakeWeight(sDim, sDim, sAttn),
                    K_B = MakeArray(sDim, 0.02f),
                    V_W = MakeWeight(sDim, sDim, sAttn),
                    V_B = MakeArray(sDim, 0.02f),
                    O_W = MakeWeight(sDim, sDim, sAttn),
                    O_B = MakeArray(sDim, 0.02f),
                    NormQ = MakeArray(sDim, 0.1f, 1.0f),
                    NormK = MakeArray(sDim, 0.1f, 1.0f),
                    Ff0_W = MakeWeight(ffnDim, sDim, sAttn),
                    Ff0_B = MakeArray(ffnDim, 0.02f),
                    Ff2_W = MakeWeight(sDim, ffnDim, sFfn),
                    Ff2_B = MakeArray(sDim, 0.02f)
                };
            }
            return new ConnectorStream
            {
                NumHeads = heads,
                HeadDim = headDim,
                Dim = sDim,
                FfnDim = ffnDim,
                LearnableRegisters = MakeArray(checked(numRegs * sDim), 0.1f),
                NumRegisters = numRegs,
                Blocks = blocks
            };
        }

        var video = BuildStream(
            cfg.VideoConnectorNumAttentionHeads,
            cfg.VideoConnectorAttentionHeadDim,
            cfg.VideoConnectorNumLayers,
            cfg.VideoConnectorNumLearnableRegisters);
        var audio = BuildStream(
            cfg.AudioConnectorNumAttentionHeads,
            cfg.AudioConnectorAttentionHeadDim,
            cfg.AudioConnectorNumLayers,
            cfg.AudioConnectorNumLearnableRegisters);

        var (gpu, metalCtx, metalInf, metalLtx) = AcquireDevice(devicePreference);
        return new Ltx2TextConnectors(
            store: null, ownsStore: false, cfg, textProjIn, video, audio, gpu, metalCtx, metalInf, metalLtx);
    }

    /// <summary>
    /// Normalizes the 49-layer stacked Gemma 3 hidden states using exact <c>per_layer_masked_mean_norm</c>,
    /// projects <c>[seqLen, 49 * 3840] -&gt; [seqLen, 3840]</c>, and runs both video &amp; audio connector stacks.
    /// </summary>
    /// <param name="hiddenStates">Shape <c>[seqLen, hiddenDim, numLayers]</c> laid out as <c>((t * hiddenDim) + d) * numLayers + l</c>.</param>
    /// <param name="seqLen">Total sequence length (must be divisible by <c>128</c>).</param>
    /// <param name="attentionMask">Binary mask of length <paramref name="seqLen"/> (1 = valid token, 0 = padding).</param>
    /// <param name="leftPadded">True for Gemma 3 left-padded sequences.</param>
    /// <param name="scaleFactor">Normalization scale factor (default 8.0 matching LTX-2.0).</param>
    public (float[] VideoEmbeds, float[] AudioEmbeds) Forward(
        ReadOnlySpan<float> hiddenStates,
        int seqLen,
        ReadOnlySpan<int> attentionMask,
        bool leftPadded = true,
        float scaleFactor = 8.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int hiddenDim = _cfg.CaptionChannels;
        int numLayers = _cfg.TextProjInFactor;
        int packedDim = hiddenDim * numLayers;
        if (packedDim != _textProjIn.Cols)
            throw new InvalidOperationException($"Packed text dim {packedDim} != text_proj_in input dim {_textProjIn.Cols}.");
        if (hiddenStates.Length < seqLen * packedDim)
            throw new ArgumentException("hiddenStates buffer too small.", nameof(hiddenStates));

        PeakVramBytes = 0UL;
        var projSw = Stopwatch.StartNew();

        // 1. Exact per_layer_masked_mean_norm matching condition_embedder_ltx2.py
        int numValid = 0;
        for (int t = 0; t < seqLen; t++)
            if (attentionMask[t] != 0) numValid++;

        var normed = new float[checked(seqLen * packedDim)];
        const double eps = 1e-6;
        int startValid = leftPadded ? (seqLen - numValid) : 0;
        int endValid = leftPadded ? seqLen : numValid;

        if (numValid > 0)
        {
            var layerMean = new double[numLayers];
            var layerMin = new float[numLayers];
            var layerMax = new float[numLayers];
            Array.Fill(layerMin, float.PositiveInfinity);
            Array.Fill(layerMax, float.NegativeInfinity);

            int tokenCount = endValid - startValid;
            var perTokSum = new double[tokenCount * numLayers];
            var perTokMin = new float[tokenCount * numLayers];
            var perTokMax = new float[tokenCount * numLayers];

            float[] hiddenCopy = hiddenStates.Slice(0, seqLen * packedDim).ToArray();
            Parallel.For(0, tokenCount, ti =>
            {
                int t = startValid + ti;
                int tOff = t * packedDim;
                int sOff = ti * numLayers;
                for (int l = 0; l < numLayers; l++)
                {
                    perTokMin[sOff + l] = float.PositiveInfinity;
                    perTokMax[sOff + l] = float.NegativeInfinity;
                }
                for (int d = 0; d < hiddenDim; d++)
                {
                    int tdOff = tOff + d * numLayers;
                    for (int l = 0; l < numLayers; l++)
                    {
                        float v = hiddenCopy[tdOff + l];
                        perTokSum[sOff + l] += v;
                        if (v < perTokMin[sOff + l]) perTokMin[sOff + l] = v;
                        if (v > perTokMax[sOff + l]) perTokMax[sOff + l] = v;
                    }
                }
            });

            for (int ti = 0; ti < tokenCount; ti++)
            {
                int sOff = ti * numLayers;
                for (int l = 0; l < numLayers; l++)
                {
                    layerMean[l] += perTokSum[sOff + l];
                    if (perTokMin[sOff + l] < layerMin[l]) layerMin[l] = perTokMin[sOff + l];
                    if (perTokMax[sOff + l] > layerMax[l]) layerMax[l] = perTokMax[sOff + l];
                }
            }

            double denom = numValid * (double)hiddenDim + eps;
            var invRange = new float[numLayers];
            var meanF = new float[numLayers];
            for (int l = 0; l < numLayers; l++)
            {
                meanF[l] = (float)(layerMean[l] / denom);
                float range = layerMax[l] - layerMin[l] + (float)eps;
                invRange[l] = scaleFactor / range;
            }

            Parallel.For(0, tokenCount, ti =>
            {
                int t = startValid + ti;
                int tOff = t * packedDim;
                for (int d = 0; d < hiddenDim; d++)
                {
                    int tdOff = tOff + d * numLayers;
                    for (int l = 0; l < numLayers; l++)
                        normed[tdOff + l] = (hiddenCopy[tdOff + l] - meanF[l]) * invRange[l];
                }
            });
        }

        // 2. Project valid tokens only: [numValid, inDim] * W[outDim, inDim]^T -> [seqLen, outDim]
        int outDim = _textProjIn.Rows;
        int inDim = _textProjIn.Cols;
        var projOut = new float[checked(seqLen * outDim)];
        int validCount = Math.Max(0, endValid - startValid);

        if (validCount > 0)
        {
            bool useGpu = _gpu != null && CanUseGpu();
            if (useGpu)
            {
                ProjectInputGpu(normed, projOut, startValid, validCount, inDim, outDim);
            }
            else if (IsMetalAccelerated)
            {
                ProjectInputMetal(normed, projOut, startValid, validCount, inDim, outDim);
            }
            else
            {
                ProjectInputCpu(normed, projOut, startValid, endValid, inDim, outDim);
            }
        }
        LastProjInMilliseconds = projSw.Elapsed.TotalMilliseconds;

        var connSw = Stopwatch.StartNew();
        float[] videoEmbeds = RunConnectorStream(_video, projOut, seqLen, attentionMask);
        float[] audioEmbeds = RunConnectorStream(_audio, projOut, seqLen, attentionMask);
        LastConnectorsMilliseconds = connSw.Elapsed.TotalMilliseconds;

        return (videoEmbeds, audioEmbeds);
    }

    private bool CanUseGpu()
    {
        if (_gpu == null) return false;
        try
        {
            var headroom = _gpu.QueryVramHeadroom();
            return headroom.SafeAvailableBytes >= (ulong)MinGpuVramHeadroomBytes;
        }
        catch
        {
            return false;
        }
    }

    private void TrackPeak(ulong bytes)
    {
        if (bytes > PeakVramBytes) PeakVramBytes = bytes;
    }

    private static void PinAndRunWeight(WeightTensor w, Action<IntPtr> action)
    {
        if (w.MmapPtr != null)
        {
            action((IntPtr)w.MmapPtr);
            return;
        }
        if (w.OwnedBf16 != null)
        {
            fixed (ushort* p = w.OwnedBf16)
                action((IntPtr)p);
            return;
        }
        fixed (float* p = w.OwnedF32)
            action((IntPtr)p);
    }

    private void ProjectInputCpu(float[] normed, float[] projOut, int startValid, int endValid, int inDim, int outDim)
    {
        PinAndRunWeight(_textProjIn, wIntPtr =>
        {
            byte* wPtr = (byte*)wIntPtr;
            bool isBf16 = _textProjIn.IsBf16;
            fixed (float* normPtr = normed)
            fixed (float* outPtr = projOut)
            {
                float* pNorm = normPtr;
                float* pOut = outPtr;
                Parallel.For(0, outDim, r =>
                {
                    if (isBf16)
                    {
                        ushort* wr = (ushort*)wPtr + (long)r * inDim;
                        for (int t = startValid; t < endValid; t++)
                        {
                            float* xt = pNorm + (long)t * inDim;
                            float sum = 0f;
                            for (int c = 0; c < inDim; c++)
                                sum += xt[c] * BitConverter.UInt32BitsToSingle((uint)wr[c] << 16);
                            pOut[(long)t * outDim + r] = sum;
                        }
                    }
                    else
                    {
                        float* wr = (float*)wPtr + (long)r * inDim;
                        for (int t = startValid; t < endValid; t++)
                        {
                            float* xt = pNorm + (long)t * inDim;
                            float sum = 0f;
                            for (int c = 0; c < inDim; c++)
                                sum += xt[c] * wr[c];
                            pOut[(long)t * outDim + r] = sum;
                        }
                    }
                });
            }
        });
    }

    private void ProjectInputGpu(float[] normed, float[] projOut, int startValid, int validCount, int inDim, int outDim)
    {
        MediaGpuRuntime gpu = _gpu!;
        int elemBytes = _textProjIn.ElemBytes;
        GgufType wType = _textProjIn.GgufDtype;
        long rowBytes = (long)inDim * elemBytes;
        int chunkRows = Math.Clamp((int)(MaxProjWeightChunkBytes / Math.Max(1L, rowBytes)), 1, outDim);
        bool useDoubleBuffer = chunkRows < outDim;

        nuint xBytes = checked((nuint)((long)validCount * inDim * sizeof(float)));
        nuint wChunkBytes = checked((nuint)((long)chunkRows * rowBytes));
        nuint yChunkBytes = checked((nuint)((long)validCount * chunkRows * sizeof(float)));

        IntPtr dX = IntPtr.Zero;
        IntPtr dW0 = IntPtr.Zero, dW1 = IntPtr.Zero;
        IntPtr dY = IntPtr.Zero;
        IntPtr copyStream = IntPtr.Zero, computeStream = IntPtr.Zero;
        IntPtr ready0 = IntPtr.Zero, ready1 = IntPtr.Zero;
        IntPtr done0 = IntPtr.Zero, done1 = IntPtr.Zero;
        var hostY = new float[checked(validCount * chunkRows)];

        try
        {
            dX = gpu.AllocateDevice(xBytes);
            dW0 = gpu.AllocateDevice(wChunkBytes);
            if (useDoubleBuffer) dW1 = gpu.AllocateDevice(wChunkBytes);
            dY = gpu.AllocateDevice(yChunkBytes);

            ulong totalBytes = (ulong)xBytes + (ulong)wChunkBytes + (useDoubleBuffer ? (ulong)wChunkBytes : 0UL) + (ulong)yChunkBytes;
            TrackPeak(totalBytes);

            bool hasAsync = false;
            if (useDoubleBuffer &&
                gpu.Driver.StreamCreate(out copyStream, 1) == 0 &&
                gpu.Driver.StreamCreate(out computeStream, 1) == 0 &&
                gpu.Driver.EventCreate(out ready0, 0x02) == 0 &&
                gpu.Driver.EventCreate(out ready1, 0x02) == 0 &&
                gpu.Driver.EventCreate(out done0, 0x02) == 0 &&
                gpu.Driver.EventCreate(out done1, 0x02) == 0)
            {
                hasAsync = true;
            }

            PinAndRunWeight(_textProjIn, wIntPtr =>
            {
                byte* wBase = (byte*)wIntPtr;
                fixed (float* pNorm = normed)
                fixed (float* pHostY = hostY)
                {
                    float* pXValid = pNorm + (long)startValid * inDim;
                    if (hasAsync)
                    {
                        gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dX, (IntPtr)pXValid, xBytes, computeStream), "HtoD(conn proj X)");
                        int numChunks = (outDim + chunkRows - 1) / chunkRows;

                        // Prime slot 0
                        int rc0 = Math.Min(chunkRows, outDim);
                        nuint wb0 = (nuint)((long)rc0 * rowBytes);
                        gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dW0, (IntPtr)wBase, wb0, copyStream), "HtoD(conn proj W0)");
                        gpu.Driver.Check(gpu.Driver.EventRecord(ready0, copyStream), "EventRecord(ready0)");

                        for (int ci = 0; ci < numChunks; ci++)
                        {
                            int r0 = ci * chunkRows;
                            int rc = Math.Min(chunkRows, outDim - r0);
                            int slot = ci & 1;
                            IntPtr curDW = slot == 0 ? dW0 : dW1;
                            IntPtr curReady = slot == 0 ? ready0 : ready1;
                            IntPtr curDone = slot == 0 ? done0 : done1;

                            // Queue prefetch of next chunk on copyStream
                            if (ci + 1 < numChunks)
                            {
                                int nextR0 = (ci + 1) * chunkRows;
                                int nextRc = Math.Min(chunkRows, outDim - nextR0);
                                int nextSlot = (ci + 1) & 1;
                                IntPtr nextDW = nextSlot == 0 ? dW0 : dW1;
                                IntPtr nextReady = nextSlot == 0 ? ready0 : ready1;
                                IntPtr nextDone = nextSlot == 0 ? done0 : done1;
                                if (ci >= 1)
                                    gpu.Driver.Check(gpu.Driver.StreamWaitEvent(copyStream, nextDone, 0), "WaitEvent(nextDone)");
                                gpu.Driver.Check(
                                    gpu.Driver.MemcpyHtoDAsync(nextDW, (IntPtr)(wBase + (long)nextR0 * rowBytes), (nuint)((long)nextRc * rowBytes), copyStream),
                                    "HtoD(conn proj W next)");
                                gpu.Driver.Check(gpu.Driver.EventRecord(nextReady, copyStream), "EventRecord(nextReady)");
                            }

                            gpu.Driver.Check(gpu.Driver.StreamWaitEvent(computeStream, curReady, 0), "WaitEvent(curReady)");
                            gpu.LaunchMatMulBatch(wType, curDW, IntPtr.Zero, dX, dY, inDim, rc, validCount, stream: computeStream, allowMmaQ8: false, allowWmma: false);
                            gpu.Driver.Check(gpu.Driver.EventRecord(curDone, computeStream), "EventRecord(curDone)");

                            nuint yb = (nuint)((long)validCount * rc * sizeof(float));
                            gpu.Driver.Check(gpu.Driver.MemcpyDtoHAsync((IntPtr)pHostY, dY, yb, computeStream), "DtoH(conn proj Y)");
                            gpu.Driver.Check(gpu.Driver.StreamSynchronize(computeStream), "Sync(conn proj chunk)");

                            for (int t = 0; t < validCount; t++)
                                Array.Copy(hostY, t * rc, projOut, (startValid + t) * outDim + r0, rc);
                        }
                        gpu.Driver.Check(gpu.Driver.StreamSynchronize(copyStream), "Sync(conn proj copy)");
                    }
                    else
                    {
                        gpu.CopyToDevice(dX, (IntPtr)pXValid, xBytes);
                        for (int r0 = 0; r0 < outDim; r0 += chunkRows)
                        {
                            int rc = Math.Min(chunkRows, outDim - r0);
                            nuint wb = (nuint)((long)rc * rowBytes);
                            nuint yb = (nuint)((long)validCount * rc * sizeof(float));
                            gpu.CopyToDevice(dW0, (IntPtr)(wBase + (long)r0 * rowBytes), wb);
                            gpu.LaunchMatMulBatch(wType, dW0, IntPtr.Zero, dX, dY, inDim, rc, validCount, allowMmaQ8: false, allowWmma: false);
                            gpu.Driver.Synchronize();
                            gpu.CopyToHost((IntPtr)pHostY, dY, yb);
                            for (int t = 0; t < validCount; t++)
                                Array.Copy(hostY, t * rc, projOut, (startValid + t) * outDim + r0, rc);
                        }
                    }
                }
            });
        }
        finally
        {
            if (copyStream != IntPtr.Zero)
            {
                try { gpu.Driver.StreamSynchronize(copyStream); } catch { /* best-effort unwind sync */ }
            }
            if (computeStream != IntPtr.Zero)
            {
                try { gpu.Driver.StreamSynchronize(computeStream); } catch { /* best-effort unwind sync */ }
            }
            if (ready0 != IntPtr.Zero) gpu.Driver.EventDestroy(ready0);
            if (ready1 != IntPtr.Zero) gpu.Driver.EventDestroy(ready1);
            if (done0 != IntPtr.Zero) gpu.Driver.EventDestroy(done0);
            if (done1 != IntPtr.Zero) gpu.Driver.EventDestroy(done1);
            if (copyStream != IntPtr.Zero) gpu.Driver.StreamDestroy(copyStream);
            if (computeStream != IntPtr.Zero) gpu.Driver.StreamDestroy(computeStream);
            gpu.FreeDevice(dX);
            gpu.FreeDevice(dW0);
            gpu.FreeDevice(dW1);
            gpu.FreeDevice(dY);
        }
    }

    private void ProjectInputMetal(float[] normed, float[] projOut, int startValid, int validCount, int inDim, int outDim)
    {
        MetalContext ctx = _metalCtx!;
        MetalInferenceKernels inf = _metalInf!;
        int elemBytes = _textProjIn.ElemBytes;
        GgufType wType = _textProjIn.GgufDtype;
        long rowBytes = (long)inDim * elemBytes;
        int chunkRows = Math.Clamp((int)(MaxProjWeightChunkBytes / Math.Max(1L, rowBytes)), 1, outDim);

        nuint xBytes = checked((nuint)((long)validCount * inDim * sizeof(float)));
        nuint wChunkBytes = checked((nuint)((long)chunkRows * rowBytes));
        nuint yChunkBytes = checked((nuint)((long)validCount * chunkRows * sizeof(float)));

        MetalBufferSlice sX = ctx.AllocateSlice(xBytes);
        MetalBufferSlice sW = ctx.AllocateSlice(wChunkBytes);
        MetalBufferSlice sY = ctx.AllocateSlice(yChunkBytes);
        TrackPeak((ulong)xBytes + (ulong)wChunkBytes + (ulong)yChunkBytes);

        try
        {
            normed.AsSpan(startValid * inDim, validCount * inDim).CopyTo(new Span<float>((void*)sX.ContentsPtr, validCount * inDim));

            PinAndRunWeight(_textProjIn, wIntPtr =>
            {
                byte* wBase = (byte*)wIntPtr;
                for (int r0 = 0; r0 < outDim; r0 += chunkRows)
                {
                    int rc = Math.Min(chunkRows, outDim - r0);
                    long copyBytes = (long)rc * rowBytes;
                    Buffer.MemoryCopy(wBase + (long)r0 * rowBytes, (void*)sW.ContentsPtr, copyBytes, copyBytes);

                    ctx.BeginBatch();
                    try
                    {
                        inf.LinearGemm(wType, sW, sX, ctx.DummySlice, sY, (uint)validCount, (uint)rc, (uint)inDim, hasBias: false, accumulate: false, scale: 1.0f, useFp16TensorCore: true);
                        ctx.EndBatchAndWait();
                    }
                    catch { ctx.CancelBatch(); throw; }

                    var ySpan = new ReadOnlySpan<float>((void*)sY.ContentsPtr, validCount * rc);
                    for (int t = 0; t < validCount; t++)
                        ySpan.Slice(t * rc, rc).CopyTo(projOut.AsSpan((startValid + t) * outDim + r0, rc));
                }
            });
        }
        finally
        {
            ctx.FreeDevice(sX.ContentsPtr);
            ctx.FreeDevice(sW.ContentsPtr);
            ctx.FreeDevice(sY.ContentsPtr);
        }
    }

    private float[] RunConnectorStream(ConnectorStream stream, ReadOnlySpan<float> projOut, int seqLen, ReadOnlySpan<int> attentionMask)
    {
        int dim = stream.Dim;
        var x = new float[checked(seqLen * dim)];

        // Front-align valid tokens, fill tail with repeated learnable_registers (exact _replace_padded_with_learnable_registers)
        int writeIdx = 0;
        for (int t = 0; t < seqLen; t++)
        {
            if (attentionMask[t] != 0)
            {
                projOut.Slice(t * dim, dim).CopyTo(x.AsSpan(writeIdx * dim, dim));
                writeIdx++;
            }
        }
        int numRegs = stream.NumRegisters;
        for (int t = writeIdx; t < seqLen; t++)
        {
            int regIdx = t % numRegs;
            Array.Copy(stream.LearnableRegisters, regIdx * dim, x, t * dim, dim);
        }

        // Exact 1D split RoPE over innerDim with base_seq_len=4096
        var (cos, sin) = Ltx2RoPE.BuildExactConnector1D(
            seqLen, stream.NumHeads, stream.HeadDim,
            baseSeqLen: 4096, theta: _cfg.RopeTheta, doublePrecision: _cfg.RopeDoublePrecision);

        if (_gpu != null && CanUseGpu())
            return RunConnectorStreamGpu(stream, x, cos, sin, seqLen);

        if (IsMetalAccelerated && stream.HeadDim <= 128)
            return RunConnectorStreamMetal(stream, x, cos, sin, seqLen);

        return RunConnectorStreamCpu(stream, x, cos, sin, seqLen);
    }

    private float[] RunConnectorStreamCpu(ConnectorStream stream, float[] x, float[] cos, float[] sin, int seqLen)
    {
        int dim = stream.Dim;
        var normBuf = new float[x.Length];
        var q = new float[x.Length];
        var k = new float[x.Length];
        var v = new float[x.Length];
        var attn = new float[x.Length];
        var outBuf = new float[x.Length];
        var ffn = new float[checked(seqLen * stream.FfnDim)];
        float scale = 1f / MathF.Sqrt(stream.HeadDim);

        foreach (ConnectorBlock blk in stream.Blocks)
        {
            RmsNormNoAffine(x, normBuf, seqLen, dim, 1e-6f);
            LinearCpu(normBuf, blk.Q_W, blk.Q_B, q, dim, dim, seqLen);
            LinearCpu(normBuf, blk.K_W, blk.K_B, k, dim, dim, seqLen);
            LinearCpu(normBuf, blk.V_W, blk.V_B, v, dim, dim, seqLen);
            RmsNormAffine(q, blk.NormQ, q, seqLen, dim, 1e-6f);
            RmsNormAffine(k, blk.NormK, k, seqLen, dim, 1e-6f);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(q, cos, sin, seqLen, stream.NumHeads, stream.HeadDim);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(k, cos, sin, seqLen, stream.NumHeads, stream.HeadDim);
            AttentionBidirectional(q, k, v, attn, seqLen, stream.NumHeads, stream.HeadDim, scale);
            LinearCpu(attn, blk.O_W, blk.O_B, outBuf, dim, dim, seqLen);
            for (int i = 0; i < x.Length; i++) x[i] += outBuf[i];

            RmsNormNoAffine(x, normBuf, seqLen, dim, 1e-6f);
            LinearCpu(normBuf, blk.Ff0_W, blk.Ff0_B, ffn, dim, stream.FfnDim, seqLen);
            for (int i = 0; i < ffn.Length; i++)
            {
                float z = ffn[i];
                ffn[i] = 0.5f * z * (1f + MathF.Tanh(0.7978845608f * (z + 0.044715f * z * z * z)));
            }
            LinearCpu(ffn, blk.Ff2_W, blk.Ff2_B, outBuf, stream.FfnDim, dim, seqLen);
            for (int i = 0; i < x.Length; i++) x[i] += outBuf[i];
        }

        RmsNormNoAffine(x, normBuf, seqLen, dim, 1e-6f);
        return normBuf;
    }

    private float[] RunConnectorStreamGpu(ConnectorStream stream, float[] x, float[] cos, float[] sin, int seqLen)
    {
        MediaGpuRuntime gpu = _gpu!;
        int dim = stream.Dim;
        int ffnDim = stream.FfnDim;
        int heads = stream.NumHeads;
        int headDim = stream.HeadDim;
        float attnScale = 1f / MathF.Sqrt(headDim);

        long maxWBytes = 0;
        foreach (ConnectorBlock blk in stream.Blocks)
        {
            maxWBytes = Math.Max(maxWBytes, blk.Q_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.K_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.V_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.O_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.Ff0_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.Ff2_W.ByteLength);
        }

        nuint xBytes = checked((nuint)((long)x.Length * sizeof(float)));
        nuint ffnBytes = checked((nuint)((long)seqLen * ffnDim * sizeof(float)));
        nuint dimBytes = checked((nuint)((long)dim * sizeof(float)));
        nuint ffnDimBytes = checked((nuint)((long)ffnDim * sizeof(float)));
        nuint ropeBytes = checked((nuint)((long)cos.Length * sizeof(float)));
        nuint wCap = checked((nuint)maxWBytes);

        IntPtr dX = IntPtr.Zero, dNorm = IntPtr.Zero, dQ = IntPtr.Zero, dK = IntPtr.Zero, dV = IntPtr.Zero;
        IntPtr dAttn = IntPtr.Zero, dFfn = IntPtr.Zero, dOnes = IntPtr.Zero, dNormW = IntPtr.Zero;
        IntPtr dCos = IntPtr.Zero, dSin = IntPtr.Zero, dB = IntPtr.Zero, dW = IntPtr.Zero;

        try
        {
            dX = gpu.AllocateDevice(xBytes);
            dNorm = gpu.AllocateDevice(xBytes);
            dQ = gpu.AllocateDevice(xBytes);
            dK = gpu.AllocateDevice(xBytes);
            dV = gpu.AllocateDevice(xBytes);
            dAttn = gpu.AllocateDevice(xBytes);
            dFfn = gpu.AllocateDevice(ffnBytes);
            dOnes = gpu.AllocateDevice(dimBytes);
            dNormW = gpu.AllocateDevice(dimBytes);
            dCos = gpu.AllocateDevice(ropeBytes);
            dSin = gpu.AllocateDevice(ropeBytes);
            dB = gpu.AllocateDevice(ffnDimBytes);
            dW = gpu.AllocateDevice(wCap);

            ulong totalBytes = 6UL * xBytes + ffnBytes + 2UL * dimBytes + 2UL * ropeBytes + ffnDimBytes + wCap;
            TrackPeak(totalBytes);

            var ones = new float[dim];
            Array.Fill(ones, 1f);
            fixed (float* pX = x) fixed (float* pOnes = ones) fixed (float* pCos = cos) fixed (float* pSin = sin)
            {
                gpu.CopyToDevice(dX, (IntPtr)pX, xBytes);
                gpu.CopyToDevice(dOnes, (IntPtr)pOnes, dimBytes);
                gpu.CopyToDevice(dCos, (IntPtr)pCos, ropeBytes);
                gpu.CopyToDevice(dSin, (IntPtr)pSin, ropeBytes);
            }

            void LaunchRmsNorm(IntPtr src, IntPtr weight, IntPtr dst, float eps)
            {
                int s = dim; float e = eps;
                void** a = stackalloc void*[5] { &src, &weight, &dst, &s, &e };
                gpu.LaunchKernel(_fnRmsNorm, (uint)seqLen, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)a, "rms_norm_batch");
            }

            void UploadAndLinear(WeightTensor w, float[] bias, IntPtr dIn, IntPtr dOut, IntPtr dRes)
            {
                nuint wb = (nuint)w.ByteLength;
                nuint bb = (nuint)((long)bias.Length * sizeof(float));
                PinAndRunWeight(w, wp => gpu.CopyToDevice(dW, wp, wb));
                fixed (float* pb = bias) gpu.CopyToDevice(dB, (IntPtr)pb, bb);
                gpu.LaunchMatMulBatch(w.GgufDtype, dW, dB, dIn, dOut, w.Cols, w.Rows, seqLen, dResidual: dRes, allowMmaQ8: false, allowWmma: false);
            }

            void ApplyNormAndRope(IntPtr dQk, float[] normW)
            {
                IntPtr pNormW = dNormW, pCos = dCos, pSin = dSin;
                fixed (float* pw = normW) gpu.CopyToDevice(pNormW, (IntPtr)pw, dimBytes);
                if (_fnRmsNormRopeSplit != IntPtr.Zero)
                {
                    int tA = seqLen, hA = heads, hdA = headDim;
                    float eA = 1e-6f;
                    void** a = stackalloc void*[8] { &dQk, &pNormW, &pCos, &pSin, &tA, &hA, &hdA, &eA };
                    gpu.LaunchKernel(_fnRmsNormRopeSplit, (uint)seqLen, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)a, "rmsnorm_rope_split_headband_f32");
                    return;
                }
                LaunchRmsNorm(dQk, pNormW, dQk, 1e-6f);
                gpu.Driver.Synchronize();
                var tmp = new float[x.Length];
                fixed (float* pt = tmp) gpu.CopyToHost((IntPtr)pt, dQk, xBytes);
                Ltx2RoPE.ApplyHeadBandSplitRoPECpu(tmp, cos, sin, seqLen, heads, headDim);
                fixed (float* pt = tmp) gpu.CopyToDevice(dQk, (IntPtr)pt, xBytes);
            }

            void** attnArgs = stackalloc void*[8];
            void** gArgs = stackalloc void*[2];
            foreach (ConnectorBlock blk in stream.Blocks)
            {
                LaunchRmsNorm(dX, dOnes, dNorm, 1e-6f);
                UploadAndLinear(blk.Q_W, blk.Q_B, dNorm, dQ, IntPtr.Zero);
                UploadAndLinear(blk.K_W, blk.K_B, dNorm, dK, IntPtr.Zero);
                UploadAndLinear(blk.V_W, blk.V_B, dNorm, dV, IntPtr.Zero);

                ApplyNormAndRope(dQ, blk.NormQ);
                ApplyNormAndRope(dK, blk.NormK);

                int hA = heads, hdA = headDim, tA = seqLen;
                float scA = attnScale;
                attnArgs[0] = &dQ; attnArgs[1] = &dK; attnArgs[2] = &dV; attnArgs[3] = &dAttn;
                attnArgs[4] = &hA; attnArgs[5] = &hdA; attnArgs[6] = &tA; attnArgs[7] = &scA;
                if (_fnAttnBiFlash != IntPtr.Zero && headDim <= 128)
                    gpu.LaunchKernel(_fnAttnBiFlash, (uint)heads, (uint)((seqLen + 31) / 32), 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)attnArgs, "attention_bidirectional_flash_batch");
                else
                    gpu.LaunchKernel(_fnAttnBi, (uint)heads, (uint)seqLen, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)attnArgs, "attention_bidirectional_batch");

                // Fused O projection + residual add into dX
                UploadAndLinear(blk.O_W, blk.O_B, dAttn, IntPtr.Zero, dX);

                // FFN: RMSNorm -> Ff0 -> GELU -> Ff2 (fused residual into dX)
                LaunchRmsNorm(dX, dOnes, dNorm, 1e-6f);
                UploadAndLinear(blk.Ff0_W, blk.Ff0_B, dNorm, dFfn, IntPtr.Zero);

                int geluCnt = checked(seqLen * ffnDim);
                gArgs[0] = &dFfn; gArgs[1] = &geluCnt;
                gpu.LaunchKernel(_fnGelu, (uint)((geluCnt + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)gArgs, "flux_gelu_kernel");

                UploadAndLinear(blk.Ff2_W, blk.Ff2_B, dFfn, IntPtr.Zero, dX);
            }

            LaunchRmsNorm(dX, dOnes, dNorm, 1e-6f);
            gpu.Driver.Synchronize();

            var result = new float[x.Length];
            fixed (float* pr = result) gpu.CopyToHost((IntPtr)pr, dNorm, xBytes);
            return result;
        }
        finally
        {
            gpu.FreeDevice(dX); gpu.FreeDevice(dNorm);
            gpu.FreeDevice(dQ); gpu.FreeDevice(dK); gpu.FreeDevice(dV);
            gpu.FreeDevice(dAttn); gpu.FreeDevice(dFfn);
            gpu.FreeDevice(dOnes); gpu.FreeDevice(dNormW);
            gpu.FreeDevice(dCos); gpu.FreeDevice(dSin);
            gpu.FreeDevice(dB); gpu.FreeDevice(dW);
        }
    }

    private float[] RunConnectorStreamMetal(ConnectorStream stream, float[] x, float[] cos, float[] sin, int seqLen)
    {
        MetalContext ctx = _metalCtx!;
        MetalInferenceKernels inf = _metalInf!;
        Ltx2MetalKernels ltx = _metalLtx!;
        int dim = stream.Dim;
        int ffnDim = stream.FfnDim;
        int heads = stream.NumHeads;
        int headDim = stream.HeadDim;
        float attnScale = 1f / MathF.Sqrt(headDim);

        long maxWBytes = 0;
        foreach (ConnectorBlock blk in stream.Blocks)
        {
            maxWBytes = Math.Max(maxWBytes, blk.Q_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.K_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.V_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.O_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.Ff0_W.ByteLength);
            maxWBytes = Math.Max(maxWBytes, blk.Ff2_W.ByteLength);
        }

        nuint xBytes = checked((nuint)((long)x.Length * sizeof(float)));
        nuint ffnBytes = checked((nuint)((long)seqLen * ffnDim * sizeof(float)));
        nuint dimBytes = checked((nuint)((long)dim * sizeof(float)));
        nuint ffnDimBytes = checked((nuint)((long)ffnDim * sizeof(float)));
        nuint ropeBytes = checked((nuint)((long)cos.Length * sizeof(float)));
        nuint wCap = checked((nuint)maxWBytes);

        var sX = ctx.AllocateSlice(xBytes);
        var sNorm = ctx.AllocateSlice(xBytes);
        var sQ = ctx.AllocateSlice(xBytes);
        var sK = ctx.AllocateSlice(xBytes);
        var sV = ctx.AllocateSlice(xBytes);
        var sAttn = ctx.AllocateSlice(xBytes);
        var sOut = ctx.AllocateSlice(xBytes);
        var sFfn = ctx.AllocateSlice(ffnBytes);
        var sOnes = ctx.AllocateSlice(dimBytes);
        var sNormW = ctx.AllocateSlice(dimBytes);
        var sCos = ctx.AllocateSlice(ropeBytes);
        var sSin = ctx.AllocateSlice(ropeBytes);
        var sB = ctx.AllocateSlice(ffnDimBytes);
        var sW = ctx.AllocateSlice(wCap);

        TrackPeak(7UL * xBytes + ffnBytes + 2UL * dimBytes + 2UL * ropeBytes + ffnDimBytes + wCap);

        try
        {
            x.AsSpan().CopyTo(new Span<float>((void*)sX.ContentsPtr, x.Length));
            new Span<float>((void*)sOnes.ContentsPtr, dim).Fill(1f);
            cos.AsSpan().CopyTo(new Span<float>((void*)sCos.ContentsPtr, cos.Length));
            sin.AsSpan().CopyTo(new Span<float>((void*)sSin.ContentsPtr, sin.Length));

            void UploadAndLinear(WeightTensor w, float[] bias, MetalBufferSlice sIn, MetalBufferSlice sDst)
            {
                long wb = w.ByteLength;
                PinAndRunWeight(w, wp => Buffer.MemoryCopy((void*)wp, (void*)sW.ContentsPtr, wb, wb));
                bias.AsSpan().CopyTo(new Span<float>((void*)sB.ContentsPtr, bias.Length));
                ctx.BeginBatch();
                try
                {
                    inf.LinearGemm(w.GgufDtype, sW, sIn, sB, sDst, (uint)seqLen, (uint)w.Rows, (uint)w.Cols, hasBias: true, accumulate: false, scale: 1.0f, useFp16TensorCore: true);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }
            }

            foreach (ConnectorBlock blk in stream.Blocks)
            {
                ctx.BeginBatch();
                try
                {
                    inf.RmsNorm(sX, sOnes, sNorm, (uint)seqLen, (uint)dim, 1e-6f);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }

                UploadAndLinear(blk.Q_W, blk.Q_B, sNorm, sQ);
                UploadAndLinear(blk.K_W, blk.K_B, sNorm, sK);
                UploadAndLinear(blk.V_W, blk.V_B, sNorm, sV);

                blk.NormQ.AsSpan().CopyTo(new Span<float>((void*)sNormW.ContentsPtr, dim));
                ctx.BeginBatch();
                try
                {
                    ltx.RmsNormRopeSplitHeadBand(sQ, sNormW, sCos, sSin, seqLen, heads, headDim, 1e-6f);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }

                blk.NormK.AsSpan().CopyTo(new Span<float>((void*)sNormW.ContentsPtr, dim));
                ctx.BeginBatch();
                try
                {
                    ltx.RmsNormRopeSplitHeadBand(sK, sNormW, sCos, sSin, seqLen, heads, headDim, 1e-6f);
                    ltx.AttentionFlash(sQ, sK, sV, sAttn, heads, headDim, seqLen, seqLen, attnScale);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }

                UploadAndLinear(blk.O_W, blk.O_B, sAttn, sOut);
                ctx.BeginBatch();
                try
                {
                    ltx.VecAdd(sX, sOut, x.Length);
                    inf.RmsNorm(sX, sOnes, sNorm, (uint)seqLen, (uint)dim, 1e-6f);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }

                UploadAndLinear(blk.Ff0_W, blk.Ff0_B, sNorm, sFfn);
                ctx.BeginBatch();
                try
                {
                    ltx.Gelu(sFfn, seqLen * ffnDim);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }

                UploadAndLinear(blk.Ff2_W, blk.Ff2_B, sFfn, sOut);
                ctx.BeginBatch();
                try
                {
                    ltx.VecAdd(sX, sOut, x.Length);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }
            }

            ctx.BeginBatch();
            try
            {
                inf.RmsNorm(sX, sOnes, sNorm, (uint)seqLen, (uint)dim, 1e-6f);
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); throw; }

            var result = new float[x.Length];
            new ReadOnlySpan<float>((void*)sNorm.ContentsPtr, x.Length).CopyTo(result);
            return result;
        }
        finally
        {
            ctx.FreeDevice(sX.ContentsPtr); ctx.FreeDevice(sNorm.ContentsPtr);
            ctx.FreeDevice(sQ.ContentsPtr); ctx.FreeDevice(sK.ContentsPtr); ctx.FreeDevice(sV.ContentsPtr);
            ctx.FreeDevice(sAttn.ContentsPtr); ctx.FreeDevice(sOut.ContentsPtr);
            ctx.FreeDevice(sFfn.ContentsPtr); ctx.FreeDevice(sOnes.ContentsPtr); ctx.FreeDevice(sNormW.ContentsPtr);
            ctx.FreeDevice(sCos.ContentsPtr); ctx.FreeDevice(sSin.ContentsPtr);
            ctx.FreeDevice(sB.ContentsPtr); ctx.FreeDevice(sW.ContentsPtr);
        }
    }

    private static void RmsNormNoAffine(ReadOnlySpan<float> src, Span<float> dst, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int b = t * dim;
            double sumSq = 0;
            for (int i = 0; i < dim; i++) { float v = src[b + i]; sumSq += (double)v * v; }
            float inv = 1f / MathF.Sqrt((float)(sumSq / dim) + eps);
            for (int i = 0; i < dim; i++) dst[b + i] = src[b + i] * inv;
        }
    }

    private static void RmsNormAffine(ReadOnlySpan<float> src, ReadOnlySpan<float> w, Span<float> dst, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int b = t * dim;
            double sumSq = 0;
            for (int i = 0; i < dim; i++) { float v = src[b + i]; sumSq += (double)v * v; }
            float inv = 1f / MathF.Sqrt((float)(sumSq / dim) + eps);
            for (int i = 0; i < dim; i++) dst[b + i] = src[b + i] * inv * w[i];
        }
    }

    private static void LinearCpu(float[] x, WeightTensor w, float[] b, float[] y, int cols, int rows, int tokens)
    {
        PinAndRunWeight(w, wp =>
        {
            byte* wPtr = (byte*)wp;
            bool isBf16 = w.IsBf16;
            Parallel.For(0, tokens, t =>
            {
                int xOff = t * cols;
                int yOff = t * rows;
                for (int r = 0; r < rows; r++)
                {
                    float sum = b[r];
                    if (isBf16)
                    {
                        ushort* wr = (ushort*)wPtr + (long)r * cols;
                        for (int c = 0; c < cols; c++)
                            sum += BitConverter.UInt32BitsToSingle((uint)wr[c] << 16) * x[xOff + c];
                    }
                    else
                    {
                        float* wr = (float*)wPtr + (long)r * cols;
                        for (int c = 0; c < cols; c++)
                            sum += wr[c] * x[xOff + c];
                    }
                    y[yOff + r] = sum;
                }
            });
        });
    }

    private static void AttentionBidirectional(float[] q, float[] k, float[] v, float[] output, int seq, int heads, int headDim, float scale)
    {
        int dim = heads * headDim;
        Parallel.For(0, heads, h =>
        {
            var scores = new float[seq];
            for (int tq = 0; tq < seq; tq++)
            {
                int qBase = tq * dim + h * headDim;
                float maxS = float.NegativeInfinity;
                for (int tk = 0; tk < seq; tk++)
                {
                    int kBase = tk * dim + h * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qBase + d] * k[kBase + d];
                    float s = dot * scale;
                    scores[tk] = s;
                    if (s > maxS) maxS = s;
                }
                float sum = 0f;
                for (int tk = 0; tk < seq; tk++)
                {
                    float e = MathF.Exp(scores[tk] - maxS);
                    scores[tk] = e;
                    sum += e;
                }
                float inv = 1f / Math.Max(1e-12f, sum);
                for (int d = 0; d < headDim; d++) output[qBase + d] = 0f;
                for (int tk = 0; tk < seq; tk++)
                {
                    float w = scores[tk] * inv;
                    int vBase = tk * dim + h * headDim;
                    for (int d = 0; d < headDim; d++) output[qBase + d] += w * v[vBase + d];
                }
            }
        });
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _gpu?.Dispose();
        _gpu = null;
        _metalLtx?.Dispose();
        _metalLtx = null;
        _metalInf?.Dispose();
        _metalInf = null;
        _metalCtx?.Dispose();
        _metalCtx = null;
        if (_ownsStore)
            _store?.Dispose();
    }
}
