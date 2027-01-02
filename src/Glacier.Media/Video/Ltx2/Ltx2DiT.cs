namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;

/// <summary>
/// Byte offset and shape descriptor for a single tensor packed inside a contiguous LTX-2 block slab.
/// </summary>
public readonly record struct Ltx2SlabTensorSlice(int Offset, int ByteLength, int Rows, int Cols, bool IsQuantized);

/// <summary>
/// Fixed byte layout shared across all 48 packed dual-stream transformer blocks so
/// <see cref="AsyncBlockStreamer"/> can DMA-stream block <c>b+1</c> into a 2-slot VRAM ring
/// while block <c>b</c> executes on the GPU compute stream.
/// </summary>
public sealed class Ltx2BlockSlabLayout
{
    public const int WeightAlignmentBytes = 256;

    public int TotalBytes { get; }
    public Ltx2WeightPrecision Precision { get; }

    public Ltx2SlabTensorSlice VAttn1Q_W { get; }
    public Ltx2SlabTensorSlice VAttn1Q_B { get; }
    public Ltx2SlabTensorSlice VAttn1K_W { get; }
    public Ltx2SlabTensorSlice VAttn1K_B { get; }
    public Ltx2SlabTensorSlice VAttn1V_W { get; }
    public Ltx2SlabTensorSlice VAttn1V_B { get; }
    public Ltx2SlabTensorSlice VAttn1O_W { get; }
    public Ltx2SlabTensorSlice VAttn1O_B { get; }
    public Ltx2SlabTensorSlice VAttn1NormQ { get; }
    public Ltx2SlabTensorSlice VAttn1NormK { get; }

    public Ltx2SlabTensorSlice VAttn2Q_W { get; }
    public Ltx2SlabTensorSlice VAttn2Q_B { get; }
    public Ltx2SlabTensorSlice VAttn2K_W { get; }
    public Ltx2SlabTensorSlice VAttn2K_B { get; }
    public Ltx2SlabTensorSlice VAttn2V_W { get; }
    public Ltx2SlabTensorSlice VAttn2V_B { get; }
    public Ltx2SlabTensorSlice VAttn2O_W { get; }
    public Ltx2SlabTensorSlice VAttn2O_B { get; }
    public Ltx2SlabTensorSlice VAttn2NormQ { get; }
    public Ltx2SlabTensorSlice VAttn2NormK { get; }

    public Ltx2SlabTensorSlice AAttn1Q_W { get; }
    public Ltx2SlabTensorSlice AAttn1Q_B { get; }
    public Ltx2SlabTensorSlice AAttn1K_W { get; }
    public Ltx2SlabTensorSlice AAttn1K_B { get; }
    public Ltx2SlabTensorSlice AAttn1V_W { get; }
    public Ltx2SlabTensorSlice AAttn1V_B { get; }
    public Ltx2SlabTensorSlice AAttn1O_W { get; }
    public Ltx2SlabTensorSlice AAttn1O_B { get; }
    public Ltx2SlabTensorSlice AAttn1NormQ { get; }
    public Ltx2SlabTensorSlice AAttn1NormK { get; }

    public Ltx2SlabTensorSlice AAttn2Q_W { get; }
    public Ltx2SlabTensorSlice AAttn2Q_B { get; }
    public Ltx2SlabTensorSlice AAttn2K_W { get; }
    public Ltx2SlabTensorSlice AAttn2K_B { get; }
    public Ltx2SlabTensorSlice AAttn2V_W { get; }
    public Ltx2SlabTensorSlice AAttn2V_B { get; }
    public Ltx2SlabTensorSlice AAttn2O_W { get; }
    public Ltx2SlabTensorSlice AAttn2O_B { get; }
    public Ltx2SlabTensorSlice AAttn2NormQ { get; }
    public Ltx2SlabTensorSlice AAttn2NormK { get; }

    public Ltx2SlabTensorSlice A2VQ_W { get; }
    public Ltx2SlabTensorSlice A2VQ_B { get; }
    public Ltx2SlabTensorSlice A2VK_W { get; }
    public Ltx2SlabTensorSlice A2VK_B { get; }
    public Ltx2SlabTensorSlice A2VV_W { get; }
    public Ltx2SlabTensorSlice A2VV_B { get; }
    public Ltx2SlabTensorSlice A2VO_W { get; }
    public Ltx2SlabTensorSlice A2VO_B { get; }
    public Ltx2SlabTensorSlice A2VNormQ { get; }
    public Ltx2SlabTensorSlice A2VNormK { get; }

    public Ltx2SlabTensorSlice V2AQ_W { get; }
    public Ltx2SlabTensorSlice V2AQ_B { get; }
    public Ltx2SlabTensorSlice V2AK_W { get; }
    public Ltx2SlabTensorSlice V2AK_B { get; }
    public Ltx2SlabTensorSlice V2AV_W { get; }
    public Ltx2SlabTensorSlice V2AV_B { get; }
    public Ltx2SlabTensorSlice V2AO_W { get; }
    public Ltx2SlabTensorSlice V2AO_B { get; }
    public Ltx2SlabTensorSlice V2ANormQ { get; }
    public Ltx2SlabTensorSlice V2ANormK { get; }

    public Ltx2SlabTensorSlice VFf0_W { get; }
    public Ltx2SlabTensorSlice VFf0_B { get; }
    public Ltx2SlabTensorSlice VFf2_W { get; }
    public Ltx2SlabTensorSlice VFf2_B { get; }

    public Ltx2SlabTensorSlice AFf0_W { get; }
    public Ltx2SlabTensorSlice AFf0_B { get; }
    public Ltx2SlabTensorSlice AFf2_W { get; }
    public Ltx2SlabTensorSlice AFf2_B { get; }

    // AdaLN modulation tables matching Lightricks LTX-2.0 exact shapes
    public Ltx2SlabTensorSlice VScaleShift { get; }      // [6 * VDim]
    public Ltx2SlabTensorSlice AScaleShift { get; }      // [6 * ADim]
    public Ltx2SlabTensorSlice VA2VScaleShift { get; }   // [5 * VDim]: (a2v_s, a2v_sh, v2a_s, v2a_sh, a2v_gate)
    public Ltx2SlabTensorSlice AA2VScaleShift { get; }   // [5 * ADim]: (a2v_s, a2v_sh, v2a_s, v2a_sh, v2a_gate)

    public Ltx2BlockSlabLayout(Ltx2TransformerConfig cfg, Ltx2WeightPrecision precision)
    {
        ArgumentNullException.ThrowIfNull(cfg);
        Precision = precision;
        int v = cfg.VideoDim;
        int a = cfg.AudioDim;
        int vf = cfg.VideoFfnDim;
        int af = cfg.AudioFfnDim;
        int cursor = 0;

        Ltx2SlabTensorSlice AddW(int rows, int cols)
        {
            int bytes = checked((int)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, precision));
            int off = cursor;
            cursor = Align(cursor + bytes);
            return new Ltx2SlabTensorSlice(off, bytes, rows, cols, IsQuantized: true);
        }

        Ltx2SlabTensorSlice AddF32(int count)
        {
            int bytes = checked(count * sizeof(float));
            int off = cursor;
            cursor = Align(cursor + bytes);
            return new Ltx2SlabTensorSlice(off, bytes, 1, count, IsQuantized: false);
        }

        VAttn1Q_W = AddW(v, v); VAttn1Q_B = AddF32(v);
        VAttn1K_W = AddW(v, v); VAttn1K_B = AddF32(v);
        VAttn1V_W = AddW(v, v); VAttn1V_B = AddF32(v);
        VAttn1O_W = AddW(v, v); VAttn1O_B = AddF32(v);
        VAttn1NormQ = AddF32(v); VAttn1NormK = AddF32(v);

        VAttn2Q_W = AddW(v, v); VAttn2Q_B = AddF32(v);
        VAttn2K_W = AddW(v, cfg.CrossAttentionDim); VAttn2K_B = AddF32(v);
        VAttn2V_W = AddW(v, cfg.CrossAttentionDim); VAttn2V_B = AddF32(v);
        VAttn2O_W = AddW(v, v); VAttn2O_B = AddF32(v);
        VAttn2NormQ = AddF32(v); VAttn2NormK = AddF32(v);

        AAttn1Q_W = AddW(a, a); AAttn1Q_B = AddF32(a);
        AAttn1K_W = AddW(a, a); AAttn1K_B = AddF32(a);
        AAttn1V_W = AddW(a, a); AAttn1V_B = AddF32(a);
        AAttn1O_W = AddW(a, a); AAttn1O_B = AddF32(a);
        AAttn1NormQ = AddF32(a); AAttn1NormK = AddF32(a);

        AAttn2Q_W = AddW(a, a); AAttn2Q_B = AddF32(a);
        AAttn2K_W = AddW(a, cfg.AudioCrossAttentionDim); AAttn2K_B = AddF32(a);
        AAttn2V_W = AddW(a, cfg.AudioCrossAttentionDim); AAttn2V_B = AddF32(a);
        AAttn2O_W = AddW(a, a); AAttn2O_B = AddF32(a);
        AAttn2NormQ = AddF32(a); AAttn2NormK = AddF32(a);

        A2VQ_W = AddW(a, v); A2VQ_B = AddF32(a);
        A2VK_W = AddW(a, a); A2VK_B = AddF32(a);
        A2VV_W = AddW(a, a); A2VV_B = AddF32(a);
        A2VO_W = AddW(v, a); A2VO_B = AddF32(v);
        A2VNormQ = AddF32(a); A2VNormK = AddF32(a);

        V2AQ_W = AddW(a, a); V2AQ_B = AddF32(a);
        V2AK_W = AddW(a, v); V2AK_B = AddF32(a);
        V2AV_W = AddW(a, v); V2AV_B = AddF32(a);
        V2AO_W = AddW(a, a); V2AO_B = AddF32(a);
        V2ANormQ = AddF32(a); V2ANormK = AddF32(a);

        VFf0_W = AddW(vf, v); VFf0_B = AddF32(vf);
        VFf2_W = AddW(v, vf); VFf2_B = AddF32(v);
        AFf0_W = AddW(af, a); AFf0_B = AddF32(af);
        AFf2_W = AddW(a, af); AFf2_B = AddF32(a);

        VScaleShift = AddF32(6 * v);
        AScaleShift = AddF32(6 * a);
        VA2VScaleShift = AddF32(5 * v);
        AA2VScaleShift = AddF32(5 * a);

        TotalBytes = cursor;
    }

    private static int Align(int value) => (value + WeightAlignmentBytes - 1) & ~(WeightAlignmentBytes - 1);
}

/// <summary>
/// Sinusoidal timestep embedding + SiLU MLP matching Lightricks <c>LTX2AdaLayerNormSingle</c>.
/// </summary>
public sealed class Ltx2AdaLnSingle
{
    public const int TimeProjDim = 256;

    public int Dim { get; }
    public int OutDim { get; }
    public float[] EmbLinear1W { get; }
    public float[] EmbLinear1B { get; }
    public float[] EmbLinear2W { get; }
    public float[] EmbLinear2B { get; }
    public float[] OutLinearW { get; }
    public float[] OutLinearB { get; }

    public bool HasWeights { get; }

    public Ltx2AdaLnSingle(int dim, int outDim, float[] l1w, float[] l1b, float[] l2w, float[] l2b, float[] ow, float[] ob, bool hasWeights)
    {
        Dim = dim; OutDim = outDim;
        EmbLinear1W = l1w; EmbLinear1B = l1b;
        EmbLinear2W = l2w; EmbLinear2B = l2b;
        OutLinearW = ow; OutLinearB = ob;
        HasWeights = hasWeights;
    }

    public static Ltx2AdaLnSingle Empty(int dim, int outDim) => new(
        dim, outDim,
        new float[dim * TimeProjDim], new float[dim],
        new float[dim * dim], new float[dim],
        new float[outDim * dim], new float[outDim],
        hasWeights: false);

    public static Ltx2AdaLnSingle Load(ShardedSafetensorsStore store, string prefix, int dim, int outDim)
    {
        string k1w = $"{prefix}.emb.timestep_embedder.linear_1.weight";
        if (!store.Contains(k1w))
            return Empty(dim, outDim);

        return new Ltx2AdaLnSingle(
            dim, outDim,
            store.ReadAsFloat32Array(k1w),
            store.ReadAsFloat32Array($"{prefix}.emb.timestep_embedder.linear_1.bias"),
            store.ReadAsFloat32Array($"{prefix}.emb.timestep_embedder.linear_2.weight"),
            store.ReadAsFloat32Array($"{prefix}.emb.timestep_embedder.linear_2.bias"),
            store.ReadAsFloat32Array($"{prefix}.linear.weight"),
            store.ReadAsFloat32Array($"{prefix}.linear.bias"),
            hasWeights: true);
    }

    /// <summary>
    /// Computes <c>(temb[OutDim], embeddedTimestep[Dim])</c> for a scalar scaled timestep.
    /// </summary>
    public (float[] Temb, float[] EmbeddedTimestep) Forward(float scaledTimestep)
    {
        if (!HasWeights)
            return (new float[OutDim], new float[Dim]);

        var sinEmb = new float[TimeProjDim];
        int half = TimeProjDim / 2;
        double logMax = Math.Log(10000.0);
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Exp(-logMax * i / half);
            double arg = scaledTimestep * freq;
            sinEmb[i] = (float)Math.Cos(arg);
            sinEmb[half + i] = (float)Math.Sin(arg);
        }

        var h1 = new float[Dim];
        MatVec(EmbLinear1W, EmbLinear1B, sinEmb, h1, TimeProjDim, Dim);
        SiluInPlace(h1);

        var embedded = new float[Dim];
        MatVec(EmbLinear2W, EmbLinear2B, h1, embedded, Dim, Dim);

        var hAct = new float[Dim];
        for (int i = 0; i < Dim; i++)
            hAct[i] = Silu(embedded[i]);

        var temb = new float[OutDim];
        MatVec(OutLinearW, OutLinearB, hAct, temb, Dim, OutDim);
        return (temb, embedded);
    }

    private static float Silu(float x) => x / (1f + MathF.Exp(-x));
    private static void SiluInPlace(Span<float> x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = Silu(x[i]);
    }

    private static unsafe void MatVec(float[] w, float[] b, float[] x, float[] y, int cols, int rows)
    {
        long totalWork = (long)rows * cols;
        if (totalWork < 65_536)
        {
            for (int r = 0; r < rows; r++)
            {
                int off = r * cols;
                float sum = b[r];
                for (int c = 0; c < cols; c++)
                    sum += w[off + c] * x[c];
                y[r] = sum;
            }
            return;
        }

        int vecWidth = Vector<float>.Count;
        int simdEnd = cols - (cols % vecWidth);
        fixed (float* pW = w) fixed (float* pB = b) fixed (float* pX = x) fixed (float* pY = y)
        {
            nint wAddr = (nint)pW, bAddr = (nint)pB, xAddr = (nint)pX, yAddr = (nint)pY;
            int chunk = Math.Max(64, rows / Math.Max(1, Environment.ProcessorCount * 2));
            Parallel.For(0, (rows + chunk - 1) / chunk, chunkIdx =>
            {
                float* wp = (float*)wAddr, bp = (float*)bAddr, xp = (float*)xAddr, yp = (float*)yAddr;
                int rStart = chunkIdx * chunk;
                int rEnd = Math.Min(rows, rStart + chunk);
                for (int r = rStart; r < rEnd; r++)
                {
                    float* rowPtr = wp + (long)r * cols;
                    var acc = Vector<float>.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecWidth)
                        acc += Vector.Load(rowPtr + c) * Vector.Load(xp + c);
                    float sum = bp[r] + Vector.Sum(acc);
                    for (; c < cols; c++)
                        sum += rowPtr[c] * xp[c];
                    yp[r] = sum;
                }
            });
        }
    }
}

/// <summary>
/// Pure .NET 10 dual-stream joint Audio+Video Diffusion Transformer matching Lightricks <c>LTX-2</c>.
/// Implements exact <see cref="Ltx2AdaLnSingle"/> timestep conditioning, 2-layer GELU caption projections,
/// <c>[5, dim]</c> cross-modal scale/shift/gate modulation, in-VRAM <c>rope_split_in_vram</c>,
/// <c>diffusion_model.*</c> distilled LoRA fusion, and zero-copy <see cref="Ltx2SlabCacheFile"/> mmap
/// streaming through <see cref="AsyncBlockStreamer"/> (2-slot ping-pong VRAM ring).
/// </summary>
public sealed unsafe partial class Ltx2DiT : IDisposable
{
    public Ltx2TransformerConfig Config { get; }
    public Ltx2WeightPrecision WeightPrecision { get; }
    public Ltx2BlockSlabLayout BlockLayout { get; }
    public int BlockSlabBytes => BlockLayout.TotalBytes;
    public long LoadMilliseconds { get; private set; }
    public double LastStepMilliseconds { get; private set; }
    public double LastStepAdaLnCpuMilliseconds { get; private set; }
    public double LastStepBlockExecMilliseconds { get; private set; }
    public double LastStepProjMilliseconds { get; private set; }
    public int DistilledLoraTensorsFused { get; private set; }

    private readonly byte[][]? _blockSlabs;
    private Ltx2SlabCacheFile? _slabCache;
    private readonly bool _ownsSlabCache;

    // Input/output projections & 2-layer GELU caption projections
    private readonly float[] _videoProjInW, _videoProjInB;
    private readonly float[] _videoProjOutW, _videoProjOutB;
    private readonly float[] _videoCaption1W, _videoCaption1B;
    private readonly float[] _videoCaption2W, _videoCaption2B;

    private readonly float[] _audioProjInW, _audioProjInB;
    private readonly float[] _audioProjOutW, _audioProjOutB;
    private readonly float[] _audioCaption1W, _audioCaption1B;
    private readonly float[] _audioCaption2W, _audioCaption2B;

    private readonly float[] _videoFinalScaleShift; // [2 * VDim]
    private readonly float[] _audioFinalScaleShift; // [2 * ADim]

    // Sinusoidal AdaLN-single timestep embedders
    private readonly Ltx2AdaLnSingle _videoTimeEmbed;
    private readonly Ltx2AdaLnSingle _audioTimeEmbed;
    private readonly Ltx2AdaLnSingle _videoCaScaleShift;
    private readonly Ltx2AdaLnSingle _videoCaGate;
    private readonly Ltx2AdaLnSingle _audioCaScaleShift;
    private readonly Ltx2AdaLnSingle _audioCaGate;

    // Cached FP64 split RoPE tables
    private int _cachedVFrames = -1, _cachedVH = -1, _cachedVW = -1;
    private float[] _vRopeCos = [], _vRopeSin = [];
    private float[] _vCaRopeCos = [], _vCaRopeSin = [];
    private int _cachedAFrames = -1;
    private float[] _aRopeCos = [], _aRopeSin = [];
    private bool _ropeUploadedToGpu;

    // 2-slot step-invariant projected caption cache (avoids thrashing between uncond/cond in 2-pass CFG!)
    private sealed record CaptionCacheSlot(float[] Src, int Tokens, float[] Out);
    private readonly CaptionCacheSlot?[] _vTxtCache = new CaptionCacheSlot?[2];
    private readonly CaptionCacheSlot?[] _aTxtCache = new CaptionCacheSlot?[2];
    private int _vTxtCacheWriteIdx;
    private int _aTxtCacheWriteIdx;

    // Dual-Stream First-Block Cache (FBCache) — strictly OFF by default on 8-step distilled schedules.
    private bool _fbEnabled;
    private float _fbThreshold = 0.05f;
    private int _fbMaxConsecutiveSkips = 2;
    private int _fbProtectedInitialSteps = 1;
    private int _fbProtectedFinalSteps = 2;
    private int _fbTotalSteps;
    private int _fbStepIndex;
    private int _fbConsecutiveSkips;
    private bool _fbHasCache;
    private float[]? _fbRefRv0, _fbRefRa0, _fbDeltaV, _fbDeltaA;
    private float[]? _fbScratchVB0, _fbScratchAB0;
    private float[]? _fbCachedVTxtRef, _fbCachedATxtRef;
    private int _fbCachedVTokens, _fbCachedAFrames, _fbCachedNumVTxt, _fbCachedNumATxt;

    public bool IsFirstBlockCacheEnabled => _fbEnabled;
    public float FirstBlockCacheThreshold => _fbThreshold;
    public int FirstBlockCacheHits { get; private set; }
    public int FirstBlockCacheEvaluations { get; private set; }
    public bool LastFirstBlockCacheHit { get; private set; }
    public float LastFirstBlockDrift { get; private set; }

    // Dual-vendor GPU state (CUDA + ROCm/HIP)
    private MediaGpuRuntime? _gpu;
    private AsyncBlockStreamer? _streamer;
    private IntPtr _fnAttnBidirectional;
    private IntPtr _fnAttnCross;
    private IntPtr _fnGelu;
    private IntPtr _fnRmsNorm;
    private IntPtr _fnAdaLn;
    private IntPtr _fnResidualGated;
    private IntPtr _fnVecAdd;
    private IntPtr _fnRopeSplit;
    private GpuWorkspace? _gpuWs;
    private bool _disposed;

    public bool IsGpuAccelerated => (_gpu != null && _streamer != null) || IsMetalAccelerated;
    public bool IsInVramSplitRopeActive => (_gpu != null && _streamer != null && _fnRopeSplit != IntPtr.Zero) || IsMetalAccelerated;
    public bool IsMmapBacked => _slabCache != null;
    public string ActiveBackend => _gpu != null && _streamer != null ? _gpu.ActiveBackend : (IsMetalAccelerated ? "Metal" : "Cpu");
    public string? GpuDeviceName => _gpu?.DeviceName ?? _metalCtx?.DeviceName;
    public ulong PeakStreamVramBytes => _streamer?.PeakResidentVramBytes ?? (IsMetalAccelerated ? (ulong)BlockLayout.TotalBytes : 0UL);
    public int ResidentBlockCount => _streamer?.ResidentBlockCount ?? 0;
    public int TotalBlockCount => Config.NumLayers;
    public ulong ResidentWeightVramBytes => _streamer?.ResidentWeightVramBytes ?? 0UL;
    public long BlocksServedFromVram => _streamer?.BlocksServedFromVram ?? 0L;
    public long BlocksStreamedOverPcie => _streamer?.BlocksStreamed ?? 0L;
    public int RegisteredHostRangeCount => _streamer?.RegisteredHostRangeCount ?? 0;

    private Ltx2DiT(
        Ltx2TransformerConfig config,
        Ltx2WeightPrecision precision,
        Ltx2BlockSlabLayout layout,
        byte[][]? blockSlabs,
        Ltx2SlabCacheFile? slabCache,
        bool ownsSlabCache,
        float[] videoProjInW, float[] videoProjInB,
        float[] videoProjOutW, float[] videoProjOutB,
        float[] videoCaption1W, float[] videoCaption1B,
        float[] videoCaption2W, float[] videoCaption2B,
        float[] audioProjInW, float[] audioProjInB,
        float[] audioProjOutW, float[] audioProjOutB,
        float[] audioCaption1W, float[] audioCaption1B,
        float[] audioCaption2W, float[] audioCaption2B,
        float[] videoFinalScaleShift,
        float[] audioFinalScaleShift,
        Ltx2AdaLnSingle videoTimeEmbed,
        Ltx2AdaLnSingle audioTimeEmbed,
        Ltx2AdaLnSingle videoCaScaleShift,
        Ltx2AdaLnSingle videoCaGate,
        Ltx2AdaLnSingle audioCaScaleShift,
        Ltx2AdaLnSingle audioCaGate,
        MediaDevicePreference devicePreference)
    {
        Config = config;
        WeightPrecision = precision;
        BlockLayout = layout;
        _blockSlabs = blockSlabs;
        _slabCache = slabCache;
        _ownsSlabCache = ownsSlabCache;
        _videoProjInW = videoProjInW; _videoProjInB = videoProjInB;
        _videoProjOutW = videoProjOutW; _videoProjOutB = videoProjOutB;
        _videoCaption1W = videoCaption1W; _videoCaption1B = videoCaption1B;
        _videoCaption2W = videoCaption2W; _videoCaption2B = videoCaption2B;
        _audioProjInW = audioProjInW; _audioProjInB = audioProjInB;
        _audioProjOutW = audioProjOutW; _audioProjOutB = audioProjOutB;
        _audioCaption1W = audioCaption1W; _audioCaption1B = audioCaption1B;
        _audioCaption2W = audioCaption2W; _audioCaption2B = audioCaption2B;
        _videoFinalScaleShift = videoFinalScaleShift;
        _audioFinalScaleShift = audioFinalScaleShift;
        _videoTimeEmbed = videoTimeEmbed;
        _audioTimeEmbed = audioTimeEmbed;
        _videoCaScaleShift = videoCaScaleShift;
        _videoCaGate = videoCaGate;
        _audioCaScaleShift = audioCaScaleShift;
        _audioCaGate = audioCaGate;

        TryInitGpu(devicePreference);

        // Optional env opt-in for Dual-Stream First-Block Cache (never active by default).
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_FBCACHE"), "1", StringComparison.Ordinal))
        {
            float envRdt = 0.05f;
            if (float.TryParse(Environment.GetEnvironmentVariable("GLACIER_LTX2_FBCACHE_RDT"), System.Globalization.CultureInfo.InvariantCulture, out float parsed) && parsed >= 0f)
                envRdt = parsed;
            ConfigureFirstBlockCache(enabled: true, threshold: envRdt);
        }
    }

    /// <summary>
    /// Configures Dual-Stream First-Block Cache (FBCache) explicitly and resets cached step state.
    /// Step 0 and the final <paramref name="protectedFinalSteps"/> steps are always protected when
    /// <paramref name="totalSteps"/> is provided.
    /// </summary>
    public void ConfigureFirstBlockCache(
        bool enabled,
        float threshold = 0.05f,
        int maxConsecutiveSkips = 2,
        int totalSteps = 0,
        int protectedInitialSteps = 1,
        int protectedFinalSteps = 2)
    {
        if (threshold < 0f || !float.IsFinite(threshold))
            throw new ArgumentOutOfRangeException(nameof(threshold), "Threshold must be finite and >= 0.");
        if (maxConsecutiveSkips < 0)
            throw new ArgumentOutOfRangeException(nameof(maxConsecutiveSkips));

        ResetFirstBlockCache();
        _fbEnabled = enabled;
        _fbThreshold = threshold;
        _fbMaxConsecutiveSkips = maxConsecutiveSkips;
        _fbTotalSteps = Math.Max(0, totalSteps);
        _fbProtectedInitialSteps = Math.Max(0, protectedInitialSteps);
        _fbProtectedFinalSteps = Math.Max(0, protectedFinalSteps);
    }

    /// <summary>
    /// Resets First-Block Cache for a new denoising schedule. When <paramref name="enableFirstBlockCache"/>
    /// is <see langword="null"/>, FBCache stays strictly OFF for schedules with fewer than 16 steps.
    /// </summary>
    public void BeginDenoisingSchedule(
        int totalSteps,
        bool? enableFirstBlockCache = null,
        float? threshold = null,
        int maxConsecutiveSkips = 2)
    {
        bool shouldEnable = enableFirstBlockCache ?? (totalSteps >= 16 && _fbEnabled);
        ConfigureFirstBlockCache(
            enabled: shouldEnable,
            threshold: threshold ?? _fbThreshold,
            maxConsecutiveSkips: maxConsecutiveSkips,
            totalSteps: totalSteps,
            protectedInitialSteps: 1,
            protectedFinalSteps: 2);
    }

    /// <summary>
    /// Clears all First-Block Cache residual snapshots and counters.
    /// </summary>
    public void ResetFirstBlockCache()
    {
        _fbHasCache = false;
        _fbStepIndex = 0;
        _fbConsecutiveSkips = 0;
        _fbCachedVTxtRef = null;
        _fbCachedATxtRef = null;
        _fbCachedVTokens = 0;
        _fbCachedAFrames = 0;
        _fbCachedNumVTxt = 0;
        _fbCachedNumATxt = 0;
        _fbRefRv0 = null;
        _fbRefRa0 = null;
        _fbDeltaV = null;
        _fbDeltaA = null;
        FirstBlockCacheHits = 0;
        FirstBlockCacheEvaluations = 0;
        LastFirstBlockCacheHit = false;
        LastFirstBlockDrift = 0f;
    }

    private void PrepareFirstBlockCacheForStep(int vTokens, int aFrames, float[] vTxt, int numVTxt, float[] aTxt, int numATxt)
    {
        if (!_fbEnabled) return;
        bool shapeOrPromptChanged =
            _fbCachedVTokens != vTokens ||
            _fbCachedAFrames != aFrames ||
            _fbCachedNumVTxt != numVTxt ||
            _fbCachedNumATxt != numATxt ||
            !ReferenceEquals(_fbCachedVTxtRef, vTxt) ||
            !ReferenceEquals(_fbCachedATxtRef, aTxt);

        if (shapeOrPromptChanged)
        {
            _fbHasCache = false;
            _fbConsecutiveSkips = 0;
            _fbStepIndex = 0;
            _fbCachedVTokens = vTokens;
            _fbCachedAFrames = aFrames;
            _fbCachedNumVTxt = numVTxt;
            _fbCachedNumATxt = numATxt;
            _fbCachedVTxtRef = vTxt;
            _fbCachedATxtRef = aTxt;
        }
    }

    private bool IsFirstBlockCacheStepProtected()
    {
        if (_fbStepIndex < _fbProtectedInitialSteps)
            return true;
        if (_fbTotalSteps > 0 && _fbStepIndex >= _fbTotalSteps - _fbProtectedFinalSteps)
            return true;
        return false;
    }

    private bool CanAttemptFirstBlockCacheSkip()
        => _fbEnabled && Config.NumLayers >= 2 && _fbHasCache && _fbConsecutiveSkips < _fbMaxConsecutiveSkips && !IsFirstBlockCacheStepProtected();

    private bool TryEvaluateFirstBlockCache(
        ReadOnlySpan<float> vXIn, ReadOnlySpan<float> vXB0,
        ReadOnlySpan<float> aXIn, ReadOnlySpan<float> aXB0)
    {
        if (!CanAttemptFirstBlockCacheSkip() || _fbRefRv0 == null || _fbRefRa0 == null)
        {
            LastFirstBlockCacheHit = false;
            return false;
        }

        float dv = ComputeRelativeL1ResidualDrift(vXIn, vXB0, _fbRefRv0);
        float da = ComputeRelativeL1ResidualDrift(aXIn, aXB0, _fbRefRa0);
        float drift = MathF.Max(dv, da);
        FirstBlockCacheEvaluations++;
        LastFirstBlockDrift = drift;

        if (drift <= _fbThreshold)
        {
            LastFirstBlockCacheHit = true;
            FirstBlockCacheHits++;
            _fbConsecutiveSkips++;
            return true;
        }

        LastFirstBlockCacheHit = false;
        return false;
    }

    private void ApplyCachedTailResidual(Span<float> vX, Span<float> aX)
    {
        AddInPlaceSimd(vX, _fbDeltaV!);
        AddInPlaceSimd(aX, _fbDeltaA!);
    }

    private void UpdateFirstBlockCache(
        ReadOnlySpan<float> vXIn, ReadOnlySpan<float> vXB0, ReadOnlySpan<float> vXOut,
        ReadOnlySpan<float> aXIn, ReadOnlySpan<float> aXB0, ReadOnlySpan<float> aXOut)
    {
        EnsureLen(ref _fbRefRv0, vXIn.Length);
        EnsureLen(ref _fbRefRa0, aXIn.Length);
        EnsureLen(ref _fbDeltaV, vXOut.Length);
        EnsureLen(ref _fbDeltaA, aXOut.Length);

        ComputeDiffSimd(vXB0, vXIn, _fbRefRv0);
        ComputeDiffSimd(aXB0, aXIn, _fbRefRa0);
        ComputeDiffSimd(vXOut, vXB0, _fbDeltaV);
        ComputeDiffSimd(aXOut, aXB0, _fbDeltaA);

        _fbHasCache = true;
        _fbConsecutiveSkips = 0;
    }

    private static void EnsureLen(ref float[]? buf, int len)
    {
        if (buf == null || buf.Length != len)
            buf = new float[len];
    }

    private static float ComputeRelativeL1ResidualDrift(ReadOnlySpan<float> xIn, ReadOnlySpan<float> xB0, ReadOnlySpan<float> refRes)
    {
        int len = refRes.Length;
        int vw = Vector<float>.Count;
        int simdEnd = len - (len % vw);
        var diffAcc = Vector<float>.Zero;
        var refAcc = Vector<float>.Zero;
        int i = 0;
        for (; i < simdEnd; i += vw)
        {
            var r = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(xB0), (nuint)i)
                  - Vector.LoadUnsafe(ref MemoryMarshal.GetReference(xIn), (nuint)i);
            var rr = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(refRes), (nuint)i);
            diffAcc += Vector.Abs(r - rr);
            refAcc += Vector.Abs(rr);
        }
        double diffSum = Vector.Sum(diffAcc);
        double refSum = Vector.Sum(refAcc);
        for (; i < len; i++)
        {
            float r = xB0[i] - xIn[i];
            float rr = refRes[i];
            diffSum += Math.Abs(r - rr);
            refSum += Math.Abs(rr);
        }
        return (float)(diffSum / (refSum + 1e-6));
    }

    private static void ComputeDiffSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        int len = dst.Length;
        int vw = Vector<float>.Count;
        int simdEnd = len - (len % vw);
        int i = 0;
        for (; i < simdEnd; i += vw)
        {
            var v = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(a), (nuint)i)
                  - Vector.LoadUnsafe(ref MemoryMarshal.GetReference(b), (nuint)i);
            v.CopyTo(dst.Slice(i, vw));
        }
        for (; i < len; i++)
            dst[i] = a[i] - b[i];
    }

    private static void AddInPlaceSimd(Span<float> dst, ReadOnlySpan<float> delta)
    {
        int len = dst.Length;
        int vw = Vector<float>.Count;
        int simdEnd = len - (len % vw);
        int i = 0;
        for (; i < simdEnd; i += vw)
        {
            var v = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(dst), (nuint)i)
                  + Vector.LoadUnsafe(ref MemoryMarshal.GetReference(delta), (nuint)i);
            v.CopyTo(dst.Slice(i, vw));
        }
        for (; i < len; i++)
            dst[i] += delta[i];
    }

    internal ReadOnlySpan<byte> GetPackedBlockSpan(int blockIndex)
    {
        if (_blockSlabs != null)
            return _blockSlabs[blockIndex];
        var (ptr, len) = _slabCache!.GetBlockPointer(blockIndex);
        return new ReadOnlySpan<byte>((void*)ptr, checked((int)len));
    }

    internal byte[] SerializeNonBlockParameters()
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        void WriteArr(float[] a)
        {
            bw.Write(a.Length);
            bw.Write(MemoryMarshal.AsBytes(a.AsSpan()));
        }
        void WriteAda(Ltx2AdaLnSingle ada)
        {
            bw.Write(ada.HasWeights);
            WriteArr(ada.EmbLinear1W); WriteArr(ada.EmbLinear1B);
            WriteArr(ada.EmbLinear2W); WriteArr(ada.EmbLinear2B);
            WriteArr(ada.OutLinearW); WriteArr(ada.OutLinearB);
        }

        WriteArr(_videoProjInW); WriteArr(_videoProjInB);
        WriteArr(_videoProjOutW); WriteArr(_videoProjOutB);
        WriteArr(_videoCaption1W); WriteArr(_videoCaption1B);
        WriteArr(_videoCaption2W); WriteArr(_videoCaption2B);
        WriteArr(_audioProjInW); WriteArr(_audioProjInB);
        WriteArr(_audioProjOutW); WriteArr(_audioProjOutB);
        WriteArr(_audioCaption1W); WriteArr(_audioCaption1B);
        WriteArr(_audioCaption2W); WriteArr(_audioCaption2B);
        WriteArr(_videoFinalScaleShift);
        WriteArr(_audioFinalScaleShift);
        WriteAda(_videoTimeEmbed);
        WriteAda(_audioTimeEmbed);
        WriteAda(_videoCaScaleShift);
        WriteAda(_videoCaGate);
        WriteAda(_audioCaScaleShift);
        WriteAda(_audioCaGate);
        return ms.ToArray();
    }

    /// <summary>
    /// Opens a pre-packed zero-copy <see cref="Ltx2SlabCacheFile"/> (<c>.ltx2q4</c>/<c>.ltx2q8</c>)
    /// in milliseconds with zero managed heap copies of the block weight slabs.
    /// </summary>
    public static Ltx2DiT LoadFromSlabCache(
        Ltx2TransformerConfig config,
        string cachePath,
        Ltx2WeightPrecision precision = Ltx2WeightPrecision.Q4_0,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        ArgumentNullException.ThrowIfNull(config);
        var sw = Stopwatch.StartNew();
        var cache = Ltx2SlabCacheFile.TryOpen(cachePath, config, precision)
            ?? throw new InvalidDataException($"Could not open valid LTX-2 slab cache '{cachePath}'.");
        try
        {
            var layout = new Ltx2BlockSlabLayout(config, precision);
            byte[] blob = cache.GetNonBlockBlob().ToArray();
            using var ms = new MemoryStream(blob, writable: false);
            using var br = new BinaryReader(ms);

            float[] ReadArr()
            {
                int count = br.ReadInt32();
                var arr = new float[count];
                byte[] bytes = br.ReadBytes(checked(count * sizeof(float)));
                MemoryMarshal.Cast<byte, float>(bytes).CopyTo(arr);
                return arr;
            }
            Ltx2AdaLnSingle ReadAda(int dim, int outDim)
            {
                bool hasW = br.ReadBoolean();
                return new Ltx2AdaLnSingle(dim, outDim, ReadArr(), ReadArr(), ReadArr(), ReadArr(), ReadArr(), ReadArr(), hasW);
            }

            var model = new Ltx2DiT(
                config, precision, layout, blockSlabs: null, slabCache: cache, ownsSlabCache: true,
                ReadArr(), ReadArr(), ReadArr(), ReadArr(),
                ReadArr(), ReadArr(), ReadArr(), ReadArr(),
                ReadArr(), ReadArr(), ReadArr(), ReadArr(),
                ReadArr(), ReadArr(), ReadArr(), ReadArr(),
                ReadArr(), ReadArr(),
                ReadAda(config.VideoDim, 6 * config.VideoDim),
                ReadAda(config.AudioDim, 6 * config.AudioDim),
                ReadAda(config.VideoDim, 4 * config.VideoDim),
                ReadAda(config.VideoDim, config.VideoDim),
                ReadAda(config.AudioDim, 4 * config.AudioDim),
                ReadAda(config.AudioDim, config.AudioDim),
                devicePreference)
            {
                LoadMilliseconds = sw.ElapsedMilliseconds,
                DistilledLoraTensorsFused = cache.Header.LoraFusedCount
            };
            return model;
        }
        catch
        {
            cache.Dispose();
            throw;
        }
    }

    public static Ltx2DiT CreateSyntheticForTest(
        Ltx2TransformerConfig config,
        int seed = 42,
        Ltx2WeightPrecision precision = Ltx2WeightPrecision.Bf16,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        ArgumentNullException.ThrowIfNull(config);
        var sw = Stopwatch.StartNew();
        var rng = new Random(seed);
        var layout = new Ltx2BlockSlabLayout(config, precision);

        float[] RandArr(int count, float scale)
        {
            var a = new float[count];
            for (int i = 0; i < count; i++)
                a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return a;
        }
        float[] Ones(int count) { var a = new float[count]; Array.Fill(a, 1.0f); return a; }
        float[] Zeros(int count) => new float[count];

        void PackW(byte[] slab, Ltx2SlabTensorSlice slice, float scale)
        {
            var w = RandArr(slice.Rows * slice.Cols, scale);
            Ltx2WeightQuantizer.QuantizeFloatToPrecision(w, slab.AsSpan(slice.Offset, slice.ByteLength), slice.Rows, slice.Cols, precision);
        }
        void PackF32(byte[] slab, Ltx2SlabTensorSlice slice, float[] data)
            => MemoryMarshal.AsBytes(data.AsSpan()).CopyTo(slab.AsSpan(slice.Offset, slice.ByteLength));

        var slabs = new byte[config.NumLayers][];
        for (int b = 0; b < config.NumLayers; b++)
        {
            var slab = new byte[layout.TotalBytes];
            float ws = 0.08f;

            PackW(slab, layout.VAttn1Q_W, ws); PackF32(slab, layout.VAttn1Q_B, Zeros(layout.VAttn1Q_B.Cols));
            PackW(slab, layout.VAttn1K_W, ws); PackF32(slab, layout.VAttn1K_B, Zeros(layout.VAttn1K_B.Cols));
            PackW(slab, layout.VAttn1V_W, ws); PackF32(slab, layout.VAttn1V_B, Zeros(layout.VAttn1V_B.Cols));
            PackW(slab, layout.VAttn1O_W, ws); PackF32(slab, layout.VAttn1O_B, Zeros(layout.VAttn1O_B.Cols));
            PackF32(slab, layout.VAttn1NormQ, Ones(layout.VAttn1NormQ.Cols));
            PackF32(slab, layout.VAttn1NormK, Ones(layout.VAttn1NormK.Cols));

            PackW(slab, layout.VAttn2Q_W, ws); PackF32(slab, layout.VAttn2Q_B, Zeros(layout.VAttn2Q_B.Cols));
            PackW(slab, layout.VAttn2K_W, ws); PackF32(slab, layout.VAttn2K_B, Zeros(layout.VAttn2K_B.Cols));
            PackW(slab, layout.VAttn2V_W, ws); PackF32(slab, layout.VAttn2V_B, Zeros(layout.VAttn2V_B.Cols));
            PackW(slab, layout.VAttn2O_W, ws); PackF32(slab, layout.VAttn2O_B, Zeros(layout.VAttn2O_B.Cols));
            PackF32(slab, layout.VAttn2NormQ, Ones(layout.VAttn2NormQ.Cols));
            PackF32(slab, layout.VAttn2NormK, Ones(layout.VAttn2NormK.Cols));

            PackW(slab, layout.AAttn1Q_W, ws); PackF32(slab, layout.AAttn1Q_B, Zeros(layout.AAttn1Q_B.Cols));
            PackW(slab, layout.AAttn1K_W, ws); PackF32(slab, layout.AAttn1K_B, Zeros(layout.AAttn1K_B.Cols));
            PackW(slab, layout.AAttn1V_W, ws); PackF32(slab, layout.AAttn1V_B, Zeros(layout.AAttn1V_B.Cols));
            PackW(slab, layout.AAttn1O_W, ws); PackF32(slab, layout.AAttn1O_B, Zeros(layout.AAttn1O_B.Cols));
            PackF32(slab, layout.AAttn1NormQ, Ones(layout.AAttn1NormQ.Cols));
            PackF32(slab, layout.AAttn1NormK, Ones(layout.AAttn1NormK.Cols));

            PackW(slab, layout.AAttn2Q_W, ws); PackF32(slab, layout.AAttn2Q_B, Zeros(layout.AAttn2Q_B.Cols));
            PackW(slab, layout.AAttn2K_W, ws); PackF32(slab, layout.AAttn2K_B, Zeros(layout.AAttn2K_B.Cols));
            PackW(slab, layout.AAttn2V_W, ws); PackF32(slab, layout.AAttn2V_B, Zeros(layout.AAttn2V_B.Cols));
            PackW(slab, layout.AAttn2O_W, ws); PackF32(slab, layout.AAttn2O_B, Zeros(layout.AAttn2O_B.Cols));
            PackF32(slab, layout.AAttn2NormQ, Ones(layout.AAttn2NormQ.Cols));
            PackF32(slab, layout.AAttn2NormK, Ones(layout.AAttn2NormK.Cols));

            PackW(slab, layout.A2VQ_W, ws); PackF32(slab, layout.A2VQ_B, Zeros(layout.A2VQ_B.Cols));
            PackW(slab, layout.A2VK_W, ws); PackF32(slab, layout.A2VK_B, Zeros(layout.A2VK_B.Cols));
            PackW(slab, layout.A2VV_W, ws); PackF32(slab, layout.A2VV_B, Zeros(layout.A2VV_B.Cols));
            PackW(slab, layout.A2VO_W, ws); PackF32(slab, layout.A2VO_B, Zeros(layout.A2VO_B.Cols));
            PackF32(slab, layout.A2VNormQ, Ones(layout.A2VNormQ.Cols));
            PackF32(slab, layout.A2VNormK, Ones(layout.A2VNormK.Cols));

            PackW(slab, layout.V2AQ_W, ws); PackF32(slab, layout.V2AQ_B, Zeros(layout.V2AQ_B.Cols));
            PackW(slab, layout.V2AK_W, ws); PackF32(slab, layout.V2AK_B, Zeros(layout.V2AK_B.Cols));
            PackW(slab, layout.V2AV_W, ws); PackF32(slab, layout.V2AV_B, Zeros(layout.V2AV_B.Cols));
            PackW(slab, layout.V2AO_W, ws); PackF32(slab, layout.V2AO_B, Zeros(layout.V2AO_B.Cols));
            PackF32(slab, layout.V2ANormQ, Ones(layout.V2ANormQ.Cols));
            PackF32(slab, layout.V2ANormK, Ones(layout.V2ANormK.Cols));

            PackW(slab, layout.VFf0_W, ws * 0.5f); PackF32(slab, layout.VFf0_B, Zeros(layout.VFf0_B.Cols));
            PackW(slab, layout.VFf2_W, ws * 0.5f); PackF32(slab, layout.VFf2_B, Zeros(layout.VFf2_B.Cols));
            PackW(slab, layout.AFf0_W, ws * 0.5f); PackF32(slab, layout.AFf0_B, Zeros(layout.AFf0_B.Cols));
            PackW(slab, layout.AFf2_W, ws * 0.5f); PackF32(slab, layout.AFf2_B, Zeros(layout.AFf2_B.Cols));

            var vMod = RandArr(layout.VScaleShift.Cols, 0.05f);
            for (int i = 0; i < config.VideoDim; i++) { vMod[2 * config.VideoDim + i] = 0.5f; vMod[5 * config.VideoDim + i] = 0.5f; }
            PackF32(slab, layout.VScaleShift, vMod);

            var aMod = RandArr(layout.AScaleShift.Cols, 0.05f);
            for (int i = 0; i < config.AudioDim; i++) { aMod[2 * config.AudioDim + i] = 0.5f; aMod[5 * config.AudioDim + i] = 0.5f; }
            PackF32(slab, layout.AScaleShift, aMod);

            var va2v = RandArr(layout.VA2VScaleShift.Cols, 0.05f);
            for (int i = 0; i < config.VideoDim; i++) va2v[4 * config.VideoDim + i] = 0.5f;
            PackF32(slab, layout.VA2VScaleShift, va2v);

            var aa2v = RandArr(layout.AA2VScaleShift.Cols, 0.05f);
            for (int i = 0; i < config.AudioDim; i++) aa2v[4 * config.AudioDim + i] = 0.5f;
            PackF32(slab, layout.AA2VScaleShift, aa2v);

            slabs[b] = slab;
        }

        int vDim = config.VideoDim, aDim = config.AudioDim;
        var model = new Ltx2DiT(
            config, precision, layout, slabs, slabCache: null, ownsSlabCache: false,
            RandArr(vDim * config.InChannels, 0.1f), Zeros(vDim),
            RandArr(config.OutChannels * vDim, 0.1f), Zeros(config.OutChannels),
            RandArr(config.CrossAttentionDim * config.CaptionChannels, 0.05f), Zeros(config.CrossAttentionDim),
            RandArr(config.CrossAttentionDim * config.CrossAttentionDim, 0.05f), Zeros(config.CrossAttentionDim),
            RandArr(aDim * config.AudioInChannels, 0.1f), Zeros(aDim),
            RandArr(config.AudioOutChannels * aDim, 0.1f), Zeros(config.AudioOutChannels),
            RandArr(config.AudioCrossAttentionDim * config.CaptionChannels, 0.05f), Zeros(config.AudioCrossAttentionDim),
            RandArr(config.AudioCrossAttentionDim * config.AudioCrossAttentionDim, 0.05f), Zeros(config.AudioCrossAttentionDim),
            Zeros(2 * vDim), Zeros(2 * aDim),
            Ltx2AdaLnSingle.Empty(vDim, 6 * vDim),
            Ltx2AdaLnSingle.Empty(aDim, 6 * aDim),
            Ltx2AdaLnSingle.Empty(vDim, 4 * vDim),
            Ltx2AdaLnSingle.Empty(vDim, vDim),
            Ltx2AdaLnSingle.Empty(aDim, 4 * aDim),
            Ltx2AdaLnSingle.Empty(aDim, aDim),
            devicePreference)
        { LoadMilliseconds = sw.ElapsedMilliseconds };
        return model;
    }

    public static (byte[] Slab, int LoraFusedCount) PackBlockFromStore(
        Ltx2TransformerConfig config,
        Ltx2BlockSlabLayout layout,
        ShardedSafetensorsStore store,
        int blockIndex,
        ShardedSafetensorsStore? distilledLora = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(store);

        string p = $"transformer_blocks.{blockIndex}.";
        var slab = new byte[layout.TotalBytes];
        int fused = 0;

        void PackW(Ltx2SlabTensorSlice slice, string key)
        {
            if (!store.TryGetTensor(key, out SafetensorsTensorInfo info, out byte* ptr))
                throw new KeyNotFoundException($"Missing LTX-2 tensor '{key}' in store.");
            int count = checked(slice.Rows * slice.Cols);
            if (info.ElementCount != count)
                throw new InvalidDataException($"Tensor '{key}' has {info.ElementCount} elems, expected {count} ([{slice.Rows},{slice.Cols}]).");

            if (distilledLora == null && info.Dtype == "BF16")
            {
                if (layout.Precision == Ltx2WeightPrecision.Bf16)
                {
                    new ReadOnlySpan<byte>(ptr, slice.ByteLength).CopyTo(slab.AsSpan(slice.Offset, slice.ByteLength));
                    return;
                }
                var bf16Span = new ReadOnlySpan<ushort>(ptr, count);
                if (layout.Precision == Ltx2WeightPrecision.Q8_0)
                {
                    Ltx2WeightQuantizer.QuantizeBf16ToQ8_0(bf16Span, slab.AsSpan(slice.Offset, slice.ByteLength), slice.Rows, slice.Cols);
                    return;
                }
                if (layout.Precision == Ltx2WeightPrecision.Q4_0)
                {
                    Ltx2WeightQuantizer.QuantizeBf16ToQ4_0(bf16Span, slab.AsSpan(slice.Offset, slice.ByteLength), slice.Rows, slice.Cols);
                    return;
                }
                // Q4_K (and any other non-Q8_0/Q4_0 precision) must NOT write Q4_0 bytes into a Q4_K slab!
            }

            var f32 = new float[count];
            ShardedSafetensorsStore.DecodeToFloat32(ptr, info.Dtype, count, f32);
            if (Ltx2WeightQuantizer.TryFuseFromStore(distilledLora, key, f32, slice.Rows, slice.Cols))
                fused++;
            Ltx2WeightQuantizer.QuantizeFloatToPrecision(f32, slab.AsSpan(slice.Offset, slice.ByteLength), slice.Rows, slice.Cols, layout.Precision);
        }

        void PackF32(Ltx2SlabTensorSlice slice, string key)
        {
            if (!store.TryGetTensor(key, out SafetensorsTensorInfo info, out byte* ptr))
                return;
            int count = Math.Min(slice.Cols, checked((int)info.ElementCount));
            var dstSpan = MemoryMarshal.Cast<byte, float>(slab.AsSpan(slice.Offset, slice.ByteLength));
            ShardedSafetensorsStore.DecodeToFloat32(ptr, info.Dtype, count, dstSpan);
        }

        PackW(layout.VAttn1Q_W, p + "attn1.to_q.weight"); PackF32(layout.VAttn1Q_B, p + "attn1.to_q.bias");
        PackW(layout.VAttn1K_W, p + "attn1.to_k.weight"); PackF32(layout.VAttn1K_B, p + "attn1.to_k.bias");
        PackW(layout.VAttn1V_W, p + "attn1.to_v.weight"); PackF32(layout.VAttn1V_B, p + "attn1.to_v.bias");
        PackW(layout.VAttn1O_W, p + "attn1.to_out.0.weight"); PackF32(layout.VAttn1O_B, p + "attn1.to_out.0.bias");
        PackF32(layout.VAttn1NormQ, p + "attn1.norm_q.weight"); PackF32(layout.VAttn1NormK, p + "attn1.norm_k.weight");

        PackW(layout.VAttn2Q_W, p + "attn2.to_q.weight"); PackF32(layout.VAttn2Q_B, p + "attn2.to_q.bias");
        PackW(layout.VAttn2K_W, p + "attn2.to_k.weight"); PackF32(layout.VAttn2K_B, p + "attn2.to_k.bias");
        PackW(layout.VAttn2V_W, p + "attn2.to_v.weight"); PackF32(layout.VAttn2V_B, p + "attn2.to_v.bias");
        PackW(layout.VAttn2O_W, p + "attn2.to_out.0.weight"); PackF32(layout.VAttn2O_B, p + "attn2.to_out.0.bias");
        PackF32(layout.VAttn2NormQ, p + "attn2.norm_q.weight"); PackF32(layout.VAttn2NormK, p + "attn2.norm_k.weight");

        PackW(layout.AAttn1Q_W, p + "audio_attn1.to_q.weight"); PackF32(layout.AAttn1Q_B, p + "audio_attn1.to_q.bias");
        PackW(layout.AAttn1K_W, p + "audio_attn1.to_k.weight"); PackF32(layout.AAttn1K_B, p + "audio_attn1.to_k.bias");
        PackW(layout.AAttn1V_W, p + "audio_attn1.to_v.weight"); PackF32(layout.AAttn1V_B, p + "audio_attn1.to_v.bias");
        PackW(layout.AAttn1O_W, p + "audio_attn1.to_out.0.weight"); PackF32(layout.AAttn1O_B, p + "audio_attn1.to_out.0.bias");
        PackF32(layout.AAttn1NormQ, p + "audio_attn1.norm_q.weight"); PackF32(layout.AAttn1NormK, p + "audio_attn1.norm_k.weight");

        PackW(layout.AAttn2Q_W, p + "audio_attn2.to_q.weight"); PackF32(layout.AAttn2Q_B, p + "audio_attn2.to_q.bias");
        PackW(layout.AAttn2K_W, p + "audio_attn2.to_k.weight"); PackF32(layout.AAttn2K_B, p + "audio_attn2.to_k.bias");
        PackW(layout.AAttn2V_W, p + "audio_attn2.to_v.weight"); PackF32(layout.AAttn2V_B, p + "audio_attn2.to_v.bias");
        PackW(layout.AAttn2O_W, p + "audio_attn2.to_out.0.weight"); PackF32(layout.AAttn2O_B, p + "audio_attn2.to_out.0.bias");
        PackF32(layout.AAttn2NormQ, p + "audio_attn2.norm_q.weight"); PackF32(layout.AAttn2NormK, p + "audio_attn2.norm_k.weight");

        PackW(layout.A2VQ_W, p + "audio_to_video_attn.to_q.weight"); PackF32(layout.A2VQ_B, p + "audio_to_video_attn.to_q.bias");
        PackW(layout.A2VK_W, p + "audio_to_video_attn.to_k.weight"); PackF32(layout.A2VK_B, p + "audio_to_video_attn.to_k.bias");
        PackW(layout.A2VV_W, p + "audio_to_video_attn.to_v.weight"); PackF32(layout.A2VV_B, p + "audio_to_video_attn.to_v.bias");
        PackW(layout.A2VO_W, p + "audio_to_video_attn.to_out.0.weight"); PackF32(layout.A2VO_B, p + "audio_to_video_attn.to_out.0.bias");
        PackF32(layout.A2VNormQ, p + "audio_to_video_attn.norm_q.weight"); PackF32(layout.A2VNormK, p + "audio_to_video_attn.norm_k.weight");

        PackW(layout.V2AQ_W, p + "video_to_audio_attn.to_q.weight"); PackF32(layout.V2AQ_B, p + "video_to_audio_attn.to_q.bias");
        PackW(layout.V2AK_W, p + "video_to_audio_attn.to_k.weight"); PackF32(layout.V2AK_B, p + "video_to_audio_attn.to_k.bias");
        PackW(layout.V2AV_W, p + "video_to_audio_attn.to_v.weight"); PackF32(layout.V2AV_B, p + "video_to_audio_attn.to_v.bias");
        PackW(layout.V2AO_W, p + "video_to_audio_attn.to_out.0.weight"); PackF32(layout.V2AO_B, p + "video_to_audio_attn.to_out.0.bias");
        PackF32(layout.V2ANormQ, p + "video_to_audio_attn.norm_q.weight"); PackF32(layout.V2ANormK, p + "video_to_audio_attn.norm_k.weight");

        PackW(layout.VFf0_W, p + "ff.net.0.proj.weight"); PackF32(layout.VFf0_B, p + "ff.net.0.proj.bias");
        PackW(layout.VFf2_W, p + "ff.net.2.weight"); PackF32(layout.VFf2_B, p + "ff.net.2.bias");
        PackW(layout.AFf0_W, p + "audio_ff.net.0.proj.weight"); PackF32(layout.AFf0_B, p + "audio_ff.net.0.proj.bias");
        PackW(layout.AFf2_W, p + "audio_ff.net.2.weight"); PackF32(layout.AFf2_B, p + "audio_ff.net.2.bias");

        PackF32(layout.VScaleShift, p + "scale_shift_table");
        PackF32(layout.AScaleShift, p + "audio_scale_shift_table");
        PackF32(layout.VA2VScaleShift, p + "video_a2v_cross_attn_scale_shift_table");
        PackF32(layout.AA2VScaleShift, p + "audio_a2v_cross_attn_scale_shift_table");

        return (slab, fused);
    }

    public static Ltx2DiT LoadFromStore(
        Ltx2TransformerConfig config,
        ShardedSafetensorsStore store,
        Ltx2WeightPrecision precision = Ltx2WeightPrecision.Q4_0,
        ShardedSafetensorsStore? distilledLora = null,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(store);

        var sw = Stopwatch.StartNew();
        var layout = new Ltx2BlockSlabLayout(config, precision);
        var slabs = new byte[config.NumLayers][];
        int totalFused = 0;

        int maxDop = Math.Max(1, Math.Min(4, Environment.ProcessorCount));
        Parallel.For(0, config.NumLayers, new ParallelOptions { MaxDegreeOfParallelism = maxDop }, b =>
        {
            var (slab, fused) = PackBlockFromStore(config, layout, store, b, distilledLora);
            slabs[b] = slab;
            Interlocked.Add(ref totalFused, fused);
        });

        float[] LoadF32(string key, int fallbackCount)
            => store.Contains(key) ? store.ReadAsFloat32Array(key) : new float[fallbackCount];

        var model = new Ltx2DiT(
            config, precision, layout, slabs, slabCache: null, ownsSlabCache: false,
            LoadF32("proj_in.weight", config.VideoDim * config.InChannels),
            LoadF32("proj_in.bias", config.VideoDim),
            LoadF32("proj_out.weight", config.OutChannels * config.VideoDim),
            LoadF32("proj_out.bias", config.OutChannels),
            LoadF32("caption_projection.linear_1.weight", config.CrossAttentionDim * config.CaptionChannels),
            LoadF32("caption_projection.linear_1.bias", config.CrossAttentionDim),
            LoadF32("caption_projection.linear_2.weight", config.CrossAttentionDim * config.CrossAttentionDim),
            LoadF32("caption_projection.linear_2.bias", config.CrossAttentionDim),
            LoadF32("audio_proj_in.weight", config.AudioDim * config.AudioInChannels),
            LoadF32("audio_proj_in.bias", config.AudioDim),
            LoadF32("audio_proj_out.weight", config.AudioOutChannels * config.AudioDim),
            LoadF32("audio_proj_out.bias", config.AudioOutChannels),
            LoadF32("audio_caption_projection.linear_1.weight", config.AudioCrossAttentionDim * config.CaptionChannels),
            LoadF32("audio_caption_projection.linear_1.bias", config.AudioCrossAttentionDim),
            LoadF32("audio_caption_projection.linear_2.weight", config.AudioCrossAttentionDim * config.AudioCrossAttentionDim),
            LoadF32("audio_caption_projection.linear_2.bias", config.AudioCrossAttentionDim),
            LoadF32("scale_shift_table", 2 * config.VideoDim),
            LoadF32("audio_scale_shift_table", 2 * config.AudioDim),
            Ltx2AdaLnSingle.Load(store, "time_embed", config.VideoDim, 6 * config.VideoDim),
            Ltx2AdaLnSingle.Load(store, "audio_time_embed", config.AudioDim, 6 * config.AudioDim),
            Ltx2AdaLnSingle.Load(store, "av_cross_attn_video_scale_shift", config.VideoDim, 4 * config.VideoDim),
            Ltx2AdaLnSingle.Load(store, "av_cross_attn_video_a2v_gate", config.VideoDim, config.VideoDim),
            Ltx2AdaLnSingle.Load(store, "av_cross_attn_audio_scale_shift", config.AudioDim, 4 * config.AudioDim),
            Ltx2AdaLnSingle.Load(store, "av_cross_attn_audio_v2a_gate", config.AudioDim, config.AudioDim),
            devicePreference)
        {
            LoadMilliseconds = sw.ElapsedMilliseconds,
            DistilledLoraTensorsFused = totalFused
        };

        return model;
    }

    private Ltx2LoraWeights? _activeLora;
    private float _activeLoraStrength = 1.0f;
    private float[]? _loraScratch;

    /// <summary>Currently active runtime LoRA adapter (null when none is attached).</summary>
    public Ltx2LoraWeights? ActiveLora => _activeLora;

    /// <summary>Additive multiplier applied to <see cref="ActiveLora"/>.</summary>
    public float ActiveLoraStrength => _activeLoraStrength;

    /// <summary>
    /// Hot-swaps a runtime LoRA adapter directly on top of quantized base weights without re-quantizing.
    /// Passing <c>null</c> clears the active LoRA.
    /// </summary>
    public void SetLora(Ltx2LoraWeights? lora, float strength = 1.0f)
    {
        _activeLora = lora;
        _activeLoraStrength = strength;
    }

    /// <summary>Removes any currently attached runtime LoRA adapter.</summary>
    public void ClearLora() => SetLora(null, 1.0f);

    public void PredictVelocity(
        ReadOnlySpan<float> videoLatents, int vFrames, int vH, int vW,
        ReadOnlySpan<float> audioLatents, int aFrames,
        float timestep,
        ReadOnlySpan<float> videoPromptContext, int numVideoTxtTokens,
        ReadOnlySpan<float> audioPromptContext, int numAudioTxtTokens,
        Span<float> videoVelocityOut, Span<float> audioVelocityOut)
        => PredictVelocity(
            videoLatents, vFrames, vH, vW,
            audioLatents, aFrames,
            timestep,
            videoPromptContext, numVideoTxtTokens,
            audioPromptContext, numAudioTxtTokens,
            videoVelocityOut, audioVelocityOut,
            condPrefixFrames: 0, condSuffixFrames: 0,
            condAudioClean: false,
            skipA2vCrossAttn: false);

    /// <summary>
    /// Runs one dual-stream LTX-2 denoising step with optional official per-token <c>t = 0.0</c> conditioning
    /// on <paramref name="condPrefixFrames"/> leading and/or <paramref name="condSuffixFrames"/> trailing
    /// video latent frames (keeping those frames clean from Step 0 onward).
    /// </summary>
    public void PredictVelocity(
        ReadOnlySpan<float> videoLatents, int vFrames, int vH, int vW,
        ReadOnlySpan<float> audioLatents, int aFrames,
        float timestep,
        ReadOnlySpan<float> videoPromptContext, int numVideoTxtTokens,
        ReadOnlySpan<float> audioPromptContext, int numAudioTxtTokens,
        Span<float> videoVelocityOut, Span<float> audioVelocityOut,
        int condPrefixFrames, int condSuffixFrames)
        => PredictVelocity(
            videoLatents, vFrames, vH, vW,
            audioLatents, aFrames,
            timestep,
            videoPromptContext, numVideoTxtTokens,
            audioPromptContext, numAudioTxtTokens,
            videoVelocityOut, audioVelocityOut,
            condPrefixFrames, condSuffixFrames,
            condAudioClean: false,
            skipA2vCrossAttn: false);

    /// <summary>
    /// Runs one dual-stream LTX-2 denoising step with optional official per-token <c>t = 0.0</c> video
    /// keyframe conditioning and/or <c>t_audio = 0.0</c> Audio-to-Video (A2V) conditioning.
    /// </summary>
    public void PredictVelocity(
        ReadOnlySpan<float> videoLatents, int vFrames, int vH, int vW,
        ReadOnlySpan<float> audioLatents, int aFrames,
        float timestep,
        ReadOnlySpan<float> videoPromptContext, int numVideoTxtTokens,
        ReadOnlySpan<float> audioPromptContext, int numAudioTxtTokens,
        Span<float> videoVelocityOut, Span<float> audioVelocityOut,
        int condPrefixFrames, int condSuffixFrames,
        bool condAudioClean)
        => PredictVelocity(
            videoLatents, vFrames, vH, vW,
            audioLatents, aFrames,
            timestep,
            videoPromptContext, numVideoTxtTokens,
            audioPromptContext, numAudioTxtTokens,
            videoVelocityOut, audioVelocityOut,
            condPrefixFrames, condSuffixFrames,
            condAudioClean,
            skipA2vCrossAttn: false);

    /// <summary>
    /// Runs one dual-stream LTX-2 denoising step with optional official per-token <c>t = 0.0</c> video
    /// keyframe conditioning, <c>t_audio = 0.0</c> Audio-to-Video (A2V) conditioning, and/or
    /// <paramref name="skipA2vCrossAttn"/> (<c>SKIP_A2V_CROSS_ATTN</c>) for cross-modal A2V guidance.
    /// </summary>
    public void PredictVelocity(
        ReadOnlySpan<float> videoLatents, int vFrames, int vH, int vW,
        ReadOnlySpan<float> audioLatents, int aFrames,
        float timestep,
        ReadOnlySpan<float> videoPromptContext, int numVideoTxtTokens,
        ReadOnlySpan<float> audioPromptContext, int numAudioTxtTokens,
        Span<float> videoVelocityOut, Span<float> audioVelocityOut,
        int condPrefixFrames, int condSuffixFrames,
        bool condAudioClean,
        bool skipA2vCrossAttn)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var sw = Stopwatch.StartNew();

        int vTokens = checked(vFrames * vH * vW);
        int patchPerFrame = checked(vH * vW);
        int clampedPrefFrames = Math.Clamp(condPrefixFrames, 0, vFrames);
        int clampedSuffFrames = Math.Clamp(condSuffixFrames, 0, Math.Max(0, vFrames - clampedPrefFrames));
        int prefTok = checked(clampedPrefFrames * patchPerFrame);
        int suffTok = checked(clampedSuffFrames * patchPerFrame);
        bool hasCond = prefTok > 0 || suffTok > 0;
        int vDim = Config.VideoDim;
        int aDim = Config.AudioDim;

        EnsureRoPECached(vFrames, vH, vW, aFrames);

        var projSw = Stopwatch.StartNew();
        var vX = new float[checked(vTokens * vDim)];
        var aX = new float[checked(aFrames * aDim)];
        MatMulF32Cpu(_videoProjInW, _videoProjInB, videoLatents, vX, Config.InChannels, vDim, vTokens);
        MatMulF32Cpu(_audioProjInW, _audioProjInB, audioLatents, aX, Config.AudioInChannels, aDim, aFrames);
        double projMs = projSw.Elapsed.TotalMilliseconds;

        // Exact 2-layer GELU caption projections matching LTX2VideoTransformer3DModel (2-slot cache for 2-pass CFG!)
        float[] vTxt = [];
        if (numVideoTxtTokens > 0 && videoPromptContext.Length >= numVideoTxtTokens * Config.CaptionChannels)
        {
            int needed = numVideoTxtTokens * Config.CaptionChannels;
            ReadOnlySpan<float> srcSlice = videoPromptContext[..needed];
            ReadOnlySpan<byte> srcBytes = MemoryMarshal.AsBytes(srcSlice);
            CaptionCacheSlot? hit = null;
            for (int ci = 0; ci < _vTxtCache.Length; ci++)
            {
                var slot = _vTxtCache[ci];
                if (slot != null && slot.Tokens == numVideoTxtTokens &&
                    MemoryMarshal.AsBytes(slot.Src.AsSpan()).SequenceEqual(srcBytes))
                {
                    hit = slot;
                    break;
                }
            }
            if (hit != null)
            {
                vTxt = hit.Out;
            }
            else
            {
                vTxt = new float[numVideoTxtTokens * Config.CrossAttentionDim];
                var h = new float[numVideoTxtTokens * Config.CrossAttentionDim];
                MatMulF32Cpu(_videoCaption1W, _videoCaption1B, srcSlice, h, Config.CaptionChannels, Config.CrossAttentionDim, numVideoTxtTokens);
                GeluApproxInPlaceCpu(h);
                MatMulF32Cpu(_videoCaption2W, _videoCaption2B, h, vTxt, Config.CrossAttentionDim, Config.CrossAttentionDim, numVideoTxtTokens);
                _vTxtCache[_vTxtCacheWriteIdx] = new CaptionCacheSlot(srcSlice.ToArray(), numVideoTxtTokens, vTxt);
                _vTxtCacheWriteIdx ^= 1;
            }
        }

        float[] aTxt = [];
        if (numAudioTxtTokens > 0 && audioPromptContext.Length >= numAudioTxtTokens * Config.CaptionChannels)
        {
            int needed = numAudioTxtTokens * Config.CaptionChannels;
            ReadOnlySpan<float> srcSlice = audioPromptContext[..needed];
            ReadOnlySpan<byte> srcBytes = MemoryMarshal.AsBytes(srcSlice);
            CaptionCacheSlot? hit = null;
            for (int ci = 0; ci < _aTxtCache.Length; ci++)
            {
                var slot = _aTxtCache[ci];
                if (slot != null && slot.Tokens == numAudioTxtTokens &&
                    MemoryMarshal.AsBytes(slot.Src.AsSpan()).SequenceEqual(srcBytes))
                {
                    hit = slot;
                    break;
                }
            }
            if (hit != null)
            {
                aTxt = hit.Out;
            }
            else
            {
                aTxt = new float[numAudioTxtTokens * Config.AudioCrossAttentionDim];
                var h = new float[numAudioTxtTokens * Config.AudioCrossAttentionDim];
                MatMulF32Cpu(_audioCaption1W, _audioCaption1B, srcSlice, h, Config.CaptionChannels, Config.AudioCrossAttentionDim, numAudioTxtTokens);
                GeluApproxInPlaceCpu(h);
                MatMulF32Cpu(_audioCaption2W, _audioCaption2B, h, aTxt, Config.AudioCrossAttentionDim, Config.AudioCrossAttentionDim, numAudioTxtTokens);
                _aTxtCache[_aTxtCacheWriteIdx] = new CaptionCacheSlot(srcSlice.ToArray(), numAudioTxtTokens, aTxt);
                _aTxtCacheWriteIdx ^= 1;
            }
        }

        // Exact sinusoidal AdaLN-single timestep embeddings (+ t=0.0 clean slice when I2V/FLF2V or A2V active).
        // Per Lightricks MultiModalTransformerArgsPreprocessor._prepare_cross_attention_timestep:
        // cross-attention gates receive the OTHER modality's sigma so a2v_gate opens wide when audio is clean
        // (audioScaledT = 0.0) and v2a_gate stays closed while video is noisy (scaledT = video sigma * 1000).
        var adaSw = Stopwatch.StartNew();
        float scaledT = timestep * Config.TimestepScaleMultiplier;
        float audioScaledT = condAudioClean ? 0.0f : scaledT;
        var (vTemb, vEmbT) = _videoTimeEmbed.Forward(scaledT);
        var (aTemb, aEmbT) = _audioTimeEmbed.Forward(audioScaledT);
        var (vCaSs, _) = _videoCaScaleShift.Forward(scaledT);
        var (vCaGate, _) = _videoCaGate.Forward(audioScaledT);
        var (aCaSs, _) = _audioCaScaleShift.Forward(audioScaledT);
        var (aCaGate, _) = _audioCaGate.Forward(scaledT);

        float[]? vTembClean = null, vEmbTClean = null, vCaSsClean = null, vCaGateClean = null;
        if (hasCond)
        {
            (vTembClean, vEmbTClean) = _videoTimeEmbed.Forward(0.0f);
            (vCaSsClean, _) = _videoCaScaleShift.Forward(0.0f);
            (vCaGateClean, _) = _videoCaGate.Forward(audioScaledT);
        }
        LastStepAdaLnCpuMilliseconds = adaSw.Elapsed.TotalMilliseconds;

        if (!_videoTimeEmbed.HasWeights)
        {
            float fallbackBias = MathF.Sin(timestep * MathF.PI * 0.5f) * 0.1f;
            float audioFallbackBias = condAudioClean ? 0.0f : fallbackBias;
            for (int i = 0; i < vDim; i++) { vTemb[vDim + i] = fallbackBias; vTemb[4 * vDim + i] = fallbackBias; }
            for (int i = 0; i < aDim; i++) { aTemb[aDim + i] = audioFallbackBias; aTemb[4 * aDim + i] = audioFallbackBias; }
        }

        var blkSw = Stopwatch.StartNew();
        if (IsMetalAccelerated)
        {
            ExecuteBlocksMetal(vX, vTokens, aX, aFrames, vTxt, numVideoTxtTokens, aTxt, numAudioTxtTokens, vTemb, aTemb, vCaSs, vCaGate, aCaSs, aCaGate, prefTok, suffTok, vTembClean, vCaSsClean, vCaGateClean, skipA2vCrossAttn);
        }
        else if (IsGpuAccelerated)
        {
            ExecuteBlocksGpu(vX, vTokens, aX, aFrames, vTxt, numVideoTxtTokens, aTxt, numAudioTxtTokens, vTemb, aTemb, vCaSs, vCaGate, aCaSs, aCaGate, prefTok, suffTok, vTembClean, vCaSsClean, vCaGateClean, condAudioClean, skipA2vCrossAttn);
        }
        else
        {
            ExecuteBlocksCpu(vX, vTokens, aX, aFrames, vTxt, numVideoTxtTokens, aTxt, numAudioTxtTokens, vTemb, aTemb, vCaSs, vCaGate, aCaSs, aCaGate, prefTok, suffTok, vTembClean, vCaSsClean, vCaGateClean, condAudioClean, skipA2vCrossAttn);
        }
        LastStepBlockExecMilliseconds = blkSw.Elapsed.TotalMilliseconds;

        if (_fbEnabled && !hasCond && !condAudioClean && !skipA2vCrossAttn)
            _fbStepIndex++;

        projSw.Restart();
        if (hasCond && vEmbTClean != null)
        {
            int midTok = vTokens - prefTok - suffTok;
            if (prefTok > 0) ApplyFinalNormInPlace(vX.AsSpan(0, prefTok * vDim), prefTok, vDim, _videoFinalScaleShift, vEmbTClean);
            if (midTok > 0) ApplyFinalNormInPlace(vX.AsSpan(prefTok * vDim, midTok * vDim), midTok, vDim, _videoFinalScaleShift, vEmbT);
            if (suffTok > 0) ApplyFinalNormInPlace(vX.AsSpan((prefTok + midTok) * vDim, suffTok * vDim), suffTok, vDim, _videoFinalScaleShift, vEmbTClean);
        }
        else
        {
            ApplyFinalNormInPlace(vX, vTokens, vDim, _videoFinalScaleShift, vEmbT);
        }
        ApplyFinalNormInPlace(aX, aFrames, aDim, _audioFinalScaleShift, aEmbT);

        MatMulF32Cpu(_videoProjOutW, _videoProjOutB, vX, videoVelocityOut, vDim, Config.OutChannels, vTokens);
        MatMulF32Cpu(_audioProjOutW, _audioProjOutB, aX, audioVelocityOut, aDim, Config.AudioOutChannels, aFrames);
        LastStepProjMilliseconds = projMs + projSw.Elapsed.TotalMilliseconds;

        LastStepMilliseconds = sw.Elapsed.TotalMilliseconds;
    }

    private void EnsureRoPECached(int vFrames, int vH, int vW, int aFrames)
    {
        bool changed = false;
        if (vFrames != _cachedVFrames || vH != _cachedVH || vW != _cachedVW)
        {
            (_vRopeCos, _vRopeSin) = Ltx2RoPE.BuildExactVideo3D(
                vFrames, vH, vW,
                Config.NumAttentionHeads, Config.AttentionHeadDim,
                Config.RopeTheta, Config.PosEmbedMaxPos,
                Config.BaseHeight, Config.BaseWidth,
                Config.TemporalCompression, Config.SpatialCompression,
                Config.CausalOffset, fps: 24.0,
                Config.RopeDoublePrecision);
            (_vCaRopeCos, _vCaRopeSin) = Ltx2RoPE.BuildExactVideoCrossAttn1D(
                vFrames, vH, vW,
                Config.AudioNumAttentionHeads, Config.AudioAttentionHeadDim,
                Config.RopeTheta, Config.PosEmbedMaxPos,
                Config.TemporalCompression, Config.CausalOffset, fps: 24.0,
                Config.RopeDoublePrecision);
            _cachedVFrames = vFrames; _cachedVH = vH; _cachedVW = vW;
            changed = true;
        }
        if (aFrames != _cachedAFrames)
        {
            (_aRopeCos, _aRopeSin) = Ltx2RoPE.BuildExactAudio1D(
                aFrames,
                Config.AudioNumAttentionHeads, Config.AudioAttentionHeadDim,
                Config.RopeTheta, Config.AudioPosEmbedMaxPos,
                Config.AudioScaleFactor, Config.AudioHopLength, Config.AudioSamplingRate,
                Config.CausalOffset, Config.RopeDoublePrecision);
            _cachedAFrames = aFrames;
            changed = true;
        }
        if (changed)
        {
            _ropeUploadedToGpu = false;
            _metalRopeUploaded = false;
        }
    }

    private void ExecuteBlocksCpu(
        float[] vX, int vTokens,
        float[] aX, int aFrames,
        float[] vTxt, int numVTxt,
        float[] aTxt, int numATxt,
        float[] vTemb, float[] aTemb,
        float[] vCaSs, float[] vCaGate,
        float[] aCaSs, float[] aCaGate,
        int prefTok = 0, int suffTok = 0,
        float[]? vTembClean = null, float[]? vCaSsClean = null, float[]? vCaGateClean = null,
        bool condAudioClean = false,
        bool skipA2vCrossAttn = false)
    {
        bool hasCond = (prefTok > 0 || suffTok > 0) && vTembClean != null && vCaSsClean != null && vCaGateClean != null;
        int midTok = vTokens - prefTok - suffTok;
        int vDim = Config.VideoDim, aDim = Config.AudioDim;
        int vHeads = Config.NumAttentionHeads, vHeadDim = Config.AttentionHeadDim;
        int aHeads = Config.AudioNumAttentionHeads, aHeadDim = Config.AudioAttentionHeadDim;
        float vScale = 1f / MathF.Sqrt(vHeadDim), aScale = 1f / MathF.Sqrt(aHeadDim);

        var vY = new float[vTokens * vDim];
        var vQ = new float[vTokens * vDim]; var vK = new float[vTokens * vDim]; var vV = new float[vTokens * vDim];
        var vAttn = new float[vTokens * vDim]; var vFfn = new float[vTokens * Config.VideoFfnDim];
        var aY = new float[aFrames * aDim];
        var aQ = new float[aFrames * aDim]; var aK = new float[aFrames * aDim]; var aV = new float[aFrames * aDim];
        var aAttn = new float[aFrames * aDim]; var aFfn = new float[aFrames * Config.AudioFfnDim];
        var cmVQ = new float[vTokens * aDim]; var cmAK = new float[aFrames * aDim]; var cmAV = new float[aFrames * aDim];
        var cmVAttn = new float[vTokens * aDim];
        var cmAQ = new float[aFrames * aDim]; var cmVK = new float[vTokens * aDim]; var cmVV = new float[vTokens * aDim];
        var cmAAttn = new float[aFrames * aDim];

        var vMod = new float[6 * vDim];
        var aMod = new float[6 * aDim];
        var vCaMod = new float[5 * vDim];
        var aCaMod = new float[5 * aDim];
        float[]? vModClean = hasCond ? new float[6 * vDim] : null;
        float[]? vCaModClean = hasCond ? new float[5 * vDim] : null;
        var onesV = new float[vDim]; Array.Fill(onesV, 1f);
        var onesA = new float[aDim]; Array.Fill(onesA, 1f);

        void AdaLnVideo(int shiftOff, int scaleOff, bool isCrossAttn)
        {
            float[] noisyArr = isCrossAttn ? vCaMod : vMod;
            if (!hasCond)
            {
                AdaLnCpu(vX, vY, noisyArr.AsSpan(shiftOff, vDim), noisyArr.AsSpan(scaleOff, vDim), vTokens, vDim, Config.NormEps);
                return;
            }
            float[] cleanArr = isCrossAttn ? vCaModClean! : vModClean!;
            if (prefTok > 0)
                AdaLnCpu(vX.AsSpan(0, prefTok * vDim), vY.AsSpan(0, prefTok * vDim), cleanArr.AsSpan(shiftOff, vDim), cleanArr.AsSpan(scaleOff, vDim), prefTok, vDim, Config.NormEps);
            if (midTok > 0)
                AdaLnCpu(vX.AsSpan(prefTok * vDim, midTok * vDim), vY.AsSpan(prefTok * vDim, midTok * vDim), noisyArr.AsSpan(shiftOff, vDim), noisyArr.AsSpan(scaleOff, vDim), midTok, vDim, Config.NormEps);
            if (suffTok > 0)
                AdaLnCpu(vX.AsSpan((prefTok + midTok) * vDim, suffTok * vDim), vY.AsSpan((prefTok + midTok) * vDim, suffTok * vDim), cleanArr.AsSpan(shiftOff, vDim), cleanArr.AsSpan(scaleOff, vDim), suffTok, vDim, Config.NormEps);
        }

        void ResidualGatedVideo(float[] update, int gateOff, bool isCrossAttn)
        {
            float[] noisyArr = isCrossAttn ? vCaMod : vMod;
            if (!hasCond)
            {
                ResidualGatedCpu(vX, update, noisyArr.AsSpan(gateOff, vDim), vTokens, vDim);
                return;
            }
            float[] cleanArr = isCrossAttn ? vCaModClean! : vModClean!;
            if (prefTok > 0)
                ResidualGatedCpu(vX.AsSpan(0, prefTok * vDim), update.AsSpan(0, prefTok * vDim), cleanArr.AsSpan(gateOff, vDim), prefTok, vDim);
            if (midTok > 0)
                ResidualGatedCpu(vX.AsSpan(prefTok * vDim, midTok * vDim), update.AsSpan(prefTok * vDim, midTok * vDim), noisyArr.AsSpan(gateOff, vDim), midTok, vDim);
            if (suffTok > 0)
                ResidualGatedCpu(vX.AsSpan((prefTok + midTok) * vDim, suffTok * vDim), update.AsSpan((prefTok + midTok) * vDim, suffTok * vDim), cleanArr.AsSpan(gateOff, vDim), suffTok, vDim);
        }

        bool useFbCache = _fbEnabled && !hasCond && !condAudioClean && !skipA2vCrossAttn && Config.NumLayers >= 2;
        float[]? fbVIn = null, fbAIn = null, fbVB0 = null, fbAB0 = null;
        if (useFbCache)
        {
            PrepareFirstBlockCacheForStep(vTokens, aFrames, vTxt, numVTxt, aTxt, numATxt);
            fbVIn = (float[])vX.Clone();
            fbAIn = (float[])aX.Clone();
        }

        for (int b = 0; b < Config.NumLayers; b++)
        {
            ReadOnlySpan<byte> slab = GetPackedBlockSpan(b);
            ReadOnlySpan<float> vTbl = SliceF32(slab, BlockLayout.VScaleShift);
            ReadOnlySpan<float> aTbl = SliceF32(slab, BlockLayout.AScaleShift);
            ReadOnlySpan<float> vCaTbl = SliceF32(slab, BlockLayout.VA2VScaleShift);
            ReadOnlySpan<float> aCaTbl = SliceF32(slab, BlockLayout.AA2VScaleShift);

            for (int i = 0; i < vMod.Length; i++) vMod[i] = vTbl[i] + vTemb[i];
            for (int i = 0; i < aMod.Length; i++) aMod[i] = aTbl[i] + aTemb[i];
            for (int i = 0; i < 4 * vDim; i++) vCaMod[i] = vCaTbl[i] + vCaSs[i];
            for (int i = 0; i < vDim; i++) vCaMod[4 * vDim + i] = vCaTbl[4 * vDim + i] + vCaGate[i];
            for (int i = 0; i < 4 * aDim; i++) aCaMod[i] = aCaTbl[i] + aCaSs[i];
            for (int i = 0; i < aDim; i++) aCaMod[4 * aDim + i] = aCaTbl[4 * aDim + i] + aCaGate[i];
            if (hasCond)
            {
                for (int i = 0; i < vModClean!.Length; i++) vModClean[i] = vTbl[i] + vTembClean![i];
                for (int i = 0; i < 4 * vDim; i++) vCaModClean![i] = vCaTbl[i] + vCaSsClean![i];
                for (int i = 0; i < vDim; i++) vCaModClean![4 * vDim + i] = vCaTbl[4 * vDim + i] + vCaGateClean![i];
            }

            // 1a. Video Self-Attention
            AdaLnVideo(0, vDim, isCrossAttn: false);
            Proj(slab, BlockLayout.VAttn1Q_W, BlockLayout.VAttn1Q_B, vY, vQ, vTokens, b, Ltx2LoraTarget.VAttn1Q);
            Proj(slab, BlockLayout.VAttn1K_W, BlockLayout.VAttn1K_B, vY, vK, vTokens, b, Ltx2LoraTarget.VAttn1K);
            Proj(slab, BlockLayout.VAttn1V_W, BlockLayout.VAttn1V_B, vY, vV, vTokens, b, Ltx2LoraTarget.VAttn1V);
            RmsNormCpu(vQ, SliceF32(slab, BlockLayout.VAttn1NormQ), vTokens, vDim, Config.NormEps);
            RmsNormCpu(vK, SliceF32(slab, BlockLayout.VAttn1NormK), vTokens, vDim, Config.NormEps);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(vQ, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(vK, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim);
            AttentionCpu(vQ, vK, vV, vAttn, vHeads, vHeadDim, vTokens, vTokens, vScale);
            Proj(slab, BlockLayout.VAttn1O_W, BlockLayout.VAttn1O_B, vAttn, vY, vTokens, b, Ltx2LoraTarget.VAttn1O);
            ResidualGatedVideo(vY, 2 * vDim, isCrossAttn: false);

            // 1b. Audio Self-Attention
            AdaLnCpu(aX, aY, aMod.AsSpan(0, aDim), aMod.AsSpan(aDim, aDim), aFrames, aDim, Config.NormEps);
            Proj(slab, BlockLayout.AAttn1Q_W, BlockLayout.AAttn1Q_B, aY, aQ, aFrames, b, Ltx2LoraTarget.AAttn1Q);
            Proj(slab, BlockLayout.AAttn1K_W, BlockLayout.AAttn1K_B, aY, aK, aFrames, b, Ltx2LoraTarget.AAttn1K);
            Proj(slab, BlockLayout.AAttn1V_W, BlockLayout.AAttn1V_B, aY, aV, aFrames, b, Ltx2LoraTarget.AAttn1V);
            RmsNormCpu(aQ, SliceF32(slab, BlockLayout.AAttn1NormQ), aFrames, aDim, Config.NormEps);
            RmsNormCpu(aK, SliceF32(slab, BlockLayout.AAttn1NormK), aFrames, aDim, Config.NormEps);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(aQ, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(aK, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
            AttentionCpu(aQ, aK, aV, aAttn, aHeads, aHeadDim, aFrames, aFrames, aScale);
            Proj(slab, BlockLayout.AAttn1O_W, BlockLayout.AAttn1O_B, aAttn, aY, aFrames, b, Ltx2LoraTarget.AAttn1O);
            ResidualGatedCpu(aX, aY, aMod.AsSpan(2 * aDim, aDim), aFrames, aDim);

            // 2a. Video Text Cross-Attention
            if (numVTxt > 0)
            {
                RmsNormCopyCpu(vX, vY, onesV, vTokens, vDim, Config.NormEps);
                Proj(slab, BlockLayout.VAttn2Q_W, BlockLayout.VAttn2Q_B, vY, vQ, vTokens, b, Ltx2LoraTarget.VAttn2Q);
                var vTxtK = new float[numVTxt * vDim]; var vTxtV = new float[numVTxt * vDim];
                Proj(slab, BlockLayout.VAttn2K_W, BlockLayout.VAttn2K_B, vTxt, vTxtK, numVTxt, b, Ltx2LoraTarget.VAttn2K);
                Proj(slab, BlockLayout.VAttn2V_W, BlockLayout.VAttn2V_B, vTxt, vTxtV, numVTxt, b, Ltx2LoraTarget.VAttn2V);
                RmsNormCpu(vQ, SliceF32(slab, BlockLayout.VAttn2NormQ), vTokens, vDim, Config.NormEps);
                RmsNormCpu(vTxtK, SliceF32(slab, BlockLayout.VAttn2NormK), numVTxt, vDim, Config.NormEps);
                AttentionCpu(vQ, vTxtK, vTxtV, vAttn, vHeads, vHeadDim, vTokens, numVTxt, vScale);
                Proj(slab, BlockLayout.VAttn2O_W, BlockLayout.VAttn2O_B, vAttn, vY, vTokens, b, Ltx2LoraTarget.VAttn2O);
                VecAddCpu(vX, vY);
            }

            // 2b. Audio Text Cross-Attention
            if (numATxt > 0)
            {
                RmsNormCopyCpu(aX, aY, onesA, aFrames, aDim, Config.NormEps);
                Proj(slab, BlockLayout.AAttn2Q_W, BlockLayout.AAttn2Q_B, aY, aQ, aFrames, b, Ltx2LoraTarget.AAttn2Q);
                var aTxtK = new float[numATxt * aDim]; var aTxtV = new float[numATxt * aDim];
                Proj(slab, BlockLayout.AAttn2K_W, BlockLayout.AAttn2K_B, aTxt, aTxtK, numATxt, b, Ltx2LoraTarget.AAttn2K);
                Proj(slab, BlockLayout.AAttn2V_W, BlockLayout.AAttn2V_B, aTxt, aTxtV, numATxt, b, Ltx2LoraTarget.AAttn2V);
                RmsNormCpu(aQ, SliceF32(slab, BlockLayout.AAttn2NormQ), aFrames, aDim, Config.NormEps);
                RmsNormCpu(aTxtK, SliceF32(slab, BlockLayout.AAttn2NormK), numATxt, aDim, Config.NormEps);
                AttentionCpu(aQ, aTxtK, aTxtV, aAttn, aHeads, aHeadDim, aFrames, numATxt, aScale);
                Proj(slab, BlockLayout.AAttn2O_W, BlockLayout.AAttn2O_B, aAttn, aY, aFrames, b, Ltx2LoraTarget.AAttn2O);
                VecAddCpu(aX, aY);
            }

            // 3. Bidirectional Audio <-> Video Cross-Modal Attention with [5, dim] scale/shift/gate
            if (!skipA2vCrossAttn)
            {
                AdaLnVideo(vDim, 0, isCrossAttn: true);
                AdaLnCpu(aX, aY, aCaMod.AsSpan(aDim, aDim), aCaMod.AsSpan(0, aDim), aFrames, aDim, Config.NormEps);
                Proj(slab, BlockLayout.A2VQ_W, BlockLayout.A2VQ_B, vY, cmVQ, vTokens, b, Ltx2LoraTarget.A2VQ);
                Proj(slab, BlockLayout.A2VK_W, BlockLayout.A2VK_B, aY, cmAK, aFrames, b, Ltx2LoraTarget.A2VK);
                Proj(slab, BlockLayout.A2VV_W, BlockLayout.A2VV_B, aY, cmAV, aFrames, b, Ltx2LoraTarget.A2VV);
                RmsNormCpu(cmVQ, SliceF32(slab, BlockLayout.A2VNormQ), vTokens, aDim, Config.NormEps);
                RmsNormCpu(cmAK, SliceF32(slab, BlockLayout.A2VNormK), aFrames, aDim, Config.NormEps);
                Ltx2RoPE.ApplyHeadBandSplitRoPECpu(cmVQ, _vCaRopeCos, _vCaRopeSin, vTokens, aHeads, aHeadDim);
                Ltx2RoPE.ApplyHeadBandSplitRoPECpu(cmAK, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
                AttentionCpu(cmVQ, cmAK, cmAV, cmVAttn, aHeads, aHeadDim, vTokens, aFrames, aScale);
                Proj(slab, BlockLayout.A2VO_W, BlockLayout.A2VO_B, cmVAttn, vQ, vTokens, b, Ltx2LoraTarget.A2VO);
            }

            AdaLnVideo(3 * vDim, 2 * vDim, isCrossAttn: true);
            AdaLnCpu(aX, aY, aCaMod.AsSpan(3 * aDim, aDim), aCaMod.AsSpan(2 * aDim, aDim), aFrames, aDim, Config.NormEps);
            Proj(slab, BlockLayout.V2AQ_W, BlockLayout.V2AQ_B, aY, cmAQ, aFrames, b, Ltx2LoraTarget.V2AQ);
            Proj(slab, BlockLayout.V2AK_W, BlockLayout.V2AK_B, vY, cmVK, vTokens, b, Ltx2LoraTarget.V2AK);
            Proj(slab, BlockLayout.V2AV_W, BlockLayout.V2AV_B, vY, cmVV, vTokens, b, Ltx2LoraTarget.V2AV);
            RmsNormCpu(cmAQ, SliceF32(slab, BlockLayout.V2ANormQ), aFrames, aDim, Config.NormEps);
            RmsNormCpu(cmVK, SliceF32(slab, BlockLayout.V2ANormK), vTokens, aDim, Config.NormEps);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(cmAQ, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(cmVK, _vCaRopeCos, _vCaRopeSin, vTokens, aHeads, aHeadDim);
            AttentionCpu(cmAQ, cmVK, cmVV, cmAAttn, aHeads, aHeadDim, aFrames, vTokens, aScale);
            Proj(slab, BlockLayout.V2AO_W, BlockLayout.V2AO_B, cmAAttn, aQ, aFrames, b, Ltx2LoraTarget.V2AO);

            if (!skipA2vCrossAttn)
                ResidualGatedVideo(vQ, 4 * vDim, isCrossAttn: true);
            ResidualGatedCpu(aX, aQ, aCaMod.AsSpan(4 * aDim, aDim), aFrames, aDim);

            // 4a. Video FFN
            AdaLnVideo(3 * vDim, 4 * vDim, isCrossAttn: false);
            Proj(slab, BlockLayout.VFf0_W, BlockLayout.VFf0_B, vY, vFfn, vTokens, b, Ltx2LoraTarget.VFf0);
            GeluApproxInPlaceCpu(vFfn);
            Proj(slab, BlockLayout.VFf2_W, BlockLayout.VFf2_B, vFfn, vY, vTokens, b, Ltx2LoraTarget.VFf2);
            ResidualGatedVideo(vY, 5 * vDim, isCrossAttn: false);

            // 4b. Audio FFN
            AdaLnCpu(aX, aY, aMod.AsSpan(3 * aDim, aDim), aMod.AsSpan(4 * aDim, aDim), aFrames, aDim, Config.NormEps);
            Proj(slab, BlockLayout.AFf0_W, BlockLayout.AFf0_B, aY, aFfn, aFrames, b, Ltx2LoraTarget.AFf0);
            GeluApproxInPlaceCpu(aFfn);
            Proj(slab, BlockLayout.AFf2_W, BlockLayout.AFf2_B, aFfn, aY, aFrames, b, Ltx2LoraTarget.AFf2);
            ResidualGatedCpu(aX, aY, aMod.AsSpan(5 * aDim, aDim), aFrames, aDim);

            if (useFbCache && b == 0)
            {
                EnsureLen(ref _fbScratchVB0, vX.Length);
                EnsureLen(ref _fbScratchAB0, aX.Length);
                vX.CopyTo(_fbScratchVB0!, 0);
                aX.CopyTo(_fbScratchAB0!, 0);
                fbVB0 = _fbScratchVB0;
                fbAB0 = _fbScratchAB0;
                if (TryEvaluateFirstBlockCache(fbVIn!, fbVB0!, fbAIn!, fbAB0!))
                {
                    ApplyCachedTailResidual(vX, aX);
                    return;
                }
            }
        }

        if (useFbCache && fbVB0 != null && fbAB0 != null)
        {
            UpdateFirstBlockCache(fbVIn!, fbVB0, vX, fbAIn!, fbAB0, aX);
        }
    }

    private void Proj(
        ReadOnlySpan<byte> slab,
        Ltx2SlabTensorSlice wSlice,
        Ltx2SlabTensorSlice bSlice,
        ReadOnlySpan<float> x,
        Span<float> y,
        int batch,
        int layer = -1,
        Ltx2LoraTarget target = default)
    {
        Ltx2WeightQuantizer.MatMulQuantizedCpu(WeightPrecision, slab.Slice(wSlice.Offset, wSlice.ByteLength), SliceF32(slab, bSlice), x, y, wSlice.Cols, wSlice.Rows, batch);
        if (_activeLora != null && layer >= 0 && MathF.Abs(_activeLoraStrength) > 1e-8f &&
            _activeLora.TryGet(layer, target, out var pair))
        {
            int need = checked(batch * pair.Rank);
            if (_loraScratch == null || _loraScratch.Length < need)
                _loraScratch = new float[need];
            pair.ApplyDelta(x, y, batch, _activeLoraStrength, _loraScratch);
        }
    }

    private static ReadOnlySpan<float> SliceF32(ReadOnlySpan<byte> slab, Ltx2SlabTensorSlice slice)
        => MemoryMarshal.Cast<byte, float>(slab.Slice(slice.Offset, slice.ByteLength));

    private static void MatMulF32Cpu(ReadOnlySpan<float> w, ReadOnlySpan<float> b, ReadOnlySpan<float> x, Span<float> y, int cols, int rows, int batch)
    {
        long work = (long)batch * rows * cols;
        if (work < 65_536 || cols < Vector<float>.Count)
        {
            for (int t = 0; t < batch; t++)
            {
                int xOff = t * cols; int yOff = t * rows;
                for (int r = 0; r < rows; r++)
                {
                    int wOff = r * cols;
                    float sum = b.IsEmpty ? 0f : b[r];
                    for (int c = 0; c < cols; c++) sum += x[xOff + c] * w[wOff + c];
                    y[yOff + r] = sum;
                }
            }
            return;
        }

        int vecWidth = Vector<float>.Count;
        int simdEnd = cols - (cols % vecWidth);
        bool hasBias = !b.IsEmpty;
        fixed (float* pW = w) fixed (float* pB = b) fixed (float* pX = x) fixed (float* pY = y)
        {
            nint wAddr = (nint)pW, bAddr = (nint)pB, xAddr = (nint)pX, yAddr = (nint)pY;
            Parallel.For(0, batch, t =>
            {
                float* wp = (float*)wAddr, bp = (float*)bAddr, xp = (float*)xAddr + (long)t * cols, yp = (float*)yAddr + (long)t * rows;
                for (int r = 0; r < rows; r++)
                {
                    float* rowPtr = wp + (long)r * cols;
                    var acc = Vector<float>.Zero;
                    int c = 0;
                    for (; c < simdEnd; c += vecWidth)
                        acc += Vector.Load(xp + c) * Vector.Load(rowPtr + c);
                    float sum = (hasBias ? bp[r] : 0f) + Vector.Sum(acc);
                    for (; c < cols; c++)
                        sum += xp[c] * rowPtr[c];
                    yp[r] = sum;
                }
            });
        }
    }

    private static void AdaLnCpu(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> shift, ReadOnlySpan<float> scale, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            float mean = 0f;
            for (int c = 0; c < dim; c++) mean += x[off + c];
            mean /= dim;
            float var = 0f;
            for (int c = 0; c < dim; c++) { float d = x[off + c] - mean; var += d * d; }
            float invStd = 1f / MathF.Sqrt(var / dim + eps);
            for (int c = 0; c < dim; c++)
                y[off + c] = (x[off + c] - mean) * invStd * (1f + scale[c]) + shift[c];
        }
    }

    private static void ApplyFinalNormInPlace(Span<float> x, int tokens, int dim, ReadOnlySpan<float> scaleShift, ReadOnlySpan<float> embeddedT)
    {
        var shift = new float[dim]; var scale = new float[dim];
        for (int i = 0; i < dim; i++) { shift[i] = scaleShift[i] + embeddedT[i]; scale[i] = scaleShift[dim + i] + embeddedT[i]; }
        var tmp = new float[x.Length];
        AdaLnCpu(x, tmp, shift, scale, tokens, dim, 1e-6f);
        tmp.CopyTo(x);
    }

    private static void RmsNormCpu(Span<float> x, ReadOnlySpan<float> w, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            float ss = 0f;
            for (int c = 0; c < dim; c++) ss += x[off + c] * x[off + c];
            float inv = 1f / MathF.Sqrt(ss / dim + eps);
            for (int c = 0; c < dim; c++) x[off + c] *= inv * w[c];
        }
    }

    private static void RmsNormCopyCpu(ReadOnlySpan<float> x, Span<float> dst, ReadOnlySpan<float> w, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            float ss = 0f;
            for (int c = 0; c < dim; c++) ss += x[off + c] * x[off + c];
            float inv = 1f / MathF.Sqrt(ss / dim + eps);
            for (int c = 0; c < dim; c++) dst[off + c] = x[off + c] * inv * w[c];
        }
    }

    private static void AttentionCpu(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, Span<float> dst, int heads, int headDim, int qTokens, int kvTokens, float scale)
    {
        int dim = heads * headDim;
        var scores = new float[kvTokens];
        for (int qt = 0; qt < qTokens; qt++)
        {
            int qTokOff = qt * dim;
            for (int h = 0; h < heads; h++)
            {
                int qh = qTokOff + h * headDim;
                float maxScore = float.NegativeInfinity;
                for (int kt = 0; kt < kvTokens; kt++)
                {
                    int kh = kt * dim + h * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qh + d] * k[kh + d];
                    float s = dot * scale;
                    scores[kt] = s;
                    if (s > maxScore) maxScore = s;
                }
                float sumExp = 0f;
                for (int kt = 0; kt < kvTokens; kt++) { float e = MathF.Exp(scores[kt] - maxScore); scores[kt] = e; sumExp += e; }
                float invSum = sumExp > 0f ? 1f / sumExp : 0f;
                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0f;
                    for (int kt = 0; kt < kvTokens; kt++) acc += scores[kt] * v[kt * dim + h * headDim + d];
                    dst[qh + d] = acc * invSum;
                }
            }
        }
    }

    private static void GeluApproxInPlaceCpu(Span<float> x)
    {
        const float k = 0.7978845608f;
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1f + MathF.Tanh(k * (v + 0.044715f * v * v * v)));
        }
    }

    private static void ResidualGatedCpu(Span<float> x, ReadOnlySpan<float> update, ReadOnlySpan<float> gate, int tokens, int dim)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            for (int c = 0; c < dim; c++) x[off + c] += update[off + c] * gate[c];
        }
    }

    private static void VecAddCpu(Span<float> target, ReadOnlySpan<float> src)
    {
        for (int i = 0; i < target.Length; i++) target[i] += src[i];
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        DisposeGpu();
        DisposeMetal();
        if (_ownsSlabCache)
        {
            _slabCache?.Dispose();
            _slabCache = null;
        }
    }
}
