namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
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

    // Video self-attention (attn1)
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

    // Video cross-attention (attn2)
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

    // Audio self-attention (audio_attn1)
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

    // Audio cross-attention (audio_attn2)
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

    // Bidirectional audio <-> video cross-modal attention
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

    // Video & Audio FFNs (4x expansion, GELU-approximate)
    public Ltx2SlabTensorSlice VFf0_W { get; }
    public Ltx2SlabTensorSlice VFf0_B { get; }
    public Ltx2SlabTensorSlice VFf2_W { get; }
    public Ltx2SlabTensorSlice VFf2_B { get; }

    public Ltx2SlabTensorSlice AFf0_W { get; }
    public Ltx2SlabTensorSlice AFf0_B { get; }
    public Ltx2SlabTensorSlice AFf2_W { get; }
    public Ltx2SlabTensorSlice AFf2_B { get; }

    // AdaLN scale/shift/gate modulation tables (FP32)
    public Ltx2SlabTensorSlice VScaleShift { get; }      // [6 * VDim]
    public Ltx2SlabTensorSlice AScaleShift { get; }      // [6 * ADim]
    public Ltx2SlabTensorSlice VA2VScaleShift { get; }   // [2 * VDim]
    public Ltx2SlabTensorSlice AA2VScaleShift { get; }   // [2 * ADim]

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

        // attn1
        VAttn1Q_W = AddW(v, v); VAttn1Q_B = AddF32(v);
        VAttn1K_W = AddW(v, v); VAttn1K_B = AddF32(v);
        VAttn1V_W = AddW(v, v); VAttn1V_B = AddF32(v);
        VAttn1O_W = AddW(v, v); VAttn1O_B = AddF32(v);
        VAttn1NormQ = AddF32(v); VAttn1NormK = AddF32(v);

        // attn2
        VAttn2Q_W = AddW(v, v); VAttn2Q_B = AddF32(v);
        VAttn2K_W = AddW(v, cfg.CrossAttentionDim); VAttn2K_B = AddF32(v);
        VAttn2V_W = AddW(v, cfg.CrossAttentionDim); VAttn2V_B = AddF32(v);
        VAttn2O_W = AddW(v, v); VAttn2O_B = AddF32(v);
        VAttn2NormQ = AddF32(v); VAttn2NormK = AddF32(v);

        // audio_attn1
        AAttn1Q_W = AddW(a, a); AAttn1Q_B = AddF32(a);
        AAttn1K_W = AddW(a, a); AAttn1K_B = AddF32(a);
        AAttn1V_W = AddW(a, a); AAttn1V_B = AddF32(a);
        AAttn1O_W = AddW(a, a); AAttn1O_B = AddF32(a);
        AAttn1NormQ = AddF32(a); AAttn1NormK = AddF32(a);

        // audio_attn2
        AAttn2Q_W = AddW(a, a); AAttn2Q_B = AddF32(a);
        AAttn2K_W = AddW(a, cfg.AudioCrossAttentionDim); AAttn2K_B = AddF32(a);
        AAttn2V_W = AddW(a, cfg.AudioCrossAttentionDim); AAttn2V_B = AddF32(a);
        AAttn2O_W = AddW(a, a); AAttn2O_B = AddF32(a);
        AAttn2NormQ = AddF32(a); AAttn2NormK = AddF32(a);

        // audio_to_video_attn (Q: video [a], K/V: audio [a], O: video [v <- a])
        A2VQ_W = AddW(a, v); A2VQ_B = AddF32(a);
        A2VK_W = AddW(a, a); A2VK_B = AddF32(a);
        A2VV_W = AddW(a, a); A2VV_B = AddF32(a);
        A2VO_W = AddW(v, a); A2VO_B = AddF32(v);
        A2VNormQ = AddF32(a); A2VNormK = AddF32(a);

        // video_to_audio_attn (Q: audio [a], K/V: video [a <- v], O: audio [a])
        V2AQ_W = AddW(a, a); V2AQ_B = AddF32(a);
        V2AK_W = AddW(a, v); V2AK_B = AddF32(a);
        V2AV_W = AddW(a, v); V2AV_B = AddF32(a);
        V2AO_W = AddW(a, a); V2AO_B = AddF32(a);
        V2ANormQ = AddF32(a); V2ANormK = AddF32(a);

        // FFNs
        VFf0_W = AddW(vf, v); VFf0_B = AddF32(vf);
        VFf2_W = AddW(v, vf); VFf2_B = AddF32(v);
        AFf0_W = AddW(af, a); AFf0_B = AddF32(af);
        AFf2_W = AddW(a, af); AFf2_B = AddF32(a);

        // Modulation tables
        VScaleShift = AddF32(6 * v);
        AScaleShift = AddF32(6 * a);
        VA2VScaleShift = AddF32(2 * v);
        AA2VScaleShift = AddF32(2 * a);

        TotalBytes = cursor;
    }

    private static int Align(int value) => (value + WeightAlignmentBytes - 1) & ~(WeightAlignmentBytes - 1);
}

/// <summary>
/// Pure .NET 10 dual-stream joint Audio+Video Diffusion Transformer matching Lightricks <c>LTX-2</c>.
/// Implements video self-attn, audio self-attn, text cross-attn, bidirectional audio&lt;-&gt;video cross-modal
/// attention, GELU-approximate FFNs, FP64 split RoPE, optional distilled-LoRA fusion, and
/// GGML-compatible <c>BF16</c>/<c>Q8_0</c>/<c>Q4_0</c> block slabs streamed across CUDA/HIP via
/// <see cref="AsyncBlockStreamer"/> (2-slot ping-pong VRAM ring).
/// </summary>
public sealed unsafe partial class Ltx2DiT : IDisposable
{
    public Ltx2TransformerConfig Config { get; }
    public Ltx2WeightPrecision WeightPrecision { get; }
    public Ltx2BlockSlabLayout BlockLayout { get; }
    public int BlockSlabBytes => BlockLayout.TotalBytes;
    public long LoadMilliseconds { get; private set; }
    public double LastStepMilliseconds { get; private set; }
    public int DistilledLoraTensorsFused { get; private set; }

    private readonly byte[][] _blockSlabs;

    // Input/output projections (stored in float32 for high-precision latent endpoints)
    private readonly float[] _videoProjInW, _videoProjInB;
    private readonly float[] _videoProjOutW, _videoProjOutB;
    private readonly float[] _videoCaptionW, _videoCaptionB;

    private readonly float[] _audioProjInW, _audioProjInB;
    private readonly float[] _audioProjOutW, _audioProjOutB;
    private readonly float[] _audioCaptionW, _audioCaptionB;

    private readonly float[] _videoFinalScaleShift; // [2 * VDim]
    private readonly float[] _audioFinalScaleShift; // [2 * ADim]

    // Cached FP64 split RoPE tables
    private int _cachedVFrames = -1, _cachedVH = -1, _cachedVW = -1;
    private float[] _vRopeCos = [], _vRopeSin = [];
    private int _cachedAFrames = -1;
    private float[] _aRopeCos = [], _aRopeSin = [];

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
    private GpuWorkspace? _gpuWs;
    private bool _disposed;

    public bool IsGpuAccelerated => _gpu != null && _streamer != null;
    public string ActiveBackend => IsGpuAccelerated ? _gpu!.ActiveBackend : "Cpu";
    public string? GpuDeviceName => _gpu?.DeviceName;
    public ulong PeakStreamVramBytes => _streamer?.PeakResidentVramBytes ?? 0UL;

    private Ltx2DiT(
        Ltx2TransformerConfig config,
        Ltx2WeightPrecision precision,
        Ltx2BlockSlabLayout layout,
        byte[][] blockSlabs,
        float[] videoProjInW, float[] videoProjInB,
        float[] videoProjOutW, float[] videoProjOutB,
        float[] videoCaptionW, float[] videoCaptionB,
        float[] audioProjInW, float[] audioProjInB,
        float[] audioProjOutW, float[] audioProjOutB,
        float[] audioCaptionW, float[] audioCaptionB,
        float[] videoFinalScaleShift,
        float[] audioFinalScaleShift,
        MediaDevicePreference devicePreference)
    {
        Config = config;
        WeightPrecision = precision;
        BlockLayout = layout;
        _blockSlabs = blockSlabs;
        _videoProjInW = videoProjInW; _videoProjInB = videoProjInB;
        _videoProjOutW = videoProjOutW; _videoProjOutB = videoProjOutB;
        _videoCaptionW = videoCaptionW; _videoCaptionB = videoCaptionB;
        _audioProjInW = audioProjInW; _audioProjInB = audioProjInB;
        _audioProjOutW = audioProjOutW; _audioProjOutB = audioProjOutB;
        _audioCaptionW = audioCaptionW; _audioCaptionB = audioCaptionB;
        _videoFinalScaleShift = videoFinalScaleShift;
        _audioFinalScaleShift = audioFinalScaleShift;

        TryInitGpu(devicePreference);
    }

    /// <summary>
    /// Creates a deterministic synthetic dual-stream LTX-2 model for CPU/GPU parity and pipeline tests.
    /// </summary>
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

        float[] Ones(int count)
        {
            var a = new float[count];
            Array.Fill(a, 1.0f);
            return a;
        }

        float[] Zeros(int count) => new float[count];

        void PackW(byte[] slab, Ltx2SlabTensorSlice slice, float scale)
        {
            var w = RandArr(slice.Rows * slice.Cols, scale);
            Ltx2WeightQuantizer.QuantizeFloatToPrecision(w, slab.AsSpan(slice.Offset, slice.ByteLength), slice.Rows, slice.Cols, precision);
        }

        void PackF32(byte[] slab, Ltx2SlabTensorSlice slice, float[] data)
        {
            MemoryMarshal.AsBytes(data.AsSpan()).CopyTo(slab.AsSpan(slice.Offset, slice.ByteLength));
        }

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

            // Non-zero gates so cross-modal A2V and V2A paths contribute cleanly
            var vMod = RandArr(layout.VScaleShift.Cols, 0.05f);
            for (int i = 0; i < config.VideoDim; i++)
            {
                vMod[2 * config.VideoDim + i] = 0.5f; // gate_msa
                vMod[5 * config.VideoDim + i] = 0.5f; // gate_ff
            }
            PackF32(slab, layout.VScaleShift, vMod);

            var aMod = RandArr(layout.AScaleShift.Cols, 0.05f);
            for (int i = 0; i < config.AudioDim; i++)
            {
                aMod[2 * config.AudioDim + i] = 0.5f;
                aMod[5 * config.AudioDim + i] = 0.5f;
            }
            PackF32(slab, layout.AScaleShift, aMod);
            PackF32(slab, layout.VA2VScaleShift, RandArr(layout.VA2VScaleShift.Cols, 0.05f));
            PackF32(slab, layout.AA2VScaleShift, RandArr(layout.AA2VScaleShift.Cols, 0.05f));

            slabs[b] = slab;
        }

        int vDim = config.VideoDim;
        int aDim = config.AudioDim;
        var model = new Ltx2DiT(
            config,
            precision,
            layout,
            slabs,
            RandArr(vDim * config.InChannels, 0.1f), Zeros(vDim),
            RandArr(config.OutChannels * vDim, 0.1f), Zeros(config.OutChannels),
            RandArr(config.CrossAttentionDim * config.CaptionChannels, 0.05f), Zeros(config.CrossAttentionDim),
            RandArr(aDim * config.AudioInChannels, 0.1f), Zeros(aDim),
            RandArr(config.AudioOutChannels * aDim, 0.1f), Zeros(config.AudioOutChannels),
            RandArr(config.AudioCrossAttentionDim * config.CaptionChannels, 0.05f), Zeros(config.AudioCrossAttentionDim),
            Zeros(2 * vDim),
            Zeros(2 * aDim),
            devicePreference);
        model.LoadMilliseconds = sw.ElapsedMilliseconds;
        return model;
    }

    /// <summary>
    /// Packs a single real Hugging Face <c>transformer_blocks.{blockIndex}</c> directly from a zero-copy
    /// <see cref="ShardedSafetensorsStore"/> into a contiguous BF16/Q8_0/Q4_0 slab (with optional LoRA fusion).
    /// </summary>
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
                    Ltx2WeightQuantizer.QuantizeBf16ToQ8_0(bf16Span, slab.AsSpan(slice.Offset, slice.ByteLength), slice.Rows, slice.Cols);
                else
                    Ltx2WeightQuantizer.QuantizeBf16ToQ4_0(bf16Span, slab.AsSpan(slice.Offset, slice.ByteLength), slice.Rows, slice.Cols);
                return;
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

    /// <summary>
    /// Loads a full LTX-2 checkpoint from <paramref name="store"/> into quantized ping-pong block slabs
    /// (with optional distilled LoRA fused in float32 prior to quantization).
    /// </summary>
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

        for (int b = 0; b < config.NumLayers; b++)
        {
            var (slab, fused) = PackBlockFromStore(config, layout, store, b, distilledLora);
            slabs[b] = slab;
            totalFused += fused;
        }

        float[] LoadF32(string key, int fallbackCount)
            => store.Contains(key) ? store.ReadAsFloat32Array(key) : new float[fallbackCount];

        var model = new Ltx2DiT(
            config,
            precision,
            layout,
            slabs,
            LoadF32("proj_in.weight", config.VideoDim * config.InChannels),
            LoadF32("proj_in.bias", config.VideoDim),
            LoadF32("proj_out.weight", config.OutChannels * config.VideoDim),
            LoadF32("proj_out.bias", config.OutChannels),
            LoadF32("caption_projection.linear_1.weight", config.CrossAttentionDim * config.CaptionChannels),
            LoadF32("caption_projection.linear_1.bias", config.CrossAttentionDim),
            LoadF32("audio_proj_in.weight", config.AudioDim * config.AudioInChannels),
            LoadF32("audio_proj_in.bias", config.AudioDim),
            LoadF32("audio_proj_out.weight", config.AudioOutChannels * config.AudioDim),
            LoadF32("audio_proj_out.bias", config.AudioOutChannels),
            LoadF32("audio_caption_projection.linear_1.weight", config.AudioCrossAttentionDim * config.CaptionChannels),
            LoadF32("audio_caption_projection.linear_1.bias", config.AudioCrossAttentionDim),
            LoadF32("scale_shift_table", 2 * config.VideoDim),
            LoadF32("audio_scale_shift_table", 2 * config.AudioDim),
            devicePreference)
        {
            LoadMilliseconds = sw.ElapsedMilliseconds,
            DistilledLoraTensorsFused = totalFused
        };

        return model;
    }

    /// <summary>
    /// Runs one joint dual-stream Audio+Video velocity prediction step.
    /// Automatically uses the 2-slot ping-pong GPU <see cref="AsyncBlockStreamer"/> when CUDA/HIP is available,
    /// otherwise executes identically on CPU SIMD.
    /// </summary>
    public void PredictVelocity(
        ReadOnlySpan<float> videoLatents,
        int vFrames,
        int vH,
        int vW,
        ReadOnlySpan<float> audioLatents,
        int aFrames,
        float timestep,
        ReadOnlySpan<float> videoPromptContext,
        int numVideoTxtTokens,
        ReadOnlySpan<float> audioPromptContext,
        int numAudioTxtTokens,
        Span<float> videoVelocityOut,
        Span<float> audioVelocityOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var sw = Stopwatch.StartNew();

        int vTokens = checked(vFrames * vH * vW);
        int vDim = Config.VideoDim;
        int aDim = Config.AudioDim;

        EnsureRoPECached(vFrames, vH, vW, aFrames);

        // Input projections (latent -> hidden)
        var vX = new float[checked(vTokens * vDim)];
        var aX = new float[checked(aFrames * aDim)];
        MatMulF32Cpu(_videoProjInW, _videoProjInB, videoLatents, vX, Config.InChannels, vDim, vTokens);
        MatMulF32Cpu(_audioProjInW, _audioProjInB, audioLatents, aX, Config.AudioInChannels, aDim, aFrames);

        // Prompt caption projections (optional)
        float[] vTxt = [];
        if (numVideoTxtTokens > 0 && videoPromptContext.Length >= numVideoTxtTokens * Config.CaptionChannels)
        {
            vTxt = new float[numVideoTxtTokens * Config.CrossAttentionDim];
            MatMulF32Cpu(_videoCaptionW, _videoCaptionB, videoPromptContext, vTxt, Config.CaptionChannels, Config.CrossAttentionDim, numVideoTxtTokens);
        }

        float[] aTxt = [];
        if (numAudioTxtTokens > 0 && audioPromptContext.Length >= numAudioTxtTokens * Config.CaptionChannels)
        {
            aTxt = new float[numAudioTxtTokens * Config.AudioCrossAttentionDim];
            MatMulF32Cpu(_audioCaptionW, _audioCaptionB, audioPromptContext, aTxt, Config.CaptionChannels, Config.AudioCrossAttentionDim, numAudioTxtTokens);
        }

        float timeBias = MathF.Sin(timestep * MathF.PI * 0.5f) * 0.1f;

        if (IsGpuAccelerated)
        {
            ExecuteBlocksGpu(vX, vTokens, aX, aFrames, vTxt, numVideoTxtTokens, aTxt, numAudioTxtTokens, timeBias);
        }
        else
        {
            ExecuteBlocksCpu(vX, vTokens, aX, aFrames, vTxt, numVideoTxtTokens, aTxt, numAudioTxtTokens, timeBias);
        }

        // Final output norm + projection (hidden -> latent velocity)
        ApplyFinalNormInPlace(vX, vTokens, vDim, _videoFinalScaleShift, timeBias);
        ApplyFinalNormInPlace(aX, aFrames, aDim, _audioFinalScaleShift, timeBias);

        MatMulF32Cpu(_videoProjOutW, _videoProjOutB, vX, videoVelocityOut, vDim, Config.OutChannels, vTokens);
        MatMulF32Cpu(_audioProjOutW, _audioProjOutB, aX, audioVelocityOut, aDim, Config.AudioOutChannels, aFrames);

        LastStepMilliseconds = sw.Elapsed.TotalMilliseconds;
    }

    private void EnsureRoPECached(int vFrames, int vH, int vW, int aFrames)
    {
        if (vFrames != _cachedVFrames || vH != _cachedVH || vW != _cachedVW)
        {
            (_vRopeCos, _vRopeSin) = Ltx2RoPE.BuildVideo3D(vFrames, vH, vW, Config.AttentionHeadDim, Config.RopeTheta, Config.PosEmbedMaxPos);
            _cachedVFrames = vFrames;
            _cachedVH = vH;
            _cachedVW = vW;
        }
        if (aFrames != _cachedAFrames)
        {
            (_aRopeCos, _aRopeSin) = Ltx2RoPE.BuildAudio1D(aFrames, Config.AudioAttentionHeadDim, Config.RopeTheta, Config.AudioPosEmbedMaxPos);
            _cachedAFrames = aFrames;
        }
    }

    private void ExecuteBlocksCpu(
        float[] vX, int vTokens,
        float[] aX, int aFrames,
        float[] vTxt, int numVTxt,
        float[] aTxt, int numATxt,
        float timeBias)
    {
        int vDim = Config.VideoDim;
        int aDim = Config.AudioDim;
        int vHeads = Config.NumAttentionHeads;
        int vHeadDim = Config.AttentionHeadDim;
        int aHeads = Config.AudioNumAttentionHeads;
        int aHeadDim = Config.AudioAttentionHeadDim;
        float vScale = 1f / MathF.Sqrt(vHeadDim);
        float aScale = 1f / MathF.Sqrt(aHeadDim);

        var vY = new float[vTokens * vDim];
        var vQ = new float[vTokens * vDim];
        var vK = new float[vTokens * vDim];
        var vV = new float[vTokens * vDim];
        var vAttn = new float[vTokens * vDim];
        var vFfn = new float[vTokens * Config.VideoFfnDim];

        var aY = new float[aFrames * aDim];
        var aQ = new float[aFrames * aDim];
        var aK = new float[aFrames * aDim];
        var aV = new float[aFrames * aDim];
        var aAttn = new float[aFrames * aDim];
        var aFfn = new float[aFrames * Config.AudioFfnDim];

        var cmVQ = new float[vTokens * aDim];
        var cmAK = new float[aFrames * aDim];
        var cmAV = new float[aFrames * aDim];
        var cmVAttn = new float[vTokens * aDim];
        var cmAQ = new float[aFrames * aDim];
        var cmVK = new float[vTokens * aDim];
        var cmVV = new float[vTokens * aDim];
        var cmAAttn = new float[aFrames * aDim];

        ReadOnlySpan<float> vTxtSpan = vTxt;
        ReadOnlySpan<float> aTxtSpan = aTxt;
        var onesV = new float[vDim]; Array.Fill(onesV, 1f);
        var onesA = new float[aDim]; Array.Fill(onesA, 1f);

        for (int b = 0; b < Config.NumLayers; b++)
        {
            ReadOnlySpan<byte> slab = _blockSlabs[b];
            ReadOnlySpan<float> vMod = SliceF32(slab, BlockLayout.VScaleShift);
            ReadOnlySpan<float> aMod = SliceF32(slab, BlockLayout.AScaleShift);

            // 1a. Video Self-Attention
            AdaLnCpu(vX, vY, vMod[..vDim], vMod.Slice(vDim, vDim), timeBias, vTokens, vDim, Config.NormEps);
            Proj(slab, BlockLayout.VAttn1Q_W, BlockLayout.VAttn1Q_B, vY, vQ, vTokens);
            Proj(slab, BlockLayout.VAttn1K_W, BlockLayout.VAttn1K_B, vY, vK, vTokens);
            Proj(slab, BlockLayout.VAttn1V_W, BlockLayout.VAttn1V_B, vY, vV, vTokens);
            RmsNormCpu(vQ, SliceF32(slab, BlockLayout.VAttn1NormQ), vTokens, vDim, Config.NormEps);
            RmsNormCpu(vK, SliceF32(slab, BlockLayout.VAttn1NormK), vTokens, vDim, Config.NormEps);
            Ltx2RoPE.ApplySplitRoPECpu(vQ, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim);
            Ltx2RoPE.ApplySplitRoPECpu(vK, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim);
            AttentionCpu(vQ, vK, vV, vAttn, vHeads, vHeadDim, vTokens, vTokens, vScale);
            Proj(slab, BlockLayout.VAttn1O_W, BlockLayout.VAttn1O_B, vAttn, vY, vTokens);
            ResidualGatedCpu(vX, vY, vMod.Slice(2 * vDim, vDim), vTokens, vDim);

            // 1b. Audio Self-Attention
            AdaLnCpu(aX, aY, aMod[..aDim], aMod.Slice(aDim, aDim), timeBias, aFrames, aDim, Config.NormEps);
            Proj(slab, BlockLayout.AAttn1Q_W, BlockLayout.AAttn1Q_B, aY, aQ, aFrames);
            Proj(slab, BlockLayout.AAttn1K_W, BlockLayout.AAttn1K_B, aY, aK, aFrames);
            Proj(slab, BlockLayout.AAttn1V_W, BlockLayout.AAttn1V_B, aY, aV, aFrames);
            RmsNormCpu(aQ, SliceF32(slab, BlockLayout.AAttn1NormQ), aFrames, aDim, Config.NormEps);
            RmsNormCpu(aK, SliceF32(slab, BlockLayout.AAttn1NormK), aFrames, aDim, Config.NormEps);
            Ltx2RoPE.ApplySplitRoPECpu(aQ, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
            Ltx2RoPE.ApplySplitRoPECpu(aK, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
            AttentionCpu(aQ, aK, aV, aAttn, aHeads, aHeadDim, aFrames, aFrames, aScale);
            Proj(slab, BlockLayout.AAttn1O_W, BlockLayout.AAttn1O_B, aAttn, aY, aFrames);
            ResidualGatedCpu(aX, aY, aMod.Slice(2 * aDim, aDim), aFrames, aDim);

            // 2a. Video Text Cross-Attention
            if (numVTxt > 0)
            {
                RmsNormCopyCpu(vX, vY, onesV, vTokens, vDim, Config.NormEps);
                Proj(slab, BlockLayout.VAttn2Q_W, BlockLayout.VAttn2Q_B, vY, vQ, vTokens);
                var vTxtK = new float[numVTxt * vDim];
                var vTxtV = new float[numVTxt * vDim];
                Proj(slab, BlockLayout.VAttn2K_W, BlockLayout.VAttn2K_B, vTxtSpan, vTxtK, numVTxt);
                Proj(slab, BlockLayout.VAttn2V_W, BlockLayout.VAttn2V_B, vTxtSpan, vTxtV, numVTxt);
                RmsNormCpu(vQ, SliceF32(slab, BlockLayout.VAttn2NormQ), vTokens, vDim, Config.NormEps);
                RmsNormCpu(vTxtK, SliceF32(slab, BlockLayout.VAttn2NormK), numVTxt, vDim, Config.NormEps);
                AttentionCpu(vQ, vTxtK, vTxtV, vAttn, vHeads, vHeadDim, vTokens, numVTxt, vScale);
                Proj(slab, BlockLayout.VAttn2O_W, BlockLayout.VAttn2O_B, vAttn, vY, vTokens);
                VecAddCpu(vX, vY);
            }

            // 2b. Audio Text Cross-Attention
            if (numATxt > 0)
            {
                RmsNormCopyCpu(aX, aY, onesA, aFrames, aDim, Config.NormEps);
                Proj(slab, BlockLayout.AAttn2Q_W, BlockLayout.AAttn2Q_B, aY, aQ, aFrames);
                var aTxtK = new float[numATxt * aDim];
                var aTxtV = new float[numATxt * aDim];
                Proj(slab, BlockLayout.AAttn2K_W, BlockLayout.AAttn2K_B, aTxtSpan, aTxtK, numATxt);
                Proj(slab, BlockLayout.AAttn2V_W, BlockLayout.AAttn2V_B, aTxtSpan, aTxtV, numATxt);
                RmsNormCpu(aQ, SliceF32(slab, BlockLayout.AAttn2NormQ), aFrames, aDim, Config.NormEps);
                RmsNormCpu(aTxtK, SliceF32(slab, BlockLayout.AAttn2NormK), numATxt, aDim, Config.NormEps);
                AttentionCpu(aQ, aTxtK, aTxtV, aAttn, aHeads, aHeadDim, aFrames, numATxt, aScale);
                Proj(slab, BlockLayout.AAttn2O_W, BlockLayout.AAttn2O_B, aAttn, aY, aFrames);
                VecAddCpu(aX, aY);
            }

            // 3. Bidirectional Audio <-> Video Cross-Modal Attention (snapshot pre-update vX/aX)
            RmsNormCopyCpu(vX, vY, onesV, vTokens, vDim, Config.NormEps);
            RmsNormCopyCpu(aX, aY, onesA, aFrames, aDim, Config.NormEps);

            // Audio -> Video
            Proj(slab, BlockLayout.A2VQ_W, BlockLayout.A2VQ_B, vY, cmVQ, vTokens);
            Proj(slab, BlockLayout.A2VK_W, BlockLayout.A2VK_B, aY, cmAK, aFrames);
            Proj(slab, BlockLayout.A2VV_W, BlockLayout.A2VV_B, aY, cmAV, aFrames);
            RmsNormCpu(cmVQ, SliceF32(slab, BlockLayout.A2VNormQ), vTokens, aDim, Config.NormEps);
            RmsNormCpu(cmAK, SliceF32(slab, BlockLayout.A2VNormK), aFrames, aDim, Config.NormEps);
            AttentionCpu(cmVQ, cmAK, cmAV, cmVAttn, aHeads, aHeadDim, vTokens, aFrames, aScale);
            Proj(slab, BlockLayout.A2VO_W, BlockLayout.A2VO_B, cmVAttn, vQ, vTokens);

            // Video -> Audio
            Proj(slab, BlockLayout.V2AQ_W, BlockLayout.V2AQ_B, aY, cmAQ, aFrames);
            Proj(slab, BlockLayout.V2AK_W, BlockLayout.V2AK_B, vY, cmVK, vTokens);
            Proj(slab, BlockLayout.V2AV_W, BlockLayout.V2AV_B, vY, cmVV, vTokens);
            RmsNormCpu(cmAQ, SliceF32(slab, BlockLayout.V2ANormQ), aFrames, aDim, Config.NormEps);
            RmsNormCpu(cmVK, SliceF32(slab, BlockLayout.V2ANormK), vTokens, aDim, Config.NormEps);
            AttentionCpu(cmAQ, cmVK, cmVV, cmAAttn, aHeads, aHeadDim, aFrames, vTokens, aScale);
            Proj(slab, BlockLayout.V2AO_W, BlockLayout.V2AO_B, cmAAttn, aQ, aFrames);

            VecAddCpu(vX, vQ);
            VecAddCpu(aX, aQ);

            // 4a. Video FFN
            AdaLnCpu(vX, vY, vMod.Slice(3 * vDim, vDim), vMod.Slice(4 * vDim, vDim), timeBias, vTokens, vDim, Config.NormEps);
            Proj(slab, BlockLayout.VFf0_W, BlockLayout.VFf0_B, vY, vFfn, vTokens);
            GeluApproxInPlaceCpu(vFfn);
            Proj(slab, BlockLayout.VFf2_W, BlockLayout.VFf2_B, vFfn, vY, vTokens);
            ResidualGatedCpu(vX, vY, vMod.Slice(5 * vDim, vDim), vTokens, vDim);

            // 4b. Audio FFN
            AdaLnCpu(aX, aY, aMod.Slice(3 * aDim, aDim), aMod.Slice(4 * aDim, aDim), timeBias, aFrames, aDim, Config.NormEps);
            Proj(slab, BlockLayout.AFf0_W, BlockLayout.AFf0_B, aY, aFfn, aFrames);
            GeluApproxInPlaceCpu(aFfn);
            Proj(slab, BlockLayout.AFf2_W, BlockLayout.AFf2_B, aFfn, aY, aFrames);
            ResidualGatedCpu(aX, aY, aMod.Slice(5 * aDim, aDim), aFrames, aDim);
        }
    }

    private void Proj(ReadOnlySpan<byte> slab, Ltx2SlabTensorSlice wSlice, Ltx2SlabTensorSlice bSlice, ReadOnlySpan<float> x, Span<float> y, int batch)
    {
        Ltx2WeightQuantizer.MatMulQuantizedCpu(
            WeightPrecision,
            slab.Slice(wSlice.Offset, wSlice.ByteLength),
            SliceF32(slab, bSlice),
            x,
            y,
            wSlice.Cols,
            wSlice.Rows,
            batch);
    }

    private static ReadOnlySpan<float> SliceF32(ReadOnlySpan<byte> slab, Ltx2SlabTensorSlice slice)
        => MemoryMarshal.Cast<byte, float>(slab.Slice(slice.Offset, slice.ByteLength));

    private static void MatMulF32Cpu(ReadOnlySpan<float> w, ReadOnlySpan<float> b, ReadOnlySpan<float> x, Span<float> y, int cols, int rows, int batch)
    {
        for (int t = 0; t < batch; t++)
        {
            int xOff = t * cols;
            int yOff = t * rows;
            for (int r = 0; r < rows; r++)
            {
                int wOff = r * cols;
                float sum = b.IsEmpty ? 0f : b[r];
                for (int c = 0; c < cols; c++)
                    sum += x[xOff + c] * w[wOff + c];
                y[yOff + r] = sum;
            }
        }
    }

    private static void AdaLnCpu(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> shift, ReadOnlySpan<float> scale, float timeBias, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            float mean = 0f;
            for (int c = 0; c < dim; c++) mean += x[off + c];
            mean /= dim;
            float var = 0f;
            for (int c = 0; c < dim; c++)
            {
                float d = x[off + c] - mean;
                var += d * d;
            }
            float invStd = 1f / MathF.Sqrt(var / dim + eps);
            for (int c = 0; c < dim; c++)
                y[off + c] = (x[off + c] - mean) * invStd * (1f + scale[c] + timeBias) + shift[c];
        }
    }

    private static void ApplyFinalNormInPlace(Span<float> x, int tokens, int dim, ReadOnlySpan<float> scaleShift, float timeBias)
    {
        ReadOnlySpan<float> shift = scaleShift[..dim];
        ReadOnlySpan<float> scale = scaleShift.Slice(dim, dim);
        var tmp = new float[x.Length];
        AdaLnCpu(x, tmp, shift, scale, timeBias, tokens, dim, 1e-6f);
        tmp.CopyTo(x);
    }

    private static void RmsNormCpu(Span<float> x, ReadOnlySpan<float> w, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            float ss = 0f;
            for (int c = 0; c < dim; c++)
                ss += x[off + c] * x[off + c];
            float inv = 1f / MathF.Sqrt(ss / dim + eps);
            for (int c = 0; c < dim; c++)
                x[off + c] *= inv * w[c];
        }
    }

    private static void RmsNormCopyCpu(ReadOnlySpan<float> x, Span<float> dst, ReadOnlySpan<float> w, int tokens, int dim, float eps)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            float ss = 0f;
            for (int c = 0; c < dim; c++)
                ss += x[off + c] * x[off + c];
            float inv = 1f / MathF.Sqrt(ss / dim + eps);
            for (int c = 0; c < dim; c++)
                dst[off + c] = x[off + c] * inv * w[c];
        }
    }

    private static void AttentionCpu(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> dst,
        int heads,
        int headDim,
        int qTokens,
        int kvTokens,
        float scale)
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
                    for (int d = 0; d < headDim; d++)
                        dot += q[qh + d] * k[kh + d];
                    float s = dot * scale;
                    scores[kt] = s;
                    if (s > maxScore) maxScore = s;
                }
                float sumExp = 0f;
                for (int kt = 0; kt < kvTokens; kt++)
                {
                    float e = MathF.Exp(scores[kt] - maxScore);
                    scores[kt] = e;
                    sumExp += e;
                }
                float invSum = sumExp > 0f ? 1f / sumExp : 0f;
                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0f;
                    for (int kt = 0; kt < kvTokens; kt++)
                        acc += scores[kt] * v[kt * dim + h * headDim + d];
                    dst[qh + d] = acc * invSum;
                }
            }
        }
    }

    private static void GeluApproxInPlaceCpu(Span<float> x)
    {
        const float k = 0.7978845608f; // sqrt(2/pi)
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            float inner = k * (v + 0.044715f * v * v * v);
            x[i] = 0.5f * v * (1f + MathF.Tanh(inner));
        }
    }

    private static void ResidualGatedCpu(Span<float> x, ReadOnlySpan<float> update, ReadOnlySpan<float> gate, int tokens, int dim)
    {
        for (int t = 0; t < tokens; t++)
        {
            int off = t * dim;
            for (int c = 0; c < dim; c++)
                x[off + c] += update[off + c] * gate[c];
        }
    }

    private static void VecAddCpu(Span<float> target, ReadOnlySpan<float> src)
    {
        for (int i = 0; i < target.Length; i++)
            target[i] += src[i];
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        DisposeGpu();
    }
}
