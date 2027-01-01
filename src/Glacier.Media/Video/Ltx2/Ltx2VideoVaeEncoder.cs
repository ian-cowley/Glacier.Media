namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

/// <summary>
/// Pure .NET 10 real-weight <c>AutoencoderKLLTX2Video</c> 3D causal encoder
/// (<c>vae/diffusion_pytorch_model.safetensors</c>, all 94 <c>encoder.*</c> tensors)
/// enabling native LTX-2 Image-to-Video (I2V) and First/Last-Frame (FLF2V) conditioning.
/// Matches diffusers <c>vae_ltx2.py</c> (<c>LTX2VideoEncoder3d</c>):
/// <list type="bullet">
/// <item>Patchify order <c>permute(0, 1, 3, 7, 5, 2, 4, 6)</c> (<c>patch_size=4, patch_size_t=1</c>).</item>
/// <item><c>encoder_causal=true</c> temporal padding and <c>encoder_spatial_padding_mode="zeros"</c>.</item>
/// <item>4 down blocks with exact <c>LTX2VideoDownsampler3d</c> frame-0 replication, space-to-depth, and group-mean residual.</item>
/// <item>2 mid-block resnets at 2048 ch, <c>PerChannelRMSNorm(1e-6)</c> + <c>SiLU</c>, <c>conv_out</c> (2048 -&gt; 129), first 128 mean channels.</item>
/// <item>Normalized via <c>(z - latents_mean) / latents_std * scaling_factor</c> into <c>[vFrames, vH, vW, 128]</c>.</item>
/// </list>
/// Uses GPU <c>conv3d_im2col_f32</c> / <c>conv3d_scatter_ch_first_f32</c> / <c>per_channel_rmsnorm_silu_f32</c>
/// when available (CUDA / HIP / Metal), with pure CPU SIMD fallback.
/// </summary>
public sealed unsafe class Ltx2RealVideoVaeEncoder : IDisposable
{
    private readonly float[] _latentsMean;
    private readonly float[] _latentsStd;
    private readonly float _scalingFactor;
    private readonly int _patchSize;
    private readonly int _patchSizeT;
    private readonly int _latentChannels;
    private readonly float _normEps;

    private readonly Conv3dLayer _convIn;
    private readonly DownBlock3d[] _downBlocks;
    private readonly ResBlock3d[] _midBlocks;
    private readonly Conv3dLayer _convOut;

    private MediaGpuRuntime? _gpu;
    private IntPtr _fnIm2Col;
    private IntPtr _fnScatter;
    private IntPtr _fnNormSilu;
    private IntPtr _fnRep0;
    private IntPtr _fnDown3d;
    private IntPtr _fnVecAdd;
    private IntPtr _fnConv3dImplicit;
    private IntPtr _fnNormSiluNhwcF16;
    private IntPtr _fnF32ToF16;
    private IntPtr _fnRep0Nhwc;
    private IntPtr _fnDown3dNhwc;
    private IntPtr _computeStream;
    private readonly Dictionary<Conv3dLayer, (IntPtr DW, IntPtr DB)> _gpuWeightCache = new();
    private long _gpuWeightCacheBytes;
    private long _gpuWeightCacheBudgetBytes = -1;

    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;
    private Ltx2MetalKernels? _metalLtx;
    private int _activeMetalWeightBuffers;
    private bool _disposed;

    public bool HasTrainedWeights { get; }
    public bool IsGpuAccelerated => _gpu != null || _metalCtx != null;
    public bool IsMetalAccelerated => _metalCtx != null && _metalInf != null && _metalLtx != null;
    public bool IsGpuImplicitGemmActive => _gpu != null
        && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM"), "1", StringComparison.Ordinal)
        && _fnConv3dImplicit != IntPtr.Zero
        && _fnNormSiluNhwcF16 != IntPtr.Zero
        && _fnF32ToF16 != IntPtr.Zero
        && _fnRep0Nhwc != IntPtr.Zero
        && _fnDown3dNhwc != IntPtr.Zero;
    public bool IsGpuIm2ColActive => IsGpuImplicitGemmActive || (_gpu != null && _fnIm2Col != IntPtr.Zero && _fnScatter != IntPtr.Zero) || IsMetalAccelerated;
    public bool IsFullGpuResidentActive => IsGpuImplicitGemmActive || (_gpu != null && _fnIm2Col != IntPtr.Zero && _fnScatter != IntPtr.Zero && _fnNormSilu != IntPtr.Zero && _fnRep0 != IntPtr.Zero && _fnDown3d != IntPtr.Zero && _fnVecAdd != IntPtr.Zero) || IsMetalAccelerated;

    private sealed record Conv3dLayer(float[]? W, byte[]? WQ8, float[] B, int OutC, int InC, ushort[]? WF16TapOutIn = null);
    private sealed record ResBlock3d(Conv3dLayer Conv1, Conv3dLayer Conv2);
    private sealed record DownBlock3d(ResBlock3d[] Resnets, Conv3dLayer DownsamplerConv, int St, int Sy, int Sx, int TargetOutC);

    private Ltx2RealVideoVaeEncoder(
        float[] latentsMean, float[] latentsStd, float scalingFactor, int patchSize, int patchSizeT,
        int latentChannels, float normEps,
        Conv3dLayer convIn, DownBlock3d[] downBlocks, ResBlock3d[] midBlocks, Conv3dLayer convOut,
        MediaGpuRuntime? gpu, bool hasTrainedWeights,
        MetalContext? metalCtx = null, MetalInferenceKernels? metalInf = null, Ltx2MetalKernels? metalLtx = null)
    {
        _latentsMean = latentsMean;
        _latentsStd = latentsStd;
        _scalingFactor = scalingFactor;
        _patchSize = patchSize;
        _patchSizeT = patchSizeT;
        _latentChannels = latentChannels;
        _normEps = normEps;
        _convIn = convIn;
        _downBlocks = downBlocks;
        _midBlocks = midBlocks;
        _convOut = convOut;
        _gpu = gpu;
        _metalCtx = metalCtx;
        _metalInf = metalInf;
        _metalLtx = metalLtx;
        HasTrainedWeights = hasTrainedWeights;

        if (_gpu != null)
        {
            _fnIm2Col = _gpu.TryGetFunction("conv3d_im2col_f32");
            _fnScatter = _gpu.TryGetFunction("conv3d_scatter_ch_first_f32");
            _fnNormSilu = _gpu.TryGetFunction("per_channel_rmsnorm_silu_f32");
            _fnRep0 = _gpu.TryGetFunction("vae_replicate_first_frame_f32");
            _fnDown3d = _gpu.TryGetFunction("vae_downsample3d_residual_f32");
            _fnVecAdd = _gpu.TryGetFunction("vec_add_kernel");
            _fnConv3dImplicit = _gpu.TryGetFunction("conv3d_k3_implicit_f16_mma");
            _fnNormSiluNhwcF16 = _gpu.TryGetFunction("per_channel_rmsnorm_silu_nhwc_f32_to_f16");
            _fnF32ToF16 = _gpu.TryGetFunction("f32_to_f16_batch");
            _fnRep0Nhwc = _gpu.TryGetFunction("vae_replicate_first_frame_nhwc_f32");
            _fnDown3dNhwc = _gpu.TryGetFunction("vae_downsample3d_residual_nhwc_f32");
            if (_gpu.Driver.StreamCreate(out IntPtr stream, 1u) == 0)
                _computeStream = stream;
        }
    }

    private static bool SupportsImplicitGemm(MediaGpuRuntime? gpu) =>
        gpu != null
        && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM"), "1", StringComparison.Ordinal)
        && gpu.TryGetFunction("conv3d_k3_implicit_f16_mma") != IntPtr.Zero
        && gpu.TryGetFunction("per_channel_rmsnorm_silu_nhwc_f32_to_f16") != IntPtr.Zero
        && gpu.TryGetFunction("f32_to_f16_batch") != IntPtr.Zero
        && gpu.TryGetFunction("vae_replicate_first_frame_nhwc_f32") != IntPtr.Zero
        && gpu.TryGetFunction("vae_downsample3d_residual_nhwc_f32") != IntPtr.Zero;

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (MetalContext? Ctx, MetalInferenceKernels? Inf, Ltx2MetalKernels? Ltx) TryInitMetal()
    {
        if (!OperatingSystem.IsMacOS()) return (null, null, null);
        MetalContext? ctx = null; MetalInferenceKernels? inf = null; Ltx2MetalKernels? ltx = null;
        try
        {
            if (!MetalContext.IsSupported) return (null, null, null);
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            ltx = new Ltx2MetalKernels(ctx);
            return (ctx, inf, ltx);
        }
        catch
        {
            ltx?.Dispose(); inf?.Dispose(); ctx?.Dispose();
            return (null, null, null);
        }
    }

    public static Ltx2RealVideoVaeEncoder LoadFromDirectory(
        string vaeDir,
        Ltx2VideoVaeConfig? config = null,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(vaeDir);
        if (!Directory.Exists(vaeDir))
            throw new DirectoryNotFoundException($"LTX-2 VAE directory not found: '{vaeDir}'.");

        var cfg = config ?? new Ltx2VideoVaeConfig();
        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);
        MetalContext? metalCtx = null; MetalInferenceKernels? metalInf = null; Ltx2MetalKernels? metalLtx = null;
        if (gpu == null && (devicePreference == MediaDevicePreference.Metal || (devicePreference == MediaDevicePreference.Auto && OperatingSystem.IsMacOS())))
            (metalCtx, metalInf, metalLtx) = TryInitMetal();

        bool useImplicitGpu = SupportsImplicitGemm(gpu);
        bool useQ8Gpu = (!useImplicitGpu && gpu != null && gpu.SupportsGpuMatMul(GgufType.Q8_0)) || metalCtx != null;

        using var store = ShardedSafetensorsStore.Open(vaeDir);

        Conv3dLayer LoadC3(string prefix)
        {
            var wi = store.GetTensorInfo(prefix + ".weight");
            int outC = (int)wi.Shape[0];
            int inC = (int)wi.Shape[1];
            int kCols = inC * 27;
            float[] wF32 = store.ReadAsFloat32Array(prefix + ".weight");
            float[] b = store.ReadAsFloat32Array(prefix + ".bias");
            if (useImplicitGpu)
                return new Conv3dLayer(null, null, b, outC, inC, Ltx2RealVideoVaeDecoder.PackWeightsF16TapOutIn(wF32, outC, inC));
            if (useQ8Gpu && (kCols % Ltx2WeightQuantizer.BlockSize) == 0)
            {
                var q8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(outC, kCols, Ltx2WeightPrecision.Q8_0)];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0Parallel(wF32, q8, outC, kCols);
                return new Conv3dLayer(null, q8, b, outC, inC);
            }
            return new Conv3dLayer(wF32, null, b, outC, inC);
        }

        ResBlock3d LoadR3(string prefix) => new(LoadC3(prefix + ".conv1.conv"), LoadC3(prefix + ".conv2.conv"));

        float[] mean = store.ReadAsFloat32Array("latents_mean");
        float[] std = store.ReadAsFloat32Array("latents_std");

        var convIn = LoadC3("encoder.conv_in.conv");

        int[] layersPerBlock = [4, 6, 6, 2];
        int[] blockOutCh = [256, 512, 1024, 2048];
        (int St, int Sy, int Sx)[] strides =
        [
            (1, 2, 2), // spatial
            (2, 1, 1), // temporal
            (2, 2, 2), // spatiotemporal
            (2, 2, 2), // spatiotemporal
        ];

        var downs = new DownBlock3d[4];
        for (int b = 0; b < 4; b++)
        {
            var res = new ResBlock3d[layersPerBlock[b]];
            for (int r = 0; r < res.Length; r++)
                res[r] = LoadR3($"encoder.down_blocks.{b}.resnets.{r}");
            var dsConv = LoadC3($"encoder.down_blocks.{b}.downsamplers.0.conv.conv");
            downs[b] = new DownBlock3d(res, dsConv, strides[b].St, strides[b].Sy, strides[b].Sx, blockOutCh[b]);
        }

        var mids = new ResBlock3d[2];
        for (int i = 0; i < 2; i++)
            mids[i] = LoadR3($"encoder.mid_block.resnets.{i}");

        var convOut = LoadC3("encoder.conv_out.conv");

        return new Ltx2RealVideoVaeEncoder(
            mean, std, cfg.ScalingFactor, cfg.PatchSize, cfg.PatchSizeT,
            latentChannels: 128, normEps: 1e-6f,
            convIn, downs, mids, convOut, gpu, hasTrainedWeights: true,
            metalCtx, metalInf, metalLtx);
    }

    /// <summary>
    /// Creates a lightweight deterministic encoder for unit/parity tests without external weights.
    /// </summary>
    public static Ltx2RealVideoVaeEncoder CreateSyntheticForTest(
        int latentChannels = 16,
        int patchSize = 4,
        int patchSizeT = 1,
        MediaDevicePreference devicePreference = MediaDevicePreference.Cpu,
        int seed = 101)
    {
        var rng = new Random(seed);
        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);
        MetalContext? metalCtx = null; MetalInferenceKernels? metalInf = null; Ltx2MetalKernels? metalLtx = null;
        if (gpu == null && (devicePreference == MediaDevicePreference.Metal || (devicePreference == MediaDevicePreference.Auto && OperatingSystem.IsMacOS())))
            (metalCtx, metalInf, metalLtx) = TryInitMetal();
        bool useImplicitGpu = SupportsImplicitGemm(gpu);
        bool useQ8 = (!useImplicitGpu && gpu != null && gpu.SupportsGpuMatMul(GgufType.Q8_0)) || metalCtx != null;

        Conv3dLayer MakeConv(int outC, int inC, bool q8Flag)
        {
            int kCols = inC * 27;
            var w = new float[outC * kCols];
            float scale = 0.25f / MathF.Sqrt(Math.Max(1, kCols));
            for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            var b = new float[outC];
            if (useImplicitGpu)
                return new Conv3dLayer(null, null, b, outC, inC, Ltx2RealVideoVaeDecoder.PackWeightsF16TapOutIn(w, outC, inC));
            if (q8Flag && (kCols % Ltx2WeightQuantizer.BlockSize) == 0)
            {
                var q8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(outC, kCols, Ltx2WeightPrecision.Q8_0)];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(w, q8, outC, kCols);
                return new Conv3dLayer(null, q8, b, outC, inC);
            }
            return new Conv3dLayer(w, null, b, outC, inC);
        }

        int c0 = 3 * patchSizeT * patchSize * patchSize; // 48
        int c1 = 16;
        var mean = new float[latentChannels];
        var std = new float[latentChannels];
        Array.Fill(std, 1.0f);

        var convIn = MakeConv(c1, c0, useQ8);
        // Mirror LTX-2 4x stride progression (spatial 2x, temporal 2x, st 2x, st 2x) => total 1x8x32x32
        var downs = new DownBlock3d[]
        {
            new([new(MakeConv(c1, c1, useQ8), MakeConv(c1, c1, useQ8))], MakeConv(c1 / 2, c1, useQ8), 1, 2, 2, c1 * 2),
            new([new(MakeConv(c1 * 2, c1 * 2, useQ8), MakeConv(c1 * 2, c1 * 2, useQ8))], MakeConv(c1 * 2, c1 * 2, useQ8), 2, 1, 1, c1 * 2),
            new([new(MakeConv(c1 * 2, c1 * 2, useQ8), MakeConv(c1 * 2, c1 * 2, useQ8))], MakeConv(c1 / 2, c1 * 2, useQ8), 2, 2, 2, c1 * 2),
            new([new(MakeConv(c1 * 2, c1 * 2, useQ8), MakeConv(c1 * 2, c1 * 2, useQ8))], MakeConv(c1 / 2, c1 * 2, useQ8), 2, 2, 2, c1 * 2),
        };
        var mids = new ResBlock3d[]
        {
            new(MakeConv(c1 * 2, c1 * 2, useQ8), MakeConv(c1 * 2, c1 * 2, useQ8))
        };
        var convOut = MakeConv(latentChannels + 1, c1 * 2, useQ8);

        return new Ltx2RealVideoVaeEncoder(
            mean, std, 1.0f, patchSize, patchSizeT, latentChannels, 1e-6f,
            convIn, downs, mids, convOut, gpu, hasTrainedWeights: false,
            metalCtx, metalInf, metalLtx);
    }

    /// <summary>
    /// Encodes a single 24-bit RGB image (<c>[height, width, 3]</c>) into a 1-frame normalized latent
    /// <c>[1, height/32, width/32, latentChannels]</c> for LTX-2 Image-to-Video conditioning.
    /// </summary>
    public (float[] LatentTHWC, int LatT, int LatH, int LatW) EncodeImage(
        ReadOnlySpan<byte> rgb24,
        int width,
        int height)
    {
        return EncodeFrames([rgb24.ToArray()], width, height);
    }

    /// <summary>
    /// Encodes one or more 24-bit RGB frames into normalized LTX-2 video latents <c>[latT, latH, latW, latentChannels]</c>.
    /// </summary>
    public (float[] LatentTHWC, int LatT, int LatH, int LatW) EncodeFrames(
        IReadOnlyList<byte[]> rgbFrames,
        int width,
        int height)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(rgbFrames);
        if (rgbFrames.Count == 0)
            throw new ArgumentException("At least one RGB frame is required.", nameof(rgbFrames));

        int p = _patchSize;
        int pt = _patchSizeT;
        int t = rgbFrames.Count / pt;
        int h = height / p;
        int w = width / p;
        int inC = 3 * pt * p * p; // 48
        int totalN = t * h * w;

        // Fast NHWC zero-im2col Implicit-GEMM path (zero channel transpose on input & output!)
        if (IsGpuImplicitGemmActive && _convIn.WF16TapOutIn != null)
        {
            var featNhwc = new float[checked(totalN * inC)];
            Parallel.For(0, t, ti =>
            {
                for (int pti = 0; pti < pt; pti++)
                {
                    byte[] rgb = rgbFrames[ti * pt + pti];
                    for (int yi = 0; yi < h; yi++)
                    {
                        for (int py = 0; py < p; py++)
                        {
                            int sy = yi * p + py;
                            for (int xi = 0; xi < w; xi++)
                            {
                                for (int px = 0; px < p; px++)
                                {
                                    int sx = xi * p + px;
                                    int srcOff = (sy * width + sx) * 3;
                                    int posBase = ((ti * h + yi) * w + xi) * inC;
                                    for (int oc = 0; oc < 3; oc++)
                                    {
                                        int dstCh = (((oc * pt) + pti) * p + px) * p + py;
                                        featNhwc[posBase + dstCh] = (rgb[srcOff + oc] / 255f) * 2f - 1f;
                                    }
                                }
                            }
                        }
                    }
                }
            });

            var (outFeatNhwc, outC, outT, outH, outW) = EncodeGpuResidentImplicit(featNhwc, inC, t, h, w);
            int latNImpl = outT * outH * outW;
            var outTHWCImpl = new float[checked(latNImpl * _latentChannels)];
            for (int pos = 0; pos < latNImpl; pos++)
            {
                int srcBase = pos * outC;
                int dstBase = pos * _latentChannels;
                for (int ch = 0; ch < _latentChannels; ch++)
                {
                    float v = outFeatNhwc[srcBase + ch];
                    outTHWCImpl[dstBase + ch] = (v - _latentsMean[ch]) / MathF.Max(1e-6f, _latentsStd[ch]) * _scalingFactor;
                }
            }
            return (outTHWCImpl, outT, outH, outW);
        }

        // 1. Normalize [0..255] -> [-1..1] and patchify matching vae_ltx2.py permute(0,1,3,7,5,2,4,6)
        var feat = new float[checked(inC * totalN)];
        Parallel.For(0, t, ti =>
        {
            for (int pti = 0; pti < pt; pti++)
            {
                byte[] rgb = rgbFrames[ti * pt + pti];
                for (int yi = 0; yi < h; yi++)
                {
                    for (int py = 0; py < p; py++)
                    {
                        int sy = yi * p + py;
                        for (int xi = 0; xi < w; xi++)
                        {
                            for (int px = 0; px < p; px++)
                            {
                                int sx = xi * p + px;
                                int srcOff = (sy * width + sx) * 3;
                                int pos = (ti * h + yi) * w + xi;
                                for (int oc = 0; oc < 3; oc++)
                                {
                                    int dstCh = (((oc * pt) + pti) * p + px) * p + py;
                                    feat[dstCh * totalN + pos] = (rgb[srcOff + oc] / 255f) * 2f - 1f;
                                }
                            }
                        }
                    }
                }
            }
        });

        int c = inC;
        if (_gpu != null && _fnIm2Col != IntPtr.Zero && _fnScatter != IntPtr.Zero &&
            _fnNormSilu != IntPtr.Zero && _fnRep0 != IntPtr.Zero && _fnDown3d != IntPtr.Zero && _fnVecAdd != IntPtr.Zero)
        {
            (feat, c, t, h, w) = EncodeGpuResident(feat, c, t, h, w);
        }
        else if (IsMetalAccelerated)
        {
            (feat, c, t, h, w) = EncodeMetalResident(feat, c, t, h, w);
        }
        else
        {
            (feat, c) = Conv3dK3(feat, c, t, h, w, _convIn);

            foreach (var db in _downBlocks)
            {
                foreach (var rb in db.Resnets)
                    feat = ApplyRes3d(feat, c, t, h, w, rb);
                (feat, c, t, h, w) = Downsample3dResidual(feat, c, t, h, w, db);
            }

            foreach (var rb in _midBlocks)
                feat = ApplyRes3d(feat, c, t, h, w, rb);

            PerChannelRmsNormInPlace(feat, c, t, h, w, _normEps, applySilu: true);
            (feat, c) = Conv3dK3(feat, c, t, h, w, _convOut);
        }

        // 2. First latentChannels are mean; normalize & transpose [C, T, H, W] -> [T, H, W, C]
        int latN = t * h * w;
        var outTHWC = new float[checked(latN * _latentChannels)];
        for (int pos = 0; pos < latN; pos++)
        {
            int dstBase = pos * _latentChannels;
            for (int ch = 0; ch < _latentChannels; ch++)
            {
                float v = feat[ch * latN + pos];
                outTHWC[dstBase + ch] = (v - _latentsMean[ch]) / MathF.Max(1e-6f, _latentsStd[ch]) * _scalingFactor;
            }
        }

        return (outTHWC, t, h, w);
    }

    private float[] ApplyRes3d(float[] x, int c, int t, int h, int w, ResBlock3d rb)
    {
        var tmp = (float[])x.Clone();
        PerChannelRmsNormInPlace(tmp, c, t, h, w, _normEps, applySilu: true);
        var (y, c1) = Conv3dK3(tmp, c, t, h, w, rb.Conv1);
        PerChannelRmsNormInPlace(y, c1, t, h, w, _normEps, applySilu: true);
        var (z, _) = Conv3dK3(y, c1, t, h, w, rb.Conv2);
        for (int i = 0; i < z.Length; i++) z[i] += x[i];
        return z;
    }

    private (float[] Out, int OutC, int OutT, int OutH, int OutW) Downsample3dResidual(
        float[] x, int inC, int t, int h, int w, DownBlock3d db)
    {
        int st = db.St, sy = db.Sy, sx = db.Sx;
        int padT = st - 1; // replicate first frame (st - 1) times per LTX2VideoDownsampler3d
        int pt = t + padT;
        int srcN = t * h * w;
        int padN = pt * h * w;

        // Replicate frame 0 when padT > 0
        float[] xp;
        if (padT > 0)
        {
            xp = new float[checked(inC * padN)];
            int hw = h * w;
            Parallel.For(0, inC, ch =>
            {
                int srcOff = ch * srcN;
                int dstOff = ch * padN;
                for (int r = 0; r < padT; r++)
                    Array.Copy(x, srcOff, xp, dstOff + r * hw, hw);
                Array.Copy(x, srcOff, xp, dstOff + padT * hw, srcN);
            });
        }
        else
        {
            xp = x;
        }

        int outT = pt / st;
        int outH = h / sy;
        int outW = w / sx;
        int outN = outT * outH * outW;
        int strideProd = st * sy * sx;
        int groupSize = (inC * strideProd) / db.TargetOutC;

        var (cx, convC) = Conv3dK3(xp, inC, pt, h, w, db.DownsamplerConv);
        var output = new float[checked(db.TargetOutC * outN)];

        // Space-to-depth permute(0, 1, 3, 5, 7, 2, 4, 6) + group-mean residual
        Parallel.For(0, db.TargetOutC, oc =>
        {
            int dstBase = oc * outN;
            int convIc = oc / strideProd;
            int rem = oc - convIc * strideProd;
            int dt = rem / (sy * sx);
            int rem2 = rem - dt * (sy * sx);
            int dy = rem2 / sx;
            int dx = rem2 - dy * sx;

            int resStart = oc * groupSize;
            for (int ti = 0; ti < outT; ti++)
            {
                int it = ti * st + dt;
                for (int yi = 0; yi < outH; yi++)
                {
                    int iy = yi * sy + dy;
                    for (int xi = 0; xi < outW; xi++)
                    {
                        int ix = xi * sx + dx;
                        int pos = (ti * outH + yi) * outW + xi;
                        float cv = convIc < convC ? cx[(convIc * padN) + (it * h + iy) * w + ix] : 0f;

                        float resSum = 0f;
                        for (int g = 0; g < groupSize; g++)
                        {
                            int rIdx = resStart + g;
                            int rIc = rIdx / strideProd;
                            int rRem = rIdx - rIc * strideProd;
                            int rDt = rRem / (sy * sx);
                            int rRem2 = rRem - rDt * (sy * sx);
                            int rDy = rRem2 / sx;
                            int rDx = rRem2 - rDy * sx;
                            resSum += xp[(rIc * padN) + ((ti * st + rDt) * h + (yi * sy + rDy)) * w + (xi * sx + rDx)];
                        }
                        output[dstBase + pos] = cv + (resSum / groupSize);
                    }
                }
            }
        });

        return (output, db.TargetOutC, outT, outH, outW);
    }

    private (float[] Out, int OutC) Conv3dK3(float[] x, int inC, int t, int h, int w, Conv3dLayer conv)
    {
        int outC = conv.OutC;
        int hw = h * w;
        int kCols = inC * 27;
        int totalN = t * hw;

        const long maxIm2ColFloats = 64L * 1024 * 1024;
        int chunkT = Math.Clamp((int)(maxIm2ColFloats / Math.Max(1L, (long)hw * kCols)), 1, Math.Max(1, t));
        int maxN = chunkT * hw;

        var y = new float[checked(outC * totalN)];
        bool useQ8 = _gpu != null && conv.WQ8 != null;
        bool useGpuIm2Col = IsGpuIm2ColActive;

        if (_gpu != null && useGpuIm2Col)
        {
            IntPtr dX = IntPtr.Zero, dY = IntPtr.Zero, dCol = IntPtr.Zero, dYNT = IntPtr.Zero, dW = IntPtr.Zero, dB = IntPtr.Zero;
            try
            {
                dX = _gpu.AllocateDevice((nuint)((long)x.Length * sizeof(float)));
                dY = _gpu.AllocateDevice((nuint)((long)y.Length * sizeof(float)));
                dCol = _gpu.AllocateDevice((nuint)((long)maxN * kCols * sizeof(float)));
                dYNT = _gpu.AllocateDevice((nuint)((long)maxN * outC * sizeof(float)));
                dB = _gpu.AllocateDevice((nuint)((long)outC * sizeof(float)));
                fixed (float* pX = x) _gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)x.Length * sizeof(float)));
                fixed (float* pB = conv.B) _gpu.CopyToDevice(dB, (IntPtr)pB, (nuint)((long)outC * sizeof(float)));

                if (useQ8)
                {
                    dW = _gpu.AllocateDevice((nuint)conv.WQ8!.Length);
                    fixed (byte* pW = conv.WQ8) _gpu.CopyToDevice(dW, (IntPtr)pW, (nuint)conv.WQ8.Length);
                }
                else
                {
                    dW = _gpu.AllocateDevice((nuint)((long)outC * kCols * sizeof(float)));
                    fixed (float* pW = conv.W!) _gpu.CopyToDevice(dW, (IntPtr)pW, (nuint)((long)outC * kCols * sizeof(float)));
                }

                void** imArgs = stackalloc void*[10];
                void** scArgs = stackalloc void*[6];
                for (int t0 = 0; t0 < t; t0 += chunkT)
                {
                    int tc = Math.Min(chunkT, t - t0);
                    int n = tc * hw;

                    int icArg = inC, tArg = t, hArg = h, wArg = w, t0Arg = t0, tcArg = tc, causArg = 1, refArg = 0;
                    imArgs[0] = &dX; imArgs[1] = &dCol; imArgs[2] = &icArg; imArgs[3] = &tArg; imArgs[4] = &hArg;
                    imArgs[5] = &wArg; imArgs[6] = &t0Arg; imArgs[7] = &tcArg; imArgs[8] = &causArg; imArgs[9] = &refArg;
                    long imTotal = (long)n * kCols;
                    _gpu.LaunchKernel(_fnIm2Col, (uint)((imTotal + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)imArgs, "conv3d_im2col_f32");

                    if (useQ8)
                        _gpu.LaunchMatMulBatch(GgufType.Q8_0, dW, dB, dCol, dYNT, kCols, outC, n, allowMmaQ8: true, allowWmma: false);
                    else
                        _gpu.LaunchMatMulBatch(GgufType.F32, dW, dB, dCol, dYNT, kCols, outC, n, allowMmaQ8: false, allowWmma: false);

                    int ocArg = outC, tnArg = totalN, offArg = t0 * hw, nArg = n;
                    scArgs[0] = &dYNT; scArgs[1] = &dY; scArgs[2] = &ocArg; scArgs[3] = &tnArg; scArgs[4] = &offArg; scArgs[5] = &nArg;
                    long scTotal = (long)n * outC;
                    _gpu.LaunchKernel(_fnScatter, (uint)((scTotal + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)scArgs, "conv3d_scatter_ch_first_f32");
                }

                _gpu.Driver.Synchronize();
                fixed (float* pY = y) _gpu.CopyToHost((IntPtr)pY, dY, (nuint)((long)y.Length * sizeof(float)));
                return (y, outC);
            }
            finally
            {
                if (dX != IntPtr.Zero) _gpu.FreeDevice(dX);
                if (dY != IntPtr.Zero) _gpu.FreeDevice(dY);
                if (dCol != IntPtr.Zero) _gpu.FreeDevice(dCol);
                if (dYNT != IntPtr.Zero) _gpu.FreeDevice(dYNT);
                if (dW != IntPtr.Zero) _gpu.FreeDevice(dW);
                if (dB != IntPtr.Zero) _gpu.FreeDevice(dB);
            }
        }

        // Pure CPU fallback (causal temporal, zero spatial pad)
        float[] wF32 = conv.W ?? DequantQ8(conv.WQ8!, outC, kCols);
        var col = new float[checked(maxN * kCols)];
        var yNT = new float[checked(maxN * outC)];
        for (int t0 = 0; t0 < t; t0 += chunkT)
        {
            int tc = Math.Min(chunkT, t - t0);
            int n = tc * hw;
            Parallel.For(0, tc, lt =>
            {
                int ti = t0 + lt;
                for (int yi = 0; yi < h; yi++)
                    for (int xi = 0; xi < w; xi++)
                    {
                        int rowBase = ((lt * h + yi) * w + xi) * kCols;
                        int idx = 0;
                        for (int ic = 0; ic < inC; ic++)
                        {
                            int cOff = ic * totalN;
                            for (int kt = -1; kt <= 1; kt++)
                            {
                                int it = Math.Max(0, ti + kt - 1);
                                int tOff = cOff + it * hw;
                                for (int ky = -1; ky <= 1; ky++)
                                    for (int kx = -1; kx <= 1; kx++)
                                    {
                                        int iy = yi + ky, ix = xi + kx;
                                        col[rowBase + idx++] = (iy < 0 || iy >= h || ix < 0 || ix >= w) ? 0f : x[tOff + iy * w + ix];
                                    }
                            }
                        }
                    }
            });

            Parallel.For(0, n, pos =>
            {
                int xBase = pos * kCols, yBase = pos * outC;
                for (int oc = 0; oc < outC; oc++)
                {
                    int wBase = oc * kCols;
                    float sum = conv.B[oc];
                    for (int k = 0; k < kCols; k++) sum += col[xBase + k] * wF32[wBase + k];
                    yNT[yBase + oc] = sum;
                }
            });

            int outOffT = t0 * hw;
            Parallel.For(0, outC, oc =>
            {
                int dstOff = oc * totalN + outOffT;
                for (int pos = 0; pos < n; pos++) y[dstOff + pos] = yNT[pos * outC + oc];
            });
        }
        return (y, outC);
    }

    private static float[] DequantQ8(byte[] q8, int rows, int cols)
    {
        var outF = new float[rows * cols];
        Ltx2WeightQuantizer.DequantizeQ8_0ToFloat(q8, outF, rows, cols);
        return outF;
    }

    private void PerChannelRmsNormInPlace(float[] x, int c, int t, int h, int w, float eps, bool applySilu)
    {
        int n = t * h * w;
        if (_gpu != null && _fnNormSilu != IntPtr.Zero)
        {
            nuint bytes = (nuint)((long)x.Length * sizeof(float));
            IntPtr dX = _gpu.AllocateDevice(bytes);
            try
            {
                fixed (float* pX = x) _gpu.CopyToDevice(dX, (IntPtr)pX, bytes);
                int cArg = c, nArg = n, sArg = applySilu ? 1 : 0;
                float eArg = eps;
                void** args = stackalloc void*[5] { &dX, &cArg, &nArg, &eArg, &sArg };
                _gpu.LaunchKernel(_fnNormSilu, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "per_channel_rmsnorm_silu_f32");
                _gpu.Driver.Synchronize();
                fixed (float* pX = x) _gpu.CopyToHost((IntPtr)pX, dX, bytes);
                return;
            }
            finally { _gpu.FreeDevice(dX); }
        }

        Parallel.For(0, n, pos =>
        {
            double sumSq = 0;
            for (int ch = 0; ch < c; ch++) { float v = x[ch * n + pos]; sumSq += (double)v * v; }
            float inv = 1f / MathF.Sqrt((float)(sumSq / c) + eps);
            for (int ch = 0; ch < c; ch++)
            {
                float v = x[ch * n + pos] * inv;
                x[ch * n + pos] = applySilu ? v / (1f + MathF.Exp(-v)) : v;
            }
        });
    }

    private (float[] Feat, int C, int T, int H, int W) EncodeGpuResident(float[] initFeat, int c, int t, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        const long maxIm2ColFloats = 32L * 1024 * 1024;
        IntPtr dCol = IntPtr.Zero, dYNT = IntPtr.Zero, dW = IntPtr.Zero, dB = IntPtr.Zero;
        nuint colCap = 0, yntCap = 0, wCap = 0, bCap = 0;

        IntPtr EnsureBuf(ref IntPtr ptr, ref nuint cap, nuint need)
        {
            if (cap < need)
            {
                if (ptr != IntPtr.Zero) gpu.FreeDevice(ptr);
                ptr = gpu.AllocateDevice(need);
                cap = need;
            }
            return ptr;
        }

        void NormSilu(IntPtr dX, int ch, int tt, int hh, int ww)
        {
            int n = tt * hh * ww, cA = ch, nA = n, sA = 1;
            float eA = _normEps;
            void** args = stackalloc void*[5] { &dX, &cA, &nA, &eA, &sA };
            gpu.LaunchKernel(_fnNormSilu, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "per_channel_rmsnorm_silu_f32");
        }

        IntPtr Conv3d(IntPtr dIn, int inC, int tt, int hh, int ww, Conv3dLayer conv)
        {
            int outC = conv.OutC, hw = hh * ww, kCols = inC * 27, totalN = tt * hw;
            int chunkT = Math.Clamp((int)(maxIm2ColFloats / Math.Max(1L, (long)hw * kCols)), 1, Math.Max(1, tt));
            int maxN = chunkT * hw;
            bool useQ8 = conv.WQ8 != null;

            IntPtr dOut = gpu.AllocateDevice((nuint)((long)outC * totalN * sizeof(float)));
            IntPtr colPtr = EnsureBuf(ref dCol, ref colCap, (nuint)((long)maxN * kCols * sizeof(float)));
            IntPtr yntPtr = EnsureBuf(ref dYNT, ref yntCap, (nuint)((long)maxN * outC * sizeof(float)));

            nuint bBytes = (nuint)((long)outC * sizeof(float));
            IntPtr bPtr = EnsureBuf(ref dB, ref bCap, bBytes);
            fixed (float* pb = conv.B) gpu.CopyToDevice(bPtr, (IntPtr)pb, bBytes);

            IntPtr wPtr;
            if (useQ8)
            {
                nuint wBytes = (nuint)conv.WQ8!.Length;
                wPtr = EnsureBuf(ref dW, ref wCap, wBytes);
                fixed (byte* pw = conv.WQ8) gpu.CopyToDevice(wPtr, (IntPtr)pw, wBytes);
            }
            else
            {
                nuint wBytes = (nuint)((long)outC * kCols * sizeof(float));
                wPtr = EnsureBuf(ref dW, ref wCap, wBytes);
                fixed (float* pw = conv.W!) gpu.CopyToDevice(wPtr, (IntPtr)pw, wBytes);
            }

            void** imArgs = stackalloc void*[10];
            void** scArgs = stackalloc void*[6];
            for (int t0 = 0; t0 < tt; t0 += chunkT)
            {
                int tc = Math.Min(chunkT, tt - t0), n = tc * hw;
                int icA = inC, tA = tt, hA = hh, wA = ww, t0A = t0, tcA = tc, causA = 1, refA = 0;
                imArgs[0] = &dIn; imArgs[1] = &colPtr; imArgs[2] = &icA; imArgs[3] = &tA; imArgs[4] = &hA;
                imArgs[5] = &wA; imArgs[6] = &t0A; imArgs[7] = &tcA; imArgs[8] = &causA; imArgs[9] = &refA;
                gpu.LaunchKernel(_fnIm2Col, (uint)(((long)n * kCols + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)imArgs, "conv3d_im2col_f32");

                gpu.LaunchMatMulBatch(useQ8 ? GgufType.Q8_0 : GgufType.F32, wPtr, bPtr, colPtr, yntPtr, kCols, outC, n, allowMmaQ8: useQ8, allowWmma: false);

                int ocA = outC, tnA = totalN, offA = t0 * hw, nA = n;
                scArgs[0] = &yntPtr; scArgs[1] = &dOut; scArgs[2] = &ocA; scArgs[3] = &tnA; scArgs[4] = &offA; scArgs[5] = &nA;
                gpu.LaunchKernel(_fnScatter, (uint)(((long)n * outC + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)scArgs, "conv3d_scatter_ch_first_f32");
            }
            return dOut;
        }

        IntPtr ApplyRes(IntPtr dX, int ch, int tt, int hh, int ww, ResBlock3d rb)
        {
            nuint bytes = (nuint)((long)ch * tt * hh * ww * sizeof(float));
            IntPtr dTmp = gpu.AllocateDevice(bytes);
            try
            {
                gpu.CopyDeviceToDevice(dTmp, dX, bytes, "DtoD(encResClone)");
                NormSilu(dTmp, ch, tt, hh, ww);
                IntPtr dY = Conv3d(dTmp, ch, tt, hh, ww, rb.Conv1);
                gpu.FreeDevice(dTmp); dTmp = IntPtr.Zero;
                try
                {
                    NormSilu(dY, rb.Conv1.OutC, tt, hh, ww);
                    IntPtr dZ = Conv3d(dY, rb.Conv1.OutC, tt, hh, ww, rb.Conv2);
                    gpu.FreeDevice(dY); dY = IntPtr.Zero;
                    int cnt = checked(ch * tt * hh * ww);
                    void** addArgs = stackalloc void*[3] { &dZ, &dX, &cnt };
                    gpu.LaunchKernel(_fnVecAdd, (uint)((cnt + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)addArgs, "vec_add_kernel");
                    return dZ;
                }
                finally { if (dY != IntPtr.Zero) gpu.FreeDevice(dY); }
            }
            finally { if (dTmp != IntPtr.Zero) gpu.FreeDevice(dTmp); }
        }

        nuint initBytes = (nuint)((long)initFeat.Length * sizeof(float));
        IntPtr dFeat = gpu.AllocateDevice(initBytes);
        fixed (float* pf = initFeat) gpu.CopyToDevice(dFeat, (IntPtr)pf, initBytes);
        try
        {
            IntPtr dNext = Conv3d(dFeat, c, t, h, w, _convIn);
            gpu.FreeDevice(dFeat); dFeat = dNext; c = _convIn.OutC;

            foreach (var db in _downBlocks)
            {
                foreach (var rb in db.Resnets)
                {
                    dNext = ApplyRes(dFeat, c, t, h, w, rb);
                    gpu.FreeDevice(dFeat); dFeat = dNext;
                }

                int padT = db.St - 1, pt = t + padT, hw = h * w;
                IntPtr dXp = dFeat;
                bool ownsXp = false;
                if (padT > 0)
                {
                    dXp = gpu.AllocateDevice((nuint)((long)c * pt * hw * sizeof(float)));
                    ownsXp = true;
                    LaunchReplicateFirstFrame(gpu, _fnRep0, dFeat, dXp, c, t, hw, padT);
                }
                IntPtr dCx;
                try { dCx = Conv3d(dXp, c, pt, h, w, db.DownsamplerConv); }
                finally { if (ownsXp) gpu.FreeDevice(dXp); }

                int outT = pt / db.St, outH = h / db.Sy, outW = w / db.Sx;
                IntPtr dDown = gpu.AllocateDevice((nuint)((long)db.TargetOutC * outT * outH * outW * sizeof(float)));
                try
                {
                    LaunchDownsample3d(gpu, _fnDown3d, dCx, dFeat, dDown, db.DownsamplerConv.OutC, c, db.TargetOutC, t, h, w, db.St, db.Sy, db.Sx);
                }
                finally { gpu.FreeDevice(dCx); }
                gpu.FreeDevice(dFeat); dFeat = dDown; c = db.TargetOutC; t = outT; h = outH; w = outW;
            }

            foreach (var rb in _midBlocks)
            {
                dNext = ApplyRes(dFeat, c, t, h, w, rb);
                gpu.FreeDevice(dFeat); dFeat = dNext;
            }

            NormSilu(dFeat, c, t, h, w);
            dNext = Conv3d(dFeat, c, t, h, w, _convOut);
            gpu.FreeDevice(dFeat); dFeat = dNext; c = _convOut.OutC;

            var outHost = new float[checked(c * t * h * w)];
            gpu.Synchronize();
            fixed (float* po = outHost) gpu.CopyToHost((IntPtr)po, dFeat, (nuint)((long)outHost.Length * sizeof(float)));
            return (outHost, c, t, h, w);
        }
        finally
        {
            if (dFeat != IntPtr.Zero) gpu.FreeDevice(dFeat);
            if (dCol != IntPtr.Zero) gpu.FreeDevice(dCol);
            if (dYNT != IntPtr.Zero) gpu.FreeDevice(dYNT);
            if (dW != IntPtr.Zero) gpu.FreeDevice(dW);
            if (dB != IntPtr.Zero) gpu.FreeDevice(dB);
        }
    }

    private static void LaunchReplicateFirstFrame(MediaGpuRuntime gpu, IntPtr fn, IntPtr dX, IntPtr dXp, int inC, int t, int hw, int padT)
    {
        long repTot = (long)inC * (t + padT) * hw;
        void** rArgs = stackalloc void*[6] { &dX, &dXp, &inC, &t, &hw, &padT };
        gpu.LaunchKernel(fn, (uint)((repTot + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)rArgs, "vae_replicate_first_frame_f32");
    }

    private static void LaunchDownsample3d(MediaGpuRuntime gpu, IntPtr fn, IntPtr dCx, IntPtr dX, IntPtr dOut, int convC, int inC, int targetOutC, int t, int h, int w, int st, int sy, int sx)
    {
        int outT = (t + st - 1) / st, outH = h / sy, outW = w / sx;
        long tot = (long)targetOutC * outT * outH * outW;
        void** dArgs = stackalloc void*[12] { &dCx, &dX, &dOut, &convC, &inC, &targetOutC, &t, &h, &w, &st, &sy, &sx };
        gpu.LaunchKernel(fn, (uint)((tot + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)dArgs, "vae_downsample3d_residual_f32");
    }

    private (float[] Feat, int C, int T, int H, int W) EncodeGpuResidentImplicit(float[] initFeatNhwc, int c, int t, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr stream = _computeStream;
        gpu.MakeCurrent();

        if (_gpuWeightCacheBudgetBytes < 0)
        {
            var headroom = gpu.QueryVramHeadroom();
            _gpuWeightCacheBudgetBytes = headroom.SafeAvailableBytes >= 2_500UL * 1024 * 1024
                ? 1_500L * 1024 * 1024
                : 200L * 1024 * 1024;
        }
        bool cacheLargeLayers = _gpuWeightCacheBudgetBytes >= 1_200L * 1024 * 1024;

        IntPtr dFeat = IntPtr.Zero, dAux = IntPtr.Zero, dTmp16 = IntPtr.Zero, dWScratch = IntPtr.Zero, dBScratch = IntPtr.Zero;
        nuint featCap = 0, auxCap = 0, tmp16Cap = 0, wScratchCap = 0, bScratchCap = 0;

        IntPtr EnsureBuf(ref IntPtr ptr, ref nuint cap, nuint need)
        {
            if (cap < need)
            {
                if (ptr != IntPtr.Zero)
                {
                    if (stream != IntPtr.Zero) gpu.Driver.StreamSynchronize(stream);
                    else gpu.Synchronize();
                    gpu.FreeDevice(ptr);
                }
                ptr = gpu.AllocateDevice(need);
                cap = need;
            }
            return ptr;
        }

        void CopyHtoDStream(IntPtr dstDevice, IntPtr srcHost, nuint bytes)
        {
            if (stream != IntPtr.Zero)
            {
                gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dstDevice, srcHost, bytes, stream), "MemcpyHtoDAsync(vaeEnc)");
                gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(vaeEncHtoD)");
            }
            else
            {
                gpu.CopyToDevice(dstDevice, srcHost, bytes);
            }
        }

        (IntPtr DW, IntPtr DB) GetLayerWeights(Conv3dLayer conv)
        {
            if (_gpuWeightCache.TryGetValue(conv, out var cached))
                return cached;

            ushort[] wf16 = conv.WF16TapOutIn!;
            nuint wBytes = (nuint)((long)wf16.Length * sizeof(ushort));
            nuint bBytes = (nuint)((long)conv.B.Length * sizeof(float));
            long pairBytes = (long)wBytes + (long)bBytes;

            bool shouldCache = (cacheLargeLayers || (long)wBytes <= 16L * 1024 * 1024)
                && (_gpuWeightCacheBytes + pairBytes <= _gpuWeightCacheBudgetBytes);

            if (shouldCache)
            {
                IntPtr dW = gpu.AllocateDevice(wBytes);
                IntPtr dB = gpu.AllocateDevice(bBytes);
                try
                {
                    fixed (ushort* pw = wf16) CopyHtoDStream(dW, (IntPtr)pw, wBytes);
                    fixed (float* pb = conv.B) CopyHtoDStream(dB, (IntPtr)pb, bBytes);
                    _gpuWeightCache[conv] = (dW, dB);
                    _gpuWeightCacheBytes += pairBytes;
                    return (dW, dB);
                }
                catch
                {
                    gpu.FreeDevice(dW);
                    gpu.FreeDevice(dB);
                    throw;
                }
            }

            if (dWScratch != IntPtr.Zero)
            {
                if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(encWScratch)");
                else gpu.Synchronize();
            }
            IntPtr wPtr = EnsureBuf(ref dWScratch, ref wScratchCap, wBytes);
            IntPtr bPtr = EnsureBuf(ref dBScratch, ref bScratchCap, bBytes);
            fixed (ushort* pw = wf16) CopyHtoDStream(wPtr, (IntPtr)pw, wBytes);
            fixed (float* pb = conv.B) CopyHtoDStream(bPtr, (IntPtr)pb, bBytes);
            return (wPtr, bPtr);
        }

        void F32ToF16(IntPtr dSrcF32, IntPtr dDstF16, int totalElems)
        {
            int nArg = totalElems;
            void** args = stackalloc void*[3] { &dSrcF32, &dDstF16, &nArg };
            uint grid = (uint)((((long)totalElems + 3) / 4 + 255) / 256);
            gpu.LaunchKernel(_fnF32ToF16, grid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "f32_to_f16_batch");
        }

        void NormSiluToF16(IntPtr dSrcF32, IntPtr dDstF16, int ch, int tt, int hh, int ww)
        {
            int n = tt * hh * ww, cA = ch, nA = n, sA = 1;
            float eA = _normEps;
            void** args = stackalloc void*[6] { &dSrcF32, &dDstF16, &cA, &nA, &eA, &sA };
            gpu.LaunchKernel(_fnNormSiluNhwcF16, (uint)n, 1, 1, 128, 1, 1, 0, stream, (IntPtr)args, "per_channel_rmsnorm_silu_nhwc_f32_to_f16");
        }

        void Conv3dImplicit(IntPtr dInF16, IntPtr dOutF32, IntPtr dResidualF32, int inC, int tt, int hh, int ww, Conv3dLayer conv)
        {
            var (dW, dB) = GetLayerWeights(conv);
            int outC = conv.OutC, inCA = inC, outCA = outC, tA = tt, hA = hh, wA = ww;
            int flagsA = 1; // causal=1, reflect_pad=0 (zeros spatial pad)
            IntPtr biasPtr = dB, resPtr = dResidualF32;
            void** args = stackalloc void*[11];
            args[0] = &dInF16; args[1] = &dW; args[2] = &dOutF32; args[3] = &biasPtr; args[4] = &resPtr;
            args[5] = &inCA; args[6] = &outCA; args[7] = &tA; args[8] = &hA; args[9] = &wA; args[10] = &flagsA;
            int totalN = tt * hh * ww;
            uint gx = (uint)((outC + 127) / 128);
            uint gy = (uint)((totalN + 127) / 128);
            gpu.LaunchKernel(_fnConv3dImplicit, gx, gy, 1, 256, 1, 1, 0, stream, (IntPtr)args, "conv3d_k3_implicit_f16_mma");
        }

        void ApplyResInPlace(IntPtr featPtr, int ch, int tt, int hh, int ww, ResBlock3d rb)
        {
            int totalN = tt * hh * ww;
            IntPtr tmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)totalN * ch * sizeof(ushort)));
            IntPtr yPtr = EnsureBuf(ref dAux, ref auxCap, (nuint)((long)totalN * rb.Conv1.OutC * sizeof(float)));

            NormSiluToF16(featPtr, tmp16, ch, tt, hh, ww);
            Conv3dImplicit(tmp16, yPtr, IntPtr.Zero, ch, tt, hh, ww, rb.Conv1);

            if (rb.Conv1.OutC != ch)
                tmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)totalN * rb.Conv1.OutC * sizeof(ushort)));
            NormSiluToF16(yPtr, tmp16, rb.Conv1.OutC, tt, hh, ww);
            Conv3dImplicit(tmp16, featPtr, featPtr, rb.Conv1.OutC, tt, hh, ww, rb.Conv2);
        }

        try
        {
            nuint initBytes = (nuint)((long)initFeatNhwc.Length * sizeof(float));
            IntPtr initPtr = EnsureBuf(ref dFeat, ref featCap, initBytes);
            fixed (float* pInit = initFeatNhwc) CopyHtoDStream(initPtr, (IntPtr)pInit, initBytes);

            IntPtr tmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)t * h * w * c * sizeof(ushort)));
            F32ToF16(dFeat, tmp16, t * h * w * c);
            IntPtr nextPtr = EnsureBuf(ref dAux, ref auxCap, (nuint)((long)t * h * w * _convIn.OutC * sizeof(float)));
            Conv3dImplicit(tmp16, nextPtr, IntPtr.Zero, c, t, h, w, _convIn);
            (dFeat, dAux) = (dAux, dFeat);
            (featCap, auxCap) = (auxCap, featCap);
            c = _convIn.OutC;

            void** rArgs = stackalloc void*[6];
            void** dArgs = stackalloc void*[10];
            foreach (var db in _downBlocks)
            {
                foreach (var rb in db.Resnets)
                    ApplyResInPlace(dFeat, c, t, h, w, rb);

                int padT = db.St - 1, pt = t + padT, hw = h * w;
                IntPtr dXp = dFeat;
                bool ownsXp = false;
                if (padT > 0)
                {
                    dXp = gpu.AllocateDevice((nuint)((long)pt * hw * c * sizeof(float)));
                    ownsXp = true;
                    int icA = c, tA = t, hwA = hw, padA = padT;
                    long repTot = (long)pt * hw * c;
                    rArgs[0] = &dFeat; rArgs[1] = &dXp; rArgs[2] = &icA; rArgs[3] = &tA; rArgs[4] = &hwA; rArgs[5] = &padA;
                    gpu.LaunchKernel(_fnRep0Nhwc, (uint)((repTot + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)rArgs, "vae_replicate_first_frame_nhwc_f32");
                }

                IntPtr dCx;
                try
                {
                    tmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)pt * hw * c * sizeof(ushort)));
                    F32ToF16(dXp, tmp16, pt * hw * c);
                    dCx = EnsureBuf(ref dAux, ref auxCap, (nuint)((long)pt * hw * db.DownsamplerConv.OutC * sizeof(float)));
                    Conv3dImplicit(tmp16, dCx, IntPtr.Zero, c, pt, h, w, db.DownsamplerConv);
                }
                finally
                {
                    if (ownsXp)
                    {
                        if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(freeXp)");
                        else gpu.Synchronize();
                        gpu.FreeDevice(dXp);
                    }
                }

                int outT = pt / db.St, outH = h / db.Sy, outW = w / db.Sx;
                nuint downBytes = (nuint)((long)db.TargetOutC * outT * outH * outW * sizeof(float));
                IntPtr dDown = gpu.AllocateDevice(downBytes);
                try
                {
                    int convCA = db.DownsamplerConv.OutC, inCA = c, tgtCA = db.TargetOutC, tA = t, hA = h, wA = w;
                    int stridesPacked = db.St | (db.Sy << 8) | (db.Sx << 16);
                    long totDown = (long)db.TargetOutC * outT * outH * outW;
                    dArgs[0] = &dCx; dArgs[1] = &dFeat; dArgs[2] = &dDown; dArgs[3] = &convCA; dArgs[4] = &inCA;
                    dArgs[5] = &tgtCA; dArgs[6] = &tA; dArgs[7] = &hA; dArgs[8] = &wA; dArgs[9] = &stridesPacked;
                    gpu.LaunchKernel(_fnDown3dNhwc, (uint)((totDown + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)dArgs, "vae_downsample3d_residual_nhwc_f32");
                }
                catch
                {
                    gpu.FreeDevice(dDown);
                    throw;
                }

                if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(downSwap)");
                else gpu.Synchronize();
                gpu.FreeDevice(dFeat);
                dFeat = dDown;
                featCap = downBytes;
                c = db.TargetOutC; t = outT; h = outH; w = outW;
            }

            foreach (var rb in _midBlocks)
                ApplyResInPlace(dFeat, c, t, h, w, rb);

            tmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)t * h * w * c * sizeof(ushort)));
            NormSiluToF16(dFeat, tmp16, c, t, h, w);
            IntPtr convOutPtr = EnsureBuf(ref dAux, ref auxCap, (nuint)((long)t * h * w * _convOut.OutC * sizeof(float)));
            Conv3dImplicit(tmp16, convOutPtr, IntPtr.Zero, c, t, h, w, _convOut);
            c = _convOut.OutC;

            var outHost = new float[checked(c * t * h * w)];
            if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(encEnd)");
            else gpu.Synchronize();
            fixed (float* po = outHost) gpu.CopyToHost((IntPtr)po, convOutPtr, (nuint)((long)outHost.Length * sizeof(float)));
            return (outHost, c, t, h, w);
        }
        finally
        {
            if (stream != IntPtr.Zero)
            {
                try { gpu.Driver.StreamSynchronize(stream); } catch { /* ignore */ }
            }
            if (dFeat != IntPtr.Zero) gpu.FreeDevice(dFeat);
            if (dAux != IntPtr.Zero) gpu.FreeDevice(dAux);
            if (dTmp16 != IntPtr.Zero) gpu.FreeDevice(dTmp16);
            if (dWScratch != IntPtr.Zero) gpu.FreeDevice(dWScratch);
            if (dBScratch != IntPtr.Zero) gpu.FreeDevice(dBScratch);
        }
    }

    /// <summary>Number of live wired Metal weight buffers retained by the encoder (always 0 outside EncodeMetalResident).</summary>
    internal int ActiveMetalWeightBuffers => _activeMetalWeightBuffers;

    /// <summary>Number of encoder Conv3D layers cached as compact unwired host-RAM Q8_0 byte arrays.</summary>
    internal int HostQuantizedWeightCount => EnumerateHostQ8Stats().Count;

    /// <summary>Total bytes of unwired host-RAM Q8_0 weight arrays (0 extra wired GPU memory during DiT/VAE decode).</summary>
    internal long HostQuantizedWeightBytes => EnumerateHostQ8Stats().Bytes;

    private (int Count, long Bytes) EnumerateHostQ8Stats()
    {
        int count = 0;
        long bytes = 0;
        void Add(Conv3dLayer l)
        {
            if (l.WQ8 != null) { count++; bytes += l.WQ8.Length + (long)l.B.Length * sizeof(float); }
        }
        Add(_convIn);
        foreach (var db in _downBlocks)
        {
            foreach (var rb in db.Resnets) { Add(rb.Conv1); Add(rb.Conv2); }
            Add(db.DownsamplerConv);
        }
        foreach (var rb in _midBlocks) { Add(rb.Conv1); Add(rb.Conv2); }
        Add(_convOut);
        return (count, bytes);
    }

    private (MetalBufferSlice W, MetalBufferSlice B, bool IsQ8) UploadTransientMetalWeights(
        Conv3dLayer conv,
        MetalContext ctx,
        List<MetalBufferSlice> deferredFree,
        List<IntPtr> transientWeightPtrs)
    {
        // Only unwired host-RAM Q8_0 bytes persist across calls. All MTLBuffers are transient and
        // strictly freed at FlushAndFree / finally so 0 B remain wired alongside Ltx2DiT on 32 GiB UMA.
        bool isQ8 = conv.WQ8 != null;
        long wBytes = isQ8 ? conv.WQ8!.Length : (long)conv.W!.Length * sizeof(float);
        long bBytes = (long)conv.B.Length * sizeof(float);

        MetalBufferSlice sW = ctx.AllocateSlice((nuint)wBytes);
        deferredFree.Add(sW);
        transientWeightPtrs.Add(sW.ContentsPtr);
        _activeMetalWeightBuffers++;
        if (isQ8)
            conv.WQ8!.AsSpan().CopyTo(new Span<byte>((void*)sW.ContentsPtr, conv.WQ8!.Length));
        else
            conv.W!.AsSpan().CopyTo(new Span<float>((void*)sW.ContentsPtr, conv.W!.Length));

        MetalBufferSlice sB = ctx.AllocateSlice((nuint)bBytes);
        deferredFree.Add(sB);
        transientWeightPtrs.Add(sB.ContentsPtr);
        _activeMetalWeightBuffers++;
        conv.B.AsSpan().CopyTo(new Span<float>((void*)sB.ContentsPtr, conv.B.Length));
        return (sW, sB, isQ8);
    }

    private (float[] Feat, int C, int T, int H, int W) EncodeMetalResident(float[] initFeat, int c, int t, int h, int w)
    {
        MetalContext ctx = _metalCtx!;
        Ltx2MetalKernels ltx = _metalLtx!;
        var deferredFree = new List<MetalBufferSlice>(32);
        var transientWeightPtrs = new List<IntPtr>(16);

        void ReleaseDeferredList(MetalBufferSlice keep)
        {
            for (int i = deferredFree.Count - 1; i >= 0; i--)
            {
                var s = deferredFree[i];
                if (s.ContentsPtr != keep.ContentsPtr)
                {
                    if (transientWeightPtrs.Remove(s.ContentsPtr))
                        _activeMetalWeightBuffers--;
                    ctx.FreeDevice(s.ContentsPtr);
                }
            }
            deferredFree.Clear();
            if (!keep.IsEmpty)
                deferredFree.Add(keep);
        }

        void FlushAndFree(MetalBufferSlice keep)
        {
            if (ctx.IsBatchActive)
                ctx.EndBatchAndWait();
            ReleaseDeferredList(keep);
        }

        MetalBufferSlice Track(MetalBufferSlice s)
        {
            deferredFree.Add(s);
            return s;
        }

        MetalBufferSlice AllocCopy(float[] arr)
        {
            var s = Track(ctx.AllocateSlice((nuint)((long)arr.Length * sizeof(float))));
            arr.AsSpan().CopyTo(new Span<float>((void*)s.ContentsPtr, arr.Length));
            return s;
        }

        MetalBufferSlice EncodeConv(MetalBufferSlice sIn, int inC, int tt, int hh, int ww, Conv3dLayer conv, MetalBufferSlice residualOrDummy, bool addResidual)
        {
            var (sW, sB, isQ8) = UploadTransientMetalWeights(conv, ctx, deferredFree, transientWeightPtrs);
            var sOut = Track(ctx.AllocateSlice((nuint)((long)conv.OutC * tt * hh * ww * sizeof(float))));
            ltx.Conv3dImplicit(isQ8, sIn, sW, sB, residualOrDummy, sOut, inC, conv.OutC, tt, hh, ww, t0: 0, tc: tt, causal: true, reflectPad: false, hasBias: true, addResidual: addResidual);
            return sOut;
        }

        // Flush & release dead buffers per ResBlock/stage to keep peak UMA low on 32 GiB M6.
        var sFeat = AllocCopy(initFeat);
        int curC = c, curT = t, curH = h, curW = w;

        try
        {
            try
            {
                ctx.BeginBatch();
                sFeat = EncodeConv(sFeat, curC, curT, curH, curW, _convIn, ctx.DummySlice, addResidual: false);
                curC = _convIn.OutC;
                FlushAndFree(sFeat);

                foreach (var db in _downBlocks)
                {
                    foreach (var rb in db.Resnets)
                    {
                        ctx.BeginBatch();
                        int n = curT * curH * curW;
                        var sTmp = Track(ctx.AllocateSlice((nuint)((long)curC * n * sizeof(float))));
                        ltx.PerChannelRmsNormSiluOut(sFeat, sTmp, curC, n, _normEps, applySilu: true);
                        var sY = EncodeConv(sTmp, curC, curT, curH, curW, rb.Conv1, ctx.DummySlice, addResidual: false);
                        ltx.PerChannelRmsNormSilu(sY, rb.Conv1.OutC, n, _normEps, applySilu: true);
                        sFeat = EncodeConv(sY, rb.Conv1.OutC, curT, curH, curW, rb.Conv2, sFeat, addResidual: true);
                        FlushAndFree(sFeat);
                    }

                    ctx.BeginBatch();
                    int padT = db.St - 1, pt = curT + padT, hw = curH * curW;
                    var sXp = sFeat;
                    if (padT > 0)
                    {
                        sXp = Track(ctx.AllocateSlice((nuint)((long)curC * pt * hw * sizeof(float))));
                        ltx.ReplicateFirstFrame(sFeat, sXp, curC, curT, hw, padT);
                    }
                    var sCx = EncodeConv(sXp, curC, pt, curH, curW, db.DownsamplerConv, ctx.DummySlice, addResidual: false);

                    int outT = pt / db.St, outH = curH / db.Sy, outW = curW / db.Sx;
                    var sDown = Track(ctx.AllocateSlice((nuint)((long)db.TargetOutC * outT * outH * outW * sizeof(float))));
                    ltx.Downsample3dResidual(sCx, sFeat, sDown, db.DownsamplerConv.OutC, curC, db.TargetOutC, curT, curH, curW, db.St, db.Sy, db.Sx);
                    sFeat = sDown; curC = db.TargetOutC; curT = outT; curH = outH; curW = outW;
                    FlushAndFree(sFeat);
                }

                foreach (var rb in _midBlocks)
                {
                    ctx.BeginBatch();
                    int n = curT * curH * curW;
                    var sTmp = Track(ctx.AllocateSlice((nuint)((long)curC * n * sizeof(float))));
                    ltx.PerChannelRmsNormSiluOut(sFeat, sTmp, curC, n, _normEps, applySilu: true);
                    var sY = EncodeConv(sTmp, curC, curT, curH, curW, rb.Conv1, ctx.DummySlice, addResidual: false);
                    ltx.PerChannelRmsNormSilu(sY, rb.Conv1.OutC, n, _normEps, applySilu: true);
                    sFeat = EncodeConv(sY, rb.Conv1.OutC, curT, curH, curW, rb.Conv2, sFeat, addResidual: true);
                    FlushAndFree(sFeat);
                }

                ctx.BeginBatch();
                ltx.PerChannelRmsNormSilu(sFeat, curC, curT * curH * curW, _normEps, applySilu: true);
                sFeat = EncodeConv(sFeat, curC, curT, curH, curW, _convOut, ctx.DummySlice, addResidual: false);
                curC = _convOut.OutC;
                FlushAndFree(sFeat);
            }
            catch
            {
                ctx.CancelBatch();
                throw;
            }

            var outHost = new float[checked(curC * curT * curH * curW)];
            new Span<float>((void*)sFeat.ContentsPtr, outHost.Length).CopyTo(outHost);
            return (outHost, curC, curT, curH, curW);
        }
        finally
        {
            if (ctx.IsBatchActive)
            {
                try { ctx.EndBatchAndWait(); } catch { /* ignore teardown error */ }
            }
            ReleaseDeferredList(default);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_gpu != null)
        {
            try
            {
                _gpu.MakeCurrent();
                if (_computeStream != IntPtr.Zero)
                {
                    _gpu.Driver.StreamSynchronize(_computeStream);
                    _gpu.Driver.StreamDestroy(_computeStream);
                    _computeStream = IntPtr.Zero;
                }
                foreach (var kv in _gpuWeightCache)
                {
                    if (kv.Value.DW != IntPtr.Zero) _gpu.FreeDevice(kv.Value.DW);
                    if (kv.Value.DB != IntPtr.Zero) _gpu.FreeDevice(kv.Value.DB);
                }
                _gpuWeightCache.Clear();
                _gpuWeightCacheBytes = 0;
            }
            catch
            {
                // Ignore cleanup errors during teardown.
            }
        }
        _gpu?.Dispose(); _gpu = null;
        _metalLtx?.Dispose(); _metalLtx = null;
        _metalInf?.Dispose(); _metalInf = null;
        _metalCtx?.Dispose(); _metalCtx = null;
        _activeMetalWeightBuffers = 0;
    }
}
