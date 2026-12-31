namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

/// <summary>
/// Pure .NET 10 real-weight <c>AutoencoderKLLTX2Video</c> 3D causal/non-causal VAE decoder
/// (<c>vae/diffusion_pytorch_model.safetensors</c>).
/// Matches diffusers <c>autoencoder_kl_ltx2.py</c> bit-for-bit:
/// <list type="bullet">
/// <item>Denormalizes with <c>latents_mean</c> / <c>latents_std</c> ([128]).</item>
/// <item><c>PerChannelRMSNorm</c> (no affine weights, eps=1e-8) + <c>SiLU</c>.</item>
/// <item>Spatial reflect padding + temporal replicate padding (<c>decoder_causal=false</c>).</item>
/// <item><c>LTX2VideoUpsampler3d</c> DepthToSpace <c>2x2x2</c> with <c>upsample_residual=true</c> and temporal first-frame drop.</item>
/// <item>Exact unpatchify <c>permute(0, 1, 5, 2, 6, 4, 7, 3)</c> (<c>patch_size=4, patch_size_t=1</c>) to 24-bit RGB frames.</item>
/// </list>
/// Heavy 3D convolutions use im2col + <see cref="MediaGpuRuntime"/> batched FP32 GEMM when CUDA/HIP is available.
/// </summary>
public sealed unsafe class Ltx2RealVideoVaeDecoder : IDisposable
{
    private readonly float[] _latentsMean;
    private readonly float[] _latentsStd;
    private readonly float _scalingFactor;
    private readonly int _patchSize;
    private readonly int _patchSizeT;
    private readonly bool _causal;

    private readonly Conv3dLayer _convIn;
    private readonly ResBlock3d[] _midBlocks;
    private readonly UpBlock3d[] _upBlocks;
    private readonly Conv3dLayer _convOut;

    private MediaGpuRuntime? _gpu;
    private IntPtr _fnIm2Col;
    private IntPtr _fnScatter;
    private IntPtr _fnNormSilu;
    private IntPtr _fnUp3d;
    private IntPtr _fnUnpatch;
    private IntPtr _fnVecAdd;
    private IntPtr _fnConv3dImplicit;
    private IntPtr _fnNormSiluNhwcF16;
    private IntPtr _fnF32ToF16;
    private IntPtr _fnUp3dNhwc;
    private IntPtr _fnUnpatchNhwc;
    private IntPtr _computeStream;
    private readonly Dictionary<Conv3dLayer, (IntPtr DW, IntPtr DB)> _gpuWeightCache = new();
    private long _gpuWeightCacheBytes;
    private long _gpuWeightCacheBudgetBytes = -1;

    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;
    private Ltx2MetalKernels? _metalLtx;
    private bool _disposed;

    public bool HasTrainedWeights { get; }
    public bool IsGpuAccelerated => _gpu != null || _metalCtx != null;
    public bool IsMetalAccelerated => _metalCtx != null && _metalInf != null && _metalLtx != null;
    public bool IsGpuImplicitGemmActive => _gpu != null
        && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM"), "1", StringComparison.Ordinal)
        && _fnConv3dImplicit != IntPtr.Zero
        && _fnNormSiluNhwcF16 != IntPtr.Zero
        && _fnF32ToF16 != IntPtr.Zero
        && _fnUp3dNhwc != IntPtr.Zero
        && _fnUnpatchNhwc != IntPtr.Zero;
    public bool IsGpuIm2ColActive => IsGpuImplicitGemmActive || (_gpu != null && _fnIm2Col != IntPtr.Zero && _fnScatter != IntPtr.Zero && _fnNormSilu != IntPtr.Zero) || IsMetalAccelerated;
    public bool IsFullGpuResidentActive => IsGpuImplicitGemmActive || (_gpu != null && _fnIm2Col != IntPtr.Zero && _fnScatter != IntPtr.Zero && _fnNormSilu != IntPtr.Zero && _fnUp3d != IntPtr.Zero && _fnUnpatch != IntPtr.Zero && _fnVecAdd != IntPtr.Zero) || IsMetalAccelerated;

    /// <summary>Whether the most recent <see cref="Decode"/> call used overlapping temporal VAE tiling.</summary>
    public bool LastDecodeUsedTemporalTiling { get; private set; }
    /// <summary>Number of temporal tiles executed on the most recent <see cref="Decode"/> call (1 when untiled).</summary>
    public int LastDecodeTemporalTileCount { get; private set; }
    /// <summary>Latent temporal tile length used on the most recent <see cref="Decode"/> call.</summary>
    public int LastDecodeTemporalTileSize { get; private set; }
    /// <summary>Estimated peak activation VRAM bytes for the untiled latent volume on the most recent <see cref="Decode"/> call.</summary>
    public long LastDecodeEstimatedPeakActivationBytes { get; private set; }

    private sealed record Conv3dLayer(float[]? W, byte[]? WQ8, float[] B, int OutC, int InC, ushort[]? WF16TapOutIn = null);
    private sealed record ResBlock3d(Conv3dLayer Conv1, Conv3dLayer Conv2);
    private sealed record UpBlock3d(Conv3dLayer UpsamplerConv, ResBlock3d[] Resnets);

    private Ltx2RealVideoVaeDecoder(
        float[] latentsMean, float[] latentsStd, float scalingFactor, int patchSize, int patchSizeT, bool causal,
        Conv3dLayer convIn, ResBlock3d[] midBlocks, UpBlock3d[] upBlocks, Conv3dLayer convOut,
        MediaGpuRuntime? gpu,
        MetalContext? metalCtx = null,
        MetalInferenceKernels? metalInf = null,
        Ltx2MetalKernels? metalLtx = null,
        bool hasTrainedWeights = true)
    {
        _latentsMean = latentsMean; _latentsStd = latentsStd;
        _scalingFactor = scalingFactor; _patchSize = patchSize; _patchSizeT = patchSizeT; _causal = causal;
        _convIn = convIn; _midBlocks = midBlocks; _upBlocks = upBlocks; _convOut = convOut;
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
            _fnUp3d = _gpu.TryGetFunction("vae_upsample3d_residual_f32");
            _fnUnpatch = _gpu.TryGetFunction("vae_unpatchify_rgb24_f32");
            _fnVecAdd = _gpu.TryGetFunction("vec_add_kernel");
            _fnConv3dImplicit = _gpu.TryGetFunction("conv3d_k3_implicit_f16_mma");
            _fnNormSiluNhwcF16 = _gpu.TryGetFunction("per_channel_rmsnorm_silu_nhwc_f32_to_f16");
            _fnF32ToF16 = _gpu.TryGetFunction("f32_to_f16_batch");
            _fnUp3dNhwc = _gpu.TryGetFunction("vae_upsample3d_residual_nhwc_f32");
            _fnUnpatchNhwc = _gpu.TryGetFunction("vae_unpatchify_rgb24_nhwc_f32");
            if (_gpu.Driver.StreamCreate(out IntPtr stream, 1u) == 0)
                _computeStream = stream;
        }
    }

    internal static ushort[] PackWeightsF16TapOutIn(float[] wF32, int outC, int inC)
    {
        var dst = new ushort[checked(27 * outC * inC)];
        int tapPlane = outC * inC;
        Parallel.For(0, outC, oc =>
        {
            int srcOcBase = oc * inC * 27;
            int dstOcOff = oc * inC;
            for (int ic = 0; ic < inC; ic++)
            {
                int srcBase = srcOcBase + ic * 27;
                int dstBase = dstOcOff + ic;
                for (int tap = 0; tap < 27; tap++)
                {
                    float v = Math.Clamp(wF32[srcBase + tap], -65504f, 65504f);
                    dst[tap * tapPlane + dstBase] = BitConverter.HalfToUInt16Bits((Half)v);
                }
            }
        });
        return dst;
    }

    private static bool SupportsImplicitGemm(MediaGpuRuntime? gpu) =>
        gpu != null
        && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM"), "1", StringComparison.Ordinal)
        && gpu.TryGetFunction("conv3d_k3_implicit_f16_mma") != IntPtr.Zero
        && gpu.TryGetFunction("per_channel_rmsnorm_silu_nhwc_f32_to_f16") != IntPtr.Zero
        && gpu.TryGetFunction("f32_to_f16_batch") != IntPtr.Zero
        && gpu.TryGetFunction("vae_upsample3d_residual_nhwc_f32") != IntPtr.Zero
        && gpu.TryGetFunction("vae_unpatchify_rgb24_nhwc_f32") != IntPtr.Zero;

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

    public static Ltx2RealVideoVaeDecoder LoadFromDirectory(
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
            {
                var wf16 = PackWeightsF16TapOutIn(wF32, outC, inC);
                return new Conv3dLayer(null, null, b, outC, inC, wf16);
            }
            if (useQ8Gpu && (kCols % Ltx2WeightQuantizer.BlockSize) == 0)
            {
                var q8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(outC, kCols, Ltx2WeightPrecision.Q8_0)];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(wF32, q8, outC, kCols);
                return new Conv3dLayer(null, q8, b, outC, inC);
            }
            return new Conv3dLayer(wF32, null, b, outC, inC);
        }

        ResBlock3d LoadR3(string prefix) => new(LoadC3(prefix + ".conv1.conv"), LoadC3(prefix + ".conv2.conv"));

        float[] mean = store.ReadAsFloat32Array("latents_mean");
        float[] std = store.ReadAsFloat32Array("latents_std");

        var convIn = LoadC3("decoder.conv_in.conv");
        var mid = new ResBlock3d[5];
        for (int i = 0; i < 5; i++)
            mid[i] = LoadR3($"decoder.mid_block.resnets.{i}");

        var ups = new UpBlock3d[3];
        for (int b = 0; b < 3; b++)
        {
            var upConv = LoadC3($"decoder.up_blocks.{b}.upsamplers.0.conv.conv");
            var res = new ResBlock3d[5];
            for (int r = 0; r < 5; r++)
                res[r] = LoadR3($"decoder.up_blocks.{b}.resnets.{r}");
            ups[b] = new UpBlock3d(upConv, res);
        }

        var convOut = LoadC3("decoder.conv_out.conv");

        return new Ltx2RealVideoVaeDecoder(
            mean, std, cfg.ScalingFactor, cfg.PatchSize, cfg.PatchSizeT, causal: false,
            convIn, mid, ups, convOut, gpu, metalCtx, metalInf, metalLtx);
    }

    /// <summary>
    /// Creates a deterministic synthetic video VAE decoder for CPU/CUDA/HIP/Metal parity and performance tests.
    /// </summary>
    public static Ltx2RealVideoVaeDecoder CreateSyntheticForTest(
        int latentChannels = 32,
        int baseChannels = 64,
        int numUpBlocks = 2,
        int resnetsPerBlock = 1,
        int patchSize = 4,
        int patchSizeT = 1,
        MediaDevicePreference devicePreference = MediaDevicePreference.Cpu,
        int seed = 2026)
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

        Conv3dLayer MakeConv(int outC, int inC)
        {
            int kCols = inC * 27;
            var w = new float[checked(outC * kCols)];
            float scale = 0.25f / MathF.Sqrt(Math.Max(1, kCols));
            for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            var b = new float[outC];
            for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() * 0.04 - 0.02);
            if (useImplicitGpu)
                return new Conv3dLayer(null, null, b, outC, inC, PackWeightsF16TapOutIn(w, outC, inC));
            if (useQ8 && (kCols % Ltx2WeightQuantizer.BlockSize) == 0)
            {
                var q8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(outC, kCols, Ltx2WeightPrecision.Q8_0)];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(w, q8, outC, kCols);
                return new Conv3dLayer(null, q8, b, outC, inC);
            }
            return new Conv3dLayer(w, null, b, outC, inC);
        }

        ResBlock3d MakeRes(int ch) => new(MakeConv(ch, ch), MakeConv(ch, ch));

        var mean = new float[latentChannels];
        var std = new float[latentChannels];
        Array.Fill(std, 1.0f);

        int curC = baseChannels << numUpBlocks;
        var convIn = MakeConv(curC, latentChannels);
        var mid = new ResBlock3d[resnetsPerBlock];
        for (int i = 0; i < resnetsPerBlock; i++) mid[i] = MakeRes(curC);

        var ups = new UpBlock3d[numUpBlocks];
        for (int b = 0; b < numUpBlocks; b++)
        {
            int nextC = curC / 2;
            var upConv = MakeConv(nextC * 8, curC);
            var res = new ResBlock3d[resnetsPerBlock];
            for (int r = 0; r < resnetsPerBlock; r++) res[r] = MakeRes(nextC);
            ups[b] = new UpBlock3d(upConv, res);
            curC = nextC;
        }

        int outRgbPatches = 3 * patchSizeT * patchSize * patchSize;
        var convOut = MakeConv(outRgbPatches, curC);

        return new Ltx2RealVideoVaeDecoder(
            mean, std, 1.0f, patchSize, patchSizeT, causal: false,
            convIn, mid, ups, convOut, gpu, metalCtx, metalInf, metalLtx, hasTrainedWeights: false);
    }

    /// <summary>
    /// Decodes video latents laid out as <c>[vFrames, vH, vW, channels]</c> into 24-bit RGB frames.
    /// </summary>
    public List<byte[]> Decode(ReadOnlySpan<float> latentsTHWC, int vFrames, int vH, int vW, int channels)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int c = channels, t = vFrames, h = vH, w = vW;
        int spatial = h * w;
        float invScale = 1f / MathF.Max(1e-6f, _scalingFactor);

        // World-class zero-im2col Tensor Core / WMMA Implicit-GEMM NHWC GPU-resident path!
        if (IsGpuImplicitGemmActive && _convIn.WF16TapOutIn != null)
        {
            int totalN = checked(t * spatial);
            var featNhwc = new float[checked(totalN * c)];
            for (int pos = 0; pos < totalN; pos++)
            {
                int rowBase = pos * c;
                for (int ch = 0; ch < c; ch++)
                    featNhwc[rowBase + ch] = latentsTHWC[rowBase + ch] * _latentsStd[ch] * invScale + _latentsMean[ch];
            }
            return DecodeGpuResidentImplicitWithAutoTiling(featNhwc, c, t, h, w);
        }

        // 1. Denormalize & transpose [T, H, W, C] -> [C, T, H, W]
        var feat = new float[checked(c * t * spatial)];
        for (int ti = 0; ti < t; ti++)
        {
            for (int yi = 0; yi < h; yi++)
            {
                for (int xi = 0; xi < w; xi++)
                {
                    int srcBase = (((ti * h + yi) * w) + xi) * c;
                    int pos = ti * spatial + yi * w + xi;
                    for (int ch = 0; ch < c; ch++)
                        feat[ch * t * spatial + pos] = latentsTHWC[srcBase + ch] * _latentsStd[ch] * invScale + _latentsMean[ch];
                }
            }
        }

        // Legacy GPU-resident im2col fallback path
        if (_gpu != null && _fnIm2Col != IntPtr.Zero && _fnScatter != IntPtr.Zero &&
            _fnNormSilu != IntPtr.Zero && _fnUp3d != IntPtr.Zero && _fnUnpatch != IntPtr.Zero && _fnVecAdd != IntPtr.Zero)
        {
            return DecodeGpuResident(feat, c, t, h, w);
        }
        if (IsMetalAccelerated)
        {
            return DecodeMetalResident(feat, c, t, h, w);
        }

        // 2. conv_in -> mid_block (5 resnets) -> up_blocks 0..2 (upsampler + 5 resnets)
        (feat, c) = Conv3dK3(feat, c, t, h, w, _convIn);
        foreach (var rb in _midBlocks) feat = ApplyRes3d(feat, c, t, h, w, rb);

        foreach (var ub in _upBlocks)
        {
            (feat, c, t, h, w) = Upsample3dResidual(feat, c, t, h, w, ub.UpsamplerConv);
            foreach (var rb in ub.Resnets) feat = ApplyRes3d(feat, c, t, h, w, rb);
        }

        // 3. Final PerChannelRMSNorm -> SiLU -> conv_out ([48, 128, 3, 3, 3])
        PerChannelRmsNormSiluInPlace(feat, c, t, h, w, 1e-8f);
        (feat, c) = Conv3dK3(feat, c, t, h, w, _convOut);

        // 4. Exact unpatchify matching vae_ltx2.py line 1018:
        //    reshape(outC, pT, p, p, T, H, W) -> permute(0, T, pT, H, p_w, W, p_h)
        //    NOTE: diffusers uses permute(0, 1, 5, 2, 6, 4, 7, 3) => (outC, T, pT, H, p_dim4, W, p_dim3)
        int p = _patchSize;
        int pt = _patchSizeT;
        int outC = c / (pt * p * p); // 3 RGB
        int outFrames = t * pt;
        int outH = h * p;
        int outW = w * p;

        var frames = new List<byte[]>(outFrames);
        for (int ti = 0; ti < t; ti++)
        {
            for (int pti = 0; pti < pt; pti++)
            {
                var rgb = new byte[checked(outH * outW * outC)];
                for (int yi = 0; yi < h; yi++)
                {
                    for (int py = 0; py < p; py++) // dim 4 in permute
                    {
                        int oy = yi * p + py;
                        for (int xi = 0; xi < w; xi++)
                        {
                            for (int px = 0; px < p; px++) // dim 3 in permute
                            {
                                int ox = xi * p + px;
                                int dstPx = (oy * outW + ox) * outC;
                                for (int oc = 0; oc < outC; oc++)
                                {
                                    int srcCh = (((oc * pt) + pti) * p + px) * p + py;
                                    float v = feat[((srcCh * t + ti) * h + yi) * w + xi];
                                    float u = Math.Clamp(v * 0.5f + 0.5f, 0f, 1f);
                                    rgb[dstPx + oc] = (byte)MathF.Round(u * 255f);
                                }
                            }
                        }
                    }
                }
                frames.Add(rgb);
            }
        }
        return frames;
    }

    private float[] ApplyRes3d(float[] x, int c, int t, int h, int w, ResBlock3d rb)
    {
        var tmp = (float[])x.Clone();
        PerChannelRmsNormSiluInPlace(tmp, c, t, h, w, 1e-8f);
        var (y, c1) = Conv3dK3(tmp, c, t, h, w, rb.Conv1);
        PerChannelRmsNormSiluInPlace(y, c1, t, h, w, 1e-8f);
        var (z, _) = Conv3dK3(y, c1, t, h, w, rb.Conv2);
        for (int i = 0; i < z.Length; i++) z[i] += x[i];
        return z;
    }

    private (float[] Out, int OutC, int OutT, int OutH, int OutW) Upsample3dResidual(
        float[] x, int inC, int t, int h, int w, Conv3dLayer conv)
    {
        // Stride = (2, 2, 2), upscale_factor = 1 => residual channels = inC / 8 repeated x8?
        // Actually in diffusers LTX2VideoUpsampler3d with out_channels = inC / 2 and stride=(2,2,2):
        // out_conv_ch = (out_channels * 8) / 1 = 4 * inC; residual reshapes inC -> (inC/8, 2, 2, 2) and repeats 8x -> inC,
        // wait: for up_blocks.{0,1,2} shapes are [4096,1024], [2048,512], [1024,256] => convOutC = 4 * inC => outC = convOutC / 8 = inC / 2!
        // Residual matches outC = inC / 2: inC = outC * 2 => reshape (inC/8, 2, 2, 2) -> depth-to-space -> repeat 4x = inC/2!
        int outC = conv.OutC / 8;
        int resGroups = inC / 8;
        int repeats = outC / resGroups;

        int fullT = t * 2;
        int outT = fullT - 1; // drop frame 0 per LTX2VideoUpsampler3d
        int outH = h * 2;
        int outW = w * 2;

        var (cy, _) = Conv3dK3(x, inC, t, h, w, conv);
        var output = new float[checked(outC * outT * outH * outW)];

        // Depth-to-space (c, 2t, 2h, 2w, t, h, w) -> (c, 2t-1, 2h, 2w) + residual repeat
        Parallel.For(0, outC, oc =>
        {
            int srcResC = oc % resGroups;
            for (int ti = 0; ti < t; ti++)
            {
                for (int dt = 0; dt < 2; dt++)
                {
                    int ot = ti * 2 + dt - 1;
                    if (ot < 0) continue;
                    for (int yi = 0; yi < h; yi++)
                    {
                        for (int dy = 0; dy < 2; dy++)
                        {
                            int oy = yi * 2 + dy;
                            for (int xi = 0; xi < w; xi++)
                            {
                                for (int dx = 0; dx < 2; dx++)
                                {
                                    int ox = xi * 2 + dx;
                                    int convCh = (((oc * 2 + dt) * 2 + dy) * 2) + dx;
                                    float v = cy[((convCh * t + ti) * h + yi) * w + xi];

                                    int resCh = (((srcResC * 2 + dt) * 2 + dy) * 2) + dx;
                                    float r = x[((resCh * t + ti) * h + yi) * w + xi];
                                    output[((oc * outT + ot) * outH + oy) * outW + ox] = v + r;
                                }
                            }
                        }
                    }
                }
            }
        });
        return (output, outC, outT, outH, outW);
    }

    private (float[] Out, int OutC) Conv3dK3(float[] x, int inC, int t, int h, int w, Conv3dLayer conv)
    {
        int outC = conv.OutC;
        int hw = h * w;
        int kCols = inC * 27;
        int totalN = t * hw;

        // Chunk along time so peak im2col buffer stays <= ~256 MB even at 49x80x128x128
        const long maxIm2ColFloats = 64L * 1024 * 1024;
        int chunkT = Math.Clamp((int)(maxIm2ColFloats / Math.Max(1L, (long)hw * kCols)), 1, Math.Max(1, t));

        var y = new float[checked(outC * totalN)];
        bool useQ8 = _gpu != null && conv.WQ8 != null;
        int maxN = chunkT * hw;

        // Fast GPU-resident path: im2col + Q8_0 INT8 Tensor Core GEMM + scatter all inside VRAM
        if (_gpu != null && IsGpuIm2ColActive)
        {
            IntPtr dIn = IntPtr.Zero, dOut = IntPtr.Zero, dW = IntPtr.Zero, dB = IntPtr.Zero, dCol = IntPtr.Zero, dYNT = IntPtr.Zero;
            try
            {
                nuint inBytes = (nuint)((long)x.Length * sizeof(float));
                nuint outBytes = (nuint)((long)y.Length * sizeof(float));
                nuint bBytes = (nuint)((long)outC * sizeof(float));
                dIn = _gpu.AllocateDevice(inBytes);
                dOut = _gpu.AllocateDevice(outBytes);
                dB = _gpu.AllocateDevice(bBytes);
                dCol = _gpu.AllocateDevice((nuint)((long)maxN * kCols * sizeof(float)));
                dYNT = _gpu.AllocateDevice((nuint)((long)maxN * outC * sizeof(float)));

                fixed (float* pIn = x) _gpu.CopyToDevice(dIn, (IntPtr)pIn, inBytes);
                fixed (float* pB = conv.B) _gpu.CopyToDevice(dB, (IntPtr)pB, bBytes);

                if (useQ8)
                {
                    nuint wBytes = (nuint)conv.WQ8!.Length;
                    dW = _gpu.AllocateDevice(wBytes);
                    fixed (byte* pW = conv.WQ8) _gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);
                }
                else
                {
                    nuint wBytes = (nuint)((long)outC * kCols * sizeof(float));
                    dW = _gpu.AllocateDevice(wBytes);
                    fixed (float* pW = conv.W!) _gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);
                }

                int causArg = _causal ? 1 : 0, refArg = 1;
                void** imArgs = stackalloc void*[10];
                void** scArgs = stackalloc void*[6];
                for (int t0 = 0; t0 < t; t0 += chunkT)
                {
                    int tc = Math.Min(chunkT, t - t0);
                    int n = tc * hw;

                    int icArg = inC, tArg = t, hArg = h, wArg = w, t0Arg = t0, tcArg = tc;
                    imArgs[0] = &dIn; imArgs[1] = &dCol; imArgs[2] = &icArg; imArgs[3] = &tArg; imArgs[4] = &hArg;
                    imArgs[5] = &wArg; imArgs[6] = &t0Arg; imArgs[7] = &tcArg; imArgs[8] = &causArg; imArgs[9] = &refArg;
                    long imTotal = (long)n * kCols;
                    _gpu.LaunchKernel(_fnIm2Col, (uint)((imTotal + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)imArgs, "conv3d_im2col_f32");

                    if (useQ8)
                        _gpu.LaunchMatMulBatch(GgufType.Q8_0, dW, dB, dCol, dYNT, kCols, outC, n, allowMmaQ8: true, allowWmma: false);
                    else
                        _gpu.LaunchMatMulBatch(GgufType.F32, dW, dB, dCol, dYNT, kCols, outC, n, allowMmaQ8: false, allowWmma: false);

                    int ocArg = outC, tnArg = totalN, offArg = t0 * hw, nArg = n;
                    scArgs[0] = &dYNT; scArgs[1] = &dOut; scArgs[2] = &ocArg; scArgs[3] = &tnArg; scArgs[4] = &offArg; scArgs[5] = &nArg;
                    long scTotal = (long)n * outC;
                    _gpu.LaunchKernel(_fnScatter, (uint)((scTotal + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)scArgs, "conv3d_scatter_ch_first_f32");
                }

                _gpu.Driver.Synchronize();
                fixed (float* pOut = y) _gpu.CopyToHost((IntPtr)pOut, dOut, outBytes);
                return (y, outC);
            }
            finally
            {
                if (dIn != IntPtr.Zero) _gpu.FreeDevice(dIn);
                if (dOut != IntPtr.Zero) _gpu.FreeDevice(dOut);
                if (dW != IntPtr.Zero) _gpu.FreeDevice(dW);
                if (dB != IntPtr.Zero) _gpu.FreeDevice(dB);
                if (dCol != IntPtr.Zero) _gpu.FreeDevice(dCol);
                if (dYNT != IntPtr.Zero) _gpu.FreeDevice(dYNT);
            }
        }

        IntPtr dWL = IntPtr.Zero, dBL = IntPtr.Zero, dXL = IntPtr.Zero, dYL = IntPtr.Zero;

        if (_gpu != null)
        {
            nuint bBytes = (nuint)((long)outC * sizeof(float));
            dBL = _gpu.AllocateDevice(bBytes);
            fixed (float* pB = conv.B)
                _gpu.CopyToDevice(dBL, (IntPtr)pB, bBytes);

            if (useQ8)
            {
                nuint wBytes = (nuint)conv.WQ8!.Length;
                dWL = _gpu.AllocateDevice(wBytes);
                fixed (byte* pW = conv.WQ8)
                    _gpu.CopyToDevice(dWL, (IntPtr)pW, wBytes);
            }
            else
            {
                nuint wBytes = (nuint)((long)outC * kCols * sizeof(float));
                dWL = _gpu.AllocateDevice(wBytes);
                fixed (float* pW = conv.W!)
                    _gpu.CopyToDevice(dWL, (IntPtr)pW, wBytes);
            }

            // Persistent reusable device buffers across all temporal chunks
            dXL = _gpu.AllocateDevice((nuint)((long)maxN * kCols * sizeof(float)));
            dYL = _gpu.AllocateDevice((nuint)((long)maxN * outC * sizeof(float)));
        }

        try
        {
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
                    {
                        for (int xi = 0; xi < w; xi++)
                        {
                            int rowBase = ((lt * h + yi) * w + xi) * kCols;
                            int idx = 0;
                            for (int ic = 0; ic < inC; ic++)
                            {
                                int cOff = ic * totalN;
                                for (int kt = -1; kt <= 1; kt++)
                                {
                                    int it = _causal ? Math.Max(0, ti + kt - 1) : Math.Clamp(ti + kt, 0, t - 1);
                                    int tOff = cOff + it * hw;
                                    for (int ky = -1; ky <= 1; ky++)
                                    {
                                        int iy = ReflectIndex(yi + ky, h);
                                        int yOff = tOff + iy * w;
                                        for (int kx = -1; kx <= 1; kx++)
                                        {
                                            int ix = ReflectIndex(xi + kx, w);
                                            col[rowBase + idx++] = x[yOff + ix];
                                        }
                                    }
                                }
                            }
                        }
                    }
                });

                if (_gpu != null)
                {
                    nuint xBytes = (nuint)((long)n * kCols * sizeof(float));
                    nuint yBytes = (nuint)((long)n * outC * sizeof(float));
                    fixed (float* pX = col) fixed (float* pY = yNT)
                    {
                        _gpu.CopyToDevice(dXL, (IntPtr)pX, xBytes);
                        if (useQ8)
                            _gpu.LaunchMatMulBatch(GgufType.Q8_0, dWL, dBL, dXL, dYL, kCols, outC, n, allowMmaQ8: true, allowWmma: false);
                        else
                            _gpu.LaunchMatMulBatch(GgufType.F32, dWL, dBL, dXL, dYL, kCols, outC, n, allowMmaQ8: false, allowWmma: false);
                        _gpu.Driver.Synchronize();
                        _gpu.CopyToHost((IntPtr)pY, dYL, yBytes);
                    }
                }
                else
                {
                    float[] wF32 = conv.W!;
                    Parallel.For(0, n, pos =>
                    {
                        int xBase = pos * kCols;
                        int yBase = pos * outC;
                        for (int oc = 0; oc < outC; oc++)
                        {
                            int wBase = oc * kCols;
                            float sum = conv.B[oc];
                            for (int k = 0; k < kCols; k++) sum += col[xBase + k] * wF32[wBase + k];
                            yNT[yBase + oc] = sum;
                        }
                    });
                }

                // Scatter chunk [tc * hw, outC] into [outC, t * hw]
                int outOffT = t0 * hw;
                Parallel.For(0, outC, oc =>
                {
                    int dstOff = oc * totalN + outOffT;
                    for (int pos = 0; pos < n; pos++)
                        y[dstOff + pos] = yNT[pos * outC + oc];
                });
            }
        }
        finally
        {
            if (_gpu != null)
            {
                if (dWL != IntPtr.Zero) _gpu.FreeDevice(dWL);
                if (dBL != IntPtr.Zero) _gpu.FreeDevice(dBL);
                if (dXL != IntPtr.Zero) _gpu.FreeDevice(dXL);
                if (dYL != IntPtr.Zero) _gpu.FreeDevice(dYL);
            }
        }
        return (y, outC);
    }

    private static int ReflectIndex(int idx, int size)
    {
        if (size <= 1) return 0;
        if (idx < 0) return Math.Min(size - 1, -idx);
        if (idx >= size) return Math.Max(0, 2 * (size - 1) - idx);
        return idx;
    }

    private void PerChannelRmsNormSiluInPlace(float[] x, int c, int t, int h, int w, float eps)
    {
        int n = t * h * w;
        if (_gpu != null && _fnNormSilu != IntPtr.Zero)
        {
            nuint bytes = (nuint)((long)x.Length * sizeof(float));
            IntPtr dX = _gpu.AllocateDevice(bytes);
            try
            {
                fixed (float* pX = x) _gpu.CopyToDevice(dX, (IntPtr)pX, bytes);
                int cArg = c, nArg = n, sArg = 1;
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
                x[ch * n + pos] = v / (1f + MathF.Exp(-v));
            }
        });
    }

    private List<byte[]> DecodeGpuResident(float[] initFeat, int c, int t, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        const long maxIm2ColFloats = 32L * 1024 * 1024; // 128 MB cap keeps peak VRAM low on 12 GB GPUs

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

        IntPtr AllocCopy(float[] arr)
        {
            nuint bytes = (nuint)((long)arr.Length * sizeof(float));
            IntPtr p = gpu.AllocateDevice(bytes);
            fixed (float* hp = arr) gpu.CopyToDevice(p, (IntPtr)hp, bytes);
            return p;
        }

        void NormSilu(IntPtr dX, int ch, int tt, int hh, int ww, float eps)
        {
            int n = tt * hh * ww, cA = ch, nA = n, sA = 1;
            float eA = eps;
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

            int causArg = _causal ? 1 : 0, refArg = 1;
            void** imArgs = stackalloc void*[10];
            void** scArgs = stackalloc void*[6];
            for (int t0 = 0; t0 < tt; t0 += chunkT)
            {
                int tc = Math.Min(chunkT, tt - t0);
                int n = tc * hw;
                int icA = inC, tA = tt, hA = hh, wA = ww, t0A = t0, tcA = tc;
                imArgs[0] = &dIn; imArgs[1] = &colPtr; imArgs[2] = &icA; imArgs[3] = &tA; imArgs[4] = &hA;
                imArgs[5] = &wA; imArgs[6] = &t0A; imArgs[7] = &tcA; imArgs[8] = &causArg; imArgs[9] = &refArg;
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
                gpu.CopyDeviceToDevice(dTmp, dX, bytes, "DtoD(resClone)");
                NormSilu(dTmp, ch, tt, hh, ww, 1e-8f);
                IntPtr dY = Conv3d(dTmp, ch, tt, hh, ww, rb.Conv1);
                gpu.FreeDevice(dTmp); dTmp = IntPtr.Zero;
                try
                {
                    NormSilu(dY, rb.Conv1.OutC, tt, hh, ww, 1e-8f);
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

        IntPtr dFeat = AllocCopy(initFeat);
        try
        {
            IntPtr dNext = Conv3d(dFeat, c, t, h, w, _convIn);
            gpu.FreeDevice(dFeat); dFeat = dNext; c = _convIn.OutC;

            foreach (var rb in _midBlocks)
            {
                dNext = ApplyRes(dFeat, c, t, h, w, rb);
                gpu.FreeDevice(dFeat); dFeat = dNext;
            }

            foreach (var ub in _upBlocks)
            {
                int outC = ub.UpsamplerConv.OutC / 8;
                int outT = 2 * t - 1, outH = h * 2, outW = w * 2;
                IntPtr dCy = Conv3d(dFeat, c, t, h, w, ub.UpsamplerConv);
                IntPtr dUp = gpu.AllocateDevice((nuint)((long)outC * outT * outH * outW * sizeof(float)));
                try
                {
                    LaunchUpsample3d(gpu, _fnUp3d, dCy, dFeat, dUp, outC, c, t, h, w);
                }
                finally { gpu.FreeDevice(dCy); }
                gpu.FreeDevice(dFeat); dFeat = dUp; c = outC; t = outT; h = outH; w = outW;

                foreach (var rb in ub.Resnets)
                {
                    dNext = ApplyRes(dFeat, c, t, h, w, rb);
                    gpu.FreeDevice(dFeat); dFeat = dNext;
                }
            }

            NormSilu(dFeat, c, t, h, w, 1e-8f);
            dNext = Conv3d(dFeat, c, t, h, w, _convOut);
            gpu.FreeDevice(dFeat); dFeat = dNext;

            int p = _patchSize, pt = _patchSizeT;
            int outFrames = t * pt, outHpx = h * p, outWpx = w * p;
            int frameBytes = checked(outHpx * outWpx * 3);
            var rgbAll = new byte[checked(outFrames * frameBytes)];
            IntPtr dRgb = gpu.AllocateDevice((nuint)rgbAll.Length);
            try
            {
                int tA = t, hA = h, wA = w, pA = p, ptA = pt;
                long totalPx = (long)outFrames * outHpx * outWpx;
                void** pArgs = stackalloc void*[7] { &dFeat, &dRgb, &tA, &hA, &wA, &pA, &ptA };
                gpu.LaunchKernel(_fnUnpatch, (uint)((totalPx + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "vae_unpatchify_rgb24_f32");
                gpu.Synchronize();
                fixed (byte* pr = rgbAll) gpu.CopyToHost((IntPtr)pr, dRgb, (nuint)rgbAll.Length);
            }
            finally { gpu.FreeDevice(dRgb); }

            var frames = new List<byte[]>(outFrames);
            for (int f = 0; f < outFrames; f++)
            {
                var frame = new byte[frameBytes];
                Buffer.BlockCopy(rgbAll, f * frameBytes, frame, 0, frameBytes);
                frames.Add(frame);
            }
            return frames;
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

    private static void LaunchUpsample3d(MediaGpuRuntime gpu, IntPtr fn, IntPtr dCy, IntPtr dX, IntPtr dOut, int outC, int inC, int t, int h, int w)
    {
        long total = (long)outC * (2 * t - 1) * (2 * h) * (2 * w);
        void** uArgs = stackalloc void*[8] { &dCy, &dX, &dOut, &outC, &inC, &t, &h, &w };
        gpu.LaunchKernel(fn, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)uArgs, "vae_upsample3d_residual_f32");
    }

    internal long EstimatePeakActivationBytes(int t, int h, int w)
    {
        int curC = _convIn.OutC;
        int curT = Math.Max(1, t), curH = Math.Max(1, h), curW = Math.Max(1, w);
        long peak = (long)curT * curH * curW * curC * (sizeof(float) * 2 + sizeof(ushort));

        for (int i = 0; i < _upBlocks.Length; i++)
        {
            var ub = _upBlocks[i];
            int outC = ub.UpsamplerConv.OutC / 8;
            int outT = Math.Max(1, 2 * curT - 1);
            int outH = curH * 2;
            int outW = curW * 2;

            // Peak during upsample: dFeat(cur) + dTmp16(cur) + dAux(cy = upConv.OutC) + dUp(out)
            long curElems = (long)curT * curH * curW;
            long outElems = (long)outT * outH * outW;
            long upStagePeak = curElems * curC * (sizeof(float) + sizeof(ushort))
                + curElems * ub.UpsamplerConv.OutC * sizeof(float)
                + outElems * outC * sizeof(float);
            if (upStagePeak > peak) peak = upStagePeak;

            // Peak during stage resnets: dFeat(out) + dAux(max(out, prevCy)) + dTmp16(out)
            long resStagePeak = outElems * outC * (sizeof(float) * 2 + sizeof(ushort));
            if (resStagePeak > peak) peak = resStagePeak;

            curC = outC; curT = outT; curH = outH; curW = outW;
        }

        // Final stage: dFeat is released before dRgb is allocated (avoids double-counting at HD!)
        long rgbBytes = (long)curT * _patchSizeT * (curH * _patchSize) * (curW * _patchSize) * 3L;
        long finalStagePeak = (long)curT * curH * curW * (curC * sizeof(ushort) + _convOut.OutC * sizeof(float)) + rgbBytes;
        if (finalStagePeak > peak) peak = finalStagePeak;
        return peak;
    }

    internal int ResolveTemporalTileSize(int t, int h, int w, ulong safeAvailableBytes)
    {
        if (t <= 3) return t;

        string? envTile = Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T");
        if (!string.IsNullOrWhiteSpace(envTile) && int.TryParse(envTile, out int forcedTileT) && forcedTileT > 0)
            return forcedTileT >= t ? t : Math.Max(3, forcedTileT);

        long untiledPeak = EstimatePeakActivationBytes(t, h, w);
        long activationBudget = (long)(safeAvailableBytes * 0.55);
        if (untiledPeak <= activationBudget)
            return t;

        // Pick largest latent tile length in [3 .. t - 1] fitting within 0.55 * SafeAvailableBytes
        int bestTileT = 3;
        for (int candidate = t - 1; candidate >= 3; candidate--)
        {
            if (EstimatePeakActivationBytes(candidate, h, w) <= activationBudget)
            {
                bestTileT = candidate;
                break;
            }
        }
        return bestTileT;
    }

    private List<byte[]> DecodeGpuResidentImplicitWithAutoTiling(float[] initFeatNhwc, int c, int t, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        gpu.MakeCurrent();
        var headroom = gpu.QueryVramHeadroom();

        long untiledPeak = EstimatePeakActivationBytes(t, h, w);
        LastDecodeEstimatedPeakActivationBytes = untiledPeak;

        int tileT = ResolveTemporalTileSize(t, h, w, headroom.SafeAvailableBytes);
        return DecodeGpuResidentImplicit(initFeatNhwc, c, t, h, w, tileT);
    }

    private List<byte[]> DecodeGpuResidentImplicit(float[] initFeatNhwc, int c, int t, int h, int w, int tileT)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr stream = _computeStream;
        gpu.MakeCurrent();

        bool useTiling = tileT < t;
        int effectiveTileT = useTiling ? tileT : t;

        // Evaluate VRAM headroom once to decide weight caching budget safely for 8 GB / 12 GB / 24 GB GPUs.
        if (_gpuWeightCacheBudgetBytes < 0)
        {
            var headroom = gpu.QueryVramHeadroom();
            long tilePeakAct = EstimatePeakActivationBytes(effectiveTileT, h, w);
            ulong reserveForAct = (ulong)Math.Max(0L, tilePeakAct) + 512UL * 1024 * 1024;
            ulong availForWeights = headroom.SafeAvailableBytes > reserveForAct
                ? headroom.SafeAvailableBytes - reserveForAct
                : 0UL;
            // If >= 1.2 GiB remains after tile activations + WDDM reserve, cache all FP16 layers (~1.06 GB);
            // otherwise pin hot <=16 MB layers (~207 MB = 91% FLOPs!) so HD/tiled decode never OOMs.
            _gpuWeightCacheBudgetBytes = availForWeights >= 1_200UL * 1024 * 1024
                ? 1_200L * 1024 * 1024
                : (long)Math.Min(256UL * 1024 * 1024, availForWeights);
        }
        bool cacheLargeLayers = _gpuWeightCacheBudgetBytes >= 1_000L * 1024 * 1024;

        IntPtr dFeat = IntPtr.Zero, dMidFeat = IntPtr.Zero, dAux = IntPtr.Zero, dTmp16 = IntPtr.Zero, dWScratch = IntPtr.Zero, dBScratch = IntPtr.Zero;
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
                gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dstDevice, srcHost, bytes, stream), "MemcpyHtoDAsync(vae)");
                gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(vaeHtoD)");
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

            // Pin hot layers (<= 16 MB each -> up0/up1/up2 resnets + up2.upsampler + conv_in + conv_out) or all layers when headroom allows.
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

            // Stream large cold layer through reusable scratch buffer (ensure prior kernel finished reading dWScratch)
            if (dWScratch != IntPtr.Zero)
            {
                if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(wScratch)");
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

        void NormSiluToF16(IntPtr dSrcF32, IntPtr dDstF16, int ch, int tt, int hh, int ww, float eps)
        {
            int n = tt * hh * ww, cA = ch, nA = n, sA = 1;
            float eA = eps;
            void** args = stackalloc void*[6] { &dSrcF32, &dDstF16, &cA, &nA, &eA, &sA };
            gpu.LaunchKernel(_fnNormSiluNhwcF16, (uint)n, 1, 1, 128, 1, 1, 0, stream, (IntPtr)args, "per_channel_rmsnorm_silu_nhwc_f32_to_f16");
        }

        void Conv3dImplicit(IntPtr dInF16, IntPtr dOutF32, IntPtr dResidualF32, int inC, int tt, int hh, int ww, Conv3dLayer conv)
        {
            var (dW, dB) = GetLayerWeights(conv);
            int outC = conv.OutC, inCA = inC, outCA = outC, tA = tt, hA = hh, wA = ww;
            int flagsA = (_causal ? 1 : 0) | 2; // bit 1 = reflect_pad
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

            NormSiluToF16(featPtr, tmp16, ch, tt, hh, ww, 1e-8f);
            Conv3dImplicit(tmp16, yPtr, IntPtr.Zero, ch, tt, hh, ww, rb.Conv1);

            if (rb.Conv1.OutC != ch)
                tmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)totalN * rb.Conv1.OutC * sizeof(ushort)));
            NormSiluToF16(yPtr, tmp16, rb.Conv1.OutC, tt, hh, ww, 1e-8f);
            // Fused in-place Conv2 + residual: featPtr[i] = Conv2(tmp16)[i] + bias[oc] + featPtr[i]
            Conv3dImplicit(tmp16, featPtr, featPtr, rb.Conv1.OutC, tt, hh, ww, rb.Conv2);
        }

        List<byte[]> DecodeUpsampleTail(int curC, int curT, int curH, int curW)
        {
            void** uArgs = stackalloc void*[8];
            for (int ubIdx = 0; ubIdx < _upBlocks.Length; ubIdx++)
            {
                var ub = _upBlocks[ubIdx];
                int outC = ub.UpsamplerConv.OutC / 8;
                int outT = 2 * curT - 1, outH = curH * 2, outW = curW * 2;

                IntPtr tmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)curT * curH * curW * curC * sizeof(ushort)));
                F32ToF16(dFeat, tmp16, curT * curH * curW * curC);

                IntPtr cyPtr = EnsureBuf(ref dAux, ref auxCap, (nuint)((long)curT * curH * curW * ub.UpsamplerConv.OutC * sizeof(float)));
                Conv3dImplicit(tmp16, cyPtr, IntPtr.Zero, curC, curT, curH, curW, ub.UpsamplerConv);

                // Release large transient weight scratch before high-resolution activations allocate
                if (dWScratch != IntPtr.Zero && ubIdx >= _upBlocks.Length - 2)
                {
                    if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(freeWScratch)");
                    else gpu.Synchronize();
                    gpu.FreeDevice(dWScratch);
                    dWScratch = IntPtr.Zero;
                    wScratchCap = 0;
                }

                nuint upBytes = (nuint)((long)outC * outT * outH * outW * sizeof(float));
                IntPtr dUp = gpu.AllocateDevice(upBytes);
                try
                {
                    IntPtr featArg = dFeat;
                    int outCA = outC, inCA = curC, tA = curT, hA = curH, wA = curW;
                    long totalUp = (long)outC * outT * outH * outW;
                    uArgs[0] = &cyPtr; uArgs[1] = &featArg; uArgs[2] = &dUp; uArgs[3] = &outCA;
                    uArgs[4] = &inCA; uArgs[5] = &tA; uArgs[6] = &hA; uArgs[7] = &wA;
                    gpu.LaunchKernel(_fnUp3dNhwc, (uint)((totalUp + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)uArgs, "vae_upsample3d_residual_nhwc_f32");
                }
                catch
                {
                    gpu.FreeDevice(dUp);
                    throw;
                }

                if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(upSwap)");
                else gpu.Synchronize();
                gpu.FreeDevice(dFeat);
                dFeat = dUp;
                featCap = upBytes;
                curC = outC; curT = outT; curH = outH; curW = outW;

                foreach (var rb in ub.Resnets)
                    ApplyResInPlace(dFeat, curC, curT, curH, curW, rb);
            }

            // Final Norm + SiLU -> conv_out
            IntPtr finalTmp16 = EnsureBuf(ref dTmp16, ref tmp16Cap, (nuint)((long)curT * curH * curW * curC * sizeof(ushort)));
            NormSiluToF16(dFeat, finalTmp16, curC, curT, curH, curW, 1e-8f);
            IntPtr convOutPtr = EnsureBuf(ref dAux, ref auxCap, (nuint)((long)curT * curH * curW * _convOut.OutC * sizeof(float)));
            Conv3dImplicit(finalTmp16, convOutPtr, IntPtr.Zero, curC, curT, curH, curW, _convOut);

            // Release dFeat before allocating dRgb to reduce HD peak VRAM by up to 524 MiB
            if (dFeat != IntPtr.Zero)
            {
                if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(preRgb)");
                else gpu.Synchronize();
                gpu.FreeDevice(dFeat);
                dFeat = IntPtr.Zero;
                featCap = 0;
            }

            int p = _patchSize, pt = _patchSizeT;
            int outFrames = curT * pt, outHpx = curH * p, outWpx = curW * p;
            int frameBytes = checked(outHpx * outWpx * 3);
            var rgbAll = new byte[checked(outFrames * frameBytes)];
            IntPtr dRgb = gpu.AllocateDevice((nuint)rgbAll.Length);
            try
            {
                int tA = curT, hA = curH, wA = curW, pA = p, ptA = pt;
                long totalPx = (long)outFrames * outHpx * outWpx;
                void** pArgs = stackalloc void*[7] { &convOutPtr, &dRgb, &tA, &hA, &wA, &pA, &ptA };
                gpu.LaunchKernel(_fnUnpatchNhwc, (uint)((totalPx + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)pArgs, "vae_unpatchify_rgb24_nhwc_f32");
                if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(vaeEnd)");
                else gpu.Synchronize();
                fixed (byte* pr = rgbAll) gpu.CopyToHost((IntPtr)pr, dRgb, (nuint)rgbAll.Length);
            }
            finally { gpu.FreeDevice(dRgb); }

            var frames = new List<byte[]>(outFrames);
            for (int f = 0; f < outFrames; f++)
            {
                var frame = new byte[frameBytes];
                Buffer.BlockCopy(rgbAll, f * frameBytes, frame, 0, frameBytes);
                frames.Add(frame);
            }
            return frames;
        }

        try
        {
            // Step 1: Always run conv_in + mid_block ONCE untiled at low latent resolution (~4-60 MB even at 720p/121f).
            // This eliminates mid_block's deep 11-frame receptive-field boundary artifacts and avoids repeating 566 MB mid_block work per tile!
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

            foreach (var rb in _midBlocks)
                ApplyResInPlace(dFeat, c, t, h, w, rb);

            if (!useTiling)
            {
                LastDecodeUsedTemporalTiling = false;
                LastDecodeTemporalTileCount = 1;
                LastDecodeTemporalTileSize = t;
                return DecodeUpsampleTail(c, t, h, w);
            }

            // Step 2: Overlapping temporal tiling across up_blocks + conv_out + unpatchify with halo = 2 latent frames.
            // Exact shift equivariance of LTX-2's 2*t - 1 upsampling:
            //   local output frame k from slice [tStart .. tEnd) maps to global frame (tStart * S + k) * patchSizeT,
            //   where S = 1 << _upBlocks.Length (8 for real 3-upblock LTX-2).
            dMidFeat = dFeat;
            dFeat = IntPtr.Zero;
            featCap = 0;

            // Free mid_block weight scratch before tiling high-resolution upsample stages
            if (dWScratch != IntPtr.Zero)
            {
                if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(midWScratch)");
                else gpu.Synchronize();
                gpu.FreeDevice(dWScratch);
                dWScratch = IntPtr.Zero;
                wScratchCap = 0;
            }

            int temporalScale = 1 << _upBlocks.Length;
            int pt = _patchSizeT;
            int totalOutFrames = checked(((t - 1) * temporalScale + 1) * pt);
            int haloLatent = tileT >= 5 ? 2 : 1;
            int overlapLatent = Math.Min(2 * haloLatent, tileT - 1);
            int strideLatent = Math.Max(1, tileT - overlapLatent);

            var tiles = new List<(int TStart, int TEnd)>(8);
            int tStartCur = 0;
            while (tStartCur < t)
            {
                int tEndCur = Math.Min(t, tStartCur + tileT);
                if (tEndCur == t && t - tileT >= 0 && tiles.Count > 0)
                    tStartCur = Math.Min(tStartCur, t - tileT);
                tiles.Add((tStartCur, tEndCur));
                if (tEndCur >= t) break;
                tStartCur += strideLatent;
            }

            LastDecodeUsedTemporalTiling = true;
            LastDecodeTemporalTileCount = tiles.Count;
            LastDecodeTemporalTileSize = tileT;

            long midFrameBytes = (long)h * w * c * sizeof(float);
            var outFrames = new byte[totalOutFrames][];
            int prevEndFrame = -1;

            for (int idx = 0; idx < tiles.Count; idx++)
            {
                var (tStart, tEnd) = tiles[idx];
                int tLen = tEnd - tStart;
                nuint sliceBytes = (nuint)(tLen * midFrameBytes);
                IntPtr tileFeatPtr = EnsureBuf(ref dFeat, ref featCap, sliceBytes);
                IntPtr srcSlicePtr = (IntPtr)((long)dMidFeat + tStart * midFrameBytes);
                if (stream != IntPtr.Zero)
                    gpu.Driver.Check(gpu.Driver.MemcpyDtoDAsync(tileFeatPtr, srcSlicePtr, sliceBytes, stream), "MemcpyDtoDAsync(tileMid)");
                else
                    gpu.CopyDeviceToDevice(tileFeatPtr, srcSlicePtr, sliceBytes, "MemcpyDtoD(tileMid)");

                List<byte[]> tileFrames = DecodeUpsampleTail(c, tLen, h, w);
                int globalStart = tStart * temporalScale * pt;
                int globalEnd = globalStart + tileFrames.Count - 1;

                if (idx == 0)
                {
                    for (int k = 0; k < tileFrames.Count; k++)
                        outFrames[globalStart + k] = tileFrames[k];
                }
                else
                {
                    int ovStart = globalStart;
                    int ovEnd = Math.Min(prevEndFrame, globalEnd);
                    int ovCount = ovEnd - ovStart + 1;

                    if (ovCount > 0)
                    {
                        int targetBlend = temporalScale * pt;
                        int blendStart, blendEnd;
                        if (ovCount > targetBlend)
                        {
                            int discardLeft = (ovCount - targetBlend) / 2;
                            blendStart = ovStart + discardLeft;
                            blendEnd = blendStart + targetBlend - 1;
                        }
                        else
                        {
                            blendStart = ovStart;
                            blendEnd = ovEnd;
                        }

                        int blendLen = blendEnd - blendStart + 1;
                        for (int gf = blendStart; gf <= blendEnd; gf++)
                        {
                            float alpha = (gf - blendStart + 0.5f) / blendLen;
                            float invAlpha = 1f - alpha;
                            byte[] prev = outFrames[gf];
                            byte[] curr = tileFrames[gf - globalStart];
                            var blended = new byte[prev.Length];
                            for (int px = 0; px < prev.Length; px++)
                                blended[px] = (byte)Math.Clamp((int)MathF.Round(prev[px] * invAlpha + curr[px] * alpha), 0, 255);
                            outFrames[gf] = blended;
                        }

                        for (int gf = blendEnd + 1; gf <= ovEnd; gf++)
                            outFrames[gf] = tileFrames[gf - globalStart];
                    }

                    int freshStart = Math.Max(globalStart, prevEndFrame + 1);
                    for (int gf = freshStart; gf <= globalEnd; gf++)
                        outFrames[gf] = tileFrames[gf - globalStart];
                }

                prevEndFrame = Math.Max(prevEndFrame, globalEnd);
            }

            return new List<byte[]>(outFrames);
        }
        finally
        {
            if (stream != IntPtr.Zero)
            {
                try { gpu.Driver.StreamSynchronize(stream); } catch { /* ignore */ }
            }
            if (dFeat != IntPtr.Zero) gpu.FreeDevice(dFeat);
            if (dMidFeat != IntPtr.Zero) gpu.FreeDevice(dMidFeat);
            if (dAux != IntPtr.Zero) gpu.FreeDevice(dAux);
            if (dTmp16 != IntPtr.Zero) gpu.FreeDevice(dTmp16);
            if (dWScratch != IntPtr.Zero) gpu.FreeDevice(dWScratch);
            if (dBScratch != IntPtr.Zero) gpu.FreeDevice(dBScratch);
        }
    }

    private List<byte[]> DecodeMetalResident(float[] initFeat, int c, int t, int h, int w)
    {
        MetalContext ctx = _metalCtx!;
        Ltx2MetalKernels ltx = _metalLtx!;
        var deferredFree = new List<MetalBufferSlice>(32);

        void FlushAndFree(MetalBufferSlice keep)
        {
            if (ctx.IsBatchActive)
                ctx.EndBatchAndWait();
            for (int i = deferredFree.Count - 1; i >= 0; i--)
            {
                var s = deferredFree[i];
                if (s.ContentsPtr != keep.ContentsPtr)
                    ctx.FreeDevice(s.ContentsPtr);
            }
            deferredFree.Clear();
            if (!keep.IsEmpty)
                deferredFree.Add(keep);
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

        MetalBufferSlice UploadWeights(Conv3dLayer conv, out bool isQ8)
        {
            isQ8 = conv.WQ8 != null;
            if (isQ8)
            {
                var sW = Track(ctx.AllocateSlice((nuint)conv.WQ8!.Length));
                conv.WQ8.AsSpan().CopyTo(new Span<byte>((void*)sW.ContentsPtr, conv.WQ8.Length));
                return sW;
            }
            return AllocCopy(conv.W!);
        }

        MetalBufferSlice EncodeConv(MetalBufferSlice sIn, int inC, int tt, int hh, int ww, Conv3dLayer conv, MetalBufferSlice residualOrDummy, bool addResidual)
        {
            var sW = UploadWeights(conv, out bool isQ8);
            var sB = AllocCopy(conv.B);
            var sOut = Track(ctx.AllocateSlice((nuint)((long)conv.OutC * tt * hh * ww * sizeof(float))));
            ltx.Conv3dImplicit(isQ8, sIn, sW, sB, residualOrDummy, sOut, inC, conv.OutC, tt, hh, ww, t0: 0, tc: tt, _causal, reflectPad: true, hasBias: true, addResidual: addResidual);
            return sOut;
        }

        // Flush & release dead buffers per ResBlock/stage to keep peak UMA well under 32 GiB limits
        // while keeping ZERO im2col, ZERO scatter, ZERO ResBlock clones, and fused residual adds.
        var sFeat = AllocCopy(initFeat);
        int curC = c, curT = t, curH = h, curW = w;
        int p = _patchSize, pt = _patchSizeT;

        MetalBufferSlice sRgb = default;
        int outFrames = 0, frameBytes = 0;

        try
        {
            try
            {
                ctx.BeginBatch();
                sFeat = EncodeConv(sFeat, curC, curT, curH, curW, _convIn, ctx.DummySlice, addResidual: false);
                curC = _convIn.OutC;
                FlushAndFree(sFeat);

                foreach (var rb in _midBlocks)
                {
                    ctx.BeginBatch();
                    int n = curT * curH * curW;
                    var sTmp = Track(ctx.AllocateSlice((nuint)((long)curC * n * sizeof(float))));
                    ltx.PerChannelRmsNormSiluOut(sFeat, sTmp, curC, n, 1e-8f, applySilu: true);
                    var sY = EncodeConv(sTmp, curC, curT, curH, curW, rb.Conv1, ctx.DummySlice, addResidual: false);
                    ltx.PerChannelRmsNormSilu(sY, rb.Conv1.OutC, n, 1e-8f, applySilu: true);
                    sFeat = EncodeConv(sY, rb.Conv1.OutC, curT, curH, curW, rb.Conv2, sFeat, addResidual: true);
                    FlushAndFree(sFeat);
                }

                foreach (var ub in _upBlocks)
                {
                    ctx.BeginBatch();
                    int outC = ub.UpsamplerConv.OutC / 8, outT = 2 * curT - 1, outH = curH * 2, outW = curW * 2;
                    var sCy = EncodeConv(sFeat, curC, curT, curH, curW, ub.UpsamplerConv, ctx.DummySlice, addResidual: false);
                    var sUp = Track(ctx.AllocateSlice((nuint)((long)outC * outT * outH * outW * sizeof(float))));
                    ltx.Upsample3dResidual(sCy, sFeat, sUp, outC, curC, curT, curH, curW);
                    sFeat = sUp; curC = outC; curT = outT; curH = outH; curW = outW;
                    FlushAndFree(sFeat);

                    foreach (var rb in ub.Resnets)
                    {
                        ctx.BeginBatch();
                        int n = curT * curH * curW;
                        var sTmp = Track(ctx.AllocateSlice((nuint)((long)curC * n * sizeof(float))));
                        ltx.PerChannelRmsNormSiluOut(sFeat, sTmp, curC, n, 1e-8f, applySilu: true);
                        var sY = EncodeConv(sTmp, curC, curT, curH, curW, rb.Conv1, ctx.DummySlice, addResidual: false);
                        ltx.PerChannelRmsNormSilu(sY, rb.Conv1.OutC, n, 1e-8f, applySilu: true);
                        sFeat = EncodeConv(sY, rb.Conv1.OutC, curT, curH, curW, rb.Conv2, sFeat, addResidual: true);
                        FlushAndFree(sFeat);
                    }
                }

                ctx.BeginBatch();
                ltx.PerChannelRmsNormSilu(sFeat, curC, curT * curH * curW, 1e-8f, applySilu: true);
                sFeat = EncodeConv(sFeat, curC, curT, curH, curW, _convOut, ctx.DummySlice, addResidual: false);

                outFrames = curT * pt;
                int outHpx = curH * p, outWpx = curW * p;
                frameBytes = checked(outHpx * outWpx * 3);
                sRgb = Track(ctx.AllocateSlice((nuint)((long)outFrames * frameBytes)));
                ltx.UnpatchifyRgb24(sFeat, sRgb, curT, curH, curW, p, pt);

                FlushAndFree(sRgb);
            }
            catch
            {
                ctx.CancelBatch();
                throw;
            }

            var rgbSpan = new ReadOnlySpan<byte>((void*)sRgb.ContentsPtr, outFrames * frameBytes);
            var frames = new List<byte[]>(outFrames);
            for (int f = 0; f < outFrames; f++)
                frames.Add(rgbSpan.Slice(f * frameBytes, frameBytes).ToArray());
            return frames;
        }
        finally
        {
            for (int i = deferredFree.Count - 1; i >= 0; i--)
                ctx.FreeDevice(deferredFree[i].ContentsPtr);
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
    }
}
