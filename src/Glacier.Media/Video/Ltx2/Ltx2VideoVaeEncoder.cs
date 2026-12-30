namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;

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
    private bool _disposed;

    public bool HasTrainedWeights { get; }
    public bool IsGpuAccelerated => _gpu != null;
    public bool IsGpuIm2ColActive => _gpu != null && _fnIm2Col != IntPtr.Zero && _fnScatter != IntPtr.Zero;

    private sealed record Conv3dLayer(float[]? W, byte[]? WQ8, float[] B, int OutC, int InC);
    private sealed record ResBlock3d(Conv3dLayer Conv1, Conv3dLayer Conv2);
    private sealed record DownBlock3d(ResBlock3d[] Resnets, Conv3dLayer DownsamplerConv, int St, int Sy, int Sx, int TargetOutC);

    private Ltx2RealVideoVaeEncoder(
        float[] latentsMean, float[] latentsStd, float scalingFactor, int patchSize, int patchSizeT,
        int latentChannels, float normEps,
        Conv3dLayer convIn, DownBlock3d[] downBlocks, ResBlock3d[] midBlocks, Conv3dLayer convOut,
        MediaGpuRuntime? gpu, bool hasTrainedWeights)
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
        HasTrainedWeights = hasTrainedWeights;

        if (_gpu != null)
        {
            _fnIm2Col = _gpu.TryGetFunction("conv3d_im2col_f32");
            _fnScatter = _gpu.TryGetFunction("conv3d_scatter_ch_first_f32");
            _fnNormSilu = _gpu.TryGetFunction("per_channel_rmsnorm_silu_f32");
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
        bool useQ8Gpu = gpu != null && gpu.SupportsGpuMatMul(GgufType.Q8_0);

        using var store = ShardedSafetensorsStore.Open(vaeDir);

        Conv3dLayer LoadC3(string prefix)
        {
            var wi = store.GetTensorInfo(prefix + ".weight");
            int outC = (int)wi.Shape[0];
            int inC = (int)wi.Shape[1];
            int kCols = inC * 27;
            float[] wF32 = store.ReadAsFloat32Array(prefix + ".weight");
            float[] b = store.ReadAsFloat32Array(prefix + ".bias");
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
            convIn, downs, mids, convOut, gpu, hasTrainedWeights: true);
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
        Conv3dLayer MakeConv(int outC, int inC, bool useQ8)
        {
            int kCols = inC * 27;
            var w = new float[outC * kCols];
            float scale = 0.25f / MathF.Sqrt(Math.Max(1, kCols));
            for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            var b = new float[outC];
            if (useQ8 && (kCols % Ltx2WeightQuantizer.BlockSize) == 0)
            {
                var q8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(outC, kCols, Ltx2WeightPrecision.Q8_0)];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(w, q8, outC, kCols);
                return new Conv3dLayer(null, q8, b, outC, inC);
            }
            return new Conv3dLayer(w, null, b, outC, inC);
        }

        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);
        bool useQ8 = gpu != null && gpu.SupportsGpuMatMul(GgufType.Q8_0);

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
            convIn, downs, mids, convOut, gpu, hasTrainedWeights: false);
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

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _gpu?.Dispose();
        _gpu = null;
    }
}
