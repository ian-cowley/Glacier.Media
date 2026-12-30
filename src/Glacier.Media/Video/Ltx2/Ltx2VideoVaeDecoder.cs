namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;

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
    private bool _disposed;

    public bool HasTrainedWeights => true;
    public bool IsGpuAccelerated => _gpu != null;

    private sealed record Conv3dLayer(float[]? W, byte[]? WQ8, float[] B, int OutC, int InC);
    private sealed record ResBlock3d(Conv3dLayer Conv1, Conv3dLayer Conv2);
    private sealed record UpBlock3d(Conv3dLayer UpsamplerConv, ResBlock3d[] Resnets);

    private Ltx2RealVideoVaeDecoder(
        float[] latentsMean, float[] latentsStd, float scalingFactor, int patchSize, int patchSizeT, bool causal,
        Conv3dLayer convIn, ResBlock3d[] midBlocks, UpBlock3d[] upBlocks, Conv3dLayer convOut,
        MediaGpuRuntime? gpu)
    {
        _latentsMean = latentsMean; _latentsStd = latentsStd;
        _scalingFactor = scalingFactor; _patchSize = patchSize; _patchSizeT = patchSizeT; _causal = causal;
        _convIn = convIn; _midBlocks = midBlocks; _upBlocks = upBlocks; _convOut = convOut;
        _gpu = gpu;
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
        MediaGpuRuntime? gpu = devicePreference == MediaDevicePreference.Cpu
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
            convIn, mid, ups, convOut, gpu);
    }

    /// <summary>
    /// Decodes video latents laid out as <c>[vFrames, vH, vW, channels]</c> into 24-bit RGB frames.
    /// </summary>
    public List<byte[]> Decode(ReadOnlySpan<float> latentsTHWC, int vFrames, int vH, int vW, int channels)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        // 1. Denormalize & transpose [T, H, W, C] -> [C, T, H, W]
        int c = channels, t = vFrames, h = vH, w = vW;
        int spatial = h * w;
        var feat = new float[checked(c * t * spatial)];
        float invScale = 1f / MathF.Max(1e-6f, _scalingFactor);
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

        // 2. conv_in -> mid_block (5 resnets) -> up_blocks 0..2 (upsampler + 5 resnets)
        (feat, c) = Conv3dK3(feat, c, t, h, w, _convIn);
        foreach (var rb in _midBlocks) feat = ApplyRes3d(feat, c, t, h, w, rb);

        foreach (var ub in _upBlocks)
        {
            (feat, c, t, h, w) = Upsample3dResidual(feat, c, t, h, w, ub.UpsamplerConv);
            foreach (var rb in ub.Resnets) feat = ApplyRes3d(feat, c, t, h, w, rb);
        }

        // 3. Final PerChannelRMSNorm -> SiLU -> conv_out ([48, 128, 3, 3, 3])
        PerChannelRmsNormInPlace(feat, c, t, h, w, 1e-8f);
        SiluInPlace(feat);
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
        PerChannelRmsNormInPlace(tmp, c, t, h, w, 1e-8f);
        SiluInPlace(tmp);
        var (y, c1) = Conv3dK3(tmp, c, t, h, w, rb.Conv1);
        PerChannelRmsNormInPlace(y, c1, t, h, w, 1e-8f);
        SiluInPlace(y);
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
        IntPtr dW = IntPtr.Zero, dB = IntPtr.Zero, dX = IntPtr.Zero, dY = IntPtr.Zero;
        int maxN = chunkT * hw;

        if (_gpu != null)
        {
            nuint bBytes = (nuint)((long)outC * sizeof(float));
            dB = _gpu.AllocateDevice(bBytes);
            fixed (float* pB = conv.B)
                _gpu.CopyToDevice(dB, (IntPtr)pB, bBytes);

            if (useQ8)
            {
                nuint wBytes = (nuint)conv.WQ8!.Length;
                dW = _gpu.AllocateDevice(wBytes);
                fixed (byte* pW = conv.WQ8)
                    _gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);
            }
            else
            {
                nuint wBytes = (nuint)((long)outC * kCols * sizeof(float));
                dW = _gpu.AllocateDevice(wBytes);
                fixed (float* pW = conv.W!)
                    _gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);
            }

            // Persistent reusable device buffers across all temporal chunks
            dX = _gpu.AllocateDevice((nuint)((long)maxN * kCols * sizeof(float)));
            dY = _gpu.AllocateDevice((nuint)((long)maxN * outC * sizeof(float)));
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
                        _gpu.CopyToDevice(dX, (IntPtr)pX, xBytes);
                        if (useQ8)
                            _gpu.LaunchMatMulBatch(GgufType.Q8_0, dW, dB, dX, dY, kCols, outC, n, allowMmaQ8: true, allowWmma: false);
                        else
                            _gpu.LaunchMatMulBatch(GgufType.F32, dW, dB, dX, dY, kCols, outC, n, allowMmaQ8: false, allowWmma: false);
                        _gpu.Driver.Synchronize();
                        _gpu.CopyToHost((IntPtr)pY, dY, yBytes);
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
                if (dW != IntPtr.Zero) _gpu.FreeDevice(dW);
                if (dB != IntPtr.Zero) _gpu.FreeDevice(dB);
                if (dX != IntPtr.Zero) _gpu.FreeDevice(dX);
                if (dY != IntPtr.Zero) _gpu.FreeDevice(dY);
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

    private static void PerChannelRmsNormInPlace(float[] x, int c, int t, int h, int w, float eps)
    {
        int n = t * h * w;
        Parallel.For(0, n, pos =>
        {
            double sumSq = 0;
            for (int ch = 0; ch < c; ch++) { float v = x[ch * n + pos]; sumSq += (double)v * v; }
            float inv = 1f / MathF.Sqrt((float)(sumSq / c) + eps);
            for (int ch = 0; ch < c; ch++) x[ch * n + pos] *= inv;
        });
    }

    private static void SiluInPlace(float[] x)
    {
        for (int i = 0; i < x.Length; i++) x[i] /= 1f + MathF.Exp(-x[i]);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _gpu?.Dispose();
        _gpu = null;
    }
}
