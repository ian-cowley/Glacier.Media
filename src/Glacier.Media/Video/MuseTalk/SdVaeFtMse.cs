namespace Glacier.Media.Video.MuseTalk;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using static Glacier.Media.Video.MuseTalk.MuseTalkComputeBackend;

/// <summary>
/// Pure .NET 10 Native AOT <c>AutoencoderKL</c> for <c>stabilityai/sd-vae-ft-mse</c> used by MuseTalk 1.5.
/// Supports both diffusers <c>0.4.2</c> (<c>query/key/value/proj_attn</c>) and newer (<c>to_q/to_k/to_v/to_out.0</c>)
/// attention key conventions, with CPU SIMD, CUDA, ROCm/HIP, and Apple Metal acceleration.
/// </summary>
public sealed class SdVaeFtMse : IDisposable
{
    public const float ScalingFactor = 0.18215f;
    public const int DefaultImageSize = 256;
    public const int DefaultLatentChannels = 4;

    private sealed record ResBlock(GroupNormLayer Norm1, Conv2dLayer Conv1, GroupNormLayer Norm2, Conv2dLayer Conv2, Conv2dLayer? Shortcut);
    private sealed record MidAttn(GroupNormLayer GroupNorm, LinearLayer Q, LinearLayer K, LinearLayer V, LinearLayer Out);

    private readonly MuseTalkComputeBackend _backend;
    private readonly int _latentCh;

    // Encoder
    private readonly Conv2dLayer _encConvIn;
    private readonly ResBlock[][] _encDown;
    private readonly Conv2dLayer?[] _encDownSample;
    private readonly ResBlock _encMid0, _encMid1;
    private readonly MidAttn _encMidAttn;
    private readonly GroupNormLayer _encNormOut;
    private readonly Conv2dLayer _encConvOut;
    private readonly Conv2dLayer _quantConv;

    // Decoder
    private readonly Conv2dLayer _postQuantConv;
    private readonly Conv2dLayer _decConvIn;
    private readonly ResBlock _decMid0, _decMid1;
    private readonly MidAttn _decMidAttn;
    private readonly ResBlock[][] _decUp;
    private readonly Conv2dLayer?[] _decUpSample;
    private readonly GroupNormLayer _decNormOut;
    private readonly Conv2dLayer _decConvOut;

    private bool _disposed;

    public int LatentChannels => _latentCh;
    public string ActiveBackend => _backend.ActiveBackend;
    public bool IsGpuAccelerated => _backend.IsGpuAccelerated;
    public double LastEncodeMs { get; private set; }
    public double LastDecodeMs { get; private set; }
    public ulong PeakVramBytes => _backend.PeakVramBytes;

    private SdVaeFtMse(
        MuseTalkComputeBackend backend, int latentCh,
        Conv2dLayer encConvIn, ResBlock[][] encDown, Conv2dLayer?[] encDownSample,
        ResBlock encMid0, MidAttn encMidAttn, ResBlock encMid1,
        GroupNormLayer encNormOut, Conv2dLayer encConvOut, Conv2dLayer quantConv,
        Conv2dLayer postQuantConv, Conv2dLayer decConvIn,
        ResBlock decMid0, MidAttn decMidAttn, ResBlock decMid1,
        ResBlock[][] decUp, Conv2dLayer?[] decUpSample,
        GroupNormLayer decNormOut, Conv2dLayer decConvOut)
    {
        _backend = backend;
        _latentCh = latentCh;
        _encConvIn = encConvIn; _encDown = encDown; _encDownSample = encDownSample;
        _encMid0 = encMid0; _encMidAttn = encMidAttn; _encMid1 = encMid1;
        _encNormOut = encNormOut; _encConvOut = encConvOut; _quantConv = quantConv;
        _postQuantConv = postQuantConv; _decConvIn = decConvIn;
        _decMid0 = decMid0; _decMidAttn = decMidAttn; _decMid1 = decMid1;
        _decUp = decUp; _decUpSample = decUpSample;
        _decNormOut = decNormOut; _decConvOut = decConvOut;
    }

    public static SdVaeFtMse LoadFromDirectory(
        string vaePathOrDir,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        bool useQ8Weights = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(vaePathOrDir);
        string stPath = File.Exists(vaePathOrDir)
            ? vaePathOrDir
            : Path.Combine(vaePathOrDir, "diffusion_pytorch_model.safetensors");
        using var store = new SafetensorsWeightStore(stPath);
        return LoadFromStore(store, devicePreference, useQ8Weights);
    }

    internal static SdVaeFtMse LoadFromStore(
        IMuseTalkWeightStore store,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        bool useQ8Weights = false)
    {
        Conv2dLayer LoadC2(string p)
        {
            var wi = store.GetTensorInfo(p + ".weight");
            float[] w = store.ReadAsFloat32Array(p + ".weight");
            float[] b = store.Contains(p + ".bias") ? store.ReadAsFloat32Array(p + ".bias") : new float[(int)wi.Shape[0]];
            return new Conv2dLayer(w, b, (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2], (int)wi.Shape[3]);
        }

        LinearLayer LoadLinOr1x1(string p, string? fallbackP = null)
        {
            string key = store.Contains(p + ".weight") ? p : (fallbackP ?? p);
            var wi = store.GetTensorInfo(key + ".weight");
            float[] w = store.ReadAsFloat32Array(key + ".weight");
            int outC = (int)wi.Shape[0];
            int inC = (int)wi.Shape[1];
            float[]? b = store.Contains(key + ".bias") ? store.ReadAsFloat32Array(key + ".bias") : null;
            return new LinearLayer(w, b, outC, inC);
        }

        GroupNormLayer LoadGn(string p) => new(
            store.ReadAsFloat32Array(p + ".weight"),
            store.ReadAsFloat32Array(p + ".bias"),
            NumGroups: 32, Eps: 1e-6f);

        ResBlock LoadRes(string p)
        {
            string scKey = p + ".conv_shortcut.weight";
            return new ResBlock(
                LoadGn(p + ".norm1"), LoadC2(p + ".conv1"),
                LoadGn(p + ".norm2"), LoadC2(p + ".conv2"),
                store.Contains(scKey) ? LoadC2(p + ".conv_shortcut") : null);
        }

        MidAttn LoadAttn(string p) => new(
            LoadGn(p + ".group_norm"),
            LoadLinOr1x1(p + ".query", p + ".to_q"),
            LoadLinOr1x1(p + ".key", p + ".to_k"),
            LoadLinOr1x1(p + ".value", p + ".to_v"),
            LoadLinOr1x1(p + ".proj_attn", p + ".to_out.0"));

        var encConvIn = LoadC2("encoder.conv_in");
        var encDown = new ResBlock[4][];
        var encDownSample = new Conv2dLayer?[4];
        for (int i = 0; i < 4; i++)
        {
            encDown[i] = [LoadRes($"encoder.down_blocks.{i}.resnets.0"), LoadRes($"encoder.down_blocks.{i}.resnets.1")];
            string dsKey = $"encoder.down_blocks.{i}.downsamplers.0.conv.weight";
            encDownSample[i] = store.Contains(dsKey) ? LoadC2($"encoder.down_blocks.{i}.downsamplers.0.conv") : null;
        }
        var encMid0 = LoadRes("encoder.mid_block.resnets.0");
        var encMidAttn = LoadAttn("encoder.mid_block.attentions.0");
        var encMid1 = LoadRes("encoder.mid_block.resnets.1");
        var encNormOut = LoadGn("encoder.conv_norm_out");
        var encConvOut = LoadC2("encoder.conv_out");
        var quantConv = LoadC2("quant_conv");

        var postQuantConv = LoadC2("post_quant_conv");
        var decConvIn = LoadC2("decoder.conv_in");
        var decMid0 = LoadRes("decoder.mid_block.resnets.0");
        var decMidAttn = LoadAttn("decoder.mid_block.attentions.0");
        var decMid1 = LoadRes("decoder.mid_block.resnets.1");
        var decUp = new ResBlock[4][];
        var decUpSample = new Conv2dLayer?[4];
        for (int i = 0; i < 4; i++)
        {
            decUp[i] =
            [
                LoadRes($"decoder.up_blocks.{i}.resnets.0"),
                LoadRes($"decoder.up_blocks.{i}.resnets.1"),
                LoadRes($"decoder.up_blocks.{i}.resnets.2")
            ];
            string usKey = $"decoder.up_blocks.{i}.upsamplers.0.conv.weight";
            decUpSample[i] = store.Contains(usKey) ? LoadC2($"decoder.up_blocks.{i}.upsamplers.0.conv") : null;
        }
        var decNormOut = LoadGn("decoder.conv_norm_out");
        var decConvOut = LoadC2("decoder.conv_out");

        var backend = new MuseTalkComputeBackend(devicePreference, useQ8Weights);
        return new SdVaeFtMse(
            backend, quantConv.OutC / 2,
            encConvIn, encDown, encDownSample, encMid0, encMidAttn, encMid1, encNormOut, encConvOut, quantConv,
            postQuantConv, decConvIn, decMid0, decMidAttn, decMid1, decUp, decUpSample, decNormOut, decConvOut);
    }

    public static SdVaeFtMse CreateSyntheticForTest(
        int baseCh = 32, int latentCh = 4, int seed = 101,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        var rng = new Random(seed);
        float[] Rand(int n, float s, float off = 0f)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = off + (float)((rng.NextDouble() * 2.0 - 1.0) * s);
            return a;
        }
        Conv2dLayer C2(int oc, int ic, int k) => new(Rand(oc * ic * k * k, 0.4f / MathF.Sqrt(ic * k * k)), Rand(oc, 0.02f), oc, ic, k, k);
        LinearLayer Lin(int oc, int ic) => new(Rand(oc * ic, 0.4f / MathF.Sqrt(ic)), Rand(oc, 0.02f), oc, ic);
        GroupNormLayer Gn(int c) => new(Rand(c, 0.05f, 1.0f), Rand(c, 0.02f), Math.Min(32, c), 1e-6f);
        ResBlock R(int ic, int oc) => new(Gn(ic), C2(oc, ic, 3), Gn(oc), C2(oc, oc, 3), ic != oc ? C2(oc, ic, 1) : null);
        MidAttn A(int c) => new(Gn(c), Lin(c, c), Lin(c, c), Lin(c, c), Lin(c, c));

        int[] chs = [baseCh, baseCh * 2, baseCh * 4, baseCh * 4];
        var encDown = new ResBlock[4][];
        var encDS = new Conv2dLayer?[4];
        int prev = chs[0];
        for (int i = 0; i < 4; i++)
        {
            encDown[i] = [R(prev, chs[i]), R(chs[i], chs[i])];
            encDS[i] = i < 3 ? C2(chs[i], chs[i], 3) : null;
            prev = chs[i];
        }
        var decUp = new ResBlock[4][];
        var decUS = new Conv2dLayer?[4];
        prev = chs[3];
        for (int i = 0; i < 4; i++)
        {
            int oc = chs[3 - i];
            decUp[i] = [R(prev, oc), R(oc, oc), R(oc, oc)];
            decUS[i] = i < 3 ? C2(oc, oc, 3) : null;
            prev = oc;
        }

        var backend = new MuseTalkComputeBackend(devicePreference, useQ8Weights: false);
        return new SdVaeFtMse(
            backend, latentCh,
            C2(chs[0], 3, 3), encDown, encDS, R(chs[3], chs[3]), A(chs[3]), R(chs[3], chs[3]), Gn(chs[3]), C2(latentCh * 2, chs[3], 3), C2(latentCh * 2, latentCh * 2, 1),
            C2(latentCh, latentCh, 1), C2(chs[3], latentCh, 3), R(chs[3], chs[3]), A(chs[3]), R(chs[3], chs[3]), decUp, decUS, Gn(chs[0]), C2(3, chs[0], 3));
    }

    /// <summary>
    /// Exact MuseTalk 1.5 input pair preparation: encodes lower-half-masked RGB24 (<c>y &gt;= H/2</c> zeroed before <c>[-1,1]</c> norm)
    /// and unmasked reference RGB24, concatenating along channels to <c>[8, H/8, W/8]</c>.
    /// </summary>
    public float[] EncodePairForUNet(ReadOnlySpan<byte> faceRgb, int height, int width)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int latH = height / 8;
        int latW = width / 8;
        int hw = height * width;
        var masked = new float[3 * hw];
        var refImg = new float[3 * hw];
        int halfY = height / 2;

        for (int y = 0; y < height; y++)
        {
            bool maskZero = y >= halfY;
            for (int x = 0; x < width; x++)
            {
                int pix = y * width + x;
                int s = pix * 3;
                float r = faceRgb[s] * (1f / 255f);
                float g = faceRgb[s + 1] * (1f / 255f);
                float b = faceRgb[s + 2] * (1f / 255f);
                refImg[pix] = r * 2f - 1f;
                refImg[hw + pix] = g * 2f - 1f;
                refImg[2 * hw + pix] = b * 2f - 1f;
                if (maskZero)
                {
                    masked[pix] = -1f;
                    masked[hw + pix] = -1f;
                    masked[2 * hw + pix] = -1f;
                }
                else
                {
                    masked[pix] = r * 2f - 1f;
                    masked[hw + pix] = g * 2f - 1f;
                    masked[2 * hw + pix] = b * 2f - 1f;
                }
            }
        }

        float[] maskedLat = EncodePlanarNormalized(masked, height, width);
        float[] refLat = EncodePlanarNormalized(refImg, height, width);
        return ConcatChannels(maskedLat, _latentCh, refLat, _latentCh, latH * latW);
    }

    public unsafe float[] EncodePlanarNormalized(float[] planarRgbMinus1To1, int height, int width)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var sw = Stopwatch.StartNew();

        if (_backend.SupportsGpuResidentVae && _encMid0.Conv1.OutC == 512 && _backend.SupportsVaeSpatialAttn512)
        {
            float[] gpuLat = EncodePlanarNormalizedGpu(planarRgbMinus1To1, height, width);
            LastEncodeMs = sw.Elapsed.TotalMilliseconds;
            return gpuLat;
        }

        var (feat, h, w) = _backend.Conv2d(planarRgbMinus1To1, 3, height, width, _encConvIn);
        int c = _encConvIn.OutC;
        for (int i = 0; i < 4; i++)
        {
            foreach (var r in _encDown[i]) (feat, c) = ApplyRes(feat, c, h, w, r);
            if (_encDownSample[i] != null)
            {
                // Exact SD VAE asymmetric downsample pad (left=0, right=1, top=0, bottom=1)
                (feat, h, w) = _backend.Conv2d(feat, c, h, w, _encDownSample[i]!, stride: 2, padTop: 0, padBottom: 1, padLeft: 0, padRight: 1);
            }
        }
        (feat, c) = ApplyRes(feat, c, h, w, _encMid0);
        feat = ApplyMidAttn(feat, c, h, w, _encMidAttn);
        (feat, c) = ApplyRes(feat, c, h, w, _encMid1);
        feat = GroupNorm(feat, c, h, w, _encNormOut, silu: true);
        (feat, h, w) = _backend.Conv2d(feat, c, h, w, _encConvOut);
        (feat, h, w) = _backend.Conv2d(feat, _encConvOut.OutC, h, w, _quantConv);

        // Take deterministic posterior mean mu (first latentCh channels) * ScalingFactor
        int hw = h * w;
        var lat = new float[checked(_latentCh * hw)];
        for (int i = 0; i < lat.Length; i++) lat[i] = feat[i] * ScalingFactor;
        LastEncodeMs = sw.Elapsed.TotalMilliseconds;
        return lat;
    }

    public unsafe byte[] Decode(float[] latents, int latentH, int latentW)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var sw = Stopwatch.StartNew();

        if (_backend.SupportsGpuResidentVae && _decConvIn.OutC == 512 && _backend.SupportsVaeSpatialAttn512)
        {
            byte[] gpuRgb = DecodeGpu(latents, latentH, latentW);
            LastDecodeMs = sw.Elapsed.TotalMilliseconds;
            return gpuRgb;
        }

        float invScale = 1f / ScalingFactor;
        var scaled = new float[latents.Length];
        for (int i = 0; i < latents.Length; i++) scaled[i] = latents[i] * invScale;

        int h = latentH, w = latentW;
        (var feat, h, w) = _backend.Conv2d(scaled, _latentCh, h, w, _postQuantConv);
        (feat, h, w) = _backend.Conv2d(feat, _postQuantConv.OutC, h, w, _decConvIn);
        int c = _decConvIn.OutC;
        (feat, c) = ApplyRes(feat, c, h, w, _decMid0);
        feat = ApplyMidAttn(feat, c, h, w, _decMidAttn);
        (feat, c) = ApplyRes(feat, c, h, w, _decMid1);

        for (int i = 0; i < 4; i++)
        {
            foreach (var r in _decUp[i]) (feat, c) = ApplyRes(feat, c, h, w, r);
            if (_decUpSample[i] != null)
            {
                feat = Upsample2xNearest(feat, c, h, w);
                h *= 2; w *= 2;
                (feat, h, w) = _backend.Conv2d(feat, c, h, w, _decUpSample[i]!);
            }
        }

        feat = GroupNorm(feat, c, h, w, _decNormOut, silu: true);
        (feat, h, w) = _backend.Conv2d(feat, c, h, w, _decConvOut);

        int hw = h * w;
        var rgb = new byte[checked(hw * 3)];
        Parallel.For(0, hw, p =>
        {
            int dst = p * 3;
            rgb[dst] = ToByte(feat[p]);
            rgb[dst + 1] = ToByte(feat[hw + p]);
            rgb[dst + 2] = ToByte(feat[2 * hw + p]);
        });
        LastDecodeMs = sw.Elapsed.TotalMilliseconds;
        return rgb;
    }

    private unsafe (IntPtr Ptr, nuint Cap) RentGpu(MediaGpuBufferPool pool, int floatCount, List<(IntPtr Ptr, nuint Cap)> rented)
    {
        var buf = pool.Rent(checked((nuint)((long)floatCount * sizeof(float))));
        rented.Add(buf);
        return buf;
    }

    private unsafe IntPtr ApplyResGpu(
        MediaGpuBufferPool pool, List<(IntPtr Ptr, nuint Cap)> rented,
        IntPtr dX, int c, int h, int w, ResBlock r)
    {
        int oc = r.Conv1.OutC;
        int hw = h * w;
        var dTmp = RentGpu(pool, Math.Max(c, oc) * hw, rented);
        var dY = RentGpu(pool, oc * hw, rented);

        _backend.LaunchGroupNormSilu(dX, dTmp.Ptr, r.Norm1, c, hw, applySilu: true);
        _backend.LaunchConv3x3(dTmp.Ptr, dY.Ptr, r.Conv1, h, w);
        _backend.LaunchGroupNormSilu(dY.Ptr, dTmp.Ptr, r.Norm2, oc, hw, applySilu: true);
        _backend.LaunchConv3x3(dTmp.Ptr, dY.Ptr, r.Conv2, h, w);

        if (r.Shortcut != null)
        {
            var dSc = RentGpu(pool, oc * hw, rented);
            _backend.LaunchConv1x1(dX, dSc.Ptr, r.Shortcut.W, r.Shortcut.B, c, oc, hw);
            _backend.LaunchTensorAdd(dY.Ptr, dSc.Ptr, oc * hw);
            pool.Return(dSc.Ptr, dSc.Cap); rented.Remove(dSc);
        }
        else
        {
            _backend.LaunchTensorAdd(dY.Ptr, dX, oc * hw);
        }

        pool.Return(dTmp.Ptr, dTmp.Cap); rented.Remove(dTmp);
        return dY.Ptr;
    }

    private unsafe IntPtr ApplyMidAttnGpu512(
        MediaGpuBufferPool pool, List<(IntPtr Ptr, nuint Cap)> rented,
        IntPtr dX, int c, int h, int w, MidAttn attn)
    {
        int hw = h * w;
        int elems = c * hw;
        var dNorm = RentGpu(pool, elems, rented);
        var dQ = RentGpu(pool, elems, rented);
        var dK = RentGpu(pool, elems, rented);
        var dV = RentGpu(pool, elems, rented);
        var dCtx = RentGpu(pool, elems, rented);
        var dOut = RentGpu(pool, elems, rented);

        _backend.LaunchGroupNormSilu(dX, dNorm.Ptr, attn.GroupNorm, c, hw, applySilu: false);
        _backend.LaunchConv1x1(dNorm.Ptr, dQ.Ptr, attn.Q.W, attn.Q.B, c, c, hw);
        _backend.LaunchConv1x1(dNorm.Ptr, dK.Ptr, attn.K.W, attn.K.B, c, c, hw);
        _backend.LaunchConv1x1(dNorm.Ptr, dV.Ptr, attn.V.W, attn.V.B, c, c, hw);
        _backend.LaunchVaeSpatialAttn512(dQ.Ptr, dK.Ptr, dV.Ptr, dCtx.Ptr, hw);
        _backend.LaunchConv1x1(dCtx.Ptr, dOut.Ptr, attn.Out.W, attn.Out.B, c, c, hw);
        _backend.LaunchTensorAdd(dOut.Ptr, dX, elems);

        pool.Return(dNorm.Ptr, dNorm.Cap); rented.Remove(dNorm);
        pool.Return(dQ.Ptr, dQ.Cap); rented.Remove(dQ);
        pool.Return(dK.Ptr, dK.Cap); rented.Remove(dK);
        pool.Return(dV.Ptr, dV.Cap); rented.Remove(dV);
        pool.Return(dCtx.Ptr, dCtx.Cap); rented.Remove(dCtx);
        return dOut.Ptr;
    }

    private unsafe IntPtr ApplyResNhwcGpu(
        MediaGpuBufferPool pool, List<(IntPtr Ptr, nuint Cap)> rented,
        IntPtr dX, int c, int h, int w, ResBlock r)
    {
        int oc = r.Conv1.OutC;
        int hw = h * w;
        var dTmp = RentGpu(pool, Math.Max(c, oc) * hw, rented);
        var dTmp16 = pool.Rent(checked((nuint)((long)Math.Max(c, oc) * hw * sizeof(ushort))));
        rented.Add(dTmp16);
        var dY = RentGpu(pool, oc * hw, rented);

        // group_norm_silu_nhwc_f32 mutates in-place, so copy dX -> dTmp first to preserve residual skip dX
        _backend.CopyDtoDAsync(dTmp.Ptr, dX, checked((nuint)((long)c * hw * sizeof(float))));
        _backend.LaunchGroupNormSiluNhwc(dTmp.Ptr, r.Norm1, hw, c, applySilu: true);
        _backend.LaunchF32ToF16(dTmp.Ptr, dTmp16.Ptr, c * hw);
        _backend.LaunchConv2dImplicitF16(dTmp16.Ptr, dY.Ptr, IntPtr.Zero, r.Conv1, 1, h, w);

        _backend.CopyDtoDAsync(dTmp.Ptr, dY.Ptr, checked((nuint)((long)oc * hw * sizeof(float))));
        _backend.LaunchGroupNormSiluNhwc(dTmp.Ptr, r.Norm2, hw, oc, applySilu: true);
        _backend.LaunchF32ToF16(dTmp.Ptr, dTmp16.Ptr, oc * hw);

        if (r.Shortcut != null)
        {
            var dSc = RentGpu(pool, oc * hw, rented);
            var dX16 = pool.Rent(checked((nuint)((long)c * hw * sizeof(ushort))));
            rented.Add(dX16);
            _backend.LaunchF32ToF16(dX, dX16.Ptr, c * hw);
            _backend.LaunchGemmF16Async(dX16.Ptr, dSc.Ptr, IntPtr.Zero, r.Shortcut.W, r.Shortcut.W, r.Shortcut.B, hw, oc, c);
            // Fused bias + residual add directly inside Tensor-Core Conv2!
            _backend.LaunchConv2dImplicitF16(dTmp16.Ptr, dY.Ptr, dSc.Ptr, r.Conv2, 1, h, w);
            pool.Return(dX16.Ptr, dX16.Capacity); rented.Remove(dX16);
            pool.Return(dSc.Ptr, dSc.Cap); rented.Remove(dSc);
        }
        else
        {
            _backend.LaunchConv2dImplicitF16(dTmp16.Ptr, dY.Ptr, dX, r.Conv2, 1, h, w);
        }

        pool.Return(dTmp16.Ptr, dTmp16.Capacity); rented.Remove(dTmp16);
        pool.Return(dTmp.Ptr, dTmp.Cap); rented.Remove(dTmp);
        return dY.Ptr;
    }

    private unsafe byte[] DecodeGpu(float[] latents, int latentH, int latentW)
    {
        MediaGpuBufferPool pool = _backend.Gpu!.BufferPool;
        var rented = new List<(IntPtr Ptr, nuint Cap)>(16);
        try
        {
            float invScale = 1f / ScalingFactor;
            var scaled = new float[latents.Length];
            for (int i = 0; i < latents.Length; i++) scaled[i] = latents[i] * invScale;

            int h = latentH, w = latentW;
            var dIn = RentGpu(pool, scaled.Length, rented);
            fixed (float* ps = scaled)
                _backend.CopyHtoDAsync(dIn.Ptr, ps, checked((nuint)((long)scaled.Length * sizeof(float))));

            var dPq = RentGpu(pool, _postQuantConv.OutC * h * w, rented);
            _backend.LaunchConv1x1(dIn.Ptr, dPq.Ptr, _postQuantConv.W, _postQuantConv.B, _latentCh, _postQuantConv.OutC, h * w);

            int c = _decConvIn.OutC;
            var dFeat = RentGpu(pool, c * h * w, rented);
            _backend.LaunchConv3x3(dPq.Ptr, dFeat.Ptr, _decConvIn, h, w);
            IntPtr cur = dFeat.Ptr;

            // Mid block runs at tiny 32x32 in NCHW (< 4 ms) using vae_spatial_attention
            cur = ApplyResGpu(pool, rented, cur, c, h, w, _decMid0);
            cur = ApplyMidAttnGpu512(pool, rented, cur, c, h, w, _decMidAttn);
            cur = ApplyResGpu(pool, rented, cur, c, h, w, _decMid1);

            if (_backend.SupportsFp16TensorCore)
            {
                // Single NCHW -> NHWC transpose at tiny 32x32 (1024 px x 512 ch = 2 MB), then
                // ALL 4 up_blocks (12 ResBlocks + 3 upsamples) + norm_out + conv_out + RGB24
                // run 100% GPU-resident on FP16 Tensor Cores with zero host syncs!
                int midHw = h * w;
                var midNchw = new float[checked(c * midHw)];
                fixed (float* pNchw = midNchw)
                    _backend.CopyDtoHAsync(pNchw, cur, checked((nuint)((long)midNchw.Length * sizeof(float))));
                _backend.SyncStream();

                float[] midNhwc = ChannelFirstToRowMajor(midNchw, c, midHw);
                var dNhwc = RentGpu(pool, midNhwc.Length, rented);
                fixed (float* pNhwc = midNhwc)
                    _backend.CopyHtoDAsync(dNhwc.Ptr, pNhwc, checked((nuint)((long)midNhwc.Length * sizeof(float))));
                cur = dNhwc.Ptr;

                for (int i = 0; i < 4; i++)
                {
                    foreach (var r in _decUp[i])
                    {
                        cur = ApplyResNhwcGpu(pool, rented, cur, c, h, w, r);
                        c = r.Conv1.OutC;
                    }
                    if (_decUpSample[i] != null)
                    {
                        int inHw = h * w;
                        var dUpTmp16 = pool.Rent(checked((nuint)((long)inHw * c * sizeof(ushort))));
                        var dUpTmp4 = RentGpu(pool, inHw * c * 4, rented);
                        var dUp = RentGpu(pool, c * h * 2 * w * 2, rented);
                        rented.Add(dUpTmp16);
                        _backend.LaunchUpsample2xNhwc(cur, dUpTmp16.Ptr, dUpTmp4.Ptr, dUp.Ptr, c, h, w);
                        pool.Return(dUpTmp16.Ptr, dUpTmp16.Capacity); rented.Remove(dUpTmp16);
                        pool.Return(dUpTmp4.Ptr, dUpTmp4.Cap); rented.Remove(dUpTmp4);

                        h *= 2; w *= 2;
                        var dUp16 = pool.Rent(checked((nuint)((long)h * w * c * sizeof(ushort))));
                        var dConv = RentGpu(pool, _decUpSample[i]!.OutC * h * w, rented);
                        rented.Add(dUp16);
                        _backend.LaunchF32ToF16(dUp.Ptr, dUp16.Ptr, h * w * c);
                        _backend.LaunchConv2dImplicitF16(dUp16.Ptr, dConv.Ptr, IntPtr.Zero, _decUpSample[i]!, 1, h, w);
                        pool.Return(dUp16.Ptr, dUp16.Capacity); rented.Remove(dUp16);
                        pool.Return(dUp.Ptr, dUp.Cap); rented.Remove(dUp);
                        cur = dConv.Ptr;
                    }
                }

                int finalHw = h * w;
                _backend.LaunchGroupNormSiluNhwc(cur, _decNormOut, finalHw, c, applySilu: true);
                var dFinal16 = pool.Rent(checked((nuint)((long)finalHw * c * sizeof(ushort))));
                var dOut = RentGpu(pool, 3 * finalHw, rented);
                rented.Add(dFinal16);
                _backend.LaunchF32ToF16(cur, dFinal16.Ptr, finalHw * c);
                _backend.LaunchConv2dImplicitF16(dFinal16.Ptr, dOut.Ptr, IntPtr.Zero, _decConvOut, 1, h, w);

                var rgbBuf = pool.Rent(checked((nuint)(finalHw * 3)));
                rented.Add(rgbBuf);
                _backend.LaunchVaeUnpatchifyRgb24Nhwc(dOut.Ptr, rgbBuf.Ptr, h, w);

                var rgb = new byte[checked(finalHw * 3)];
                fixed (byte* pr = rgb)
                    _backend.CopyDtoHAsync(pr, rgbBuf.Ptr, checked((nuint)rgb.Length));
                _backend.SyncStream();
                return rgb;
            }

            for (int i = 0; i < 4; i++)
            {
                foreach (var r in _decUp[i])
                {
                    cur = ApplyResGpu(pool, rented, cur, c, h, w, r);
                    c = r.Conv1.OutC;
                }
                if (_decUpSample[i] != null)
                {
                    var dUp = RentGpu(pool, c * h * 2 * w * 2, rented);
                    _backend.LaunchUpsample2x(cur, dUp.Ptr, c, h, w);
                    h *= 2; w *= 2;
                    var dConv = RentGpu(pool, _decUpSample[i]!.OutC * h * w, rented);
                    _backend.LaunchConv3x3(dUp.Ptr, dConv.Ptr, _decUpSample[i]!, h, w);
                    cur = dConv.Ptr;
                    pool.Return(dUp.Ptr, dUp.Cap); rented.Remove(dUp);
                }
            }

            {
                int finalHw = h * w;
                var dNorm = RentGpu(pool, c * finalHw, rented);
                var dOut = RentGpu(pool, 3 * finalHw, rented);
                _backend.LaunchGroupNormSilu(cur, dNorm.Ptr, _decNormOut, c, finalHw, applySilu: true);
                _backend.LaunchConv3x3(dNorm.Ptr, dOut.Ptr, _decConvOut, h, w);

                var rgbBuf = pool.Rent(checked((nuint)(finalHw * 3)));
                rented.Add(rgbBuf);
                _backend.LaunchVaeClampRgb(dOut.Ptr, rgbBuf.Ptr, h, w);

                var rgb = new byte[checked(finalHw * 3)];
                fixed (byte* pr = rgb)
                    _backend.CopyDtoHAsync(pr, rgbBuf.Ptr, checked((nuint)rgb.Length));
                _backend.SyncStream();
                return rgb;
            }
        }
        finally
        {
            for (int i = rented.Count - 1; i >= 0; i--)
                pool.Return(rented[i].Ptr, rented[i].Cap);
        }
    }

    private unsafe float[] EncodePlanarNormalizedGpu(float[] planarRgbMinus1To1, int height, int width)
    {
        MediaGpuBufferPool pool = _backend.Gpu!.BufferPool;
        var rented = new List<(IntPtr Ptr, nuint Cap)>(16);
        try
        {
            int h = height, w = width;
            var dIn = RentGpu(pool, planarRgbMinus1To1.Length, rented);
            fixed (float* px = planarRgbMinus1To1)
                _backend.CopyHtoDAsync(dIn.Ptr, px, checked((nuint)((long)planarRgbMinus1To1.Length * sizeof(float))));

            int c = _encConvIn.OutC;
            var dFeat = RentGpu(pool, c * h * w, rented);
            _backend.LaunchConv3x3(dIn.Ptr, dFeat.Ptr, _encConvIn, h, w);
            IntPtr cur = dFeat.Ptr;

            if (_backend.SupportsFp16TensorCore)
            {
                // Run all encDown[0..3] ResBlocks in NHWC FP16 Tensor Cores!
                var hostNchw = new float[checked(c * h * w)];
                fixed (float* ph = hostNchw)
                    _backend.CopyDtoHAsync(ph, cur, checked((nuint)((long)hostNchw.Length * sizeof(float))));
                _backend.SyncStream();

                float[] hostNhwc = ChannelFirstToRowMajor(hostNchw, c, h * w);
                var dNhwc = RentGpu(pool, hostNhwc.Length, rented);
                fixed (float* pn = hostNhwc)
                    _backend.CopyHtoDAsync(dNhwc.Ptr, pn, checked((nuint)((long)hostNhwc.Length * sizeof(float))));
                cur = dNhwc.Ptr;

                for (int i = 0; i < 4; i++)
                {
                    foreach (var r in _encDown[i])
                    {
                        cur = ApplyResNhwcGpu(pool, rented, cur, c, h, w, r);
                        c = r.Conv1.OutC;
                    }
                    if (_encDownSample[i] != null)
                    {
                        var stageNhwc = new float[checked(c * h * w)];
                        fixed (float* ps = stageNhwc)
                            _backend.CopyDtoHAsync(ps, cur, checked((nuint)((long)stageNhwc.Length * sizeof(float))));
                        _backend.SyncStream();

                        float[] stageNchw = RowMajorToChannelFirst(stageNhwc, c, h * w);
                        (stageNchw, h, w) = _backend.Conv2d(stageNchw, c, h, w, _encDownSample[i]!, stride: 2, padTop: 0, padBottom: 1, padLeft: 0, padRight: 1);
                        float[] nextNhwc = ChannelFirstToRowMajor(stageNchw, c, h * w);
                        var dNext = RentGpu(pool, nextNhwc.Length, rented);
                        fixed (float* pNext = nextNhwc)
                            _backend.CopyHtoDAsync(dNext.Ptr, pNext, checked((nuint)((long)nextNhwc.Length * sizeof(float))));
                        cur = dNext.Ptr;
                    }
                }

                var midNhwc = new float[checked(c * h * w)];
                fixed (float* pm = midNhwc)
                    _backend.CopyDtoHAsync(pm, cur, checked((nuint)((long)midNhwc.Length * sizeof(float))));
                _backend.SyncStream();

                float[] midNchw = RowMajorToChannelFirst(midNhwc, c, h * w);
                var dMidNchw = RentGpu(pool, midNchw.Length, rented);
                fixed (float* pm2 = midNchw)
                    _backend.CopyHtoDAsync(dMidNchw.Ptr, pm2, checked((nuint)((long)midNchw.Length * sizeof(float))));
                cur = dMidNchw.Ptr;
            }
            else
            {
                for (int i = 0; i < 4; i++)
                {
                    foreach (var r in _encDown[i])
                    {
                        cur = ApplyResGpu(pool, rented, cur, c, h, w, r);
                        c = r.Conv1.OutC;
                    }
                    if (_encDownSample[i] != null)
                    {
                        // Sync only for the 3 tiny stride-2 asymmetric-pad downsamplers
                        var hostFeat = new float[checked(c * h * w)];
                        fixed (float* ph = hostFeat)
                            _backend.CopyDtoHAsync(ph, cur, checked((nuint)((long)hostFeat.Length * sizeof(float))));
                        _backend.SyncStream();

                        (hostFeat, h, w) = _backend.Conv2d(hostFeat, c, h, w, _encDownSample[i]!, stride: 2, padTop: 0, padBottom: 1, padLeft: 0, padRight: 1);
                        var dNext = RentGpu(pool, hostFeat.Length, rented);
                        fixed (float* pn = hostFeat)
                            _backend.CopyHtoDAsync(dNext.Ptr, pn, checked((nuint)((long)hostFeat.Length * sizeof(float))));
                        cur = dNext.Ptr;
                    }
                }
            }

            cur = ApplyResGpu(pool, rented, cur, c, h, w, _encMid0);
            cur = ApplyMidAttnGpu512(pool, rented, cur, c, h, w, _encMidAttn);
            cur = ApplyResGpu(pool, rented, cur, c, h, w, _encMid1);

            int hw = h * w;
            var dNorm = RentGpu(pool, c * hw, rented);
            var dEncOut = RentGpu(pool, _encConvOut.OutC * hw, rented);
            var dQuant = RentGpu(pool, _quantConv.OutC * hw, rented);
            _backend.LaunchGroupNormSilu(cur, dNorm.Ptr, _encNormOut, c, hw, applySilu: true);
            _backend.LaunchConv3x3(dNorm.Ptr, dEncOut.Ptr, _encConvOut, h, w);
            _backend.LaunchConv1x1(dEncOut.Ptr, dQuant.Ptr, _quantConv.W, _quantConv.B, _encConvOut.OutC, _quantConv.OutC, hw);

            var lat = new float[checked(_latentCh * hw)];
            fixed (float* pl = lat)
                _backend.CopyDtoHAsync(pl, dQuant.Ptr, checked((nuint)((long)lat.Length * sizeof(float))));
            _backend.SyncStream();

            for (int i = 0; i < lat.Length; i++) lat[i] *= ScalingFactor;
            return lat;
        }
        finally
        {
            for (int i = rented.Count - 1; i >= 0; i--)
                pool.Return(rented[i].Ptr, rented[i].Cap);
        }
    }

    private static byte ToByte(float v)
    {
        float f = Math.Clamp(v * 0.5f + 0.5f, 0f, 1f) * 255f;
        return (byte)MathF.Round(f);
    }

    private (float[] Out, int OutC) ApplyRes(float[] x, int c, int h, int w, ResBlock r)
    {
        float[] y = GroupNorm(x, c, h, w, r.Norm1, silu: true);
        (y, _, _) = _backend.Conv2d(y, c, h, w, r.Conv1);
        int oc = r.Conv1.OutC;
        y = GroupNorm(y, oc, h, w, r.Norm2, silu: true);
        (y, _, _) = _backend.Conv2d(y, oc, h, w, r.Conv2);
        if (r.Shortcut != null)
        {
            var (sc, _, _) = _backend.Conv2d(x, c, h, w, r.Shortcut);
            AddInPlace(y, sc);
        }
        else
        {
            AddInPlace(y, x);
        }
        return (y, oc);
    }

    private float[] ApplyMidAttn(float[] x, int c, int h, int w, MidAttn attn)
    {
        int hw = h * w;
        float[] norm = GroupNorm(x, c, h, w, attn.GroupNorm, silu: false);
        float[] rows = ChannelFirstToRowMajor(norm, c, hw);
        float[] q = _backend.LinearBatch(rows, hw, attn.Q);
        float[] k = _backend.LinearBatch(rows, hw, attn.K);
        float[] v = _backend.LinearBatch(rows, hw, attn.V);
        float[] ctx = MultiHeadAttention(q, k, v, hw, hw, c, numHeads: 1);
        float[] proj = _backend.LinearBatch(ctx, hw, attn.Out);
        float[] outCf = RowMajorToChannelFirst(proj, c, hw);
        AddInPlace(outCf, x);
        return outCf;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _backend.Dispose();
    }
}
