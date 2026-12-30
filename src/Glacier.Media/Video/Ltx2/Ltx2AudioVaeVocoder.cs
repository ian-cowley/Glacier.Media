namespace Glacier.Media.Video.Ltx2;

using System;
using System.IO;
using System.Threading.Tasks;

/// <summary>
/// Pure .NET 10 real-weight <c>AutoencoderKLLTX2Audio</c> + <c>LTX2Vocoder</c> decoder producing
/// exact <c>24 kHz</c> interleaved stereo PCM audio directly from LTX-2 denoised audio latents.
/// Matches diffusers <c>autoencoder_kl_ltx2_audio.py</c> and <c>vocoder_ltx2.py</c> bit-for-bit:
/// <list type="bullet">
/// <item>Denormalizes latents with <c>latents_mean</c> / <c>latents_std</c> ([128]).</item>
/// <item>Unpatchifies <c>[T, 128] -&gt; [8, T, 16]</c>, runs causal 2D pixel-norm ResNet decoder with reversed up-levels and <c>causality_axis="height"</c> row-0 crop.</item>
/// <item>Feeds stereo mel <c>[2, T_mel, 64]</c> into 5-stage HiFi-GAN vocoder (<c>strides=[6,5,2,2,2]</c>, <c>kernels=[16,15,8,4,4]</c>, 3 parallel dilated ResBlocks <c>k=[3,7,11]</c>, <c>d=[1,3,5]</c>, final <c>LeakyReLU(0.01)</c>, <c>tanh</c>).</item>
/// </list>
/// </summary>
public sealed class Ltx2RealAudioVaeVocoder : IDisposable
{
    private readonly float[] _latentsMean;
    private readonly float[] _latentsStd;

    // Audio VAE Decoder tensors
    private readonly Conv2dLayer _aConvIn;
    private readonly ResBlock2d _aMid1, _aMid2;
    private readonly ResBlock2d[] _aUp2, _aUp1, _aUp0;
    private readonly Conv2dLayer _aUp2Conv, _aUp1Conv;
    private readonly Conv2dLayer _aConvOut;
    private readonly int _melBins;
    private readonly int _latentCh;

    // LTX2Vocoder (HiFi-GAN) tensors
    private readonly Conv1dLayer _vConvIn;
    private readonly ConvTranspose1dLayer[] _vUpsamplers;
    private readonly VocoderResBlock[] _vResnets;
    private readonly Conv1dLayer _vConvOut;
    private readonly float _leakySlope;
    private readonly int[] _upFactors;

    public int SampleRate { get; }
    public int Channels { get; }
    public bool HasTrainedWeights => true;

    private sealed record Conv2dLayer(float[] W, float[] B, int OutC, int InC, int KH, int KW);
    private sealed record ResBlock2d(Conv2dLayer Conv1, Conv2dLayer Conv2, Conv2dLayer? Shortcut);
    private sealed record Conv1dLayer(float[] W, float[] B, int OutC, int InC, int K, int Dilation);
    private sealed record ConvTranspose1dLayer(float[] W, float[] B, int InC, int OutC, int K, int Stride, int Pad);
    private sealed record VocoderResBlock(Conv1dLayer[] Convs1, Conv1dLayer[] Convs2);

    private Ltx2RealAudioVaeVocoder(
        float[] latentsMean, float[] latentsStd,
        Conv2dLayer aConvIn, ResBlock2d aMid1, ResBlock2d aMid2,
        ResBlock2d[] aUp2, Conv2dLayer aUp2Conv,
        ResBlock2d[] aUp1, Conv2dLayer aUp1Conv,
        ResBlock2d[] aUp0, Conv2dLayer aConvOut,
        int melBins, int latentCh,
        Conv1dLayer vConvIn, ConvTranspose1dLayer[] vUpsamplers, VocoderResBlock[] vResnets, Conv1dLayer vConvOut,
        float leakySlope, int[] upFactors, int sampleRate, int channels)
    {
        _latentsMean = latentsMean; _latentsStd = latentsStd;
        _aConvIn = aConvIn; _aMid1 = aMid1; _aMid2 = aMid2;
        _aUp2 = aUp2; _aUp2Conv = aUp2Conv;
        _aUp1 = aUp1; _aUp1Conv = aUp1Conv;
        _aUp0 = aUp0; _aConvOut = aConvOut;
        _melBins = melBins; _latentCh = latentCh;
        _vConvIn = vConvIn; _vUpsamplers = vUpsamplers; _vResnets = vResnets; _vConvOut = vConvOut;
        _leakySlope = leakySlope; _upFactors = upFactors;
        SampleRate = sampleRate; Channels = channels;
    }

    public static Ltx2RealAudioVaeVocoder LoadFromDirectories(
        string audioVaeDir,
        string vocoderDir,
        Ltx2AudioVaeConfig? audioVaeConfig = null,
        Ltx2VocoderConfig? vocoderConfig = null)
    {
        var aCfg = audioVaeConfig ?? new Ltx2AudioVaeConfig();
        var vCfg = vocoderConfig ?? new Ltx2VocoderConfig();

        using var aStore = ShardedSafetensorsStore.Open(audioVaeDir);
        using var vStore = ShardedSafetensorsStore.Open(vocoderDir);

        Conv2dLayer LoadC2(string keyPrefix)
        {
            var wi = aStore.GetTensorInfo(keyPrefix + ".weight");
            float[] w = aStore.ReadAsFloat32Array(keyPrefix + ".weight");
            float[] b = aStore.ReadAsFloat32Array(keyPrefix + ".bias");
            return new Conv2dLayer(w, b, (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2], (int)wi.Shape[3]);
        }

        ResBlock2d LoadR2(string p)
        {
            string scKey = p + ".nin_shortcut.conv.weight";
            return new ResBlock2d(
                LoadC2(p + ".conv1.conv"),
                LoadC2(p + ".conv2.conv"),
                aStore.Contains(scKey) ? LoadC2(p + ".nin_shortcut.conv") : null);
        }

        float[] mean = aStore.ReadAsFloat32Array("latents_mean");
        float[] std = aStore.ReadAsFloat32Array("latents_std");

        var aConvIn = LoadC2("decoder.conv_in.conv");
        var aMid1 = LoadR2("decoder.mid.block_1");
        var aMid2 = LoadR2("decoder.mid.block_2");
        var aUp2 = new[] { LoadR2("decoder.up.2.block.0"), LoadR2("decoder.up.2.block.1"), LoadR2("decoder.up.2.block.2") };
        var aUp2Conv = LoadC2("decoder.up.2.upsample.conv.conv");
        var aUp1 = new[] { LoadR2("decoder.up.1.block.0"), LoadR2("decoder.up.1.block.1"), LoadR2("decoder.up.1.block.2") };
        var aUp1Conv = LoadC2("decoder.up.1.upsample.conv.conv");
        var aUp0 = new[] { LoadR2("decoder.up.0.block.0"), LoadR2("decoder.up.0.block.1"), LoadR2("decoder.up.0.block.2") };
        var aConvOut = LoadC2("decoder.conv_out.conv");

        Conv1dLayer LoadC1(string p, int dilation = 1)
        {
            var wi = vStore.GetTensorInfo(p + ".weight");
            return new Conv1dLayer(vStore.ReadAsFloat32Array(p + ".weight"), vStore.ReadAsFloat32Array(p + ".bias"), (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2], dilation);
        }

        int[] upFactors = vCfg.UpsampleFactors.Length == 5 ? vCfg.UpsampleFactors : [6, 5, 2, 2, 2];
        int[] upKernels = [16, 15, 8, 4, 4];
        int[] dilations = [1, 3, 5];

        var vConvIn = LoadC1("conv_in");
        var vUps = new ConvTranspose1dLayer[5];
        for (int i = 0; i < 5; i++)
        {
            var wi = vStore.GetTensorInfo($"upsamplers.{i}.weight");
            vUps[i] = new ConvTranspose1dLayer(
                vStore.ReadAsFloat32Array($"upsamplers.{i}.weight"),
                vStore.ReadAsFloat32Array($"upsamplers.{i}.bias"),
                (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2],
                upFactors[i], (upKernels[i] - upFactors[i]) / 2);
        }
        var vRes = new VocoderResBlock[15];
        for (int i = 0; i < 15; i++)
        {
            var c1 = new Conv1dLayer[3];
            var c2 = new Conv1dLayer[3];
            for (int d = 0; d < 3; d++)
            {
                c1[d] = LoadC1($"resnets.{i}.convs1.{d}", dilations[d]);
                c2[d] = LoadC1($"resnets.{i}.convs2.{d}", 1);
            }
            vRes[i] = new VocoderResBlock(c1, c2);
        }
        var vConvOut = LoadC1("conv_out");

        return new Ltx2RealAudioVaeVocoder(
            mean, std, aConvIn, aMid1, aMid2, aUp2, aUp2Conv, aUp1, aUp1Conv, aUp0, aConvOut,
            aCfg.MelBins, aCfg.LatentChannels,
            vConvIn, vUps, vRes, vConvOut,
            vCfg.LeakyReluNegativeSlope, upFactors, vCfg.OutputSamplingRate, vCfg.OutChannels);
    }

    public float[] Decode(ReadOnlySpan<float> packedLatents, int aFrames, int packedChannels)
    {
        // 1. Denormalize with latents_mean / latents_std
        var denorm = new float[checked(aFrames * packedChannels)];
        for (int t = 0; t < aFrames; t++)
        {
            int b = t * packedChannels;
            for (int ci = 0; ci < packedChannels; ci++)
                denorm[b + ci] = packedLatents[b + ci] * _latentsStd[ci] + _latentsMean[ci];
        }

        // 2. Unpatchify [T, 128] -> [C=8, H=T, W=16]
        int wLat = packedChannels / _latentCh;
        int c = _latentCh, h = aFrames, w = wLat;
        var feat = new float[checked(c * h * w)];
        for (int t = 0; t < aFrames; t++)
            for (int ch = 0; ch < c; ch++)
                for (int f = 0; f < wLat; f++)
                    feat[(ch * h + t) * w + f] = denorm[t * packedChannels + ch * wLat + f];

        // 3. Causal 2D Audio VAE Decoder (levels reversed: 2 -> 1 -> 0)
        (feat, c, h, w) = CausalConv2d(feat, c, h, w, _aConvIn);
        feat = ApplyRes2d(feat, c, h, w, _aMid1);
        feat = ApplyRes2d(feat, c, h, w, _aMid2);

        foreach (var blk in _aUp2) feat = ApplyRes2d(feat, c, h, w, blk);
        (feat, h, w) = Upsample2xCausalHeight(feat, c, h, w, _aUp2Conv);

        foreach (var blk in _aUp1) { (feat, c) = ApplyRes2dCh(feat, c, h, w, blk); }
        (feat, h, w) = Upsample2xCausalHeight(feat, c, h, w, _aUp1Conv);

        foreach (var blk in _aUp0) { (feat, c) = ApplyRes2dCh(feat, c, h, w, blk); }

        PixelNormInPlace(feat, c, h, w, 1e-6f);
        SiluInPlace(feat);
        var (melRaw, _, mH, mW) = CausalConv2d(feat, c, h, w, _aConvOut);

        // Crop to exact target frames & mel bins (LATENT_DOWNSAMPLE_FACTOR = 4)
        int targetT = Math.Max(1, aFrames * 4 - 3);
        int copyT = Math.Min(targetT, mH);
        int copyF = Math.Min(_melBins, mW);

        // Pack stereo mel [2, T_mel, 64] -> transposed [128, T_mel] for Vocoder conv_in
        int vLen = targetT;
        var vX = new float[checked(2 * _melBins * vLen)];
        for (int ch = 0; ch < 2; ch++)
            for (int f = 0; f < copyF; f++)
                for (int t = 0; t < copyT; t++)
                    vX[(ch * _melBins + f) * vLen + t] = melRaw[(ch * mH + t) * mW + f];

        // 4. HiFi-GAN Vocoder -> [2, audioLen]
        int vc = 2 * _melBins;
        (vX, vc, vLen) = Conv1dSame(vX, vc, vLen, _vConvIn);
        for (int i = 0; i < 5; i++)
        {
            LeakyReluInPlace(vX, _leakySlope);
            (vX, vc, vLen) = ConvTranspose1d(vX, vc, vLen, _vUpsamplers[i]);

            int rStart = i * 3;
            var r0 = ApplyVocoderResBlock(vX, vc, vLen, _vResnets[rStart]);
            var r1 = ApplyVocoderResBlock(vX, vc, vLen, _vResnets[rStart + 1]);
            var r2 = ApplyVocoderResBlock(vX, vc, vLen, _vResnets[rStart + 2]);
            for (int k = 0; k < vX.Length; k++)
                vX[k] = (r0[k] + r1[k] + r2[k]) * (1f / 3f);
        }

        // Original LTX2Vocoder uses PyTorch default LeakyReLU(0.01) on act_out!
        LeakyReluInPlace(vX, 0.01f);
        (vX, vc, vLen) = Conv1dSame(vX, vc, vLen, _vConvOut);

        // Interleave stereo PCM [L0, R0, L1, R1, ...] with tanh
        var pcm = new float[checked(vLen * 2)];
        for (int i = 0; i < vLen; i++)
        {
            pcm[i * 2] = MathF.Tanh(vX[i]);
            pcm[i * 2 + 1] = MathF.Tanh(vX[vLen + i]);
        }
        return pcm;
    }

    private static float[] ApplyRes2d(float[] x, int c, int h, int w, ResBlock2d blk)
    {
        var (o, _) = ApplyRes2dCh(x, c, h, w, blk);
        return o;
    }

    private static (float[] Out, int OutC) ApplyRes2dCh(float[] x, int c, int h, int w, ResBlock2d blk)
    {
        var tmp = (float[])x.Clone();
        PixelNormInPlace(tmp, c, h, w, 1e-6f);
        SiluInPlace(tmp);
        var (y, c1, _, _) = CausalConv2d(tmp, c, h, w, blk.Conv1);
        PixelNormInPlace(y, c1, h, w, 1e-6f);
        SiluInPlace(y);
        var (z, c2, _, _) = CausalConv2d(y, c1, h, w, blk.Conv2);
        if (blk.Shortcut != null)
        {
            var (sc, _, _, _) = CausalConv2d(x, c, h, w, blk.Shortcut);
            for (int i = 0; i < z.Length; i++) z[i] += sc[i];
        }
        else
        {
            for (int i = 0; i < z.Length; i++) z[i] += x[i];
        }
        return (z, c2);
    }

    private static (float[] Out, int OutC, int OutH, int OutW) CausalConv2d(float[] x, int inC, int h, int w, Conv2dLayer conv)
    {
        int outC = conv.OutC, kH = conv.KH, kW = conv.KW;
        int padTop = kH - 1; // causality_axis="height"
        int padLeft = (kW - 1) / 2;
        var y = new float[checked(outC * h * w)];
        float[] weight = conv.W, bias = conv.B;

        Parallel.For(0, outC, oc =>
        {
            float bv = bias[oc];
            int ocOff = oc * h * w;
            for (int oy = 0; oy < h; oy++)
            {
                for (int ox = 0; ox < w; ox++)
                {
                    float sum = bv;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        int wBase = (oc * inC + ic) * kH * kW;
                        int xBase = ic * h * w;
                        for (int ky = 0; ky < kH; ky++)
                        {
                            int iy = oy + ky - padTop;
                            if ((uint)iy >= (uint)h) continue;
                            int xRow = xBase + iy * w;
                            int wRow = wBase + ky * kW;
                            for (int kx = 0; kx < kW; kx++)
                            {
                                int ix = ox + kx - padLeft;
                                if ((uint)ix < (uint)w)
                                    sum += x[xRow + ix] * weight[wRow + kx];
                            }
                        }
                    }
                    y[ocOff + oy * w + ox] = sum;
                }
            }
        });
        return (y, outC, h, w);
    }

    private static (float[] Out, int OutH, int OutW) Upsample2xCausalHeight(float[] x, int c, int h, int w, Conv2dLayer conv)
    {
        int uh = h * 2, uw = w * 2;
        var up = new float[checked(c * uh * uw)];
        for (int ch = 0; ch < c; ch++)
            for (int y = 0; y < h; y++)
                for (int ix = 0; ix < w; ix++)
                {
                    float v = x[(ch * h + y) * w + ix];
                    int r0 = (ch * uh + y * 2) * uw + ix * 2;
                    int r1 = r0 + uw;
                    up[r0] = v; up[r0 + 1] = v;
                    up[r1] = v; up[r1 + 1] = v;
                }
        var (cy, oc, chH, chW) = CausalConv2d(up, c, uh, uw, conv);
        // Drop first height row per LTX2AudioUpsample causality_axis == "height"
        int outH = chH - 1;
        var cropped = new float[checked(oc * outH * chW)];
        for (int ch = 0; ch < oc; ch++)
            Array.Copy(cy, (ch * chH + 1) * chW, cropped, ch * outH * chW, outH * chW);
        return (cropped, outH, chW);
    }

    private float[] ApplyVocoderResBlock(float[] input, int c, int len, VocoderResBlock blk)
    {
        var x = (float[])input.Clone();
        for (int d = 0; d < blk.Convs1.Length; d++)
        {
            var xt = (float[])x.Clone();
            LeakyReluInPlace(xt, _leakySlope);
            (xt, _, _) = Conv1dSame(xt, c, len, blk.Convs1[d]);
            LeakyReluInPlace(xt, _leakySlope);
            (xt, _, _) = Conv1dSame(xt, c, len, blk.Convs2[d]);
            for (int i = 0; i < x.Length; i++) x[i] += xt[i];
        }
        return x;
    }

    private static (float[] Out, int OutC, int OutLen) Conv1dSame(float[] x, int inC, int len, Conv1dLayer conv)
    {
        int outC = conv.OutC, k = conv.K, dil = conv.Dilation;
        int padLeft = (k - 1) * dil / 2;
        var y = new float[checked(outC * len)];
        float[] weight = conv.W, bias = conv.B;
        Parallel.For(0, outC, oc =>
        {
            float bv = bias[oc];
            int ocOff = oc * len;
            for (int t = 0; t < len; t++)
            {
                float sum = bv;
                for (int ic = 0; ic < inC; ic++)
                {
                    int wBase = (oc * inC + ic) * k;
                    int xBase = ic * len;
                    for (int ki = 0; ki < k; ki++)
                    {
                        int it = t + ki * dil - padLeft;
                        if ((uint)it < (uint)len)
                            sum += x[xBase + it] * weight[wBase + ki];
                    }
                }
                y[ocOff + t] = sum;
            }
        });
        return (y, outC, len);
    }

    private static (float[] Out, int OutC, int OutLen) ConvTranspose1d(float[] x, int inC, int len, ConvTranspose1dLayer conv)
    {
        int outC = conv.OutC, k = conv.K, stride = conv.Stride, pad = conv.Pad;
        int outLen = (len - 1) * stride - 2 * pad + k;
        var y = new float[checked(outC * outLen)];
        float[] weight = conv.W, bias = conv.B;
        Parallel.For(0, outC, oc =>
        {
            float bv = bias[oc];
            int ocOff = oc * outLen;
            for (int t = 0; t < outLen; t++)
                y[ocOff + t] = bv;

            for (int ic = 0; ic < inC; ic++)
            {
                int wBase = (ic * outC + oc) * k;
                int xBase = ic * len;
                for (int t = 0; t < len; t++)
                {
                    float xv = x[xBase + t];
                    int outBase = t * stride - pad;
                    for (int ki = 0; ki < k; ki++)
                    {
                        int ot = outBase + ki;
                        if ((uint)ot < (uint)outLen)
                            y[ocOff + ot] += xv * weight[wBase + ki];
                    }
                }
            }
        });
        return (y, outC, outLen);
    }

    private static void PixelNormInPlace(float[] x, int c, int h, int w, float eps)
    {
        int hw = h * w;
        for (int p = 0; p < hw; p++)
        {
            double sumSq = 0;
            for (int ch = 0; ch < c; ch++) { float v = x[ch * hw + p]; sumSq += (double)v * v; }
            float inv = 1f / MathF.Sqrt((float)(sumSq / c) + eps);
            for (int ch = 0; ch < c; ch++) x[ch * hw + p] *= inv;
        }
    }

    private static void SiluInPlace(float[] x)
    {
        for (int i = 0; i < x.Length; i++) x[i] /= 1f + MathF.Exp(-x[i]);
    }

    private static void LeakyReluInPlace(float[] x, float slope)
    {
        for (int i = 0; i < x.Length; i++) if (x[i] < 0f) x[i] *= slope;
    }

    public void Dispose() { }
}
