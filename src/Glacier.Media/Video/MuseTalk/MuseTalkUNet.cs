namespace Glacier.Media.Video.MuseTalk;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using static Glacier.Media.Video.MuseTalk.MuseTalkComputeBackend;

/// <summary>
/// Pure .NET 10 Native AOT <c>UNet2DConditionModel</c> for <c>MuseTalk 1.5</c> (<c>musetalkV15/unet.pth</c>).
/// Matches <c>musetalkV15/musetalk.json</c> exactly (<c>in=8, out=4, channels=[320,640,1280,1280],
/// heads=8, cross_attention_dim=384, norm_eps=1e-5, downsample_padding=1, fixed timestep=0</c>).
/// Supports CPU SIMD, NVIDIA CUDA, AMD ROCm/HIP, and Apple Metal acceleration.
/// </summary>
public sealed class MuseTalkUNet : IDisposable
{
    private const int TimeDim = 320;
    private const int TimeEmbedDim = 1280;
    private const int NumHeads = 8;

    private sealed record ResBlock2D(
        GroupNormLayer Norm1, Conv2dLayer Conv1,
        float[] TimeBias, // Precomputed time_emb_proj(silu(tEmb(0)))
        GroupNormLayer Norm2, Conv2dLayer Conv2,
        Conv2dLayer? Shortcut);

    private sealed record TransformerBlock2D(
        LayerNormLayer Norm1, LinearLayer Attn1Q, LinearLayer Attn1K, LinearLayer Attn1V, LinearLayer Attn1Out,
        LayerNormLayer Norm2, LinearLayer Attn2Q, LinearLayer Attn2K, LinearLayer Attn2V, LinearLayer Attn2Out,
        LayerNormLayer Norm3, LinearLayer Ff0, LinearLayer Ff2);

    private sealed record SpatialTransformer(
        GroupNormLayer Norm, LinearLayer ProjIn, TransformerBlock2D Block, LinearLayer ProjOut);

    private readonly MuseTalkComputeBackend _backend;
    private readonly Conv2dLayer _convIn;
    private readonly ResBlock2D[][] _downRes;
    private readonly SpatialTransformer?[][] _downAttn;
    private readonly Conv2dLayer?[] _downSample;
    private readonly ResBlock2D _midRes0, _midRes1;
    private readonly SpatialTransformer _midAttn;
    private readonly ResBlock2D[][] _upRes;
    private readonly SpatialTransformer?[][] _upAttn;
    private readonly Conv2dLayer?[] _upSample;
    private readonly GroupNormLayer _normOut;
    private readonly Conv2dLayer _convOut;
    private readonly int _outChannels;
    private bool _disposed;

    public int OutChannels => _outChannels;
    public string ActiveBackend => _backend.ActiveBackend;
    public bool IsGpuAccelerated => _backend.IsGpuAccelerated;
    public double LastForwardMs { get; private set; }
    public ulong PeakVramBytes => _backend.PeakVramBytes;

    private MuseTalkUNet(
        MuseTalkComputeBackend backend, int outChannels,
        Conv2dLayer convIn,
        ResBlock2D[][] downRes, SpatialTransformer?[][] downAttn, Conv2dLayer?[] downSample,
        ResBlock2D midRes0, SpatialTransformer midAttn, ResBlock2D midRes1,
        ResBlock2D[][] upRes, SpatialTransformer?[][] upAttn, Conv2dLayer?[] upSample,
        GroupNormLayer normOut, Conv2dLayer convOut)
    {
        _backend = backend;
        _outChannels = outChannels;
        _convIn = convIn;
        _downRes = downRes; _downAttn = downAttn; _downSample = downSample;
        _midRes0 = midRes0; _midAttn = midAttn; _midRes1 = midRes1;
        _upRes = upRes; _upAttn = upAttn; _upSample = upSample;
        _normOut = normOut; _convOut = convOut;
    }

    public static MuseTalkUNet LoadFromCheckpoint(
        string unetPathOrDir,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        bool useQ8Weights = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(unetPathOrDir);
        string path = unetPathOrDir;
        if (Directory.Exists(unetPathOrDir))
        {
            string pth = Path.Combine(unetPathOrDir, "unet.pth");
            string st = Path.Combine(unetPathOrDir, "diffusion_pytorch_model.safetensors");
            path = File.Exists(pth) ? pth : st;
        }

        using IMuseTalkWeightStore store = path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
            ? new SafetensorsWeightStore(path)
            : new PyTorchZipWeightStore(path);

        return LoadFromStore(store, devicePreference, useQ8Weights);
    }

    internal static MuseTalkUNet LoadFromStore(
        IMuseTalkWeightStore store,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        bool useQ8Weights = true)
    {
        // Precompute exact fixed timestep = 0 embedding:
        // flip_sin_to_cos=true, freq_shift=0 -> [cos(0)=1 x160, sin(0)=0 x160]
        float[] t0Emb = ComputeTimestep0Embedding(store);

        Conv2dLayer LoadC2(string p)
        {
            var wi = store.GetTensorInfo(p + ".weight");
            float[] w = store.ReadAsFloat32Array(p + ".weight");
            float[] b = store.Contains(p + ".bias") ? store.ReadAsFloat32Array(p + ".bias") : new float[(int)wi.Shape[0]];
            return new Conv2dLayer(w, b, (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2], (int)wi.Shape[3]);
        }

        LinearLayer LoadLin(string p)
        {
            var wi = store.GetTensorInfo(p + ".weight");
            float[] w = store.ReadAsFloat32Array(p + ".weight");
            int outC = (int)wi.Shape[0];
            int inC = (int)wi.Shape[1];
            float[]? b = store.Contains(p + ".bias") ? store.ReadAsFloat32Array(p + ".bias") : null;
            return new LinearLayer(w, b, outC, inC);
        }

        GroupNormLayer LoadGn(string p, float eps = 1e-5f) => new(
            store.ReadAsFloat32Array(p + ".weight"),
            store.ReadAsFloat32Array(p + ".bias"),
            NumGroups: 32, Eps: eps);

        LayerNormLayer LoadLn(string p, float eps = 1e-5f) => new(
            store.ReadAsFloat32Array(p + ".weight"),
            store.ReadAsFloat32Array(p + ".bias"),
            Eps: eps);

        float[] PrecomputeTimeBias(string projPrefix)
        {
            var info = store.GetTensorInfo(projPrefix + ".weight");
            int outC = (int)info.Shape[0];
            int inC = (int)info.Shape[1];
            float[] w = store.ReadAsFloat32Array(projPrefix + ".weight");
            float[] b = store.Contains(projPrefix + ".bias") ? store.ReadAsFloat32Array(projPrefix + ".bias") : new float[outC];
            var res = new float[outC];
            for (int r = 0; r < outC; r++)
            {
                float acc = b[r];
                int off = r * inC;
                for (int c = 0; c < inC; c++) acc += w[off + c] * t0Emb[c];
                res[r] = acc;
            }
            return res;
        }

        ResBlock2D LoadRes(string p)
        {
            string scKey = p + ".conv_shortcut.weight";
            return new ResBlock2D(
                LoadGn(p + ".norm1", eps: 1e-5f), LoadC2(p + ".conv1"),
                PrecomputeTimeBias(p + ".time_emb_proj"),
                LoadGn(p + ".norm2", eps: 1e-5f), LoadC2(p + ".conv2"),
                store.Contains(scKey) ? LoadC2(p + ".conv_shortcut") : null);
        }

        SpatialTransformer LoadAttn(string p)
        {
            string tb = p + ".transformer_blocks.0";
            var blk = new TransformerBlock2D(
                LoadLn(tb + ".norm1"), LoadLin(tb + ".attn1.to_q"), LoadLin(tb + ".attn1.to_k"), LoadLin(tb + ".attn1.to_v"), LoadLin(tb + ".attn1.to_out.0"),
                LoadLn(tb + ".norm2"), LoadLin(tb + ".attn2.to_q"), LoadLin(tb + ".attn2.to_k"), LoadLin(tb + ".attn2.to_v"), LoadLin(tb + ".attn2.to_out.0"),
                LoadLn(tb + ".norm3"), LoadLin(tb + ".ff.net.0.proj"), LoadLin(tb + ".ff.net.2"));
            // diffusers SpatialTransformer uses GroupNorm(eps=1e-6) before proj_in
            return new SpatialTransformer(LoadGn(p + ".norm", eps: 1e-6f), LoadLin(p + ".proj_in"), blk, LoadLin(p + ".proj_out"));
        }

        var convIn = LoadC2("conv_in");
        var downRes = new ResBlock2D[4][];
        var downAttn = new SpatialTransformer?[4][];
        var downSample = new Conv2dLayer?[4];
        for (int i = 0; i < 4; i++)
        {
            downRes[i] = [LoadRes($"down_blocks.{i}.resnets.0"), LoadRes($"down_blocks.{i}.resnets.1")];
            bool hasAttn = store.Contains($"down_blocks.{i}.attentions.0.proj_in.weight");
            downAttn[i] = hasAttn
                ? [LoadAttn($"down_blocks.{i}.attentions.0"), LoadAttn($"down_blocks.{i}.attentions.1")]
                : [null, null];
            string dsKey = $"down_blocks.{i}.downsamplers.0.conv.weight";
            downSample[i] = store.Contains(dsKey) ? LoadC2($"down_blocks.{i}.downsamplers.0.conv") : null;
        }

        var midRes0 = LoadRes("mid_block.resnets.0");
        var midAttn = LoadAttn("mid_block.attentions.0");
        var midRes1 = LoadRes("mid_block.resnets.1");

        var upRes = new ResBlock2D[4][];
        var upAttn = new SpatialTransformer?[4][];
        var upSample = new Conv2dLayer?[4];
        for (int i = 0; i < 4; i++)
        {
            upRes[i] =
            [
                LoadRes($"up_blocks.{i}.resnets.0"),
                LoadRes($"up_blocks.{i}.resnets.1"),
                LoadRes($"up_blocks.{i}.resnets.2")
            ];
            bool hasAttn = store.Contains($"up_blocks.{i}.attentions.0.proj_in.weight");
            upAttn[i] = hasAttn
                ? [LoadAttn($"up_blocks.{i}.attentions.0"), LoadAttn($"up_blocks.{i}.attentions.1"), LoadAttn($"up_blocks.{i}.attentions.2")]
                : [null, null, null];
            string usKey = $"up_blocks.{i}.upsamplers.0.conv.weight";
            upSample[i] = store.Contains(usKey) ? LoadC2($"up_blocks.{i}.upsamplers.0.conv") : null;
        }

        var normOut = LoadGn("conv_norm_out", eps: 1e-5f);
        var convOut = LoadC2("conv_out");

        var backend = new MuseTalkComputeBackend(devicePreference, useQ8Weights);
        return new MuseTalkUNet(
            backend, convOut.OutC,
            convIn, downRes, downAttn, downSample,
            midRes0, midAttn, midRes1,
            upRes, upAttn, upSample,
            normOut, convOut);
    }

    private static float[] ComputeTimestep0Embedding(IMuseTalkWeightStore store)
    {
        // Timesteps(320, flip_sin_to_cos=true, freq_shift=0) evaluated at t=0.0f:
        // [cos(0)=1 for 0..159, sin(0)=0 for 160..319]
        var sinEmb = new float[TimeDim];
        for (int i = 0; i < TimeDim / 2; i++) sinEmb[i] = 1.0f;

        static float[] LinearCpu(float[] x, IMuseTalkWeightStore st, string prefix)
        {
            var info = st.GetTensorInfo(prefix + ".weight");
            int outC = (int)info.Shape[0];
            int inC = (int)info.Shape[1];
            float[] w = st.ReadAsFloat32Array(prefix + ".weight");
            float[] b = st.Contains(prefix + ".bias") ? st.ReadAsFloat32Array(prefix + ".bias") : new float[outC];
            var y = new float[outC];
            for (int r = 0; r < outC; r++)
            {
                float acc = b[r];
                int off = r * inC;
                for (int c = 0; c < inC; c++) acc += w[off + c] * x[c];
                y[r] = acc;
            }
            return y;
        }

        float[] h = LinearCpu(sinEmb, store, "time_embedding.linear_1");
        SiluInPlace(h);
        float[] tEmb = LinearCpu(h, store, "time_embedding.linear_2");
        SiluInPlace(tEmb); // Pre-apply SiLU before each ResNet's time_emb_proj!
        return tEmb;
    }

    public static MuseTalkUNet CreateSyntheticForTest(
        int baseCh = 32, int inCh = 8, int outCh = 4, int crossDim = 32, int seed = 202,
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
        LinearLayer Lin(int oc, int ic, bool bias = true) => new(Rand(oc * ic, 0.4f / MathF.Sqrt(ic)), bias ? Rand(oc, 0.02f) : null, oc, ic);
        GroupNormLayer Gn(int c, float eps = 1e-5f) => new(Rand(c, 0.05f, 1.0f), Rand(c, 0.02f), Math.Min(32, c), eps);
        LayerNormLayer Ln(int c) => new(Rand(c, 0.05f, 1.0f), Rand(c, 0.02f), 1e-5f);
        ResBlock2D R(int ic, int oc) => new(Gn(ic), C2(oc, ic, 3), Rand(oc, 0.02f), Gn(oc), C2(oc, oc, 3), ic != oc ? C2(oc, ic, 1) : null);
        SpatialTransformer A(int c) => new(Gn(c, 1e-6f), Lin(c, c), new TransformerBlock2D(
            Ln(c), Lin(c, c, false), Lin(c, c, false), Lin(c, c, false), Lin(c, c),
            Ln(c), Lin(c, c, false), Lin(c, crossDim, false), Lin(c, crossDim, false), Lin(c, c),
            Ln(c), Lin(c * 8, c), Lin(c, c * 4)), Lin(c, c));

        int[] chs = [baseCh, baseCh * 2, baseCh * 4, baseCh * 4];
        var skipCh = new Stack<int>();
        skipCh.Push(chs[0]);

        var downRes = new ResBlock2D[4][];
        var downAttn = new SpatialTransformer?[4][];
        var downSample = new Conv2dLayer?[4];
        int cur = chs[0];
        for (int i = 0; i < 4; i++)
        {
            downRes[i] = [R(cur, chs[i]), R(chs[i], chs[i])];
            cur = chs[i];
            skipCh.Push(cur); skipCh.Push(cur);
            downAttn[i] = i < 3 ? [A(cur), A(cur)] : [null, null];
            if (i < 3) { downSample[i] = C2(cur, cur, 3); skipCh.Push(cur); }
        }

        int midCh = cur;
        var upRes = new ResBlock2D[4][];
        var upAttn = new SpatialTransformer?[4][];
        var upSample = new Conv2dLayer?[4];
        for (int i = 0; i < 4; i++)
        {
            int oc = chs[3 - i];
            upRes[i] = new ResBlock2D[3];
            upAttn[i] = new SpatialTransformer?[3];
            for (int j = 0; j < 3; j++)
            {
                int skip = skipCh.Pop();
                upRes[i][j] = R(cur + skip, oc);
                cur = oc;
                upAttn[i][j] = i > 0 ? A(cur) : null;
            }
            if (i < 3) upSample[i] = C2(cur, cur, 3);
        }

        var backend = new MuseTalkComputeBackend(devicePreference, useQ8Weights: false);
        return new MuseTalkUNet(
            backend, outCh,
            C2(chs[0], inCh, 3), downRes, downAttn, downSample,
            R(midCh, midCh), A(midCh), R(midCh, midCh),
            upRes, upAttn, upSample,
            Gn(cur), C2(outCh, cur, 3));
    }

    /// <summary>
    /// Runs a single MuseTalk 1.5 denoising pass at fixed <c>t = 0</c>:
    /// <paramref name="latent8"/> (<c>[8, latH, latW]</c>) + <paramref name="audioPrompt"/> (<c>[audioSeqLen, crossDim]</c>)
    /// → predicted clean latent <c>[4, latH, latW]</c>.
    /// </summary>
    public float[] Forward(float[] latent8, int latH, int latW, float[] audioPrompt, int audioSeqLen)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var sw = Stopwatch.StartNew();

        var skips = new Stack<(float[] Data, int C, int H, int W)>(12);
        var (feat, h, w) = _backend.Conv2d(latent8, _convIn.InC, latH, latW, _convIn);
        int c = _convIn.OutC;
        skips.Push((feat, c, h, w));

        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                (feat, c) = ApplyRes(feat, c, h, w, _downRes[i][j]);
                if (_downAttn[i][j] != null)
                    feat = ApplySpatialTransformer(feat, c, h, w, _downAttn[i][j]!, audioPrompt, audioSeqLen);
                skips.Push((feat, c, h, w));
            }
            if (_downSample[i] != null)
            {
                // UNet2DConditionModel uses symmetric downsample_padding=1
                (feat, h, w) = _backend.Conv2d(feat, c, h, w, _downSample[i]!, stride: 2, padTop: 1, padBottom: 1, padLeft: 1, padRight: 1);
                skips.Push((feat, c, h, w));
            }
        }

        (feat, c) = ApplyRes(feat, c, h, w, _midRes0);
        feat = ApplySpatialTransformer(feat, c, h, w, _midAttn, audioPrompt, audioSeqLen);
        (feat, c) = ApplyRes(feat, c, h, w, _midRes1);

        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                var (skip, sc, sh, sw2) = skips.Pop();
                if (sh != h || sw2 != w)
                    throw new InvalidOperationException($"Skip spatial mismatch at up[{i}][{j}]: got ({sh},{sw2}), expected ({h},{w}).");
                feat = ConcatChannels(feat, c, skip, sc, h * w);
                c += sc;
                (feat, c) = ApplyRes(feat, c, h, w, _upRes[i][j]);
                if (_upAttn[i][j] != null)
                    feat = ApplySpatialTransformer(feat, c, h, w, _upAttn[i][j]!, audioPrompt, audioSeqLen);
            }
            if (_upSample[i] != null)
            {
                feat = Upsample2xNearest(feat, c, h, w);
                h *= 2; w *= 2;
                (feat, h, w) = _backend.Conv2d(feat, c, h, w, _upSample[i]!);
            }
        }

        feat = GroupNorm(feat, c, h, w, _normOut, silu: true);
        (feat, _, _) = _backend.Conv2d(feat, c, h, w, _convOut);

        LastForwardMs = sw.Elapsed.TotalMilliseconds;
        return feat;
    }

    private (float[] Out, int OutC) ApplyRes(float[] x, int c, int h, int w, ResBlock2D r)
    {
        float[] y = GroupNorm(x, c, h, w, r.Norm1, silu: true);
        (y, _, _) = _backend.Conv2d(y, c, h, w, r.Conv1);
        int oc = r.Conv1.OutC;
        AddChannelBiasInPlace(y, r.TimeBias, oc, h * w);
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

    private float[] ApplySpatialTransformer(
        float[] x, int c, int h, int w, SpatialTransformer st, float[] audioPrompt, int audioSeqLen)
    {
        int hw = h * w;
        float[] norm = GroupNorm(x, c, h, w, st.Norm, silu: false);
        float[] rows = ChannelFirstToRowMajor(norm, c, hw);
        float[] hidden = _backend.LinearBatch(rows, hw, st.ProjIn);

        var tb = st.Block;

        // 1. Self-attention
        float[] n1 = LayerNormRows(hidden, hw, c, tb.Norm1);
        float[] q1 = _backend.LinearBatch(n1, hw, tb.Attn1Q);
        float[] k1 = _backend.LinearBatch(n1, hw, tb.Attn1K);
        float[] v1 = _backend.LinearBatch(n1, hw, tb.Attn1V);
        float[] a1 = MultiHeadAttention(q1, k1, v1, hw, hw, c, NumHeads);
        float[] o1 = _backend.LinearBatch(a1, hw, tb.Attn1Out);
        AddInPlace(hidden, o1);

        // 2. Audio cross-attention (Q: spatial [H*W, C], K/V: audio [50, 384])
        float[] n2 = LayerNormRows(hidden, hw, c, tb.Norm2);
        float[] q2 = _backend.LinearBatch(n2, hw, tb.Attn2Q);
        float[] k2 = _backend.LinearBatch(audioPrompt, audioSeqLen, tb.Attn2K);
        float[] v2 = _backend.LinearBatch(audioPrompt, audioSeqLen, tb.Attn2V);
        float[] a2 = MultiHeadAttention(q2, k2, v2, hw, audioSeqLen, c, NumHeads);
        float[] o2 = _backend.LinearBatch(a2, hw, tb.Attn2Out);
        AddInPlace(hidden, o2);

        // 3. GEGLU feed-forward
        float[] n3 = LayerNormRows(hidden, hw, c, tb.Norm3);
        float[] ffPre = _backend.LinearBatch(n3, hw, tb.Ff0);
        float[] ffAct = GegluSplit(ffPre, hw, tb.Ff2.InC);
        float[] ffOut = _backend.LinearBatch(ffAct, hw, tb.Ff2);
        AddInPlace(hidden, ffOut);

        float[] proj = _backend.LinearBatch(hidden, hw, st.ProjOut);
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
