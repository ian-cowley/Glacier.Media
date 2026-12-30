namespace Glacier.Media.Video.Ltx2;

using System;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Format;

/// <summary>
/// Pure .NET 10 real-weight loader and forward pass matching Lightricks <c>LTX2TextConnectors</c>
/// (<c>connectors/diffusion_pytorch_model.safetensors</c>).
/// Implements exact <c>per_layer_masked_mean_norm(scale_factor=8)</c> over all 49 Gemma 3 hidden states,
/// zero-copy BF16 <c>text_proj_in</c> (<c>[3840, 188160]</c>), front-aligned <c>learnable_registers</c>
/// (<c>[128, 3840]</c>), 1D head-banded split RoPE (<c>base_seq_len=4096</c>), and 2 bidirectional
/// transformer blocks each for video and audio streams.
/// </summary>
public sealed unsafe class Ltx2TextConnectors : IDisposable
{
    private readonly ShardedSafetensorsStore? _store;
    private readonly bool _ownsStore;
    private readonly Ltx2ConnectorsConfig _cfg;
    private readonly byte* _textProjInPtr;
    private readonly string _textProjInDtype;
    private readonly int _textProjOutDim;
    private readonly int _textProjInDim;

    private readonly ConnectorStream _video;
    private readonly ConnectorStream _audio;
    private bool _disposed;

    public Ltx2ConnectorsConfig Config => _cfg;
    public bool HasTrainedWeights => _store != null;

    private sealed class ConnectorBlock
    {
        public required float[] Q_W, Q_B, K_W, K_B, V_W, V_B, O_W, O_B;
        public required float[] NormQ, NormK;
        public required float[] Ff0_W, Ff0_B, Ff2_W, Ff2_B;
    }

    private sealed class ConnectorStream
    {
        public required int NumHeads;
        public required int HeadDim;
        public required int Dim;
        public required int FfnDim;
        public required float[] LearnableRegisters; // [128 * Dim]
        public required int NumRegisters;
        public required ConnectorBlock[] Blocks;
    }

    private Ltx2TextConnectors(
        ShardedSafetensorsStore? store,
        bool ownsStore,
        Ltx2ConnectorsConfig cfg,
        byte* textProjInPtr,
        string textProjInDtype,
        int textProjOutDim,
        int textProjInDim,
        ConnectorStream video,
        ConnectorStream audio)
    {
        _store = store;
        _ownsStore = ownsStore;
        _cfg = cfg;
        _textProjInPtr = textProjInPtr;
        _textProjInDtype = textProjInDtype;
        _textProjOutDim = textProjOutDim;
        _textProjInDim = textProjInDim;
        _video = video;
        _audio = audio;
    }

    public static Ltx2TextConnectors LoadFromDirectory(string connectorsDir, Ltx2ConnectorsConfig? config = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(connectorsDir);
        if (!Directory.Exists(connectorsDir))
            throw new DirectoryNotFoundException($"LTX-2 connectors directory not found: '{connectorsDir}'.");

        var cfg = config ?? new Ltx2ConnectorsConfig();
        var store = ShardedSafetensorsStore.Open(connectorsDir);
        try
        {
            if (!store.TryGetTensor("text_proj_in.weight", out SafetensorsTensorInfo projInfo, out byte* projPtr))
                throw new InvalidDataException($"Missing 'text_proj_in.weight' in '{connectorsDir}'.");

            int outDim = (int)projInfo.Shape[0];
            int inDim = (int)projInfo.Shape[1];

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
                        Q_W = store.ReadAsFloat32Array(bp + "attn1.to_q.weight"),
                        Q_B = store.ReadAsFloat32Array(bp + "attn1.to_q.bias"),
                        K_W = store.ReadAsFloat32Array(bp + "attn1.to_k.weight"),
                        K_B = store.ReadAsFloat32Array(bp + "attn1.to_k.bias"),
                        V_W = store.ReadAsFloat32Array(bp + "attn1.to_v.weight"),
                        V_B = store.ReadAsFloat32Array(bp + "attn1.to_v.bias"),
                        O_W = store.ReadAsFloat32Array(bp + "attn1.to_out.0.weight"),
                        O_B = store.ReadAsFloat32Array(bp + "attn1.to_out.0.bias"),
                        NormQ = store.ReadAsFloat32Array(bp + "attn1.norm_q.weight"),
                        NormK = store.ReadAsFloat32Array(bp + "attn1.norm_k.weight"),
                        Ff0_W = store.ReadAsFloat32Array(bp + "ff.net.0.proj.weight"),
                        Ff0_B = store.ReadAsFloat32Array(bp + "ff.net.0.proj.bias"),
                        Ff2_W = store.ReadAsFloat32Array(bp + "ff.net.2.weight"),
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

            return new Ltx2TextConnectors(store, ownsStore: true, cfg, projPtr, projInfo.Dtype, outDim, inDim, video, audio);
        }
        catch
        {
            store.Dispose();
            throw;
        }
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
        if (packedDim != _textProjInDim)
            throw new InvalidOperationException($"Packed text dim {packedDim} != text_proj_in input dim {_textProjInDim}.");
        if (hiddenStates.Length < seqLen * packedDim)
            throw new ArgumentException("hiddenStates buffer too small.", nameof(hiddenStates));

        // 1. Exact per_layer_masked_mean_norm matching condition_embedder_ltx2.py
        int numValid = 0;
        for (int t = 0; t < seqLen; t++)
            if (attentionMask[t] != 0) numValid++;

        var normed = new float[checked(seqLen * packedDim)];
        const double eps = 1e-6;
        int startValid = leftPadded ? (seqLen - numValid) : 0;
        int endValid = leftPadded ? seqLen : numValid;

        // Per-layer statistics computed across valid (t, d) positions
        var layerMean = new double[numLayers];
        var layerMin = new float[numLayers];
        var layerMax = new float[numLayers];
        Array.Fill(layerMin, float.PositiveInfinity);
        Array.Fill(layerMax, float.NegativeInfinity);

        double denom = numValid * (double)hiddenDim + eps;
        for (int t = startValid; t < endValid; t++)
        {
            int tOff = t * packedDim;
            for (int d = 0; d < hiddenDim; d++)
            {
                int tdOff = tOff + d * numLayers;
                for (int l = 0; l < numLayers; l++)
                {
                    float v = hiddenStates[tdOff + l];
                    layerMean[l] += v;
                    if (v < layerMin[l]) layerMin[l] = v;
                    if (v > layerMax[l]) layerMax[l] = v;
                }
            }
        }
        var invRange = new float[numLayers];
        var meanF = new float[numLayers];
        for (int l = 0; l < numLayers; l++)
        {
            meanF[l] = (float)(layerMean[l] / denom);
            float range = layerMax[l] - layerMin[l] + (float)eps;
            invRange[l] = numValid > 0 ? scaleFactor / range : 0f;
        }

        for (int t = startValid; t < endValid; t++)
        {
            int tOff = t * packedDim;
            for (int d = 0; d < hiddenDim; d++)
            {
                int tdOff = tOff + d * numLayers;
                for (int l = 0; l < numLayers; l++)
                    normed[tdOff + l] = (hiddenStates[tdOff + l] - meanF[l]) * invRange[l];
            }
        }

        // 2. Zero-copy BF16 projection: [seqLen, 188160] * W[3840, 188160]^T -> [seqLen, 3840]
        var projOut = new float[checked(seqLen * _textProjOutDim)];
        fixed (float* pNorm = normed)
        fixed (float* pProj = projOut)
        {
            float* normPtr = pNorm;
            float* outPtr = pProj;
            byte* wPtr = _textProjInPtr;
            int outDim = _textProjOutDim;
            int inDim = _textProjInDim;
            var dtype = _textProjInDtype;
            int sStart = startValid;
            int sEnd = endValid;

            // Only compute rows for valid (non-padded) tokens; padded rows are overwritten with learnable_registers
            Parallel.For(0, outDim, r =>
            {
                if (string.Equals(dtype, "BF16", StringComparison.Ordinal))
                {
                    ushort* wr = (ushort*)wPtr + (long)r * inDim;
                    for (int t = sStart; t < sEnd; t++)
                    {
                        float* xt = normPtr + (long)t * inDim;
                        float sum = 0f;
                        for (int c = 0; c < inDim; c++)
                            sum += xt[c] * BitConverter.UInt32BitsToSingle((uint)wr[c] << 16);
                        outPtr[(long)t * outDim + r] = sum;
                    }
                }
                else
                {
                    float* wr = (float*)wPtr + (long)r * inDim;
                    for (int t = sStart; t < sEnd; t++)
                    {
                        float* xt = normPtr + (long)t * inDim;
                        float sum = 0f;
                        for (int c = 0; c < inDim; c++)
                            sum += xt[c] * wr[c];
                        outPtr[(long)t * outDim + r] = sum;
                    }
                }
            });
        }

        float[] videoEmbeds = RunConnectorStream(_video, projOut, seqLen, attentionMask);
        float[] audioEmbeds = RunConnectorStream(_audio, projOut, seqLen, attentionMask);
        return (videoEmbeds, audioEmbeds);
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
            // Self-attention with RMSNorm (non-affine), QK RMSNorm, head-banded 1D split RoPE
            RmsNormNoAffine(x, normBuf, seqLen, dim, 1e-6f);
            Linear(normBuf, blk.Q_W, blk.Q_B, q, dim, dim, seqLen);
            Linear(normBuf, blk.K_W, blk.K_B, k, dim, dim, seqLen);
            Linear(normBuf, blk.V_W, blk.V_B, v, dim, dim, seqLen);
            RmsNormAffine(q, blk.NormQ, q, seqLen, dim, 1e-6f);
            RmsNormAffine(k, blk.NormK, k, seqLen, dim, 1e-6f);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(q, cos, sin, seqLen, stream.NumHeads, stream.HeadDim);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(k, cos, sin, seqLen, stream.NumHeads, stream.HeadDim);
            AttentionBidirectional(q, k, v, attn, seqLen, stream.NumHeads, stream.HeadDim, scale);
            Linear(attn, blk.O_W, blk.O_B, outBuf, dim, dim, seqLen);
            for (int i = 0; i < x.Length; i++) x[i] += outBuf[i];

            // FFN: RMSNorm -> Linear -> GELU-approx -> Linear
            RmsNormNoAffine(x, normBuf, seqLen, dim, 1e-6f);
            Linear(normBuf, blk.Ff0_W, blk.Ff0_B, ffn, dim, stream.FfnDim, seqLen);
            for (int i = 0; i < ffn.Length; i++)
            {
                float z = ffn[i];
                ffn[i] = 0.5f * z * (1f + MathF.Tanh(0.7978845608f * (z + 0.044715f * z * z * z)));
            }
            Linear(ffn, blk.Ff2_W, blk.Ff2_B, outBuf, stream.FfnDim, dim, seqLen);
            for (int i = 0; i < x.Length; i++) x[i] += outBuf[i];
        }

        // Final norm_out (non-affine RMSNorm)
        RmsNormNoAffine(x, normBuf, seqLen, dim, 1e-6f);
        return normBuf;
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

    private static void Linear(float[] x, float[] w, float[] b, float[] y, int cols, int rows, int tokens)
    {
        Parallel.For(0, tokens, t =>
        {
            int xOff = t * cols;
            int yOff = t * rows;
            for (int r = 0; r < rows; r++)
            {
                int wOff = r * cols;
                float sum = b[r];
                for (int c = 0; c < cols; c++)
                    sum += w[wOff + c] * x[xOff + c];
                y[yOff + r] = sum;
            }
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
        if (_ownsStore)
            _store?.Dispose();
    }
}
