namespace Glacier.Media.Audio.Kitten;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Pure C# ALBERT (A Lite BERT) Transformer encoder for KittenTTS and Kokoro-82M text conditioning.
/// Config- and shape-driven with parallel head-level SIMD self-attention and pooled scratch buffers.
/// </summary>
public sealed unsafe class AlbertEncoder
{
    private readonly float[] _wordEmbeddings;      // [VocabSize * EmbedDim]
    private readonly float[] _tokenTypeEmbeddings; // [TokenTypes * EmbedDim]
    private readonly float[] _positionEmbeddings;  // [MaxPos * EmbedDim]
    private readonly float[] _embedNormWeight;     // [EmbedDim]
    private readonly float[] _embedNormBias;       // [EmbedDim]

    private readonly float[] _mappingWeight;       // [HiddenDim * EmbedDim]
    private readonly float[] _mappingBias;         // [HiddenDim]

    // Shared attention
    private readonly float[] _queryWeight;         // [HiddenDim * HiddenDim]
    private readonly float[] _queryBias;
    private readonly float[] _keyWeight;
    private readonly float[] _keyBias;
    private readonly float[] _valueWeight;
    private readonly float[] _valueBias;
    private readonly float[] _denseWeight;
    private readonly float[] _denseBias;
    private readonly float[] _attnNormWeight;
    private readonly float[] _attnNormBias;

    // Shared FFN
    private readonly float[] _ffnWeight;           // [FfnDim * HiddenDim]
    private readonly float[] _ffnBias;
    private readonly float[] _ffnOutWeight;        // [HiddenDim * FfnDim]
    private readonly float[] _ffnOutBias;
    private readonly float[] _fullNormWeight;
    private readonly float[] _fullNormBias;

    // Final output projection: HiddenDim -> OutputDim
    private readonly float[] _bertEncoderWeight;   // [OutputDim * HiddenDim]
    private readonly float[] _bertEncoderBias;

    public int VocabSize { get; }
    public int EmbedDim { get; }
    public int HiddenDim { get; }
    public int FfnDim { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int NumLayers { get; }
    public int MaxPos { get; }
    public int OutputDim { get; }

    public AlbertEncoder(SafetensorsFile file)
        : this(file, config: null)
    {
    }

    public AlbertEncoder(SafetensorsFile file, KittenConfig? config)
    {
        bool allowHalf = config?.AllowHalfPrecisionWeights ?? false;

        _wordEmbeddings = LoadArray(file, "bert.embeddings.word_embeddings.weight", allowHalf);
        _tokenTypeEmbeddings = LoadArray(file, "bert.embeddings.token_type_embeddings.weight", allowHalf);
        _positionEmbeddings = LoadArray(file, "bert.embeddings.position_embeddings.weight", allowHalf);
        _embedNormWeight = LoadArray(file, "bert.embeddings.LayerNorm.weight", allowHalf);
        _embedNormBias = LoadArray(file, "bert.embeddings.LayerNorm.bias", allowHalf);

        _mappingWeight = LoadArray(file, "bert.encoder.embedding_hidden_mapping_in.weight", allowHalf);
        _mappingBias = LoadArray(file, "bert.encoder.embedding_hidden_mapping_in.bias", allowHalf);

        string prefix = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
        _queryWeight = LoadArray(file, prefix + "attention.query.weight", allowHalf);
        _queryBias = LoadArray(file, prefix + "attention.query.bias", allowHalf);
        _keyWeight = LoadArray(file, prefix + "attention.key.weight", allowHalf);
        _keyBias = LoadArray(file, prefix + "attention.key.bias", allowHalf);
        _valueWeight = LoadArray(file, prefix + "attention.value.weight", allowHalf);
        _valueBias = LoadArray(file, prefix + "attention.value.bias", allowHalf);
        _denseWeight = LoadArray(file, prefix + "attention.dense.weight", allowHalf);
        _denseBias = LoadArray(file, prefix + "attention.dense.bias", allowHalf);
        _attnNormWeight = LoadArray(file, prefix + "attention.LayerNorm.weight", allowHalf);
        _attnNormBias = LoadArray(file, prefix + "attention.LayerNorm.bias", allowHalf);

        _ffnWeight = LoadArray(file, prefix + "ffn.weight", allowHalf);
        _ffnBias = LoadArray(file, prefix + "ffn.bias", allowHalf);
        _ffnOutWeight = LoadArray(file, prefix + "ffn_output.weight", allowHalf);
        _ffnOutBias = LoadArray(file, prefix + "ffn_output.bias", allowHalf);
        _fullNormWeight = LoadArray(file, prefix + "full_layer_layer_norm.weight", allowHalf);
        _fullNormBias = LoadArray(file, prefix + "full_layer_layer_norm.bias", allowHalf);

        _bertEncoderWeight = LoadArray(file, "bert_encoder.weight", allowHalf);
        _bertEncoderBias = LoadArray(file, "bert_encoder.bias", allowHalf);

        var wordShape = file.Tensors["bert.embeddings.word_embeddings.weight"].Shape;
        var posShape = file.Tensors["bert.embeddings.position_embeddings.weight"].Shape;
        var mapShape = file.Tensors["bert.encoder.embedding_hidden_mapping_in.weight"].Shape;
        var ffnShape = file.Tensors[prefix + "ffn.weight"].Shape;
        var outShape = file.Tensors["bert_encoder.weight"].Shape;

        VocabSize = checked((int)wordShape[0]);
        EmbedDim = checked((int)wordShape[1]);
        MaxPos = checked((int)posShape[0]);
        HiddenDim = checked((int)mapShape[0]);
        FfnDim = checked((int)ffnShape[0]);
        OutputDim = checked((int)outShape[0]);
        NumLayers = config?.BertNumLayers > 0 ? config.BertNumLayers : 12;

        int reqHeads = config?.BertNHeads > 0 ? config.BertNHeads : 12;
        if (HiddenDim % reqHeads != 0)
        {
            reqHeads = Math.Max(1, HiddenDim / 64);
            while (reqHeads > 1 && HiddenDim % reqHeads != 0) reqHeads--;
        }
        NumHeads = reqHeads;
        HeadDim = HiddenDim / NumHeads;
    }

    private static float[] LoadArray(SafetensorsFile file, string tensorName, bool allowHalf)
        => KittenSafetensorsLoader.LoadFloatArray(file, tensorName, allowHalfPrecision: allowHalf);

    /// <summary>
    /// Forward pass through ALBERT transformer encoder.
    /// Returns output tensor <c>[seqLen, OutputDim]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] Forward(ReadOnlySpan<int> inputIds)
    {
        int seqLen = inputIds.Length;
        if (seqLen == 0) return Array.Empty<float>();

        int embLen = checked(seqLen * EmbedDim);
        int hiddenLen = checked(seqLen * HiddenDim);
        int ffnLen = checked(seqLen * FfnDim);
        int outLen = checked(seqLen * OutputDim);

        using var embBuf = AudioScratchPool.Rent(embLen);
        using var hiddenBuf = AudioScratchPool.Rent(hiddenLen);
        using var qBuf = AudioScratchPool.Rent(hiddenLen);
        using var kBuf = AudioScratchPool.Rent(hiddenLen);
        using var vBuf = AudioScratchPool.Rent(hiddenLen);
        using var ctxBuf = AudioScratchPool.Rent(hiddenLen);
        using var denseOutBuf = AudioScratchPool.Rent(hiddenLen);
        using var attnNormBuf = AudioScratchPool.Rent(hiddenLen);
        using var ffnMidBuf = AudioScratchPool.Rent(ffnLen);
        using var ffnOutBuf = AudioScratchPool.Rent(hiddenLen);

        Span<float> embSpan = embBuf.Span;
        Span<float> hiddenSpan = hiddenBuf.Span;
        Span<float> qSpanAll = qBuf.Span;
        Span<float> kSpanAll = kBuf.Span;
        Span<float> vSpanAll = vBuf.Span;
        Span<float> ctxSpan = ctxBuf.Span;
        Span<float> denseOutSpan = denseOutBuf.Span;
        Span<float> attnNormSpan = attnNormBuf.Span;
        Span<float> ffnMidSpan = ffnMidBuf.Span;
        Span<float> ffnOutSpan = ffnOutBuf.Span;

        int maxToken = VocabSize - 1;
        int maxPosIdx = MaxPos - 1;

        // 1. Embeddings: word + type (0) + position
        for (int i = 0; i < seqLen; i++)
        {
            int token = Math.Clamp(inputIds[i], 0, maxToken);
            int pos = Math.Clamp(i, 0, maxPosIdx);

            int embOffset = i * EmbedDim;
            int wordOffset = token * EmbedDim;
            int posOffset = pos * EmbedDim;

            for (int d = 0; d < EmbedDim; d++)
            {
                embSpan[embOffset + d] = _wordEmbeddings[wordOffset + d] +
                                         _tokenTypeEmbeddings[d] +
                                         _positionEmbeddings[posOffset + d];
            }
        }

        KittenTensorOps.LayerNorm(embSpan, _embedNormWeight, _embedNormBias, embSpan, seqLen, EmbedDim);

        // 2. Embedding to Hidden Mapping
        KittenTensorOps.BatchLinear(embSpan, _mappingWeight, _mappingBias, hiddenSpan, seqLen, EmbedDim, HiddenDim);

        float scale = 1.0f / MathF.Sqrt(HeadDim);

        // 3. Shared Transformer Layers
        for (int layer = 0; layer < NumLayers; layer++)
        {
            KittenTensorOps.BatchLinear(hiddenSpan, _queryWeight, _queryBias, qSpanAll, seqLen, HiddenDim, HiddenDim);
            KittenTensorOps.BatchLinear(hiddenSpan, _keyWeight, _keyBias, kSpanAll, seqLen, HiddenDim, HiddenDim);
            KittenTensorOps.BatchLinear(hiddenSpan, _valueWeight, _valueBias, vSpanAll, seqLen, HiddenDim, HiddenDim);

            // Parallel multi-head self-attention with contiguous SIMD FMA V-accumulation
            ExecuteMultiHeadAttention(qBuf.RawArray, kBuf.RawArray, vBuf.RawArray, ctxBuf.RawArray, seqLen, scale);

            KittenTensorOps.BatchLinear(ctxSpan, _denseWeight, _denseBias, denseOutSpan, seqLen, HiddenDim, HiddenDim);
            SimdAudioMath.AddInPlace(denseOutSpan, hiddenSpan);
            KittenTensorOps.LayerNorm(denseOutSpan, _attnNormWeight, _attnNormBias, attnNormSpan, seqLen, HiddenDim);

            KittenTensorOps.BatchLinear(attnNormSpan, _ffnWeight, _ffnBias, ffnMidSpan, seqLen, HiddenDim, FfnDim);
            KittenTensorOps.GeluInPlace(ffnMidSpan);
            KittenTensorOps.BatchLinear(ffnMidSpan, _ffnOutWeight, _ffnOutBias, ffnOutSpan, seqLen, FfnDim, HiddenDim);

            SimdAudioMath.AddInPlace(ffnOutSpan, attnNormSpan);
            KittenTensorOps.LayerNorm(ffnOutSpan, _fullNormWeight, _fullNormBias, hiddenSpan, seqLen, HiddenDim);
        }

        // 4. Final output projection: HiddenDim -> OutputDim
        float[] output = new float[outLen];
        KittenTensorOps.BatchLinear(hiddenSpan, _bertEncoderWeight, _bertEncoderBias, output, seqLen, HiddenDim, OutputDim);
        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ExecuteMultiHeadAttention(float[] qArr, float[] kArr, float[] vArr, float[] ctxArr, int seqLen, float scale)
    {
        int numHeads = NumHeads;
        int headDim = HeadDim;
        int hiddenDim = HiddenDim;

        fixed (float* pQ = qArr, pK = kArr, pV = vArr, pCtx = ctxArr)
        {
            float* qPtr = pQ, kPtr = pK, vPtr = pV, ctxPtr = pCtx;

            if (numHeads >= 2 && seqLen >= 8)
            {
                Parallel.For(0, numHeads, h =>
                {
                    RunAttentionHead(qPtr, kPtr, vPtr, ctxPtr, h, seqLen, headDim, hiddenDim, scale);
                });
            }
            else
            {
                for (int h = 0; h < numHeads; h++)
                {
                    RunAttentionHead(qPtr, kPtr, vPtr, ctxPtr, h, seqLen, headDim, hiddenDim, scale);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunAttentionHead(
        float* qPtr,
        float* kPtr,
        float* vPtr,
        float* ctxPtr,
        int head,
        int seqLen,
        int headDim,
        int hiddenDim,
        float scale)
    {
        int headOffset = head * headDim;
        using var scoresBuf = AudioScratchPool.Rent(seqLen);
        Span<float> scores = scoresBuf.Span;

        for (int qi = 0; qi < seqLen; qi++)
        {
            float* qRow = qPtr + (nint)qi * hiddenDim + headOffset;
            for (int ki = 0; ki < seqLen; ki++)
            {
                float* kRow = kPtr + (nint)ki * hiddenDim + headOffset;
                scores[ki] = KittenTensorOps.DotPtr(qRow, kRow, headDim) * scale;
            }

            SimdAudioMath.SoftmaxInPlace(scores);

            float* outRow = ctxPtr + (nint)qi * hiddenDim + headOffset;
            new Span<float>(outRow, headDim).Clear();

            for (int ki = 0; ki < seqLen; ki++)
            {
                float w = scores[ki];
                if (w == 0.0f) continue;
                float* vRow = vPtr + (nint)ki * hiddenDim + headOffset;

                int d = 0;
                if (Vector512.IsHardwareAccelerated && headDim >= 16)
                {
                    var vW = Vector512.Create(w);
                    for (; d <= headDim - 16; d += 16)
                        Vector512.FusedMultiplyAdd(Vector512.Load(vRow + d), vW, Vector512.Load(outRow + d)).Store(outRow + d);
                }
                if (Vector256.IsHardwareAccelerated && d <= headDim - 8)
                {
                    var vW = Vector256.Create(w);
                    for (; d <= headDim - 8; d += 8)
                        Vector256.FusedMultiplyAdd(Vector256.Load(vRow + d), vW, Vector256.Load(outRow + d)).Store(outRow + d);
                }
                for (; d < headDim; d++)
                    outRow[d] += w * vRow[d];
            }
        }
    }
}
