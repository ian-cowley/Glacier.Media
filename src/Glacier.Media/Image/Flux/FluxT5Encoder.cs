namespace Glacier.Media.Image.Flux;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

/// <summary>
/// Pure C# .NET 10 hardware SIMD inference engine for Google T5-v1.1-XXL text encoder (GGUF).
/// Parses SentencePiece unigram vocabulary and executes 24 layers of quantized / FP32 multi-head
/// attention and GEGLU feed-forward networks with PAD-token short-circuiting and AVX-512/AVX2 SIMD.
/// </summary>
public sealed unsafe class FluxT5Encoder : IPromptConditioningProvider
{
    public const int HiddenDim = 4096;
    public const int IntermediateDim = 10240;
    public const int NumHeads = 64;
    public const int HeadDim = 64;
    public const int NumLayers = 24;

    private readonly GgufFile _gguf;
    private readonly Dictionary<string, int> _pieceToId;
    private readonly float[] _pieceScores;
    private readonly int _vocabSize;
    private readonly int _eosTokenId;
    private readonly int _unkTokenId;
    private readonly int _padTokenId;
    private readonly GgufTensorInfo _tokenEmbd;
    private readonly GgufTensorInfo _outputNorm;
    private readonly GgufTensorInfo _relBias;
    private readonly LayerWeights[] _layers;
    private readonly int _hiddenDim;
    private readonly int _intermediateDim;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly int _numLayers;
    private readonly int _numRelBiasBuckets;
    private readonly bool _hasPerLayerRelBias;
    private bool _disposed;

    public int EmbeddingDim => _hiddenDim;
    public int MaxSequenceLength => 512;
    public int LayerCount => _numLayers;
    public int HeadCount => _numHeads;
    public int FeedForwardDim => _intermediateDim;
    public bool HasPerLayerRelativeBias => _hasPerLayerRelBias;
    internal int LastEncodedActiveTokenCount { get; private set; }

    private sealed class LayerWeights
    {
        public GgufTensorInfo AttnNorm = null!;
        public GgufTensorInfo AttnQ = null!;
        public GgufTensorInfo AttnK = null!;
        public GgufTensorInfo AttnV = null!;
        public GgufTensorInfo AttnO = null!;
        public GgufTensorInfo? RelBias;
        public GgufTensorInfo FfnNorm = null!;
        public GgufTensorInfo FfnGate = null!;
        public GgufTensorInfo FfnUp = null!;
        public GgufTensorInfo FfnDown = null!;
    }

    private FluxT5Encoder(GgufFile gguf)
    {
        _gguf = gguf;

        // 1. Parse SentencePiece tokenizer metadata
        var tokensList = _gguf.GetMetadataList("tokenizer.ggml.tokens")
            ?? throw new InvalidDataException("Missing 'tokenizer.ggml.tokens' in T5 GGUF model.");
        var scoresList = _gguf.GetMetadataList("tokenizer.ggml.scores");

        _vocabSize = tokensList.Count;
        _pieceToId = new Dictionary<string, int>(_vocabSize, StringComparer.Ordinal);
        _pieceScores = new float[_vocabSize];

        for (int i = 0; i < _vocabSize; i++)
        {
            string piece = tokensList[i]?.ToString() ?? "";
            _pieceToId[piece] = i;
            if (scoresList != null && i < scoresList.Count && scoresList[i] is float f)
            {
                _pieceScores[i] = f;
            }
        }

        _eosTokenId = ReadOptionalTokenId(_gguf, "tokenizer.ggml.eos_token_id", defaultId: 1, _vocabSize);
        _unkTokenId = ReadOptionalTokenId(_gguf, "tokenizer.ggml.unknown_token_id", defaultId: 2, _vocabSize);
        _padTokenId = ReadOptionalTokenId(_gguf, "tokenizer.ggml.padding_token_id", defaultId: 0, _vocabSize);

        // 2. Load Embeddings and Normalization
        _tokenEmbd = _gguf.Tensors["token_embd.weight"];
        _outputNorm = _gguf.Tensors["enc.output_norm.weight"];
        _relBias = _gguf.Tensors["enc.blk.0.attn_rel_b.weight"];

        // 3. Discover available Transformer Encoder Layers (24 on standard T5-XXL, fewer supported for synthetic test GGUFs)
        var layerList = new List<LayerWeights>(NumLayers);
        bool hasPerLayerRelBias = false;
        for (int l = 0; l < NumLayers; l++)
        {
            string prefix = $"enc.blk.{l}.";
            if (!_gguf.Tensors.ContainsKey(prefix + "attn_norm.weight"))
                break;

            GgufTensorInfo? layerRelBias = _gguf.Tensors.TryGetValue(prefix + "attn_rel_b.weight", out var rb) ? rb : null;
            if (l > 0 && layerRelBias != null)
                hasPerLayerRelBias = true;

            layerList.Add(new LayerWeights
            {
                AttnNorm = _gguf.Tensors[prefix + "attn_norm.weight"],
                AttnQ = _gguf.Tensors[prefix + "attn_q.weight"],
                AttnK = _gguf.Tensors[prefix + "attn_k.weight"],
                AttnV = _gguf.Tensors[prefix + "attn_v.weight"],
                AttnO = _gguf.Tensors[prefix + "attn_o.weight"],
                RelBias = layerRelBias,
                FfnNorm = _gguf.Tensors[prefix + "ffn_norm.weight"],
                FfnGate = _gguf.Tensors[prefix + "ffn_gate.weight"],
                FfnUp = _gguf.Tensors[prefix + "ffn_up.weight"],
                FfnDown = _gguf.Tensors[prefix + "ffn_down.weight"],
            });
        }

        if (layerList.Count == 0)
            throw new InvalidDataException("No 'enc.blk.0.attn_norm.weight' layers found in T5 GGUF model.");

        _layers = layerList.ToArray();
        _numLayers = _layers.Length;
        _hasPerLayerRelBias = hasPerLayerRelBias;

        // Infer model dimensions from 2D tensor shapes when present (preserving default T5-XXL constants
        // for 1-element mock GGUFs used in tokenizer unit tests).
        _hiddenDim = (_tokenEmbd.Dimensions.Length >= 2 && _tokenEmbd.Dimensions[0] >= 16)
            ? checked((int)_tokenEmbd.Dimensions[0])
            : HiddenDim;

        _numHeads = (_relBias.Dimensions.Length >= 2 &&
                     _relBias.Dimensions[0] >= 1 &&
                     _hiddenDim % (int)_relBias.Dimensions[0] == 0)
            ? checked((int)_relBias.Dimensions[0])
            : (_hiddenDim % NumHeads == 0 ? NumHeads : 1);

        _headDim = _hiddenDim / _numHeads;
        _numRelBiasBuckets = (_relBias.Dimensions.Length >= 2 && _relBias.Dimensions[1] >= 2)
            ? checked((int)_relBias.Dimensions[1])
            : 32;

        _intermediateDim = (_layers[0].FfnGate.Dimensions.Length >= 2 && _layers[0].FfnGate.Dimensions[1] >= 16)
            ? checked((int)_layers[0].FfnGate.Dimensions[1])
            : IntermediateDim;
    }

    public static FluxT5Encoder Open(string ggufPath)
    {
        var gguf = GgufFile.Open(ggufPath);
        try
        {
            return new FluxT5Encoder(gguf);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Tokenizes prompt string into T5 SentencePiece token IDs with EOS and padding.
    /// Also returns the number of valid tokens (including EOS).
    /// </summary>
    public (int[] Tokens, int ValidCount) Tokenize(string prompt, int maxTokens = 64)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompt);
        if (maxTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxTokens), "maxTokens must be positive.");

        string cleaned = prompt.Trim();
        if (string.IsNullOrWhiteSpace(cleaned))
        {
            var res = new int[maxTokens];
            if (_padTokenId != 0) Array.Fill(res, _padTokenId);
            res[0] = _eosTokenId; // EOS only
            return (res, 1);
        }

        // Preprocess: prepend SentencePiece space prefix (\u2581) and replace spaces
        if (!cleaned.StartsWith(" ", StringComparison.Ordinal) && !cleaned.StartsWith("\u2581", StringComparison.Ordinal))
        {
            cleaned = "\u2581" + cleaned;
        }
        cleaned = cleaned.Replace(' ', '\u2581');

        // SentencePiece Unigram tokenization via Viterbi dynamic programming (zero-Substring span lookup + pooled DP buffers)
        int n = cleaned.Length;
        var floatPool = ArrayPool<float>.Shared;
        var intPool = ArrayPool<int>.Shared;

        float[] bestScore = floatPool.Rent(n + 1);
        int[] bestToken = intPool.Rent(n + 1);
        int[] bestPrev = intPool.Rent(n + 1);
        int[] backtrack = intPool.Rent(n);

        try
        {
            Array.Fill(bestScore, float.NegativeInfinity, 0, n + 1);
            Array.Fill(bestToken, -1, 0, n + 1);
            Array.Fill(bestPrev, -1, 0, n + 1);
            bestScore[0] = 0f;

            var pieceLookup = _pieceToId.GetAlternateLookup<ReadOnlySpan<char>>();
            ReadOnlySpan<char> cleanedSpan = cleaned.AsSpan();

            for (int i = 0; i < n; i++)
            {
                if (float.IsNegativeInfinity(bestScore[i])) continue;

                int maxSubLen = Math.Min(32, n - i);
                for (int len = 1; len <= maxSubLen; len++)
                {
                    if (pieceLookup.TryGetValue(cleanedSpan.Slice(i, len), out int tid))
                    {
                        float sc = bestScore[i] + _pieceScores[tid];
                        if (sc > bestScore[i + len])
                        {
                            bestScore[i + len] = sc;
                            bestToken[i + len] = tid;
                            bestPrev[i + len] = i;
                        }
                    }
                }

                // Fallback for single unknown char if no path found
                if (bestToken[i + 1] == -1)
                {
                    bestScore[i + 1] = bestScore[i] - 100.0f;
                    bestToken[i + 1] = _unkTokenId; // <unk>
                    bestPrev[i + 1] = i;
                }
            }

            // Backtrack into pooled buffer
            int count = 0;
            int curr = n;
            while (curr > 0)
            {
                backtrack[count++] = bestToken[curr];
                curr = bestPrev[curr];
            }

            // Write forward up to maxTokens - 1, then append EOS; remaining slots are PAD
            var result = new int[maxTokens];
            if (_padTokenId != 0) Array.Fill(result, _padTokenId);
            int outIdx = 0;
            for (int i = count - 1; i >= 0 && outIdx < maxTokens - 1; i--)
            {
                result[outIdx++] = backtrack[i];
            }
            result[outIdx++] = _eosTokenId; // EOS
            return (result, outIdx);
        }
        finally
        {
            floatPool.Return(bestScore);
            intPool.Return(bestToken);
            intPool.Return(bestPrev);
            intPool.Return(backtrack);
        }
    }

    /// <inheritdoc />
    public (float[] SequenceEmbeddings, int SeqLen, float[]? PooledEmbedding) EncodePrompt(
        string prompt,
        int? maxTokens = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompt);

        int seqLen = maxTokens ?? 64;
        if (seqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxTokens), "maxTokens must be positive.");

        float[] embeds = Encode(prompt, seqLen);
        return (embeds, seqLen, null);
    }

    /// <summary>
    /// Executes T5-XXL forward inference, returning only the valid semantic tokens without padding.
    /// Shape: <c>[validCount, EmbeddingDim]</c>.
    /// </summary>
    public (float[] embeds, int validCount) EncodeWithCount(string prompt, int maxSeqLen = 512)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompt);
        if (maxSeqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxSeqLen), "maxSeqLen must be positive.");

        var (tokens, validCount) = Tokenize(prompt, maxSeqLen);
        if (validCount <= 0) validCount = 1;

        float[] validOnly = EncodeCore(tokens, validCount, outputSeqLen: validCount, skipPadding: true);
        return (validOnly, validCount);
    }

    /// <summary>
    /// Executes T5-XXL forward inference to produce semantic context tokens for FLUX / Wan DiT.
    /// Shape: <c>[seqLen, EmbeddingDim]</c>. Valid tokens are computed with PAD-skipping; pad rows remain zero.
    /// </summary>
    public float[] Encode(string prompt, int seqLen = 64)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompt);
        if (seqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(seqLen), "seqLen must be positive.");

        var (tokens, validCount) = Tokenize(prompt, seqLen);
        return EncodeCore(tokens, validCount, outputSeqLen: seqLen, skipPadding: true);
    }

    internal float[] EncodeWithPadSkipOption(string prompt, int seqLen, bool skipPadding)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompt);
        if (seqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(seqLen), "seqLen must be positive.");

        var (tokens, validCount) = Tokenize(prompt, seqLen);
        return EncodeCore(tokens, validCount, outputSeqLen: seqLen, skipPadding: skipPadding);
    }

    private float[] EncodeCore(int[] tokens, int validCount, int outputSeqLen, bool skipPadding)
    {
        validCount = Math.Clamp(validCount, 1, outputSeqLen);

        int hiddenDim = _hiddenDim;
        int interDim = _intermediateDim;
        int numHeads = _numHeads;
        int headDim = _headDim;
        int numBuckets = _numRelBiasBuckets;

        // When PAD-skip is active, allocate and evaluate embeddings, RMSNorm, Q/K/V, and relative bias
        // strictly for validCount tokens — mathematically identical since attention masks out [validCount..outputSeqLen)
        // and final output zeroes pad rows.
        int activeLen = skipPadding ? validCount : outputSeqLen;
        LastEncodedActiveTokenCount = activeLen;

        nuint hiddenBytes = checked((nuint)((long)activeLen * hiddenDim * sizeof(float)));
        nuint ffnBytes = checked((nuint)((long)validCount * interDim * sizeof(float)));

        float* hidden = (float*)NativeMemory.AlignedAlloc(hiddenBytes, 64);
        float* normBuf = (float*)NativeMemory.AlignedAlloc(hiddenBytes, 64);
        float* q = (float*)NativeMemory.AlignedAlloc(hiddenBytes, 64);
        float* k = (float*)NativeMemory.AlignedAlloc(hiddenBytes, 64);
        float* v = (float*)NativeMemory.AlignedAlloc(hiddenBytes, 64);
        float* attnOut = (float*)NativeMemory.AlignedAlloc(checked((nuint)((long)validCount * hiddenDim * sizeof(float))), 64);
        float* ffnGate = (float*)NativeMemory.AlignedAlloc(ffnBytes, 64);
        float* ffnUp = (float*)NativeMemory.AlignedAlloc(ffnBytes, 64);

        int relBiasTableLen = checked(numHeads * validCount * validCount);
        float[] relBiasTable = ArrayPool<float>.Shared.Rent(relBiasTableLen);

        try
        {
            // 1. Initial token embeddings: [activeLen, hiddenDim]
            byte* embdData = _gguf.GetTensorPointer(_tokenEmbd);
            for (int s = 0; s < activeLen; s++)
            {
                int tid = tokens[s];
                QuantKernels.ExtractEmbedding(_tokenEmbd.Type, embdData, tid, hidden + (nint)s * hiddenDim, hiddenDim);
            }

            // 2. Precompute Relative Position Bias table strictly for [numHeads, validCount, validCount]
            //    For T5-v1.1 (shared_pos=true), computed once from layer 0.
            //    For UMT5-XXL (shared_pos=false), recomputed per layer whenever layer.RelBias is present.
            int validSq = validCount * validCount;
            FillRelBiasTable(relBiasTable, _relBias, validCount, numHeads, numBuckets);

            // 3. Transformer Encoder Layers
            int validHiddenCount = checked(validCount * hiddenDim);
            int validInterCount = checked(validCount * interDim);

            for (int l = 0; l < _numLayers; l++)
            {
                var layer = _layers[l];

                if (_hasPerLayerRelBias && l > 0 && layer.RelBias != null)
                {
                    FillRelBiasTable(relBiasTable, layer.RelBias, validCount, numHeads, numBuckets);
                }

                // Pre-Attention RMSNorm (strictly on activeLen tokens)
                ApplyRMSNorm(hidden, normBuf, layer.AttnNorm, activeLen, hiddenDim);

                // Q, K, V Projections (strictly on activeLen tokens)
                QuantKernels.MatMulBatch(layer.AttnQ.Type, _gguf.GetTensorPointer(layer.AttnQ), normBuf, q, hiddenDim, hiddenDim, activeLen);
                QuantKernels.MatMulBatch(layer.AttnK.Type, _gguf.GetTensorPointer(layer.AttnK), normBuf, k, hiddenDim, hiddenDim, activeLen);
                QuantKernels.MatMulBatch(layer.AttnV.Type, _gguf.GetTensorPointer(layer.AttnV), normBuf, v, hiddenDim, hiddenDim, activeLen);

                // Multi-head Attention (NO sqrt(d) scaling in T5!)
                nint qPtr = (nint)q;
                nint kPtr = (nint)k;
                nint vPtr = (nint)v;
                nint outPtr = (nint)attnOut;

                fixed (float* pRelBias = relBiasTable)
                {
                    nint relBiasNint = (nint)pRelBias;

                    Parallel.For(0, numHeads, h =>
                    {
                        float* pQ = (float*)qPtr;
                        float* pK = (float*)kPtr;
                        float* pV = (float*)vPtr;
                        float* pOut = (float*)outPtr;
                        float* pBias = (float*)relBiasNint + (nint)h * validSq;

                        int headOffset = h * headDim;
                        float[] scoresArr = ArrayPool<float>.Shared.Rent(validCount);
                        try
                        {
                            fixed (float* scores = scoresArr)
                            {
                                for (int i = 0; i < validCount; i++)
                                {
                                    float* qRow = pQ + (nint)i * hiddenDim + headOffset;
                                    float* biasRow = pBias + (nint)i * validCount;
                                    float maxScore = float.NegativeInfinity;

                                    for (int j = 0; j < validCount; j++)
                                    {
                                        float* kRow = pK + (nint)j * hiddenDim + headOffset;
                                        float dot = DotPtrSimd(qRow, kRow, headDim);

                                        // In T5, dot product is unscaled with relative position bias added
                                        float sc = dot + biasRow[j];
                                        scores[j] = sc;
                                        if (sc > maxScore) maxScore = sc;
                                    }

                                    // Softmax over valid tokens only
                                    float sumExp = 0f;
                                    for (int j = 0; j < validCount; j++)
                                    {
                                        float exp = MathF.Exp(scores[j] - maxScore);
                                        scores[j] = exp;
                                        sumExp += exp;
                                    }
                                    float invSum = 1.0f / MathF.Max(sumExp, 1e-12f);

                                    // Weighted V sum with SIMD AXPY
                                    float* outRow = pOut + (nint)i * hiddenDim + headOffset;
                                    new Span<float>(outRow, headDim).Clear();

                                    for (int j = 0; j < validCount; j++)
                                    {
                                        float w = scores[j] * invSum;
                                        float* vRow = pV + (nint)j * hiddenDim + headOffset;
                                        AxpyPtrSimd(outRow, vRow, w, headDim);
                                    }
                                }
                            }
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(scoresArr);
                        }
                    });
                }

                // Attention Out Projection & SIMD Residual: [validCount, hiddenDim] * [hiddenDim, hiddenDim]
                QuantKernels.MatMulBatch(layer.AttnO.Type, _gguf.GetTensorPointer(layer.AttnO), attnOut, normBuf, hiddenDim, hiddenDim, validCount);
                AddInPlaceSimd(hidden, normBuf, validHiddenCount);

                // Pre-FFN RMSNorm
                ApplyRMSNorm(hidden, normBuf, layer.FfnNorm, validCount, hiddenDim);

                // GEGLU FFN: Gate & Up [validCount, intermediateDim]
                QuantKernels.MatMulBatch(layer.FfnGate.Type, _gguf.GetTensorPointer(layer.FfnGate), normBuf, ffnGate, hiddenDim, interDim, validCount);
                QuantKernels.MatMulBatch(layer.FfnUp.Type, _gguf.GetTensorPointer(layer.FfnUp), normBuf, ffnUp, hiddenDim, interDim, validCount);

                // Fused GELU(gate) * up
                ApplyGeluMulInPlace(ffnGate, ffnUp, validInterCount);

                // FFN Down Projection & SIMD Residual: [validCount, intermediateDim] * [intermediateDim, hiddenDim]
                QuantKernels.MatMulBatch(layer.FfnDown.Type, _gguf.GetTensorPointer(layer.FfnDown), ffnGate, normBuf, interDim, hiddenDim, validCount);
                AddInPlaceSimd(hidden, normBuf, validHiddenCount);
            }

            // 4. Final Output RMSNorm on valid tokens; positions [validCount..outputSeqLen) remain 0.0f
            var result = new float[checked(outputSeqLen * hiddenDim)];
            fixed (float* pRes = result)
            {
                ApplyRMSNorm(hidden, pRes, _outputNorm, validCount, hiddenDim);
            }
            return result;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(relBiasTable);
            NativeMemory.AlignedFree(hidden);
            NativeMemory.AlignedFree(normBuf);
            NativeMemory.AlignedFree(q);
            NativeMemory.AlignedFree(k);
            NativeMemory.AlignedFree(v);
            NativeMemory.AlignedFree(attnOut);
            NativeMemory.AlignedFree(ffnGate);
            NativeMemory.AlignedFree(ffnUp);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ApplyRMSNorm(float* src, float* dst, GgufTensorInfo normTensor, int seqLen, int dim)
    {
        float* weight = (float*)_gguf.GetTensorPointer(normTensor);
        for (int s = 0; s < seqLen; s++)
        {
            float* sRow = src + (nint)s * dim;
            float* dRow = dst + (nint)s * dim;

            float sumSq = 0f;
            int d = 0;
            if (Vector512.IsHardwareAccelerated && dim >= 16)
            {
                var vAcc = Vector512<float>.Zero;
                for (; d <= dim - 16; d += 16)
                {
                    var vx = Vector512.Load(sRow + d);
                    vAcc = Vector512.FusedMultiplyAdd(vx, vx, vAcc);
                }
                sumSq += Vector512.Sum(vAcc);
            }
            if (Vector256.IsHardwareAccelerated && d <= dim - 8)
            {
                var vAcc = Vector256<float>.Zero;
                for (; d <= dim - 8; d += 8)
                {
                    var vx = Vector256.Load(sRow + d);
                    vAcc = Vector256.FusedMultiplyAdd(vx, vx, vAcc);
                }
                sumSq += Vector256.Sum(vAcc);
            }
            for (; d < dim; d++)
            {
                sumSq += sRow[d] * sRow[d];
            }

            float invRms = 1.0f / MathF.Sqrt(sumSq / dim + 1e-6f);

            int k = 0;
            if (Vector512.IsHardwareAccelerated && dim >= 16)
            {
                var vInv = Vector512.Create(invRms);
                for (; k <= dim - 16; k += 16)
                {
                    (Vector512.Load(sRow + k) * vInv * Vector512.Load(weight + k)).Store(dRow + k);
                }
            }
            if (Vector256.IsHardwareAccelerated && k <= dim - 8)
            {
                var vInv = Vector256.Create(invRms);
                for (; k <= dim - 8; k += 8)
                {
                    (Vector256.Load(sRow + k) * vInv * Vector256.Load(weight + k)).Store(dRow + k);
                }
            }
            for (; k < dim; k++)
            {
                dRow[k] = sRow[k] * invRms * weight[k];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInPlaceSimd(float* dst, float* src, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            for (; i <= count - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        for (; i < count; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotPtrSimd(float* a, float* b, int length)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16)
                acc = Vector512.FusedMultiplyAdd(Vector512.Load(a + i), Vector512.Load(b + i), acc);
            sum += Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8)
                acc = Vector256.FusedMultiplyAdd(Vector256.Load(a + i), Vector256.Load(b + i), acc);
            sum += Vector256.Sum(acc);
        }
        for (; i < length; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AxpyPtrSimd(float* dst, float* src, float alpha, int length)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vA = Vector512.Create(alpha);
            for (; i <= length - 16; i += 16)
                Vector512.FusedMultiplyAdd(vA, Vector512.Load(src + i), Vector512.Load(dst + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vA = Vector256.Create(alpha);
            for (; i <= length - 8; i += 8)
                Vector256.FusedMultiplyAdd(vA, Vector256.Load(src + i), Vector256.Load(dst + i)).Store(dst + i);
        }
        for (; i < length; i++) dst[i] += alpha * src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyGeluMulInPlace(float* gate, float* up, int count)
    {
        const float sqrt2OverPi = 0.79788456f;
        if (count < 8192)
        {
            for (int i = 0; i < count; i++)
            {
                float val = gate[i];
                float g = 0.5f * val * (1.0f + MathF.Tanh(sqrt2OverPi * (val + 0.044715f * val * val * val)));
                gate[i] = g * up[i];
            }
            return;
        }

        const int chunkSize = 4096;
        int chunks = (count + chunkSize - 1) / chunkSize;
        Parallel.For(0, chunks, chunk =>
        {
            int start = chunk * chunkSize;
            int end = Math.Min(start + chunkSize, count);
            for (int i = start; i < end; i++)
            {
                float val = gate[i];
                float g = 0.5f * val * (1.0f + MathF.Tanh(sqrt2OverPi * (val + 0.044715f * val * val * val)));
                gate[i] = g * up[i];
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int RelativePositionBucket(int relPos, bool bidirectional = true, int numBuckets = 32, int maxDistance = 128)
    {
        int ret = 0;
        int n = numBuckets;
        if (bidirectional)
        {
            n /= 2;
            if (relPos > 0) ret += n;
            relPos = Math.Abs(relPos);
        }
        else
        {
            relPos = Math.Max(0, -relPos);
        }

        int maxExact = n / 2;
        if (relPos < maxExact)
        {
            ret += relPos;
        }
        else
        {
            float ratio = (float)relPos / maxExact;
            float logRatio = MathF.Log(ratio) / MathF.Log((float)maxDistance / maxExact);
            int bucket = maxExact + (int)(logRatio * (n - maxExact));
            if (bucket > n - 1) bucket = n - 1;
            ret += bucket;
        }
        return ret;
    }

    private void FillRelBiasTable(float[] relBiasTable, GgufTensorInfo relBiasTensor, int validCount, int numHeads, int numBuckets)
    {
        float* relBiasPtr = (float*)_gguf.GetTensorPointer(relBiasTensor);
        int validSq = validCount * validCount;
        bool isF32 = relBiasTensor.Type == GgufType.F32;
        float[]? dequantRow = isF32 ? null : new float[checked(numBuckets * numHeads)];
        if (dequantRow != null)
        {
            byte* raw = _gguf.GetTensorPointer(relBiasTensor);
            for (int b = 0; b < numBuckets; b++)
            {
                fixed (float* dst = dequantRow)
                {
                    QuantKernels.ExtractEmbedding(relBiasTensor.Type, raw, b, dst + (nint)b * numHeads, numHeads);
                }
            }
        }

        for (int i = 0; i < validCount; i++)
        {
            for (int j = 0; j < validCount; j++)
            {
                int bucket = RelativePositionBucket(j - i, bidirectional: true, numBuckets: numBuckets, maxDistance: 128);
                int pairOff = i * validCount + j;
                if (isF32)
                {
                    float* bRow = relBiasPtr + (nint)bucket * numHeads;
                    for (int h = 0; h < numHeads; h++)
                        relBiasTable[h * validSq + pairOff] = bRow[h];
                }
                else
                {
                    int bOff = bucket * numHeads;
                    for (int h = 0; h < numHeads; h++)
                        relBiasTable[h * validSq + pairOff] = dequantRow![bOff + h];
                }
            }
        }
    }

    private static int ReadOptionalTokenId(GgufFile gguf, string key, int defaultId, int vocabSize)
    {
        if (gguf.Metadata.TryGetValue(key, out object? raw) && raw != null)
        {
            int id = raw switch
            {
                int i => i,
                uint u => (int)u,
                long l => (int)l,
                ulong ul => (int)ul,
                short s => s,
                ushort us => us,
                byte b => b,
                _ => defaultId
            };
            if ((uint)id < (uint)vocabSize) return id;
        }
        return (uint)defaultId < (uint)vocabSize ? defaultId : Math.Max(0, vocabSize - 1);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _gguf.Dispose();
            _disposed = true;
        }
    }
}
