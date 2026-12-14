namespace Glacier.Media.Vision;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Result of Bipartite Soft Matching Token Merging (ToMe), preserving merged token features and exact token masses.
/// </summary>
public readonly record struct ToMeResult(
    int OutputTokenCount,
    float[] MergedTokens,
    float[] TokenMasses);

/// <summary>
/// Training-free AVX-512/AVX2 visual token compression primitives for accelerating VLM/Video-LLM prefill:
/// <list type="bullet">
///   <item><description><b>DivPrune (CVPR 2025)</b>: Greedy Max-Min Diversity selection maximizing minimum pairwise cosine distance.</description></item>
///   <item><description><b>ToMe (Bipartite Soft Matching)</b>: Mass-conserving token fusion with Proportional Attention <c>+log(s)</c> bias.</description></item>
/// </list>
/// </summary>
public static unsafe class VisualTokenCompressor
{
    /// <summary>
    /// Selects <paramref name="keepCount"/> diverse visual token indices using the CVPR 2025 DivPrune
    /// Max-Min Diversity Problem (MMDP) greedy algorithm on L2-normalized cosine distance:
    /// <c>s_{m+1} = argmax_{v not in S} min_{u in S} (1 - u_hat . v_hat)</c>.
    /// Returned indices are sorted in ascending spatial/temporal order for RoPE consistency.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int[] SelectDivPruneIndices(
        ReadOnlySpan<float> tokens,
        int tokenCount,
        int hiddenDim,
        int keepCount)
    {
        if (tokenCount <= 0) throw new ArgumentOutOfRangeException(nameof(tokenCount));
        if (hiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenDim));
        if (keepCount <= 0) throw new ArgumentOutOfRangeException(nameof(keepCount));
        if (tokens.Length < checked(tokenCount * hiddenDim))
            throw new ArgumentException("Token buffer smaller than tokenCount * hiddenDim.", nameof(tokens));

        if (keepCount >= tokenCount)
        {
            var all = new int[tokenCount];
            for (int i = 0; i < tokenCount; i++) all[i] = i;
            return all;
        }

        float[] normBuf = ArrayPool<float>.Shared.Rent(checked(tokenCount * hiddenDim));
        float[] meanBuf = ArrayPool<float>.Shared.Rent(hiddenDim);
        float[] minDist = ArrayPool<float>.Shared.Rent(tokenCount);
        bool[] selected = ArrayPool<bool>.Shared.Rent(tokenCount);

        try
        {
            Array.Clear(meanBuf, 0, hiddenDim);
            Array.Clear(selected, 0, tokenCount);

            fixed (float* pSrc = tokens, pNorm = normBuf, pMean = meanBuf)
            {
                // 1. L2-normalize every visual token and accumulate unit-sphere centroid
                for (int t = 0; t < tokenCount; t++)
                {
                    float* s = pSrc + (nint)t * hiddenDim;
                    float* d = pNorm + (nint)t * hiddenDim;
                    NormalizeRow(s, d, hiddenDim);
                    AddRow(pMean, d, hiddenDim);
                }
                NormalizeRow(pMean, pMean, hiddenDim);

                // 2. Deterministic anchor: token farthest in cosine distance from the global centroid
                int firstIdx = 0;
                float bestAnchorDist = float.NegativeInfinity;
                for (int t = 0; t < tokenCount; t++)
                {
                    float dist = 1.0f - DotSimd(pNorm + (nint)t * hiddenDim, pMean, hiddenDim);
                    if (dist > bestAnchorDist)
                    {
                        bestAnchorDist = dist;
                        firstIdx = t;
                    }
                }

                int[] chosen = new int[keepCount];
                chosen[0] = firstIdx;
                selected[firstIdx] = true;

                // Initialize running minimum distance array from anchor
                float* pAnchor = pNorm + (nint)firstIdx * hiddenDim;
                for (int t = 0; t < tokenCount; t++)
                {
                    minDist[t] = selected[t]
                        ? float.NegativeInfinity
                        : 1.0f - DotSimd(pNorm + (nint)t * hiddenDim, pAnchor, hiddenDim);
                }

                // 3. Greedy Max-Min Diversity iterations in O(keepCount * tokenCount * hiddenDim)
                for (int m = 1; m < keepCount; m++)
                {
                    int bestCandidate = -1;
                    float bestMinDist = float.NegativeInfinity;

                    for (int t = 0; t < tokenCount; t++)
                    {
                        if (!selected[t] && minDist[t] > bestMinDist)
                        {
                            bestMinDist = minDist[t];
                            bestCandidate = t;
                        }
                    }

                    if (bestCandidate < 0) break;

                    chosen[m] = bestCandidate;
                    selected[bestCandidate] = true;
                    minDist[bestCandidate] = float.NegativeInfinity;

                    if (m + 1 < keepCount)
                    {
                        float* pNew = pNorm + (nint)bestCandidate * hiddenDim;
                        for (int t = 0; t < tokenCount; t++)
                        {
                            if (selected[t]) continue;
                            float d = 1.0f - DotSimd(pNorm + (nint)t * hiddenDim, pNew, hiddenDim);
                            if (d < minDist[t]) minDist[t] = d;
                        }
                    }
                }

                Array.Sort(chosen);
                return chosen;
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(normBuf);
            ArrayPool<float>.Shared.Return(meanBuf);
            ArrayPool<float>.Shared.Return(minDist);
            ArrayPool<bool>.Shared.Return(selected);
        }
    }

    /// <summary>
    /// Compresses a visual token tensor <c>[tokenCount, hiddenDim]</c> down to <paramref name="keepCount"/> tokens
    /// using DivPrune Max-Min Diversity selection and packs them contiguously into <paramref name="dstTokens"/>.
    /// </summary>
    public static int CompressDivPrune(
        ReadOnlySpan<float> tokens,
        int tokenCount,
        int hiddenDim,
        int keepCount,
        Span<float> dstTokens,
        Span<int> outSelectedIndices = default)
    {
        int[] indices = SelectDivPruneIndices(tokens, tokenCount, hiddenDim, keepCount);
        int outCount = indices.Length;
        if (dstTokens.Length < checked(outCount * hiddenDim))
            throw new ArgumentException("Destination token buffer too small.", nameof(dstTokens));

        for (int i = 0; i < outCount; i++)
        {
            int srcIdx = indices[i];
            tokens.Slice(srcIdx * hiddenDim, hiddenDim).CopyTo(dstTokens.Slice(i * hiddenDim, hiddenDim));
            if (i < outSelectedIndices.Length) outSelectedIndices[i] = srcIdx;
        }

        return outCount;
    }

    /// <summary>
    /// Merges <paramref name="mergeCount"/> redundant token pairs via Token Merging (ToMe) Bipartite Soft Matching.
    /// Guarantees exact conservation of total token mass (<c>sum(s_out) == sum(s_in)</c>) and
    /// mass-weighted feature centroid (<c>sum(s_out * x_out) == sum(s_in * x_in)</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static ToMeResult MergeTokensBipartite(
        ReadOnlySpan<float> tokens,
        int tokenCount,
        int hiddenDim,
        int mergeCount,
        ReadOnlySpan<float> tokenMasses = default,
        ReadOnlySpan<float> similarityKeys = default)
    {
        if (tokenCount <= 0) throw new ArgumentOutOfRangeException(nameof(tokenCount));
        if (hiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenDim));
        if (tokens.Length < checked(tokenCount * hiddenDim))
            throw new ArgumentException("Token buffer smaller than tokenCount * hiddenDim.", nameof(tokens));
        if (!tokenMasses.IsEmpty && tokenMasses.Length < tokenCount)
            throw new ArgumentException("Token masses buffer smaller than tokenCount.", nameof(tokenMasses));

        ReadOnlySpan<float> keySource = similarityKeys.IsEmpty ? tokens : similarityKeys;
        if (keySource.Length < checked(tokenCount * hiddenDim))
            throw new ArgumentException("Similarity keys buffer smaller than tokenCount * hiddenDim.", nameof(similarityKeys));

        // Alternating bipartite split: A = even indices (0,2,4..), B = odd indices (1,3,5..)
        int countB = tokenCount / 2;
        int countA = tokenCount - countB;
        int actualMerge = Math.Clamp(mergeCount, 0, Math.Min(countA, countB > 0 ? countA : 0));

        if (actualMerge == 0 || countB == 0)
        {
            var outTok = tokens.Slice(0, tokenCount * hiddenDim).ToArray();
            var outMass = new float[tokenCount];
            if (tokenMasses.IsEmpty) Array.Fill(outMass, 1.0f);
            else tokenMasses.Slice(0, tokenCount).CopyTo(outMass);
            return new ToMeResult(tokenCount, outTok, outMass);
        }

        float[] normKeys = ArrayPool<float>.Shared.Rent(checked(tokenCount * hiddenDim));
        int[] bestTargetB = ArrayPool<int>.Shared.Rent(countA);
        float[] bestSim = ArrayPool<float>.Shared.Rent(countA);
        int[] orderA = ArrayPool<int>.Shared.Rent(countA);
        bool[] mergedA = ArrayPool<bool>.Shared.Rent(countA);

        try
        {
            Array.Clear(mergedA, 0, countA);

            fixed (float* pKeySrc = keySource, pNorm = normKeys)
            {
                for (int t = 0; t < tokenCount; t++)
                {
                    NormalizeRow(pKeySrc + (nint)t * hiddenDim, pNorm + (nint)t * hiddenDim, hiddenDim);
                }

                // For every source token in A (2*a), find most similar target token in B (2*b + 1)
                for (int a = 0; a < countA; a++)
                {
                    float* ka = pNorm + (nint)(a * 2) * hiddenDim;
                    int bestB = 0;
                    float maxS = float.NegativeInfinity;
                    for (int b = 0; b < countB; b++)
                    {
                        float s = DotSimd(ka, pNorm + (nint)(b * 2 + 1) * hiddenDim, hiddenDim);
                        if (s > maxS)
                        {
                            maxS = s;
                            bestB = b;
                        }
                    }
                    bestTargetB[a] = bestB;
                    bestSim[a] = maxS;
                    orderA[a] = a;
                }
            }

            // Sort A indices descending by similarity (deterministic tie-break by index)
            Array.Sort(orderA, 0, countA, Comparer<int>.Create((i, j) =>
            {
                int cmp = bestSim[j].CompareTo(bestSim[i]);
                return cmp != 0 ? cmp : i.CompareTo(j);
            }));

            for (int r = 0; r < actualMerge; r++)
            {
                mergedA[orderA[r]] = true;
            }

            // Prepare mass-weighted accumulators for all B targets
            float[] accB = ArrayPool<float>.Shared.Rent(checked(countB * hiddenDim));
            float[] massB = ArrayPool<float>.Shared.Rent(countB);
            try
            {
                for (int b = 0; b < countB; b++)
                {
                    int tokIdx = b * 2 + 1;
                    float m = tokenMasses.IsEmpty ? 1.0f : tokenMasses[tokIdx];
                    massB[b] = m;
                    int srcOff = tokIdx * hiddenDim;
                    int dstOff = b * hiddenDim;
                    for (int d = 0; d < hiddenDim; d++)
                        accB[dstOff + d] = tokens[srcOff + d] * m;
                }

                // Fuse merged A tokens into their matched B targets
                for (int a = 0; a < countA; a++)
                {
                    if (!mergedA[a]) continue;
                    int tokIdx = a * 2;
                    int b = bestTargetB[a];
                    float m = tokenMasses.IsEmpty ? 1.0f : tokenMasses[tokIdx];
                    massB[b] += m;
                    int srcOff = tokIdx * hiddenDim;
                    int dstOff = b * hiddenDim;
                    for (int d = 0; d < hiddenDim; d++)
                        accB[dstOff + d] += tokens[srcOff + d] * m;
                }

                // Emit unmerged A tokens + updated B tokens in original interleaved order
                int outCount = tokenCount - actualMerge;
                var outTokens = new float[checked(outCount * hiddenDim)];
                var outMasses = new float[outCount];
                int outIdx = 0;

                for (int t = 0; t < tokenCount; t++)
                {
                    if ((t & 1) == 0)
                    {
                        int a = t >> 1;
                        if (mergedA[a]) continue;
                        tokens.Slice(t * hiddenDim, hiddenDim).CopyTo(outTokens.AsSpan(outIdx * hiddenDim, hiddenDim));
                        outMasses[outIdx] = tokenMasses.IsEmpty ? 1.0f : tokenMasses[t];
                        outIdx++;
                    }
                    else
                    {
                        int b = t >> 1;
                        float totalMass = massB[b];
                        float invMass = totalMass > 0f ? 1.0f / totalMass : 0f;
                        int srcOff = b * hiddenDim;
                        int dstOff = outIdx * hiddenDim;
                        for (int d = 0; d < hiddenDim; d++)
                            outTokens[dstOff + d] = accB[srcOff + d] * invMass;
                        outMasses[outIdx] = totalMass;
                        outIdx++;
                    }
                }

                return new ToMeResult(outCount, outTokens, outMasses);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(accB);
                ArrayPool<float>.Shared.Return(massB);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(normKeys);
            ArrayPool<int>.Shared.Return(bestTargetB);
            ArrayPool<float>.Shared.Return(bestSim);
            ArrayPool<int>.Shared.Return(orderA);
            ArrayPool<bool>.Shared.Return(mergedA);
        }
    }

    /// <summary>
    /// Adds the ToMe Proportional Attention log-mass bias <c>log(s_j)</c> in-place to a row of
    /// pre-softmax attention logits so merged tokens retain proportional attention weight:
    /// <c>A = softmax(QK^T / sqrt(d) + log(s))</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ApplyProportionalAttentionLogBias(
        Span<float> attentionLogitsRow,
        ReadOnlySpan<float> keyTokenMasses)
    {
        int n = Math.Min(attentionLogitsRow.Length, keyTokenMasses.Length);
        for (int j = 0; j < n; j++)
        {
            float s = keyTokenMasses[j];
            if (s > 0f && s != 1.0f)
            {
                attentionLogitsRow[j] += MathF.Log(s);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void NormalizeRow(float* src, float* dst, int dim)
    {
        float sumSq = DotSimd(src, src, dim);
        float invNorm = 1.0f / MathF.Sqrt(sumSq + 1e-12f);
        int i = 0;
        if (Vector512.IsHardwareAccelerated && dim >= 16)
        {
            var vInv = Vector512.Create(invNorm);
            for (; i <= dim - 16; i += 16) (Vector512.Load(src + i) * vInv).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= dim - 8)
        {
            var vInv = Vector256.Create(invNorm);
            for (; i <= dim - 8; i += 8) (Vector256.Load(src + i) * vInv).Store(dst + i);
        }
        for (; i < dim; i++) dst[i] = src[i] * invNorm;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddRow(float* dst, float* src, int dim)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && dim >= 16)
        {
            for (; i <= dim - 16; i += 16) (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= dim - 8)
        {
            for (; i <= dim - 8; i += 8) (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        for (; i < dim; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotSimd(float* a, float* b, int dim)
    {
        float sum = 0f;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && dim >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i <= dim - 16; i += 16)
                acc = Vector512.FusedMultiplyAdd(Vector512.Load(a + i), Vector512.Load(b + i), acc);
            sum = Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated && i <= dim - 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= dim - 8; i += 8)
                acc = Vector256.FusedMultiplyAdd(Vector256.Load(a + i), Vector256.Load(b + i), acc);
            sum += Vector256.Sum(acc);
        }
        for (; i < dim; i++) sum += a[i] * b[i];
        return sum;
    }
}
