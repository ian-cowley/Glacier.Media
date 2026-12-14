namespace Glacier.Media.Video;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

/// <summary>
/// Static <c>O(N log N)</c> block-sparse temporal-decay attention mask implementing
/// <b>Radial Attention</b> (Li et al., NeurIPS 2025: "Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation").
/// Exploits spatiotemporal attention energy decay across long-horizon video sequences (<c>T &gt; 21</c> latent frames):
/// retains full intra-frame spatial attention (<c>Δt = 0</c>), optional full Attention Sink on frame 0,
/// and halves spatial window width (transitioning to strided temporal sampling once sub-block) for every
/// exponential doubling of temporal distance <c>Δt = |t_q - t_k|</c>.
/// Stored in compact CSR format for zero-branch block-sparse FlashAttention execution.
/// </summary>
public sealed class RadialAttentionMask
{
    private readonly int[] _rowOffsets;
    private readonly int[] _activeKeyBlocks;

    public int TemporalFrames { get; }
    public int SpatialTokensPerFrame { get; }
    public int TotalTokens { get; }
    public int BlockSize { get; }
    public int NumQueryBlocks { get; }
    public int NumKeyBlocks { get; }
    public bool IncludeAttentionSink { get; }
    public int FullTemporalWindow { get; }
    public float DecayBase { get; }

    /// <summary>CSR row pointer array of length <c>NumQueryBlocks + 1</c>.</summary>
    public ReadOnlySpan<int> RowOffsets => _rowOffsets;

    /// <summary>CSR column index array of active key blocks (sorted ascending per query block).</summary>
    public ReadOnlySpan<int> ActiveKeyBlocks => _activeKeyBlocks;

    public int TotalActiveBlocks => _activeKeyBlocks.Length;
    public long TotalBlocks => (long)NumQueryBlocks * NumKeyBlocks;
    public float Density => TotalBlocks > 0 ? (float)TotalActiveBlocks / TotalBlocks : 1.0f;
    public float Sparsity => 1.0f - Density;

    private RadialAttentionMask(
        int temporalFrames,
        int spatialTokensPerFrame,
        int blockSize,
        bool includeAttentionSink,
        int fullTemporalWindow,
        float decayBase,
        int[] rowOffsets,
        int[] activeKeyBlocks)
    {
        TemporalFrames = temporalFrames;
        SpatialTokensPerFrame = spatialTokensPerFrame;
        TotalTokens = checked(temporalFrames * spatialTokensPerFrame);
        BlockSize = blockSize;
        NumQueryBlocks = rowOffsets.Length - 1;
        NumKeyBlocks = (TotalTokens + blockSize - 1) / blockSize;
        IncludeAttentionSink = includeAttentionSink;
        FullTemporalWindow = fullTemporalWindow;
        DecayBase = decayBase;
        _rowOffsets = rowOffsets;
        _activeKeyBlocks = activeKeyBlocks;
    }

    /// <summary>
    /// Generates a NeurIPS 2025 Radial Attention static <c>O(N log N)</c> CSR block-sparse mask for a video
    /// of <paramref name="temporalFrames"/> latent frames and <paramref name="spatialTokensPerFrame"/> spatial tokens per frame.
    /// </summary>
    /// <param name="temporalFrames">Number of temporal latent frames <c>T</c>.</param>
    /// <param name="spatialTokensPerFrame">Spatial patch tokens per frame <c>S = H_tok * W_tok</c>.</param>
    /// <param name="blockSize">Tile block size <c>B</c> along sequence dimension (typically 16, 32, 64, or 128).</param>
    /// <param name="includeAttentionSink">When true, every query block retains full attention to frame 0 (Attention Sink).</param>
    /// <param name="fullTemporalWindow">Temporal radius <c>Δt &lt;= fullTemporalWindow</c> kept at 100% spatial density (default 0 = intra-frame full).</param>
    /// <param name="decayBase">Exponential temporal band decay base (paper default: 2.0).</param>
    public static RadialAttentionMask Create(
        int temporalFrames,
        int spatialTokensPerFrame,
        int blockSize = 64,
        bool includeAttentionSink = true,
        int fullTemporalWindow = 0,
        float decayBase = 2.0f)
    {
        if (temporalFrames < 1) throw new ArgumentOutOfRangeException(nameof(temporalFrames), "temporalFrames must be >= 1.");
        if (spatialTokensPerFrame < 1) throw new ArgumentOutOfRangeException(nameof(spatialTokensPerFrame), "spatialTokensPerFrame must be >= 1.");
        if (blockSize < 1) throw new ArgumentOutOfRangeException(nameof(blockSize), "blockSize must be >= 1.");
        if (fullTemporalWindow < 0) throw new ArgumentOutOfRangeException(nameof(fullTemporalWindow), "fullTemporalWindow must be >= 0.");
        if (!float.IsFinite(decayBase) || decayBase <= 1.0f)
            throw new ArgumentOutOfRangeException(nameof(decayBase), "decayBase must be finite and > 1.0.");

        int totalTokens = checked(temporalFrames * spatialTokensPerFrame);
        int numBlocks = (totalTokens + blockSize - 1) / blockSize;
        var rowOffsets = new int[numBlocks + 1];
        var cols = new List<int>(Math.Min((int)Math.Min((long)numBlocks * numBlocks, int.MaxValue / 4), numBlocks * 8));

        bool frameAligned = (spatialTokensPerFrame % blockSize == 0);
        int blocksPerFrame = frameAligned ? (spatialTokensPerFrame / blockSize) : 0;

        for (int qb = 0; qb < numBlocks; qb++)
        {
            rowOffsets[qb] = cols.Count;

            int qStart = qb * blockSize;
            int qEnd = Math.Min(qStart + blockSize - 1, totalTokens - 1);
            int qFrameMin = qStart / spatialTokensPerFrame;
            int qFrameMax = qEnd / spatialTokensPerFrame;

            for (int kb = 0; kb < numBlocks; kb++)
            {
                if (IsBlockPairActive(
                    qb, kb, qStart, qEnd, qFrameMin, qFrameMax,
                    totalTokens, spatialTokensPerFrame, blockSize,
                    frameAligned, blocksPerFrame,
                    includeAttentionSink, fullTemporalWindow, decayBase))
                {
                    cols.Add(kb);
                }
            }
        }

        rowOffsets[numBlocks] = cols.Count;
        return new RadialAttentionMask(
            temporalFrames, spatialTokensPerFrame, blockSize,
            includeAttentionSink, fullTemporalWindow, decayBase,
            rowOffsets, cols.ToArray());
    }

    /// <summary>
    /// Generates a 100% dense block mask (<c>Density == 1.0</c>) for exact dense-vs-sparse parity verification.
    /// </summary>
    public static RadialAttentionMask CreateDense(int temporalFrames, int spatialTokensPerFrame, int blockSize = 64)
        => Create(temporalFrames, spatialTokensPerFrame, blockSize, includeAttentionSink: true, fullTemporalWindow: temporalFrames, decayBase: 2.0f);

    /// <summary>
    /// Returns true if key block <paramref name="kBlock"/> is attended by query block <paramref name="qBlock"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsBlockActive(int qBlock, int kBlock)
    {
        if ((uint)qBlock >= (uint)NumQueryBlocks || (uint)kBlock >= (uint)NumKeyBlocks)
            return false;

        int start = _rowOffsets[qBlock];
        int count = _rowOffsets[qBlock + 1] - start;
        return Array.BinarySearch(_activeKeyBlocks, start, count, kBlock) >= 0;
    }

    /// <summary>
    /// Returns the sorted slice of active key block indices for query block <paramref name="qBlock"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<int> GetActiveKeyBlocks(int qBlock)
    {
        int start = _rowOffsets[qBlock];
        int end = _rowOffsets[qBlock + 1];
        return _activeKeyBlocks.AsSpan(start, end - start);
    }

    /// <summary>
    /// Materializes a dense boolean block grid <c>[NumQueryBlocks, NumKeyBlocks]</c> for diagnostics and inspection.
    /// </summary>
    public bool[,] ToDenseBlockMask()
    {
        var grid = new bool[NumQueryBlocks, NumKeyBlocks];
        for (int qb = 0; qb < NumQueryBlocks; qb++)
        {
            int start = _rowOffsets[qb];
            int end = _rowOffsets[qb + 1];
            for (int idx = start; idx < end; idx++)
            {
                grid[qb, _activeKeyBlocks[idx]] = true;
            }
        }
        return grid;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBlockPairActive(
        int qb, int kb,
        int qStart, int qEnd, int qFrameMin, int qFrameMax,
        int totalTokens, int spatialTokensPerFrame, int blockSize,
        bool frameAligned, int blocksPerFrame,
        bool includeAttentionSink, int fullTemporalWindow, float decayBase)
    {
        // Main diagonal is strictly preserved
        if (qb == kb) return true;

        int kStart = kb * blockSize;
        int kEnd = Math.Min(kStart + blockSize - 1, totalTokens - 1);
        int kFrameMin = kStart / spatialTokensPerFrame;
        int kFrameMax = kEnd / spatialTokensPerFrame;

        // Attention sink: all query blocks attend to frame 0
        if (includeAttentionSink && kFrameMin == 0)
            return true;

        if (frameAligned)
        {
            int tq = qb / blocksPerFrame;
            int sq = qb - tq * blocksPerFrame;
            int tk = kb / blocksPerFrame;
            int sk = kb - tk * blocksPerFrame;
            int dt = Math.Abs(tq - tk);

            // Full intra-frame (dt == 0) and configured dense temporal radius
            if (dt <= fullTemporalWindow)
                return true;

            // Hierarchical temporal decay band: band = floor(log_base(dt)) + 1
            // Spatial window width = blocksPerFrame / base^band
            int band = (int)Math.Floor(Math.Log(dt, decayBase)) + 1;
            double width = blocksPerFrame / Math.Pow(decayBase, band);

            if (width >= 1.0)
            {
                int keepWidth = Math.Clamp((int)Math.Floor(width), 1, blocksPerFrame);
                int winStart = Math.Clamp(sq - (keepWidth >> 1), 0, blocksPerFrame - keepWidth);
                return sk >= winStart && sk < winStart + keepWidth;
            }
            else
            {
                // Sub-block regime: preserve spatial diagonal with exponentially growing temporal stride
                int stride = Math.Max(1, (int)Math.Ceiling(1.0 / width));
                return sq == sk && (dt % stride == 0);
            }
        }

        // General non-frame-aligned geometry
        int minFrameDist = 0;
        if (qFrameMax < kFrameMin) minFrameDist = kFrameMin - qFrameMax;
        else if (kFrameMax < qFrameMin) minFrameDist = qFrameMin - kFrameMax;

        if (minFrameDist <= fullTemporalWindow)
            return true;

        int qMid = (qStart + qEnd) >> 1;
        int kMid = (kStart + kEnd) >> 1;
        int dtMid = Math.Max(1, Math.Abs((qMid / spatialTokensPerFrame) - (kMid / spatialTokensPerFrame)));
        int bandGen = (int)Math.Floor(Math.Log(dtMid, decayBase)) + 1;
        double fracWidth = 1.0 / Math.Pow(decayBase, bandGen);
        double blockFrac = (double)blockSize / spatialTokensPerFrame;

        if (fracWidth >= blockFrac)
        {
            double sqFrac = (qMid % spatialTokensPerFrame + 0.5) / spatialTokensPerFrame;
            double skFrac = (kMid % spatialTokensPerFrame + 0.5) / spatialTokensPerFrame;
            return Math.Abs(sqFrac - skFrac) <= 0.5 * fracWidth + 0.5 * blockFrac;
        }
        else
        {
            int stride = Math.Max(1, (int)Math.Ceiling(blockFrac / fracWidth));
            double sqFrac = (qMid % spatialTokensPerFrame + 0.5) / spatialTokensPerFrame;
            double skFrac = (kMid % spatialTokensPerFrame + 0.5) / spatialTokensPerFrame;
            return Math.Abs(sqFrac - skFrac) <= blockFrac && (dtMid % stride == 0);
        }
    }
}

/// <summary>
/// AVX-512 / AVX2 block-sparse tiled online-softmax FlashAttention-2 kernel executing
/// NeurIPS 2025 <see cref="RadialAttentionMask"/> for long-horizon video Diffusion Transformers.
/// Uses per-block FlashAttention-2 running max/sum rescaling so zero <c>O(N^2)</c> attention matrices are materialized.
/// </summary>
public static unsafe class RadialBlockSparseAttention
{
    /// <summary>
    /// Computes multi-head block-sparse scaled dot-product attention
    /// <c>O = Softmax((Q K^T * scale) masked by RadialAttentionMask) V</c>
    /// over row-major <c>[N, numHeads * headDim]</c> tensors with zero O(N^2) allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Forward(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> output,
        int numHeads,
        int headDim,
        RadialAttentionMask mask,
        float? scale = null)
    {
        ArgumentNullException.ThrowIfNull(mask);
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (headDim <= 0) throw new ArgumentOutOfRangeException(nameof(headDim));

        int seqLen = mask.TotalTokens;
        int hiddenDim = checked(numHeads * headDim);
        long required = (long)seqLen * hiddenDim;
        if (q.Length < required || k.Length < required || v.Length < required || output.Length < required)
            throw new ArgumentException($"Q/K/V/Output spans must have length >= {required} ({seqLen} x {hiddenDim}).");

        float attnScale = scale ?? (1.0f / MathF.Sqrt(headDim));
        int blockSize = mask.BlockSize;
        int numQBlocks = mask.NumQueryBlocks;
        int totalWork = checked(numHeads * numQBlocks);

        // Extract CSR arrays via spans inside fixed pointers
        ReadOnlySpan<int> rowOffsets = mask.RowOffsets;
        ReadOnlySpan<int> activeKeys = mask.ActiveKeyBlocks;

        fixed (float* pQ = q, pK = k, pV = v, pOut = output)
        fixed (int* pRowOff = rowOffsets, pCols = activeKeys)
        {
            nint qAddr = (nint)pQ;
            nint kAddr = (nint)pK;
            nint vAddr = (nint)pV;
            nint oAddr = (nint)pOut;
            nint rowOffAddr = (nint)pRowOff;
            nint colAddr = (nint)pCols;

            Parallel.For(0, totalWork, workIdx =>
            {
                int head = workIdx / numQBlocks;
                int qb = workIdx - head * numQBlocks;
                int qStart = qb * blockSize;
                int qEnd = Math.Min(qStart + blockSize, seqLen);
                int qLen = qEnd - qStart;
                int headOff = head * headDim;

                float* qBase = (float*)qAddr + headOff;
                float* kBase = (float*)kAddr + headOff;
                float* vBase = (float*)vAddr + headOff;
                float* oBase = (float*)oAddr + headOff;

                int* pR = (int*)rowOffAddr;
                int* pC = (int*)colAddr;
                int colStart = pR[qb];
                int colEnd = pR[qb + 1];

                ExecuteQueryBlockSparse(
                    qBase, kBase, vBase, oBase,
                    qStart, qLen, seqLen, hiddenDim, headDim, blockSize, attnScale,
                    pC, colStart, colEnd);
            });
        }
    }

    /// <summary>
    /// Computes dense multi-head tiled online-softmax FlashAttention-2 over <c>[seqLen, numHeads * headDim]</c>
    /// using the exact same AVX-512 / AVX2 micro-kernel for apples-to-apples dense-vs-sparse parity and benchmarking.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ForwardDense(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> output,
        int seqLen,
        int numHeads,
        int headDim,
        int blockSize = 64,
        float? scale = null)
    {
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(seqLen));
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (headDim <= 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        if (blockSize <= 0) throw new ArgumentOutOfRangeException(nameof(blockSize));

        int hiddenDim = checked(numHeads * headDim);
        long required = (long)seqLen * hiddenDim;
        if (q.Length < required || k.Length < required || v.Length < required || output.Length < required)
            throw new ArgumentException($"Q/K/V/Output spans must have length >= {required}.");

        float attnScale = scale ?? (1.0f / MathF.Sqrt(headDim));
        int numBlocks = (seqLen + blockSize - 1) / blockSize;
        int totalWork = checked(numHeads * numBlocks);

        fixed (float* pQ = q, pK = k, pV = v, pOut = output)
        {
            nint qAddr = (nint)pQ;
            nint kAddr = (nint)pK;
            nint vAddr = (nint)pV;
            nint oAddr = (nint)pOut;

            Parallel.For(0, totalWork, workIdx =>
            {
                int head = workIdx / numBlocks;
                int qb = workIdx - head * numBlocks;
                int qStart = qb * blockSize;
                int qEnd = Math.Min(qStart + blockSize, seqLen);
                int qLen = qEnd - qStart;
                int headOff = head * headDim;

                ExecuteQueryBlockDense(
                    (float*)qAddr + headOff,
                    (float*)kAddr + headOff,
                    (float*)vAddr + headOff,
                    (float*)oAddr + headOff,
                    qStart, qLen, seqLen, hiddenDim, headDim, blockSize, numBlocks, attnScale);
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteQueryBlockSparse(
        float* qBase, float* kBase, float* vBase, float* oBase,
        int qStart, int qLen, int seqLen, int stride, int headDim, int blockSize, float attnScale,
        int* activeCols, int colStart, int colEnd)
    {
        int accLen = qLen * headDim;
        bool stackAcc = accLen <= 8192;
        bool stackScores = blockSize <= 256;

        float[]? accPool = stackAcc ? null : ArrayPool<float>.Shared.Rent(accLen);
        float[]? scoresPool = stackScores ? null : ArrayPool<float>.Shared.Rent(blockSize);
        float[]? mlPool = qLen > 256 ? ArrayPool<float>.Shared.Rent(qLen * 2) : null;

        float* stackAccBuf = stackalloc float[stackAcc ? accLen : 1];
        float* stackScoresBuf = stackalloc float[stackScores ? blockSize : 1];
        float* mVec = stackalloc float[qLen <= 256 ? qLen : 1];
        float* lVec = stackalloc float[qLen <= 256 ? qLen : 1];

        try
        {
            fixed (float* pinnedAcc = accPool, pinnedScores = scoresPool, pinnedMl = mlPool)
            {
                float* pAcc = stackAcc ? stackAccBuf : pinnedAcc;
                float* pScores = stackScores ? stackScoresBuf : pinnedScores;
                float* pM = mlPool != null ? pinnedMl : mVec;
                float* pL = mlPool != null ? pinnedMl + qLen : lVec;

                new Span<float>(pAcc, accLen).Clear();
                for (int r = 0; r < qLen; r++)
                {
                    pM[r] = float.NegativeInfinity;
                    pL[r] = 0f;
                }

                // FlashAttention-2 tiled block-sparse loop
                for (int cIdx = colStart; cIdx < colEnd; cIdx++)
                {
                    int kb = activeCols[cIdx];
                    int kStart = kb * blockSize;
                    int kLen = Math.Min(blockSize, seqLen - kStart);
                    AccumulateKeyBlock(
                        qBase, kBase, vBase, pAcc, pM, pL, pScores,
                        qStart, qLen, kStart, kLen, stride, headDim, attnScale);
                }

                FinalizeOutputBlock(pAcc, pL, oBase, qStart, qLen, stride, headDim);
            }
        }
        finally
        {
            if (accPool != null) ArrayPool<float>.Shared.Return(accPool);
            if (scoresPool != null) ArrayPool<float>.Shared.Return(scoresPool);
            if (mlPool != null) ArrayPool<float>.Shared.Return(mlPool);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteQueryBlockDense(
        float* qBase, float* kBase, float* vBase, float* oBase,
        int qStart, int qLen, int seqLen, int stride, int headDim, int blockSize, int numKBlocks, float attnScale)
    {
        int accLen = qLen * headDim;
        bool stackAcc = accLen <= 8192;
        bool stackScores = blockSize <= 256;

        float[]? accPool = stackAcc ? null : ArrayPool<float>.Shared.Rent(accLen);
        float[]? scoresPool = stackScores ? null : ArrayPool<float>.Shared.Rent(blockSize);
        float[]? mlPool = qLen > 256 ? ArrayPool<float>.Shared.Rent(qLen * 2) : null;

        float* stackAccBuf = stackalloc float[stackAcc ? accLen : 1];
        float* stackScoresBuf = stackalloc float[stackScores ? blockSize : 1];
        float* mVec = stackalloc float[qLen <= 256 ? qLen : 1];
        float* lVec = stackalloc float[qLen <= 256 ? qLen : 1];

        try
        {
            fixed (float* pinnedAcc = accPool, pinnedScores = scoresPool, pinnedMl = mlPool)
            {
                float* pAcc = stackAcc ? stackAccBuf : pinnedAcc;
                float* pScores = stackScores ? stackScoresBuf : pinnedScores;
                float* pM = mlPool != null ? pinnedMl : mVec;
                float* pL = mlPool != null ? pinnedMl + qLen : lVec;

                new Span<float>(pAcc, accLen).Clear();
                for (int r = 0; r < qLen; r++)
                {
                    pM[r] = float.NegativeInfinity;
                    pL[r] = 0f;
                }

                for (int kb = 0; kb < numKBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kLen = Math.Min(blockSize, seqLen - kStart);
                    AccumulateKeyBlock(
                        qBase, kBase, vBase, pAcc, pM, pL, pScores,
                        qStart, qLen, kStart, kLen, stride, headDim, attnScale);
                }

                FinalizeOutputBlock(pAcc, pL, oBase, qStart, qLen, stride, headDim);
            }
        }
        finally
        {
            if (accPool != null) ArrayPool<float>.Shared.Return(accPool);
            if (scoresPool != null) ArrayPool<float>.Shared.Return(scoresPool);
            if (mlPool != null) ArrayPool<float>.Shared.Return(mlPool);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateKeyBlock(
        float* qBase, float* kBase, float* vBase,
        float* pAcc, float* pM, float* pL, float* pScores,
        int qStart, int qLen, int kStart, int kLen,
        int stride, int headDim, float attnScale)
    {
        for (int r = 0; r < qLen; r++)
        {
            float* qRow = qBase + (long)(qStart + r) * stride;
            float* accRow = pAcc + (long)r * headDim;

            // 1. Compute scaled dot products for this key block and track block max
            float blockMax = float.NegativeInfinity;
            for (int c = 0; c < kLen; c++)
            {
                float* kRow = kBase + (long)(kStart + c) * stride;
                float s = DotSimd(qRow, kRow, headDim) * attnScale;
                pScores[c] = s;
                if (s > blockMax) blockMax = s;
            }

            // 2. Single per-block online softmax rescale (FlashAttention-2)
            float mOld = pM[r];
            float mNew = MathF.Max(mOld, blockMax);
            float alpha = mOld == float.NegativeInfinity ? 0f : MathF.Exp(mOld - mNew);
            if (alpha != 1.0f)
            {
                ScaleInPlaceSimd(accRow, alpha, headDim);
            }

            // 3. Accumulate exp(s_c - mNew) * V_c across key block
            float lBlock = 0f;
            for (int c = 0; c < kLen; c++)
            {
                float w = MathF.Exp(pScores[c] - mNew);
                lBlock += w;
                FmaRowSimd(accRow, vBase + (long)(kStart + c) * stride, w, headDim);
            }

            pL[r] = pL[r] * alpha + lBlock;
            pM[r] = mNew;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinalizeOutputBlock(
        float* pAcc, float* pL, float* oBase,
        int qStart, int qLen, int stride, int headDim)
    {
        for (int r = 0; r < qLen; r++)
        {
            float* accRow = pAcc + (long)r * headDim;
            float* outRow = oBase + (long)(qStart + r) * stride;
            float invL = pL[r] > 0f ? 1.0f / pL[r] : 0f;

            int d = 0;
            if (Vector512.IsHardwareAccelerated && headDim >= 16)
            {
                var vInv = Vector512.Create(invL);
                for (; d <= headDim - 16; d += 16)
                    (Vector512.Load(accRow + d) * vInv).Store(outRow + d);
            }
            if (Vector256.IsHardwareAccelerated && d <= headDim - 8)
            {
                var vInv = Vector256.Create(invL);
                for (; d <= headDim - 8; d += 8)
                    (Vector256.Load(accRow + d) * vInv).Store(outRow + d);
            }
            for (; d < headDim; d++) outRow[d] = accRow[d] * invL;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotSimd(float* a, float* b, int len)
    {
        float sum = 0f;
        int d = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; d <= len - 16; d += 16)
                acc = Vector512.FusedMultiplyAdd(Vector512.Load(a + d), Vector512.Load(b + d), acc);
            sum = Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated && d <= len - 8)
        {
            var acc = Vector256<float>.Zero;
            for (; d <= len - 8; d += 8)
                acc = Vector256.FusedMultiplyAdd(Vector256.Load(a + d), Vector256.Load(b + d), acc);
            sum += Vector256.Sum(acc);
        }
        for (; d < len; d++) sum += a[d] * b[d];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleInPlaceSimd(float* dst, float scale, int len)
    {
        int d = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vS = Vector512.Create(scale);
            for (; d <= len - 16; d += 16)
                (Vector512.Load(dst + d) * vS).Store(dst + d);
        }
        if (Vector256.IsHardwareAccelerated && d <= len - 8)
        {
            var vS = Vector256.Create(scale);
            for (; d <= len - 8; d += 8)
                (Vector256.Load(dst + d) * vS).Store(dst + d);
        }
        for (; d < len; d++) dst[d] *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FmaRowSimd(float* dst, float* val, float weight, int len)
    {
        int d = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vW = Vector512.Create(weight);
            for (; d <= len - 16; d += 16)
                Vector512.FusedMultiplyAdd(vW, Vector512.Load(val + d), Vector512.Load(dst + d)).Store(dst + d);
        }
        if (Vector256.IsHardwareAccelerated && d <= len - 8)
        {
            var vW = Vector256.Create(weight);
            for (; d <= len - 8; d += 8)
                Vector256.FusedMultiplyAdd(vW, Vector256.Load(val + d), Vector256.Load(dst + d)).Store(dst + d);
        }
        for (; d < len; d++) dst[d] += weight * val[d];
    }
}
