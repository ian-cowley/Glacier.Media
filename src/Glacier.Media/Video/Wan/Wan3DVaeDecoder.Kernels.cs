namespace Glacier.Media.Video.Wan;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Quant;

/// <summary>
/// Hybrid thread-safe scratch buffer pool for Wan 3D VAE CPU kernels.
/// Routes small/medium tensors (&lt;= 1M floats) to <see cref="ArrayPool{T}.Shared"/> (TLS fast path)
/// and large LOH tensors (&gt; 1M up to 64M floats) to a bounded best-fit cache to eliminate steady-state LOH GC pressure.
/// </summary>
internal static class WanScratchPool
{
    private const int SharedPoolLimit = 1_048_576; // 4 MiB
    private const int MaxLargeBufferLength = 64 * 1024 * 1024; // 256 MiB
    private const int MaxLargeCachedBuffers = 12;

    private static readonly Lock s_largeLock = new();
    private static readonly List<float[]> s_largeCache = new(MaxLargeCachedBuffers);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float[] Rent(int minimumLength)
    {
        if (minimumLength <= 0)
            return Array.Empty<float>();

        if (minimumLength <= SharedPoolLimit)
            return ArrayPool<float>.Shared.Rent(minimumLength);

        if (minimumLength <= MaxLargeBufferLength)
        {
            lock (s_largeLock)
            {
                int bestIdx = -1;
                int bestLen = int.MaxValue;
                for (int i = 0; i < s_largeCache.Count; i++)
                {
                    int len = s_largeCache[i].Length;
                    if (len >= minimumLength && len < bestLen)
                    {
                        bestLen = len;
                        bestIdx = i;
                    }
                }

                if (bestIdx >= 0)
                {
                    float[] reused = s_largeCache[bestIdx];
                    int last = s_largeCache.Count - 1;
                    s_largeCache[bestIdx] = s_largeCache[last];
                    s_largeCache.RemoveAt(last);
                    return reused;
                }
            }
        }

        return new float[minimumLength];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Return(float[]? buffer)
    {
        if (buffer == null || buffer.Length == 0)
            return;

        if (buffer.Length <= SharedPoolLimit)
        {
            ArrayPool<float>.Shared.Return(buffer);
            return;
        }

        if (buffer.Length <= MaxLargeBufferLength)
        {
            lock (s_largeLock)
            {
                if (s_largeCache.Count < MaxLargeCachedBuffers)
                {
                    s_largeCache.Add(buffer);
                    return;
                }

                // Evict smallest buffer if incoming buffer is larger (prevents cache starvation on growing tiles)
                int smallestIdx = 0;
                int smallestLen = s_largeCache[0].Length;
                for (int i = 1; i < s_largeCache.Count; i++)
                {
                    if (s_largeCache[i].Length < smallestLen)
                    {
                        smallestLen = s_largeCache[i].Length;
                        smallestIdx = i;
                    }
                }
                if (buffer.Length > smallestLen)
                {
                    s_largeCache[smallestIdx] = buffer;
                }
            }
        }
    }
}

public unsafe sealed partial class Wan3DVaeDecoder
{
    private const float Log2E = 1.4426950408889634f;
    private const float Ln2Hi = 0.693359375f;
    private const float Ln2Lo = -2.12194440e-4f;
    private const float ExpC2 = 0.5000000000f;
    private const float ExpC3 = 0.1666666567f;
    private const float ExpC4 = 0.0416666418f;
    private const float ExpC5 = 0.0083333338f;
    private const float ExpC6 = 0.0013888889f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> FastExp512(Vector512<float> x)
    {
        var clamped = Vector512.Min(Vector512.Max(x, Vector512.Create(-87.33654f)), Vector512.Create(88.37626f));
        var k = Vector512.Round(clamped * Vector512.Create(Log2E));
        var r = Vector512.FusedMultiplyAdd(-k, Vector512.Create(Ln2Hi), clamped);
        r = Vector512.FusedMultiplyAdd(-k, Vector512.Create(Ln2Lo), r);

        var poly = Vector512.Create(ExpC6);
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC5));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC4));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC3));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC2));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512<float>.One);
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512<float>.One);

        var kInt = Vector512.ConvertToInt32(k);
        var pow2k = Vector512.ShiftLeft(kInt + Vector512.Create(127), 23).AsSingle();
        var res = poly * pow2k;
        return Vector512.ConditionalSelect(Vector512.LessThan(x, Vector512.Create(-87.33654f)), Vector512<float>.Zero, res);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> FastExp256(Vector256<float> x)
    {
        var clamped = Vector256.Min(Vector256.Max(x, Vector256.Create(-87.33654f)), Vector256.Create(88.37626f));
        var k = Vector256.Round(clamped * Vector256.Create(Log2E));
        var r = Vector256.FusedMultiplyAdd(-k, Vector256.Create(Ln2Hi), clamped);
        r = Vector256.FusedMultiplyAdd(-k, Vector256.Create(Ln2Lo), r);

        var poly = Vector256.Create(ExpC6);
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC5));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC4));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC3));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC2));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256<float>.One);
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256<float>.One);

        var kInt = Vector256.ConvertToInt32(k);
        var pow2k = Vector256.ShiftLeft(kInt + Vector256.Create(127), 23).AsSingle();
        var res = poly * pow2k;
        return Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256.Create(-87.33654f)), Vector256<float>.Zero, res);
    }

    private List<float[]> RunResample3D(
        List<float[]> inputFrames,
        int inC,
        int outC,
        ref int H,
        ref int W,
        string prefix,
        CausalFeatureCache cache,
        bool firstChunk)
    {
        int outH = H * 2;
        int outW = W * 2;
        int inSpatial = H * W;
        int outSpatial = outH * outW;
        int frameSize = inC * inSpatial;

        float[] convW = GetW($"{prefix}.resample.1.weight");
        float[]? convB = TryGetW($"{prefix}.resample.1.bias");

        // Pool single reusable upsampled frame scratch (eliminates per-slice LOH allocations)
        float[] upsampled = WanScratchPool.Rent(inC * outSpatial);

        try
        {
            if (firstChunk)
            {
                // On chunk 0, time_conv is bypassed, keeping t=1 frame
                cache.MarkTimeConvRep(prefix);
                List<float[]> result = new(inputFrames.Count);
                fixed (float* pUpsampled = upsampled, pW = convW, pB = convB)
                {
                    foreach (var slice in inputFrames)
                    {
                        fixed (float* pSrc = slice)
                        {
                            Upsample2x_Nearest(pSrc, pUpsampled, inC, H, W);
                        }

                        float[] convOut = new float[outC * outSpatial];
                        fixed (float* pDst = convOut)
                        {
                            Conv2D_3x3(pUpsampled, pDst, pW, pB, inC, outC, outH, outW);
                        }
                        result.Add(convOut);
                    }
                }

                H = outH;
                W = outW;
                return result;
            }
            else
            {
                // On subsequent chunks, time_conv doubles time dimension t -> 2t.
                // Stream both interleaved halves directly from a single pooled timeConvDst buffer
                // without allocating intermediate frame0/frame1 copies.
                var (cachedT0, cachedT1) = cache.GetPastFrames(prefix);
                float[] timeConvW = GetW($"{prefix}.time_conv.weight");
                float[]? timeConvB = TryGetW($"{prefix}.time_conv.bias");
                float[] timeConvDst = WanScratchPool.Rent(frameSize * 2);

                try
                {
                    List<float[]> result = new(inputFrames.Count * 2);
                    fixed (float* pTimeDst = timeConvDst, pTimeW = timeConvW, pTimeB = timeConvB,
                                  pUpsampled = upsampled, pW = convW, pB = convB)
                    {
                        for (int k = 0; k < inputFrames.Count; k++)
                        {
                            float[]? t0 = (k == 0) ? cachedT0 : ((k == 1) ? cachedT1 : inputFrames[k - 2]);
                            float[]? t1 = (k == 0) ? cachedT1 : inputFrames[k - 1];
                            float[] t2 = inputFrames[k];

                            fixed (float* pT0 = t0, pT1 = t1, pT2 = t2)
                            {
                                Conv1x1_3D_Causal(pT0, pT1, pT2, pTimeDst, pTimeW, pTimeB, inC, inC * 2, H, W);
                            }

                            // Lower inC channels -> Frame 0
                            Upsample2x_Nearest(pTimeDst, pUpsampled, inC, H, W);
                            float[] convOut0 = new float[outC * outSpatial];
                            fixed (float* pDst0 = convOut0)
                            {
                                Conv2D_3x3(pUpsampled, pDst0, pW, pB, inC, outC, outH, outW);
                            }
                            result.Add(convOut0);

                            // Upper inC channels -> Frame 1
                            Upsample2x_Nearest(pTimeDst + frameSize, pUpsampled, inC, H, W);
                            float[] convOut1 = new float[outC * outSpatial];
                            fixed (float* pDst1 = convOut1)
                            {
                                Conv2D_3x3(pUpsampled, pDst1, pW, pB, inC, outC, outH, outW);
                            }
                            result.Add(convOut1);
                        }
                    }

                    if (inputFrames.Count == 1)
                    {
                        cache.Update(prefix, cachedT1, inputFrames[0]);
                    }
                    else
                    {
                        cache.Update(prefix, inputFrames[^2], inputFrames[^1]);
                    }

                    H = outH;
                    W = outW;
                    return result;
                }
                finally
                {
                    WanScratchPool.Return(timeConvDst);
                }
            }
        }
        finally
        {
            WanScratchPool.Return(upsampled);
        }
    }

    private List<float[]> RunResample2D(
        List<float[]> inputFrames,
        int inC,
        int outC,
        ref int H,
        ref int W,
        string prefix)
    {
        int outH = H * 2;
        int outW = W * 2;
        int outSpatial = outH * outW;
        float[] convW = GetW($"{prefix}.resample.1.weight");
        float[]? convB = TryGetW($"{prefix}.resample.1.bias");

        float[] upsampled = WanScratchPool.Rent(inC * outSpatial);
        try
        {
            List<float[]> result = new(inputFrames.Count);
            fixed (float* pUpsampled = upsampled, pW = convW, pB = convB)
            {
                foreach (var frame in inputFrames)
                {
                    fixed (float* pSrc = frame)
                    {
                        Upsample2x_Nearest(pSrc, pUpsampled, inC, H, W);
                    }

                    float[] convOut = new float[outC * outSpatial];
                    fixed (float* pDst = convOut)
                    {
                        Conv2D_3x3(pUpsampled, pDst, pW, pB, inC, outC, outH, outW);
                    }
                    result.Add(convOut);
                }
            }

            H = outH;
            W = outW;
            return result;
        }
        finally
        {
            WanScratchPool.Return(upsampled);
        }
    }

    /// <summary>
    /// Zero-allocation steady-state 2D spatial upsample + 3x3 conv into caller-owned destination buffer.
    /// </summary>
    internal static void Resample2DInto(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int inH, int inW)
    {
        int outH = inH * 2;
        int outW = inW * 2;
        float[] upsampled = WanScratchPool.Rent(inC * outH * outW);
        try
        {
            fixed (float* pUpsampled = upsampled)
            {
                Upsample2x_Nearest(pSrc, pUpsampled, inC, inH, inW);
                Conv2D_3x3(pUpsampled, pDst, pW, pB, inC, outC, outH, outW);
            }
        }
        finally
        {
            WanScratchPool.Return(upsampled);
        }
    }

    /// <summary>
    /// Wan 2.1 Channel-First RMSNorm (+ optional fused AVX-512/AVX2 SiLU):
    /// <c>invRms = 1 / sqrt((sum_c x_c^2) / C + 1e-12)</c> — exact epsilon parity with GPU <c>wan_rmsnorm_silu</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void WanRMSNorm(float* src, float* dst, float* gamma, int channels, int spatial, bool applySilu)
    {
        float invChannels = 1.0f / channels;
        const float eps = 1e-12f;
        const int tileSize = 1024;
        int numTiles = (spatial + tileSize - 1) / tileSize;

        Parallel.For(0, numTiles, tileIdx =>
        {
            int sStart = tileIdx * tileSize;
            int sEnd = Math.Min(sStart + tileSize, spatial);
            int curTile = sEnd - sStart;

            float* sumSq = stackalloc float[curTile];
            new Span<float>(sumSq, curTile).Clear();

            for (int c = 0; c < channels; c++)
            {
                float* pSrcC = src + (long)c * spatial + sStart;
                int i = 0;
                if (Vector512.IsHardwareAccelerated && curTile >= 16)
                {
                    for (; i <= curTile - 16; i += 16)
                    {
                        var vSrc = Vector512.Load(pSrcC + i);
                        var vSum = Vector512.Load(sumSq + i);
                        Vector512.FusedMultiplyAdd(vSrc, vSrc, vSum).Store(sumSq + i);
                    }
                }
                if (Vector256.IsHardwareAccelerated && i <= curTile - 8)
                {
                    for (; i <= curTile - 8; i += 8)
                    {
                        var vSrc = Vector256.Load(pSrcC + i);
                        var vSum = Vector256.Load(sumSq + i);
                        Vector256.FusedMultiplyAdd(vSrc, vSrc, vSum).Store(sumSq + i);
                    }
                }
                for (; i < curTile; i++)
                {
                    float v = pSrcC[i];
                    sumSq[i] += v * v;
                }
            }

            // Compute invRms = 1 / sqrt(sumSq / C + 1e-12f) matching GPU wan_rmsnorm_silu exactly
            float* invRms = stackalloc float[curTile];
            {
                int i = 0;
                if (Vector512.IsHardwareAccelerated && curTile >= 16)
                {
                    var vInvC = Vector512.Create(invChannels);
                    var vEps = Vector512.Create(eps);
                    var vOne = Vector512<float>.One;
                    for (; i <= curTile - 16; i += 16)
                    {
                        var vMeanSq = Vector512.FusedMultiplyAdd(Vector512.Load(sumSq + i), vInvC, vEps);
                        (vOne / Vector512.Sqrt(vMeanSq)).Store(invRms + i);
                    }
                }
                if (Vector256.IsHardwareAccelerated && i <= curTile - 8)
                {
                    var vInvC = Vector256.Create(invChannels);
                    var vEps = Vector256.Create(eps);
                    var vOne = Vector256<float>.One;
                    for (; i <= curTile - 8; i += 8)
                    {
                        var vMeanSq = Vector256.FusedMultiplyAdd(Vector256.Load(sumSq + i), vInvC, vEps);
                        (vOne / Vector256.Sqrt(vMeanSq)).Store(invRms + i);
                    }
                }
                for (; i < curTile; i++)
                {
                    invRms[i] = 1.0f / MathF.Sqrt(sumSq[i] * invChannels + eps);
                }
            }

            for (int c = 0; c < channels; c++)
            {
                float g = gamma[c];
                float* pSrcC = src + (long)c * spatial + sStart;
                float* pDstC = dst + (long)c * spatial + sStart;

                if (!applySilu)
                {
                    int i = 0;
                    if (Vector512.IsHardwareAccelerated && curTile >= 16)
                    {
                        var vG = Vector512.Create(g);
                        for (; i <= curTile - 16; i += 16)
                        {
                            var vSrc = Vector512.Load(pSrcC + i);
                            var vInv = Vector512.Load(invRms + i);
                            (vSrc * vInv * vG).Store(pDstC + i);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated && i <= curTile - 8)
                    {
                        var vG = Vector256.Create(g);
                        for (; i <= curTile - 8; i += 8)
                        {
                            var vSrc = Vector256.Load(pSrcC + i);
                            var vInv = Vector256.Load(invRms + i);
                            (vSrc * vInv * vG).Store(pDstC + i);
                        }
                    }
                    for (; i < curTile; i++)
                    {
                        pDstC[i] = pSrcC[i] * invRms[i] * g;
                    }
                }
                else
                {
                    // Fused AVX-512 / AVX2 RMSNorm + SiLU: norm / (1 + exp(-norm))
                    int i = 0;
                    if (Vector512.IsHardwareAccelerated && curTile >= 16)
                    {
                        var vG = Vector512.Create(g);
                        var vOne = Vector512<float>.One;
                        for (; i <= curTile - 16; i += 16)
                        {
                            var vNorm = Vector512.Load(pSrcC + i) * Vector512.Load(invRms + i) * vG;
                            var vExp = FastExp512(-vNorm);
                            (vNorm / (vOne + vExp)).Store(pDstC + i);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated && i <= curTile - 8)
                    {
                        var vG = Vector256.Create(g);
                        var vOne = Vector256<float>.One;
                        for (; i <= curTile - 8; i += 8)
                        {
                            var vNorm = Vector256.Load(pSrcC + i) * Vector256.Load(invRms + i) * vG;
                            var vExp = FastExp256(-vNorm);
                            (vNorm / (vOne + vExp)).Store(pDstC + i);
                        }
                    }
                    for (; i < curTile; i++)
                    {
                        float norm = pSrcC[i] * invRms[i] * g;
                        pDstC[i] = norm / (1.0f + MathF.Exp(-norm));
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateConv3x3Row(float* pSrc, float* pDstRow, float* w, int y, int H, int W)
    {
        for (int dy = -1; dy <= 1; dy++)
        {
            int yin = y + dy;
            if (yin < 0 || yin >= H) continue;

            float* pSrcRow = pSrc + (long)yin * W;
            float* wRow = w + (dy + 1) * 3;

            float w0 = wRow[0];
            float w1 = wRow[1];
            float w2 = wRow[2];

            if (w0 == 0f && w1 == 0f && w2 == 0f) continue;

            if ((Vector512.IsHardwareAccelerated && W >= 18) || (Vector256.IsHardwareAccelerated && W >= 16))
            {
                pDstRow[0] += pSrcRow[0] * w1 + pSrcRow[1] * w2;

                int x = 1;
                if (Vector512.IsHardwareAccelerated && W >= 18)
                {
                    var vW0 = Vector512.Create(w0);
                    var vW1 = Vector512.Create(w1);
                    var vW2 = Vector512.Create(w2);
                    int xEnd512 = W - 17;
                    for (; x <= xEnd512; x += 16)
                    {
                        var vDst = Vector512.Load(pDstRow + x);
                        vDst = Vector512.FusedMultiplyAdd(Vector512.Load(pSrcRow + x - 1), vW0, vDst);
                        vDst = Vector512.FusedMultiplyAdd(Vector512.Load(pSrcRow + x), vW1, vDst);
                        vDst = Vector512.FusedMultiplyAdd(Vector512.Load(pSrcRow + x + 1), vW2, vDst);
                        vDst.Store(pDstRow + x);
                    }
                }
                if (Vector256.IsHardwareAccelerated && x <= W - 9)
                {
                    var vW0 = Vector256.Create(w0);
                    var vW1 = Vector256.Create(w1);
                    var vW2 = Vector256.Create(w2);
                    int xEnd = W - 9;
                    for (; x <= xEnd; x += 8)
                    {
                        var vDst = Vector256.Load(pDstRow + x);
                        vDst = Vector256.FusedMultiplyAdd(Vector256.Load(pSrcRow + x - 1), vW0, vDst);
                        vDst = Vector256.FusedMultiplyAdd(Vector256.Load(pSrcRow + x), vW1, vDst);
                        vDst = Vector256.FusedMultiplyAdd(Vector256.Load(pSrcRow + x + 1), vW2, vDst);
                        vDst.Store(pDstRow + x);
                    }
                }

                for (; x < W - 1; x++)
                {
                    pDstRow[x] += pSrcRow[x - 1] * w0 + pSrcRow[x] * w1 + pSrcRow[x + 1] * w2;
                }

                pDstRow[W - 1] += pSrcRow[W - 2] * w0 + pSrcRow[W - 1] * w1;
            }
            else
            {
                pDstRow[0] += pSrcRow[0] * w1 + (W > 1 ? pSrcRow[1] * w2 : 0f);
                for (int x = 1; x < W - 1; x++)
                {
                    pDstRow[x] += pSrcRow[x - 1] * w0 + pSrcRow[x] * w1 + pSrcRow[x + 1] * w2;
                }
                if (W > 1) pDstRow[W - 1] += pSrcRow[W - 2] * w0 + pSrcRow[W - 1] * w1;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv3D_Causal(
        float* pT0, float* pT1, float* pT2, float* pDst, float* pW, float* pB,
        int inC, int outC, int H, int W)
    {
        int spatial = H * W;
        long totalOps = (long)outC * inC * 27 * spatial;

        // Dispatch large channel-heavy 3D causal convs through tiled im2col + AVX-512 QuantKernels.SgemmNT
        if (inC >= 16 && outC >= 16 && spatial >= 16 && totalOps >= 262_144)
        {
            Conv3D_Causal_Sgemm(pT0, pT1, pT2, pDst, pW, pB, inC, outC, H, W);
            return;
        }

        Conv3D_Causal_Direct(pT0, pT1, pT2, pDst, pW, pB, inC, outC, H, W);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv3D_Causal_Direct(
        float* pT0, float* pT1, float* pT2, float* pDst, float* pW, float* pB,
        int inC, int outC, int H, int W)
    {
        int spatial = H * W;

        Parallel.For(0, outC, oc =>
        {
            float b = pB != null ? pB[oc] : 0f;
            float* pWOc = pW + (long)oc * inC * 27;
            float* pDstOc = pDst + (long)oc * spatial;

            for (int y = 0; y < H; y++)
            {
                float* pDstRow = pDstOc + (long)y * W;
                FillRow(pDstRow, W, b);

                for (int ic = 0; ic < inC; ic++)
                {
                    float* pWIc = pWOc + ic * 27;
                    long icSpatial = (long)ic * spatial;

                    float* pSrcT0 = pT0 != null ? pT0 + icSpatial : null;
                    float* pSrcT1 = pT1 != null ? pT1 + icSpatial : null;
                    float* pSrcT2 = pT2 + icSpatial;

                    if (pSrcT0 != null)
                    {
                        AccumulateConv3x3Row(pSrcT0, pDstRow, pWIc + 0, y, H, W);
                    }
                    if (pSrcT1 != null)
                    {
                        AccumulateConv3x3Row(pSrcT1, pDstRow, pWIc + 9, y, H, W);
                    }
                    AccumulateConv3x3Row(pSrcT2, pDstRow, pWIc + 18, y, H, W);
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv3D_Causal_Sgemm(
        float* pT0, float* pT1, float* pT2, float* pDst, float* pW, float* pB,
        int inC, int outC, int H, int W)
    {
        int spatial = H * W;
        int kDim = inC * 27;

        // Choose row-tile height so im2col stays <= ~16 MiB (L3 cache friendly, zero LOH churn)
        int maxTileSpatial = Math.Clamp(4_194_304 / kDim, W, spatial);
        int rowsPerTile = Math.Clamp(maxTileSpatial / W, 1, H);
        int maxPixels = rowsPerTile * W;

        float[] colBuf = WanScratchPool.Rent(maxPixels * kDim);
        bool singleTile = (rowsPerTile >= H);
        float[]? tileOutBuf = singleTile ? null : WanScratchPool.Rent(outC * maxPixels);

        try
        {
            fixed (float* pCol = colBuf, pTileOut = tileOutBuf)
            {
                nint colAddr = (nint)pCol;
                nint t0Addr = (nint)pT0;
                nint t1Addr = (nint)pT1;
                nint t2Addr = (nint)pT2;

                for (int y0 = 0; y0 < H; y0 += rowsPerTile)
                {
                    int yCount = Math.Min(rowsPerTile, H - y0);
                    int tileSpatial = yCount * W;

                    // Pack spatial patch [tileSpatial, inC * 27] matching weight layout [outC, inC, 3(t), 3(y), 3(x)]
                    Parallel.For(0, tileSpatial, s =>
                    {
                        int localY = s / W;
                        int x = s - localY * W;
                        int y = y0 + localY;
                        float* dstRow = (float*)colAddr + (long)s * kDim;
                        float* pt0 = (float*)t0Addr;
                        float* pt1 = (float*)t1Addr;
                        float* pt2 = (float*)t2Addr;

                        for (int ic = 0; ic < inC; ic++)
                        {
                            long icOff = (long)ic * spatial;
                            float* dstIc = dstRow + ic * 27;

                            if (pt0 != null)
                            {
                                Pack3x3Patch(pt0 + icOff, dstIc, y, x, H, W);
                            }
                            else
                            {
                                new Span<float>(dstIc, 9).Clear();
                            }

                            if (pt1 != null)
                            {
                                Pack3x3Patch(pt1 + icOff, dstIc + 9, y, x, H, W);
                            }
                            else
                            {
                                new Span<float>(dstIc + 9, 9).Clear();
                            }

                            Pack3x3Patch(pt2 + icOff, dstIc + 18, y, x, H, W);
                        }
                    });

                    // C[outC, tileSpatial] = W[outC, kDim] * col[tileSpatial, kDim]^T
                    float* sgemmOut = singleTile ? pDst : pTileOut;
                    QuantKernels.SgemmNT(pW, pCol, sgemmOut, outC, tileSpatial, kDim, bias: null, accumulate: false);

                    if (singleTile)
                    {
                        if (pB != null) AddBiasPerChannel(pDst, pB, outC, spatial);
                    }
                    else
                    {
                        int dstOffset = y0 * W;
                        nint dstBase = (nint)pDst;
                        nint srcBase = (nint)pTileOut;
                        nint biasAddr = (nint)pB;
                        Parallel.For(0, outC, oc =>
                        {
                            float* srcRow = (float*)srcBase + (long)oc * tileSpatial;
                            float* dstRow = (float*)dstBase + (long)oc * spatial + dstOffset;
                            if (biasAddr != 0)
                            {
                                AddScalarCopy(srcRow, dstRow, tileSpatial, ((float*)biasAddr)[oc]);
                            }
                            else
                            {
                                Buffer.MemoryCopy(srcRow, dstRow, (long)tileSpatial * sizeof(float), (long)tileSpatial * sizeof(float));
                            }
                        });
                    }
                }
            }
        }
        finally
        {
            WanScratchPool.Return(colBuf);
            WanScratchPool.Return(tileOutBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Pack3x3Patch(float* srcPlane, float* dst9, int y, int x, int H, int W)
    {
        if (y > 0 && y < H - 1 && x > 0 && x < W - 1)
        {
            float* r0 = srcPlane + (long)(y - 1) * W + x - 1;
            float* r1 = r0 + W;
            float* r2 = r1 + W;
            dst9[0] = r0[0]; dst9[1] = r0[1]; dst9[2] = r0[2];
            dst9[3] = r1[0]; dst9[4] = r1[1]; dst9[5] = r1[2];
            dst9[6] = r2[0]; dst9[7] = r2[1]; dst9[8] = r2[2];
            return;
        }

        int idx = 0;
        for (int dy = -1; dy <= 1; dy++)
        {
            int iy = y + dy;
            if ((uint)iy >= (uint)H)
            {
                dst9[idx] = 0f; dst9[idx + 1] = 0f; dst9[idx + 2] = 0f;
                idx += 3;
            }
            else
            {
                float* row = srcPlane + (long)iy * W;
                for (int dx = -1; dx <= 1; dx++)
                {
                    int ix = x + dx;
                    dst9[idx++] = (uint)ix < (uint)W ? row[ix] : 0f;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv1x1_3D_Causal(
        float* pT0, float* pT1, float* pT2, float* pDst, float* pW, float* pB,
        int inC, int outC, int H, int W)
    {
        int spatial = H * W;

        Parallel.For(0, outC, oc =>
        {
            float b = pB != null ? pB[oc] : 0f;
            float* pWOc = pW + (long)oc * inC * 3;
            float* pDstOc = pDst + (long)oc * spatial;

            FillRow(pDstOc, spatial, b);

            for (int ic = 0; ic < inC; ic++)
            {
                float* wIc = pWOc + ic * 3;
                long icSpatial = (long)ic * spatial;

                float w0 = wIc[0];
                float w1 = wIc[1];
                float w2 = wIc[2];

                float* pSrcT0 = pT0 != null ? pT0 + icSpatial : null;
                float* pSrcT1 = pT1 != null ? pT1 + icSpatial : null;
                float* pSrcT2 = pT2 + icSpatial;

                int s = 0;
                if (Vector512.IsHardwareAccelerated && spatial >= 16)
                {
                    var vW0 = pSrcT0 != null ? Vector512.Create(w0) : Vector512<float>.Zero;
                    var vW1 = pSrcT1 != null ? Vector512.Create(w1) : Vector512<float>.Zero;
                    var vW2 = Vector512.Create(w2);

                    for (; s <= spatial - 16; s += 16)
                    {
                        var vDst = Vector512.Load(pDstOc + s);
                        if (pSrcT0 != null)
                        {
                            vDst = Vector512.FusedMultiplyAdd(Vector512.Load(pSrcT0 + s), vW0, vDst);
                        }
                        if (pSrcT1 != null)
                        {
                            vDst = Vector512.FusedMultiplyAdd(Vector512.Load(pSrcT1 + s), vW1, vDst);
                        }
                        vDst = Vector512.FusedMultiplyAdd(Vector512.Load(pSrcT2 + s), vW2, vDst);
                        vDst.Store(pDstOc + s);
                    }
                }
                if (Vector256.IsHardwareAccelerated && s <= spatial - 8)
                {
                    var vW0 = pSrcT0 != null ? Vector256.Create(w0) : Vector256<float>.Zero;
                    var vW1 = pSrcT1 != null ? Vector256.Create(w1) : Vector256<float>.Zero;
                    var vW2 = Vector256.Create(w2);

                    for (; s <= spatial - 8; s += 8)
                    {
                        var vDst = Vector256.Load(pDstOc + s);
                        if (pSrcT0 != null)
                        {
                            vDst = Vector256.FusedMultiplyAdd(Vector256.Load(pSrcT0 + s), vW0, vDst);
                        }
                        if (pSrcT1 != null)
                        {
                            vDst = Vector256.FusedMultiplyAdd(Vector256.Load(pSrcT1 + s), vW1, vDst);
                        }
                        vDst = Vector256.FusedMultiplyAdd(Vector256.Load(pSrcT2 + s), vW2, vDst);
                        vDst.Store(pDstOc + s);
                    }
                }
                for (; s < spatial; s++)
                {
                    float sum = 0f;
                    if (pSrcT0 != null) sum += pSrcT0[s] * w0;
                    if (pSrcT1 != null) sum += pSrcT1[s] * w1;
                    sum += pSrcT2[s] * w2;
                    pDstOc[s] += sum;
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillRow(float* dst, int len, float value)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vB = Vector512.Create(value);
            for (; i <= len - 16; i += 16) vB.Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vB = Vector256.Create(value);
            for (; i <= len - 8; i += 8) vB.Store(dst + i);
        }
        for (; i < len; i++) dst[i] = value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddScalarCopy(float* src, float* dst, int len, float bias)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vB = Vector512.Create(bias);
            for (; i <= len - 16; i += 16) (Vector512.Load(src + i) + vB).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vB = Vector256.Create(bias);
            for (; i <= len - 8; i += 8) (Vector256.Load(src + i) + vB).Store(dst + i);
        }
        for (; i < len; i++) dst[i] = src[i] + bias;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddBiasPerChannel(float* dst, float* bias, int outC, int spatial)
    {
        nint dstAddr = (nint)dst;
        nint biasAddr = (nint)bias;
        Parallel.For(0, outC, oc =>
        {
            float b = ((float*)biasAddr)[oc];
            if (b == 0f) return;
            float* row = (float*)dstAddr + (long)oc * spatial;
            int i = 0;
            if (Vector512.IsHardwareAccelerated && spatial >= 16)
            {
                var vB = Vector512.Create(b);
                for (; i <= spatial - 16; i += 16) (Vector512.Load(row + i) + vB).Store(row + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= spatial - 8)
            {
                var vB = Vector256.Create(b);
                for (; i <= spatial - 8; i += 8) (Vector256.Load(row + i) + vB).Store(row + i);
            }
            for (; i < spatial; i++) row[i] += b;
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void TransposeChannelsToSpatial(float* srcChFirst, float* dstTokFirst, int channels, int spatial)
    {
        const int block = 32;
        int numSB = (spatial + block - 1) / block;
        nint srcAddr = (nint)srcChFirst;
        nint dstAddr = (nint)dstTokFirst;

        if ((long)channels * spatial >= 32_768 && numSB > 1)
        {
            Parallel.For(0, numSB, sb =>
            {
                int sStart = sb * block;
                int sEnd = Math.Min(sStart + block, spatial);
                float* pSrc = (float*)srcAddr;
                float* pDst = (float*)dstAddr;
                for (int c0 = 0; c0 < channels; c0 += block)
                {
                    int cEnd = Math.Min(c0 + block, channels);
                    for (int c = c0; c < cEnd; c++)
                    {
                        float* srcRow = pSrc + (long)c * spatial;
                        for (int s = sStart; s < sEnd; s++)
                        {
                            pDst[(long)s * channels + c] = srcRow[s];
                        }
                    }
                }
            });
        }
        else
        {
            for (int c = 0; c < channels; c++)
            {
                float* srcRow = srcChFirst + (long)c * spatial;
                for (int s = 0; s < spatial; s++)
                {
                    dstTokFirst[(long)s * channels + c] = srcRow[s];
                }
            }
        }
    }

    /// <summary>
    /// High-throughput 1x1 2D convolution <c>Dst[outC, spatial] = W[outC, inC] * Src[inC, spatial] + B[outC]</c>.
    /// Uses zero-transpose 8x32 AVX-512 / 4x16 AVX2 register-blocked planar micro-kernels (zero scratch allocs,
    /// fused bias, 8x lower memory traffic) for planar spatial maps and <see cref="QuantKernels.SgemmNT"/>
    /// for narrow-spatial / general GEMM shapes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv2D_1x1(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int spatial)
    {
        if (Vector512.IsHardwareAccelerated && spatial >= 32 && outC >= 8)
        {
            Conv2D_1x1_Blocked512(pSrc, pDst, pW, pB, inC, outC, spatial);
            return;
        }

        if (Vector256.IsHardwareAccelerated && spatial >= 16 && outC >= 4)
        {
            Conv2D_1x1_Blocked256(pSrc, pDst, pW, pB, inC, outC, spatial);
            return;
        }

        long totalOps = (long)inC * outC * spatial;
        if (totalOps >= 16_384 && inC >= 8 && outC >= 8 && spatial >= 4)
        {
            Conv2D_1x1_Sgemm(pSrc, pDst, pW, pB, inC, outC, spatial);
            return;
        }

        Conv2D_1x1_Direct(pSrc, pDst, pW, pB, inC, outC, spatial);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv2D_1x1_Sgemm(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int spatial)
    {
        float[] srcT = WanScratchPool.Rent(inC * spatial);
        try
        {
            fixed (float* pSrcT = srcT)
            {
                TransposeChannelsToSpatial(pSrc, pSrcT, inC, spatial);
                QuantKernels.SgemmNT(pW, pSrcT, pDst, outC, spatial, inC, bias: null, accumulate: false);
            }

            if (pB != null)
            {
                AddBiasPerChannel(pDst, pB, outC, spatial);
            }
        }
        finally
        {
            WanScratchPool.Return(srcT);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv2D_1x1_Blocked512(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int spatial)
    {
        nint srcAddr = (nint)pSrc;
        nint dstAddr = (nint)pDst;
        nint wAddr = (nint)pW;
        nint bAddr = (nint)pB;
        int numBlocks = (outC + 7) >> 3;

        Parallel.For(0, numBlocks, blk =>
        {
            int oc0 = blk << 3;
            int rows = Math.Min(8, outC - oc0);
            float* srcBase = (float*)srcAddr;
            float* dstBase = (float*)dstAddr;
            float* wBase = (float*)wAddr;
            float* bBase = (float*)bAddr;

            if (rows == 8)
            {
                float* w0 = wBase + (long)(oc0 + 0) * inC;
                float* w1 = wBase + (long)(oc0 + 1) * inC;
                float* w2 = wBase + (long)(oc0 + 2) * inC;
                float* w3 = wBase + (long)(oc0 + 3) * inC;
                float* w4 = wBase + (long)(oc0 + 4) * inC;
                float* w5 = wBase + (long)(oc0 + 5) * inC;
                float* w6 = wBase + (long)(oc0 + 6) * inC;
                float* w7 = wBase + (long)(oc0 + 7) * inC;

                float* d0 = dstBase + (long)(oc0 + 0) * spatial;
                float* d1 = dstBase + (long)(oc0 + 1) * spatial;
                float* d2 = dstBase + (long)(oc0 + 2) * spatial;
                float* d3 = dstBase + (long)(oc0 + 3) * spatial;
                float* d4 = dstBase + (long)(oc0 + 4) * spatial;
                float* d5 = dstBase + (long)(oc0 + 5) * spatial;
                float* d6 = dstBase + (long)(oc0 + 6) * spatial;
                float* d7 = dstBase + (long)(oc0 + 7) * spatial;

                float b0 = bBase != null ? bBase[oc0 + 0] : 0f;
                float b1 = bBase != null ? bBase[oc0 + 1] : 0f;
                float b2 = bBase != null ? bBase[oc0 + 2] : 0f;
                float b3 = bBase != null ? bBase[oc0 + 3] : 0f;
                float b4 = bBase != null ? bBase[oc0 + 4] : 0f;
                float b5 = bBase != null ? bBase[oc0 + 5] : 0f;
                float b6 = bBase != null ? bBase[oc0 + 6] : 0f;
                float b7 = bBase != null ? bBase[oc0 + 7] : 0f;

                int s = 0;
                for (; s <= spatial - 32; s += 32)
                {
                    var c0L = Vector512.Create(b0); var c0H = c0L;
                    var c1L = Vector512.Create(b1); var c1H = c1L;
                    var c2L = Vector512.Create(b2); var c2H = c2L;
                    var c3L = Vector512.Create(b3); var c3H = c3L;
                    var c4L = Vector512.Create(b4); var c4H = c4L;
                    var c5L = Vector512.Create(b5); var c5H = c5L;
                    var c6L = Vector512.Create(b6); var c6H = c6L;
                    var c7L = Vector512.Create(b7); var c7H = c7L;

                    for (int ic = 0; ic < inC; ic++)
                    {
                        float* pS = srcBase + (long)ic * spatial + s;
                        var vL = Vector512.Load(pS);
                        var vH = Vector512.Load(pS + 16);

                        var vw0 = Vector512.Create(w0[ic]);
                        c0L = Vector512.FusedMultiplyAdd(vw0, vL, c0L);
                        c0H = Vector512.FusedMultiplyAdd(vw0, vH, c0H);
                        var vw1 = Vector512.Create(w1[ic]);
                        c1L = Vector512.FusedMultiplyAdd(vw1, vL, c1L);
                        c1H = Vector512.FusedMultiplyAdd(vw1, vH, c1H);
                        var vw2 = Vector512.Create(w2[ic]);
                        c2L = Vector512.FusedMultiplyAdd(vw2, vL, c2L);
                        c2H = Vector512.FusedMultiplyAdd(vw2, vH, c2H);
                        var vw3 = Vector512.Create(w3[ic]);
                        c3L = Vector512.FusedMultiplyAdd(vw3, vL, c3L);
                        c3H = Vector512.FusedMultiplyAdd(vw3, vH, c3H);
                        var vw4 = Vector512.Create(w4[ic]);
                        c4L = Vector512.FusedMultiplyAdd(vw4, vL, c4L);
                        c4H = Vector512.FusedMultiplyAdd(vw4, vH, c4H);
                        var vw5 = Vector512.Create(w5[ic]);
                        c5L = Vector512.FusedMultiplyAdd(vw5, vL, c5L);
                        c5H = Vector512.FusedMultiplyAdd(vw5, vH, c5H);
                        var vw6 = Vector512.Create(w6[ic]);
                        c6L = Vector512.FusedMultiplyAdd(vw6, vL, c6L);
                        c6H = Vector512.FusedMultiplyAdd(vw6, vH, c6H);
                        var vw7 = Vector512.Create(w7[ic]);
                        c7L = Vector512.FusedMultiplyAdd(vw7, vL, c7L);
                        c7H = Vector512.FusedMultiplyAdd(vw7, vH, c7H);
                    }

                    c0L.Store(d0 + s); c0H.Store(d0 + s + 16);
                    c1L.Store(d1 + s); c1H.Store(d1 + s + 16);
                    c2L.Store(d2 + s); c2H.Store(d2 + s + 16);
                    c3L.Store(d3 + s); c3H.Store(d3 + s + 16);
                    c4L.Store(d4 + s); c4H.Store(d4 + s + 16);
                    c5L.Store(d5 + s); c5H.Store(d5 + s + 16);
                    c6L.Store(d6 + s); c6H.Store(d6 + s + 16);
                    c7L.Store(d7 + s); c7H.Store(d7 + s + 16);
                }

                if (s <= spatial - 16)
                {
                    var c0 = Vector512.Create(b0);
                    var c1 = Vector512.Create(b1);
                    var c2 = Vector512.Create(b2);
                    var c3 = Vector512.Create(b3);
                    var c4 = Vector512.Create(b4);
                    var c5 = Vector512.Create(b5);
                    var c6 = Vector512.Create(b6);
                    var c7 = Vector512.Create(b7);

                    for (int ic = 0; ic < inC; ic++)
                    {
                        var v = Vector512.Load(srcBase + (long)ic * spatial + s);
                        c0 = Vector512.FusedMultiplyAdd(Vector512.Create(w0[ic]), v, c0);
                        c1 = Vector512.FusedMultiplyAdd(Vector512.Create(w1[ic]), v, c1);
                        c2 = Vector512.FusedMultiplyAdd(Vector512.Create(w2[ic]), v, c2);
                        c3 = Vector512.FusedMultiplyAdd(Vector512.Create(w3[ic]), v, c3);
                        c4 = Vector512.FusedMultiplyAdd(Vector512.Create(w4[ic]), v, c4);
                        c5 = Vector512.FusedMultiplyAdd(Vector512.Create(w5[ic]), v, c5);
                        c6 = Vector512.FusedMultiplyAdd(Vector512.Create(w6[ic]), v, c6);
                        c7 = Vector512.FusedMultiplyAdd(Vector512.Create(w7[ic]), v, c7);
                    }

                    c0.Store(d0 + s); c1.Store(d1 + s); c2.Store(d2 + s); c3.Store(d3 + s);
                    c4.Store(d4 + s); c5.Store(d5 + s); c6.Store(d6 + s); c7.Store(d7 + s);
                    s += 16;
                }

                for (; s < spatial; s++)
                {
                    float a0 = b0, a1 = b1, a2 = b2, a3 = b3, a4 = b4, a5 = b5, a6 = b6, a7 = b7;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        float x = srcBase[(long)ic * spatial + s];
                        a0 += w0[ic] * x; a1 += w1[ic] * x; a2 += w2[ic] * x; a3 += w3[ic] * x;
                        a4 += w4[ic] * x; a5 += w5[ic] * x; a6 += w6[ic] * x; a7 += w7[ic] * x;
                    }
                    d0[s] = a0; d1[s] = a1; d2[s] = a2; d3[s] = a3;
                    d4[s] = a4; d5[s] = a5; d6[s] = a6; d7[s] = a7;
                }
            }
            else
            {
                for (int oc = oc0; oc < oc0 + rows; oc++)
                {
                    float b = bBase != null ? bBase[oc] : 0f;
                    float* wRow = wBase + (long)oc * inC;
                    float* dRow = dstBase + (long)oc * spatial;
                    FillRow(dRow, spatial, b);
                    for (int ic = 0; ic < inC; ic++)
                    {
                        float w = wRow[ic];
                        if (w == 0f) continue;
                        float* sRow = srcBase + (long)ic * spatial;
                        var vW = Vector512.Create(w);
                        int s = 0;
                        for (; s <= spatial - 16; s += 16)
                            Vector512.FusedMultiplyAdd(Vector512.Load(sRow + s), vW, Vector512.Load(dRow + s)).Store(dRow + s);
                        for (; s < spatial; s++) dRow[s] += sRow[s] * w;
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv2D_1x1_Blocked256(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int spatial)
    {
        nint srcAddr = (nint)pSrc;
        nint dstAddr = (nint)pDst;
        nint wAddr = (nint)pW;
        nint bAddr = (nint)pB;
        int numBlocks = (outC + 3) >> 2;

        Parallel.For(0, numBlocks, blk =>
        {
            int oc0 = blk << 2;
            int rows = Math.Min(4, outC - oc0);
            float* srcBase = (float*)srcAddr;
            float* dstBase = (float*)dstAddr;
            float* wBase = (float*)wAddr;
            float* bBase = (float*)bAddr;

            if (rows == 4)
            {
                float* w0 = wBase + (long)(oc0 + 0) * inC;
                float* w1 = wBase + (long)(oc0 + 1) * inC;
                float* w2 = wBase + (long)(oc0 + 2) * inC;
                float* w3 = wBase + (long)(oc0 + 3) * inC;

                float* d0 = dstBase + (long)(oc0 + 0) * spatial;
                float* d1 = dstBase + (long)(oc0 + 1) * spatial;
                float* d2 = dstBase + (long)(oc0 + 2) * spatial;
                float* d3 = dstBase + (long)(oc0 + 3) * spatial;

                float b0 = bBase != null ? bBase[oc0 + 0] : 0f;
                float b1 = bBase != null ? bBase[oc0 + 1] : 0f;
                float b2 = bBase != null ? bBase[oc0 + 2] : 0f;
                float b3 = bBase != null ? bBase[oc0 + 3] : 0f;

                int s = 0;
                for (; s <= spatial - 16; s += 16)
                {
                    var c0L = Vector256.Create(b0); var c0H = c0L;
                    var c1L = Vector256.Create(b1); var c1H = c1L;
                    var c2L = Vector256.Create(b2); var c2H = c2L;
                    var c3L = Vector256.Create(b3); var c3H = c3L;

                    for (int ic = 0; ic < inC; ic++)
                    {
                        float* pS = srcBase + (long)ic * spatial + s;
                        var vL = Vector256.Load(pS);
                        var vH = Vector256.Load(pS + 8);

                        var vw0 = Vector256.Create(w0[ic]);
                        c0L = Vector256.FusedMultiplyAdd(vw0, vL, c0L);
                        c0H = Vector256.FusedMultiplyAdd(vw0, vH, c0H);
                        var vw1 = Vector256.Create(w1[ic]);
                        c1L = Vector256.FusedMultiplyAdd(vw1, vL, c1L);
                        c1H = Vector256.FusedMultiplyAdd(vw1, vH, c1H);
                        var vw2 = Vector256.Create(w2[ic]);
                        c2L = Vector256.FusedMultiplyAdd(vw2, vL, c2L);
                        c2H = Vector256.FusedMultiplyAdd(vw2, vH, c2H);
                        var vw3 = Vector256.Create(w3[ic]);
                        c3L = Vector256.FusedMultiplyAdd(vw3, vL, c3L);
                        c3H = Vector256.FusedMultiplyAdd(vw3, vH, c3H);
                    }

                    c0L.Store(d0 + s); c0H.Store(d0 + s + 8);
                    c1L.Store(d1 + s); c1H.Store(d1 + s + 8);
                    c2L.Store(d2 + s); c2H.Store(d2 + s + 8);
                    c3L.Store(d3 + s); c3H.Store(d3 + s + 8);
                }

                for (; s < spatial; s++)
                {
                    float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        float x = srcBase[(long)ic * spatial + s];
                        a0 += w0[ic] * x; a1 += w1[ic] * x; a2 += w2[ic] * x; a3 += w3[ic] * x;
                    }
                    d0[s] = a0; d1[s] = a1; d2[s] = a2; d3[s] = a3;
                }
            }
            else
            {
                for (int oc = oc0; oc < oc0 + rows; oc++)
                {
                    float b = bBase != null ? bBase[oc] : 0f;
                    float* wRow = wBase + (long)oc * inC;
                    float* dRow = dstBase + (long)oc * spatial;
                    FillRow(dRow, spatial, b);
                    for (int ic = 0; ic < inC; ic++)
                    {
                        float w = wRow[ic];
                        if (w == 0f) continue;
                        float* sRow = srcBase + (long)ic * spatial;
                        var vW = Vector256.Create(w);
                        int s = 0;
                        for (; s <= spatial - 8; s += 8)
                            Vector256.FusedMultiplyAdd(Vector256.Load(sRow + s), vW, Vector256.Load(dRow + s)).Store(dRow + s);
                        for (; s < spatial; s++) dRow[s] += sRow[s] * w;
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv2D_1x1_Direct(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int spatial)
    {
        Parallel.For(0, outC, oc =>
        {
            float b = pB != null ? pB[oc] : 0f;
            float* pWOc = pW + (long)oc * inC;
            float* pDstOc = pDst + (long)oc * spatial;

            FillRow(pDstOc, spatial, b);

            for (int ic = 0; ic < inC; ic++)
            {
                float w = pWOc[ic];
                if (w == 0f) continue;
                float* pSrcIc = pSrc + (long)ic * spatial;

                int s = 0;
                if (Vector512.IsHardwareAccelerated && spatial >= 16)
                {
                    var vW = Vector512.Create(w);
                    for (; s <= spatial - 16; s += 16)
                    {
                        var vDst = Vector512.Load(pDstOc + s);
                        Vector512.FusedMultiplyAdd(Vector512.Load(pSrcIc + s), vW, vDst).Store(pDstOc + s);
                    }
                }
                if (Vector256.IsHardwareAccelerated && s <= spatial - 8)
                {
                    var vW = Vector256.Create(w);
                    for (; s <= spatial - 8; s += 8)
                    {
                        var vDst = Vector256.Load(pDstOc + s);
                        Vector256.FusedMultiplyAdd(Vector256.Load(pSrcIc + s), vW, vDst).Store(pDstOc + s);
                    }
                }
                for (; s < spatial; s++)
                {
                    pDstOc[s] += pSrcIc[s] * w;
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv2D_3x3(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int H, int W)
    {
        int spatial = H * W;
        long totalOps = (long)outC * inC * 9 * spatial;
        if (inC >= 16 && outC >= 16 && spatial >= 16 && totalOps >= 262_144)
        {
            Conv2D_3x3_Sgemm(pSrc, pDst, pW, pB, inC, outC, H, W);
            return;
        }

        Parallel.For(0, outC, oc =>
        {
            float b = pB != null ? pB[oc] : 0f;
            float* pWOc = pW + (long)oc * inC * 9;
            float* pDstOc = pDst + (long)oc * spatial;

            for (int y = 0; y < H; y++)
            {
                float* pDstRow = pDstOc + (long)y * W;
                FillRow(pDstRow, W, b);

                for (int ic = 0; ic < inC; ic++)
                {
                    float* wIc = pWOc + ic * 9;
                    float* pSrcIc = pSrc + (long)ic * spatial;
                    AccumulateConv3x3Row(pSrcIc, pDstRow, wIc, y, H, W);
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv2D_3x3_Sgemm(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int H, int W)
    {
        int spatial = H * W;
        int kDim = inC * 9;
        int maxTileSpatial = Math.Clamp(4_194_304 / kDim, W, spatial);
        int rowsPerTile = Math.Clamp(maxTileSpatial / W, 1, H);
        int maxPixels = rowsPerTile * W;

        float[] colBuf = WanScratchPool.Rent(maxPixels * kDim);
        bool singleTile = (rowsPerTile >= H);
        float[]? tileOutBuf = singleTile ? null : WanScratchPool.Rent(outC * maxPixels);

        try
        {
            fixed (float* pCol = colBuf, pTileOut = tileOutBuf)
            {
                nint colAddr = (nint)pCol;
                nint srcAddr = (nint)pSrc;

                for (int y0 = 0; y0 < H; y0 += rowsPerTile)
                {
                    int yCount = Math.Min(rowsPerTile, H - y0);
                    int tileSpatial = yCount * W;

                    Parallel.For(0, tileSpatial, s =>
                    {
                        int localY = s / W;
                        int x = s - localY * W;
                        int y = y0 + localY;
                        float* dstRow = (float*)colAddr + (long)s * kDim;
                        float* srcBase = (float*)srcAddr;

                        for (int ic = 0; ic < inC; ic++)
                        {
                            Pack3x3Patch(srcBase + (long)ic * spatial, dstRow + ic * 9, y, x, H, W);
                        }
                    });

                    float* sgemmOut = singleTile ? pDst : pTileOut;
                    QuantKernels.SgemmNT(pW, pCol, sgemmOut, outC, tileSpatial, kDim, bias: null, accumulate: false);

                    if (singleTile)
                    {
                        if (pB != null) AddBiasPerChannel(pDst, pB, outC, spatial);
                    }
                    else
                    {
                        int dstOffset = y0 * W;
                        nint dstBase = (nint)pDst;
                        nint outBase = (nint)pTileOut;
                        nint biasAddr = (nint)pB;
                        Parallel.For(0, outC, oc =>
                        {
                            float* srcRow = (float*)outBase + (long)oc * tileSpatial;
                            float* dstRow = (float*)dstBase + (long)oc * spatial + dstOffset;
                            if (biasAddr != 0)
                            {
                                AddScalarCopy(srcRow, dstRow, tileSpatial, ((float*)biasAddr)[oc]);
                            }
                            else
                            {
                                Buffer.MemoryCopy(srcRow, dstRow, (long)tileSpatial * sizeof(float), (long)tileSpatial * sizeof(float));
                            }
                        });
                    }
                }
            }
        }
        finally
        {
            WanScratchPool.Return(colBuf);
            WanScratchPool.Return(tileOutBuf);
        }
    }

    /// <summary>
    /// Official Wan 2.1 asymmetric spatial downsample: <c>ZeroPad2d((0, 1, 0, 1))</c> followed by
    /// <c>Conv2d(inC, outC, kernel_size=3, stride=2, padding=0)</c>, halving H and W via <see cref="QuantKernels.SgemmNT"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv2D_3x3_Stride2_AsymPad(
        float* pSrc, float* pDst, float* pW, float* pB,
        int inC, int outC, int inH, int inW)
    {
        int outH = inH / 2;
        int outW = inW / 2;
        int inSpatial = inH * inW;
        int outSpatial = outH * outW;
        int kDim = inC * 9;

        int maxTileSpatial = Math.Clamp(4_194_304 / kDim, Math.Max(1, outW), Math.Max(1, outSpatial));
        int rowsPerTile = Math.Clamp(maxTileSpatial / Math.Max(1, outW), 1, Math.Max(1, outH));
        int maxPixels = rowsPerTile * outW;

        float[] colBuf = WanScratchPool.Rent(maxPixels * kDim);
        bool singleTile = (rowsPerTile >= outH);
        float[]? tileOutBuf = singleTile ? null : WanScratchPool.Rent(outC * maxPixels);

        try
        {
            fixed (float* pCol = colBuf, pTileOut = tileOutBuf)
            {
                nint colAddr = (nint)pCol;
                nint srcAddr = (nint)pSrc;

                for (int oy0 = 0; oy0 < outH; oy0 += rowsPerTile)
                {
                    int yCount = Math.Min(rowsPerTile, outH - oy0);
                    int tileSpatial = yCount * outW;

                    Parallel.For(0, tileSpatial, s =>
                    {
                        int localY = s / outW;
                        int ox = s - localY * outW;
                        int oy = oy0 + localY;
                        int iyBase = oy * 2;
                        int ixBase = ox * 2;
                        float* dstRow = (float*)colAddr + (long)s * kDim;
                        float* srcBase = (float*)srcAddr;

                        for (int ic = 0; ic < inC; ic++)
                        {
                            float* plane = srcBase + (long)ic * inSpatial;
                            float* dst9 = dstRow + ic * 9;

                            // ZeroPad2d((0, 1, 0, 1)) -> top-left of 3x3 window is (2*oy, 2*ox); out-of-bounds right/bottom = 0
                            int idx = 0;
                            for (int ky = 0; ky < 3; ky++)
                            {
                                int iy = iyBase + ky;
                                if (iy >= inH)
                                {
                                    dst9[idx] = 0f; dst9[idx + 1] = 0f; dst9[idx + 2] = 0f;
                                    idx += 3;
                                }
                                else
                                {
                                    float* row = plane + (long)iy * inW;
                                    for (int kx = 0; kx < 3; kx++)
                                    {
                                        int ix = ixBase + kx;
                                        dst9[idx++] = ix < inW ? row[ix] : 0f;
                                    }
                                }
                            }
                        }
                    });

                    float* sgemmOut = singleTile ? pDst : pTileOut;
                    QuantKernels.SgemmNT(pW, pCol, sgemmOut, outC, tileSpatial, kDim, bias: null, accumulate: false);

                    if (singleTile)
                    {
                        if (pB != null) AddBiasPerChannel(pDst, pB, outC, outSpatial);
                    }
                    else
                    {
                        int dstOffset = oy0 * outW;
                        nint dstBase = (nint)pDst;
                        nint outBase = (nint)pTileOut;
                        nint biasAddr = (nint)pB;
                        Parallel.For(0, outC, oc =>
                        {
                            float* srcRow = (float*)outBase + (long)oc * tileSpatial;
                            float* dstRow = (float*)dstBase + (long)oc * outSpatial + dstOffset;
                            if (biasAddr != 0)
                            {
                                AddScalarCopy(srcRow, dstRow, tileSpatial, ((float*)biasAddr)[oc]);
                            }
                            else
                            {
                                Buffer.MemoryCopy(srcRow, dstRow, (long)tileSpatial * sizeof(float), (long)tileSpatial * sizeof(float));
                            }
                        });
                    }
                }
            }
        }
        finally
        {
            WanScratchPool.Return(colBuf);
            WanScratchPool.Return(tileOutBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void AddInPlaceSimd(float* dst, float* src, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
            {
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            for (; i <= count - 8; i += 8)
            {
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
            }
        }
        if (Vector128.IsHardwareAccelerated && i <= count - 4)
        {
            for (; i <= count - 4; i += 4)
            {
                (Vector128.Load(dst + i) + Vector128.Load(src + i)).Store(dst + i);
            }
        }
        for (; i < count; i++)
        {
            dst[i] += src[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Upsample2x_Nearest(float* src, float* dst, int channels, int inH, int inW)
    {
        int outH = inH * 2;
        int outW = inW * 2;
        int inSpatial = inH * inW;
        int outSpatial = outH * outW;
        nuint rowBytes = (nuint)((long)outW * sizeof(float));

        Parallel.For(0, channels, c =>
        {
            float* pSrcC = src + (long)c * inSpatial;
            float* pDstC = dst + (long)c * outSpatial;

            for (int inY = 0; inY < inH; inY++)
            {
                float* pSrcRow = pSrcC + (long)inY * inW;
                float* pDstRow0 = pDstC + (long)(inY * 2) * outW;
                float* pDstRow1 = pDstRow0 + outW;

                int x = 0;
                if (Vector256.IsHardwareAccelerated && inW >= 8)
                {
                    var idxLo = Vector128.Create(0, 0, 1, 1);
                    var idxHi = Vector128.Create(2, 2, 3, 3);
                    for (; x <= inW - 8; x += 8)
                    {
                        var v = Vector256.Load(pSrcRow + x);
                        Vector256.Create(Vector128.Shuffle(v.GetLower(), idxLo), Vector128.Shuffle(v.GetLower(), idxHi)).Store(pDstRow0 + x * 2);
                        Vector256.Create(Vector128.Shuffle(v.GetUpper(), idxLo), Vector128.Shuffle(v.GetUpper(), idxHi)).Store(pDstRow0 + x * 2 + 8);
                    }
                }
                if (Vector128.IsHardwareAccelerated && x <= inW - 4)
                {
                    var idxLo = Vector128.Create(0, 0, 1, 1);
                    var idxHi = Vector128.Create(2, 2, 3, 3);
                    for (; x <= inW - 4; x += 4)
                    {
                        var v = Vector128.Load(pSrcRow + x);
                        Vector128.Shuffle(v, idxLo).Store(pDstRow0 + x * 2);
                        Vector128.Shuffle(v, idxHi).Store(pDstRow0 + x * 2 + 4);
                    }
                }
                for (; x < inW; x++)
                {
                    float val = pSrcRow[x];
                    pDstRow0[x * 2] = val;
                    pDstRow0[x * 2 + 1] = val;
                }

                Buffer.MemoryCopy(pDstRow0, pDstRow1, rowBytes, rowBytes);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ClampToRgb(float* srcPlanar, byte* dstRgb, int H, int W)
    {
        int spatial = H * W;
        const int tileSize = 1024;
        int numTiles = (spatial + tileSize - 1) / tileSize;

        Parallel.For(0, numTiles, tileIdx =>
        {
            int sStart = tileIdx * tileSize;
            int sEnd = Math.Min(sStart + tileSize, spatial);
            int s = sStart;

            if (Vector256.IsHardwareAccelerated && sEnd - sStart >= 8)
            {
                var vHalf = Vector256.Create(0.5f);
                var vScale = Vector256.Create(255.0f);
                var vZero = Vector256<float>.Zero;
                int* tmpR = stackalloc int[8];
                int* tmpG = stackalloc int[8];
                int* tmpB = stackalloc int[8];

                for (; s <= sEnd - 8; s += 8)
                {
                    var vr = Vector256.FusedMultiplyAdd(Vector256.Load(srcPlanar + s), vHalf, vHalf) * vScale;
                    var vg = Vector256.FusedMultiplyAdd(Vector256.Load(srcPlanar + spatial + s), vHalf, vHalf) * vScale;
                    var vb = Vector256.FusedMultiplyAdd(Vector256.Load(srcPlanar + (long)spatial * 2 + s), vHalf, vHalf) * vScale;

                    vr = Vector256.Min(Vector256.Max(vr, vZero), vScale);
                    vg = Vector256.Min(Vector256.Max(vg, vZero), vScale);
                    vb = Vector256.Min(Vector256.Max(vb, vZero), vScale);

                    Vector256.ConvertToInt32(vr).Store(tmpR);
                    Vector256.ConvertToInt32(vg).Store(tmpG);
                    Vector256.ConvertToInt32(vb).Store(tmpB);

                    for (int k = 0; k < 8; k++)
                    {
                        int dstIdx = (s + k) * 3;
                        dstRgb[dstIdx] = (byte)tmpR[k];
                        dstRgb[dstIdx + 1] = (byte)tmpG[k];
                        dstRgb[dstIdx + 2] = (byte)tmpB[k];
                    }
                }
            }
            else if (Vector128.IsHardwareAccelerated && sEnd - sStart >= 4)
            {
                var vHalf = Vector128.Create(0.5f);
                var vScale = Vector128.Create(255.0f);
                var vZero = Vector128<float>.Zero;
                int* tmpR = stackalloc int[4];
                int* tmpG = stackalloc int[4];
                int* tmpB = stackalloc int[4];

                for (; s <= sEnd - 4; s += 4)
                {
                    var vr = Vector128.FusedMultiplyAdd(Vector128.Load(srcPlanar + s), vHalf, vHalf) * vScale;
                    var vg = Vector128.FusedMultiplyAdd(Vector128.Load(srcPlanar + spatial + s), vHalf, vHalf) * vScale;
                    var vb = Vector128.FusedMultiplyAdd(Vector128.Load(srcPlanar + (long)spatial * 2 + s), vHalf, vHalf) * vScale;

                    vr = Vector128.Min(Vector128.Max(vr, vZero), vScale);
                    vg = Vector128.Min(Vector128.Max(vg, vZero), vScale);
                    vb = Vector128.Min(Vector128.Max(vb, vZero), vScale);

                    Vector128.ConvertToInt32(vr).Store(tmpR);
                    Vector128.ConvertToInt32(vg).Store(tmpG);
                    Vector128.ConvertToInt32(vb).Store(tmpB);

                    for (int k = 0; k < 4; k++)
                    {
                        int dstIdx = (s + k) * 3;
                        dstRgb[dstIdx] = (byte)tmpR[k];
                        dstRgb[dstIdx + 1] = (byte)tmpG[k];
                        dstRgb[dstIdx + 2] = (byte)tmpB[k];
                    }
                }
            }

            for (; s < sEnd; s++)
            {
                float r = srcPlanar[s];
                float g = srcPlanar[spatial + s];
                float b = srcPlanar[(long)spatial * 2 + s];

                int ir = (int)((r * 0.5f + 0.5f) * 255.0f);
                int ig = (int)((g * 0.5f + 0.5f) * 255.0f);
                int ib = (int)((b * 0.5f + 0.5f) * 255.0f);

                int dstIdx = s * 3;
                dstRgb[dstIdx] = (byte)(ir < 0 ? 0 : (ir > 255 ? 255 : ir));
                dstRgb[dstIdx + 1] = (byte)(ig < 0 ? 0 : (ig > 255 ? 255 : ig));
                dstRgb[dstIdx + 2] = (byte)(ib < 0 ? 0 : (ib > 255 ? 255 : ib));
            }
        });
    }
}
