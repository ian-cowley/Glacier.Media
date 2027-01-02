namespace Glacier.Media;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Describes a 1D tile interval along a latent or pixel axis together with its exact
/// overlap extents against the preceding and succeeding tiles.
/// </summary>
public readonly record struct TileSlice(int Start, int Length, int OverlapStart, int OverlapEnd)
{
    public int End => Start + Length;
}

/// <summary>
/// Float32 2D <c>C¹</c>-smooth raised-cosine partition-of-unity spatial tile blender for
/// FLUX 2D VAE and Wan 2.1 3D Causal VAE tiled decoding.
/// Blends continuous FP32 planar feature/RGB tiles before 8-bit quantization so overlapping
/// regions satisfy <c>sin²(πu/2) + cos²(πu/2) = 1</c> with zero boundary derivative seams.
/// </summary>
public static class SpatialTileBlender
{
    /// <summary>
    /// Computes overlapping 1D tile intervals covering <c>[0, totalLength)</c> with each tile
    /// bounded by <paramref name="maxTileLength"/> and adjacent overlaps at least <paramref name="minOverlap"/>.
    /// When <paramref name="alignMultiple"/> &gt; 1, tile lengths and interior starts are aligned so
    /// vectorized/MMA GPU kernels never observe odd or unaligned tile dimensions.
    /// </summary>
    public static TileSlice[] ComputeTileSlices(int totalLength, int maxTileLength, int minOverlap, int alignMultiple = 1)
    {
        if (totalLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(totalLength));
        if (maxTileLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxTileLength));
        if (minOverlap < 0)
            throw new ArgumentOutOfRangeException(nameof(minOverlap));
        if (alignMultiple <= 0)
            throw new ArgumentOutOfRangeException(nameof(alignMultiple));

        if (totalLength <= maxTileLength)
            return [new TileSlice(0, totalLength, 0, 0)];

        int clampedOverlap = Math.Min(minOverlap, Math.Max(0, maxTileLength / 2));
        int stepMax = Math.Max(1, maxTileLength - clampedOverlap);
        int numTiles = Math.Max(2, (int)MathF.Ceiling((float)(totalLength - clampedOverlap) / stepMax));

        // Choose the smallest uniform tile length that covers totalLength with >= clampedOverlap,
        // minimizing VRAM/compute and preventing triple-tile overlap when numTiles >= 3.
        int tileLen = Math.Min(
            maxTileLength,
            (int)MathF.Ceiling((float)(totalLength + (numTiles - 1) * clampedOverlap) / numTiles));
        if (alignMultiple > 1 && totalLength >= alignMultiple)
        {
            int maxAligned = (maxTileLength / alignMultiple) * alignMultiple;
            if (maxAligned >= alignMultiple)
            {
                int roundedUp = ((tileLen + alignMultiple - 1) / alignMultiple) * alignMultiple;
                tileLen = Math.Min(maxAligned, roundedUp);
            }
        }
        tileLen = Math.Clamp(tileLen, 1, totalLength);

        int[] starts = new int[numTiles];
        int[] lengths = new int[numTiles];

        double stride = numTiles > 1 ? (double)(totalLength - tileLen) / (numTiles - 1) : 0.0;
        for (int i = 0; i < numTiles; i++)
        {
            int start = (i == numTiles - 1)
                ? totalLength - tileLen
                : (int)Math.Round(i * stride, MidpointRounding.AwayFromZero);
            if (alignMultiple > 1 && i > 0 && i < numTiles - 1 && (totalLength % alignMultiple) == 0)
            {
                start = (int)Math.Round((double)start / alignMultiple, MidpointRounding.AwayFromZero) * alignMultiple;
                start = Math.Clamp(start, 0, Math.Max(0, totalLength - tileLen));
            }
            start = Math.Clamp(start, 0, Math.Max(0, totalLength - 1));
            int len = Math.Min(tileLen, totalLength - start);
            starts[i] = start;
            lengths[i] = len;
        }

        // Enforce strictly pairwise overlap (tile[i-1].End <= tile[i+1].Start) so 1D raised-cosine
        // weights form an exact partition of unity even under extreme overlap ratios.
        for (int i = 1; i + 1 < numTiles; i++)
        {
            int prevEnd = starts[i - 1] + lengths[i - 1];
            if (prevEnd > starts[i + 1])
            {
                lengths[i - 1] = Math.Max(1, starts[i + 1] - starts[i - 1]);
            }
        }

        var slices = new TileSlice[numTiles];
        for (int i = 0; i < numTiles; i++)
        {
            int ovStart = (i > 0) ? Math.Max(0, (starts[i - 1] + lengths[i - 1]) - starts[i]) : 0;
            int ovEnd = (i + 1 < numTiles) ? Math.Max(0, (starts[i] + lengths[i]) - starts[i + 1]) : 0;
            slices[i] = new TileSlice(starts[i], lengths[i], ovStart, ovEnd);
        }

        return slices;
    }

    /// <summary>
    /// Populates a 1D <c>C¹</c> raised-cosine weight profile for a tile of length <paramref name="length"/>
    /// with interior overlap widths <paramref name="overlapStart"/> and <paramref name="overlapEnd"/>.
    /// Adjacent tiles with equal overlap <c>O</c> sum identically to <c>1.0</c> at every overlapping sample.
    /// </summary>
    public static void Compute1DWeights(Span<float> weights, int length, int overlapStart, int overlapEnd)
    {
        if (weights.Length < length)
            throw new ArgumentException($"weights buffer length ({weights.Length}) < tile length ({length}).", nameof(weights));

        int ovS = Math.Clamp(overlapStart, 0, length);
        int ovE = Math.Clamp(overlapEnd, 0, length);

        for (int i = 0; i < length; i++)
        {
            float w = 1.0f;
            if (ovS > 0 && i < ovS)
            {
                // Rising raised-cosine: 0.5 * (1 - cos(pi * (i + 0.5) / ovS))
                float u = (i + 0.5f) / ovS;
                w *= 0.5f * (1.0f - MathF.Cos(MathF.PI * u));
            }
            if (ovE > 0 && i >= length - ovE)
            {
                // Falling raised-cosine: 0.5 * (1 + cos(pi * (k + 0.5) / ovE))
                // Matches rising complement at k = i - (length - ovE) so w_left(k) + w_right(k) == 1.
                int k = i - (length - ovE);
                float u = (k + 0.5f) / ovE;
                w *= 0.5f * (1.0f + MathF.Cos(MathF.PI * u));
            }
            weights[i] = w;
        }
    }

    /// <summary>
    /// Accumulates a continuous planar float32 RGB tile <c>[3, tileH, tileW]</c> (values typically in <c>[-1, 1]</c>)
    /// into full-canvas planar float32 accumulators using exact 2D separable raised-cosine blending weights.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void AccumulatePlanarFloatTile(
        ReadOnlySpan<float> tilePlanarRgb,
        int tileY,
        int tileX,
        int tileH,
        int tileW,
        int overlapTop,
        int overlapBottom,
        int overlapLeft,
        int overlapRight,
        Span<float> canvasPlanarRgbAccum,
        Span<float> canvasWeightAccum,
        int canvasH,
        int canvasW)
    {
        if (tileH <= 0 || tileW <= 0 || canvasH <= 0 || canvasW <= 0)
            throw new ArgumentOutOfRangeException(nameof(tileH), "Tile and canvas dimensions must be positive.");
        if (tileY < 0 || tileX < 0 || tileY > canvasH - tileH || tileX > canvasW - tileW)
            throw new ArgumentOutOfRangeException(nameof(tileY), "Tile exceeds canvas bounds.");
        int tileSpatial = checked(tileH * tileW);
        int canvasSpatial = checked(canvasH * canvasW);
        if (tilePlanarRgb.Length < checked(3 * tileSpatial))
            throw new ArgumentException("tilePlanarRgb buffer too small.", nameof(tilePlanarRgb));
        if (canvasPlanarRgbAccum.Length < checked(3 * canvasSpatial))
            throw new ArgumentException("canvasPlanarRgbAccum buffer too small.", nameof(canvasPlanarRgbAccum));
        if (canvasWeightAccum.Length < canvasSpatial)
            throw new ArgumentException("canvasWeightAccum buffer too small.", nameof(canvasWeightAccum));

        float[] wyArr = new float[tileH];
        float[] wxArr = new float[tileW];
        Compute1DWeights(wyArr, tileH, overlapTop, overlapBottom);
        Compute1DWeights(wxArr, tileW, overlapLeft, overlapRight);

        fixed (float* pTile = tilePlanarRgb)
        fixed (float* pCanvas = canvasPlanarRgbAccum)
        fixed (float* pWAcc = canvasWeightAccum)
        fixed (float* pWx = wxArr)
        {
            float* tR = pTile;
            float* tG = pTile + tileSpatial;
            float* tB = pTile + 2 * tileSpatial;

            float* cR = pCanvas;
            float* cG = pCanvas + canvasSpatial;
            float* cB = pCanvas + 2 * canvasSpatial;

            for (int y = 0; y < tileH; y++)
            {
                float wy = wyArr[y];
                int dstRowOff = (tileY + y) * canvasW + tileX;
                int srcRowOff = y * tileW;

                int x = 0;
                if (Vector512.IsHardwareAccelerated && tileW >= 16)
                {
                    var vWy = Vector512.Create(wy);
                    for (; x <= tileW - 16; x += 16)
                    {
                        var vw = Vector512.Load(pWx + x) * vWy;
                        int s = srcRowOff + x;
                        int d = dstRowOff + x;

                        Vector512.FusedMultiplyAdd(Vector512.Load(tR + s), vw, Vector512.Load(cR + d)).Store(cR + d);
                        Vector512.FusedMultiplyAdd(Vector512.Load(tG + s), vw, Vector512.Load(cG + d)).Store(cG + d);
                        Vector512.FusedMultiplyAdd(Vector512.Load(tB + s), vw, Vector512.Load(cB + d)).Store(cB + d);
                        (Vector512.Load(pWAcc + d) + vw).Store(pWAcc + d);
                    }
                }
                else if (Vector256.IsHardwareAccelerated && tileW >= 8)
                {
                    var vWy = Vector256.Create(wy);
                    for (; x <= tileW - 8; x += 8)
                    {
                        var vw = Vector256.Load(pWx + x) * vWy;
                        int s = srcRowOff + x;
                        int d = dstRowOff + x;

                        Vector256.FusedMultiplyAdd(Vector256.Load(tR + s), vw, Vector256.Load(cR + d)).Store(cR + d);
                        Vector256.FusedMultiplyAdd(Vector256.Load(tG + s), vw, Vector256.Load(cG + d)).Store(cG + d);
                        Vector256.FusedMultiplyAdd(Vector256.Load(tB + s), vw, Vector256.Load(cB + d)).Store(cB + d);
                        (Vector256.Load(pWAcc + d) + vw).Store(pWAcc + d);
                    }
                }

                for (; x < tileW; x++)
                {
                    float w = wy * pWx[x];
                    int s = srcRowOff + x;
                    int d = dstRowOff + x;
                    cR[d] += tR[s] * w;
                    cG[d] += tG[s] * w;
                    cB[d] += tB[s] * w;
                    pWAcc[d] += w;
                }
            }
        }
    }

    /// <summary>
    /// Normalizes a blended planar float32 RGB accumulator (<c>[-1, 1]</c>) and quantizes once into packed 24-bit sRGB bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void FinalizePlanarFloatToRgb24(
        ReadOnlySpan<float> canvasPlanarRgbAccum,
        ReadOnlySpan<float> canvasWeightAccum,
        Span<byte> outputRgb24,
        int canvasH,
        int canvasW)
    {
        if (canvasH <= 0 || canvasW <= 0)
            throw new ArgumentOutOfRangeException(nameof(canvasH), "Canvas dimensions must be positive.");
        int spatial = checked(canvasH * canvasW);
        if (canvasPlanarRgbAccum.Length < checked(3 * spatial))
            throw new ArgumentException("canvasPlanarRgbAccum buffer too small.", nameof(canvasPlanarRgbAccum));
        if (canvasWeightAccum.Length < spatial)
            throw new ArgumentException("canvasWeightAccum buffer too small.", nameof(canvasWeightAccum));
        if (outputRgb24.Length < checked(spatial * 3))
            throw new ArgumentException("outputRgb24 buffer too small.", nameof(outputRgb24));

        fixed (float* pCanvas = canvasPlanarRgbAccum)
        fixed (float* pWAcc = canvasWeightAccum)
        fixed (byte* pOut = outputRgb24)
        {
            float* cR = pCanvas;
            float* cG = pCanvas + spatial;
            float* cB = pCanvas + 2 * spatial;

            for (int i = 0; i < spatial; i++)
            {
                float invW = 1.0f / MathF.Max(pWAcc[i], 1e-6f);
                float r = cR[i] * invW;
                float g = cG[i] * invW;
                float b = cB[i] * invW;

                int ir = (int)((r * 0.5f + 0.5f) * 255.0f + 0.5f);
                int ig = (int)((g * 0.5f + 0.5f) * 255.0f + 0.5f);
                int ib = (int)((b * 0.5f + 0.5f) * 255.0f + 0.5f);

                int dst = i * 3;
                pOut[dst + 0] = (byte)(ir < 0 ? 0 : (ir > 255 ? 255 : ir));
                pOut[dst + 1] = (byte)(ig < 0 ? 0 : (ig > 255 ? 255 : ig));
                pOut[dst + 2] = (byte)(ib < 0 ? 0 : (ib > 255 ? 255 : ib));
            }
        }
    }
}
