namespace Glacier.Media.Vision;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;

/// <summary>
/// Dynamic aspect-ratio-preserving patch grid layout computed for NaViT / Qwen2.5-VL / SigLIP-2 NaFlex encoders.
/// </summary>
public readonly record struct DynamicVisionGrid(
    int TargetWidth,
    int TargetHeight,
    int GridW,
    int GridH,
    int PatchCount,
    int MergedTokenCount);

/// <summary>
/// High-performance SIMD image preprocessor for Vision-Language Models (Qwen2.5-VL, Qwen3-VL, SigLIP-2 NaFlex, CLIP).
/// Supports dynamic aspect-preserving NaViT grid calculation, antialiased SIMD bicubic/bilinear/Lanczos resampling
/// via <see cref="MediaKernels"/>, SigLIP/CLIP normalization, and pooled 2D spatial patchification.
/// </summary>
public static unsafe class VisionPreprocessor
{
    // Standard SigLIP / SigLIP-2 normalization constants
    public static readonly float[] SigLipMean = [0.5f, 0.5f, 0.5f];
    public static readonly float[] SigLipStd = [0.5f, 0.5f, 0.5f];

    // Standard CLIP / ImageNet normalization constants
    public static readonly float[] ClipMean = [0.48145466f, 0.4578275f, 0.40821073f];
    public static readonly float[] ClipStd = [0.26862954f, 0.26130258f, 0.27577711f];

    /// <summary>
    /// Computes an aspect-ratio-preserving dynamic target resolution rounded to multiples of
    /// <c>patchSize * spatialMergeFactor</c> within a pixel budget <c>[minPixels, maxPixels]</c>
    /// (NaViT / Qwen2.5-VL / SigLIP-2 NaFlex smart-resize).
    /// </summary>
    public static DynamicVisionGrid ComputeDynamicGrid(
        int srcWidth,
        int srcHeight,
        int patchSize = 14,
        int spatialMergeFactor = 2,
        int minPixels = 256 * 28 * 28,
        int maxPixels = 1280 * 28 * 28)
    {
        if (srcWidth <= 0 || srcHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(srcWidth), "Source dimensions must be positive.");
        if (patchSize <= 0 || spatialMergeFactor <= 0)
            throw new ArgumentOutOfRangeException(nameof(patchSize), "Patch size and spatial merge factor must be positive.");
        if (minPixels <= 0 || maxPixels < minPixels)
            throw new ArgumentOutOfRangeException(nameof(maxPixels), "maxPixels must be >= minPixels > 0.");

        int factor = checked(patchSize * spatialMergeFactor);
        int hBar = Math.Max(factor, (int)Math.Round((double)srcHeight / factor) * factor);
        int wBar = Math.Max(factor, (int)Math.Round((double)srcWidth / factor) * factor);

        if ((long)hBar * wBar > maxPixels)
        {
            double beta = Math.Sqrt((double)srcHeight * srcWidth / maxPixels);
            hBar = Math.Max(factor, (int)Math.Floor(srcHeight / beta / factor) * factor);
            wBar = Math.Max(factor, (int)Math.Floor(srcWidth / beta / factor) * factor);

            // Guarantee strict upper bound when rounding hits boundary
            while ((long)hBar * wBar > maxPixels && (hBar > factor || wBar > factor))
            {
                if (wBar >= hBar && wBar > factor) wBar -= factor;
                else if (hBar > factor) hBar -= factor;
                else break;
            }
        }
        else if ((long)hBar * wBar < minPixels)
        {
            double beta = Math.Sqrt((double)minPixels / ((double)srcHeight * srcWidth));
            hBar = Math.Max(factor, (int)Math.Ceiling(srcHeight * beta / factor) * factor);
            wBar = Math.Max(factor, (int)Math.Ceiling(srcWidth * beta / factor) * factor);

            // Prevent overshoot above maxPixels on extreme aspect ratios
            while ((long)hBar * wBar > maxPixels && (hBar > factor || wBar > factor))
            {
                if (wBar >= hBar && wBar > factor) wBar -= factor;
                else if (hBar > factor) hBar -= factor;
                else break;
            }
        }

        int gridW = wBar / patchSize;
        int gridH = hBar / patchSize;
        int patchCount = gridW * gridH;
        int mergedTokens = (gridW / spatialMergeFactor) * (gridH / spatialMergeFactor);

        return new DynamicVisionGrid(wBar, hBar, gridW, gridH, patchCount, mergedTokens);
    }

    /// <summary>
    /// Extracts aspect-preserving dynamic-resolution patches for NaViT / Qwen2.5-VL / SigLIP-2 NaFlex encoders.
    /// </summary>
    public static (float[] Patches, DynamicVisionGrid Grid) ExtractDynamicPatches(
        ReadOnlySpan<byte> pixelData,
        int srcWidth,
        int srcHeight,
        int channels = 3,
        int patchSize = 14,
        int spatialMergeFactor = 2,
        int minPixels = 256 * 28 * 28,
        int maxPixels = 1280 * 28 * 28,
        bool useSigLipNorm = true,
        ResizeKernel kernel = ResizeKernel.Bicubic)
    {
        var grid = ComputeDynamicGrid(srcWidth, srcHeight, patchSize, spatialMergeFactor, minPixels, maxPixels);
        int patchDim = patchSize * patchSize * 3;
        var patches = new float[checked(grid.PatchCount * patchDim)];
        ExtractPatches(pixelData, srcWidth, srcHeight, channels, grid.TargetWidth, grid.TargetHeight, patchSize, patches, useSigLipNorm, kernel);
        return (patches, grid);
    }

    /// <summary>
    /// Converts a raw RGB/RGBA image into normalized flattened patches [numPatches, patchDim]
    /// using SIMD antialiased bicubic resampling.
    /// </summary>
    public static int ExtractPatches(
        ReadOnlySpan<byte> pixelData,
        int srcWidth,
        int srcHeight,
        int channels,
        int targetWidth,
        int targetHeight,
        int patchSize,
        Span<float> outPatches,
        bool useSigLipNorm = true)
        => ExtractPatches(pixelData, srcWidth, srcHeight, channels, targetWidth, targetHeight, patchSize, outPatches, useSigLipNorm, ResizeKernel.Bicubic);

    /// <summary>
    /// Converts a raw RGB/RGBA image into normalized flattened patches [numPatches, patchDim]
    /// with configurable SIMD resampling kernel (<see cref="ResizeKernel"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int ExtractPatches(
        ReadOnlySpan<byte> pixelData,
        int srcWidth,
        int srcHeight,
        int channels,
        int targetWidth,
        int targetHeight,
        int patchSize,
        Span<float> outPatches,
        bool useSigLipNorm,
        ResizeKernel kernel)
    {
        if (targetWidth % patchSize != 0 || targetHeight % patchSize != 0)
        {
            throw new ArgumentException($"Target dimensions ({targetWidth}x{targetHeight}) must be divisible by patchSize ({patchSize}).");
        }

        int gridW = targetWidth / patchSize;
        int gridH = targetHeight / patchSize;
        int numPatches = gridW * gridH;
        int patchDim = patchSize * patchSize * 3;
        int requiredSize = checked(numPatches * patchDim);

        if (outPatches.Length < requiredSize)
        {
            throw new ArgumentException($"Output buffer ({outPatches.Length}) too small for {requiredSize} floats.");
        }

        float[] mean = useSigLipNorm ? SigLipMean : ClipMean;
        float[] std = useSigLipNorm ? SigLipStd : ClipStd;
        float invStd0 = 1.0f / std[0], invStd1 = 1.0f / std[1], invStd2 = 1.0f / std[2];
        float s0 = invStd0 / 255.0f, s1 = invStd1 / 255.0f, s2 = invStd2 / 255.0f;
        float b0 = -mean[0] * invStd0, b1 = -mean[1] * invStd1, b2 = -mean[2] * invStd2;

        int resizedLen = checked(targetWidth * targetHeight * 3);
        float[] rentedResized = ArrayPool<float>.Shared.Rent(resizedLen);

        try
        {
            Span<float> resizedSpan = rentedResized.AsSpan(0, resizedLen);

            // 1. SIMD separable antialiased resample + normalize into float32 HWC buffer
            MediaKernels.ResizeAndNormalizeRgbToFloatHwc(
                pixelData, srcWidth, srcHeight, channels,
                resizedSpan, targetWidth, targetHeight,
                s0, s1, s2, b0, b1, b2,
                kernel);

            // 2. Spatial patchification: arrange into [numPatches, patchSize * patchSize * 3]
            fixed (float* pResized = resizedSpan)
            fixed (float* pDst = outPatches)
            {
                long rowCopyBytes = (long)patchSize * 3 * sizeof(float);
                int patchRowStride = targetWidth * 3;
                int patchIdx = 0;

                for (int gy = 0; gy < gridH; gy++)
                {
                    int baseY = gy * patchSize;
                    for (int gx = 0; gx < gridW; gx++)
                    {
                        float* patchOut = pDst + (nint)patchIdx * patchDim;
                        int baseX = gx * patchSize * 3;

                        for (int py = 0; py < patchSize; py++)
                        {
                            Buffer.MemoryCopy(
                                pResized + (nint)(baseY + py) * patchRowStride + baseX,
                                patchOut + (nint)py * (patchSize * 3),
                                rowCopyBytes,
                                rowCopyBytes);
                        }
                        patchIdx++;
                    }
                }
            }

            return numPatches;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rentedResized);
        }
    }
}
