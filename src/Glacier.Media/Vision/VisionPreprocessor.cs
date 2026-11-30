namespace Glacier.Media.Vision;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

/// <summary>
/// High-performance SIMD image preprocessor for Vision-Language Models (Qwen 2-VL, SigLIP, CLIP, Llama-Vision).
/// Handles bilinear resampling, SigLIP/ImageNet normalization, and 2D spatial patchification with zero GC allocations.
/// </summary>
public static unsafe class VisionPreprocessor
{
    // Standard SigLIP normalization constants
    public static readonly float[] SigLipMean = [0.5f, 0.5f, 0.5f];
    public static readonly float[] SigLipStd = [0.5f, 0.5f, 0.5f];

    // Standard CLIP / ImageNet normalization constants
    public static readonly float[] ClipMean = [0.48145466f, 0.4578275f, 0.40821073f];
    public static readonly float[] ClipStd = [0.26862954f, 0.26130258f, 0.27577711f];

    /// <summary>
    /// Converts a raw RGB/RGBA image into normalized 14x14 or 16x16 flattened patches [numPatches, patchDim].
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
        bool useSigLipNorm = true)
    {
        if (targetWidth % patchSize != 0 || targetHeight % patchSize != 0)
        {
            throw new ArgumentException($"Target dimensions ({targetWidth}x{targetHeight}) must be divisible by patchSize ({patchSize}).");
        }

        int gridW = targetWidth / patchSize;
        int gridH = targetHeight / patchSize;
        int numPatches = gridW * gridH;
        int patchDim = patchSize * patchSize * 3; // RGB channels
        int requiredSize = numPatches * patchDim;

        if (outPatches.Length < requiredSize)
        {
            throw new ArgumentException($"Output buffer ({outPatches.Length}) too small for {requiredSize} floats.");
        }

        float[] mean = useSigLipNorm ? SigLipMean : ClipMean;
        float[] std = useSigLipNorm ? SigLipStd : ClipStd;
        float invStd0 = 1.0f / std[0], invStd1 = 1.0f / std[1], invStd2 = 1.0f / std[2];
        float s0 = invStd0 / 255.0f, s1 = invStd1 / 255.0f, s2 = invStd2 / 255.0f;
        float b0 = -mean[0] * invStd0, b1 = -mean[1] * invStd1, b2 = -mean[2] * invStd2;

        // Temporary resized normalized image buffer: [targetHeight, targetWidth, 3]
        int resizedLen = targetWidth * targetHeight * 3;
        float* pResized = (float*)NativeMemory.AlignedAlloc((nuint)(resizedLen * sizeof(float)), 64);

        const int StackWidthLimit = 1024;
        int[]? rentedX = targetWidth > StackWidthLimit ? ArrayPool<int>.Shared.Rent(targetWidth * 2) : null;
        float[]? rentedLerp = targetWidth > StackWidthLimit ? ArrayPool<float>.Shared.Rent(targetWidth) : null;
        Span<int> stackX = targetWidth <= StackWidthLimit ? stackalloc int[targetWidth * 2] : Span<int>.Empty;
        Span<float> stackLerp = targetWidth <= StackWidthLimit ? stackalloc float[targetWidth] : Span<float>.Empty;

        try
        {
            float scaleX = (float)srcWidth / targetWidth;
            float scaleY = (float)srcHeight / targetHeight;

            fixed (int* pRentedX = rentedX)
            fixed (float* pRentedLerp = rentedLerp)
            {
                int* pX0 = pRentedX != null ? pRentedX : (int*)Unsafe.AsPointer(ref stackX[0]);
                int* pX1 = pX0 + targetWidth;
                float* pXLerp = pRentedLerp != null ? pRentedLerp : (float*)Unsafe.AsPointer(ref stackLerp[0]);

                for (int tx = 0; tx < targetWidth; tx++)
                {
                    float sx = (tx + 0.5f) * scaleX - 0.5f;
                    int x0 = Math.Clamp((int)MathF.Floor(sx), 0, srcWidth - 1);
                    pX0[tx] = x0;
                    pX1[tx] = Math.Clamp(x0 + 1, 0, srcWidth - 1);
                    pXLerp[tx] = sx - x0;
                }

                // 1. Bilinear resize and normalize into float buffer
                fixed (byte* pSrc = pixelData)
                {
                    if (targetHeight >= 64 && targetWidth * targetHeight >= 16_384)
                    {
                        byte* srcPtr = pSrc;
                        int workers = Math.Min(Environment.ProcessorCount, targetHeight);
                        int chunk = (targetHeight + workers - 1) / workers;
                        int numChunks = (targetHeight + chunk - 1) / chunk;

                        Parallel.For(0, numChunks, c =>
                        {
                            int yStart = c * chunk;
                            int yEnd = Math.Min(yStart + chunk, targetHeight);
                            for (int ty = yStart; ty < yEnd; ty++)
                            {
                                ResampleNormalizeRow(
                                    srcPtr, pResized, ty, srcWidth, srcHeight, channels,
                                    targetWidth, scaleY, pX0, pX1, pXLerp,
                                    s0, s1, s2, b0, b1, b2);
                            }
                        });
                    }
                    else
                    {
                        for (int ty = 0; ty < targetHeight; ty++)
                        {
                            ResampleNormalizeRow(
                                pSrc, pResized, ty, srcWidth, srcHeight, channels,
                                targetWidth, scaleY, pX0, pX1, pXLerp,
                                s0, s1, s2, b0, b1, b2);
                        }
                    }
                }
            }

            // 2. Spatial patchification: arrange into [numPatches, patchSize * patchSize * 3]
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
            if (rentedX != null) ArrayPool<int>.Shared.Return(rentedX);
            if (rentedLerp != null) ArrayPool<float>.Shared.Return(rentedLerp);
            NativeMemory.AlignedFree(pResized);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ResampleNormalizeRow(
        byte* pSrc,
        float* pResized,
        int ty,
        int srcWidth,
        int srcHeight,
        int channels,
        int targetWidth,
        float scaleY,
        int* pX0,
        int* pX1,
        float* pXLerp,
        float s0,
        float s1,
        float s2,
        float b0,
        float b1,
        float b2)
    {
        float sy = (ty + 0.5f) * scaleY - 0.5f;
        int y0 = Math.Clamp((int)MathF.Floor(sy), 0, srcHeight - 1);
        int y1 = Math.Clamp(y0 + 1, 0, srcHeight - 1);
        float yLerp = sy - y0;

        byte* row0 = pSrc + (nint)y0 * srcWidth * channels;
        byte* row1 = pSrc + (nint)y1 * srcWidth * channels;
        float* dstRow = pResized + (nint)ty * targetWidth * 3;

        for (int tx = 0; tx < targetWidth; tx++)
        {
            int x0Off = pX0[tx] * channels;
            int x1Off = pX1[tx] * channels;
            float xLerp = pXLerp[tx];

            byte* p00 = row0 + x0Off;
            byte* p10 = row0 + x1Off;
            byte* p01 = row1 + x0Off;
            byte* p11 = row1 + x1Off;

            float top0 = p00[0] + (p10[0] - p00[0]) * xLerp;
            float bot0 = p01[0] + (p11[0] - p01[0]) * xLerp;
            float v0 = top0 + (bot0 - top0) * yLerp;

            float top1 = p00[1] + (p10[1] - p00[1]) * xLerp;
            float bot1 = p01[1] + (p11[1] - p01[1]) * xLerp;
            float v1 = top1 + (bot1 - top1) * yLerp;

            float top2 = p00[2] + (p10[2] - p00[2]) * xLerp;
            float bot2 = p01[2] + (p11[2] - p01[2]) * xLerp;
            float v2 = top2 + (bot2 - top2) * yLerp;

            dstRow[tx * 3] = v0 * s0 + b0;
            dstRow[tx * 3 + 1] = v1 * s1 + b1;
            dstRow[tx * 3 + 2] = v2 * s2 + b2;
        }
    }
}
