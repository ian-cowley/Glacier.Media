namespace Glacier.Media.Audio.Kitten;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Quant;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// High-performance pure C# SIMD tensor mathematical operations for StyleTTS 2 / KittenTTS / Kokoro-82M.
/// Delegates large batched projections and im2col convolutions to cache-blocked AVX-512/AVX2 <see cref="QuantKernels.SgemmNT"/>
/// and uses vectorized transcendentals from <see cref="SimdAudioMath"/> with zero-LOH pooled scratch buffers.
/// </summary>
public static unsafe class KittenTensorOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (b.Length < a.Length)
            throw new ArgumentException($"Span b length ({b.Length}) must be at least a length ({a.Length}).", nameof(b));
        int length = a.Length;
        fixed (float* pA = a, pB = b)
        {
            return DotPtr(pA, pB, length);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float DotPtr(float* pA, float* pB, int length)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vSum = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16)
                vSum = Vector512.FusedMultiplyAdd(Vector512.Load(pA + i), Vector512.Load(pB + i), vSum);
            sum += Vector512.Sum(vSum);
            if (i == length) return sum;
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vSum = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8)
                vSum = Vector256.FusedMultiplyAdd(Vector256.Load(pA + i), Vector256.Load(pB + i), vSum);
            sum += Vector256.Sum(vSum);
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vSum = Vector128<float>.Zero;
            for (; i <= length - 4; i += 4)
                vSum = Vector128.FusedMultiplyAdd(Vector128.Load(pA + i), Vector128.Load(pB + i), vSum);
            sum += Vector128.Sum(vSum);
        }
        for (; i < length; i++)
            sum += pA[i] * pB[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sum(ReadOnlySpan<float> a)
    {
        fixed (float* pA = a)
        {
            return SumPtr(pA, a.Length);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Max(ReadOnlySpan<float> a)
    {
        if (a.IsEmpty) return 0f;
        int length = a.Length;
        fixed (float* pA = a)
        {
            float max = pA[0];
            int i = 0;

            if (Vector512.IsHardwareAccelerated && length >= 16)
            {
                var vMax = Vector512.Load(pA);
                i = 16;
                for (; i <= length - 16; i += 16)
                    vMax = Vector512.Max(vMax, Vector512.Load(pA + i));
                for (int lane = 0; lane < 16; lane++)
                    if (vMax[lane] > max) max = vMax[lane];
            }
            if (Vector256.IsHardwareAccelerated && i <= length - 8)
            {
                var vMax = Vector256.Load(pA + i);
                i += 8;
                for (; i <= length - 8; i += 8)
                    vMax = Vector256.Max(vMax, Vector256.Load(pA + i));
                for (int lane = 0; lane < 8; lane++)
                    if (vMax[lane] > max) max = vMax[lane];
            }
            if (Vector128.IsHardwareAccelerated && i <= length - 4)
            {
                var vMax = Vector128.Load(pA + i);
                i += 4;
                for (; i <= length - 4; i += 4)
                    vMax = Vector128.Max(vMax, Vector128.Load(pA + i));
                for (int lane = 0; lane < 4; lane++)
                    if (vMax[lane] > max) max = vMax[lane];
            }
            for (; i < length; i++)
                if (pA[i] > max) max = pA[i];
            return max;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Linear(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int inFeatures,
        int outFeatures)
    {
        if (inFeatures <= 0 || outFeatures <= 0) return;
        if (input.Length < inFeatures)
            throw new ArgumentException("input span too small.", nameof(input));
        if (weight.Length < checked((long)outFeatures * inFeatures))
            throw new ArgumentException("weight span too small.", nameof(weight));
        if (!bias.IsEmpty && bias.Length < outFeatures)
            throw new ArgumentException("bias span too small.", nameof(bias));
        if (output.Length < outFeatures)
            throw new ArgumentException("output span too small.", nameof(output));

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pOut = output)
        fixed (float* pB = bias)
        {
            if ((long)outFeatures * inFeatures >= 524_288 && outFeatures >= 32)
            {
                QuantKernels.SgemmNT(pIn, pW, pOut, 1, outFeatures, inFeatures, bias.IsEmpty ? null : pB, accumulate: false);
                return;
            }

            LinearPtr(pIn, pW, bias.IsEmpty ? null : pB, pOut, inFeatures, outFeatures);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void LinearPtr(
        float* pIn,
        float* pW,
        float* pB,
        float* pOut,
        int inFeatures,
        int outFeatures)
    {
        int o = 0;
        for (; o <= outFeatures - 4; o += 4)
        {
            float* w0 = pW + (nint)o * inFeatures;
            float* w1 = w0 + inFeatures;
            float* w2 = w1 + inFeatures;
            float* w3 = w2 + inFeatures;

            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
            int i = 0;
            if (Vector512.IsHardwareAccelerated && inFeatures >= 16)
            {
                var a0 = Vector512<float>.Zero;
                var a1 = Vector512<float>.Zero;
                var a2 = Vector512<float>.Zero;
                var a3 = Vector512<float>.Zero;
                for (; i <= inFeatures - 16; i += 16)
                {
                    var vx = Vector512.Load(pIn + i);
                    a0 = Vector512.FusedMultiplyAdd(vx, Vector512.Load(w0 + i), a0);
                    a1 = Vector512.FusedMultiplyAdd(vx, Vector512.Load(w1 + i), a1);
                    a2 = Vector512.FusedMultiplyAdd(vx, Vector512.Load(w2 + i), a2);
                    a3 = Vector512.FusedMultiplyAdd(vx, Vector512.Load(w3 + i), a3);
                }
                s0 += Vector512.Sum(a0);
                s1 += Vector512.Sum(a1);
                s2 += Vector512.Sum(a2);
                s3 += Vector512.Sum(a3);
            }
            else if (Vector256.IsHardwareAccelerated && inFeatures >= 8)
            {
                var a0 = Vector256<float>.Zero;
                var a1 = Vector256<float>.Zero;
                var a2 = Vector256<float>.Zero;
                var a3 = Vector256<float>.Zero;
                for (; i <= inFeatures - 8; i += 8)
                {
                    var vx = Vector256.Load(pIn + i);
                    a0 = Vector256.FusedMultiplyAdd(vx, Vector256.Load(w0 + i), a0);
                    a1 = Vector256.FusedMultiplyAdd(vx, Vector256.Load(w1 + i), a1);
                    a2 = Vector256.FusedMultiplyAdd(vx, Vector256.Load(w2 + i), a2);
                    a3 = Vector256.FusedMultiplyAdd(vx, Vector256.Load(w3 + i), a3);
                }
                s0 += Vector256.Sum(a0);
                s1 += Vector256.Sum(a1);
                s2 += Vector256.Sum(a2);
                s3 += Vector256.Sum(a3);
            }
            for (; i < inFeatures; i++)
            {
                float xv = pIn[i];
                s0 += xv * w0[i];
                s1 += xv * w1[i];
                s2 += xv * w2[i];
                s3 += xv * w3[i];
            }

            if (pB != null)
            {
                s0 += pB[o];
                s1 += pB[o + 1];
                s2 += pB[o + 2];
                s3 += pB[o + 3];
            }

            pOut[o] = s0;
            pOut[o + 1] = s1;
            pOut[o + 2] = s2;
            pOut[o + 3] = s3;
        }

        for (; o < outFeatures; o++)
        {
            float sum = pB != null ? pB[o] : 0.0f;
            sum += DotPtr(pIn, pW + (nint)o * inFeatures, inFeatures);
            pOut[o] = sum;
        }
    }

    /// <summary>
    /// Batched linear projection over sequence tokens: <c>input [seqLen, inFeatures] * W^T [outFeatures, inFeatures] + b</c>.
    /// Delegates to cache-blocked AVX-512/AVX2 <see cref="QuantKernels.SgemmNT"/> so weights are streamed once per tile.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BatchLinear(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int seqLen,
        int inFeatures,
        int outFeatures)
    {
        if (seqLen <= 0 || inFeatures <= 0 || outFeatures <= 0) return;
        if (input.Length < checked((long)seqLen * inFeatures))
            throw new ArgumentException("input span too small.", nameof(input));
        if (weight.Length < checked((long)outFeatures * inFeatures))
            throw new ArgumentException("weight span too small.", nameof(weight));
        if (!bias.IsEmpty && bias.Length < outFeatures)
            throw new ArgumentException("bias span too small.", nameof(bias));
        if (output.Length < checked((long)seqLen * outFeatures))
            throw new ArgumentException("output span too small.", nameof(output));

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        {
            float* bPtr = bias.IsEmpty ? null : pB;
            if (seqLen >= 2 && (long)seqLen * inFeatures * outFeatures >= 16_384)
            {
                QuantKernels.SgemmNT(pIn, pW, pOut, seqLen, outFeatures, inFeatures, bPtr, accumulate: false);
                return;
            }

            for (int s = 0; s < seqLen; s++)
            {
                LinearPtr(pIn + (nint)s * inFeatures, pW, bPtr, pOut + (nint)s * outFeatures, inFeatures, outFeatures);
            }
        }
    }

    /// <summary>
    /// Standard 1D Convolution over channels: <c>input [inChannels, length] -> output [outChannels, outLength]</c>.
    /// Weight layout: <c>[outChannels, inChannels, kernelSize]</c>.
    /// Automatically dispatches compute-bound convolutions to pooled im2col + AVX-512/AVX2 <see cref="QuantKernels.SgemmNT"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Conv1D(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int inChannels,
        int outChannels,
        int length,
        int kernelSize,
        int padding = 0,
        int stride = 1,
        int dilation = 1)
    {
        if (inChannels <= 0 || outChannels <= 0 || length <= 0 || kernelSize <= 0 || padding < 0 || stride <= 0 || dilation <= 0)
            throw new ArgumentOutOfRangeException(nameof(kernelSize), "Conv1D dimensions, stride, and dilation must be positive and padding non-negative.");
        int effKernel = checked((kernelSize - 1) * dilation + 1);
        int outLength = (length + 2 * padding - effKernel) / stride + 1;
        if (outLength <= 0) return;
        if (input.Length < checked((long)inChannels * length))
            throw new ArgumentException("input span too small.", nameof(input));
        if (weight.Length < checked((long)outChannels * inChannels * kernelSize))
            throw new ArgumentException("weight span too small.", nameof(weight));
        if (!bias.IsEmpty && bias.Length < outChannels)
            throw new ArgumentException("bias span too small.", nameof(bias));
        if (output.Length < checked((long)outChannels * outLength))
            throw new ArgumentException("output span too small.", nameof(output));
        if (outLength <= 0 || inChannels <= 0 || outChannels <= 0) return;

        int kDim = checked(inChannels * kernelSize);
        long macs = (long)outChannels * outLength * kDim;

        // Dispatch compute-heavy multi-channel convolutions to tiled im2col + SgemmNT (eliminating L1/L2 output-row thrashing)
        if (macs >= 262_144 && outChannels >= 16 && kDim >= 32 && outLength >= 8)
        {
            Conv1DIm2ColGemm(input, weight, bias, output, inChannels, outChannels, length, outLength, kernelSize, padding, stride, dilation);
            return;
        }

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* wPtr = pW;
            float* bPtr = bias.IsEmpty ? null : pB;
            float* outPtr = pOut;

            if (outChannels >= 4 && macs >= 32_768)
            {
                Parallel.For(0, outChannels, oc =>
                {
                    Conv1DChannelDirect(inPtr, wPtr, bPtr, outPtr, oc, inChannels, length, outLength, kernelSize, effKernel, padding, stride, dilation);
                });
            }
            else
            {
                for (int oc = 0; oc < outChannels; oc++)
                {
                    Conv1DChannelDirect(inPtr, wPtr, bPtr, outPtr, oc, inChannels, length, outLength, kernelSize, effKernel, padding, stride, dilation);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv1DIm2ColGemm(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int inChannels,
        int outChannels,
        int length,
        int outLength,
        int kernelSize,
        int padding,
        int stride,
        int dilation)
    {
        int kDim = inChannels * kernelSize;
        // Tile along time dimension to bound im2col scratch memory and stay warm in L2/L3 cache
        int maxTileT = Math.Clamp(262_144 / Math.Max(kDim, 1), 32, 1024);
        int tileT = Math.Min(outLength, maxTileT);

        using var colBuf = AudioScratchPool.Rent(tileT * kDim);
        using var gemmOutBuf = AudioScratchPool.Rent(tileT * outChannels);

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        fixed (float* pCol = colBuf.RawArray)
        fixed (float* pGemmOut = gemmOutBuf.RawArray)
        {
            float* bPtr = bias.IsEmpty ? null : pB;

            for (int t0 = 0; t0 < outLength; t0 += tileT)
            {
                int curT = Math.Min(tileT, outLength - t0);

                // Build im2col matrix A[curT, inChannels * kernelSize]
                if (kernelSize == 1 && stride == 1 && padding == 0)
                {
                    // Pure 1x1 conv: transpose [inChannels, curT] -> [curT, inChannels]
                    TransposeToTimeMajor(pIn, pCol, inChannels, length, t0, curT);
                }
                else
                {
                    FillIm2ColTile(pIn, pCol, inChannels, length, t0, curT, kernelSize, padding, stride, dilation);
                }

                // GEMM: gemmOut[curT, outChannels] = col[curT, kDim] * W^T[outChannels, kDim] + bias
                QuantKernels.SgemmNT(pCol, pW, pGemmOut, curT, outChannels, kDim, bPtr, accumulate: false);

                // Cache-blocked transpose gemmOut[curT, outChannels] -> output[outChannels, t0..t0+curT)
                TransposeFromTimeMajor(pGemmOut, pOut, outChannels, outLength, t0, curT);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposeToTimeMajor(float* pIn, float* pDst, int channels, int totalT, int tStart, int curT)
    {
        const int Block = 16;
        for (int t = 0; t < curT; t += Block)
        {
            int tMax = Math.Min(t + Block, curT);
            for (int c = 0; c < channels; c += Block)
            {
                int cMax = Math.Min(c + Block, channels);
                for (int ti = t; ti < tMax; ti++)
                {
                    float* dstRow = pDst + (nint)ti * channels;
                    int srcT = tStart + ti;
                    for (int ci = c; ci < cMax; ci++)
                        dstRow[ci] = pIn[(nint)ci * totalT + srcT];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposeFromTimeMajor(float* pSrc, float* pOut, int outChannels, int outLength, int tStart, int curT)
    {
        const int Block = 16;
        for (int c = 0; c < outChannels; c += Block)
        {
            int cMax = Math.Min(c + Block, outChannels);
            for (int t = 0; t < curT; t += Block)
            {
                int tMax = Math.Min(t + Block, curT);
                for (int ci = c; ci < cMax; ci++)
                {
                    float* dstRow = pOut + (nint)ci * outLength + tStart;
                    for (int ti = t; ti < tMax; ti++)
                        dstRow[ti] = pSrc[(nint)ti * outChannels + ci];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FillIm2ColTile(
        float* pIn,
        float* pCol,
        int inChannels,
        int length,
        int tStart,
        int curT,
        int kernelSize,
        int padding,
        int stride,
        int dilation)
    {
        int kDim = inChannels * kernelSize;
        int effKernel = (kernelSize - 1) * dilation + 1;

        for (int ti = 0; ti < curT; ti++)
        {
            int inBase = (tStart + ti) * stride - padding;
            float* colRow = pCol + (nint)ti * kDim;

            if (inBase >= 0 && inBase + effKernel <= length)
            {
                // Branch-free interior row gather
                if (dilation == 1)
                {
                    for (int ic = 0; ic < inChannels; ic++)
                    {
                        float* src = pIn + (nint)ic * length + inBase;
                        float* dst = colRow + ic * kernelSize;
                        for (int k = 0; k < kernelSize; k++) dst[k] = src[k];
                    }
                }
                else
                {
                    for (int ic = 0; ic < inChannels; ic++)
                    {
                        float* src = pIn + (nint)ic * length + inBase;
                        float* dst = colRow + ic * kernelSize;
                        for (int k = 0; k < kernelSize; k++) dst[k] = src[k * dilation];
                    }
                }
            }
            else
            {
                for (int ic = 0; ic < inChannels; ic++)
                {
                    float* srcCh = pIn + (nint)ic * length;
                    float* dst = colRow + ic * kernelSize;
                    for (int k = 0; k < kernelSize; k++)
                    {
                        int idx = inBase + k * dilation;
                        dst[k] = (uint)idx < (uint)length ? srcCh[idx] : 0.0f;
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv1DChannelDirect(
        float* inPtr,
        float* wPtr,
        float* bPtr,
        float* outPtr,
        int oc,
        int inChannels,
        int length,
        int outLength,
        int kernelSize,
        int effKernel,
        int padding,
        int stride,
        int dilation)
    {
        float baseBias = bPtr != null ? bPtr[oc] : 0.0f;
        float* pOutOc = outPtr + (nint)oc * outLength;

        if (stride == 1)
        {
            FillConstant(pOutOc, outLength, baseBias);

            int tStart = Math.Clamp(padding, 0, outLength);
            int tEnd = Math.Clamp(length + padding - effKernel + 1, tStart, outLength);

            for (int t = 0; t < tStart; t++)
                AccumulateConv1DScalarAtT(inPtr, wPtr, pOutOc, oc, inChannels, length, kernelSize, padding, stride, dilation, t);

            int interiorLen = tEnd - tStart;
            if (interiorLen > 0)
            {
                for (int ic = 0; ic < inChannels; ic++)
                {
                    int icInOffset = ic * length;
                    int icWOffset = (oc * inChannels + ic) * kernelSize;
                    float* pDstInterior = pOutOc + tStart;

                    for (int k = 0; k < kernelSize; k++)
                    {
                        float w = wPtr[icWOffset + k];
                        if (w == 0.0f) continue;

                        float* pSrcInterior = inPtr + icInOffset + (tStart - padding + k * dilation);
                        AccumulateScaledSimd(pSrcInterior, pDstInterior, w, interiorLen);
                    }
                }
            }

            for (int t = tEnd; t < outLength; t++)
                AccumulateConv1DScalarAtT(inPtr, wPtr, pOutOc, oc, inChannels, length, kernelSize, padding, stride, dilation, t);
        }
        else if (dilation == 1 && kernelSize >= 4)
        {
            int tStart = padding <= 0 ? 0 : Math.Min(outLength, (padding + stride - 1) / stride);
            int maxIn = length + padding - kernelSize;
            int tEnd = maxIn < 0 ? tStart : Math.Clamp(maxIn / stride + 1, tStart, outLength);

            for (int t = 0; t < tStart; t++)
            {
                pOutOc[t] = baseBias;
                AccumulateConv1DScalarAtT(inPtr, wPtr, pOutOc, oc, inChannels, length, kernelSize, padding, stride, dilation, t);
            }

            for (int t = tStart; t < tEnd; t++)
            {
                float sum = baseBias;
                int inStart = t * stride - padding;
                for (int ic = 0; ic < inChannels; ic++)
                {
                    sum += DotPtr(inPtr + (nint)ic * length + inStart, wPtr + (nint)(oc * inChannels + ic) * kernelSize, kernelSize);
                }
                pOutOc[t] = sum;
            }

            for (int t = tEnd; t < outLength; t++)
            {
                pOutOc[t] = baseBias;
                AccumulateConv1DScalarAtT(inPtr, wPtr, pOutOc, oc, inChannels, length, kernelSize, padding, stride, dilation, t);
            }
        }
        else
        {
            for (int t = 0; t < outLength; t++)
            {
                pOutOc[t] = baseBias;
                AccumulateConv1DScalarAtT(inPtr, wPtr, pOutOc, oc, inChannels, length, kernelSize, padding, stride, dilation, t);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FillConstant(float* dst, int length, float value)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var v = Vector512.Create(value);
            for (; i <= length - 32; i += 32)
            {
                v.Store(dst + i);
                v.Store(dst + i + 16);
            }
            for (; i <= length - 16; i += 16)
                v.Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var v = Vector256.Create(value);
            for (; i <= length - 8; i += 8)
                v.Store(dst + i);
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var v = Vector128.Create(value);
            for (; i <= length - 4; i += 4)
                v.Store(dst + i);
        }
        for (; i < length; i++) dst[i] = value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateScaledSimd(float* src, float* dst, float w, int length)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vW = Vector512.Create(w);
            for (; i <= length - 32; i += 32)
            {
                var d0 = Vector512.FusedMultiplyAdd(Vector512.Load(src + i), vW, Vector512.Load(dst + i));
                var d1 = Vector512.FusedMultiplyAdd(Vector512.Load(src + i + 16), vW, Vector512.Load(dst + i + 16));
                d0.Store(dst + i);
                d1.Store(dst + i + 16);
            }
            for (; i <= length - 16; i += 16)
                Vector512.FusedMultiplyAdd(Vector512.Load(src + i), vW, Vector512.Load(dst + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vW = Vector256.Create(w);
            for (; i <= length - 8; i += 8)
                Vector256.FusedMultiplyAdd(Vector256.Load(src + i), vW, Vector256.Load(dst + i)).Store(dst + i);
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vW = Vector128.Create(w);
            for (; i <= length - 4; i += 4)
                Vector128.FusedMultiplyAdd(Vector128.Load(src + i), vW, Vector128.Load(dst + i)).Store(dst + i);
        }
        for (; i < length; i++) dst[i] += src[i] * w;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateConv1DScalarAtT(
        float* inPtr,
        float* wPtr,
        float* pOutOc,
        int oc,
        int inChannels,
        int length,
        int kernelSize,
        int padding,
        int stride,
        int dilation,
        int t)
    {
        float sum = pOutOc[t];
        int inStart = t * stride - padding;

        for (int ic = 0; ic < inChannels; ic++)
        {
            int icInOffset = ic * length;
            int icWOffset = (oc * inChannels + ic) * kernelSize;
            for (int k = 0; k < kernelSize; k++)
            {
                int inIdx = inStart + k * dilation;
                if ((uint)inIdx < (uint)length)
                    sum += inPtr[icInOffset + inIdx] * wPtr[icWOffset + k];
            }
        }
        pOutOc[t] = sum;
    }

    /// <summary>
    /// 1D Transposed Convolution (upsampling): <c>input [inChannels, length] -> output [outChannels, outLength]</c>.
    /// Weight layout: <c>[inChannels, outChannels, kernelSize]</c>.
    /// Uses polyphase GEMM via <see cref="QuantKernels.SgemmNT"/> for large upsampling stages.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ConvTranspose1D(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int inChannels,
        int outChannels,
        int length,
        int kernelSize,
        int stride,
        int padding = 0,
        int outputPadding = 0)
    {
        int outLength = (length - 1) * stride + kernelSize + outputPadding - 2 * padding;
        if (outLength <= 0 || inChannels <= 0 || outChannels <= 0) return;

        long macs = (long)inChannels * outChannels * length * kernelSize;
        if (macs >= 524_288 && inChannels >= 16 && outChannels >= 16 && length >= 16)
        {
            ConvTranspose1DGemm(input, weight, bias, output, inChannels, outChannels, length, outLength, kernelSize, stride, padding);
            return;
        }

        int interiorStart = padding <= 0 ? 0 : Math.Min(length, (padding + stride - 1) / stride);
        int maxTailIn = outLength + padding - kernelSize;
        int interiorEnd = maxTailIn < 0 ? interiorStart : Math.Clamp(maxTailIn / stride + 1, interiorStart, length);

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* wPtr = pW;
            float* bPtr = bias.IsEmpty ? null : pB;
            float* outPtr = pOut;

            Parallel.For(0, outChannels, oc =>
            {
                float bVal = bPtr != null ? bPtr[oc] : 0.0f;
                float* pOutOc = outPtr + (nint)oc * outLength;
                FillConstant(pOutOc, outLength, bVal);

                for (int ic = 0; ic < inChannels; ic++)
                {
                    int icInOffset = ic * length;
                    float* pWRow = wPtr + (nint)(ic * outChannels + oc) * kernelSize;

                    for (int i = 0; i < interiorStart; i++)
                    {
                        float inVal = inPtr[icInOffset + i];
                        if (inVal == 0.0f) continue;
                        int outBase = i * stride - padding;
                        for (int k = 0; k < kernelSize; k++)
                        {
                            int outIdx = outBase + k;
                            if ((uint)outIdx < (uint)outLength) pOutOc[outIdx] += inVal * pWRow[k];
                        }
                    }

                    for (int i = interiorStart; i < interiorEnd; i++)
                    {
                        float inVal = inPtr[icInOffset + i];
                        if (inVal == 0.0f) continue;
                        AccumulateScaledSimd(pWRow, pOutOc + (i * stride - padding), inVal, kernelSize);
                    }

                    for (int i = interiorEnd; i < length; i++)
                    {
                        float inVal = inPtr[icInOffset + i];
                        if (inVal == 0.0f) continue;
                        int outBase = i * stride - padding;
                        for (int k = 0; k < kernelSize; k++)
                        {
                            int outIdx = outBase + k;
                            if ((uint)outIdx < (uint)outLength) pOutOc[outIdx] += inVal * pWRow[k];
                        }
                    }
                }
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ConvTranspose1DGemm(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int inChannels,
        int outChannels,
        int length,
        int outLength,
        int kernelSize,
        int stride,
        int padding)
    {
        int nCols = outChannels * kernelSize;
        int tileT = Math.Min(length, Math.Clamp(524_288 / Math.Max(nCols, 1), 16, 256));

        // Repack W[inChannels, outChannels, kernelSize] -> B[outChannels * kernelSize, inChannels] once per call
        using var wPackedBuf = AudioScratchPool.Rent(nCols * inChannels);
        using var inTileBuf = AudioScratchPool.Rent(tileT * inChannels);
        using var outTileBuf = AudioScratchPool.Rent(tileT * nCols);

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        fixed (float* pWPacked = wPackedBuf.RawArray)
        fixed (float* pInTile = inTileBuf.RawArray)
        fixed (float* pOutTile = outTileBuf.RawArray)
        {
            float* bPtr = bias.IsEmpty ? null : pB;

            // Initialize outputs with channel bias
            for (int oc = 0; oc < outChannels; oc++)
                FillConstant(pOut + (nint)oc * outLength, outLength, bPtr != null ? bPtr[oc] : 0.0f);

            // Repack W[ic, oc, k] -> WPacked[oc * kernelSize + k, ic]
            for (int ic = 0; ic < inChannels; ic++)
            {
                float* srcIc = pW + (nint)ic * nCols;
                for (int n = 0; n < nCols; n++)
                    pWPacked[(nint)n * inChannels + ic] = srcIc[n];
            }

            // Tile along input time dimension
            for (int t0 = 0; t0 < length; t0 += tileT)
            {
                int curT = Math.Min(tileT, length - t0);
                TransposeToTimeMajor(pIn, pInTile, inChannels, length, t0, curT);

                // GEMM: outTile[curT, outChannels * kernelSize] = inTile[curT, inChannels] * WPacked^T
                QuantKernels.SgemmNT(pInTile, pWPacked, pOutTile, curT, nCols, inChannels, bias: null, accumulate: false);

                // Overlap-add into output[outChannels, outLength]
                float* outPtr = pOut;
                float* tilePtr = pOutTile;
                int tBase = t0;
                Parallel.For(0, outChannels, oc =>
                {
                    float* dstOc = outPtr + (nint)oc * outLength;
                    int ocColBase = oc * kernelSize;
                    for (int ti = 0; ti < curT; ti++)
                    {
                        int outPos = (tBase + ti) * stride - padding;
                        float* srcK = tilePtr + (nint)ti * nCols + ocColBase;
                        if (outPos >= 0 && outPos + kernelSize <= outLength)
                        {
                            for (int k = 0; k < kernelSize; k++)
                                dstOc[outPos + k] += srcK[k];
                        }
                        else
                        {
                            for (int k = 0; k < kernelSize; k++)
                            {
                                int idx = outPos + k;
                                if ((uint)idx < (uint)outLength) dstOc[idx] += srcK[k];
                            }
                        }
                    }
                });
            }
        }
    }

    /// <summary>
    /// Layer Normalization over the last dimension (<paramref name="hiddenSize"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LayerNorm(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> gamma,
        ReadOnlySpan<float> beta,
        Span<float> output,
        int count,
        int hiddenSize,
        float eps = 1e-5f)
    {
        if (count <= 0 || hiddenSize <= 0) return;

        bool hasGamma = gamma.Length > 0;
        bool hasBeta = beta.Length > 0;

        fixed (float* pIn = input)
        fixed (float* pG = gamma)
        fixed (float* pB = beta)
        fixed (float* pOut = output)
        {
            if ((long)count * hiddenSize >= 262_144 && count >= 16)
            {
                float* inPtr = pIn, gPtr = hasGamma ? pG : null, bPtr = hasBeta ? pB : null, outPtr = pOut;
                Parallel.For(0, count, c =>
                {
                    LayerNormRow(inPtr + (nint)c * hiddenSize, gPtr, bPtr, outPtr + (nint)c * hiddenSize, hiddenSize, eps);
                });
                return;
            }

            float* gUse = hasGamma ? pG : null;
            float* bUse = hasBeta ? pB : null;
            for (int c = 0; c < count; c++)
                LayerNormRow(pIn + (nint)c * hiddenSize, gUse, bUse, pOut + (nint)c * hiddenSize, hiddenSize, eps);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void LayerNormRow(float* src, float* gamma, float* beta, float* dst, int hiddenSize, float eps)
    {
        float mean = SumPtr(src, hiddenSize) / hiddenSize;
        float varSum = 0.0f;
        int i = 0;

        if (Vector512.IsHardwareAccelerated && hiddenSize >= 16)
        {
            var vMean = Vector512.Create(mean);
            var vVar = Vector512<float>.Zero;
            for (; i <= hiddenSize - 16; i += 16)
            {
                var diff = Vector512.Load(src + i) - vMean;
                vVar = Vector512.FusedMultiplyAdd(diff, diff, vVar);
            }
            varSum += Vector512.Sum(vVar);
        }
        else if (Vector256.IsHardwareAccelerated && hiddenSize >= 8)
        {
            var vMean = Vector256.Create(mean);
            var vVar = Vector256<float>.Zero;
            for (; i <= hiddenSize - 8; i += 8)
            {
                var diff = Vector256.Load(src + i) - vMean;
                vVar = Vector256.FusedMultiplyAdd(diff, diff, vVar);
            }
            varSum += Vector256.Sum(vVar);
        }
        for (; i < hiddenSize; i++)
        {
            float diff = src[i] - mean;
            varSum += diff * diff;
        }

        float invStd = 1.0f / MathF.Sqrt((varSum / hiddenSize) + eps);
        i = 0;

        if (Vector512.IsHardwareAccelerated && hiddenSize >= 16)
        {
            var vMean = Vector512.Create(mean);
            var vInvStd = Vector512.Create(invStd);
            if (gamma != null && beta != null)
            {
                for (; i <= hiddenSize - 16; i += 16)
                {
                    var norm = (Vector512.Load(src + i) - vMean) * vInvStd;
                    Vector512.FusedMultiplyAdd(norm, Vector512.Load(gamma + i), Vector512.Load(beta + i)).Store(dst + i);
                }
            }
            else if (gamma != null)
            {
                for (; i <= hiddenSize - 16; i += 16)
                    ((Vector512.Load(src + i) - vMean) * vInvStd * Vector512.Load(gamma + i)).Store(dst + i);
            }
            else if (beta != null)
            {
                for (; i <= hiddenSize - 16; i += 16)
                    ((Vector512.Load(src + i) - vMean) * vInvStd + Vector512.Load(beta + i)).Store(dst + i);
            }
            else
            {
                for (; i <= hiddenSize - 16; i += 16)
                    ((Vector512.Load(src + i) - vMean) * vInvStd).Store(dst + i);
            }
        }
        else if (Vector256.IsHardwareAccelerated && hiddenSize >= 8)
        {
            var vMean = Vector256.Create(mean);
            var vInvStd = Vector256.Create(invStd);
            for (; i <= hiddenSize - 8; i += 8)
            {
                var norm = (Vector256.Load(src + i) - vMean) * vInvStd;
                var vG = gamma != null ? Vector256.Load(gamma + i) : Vector256<float>.One;
                var vB = beta != null ? Vector256.Load(beta + i) : Vector256<float>.Zero;
                Vector256.FusedMultiplyAdd(norm, vG, vB).Store(dst + i);
            }
        }

        for (; i < hiddenSize; i++)
        {
            float g = gamma != null ? gamma[i] : 1.0f;
            float b = beta != null ? beta[i] : 0.0f;
            dst[i] = ((src[i] - mean) * invStd) * g + b;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SumPtr(float* pA, int length)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vSum = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16) vSum += Vector512.Load(pA + i);
            sum += Vector512.Sum(vSum);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vSum = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8) vSum += Vector256.Load(pA + i);
            sum += Vector256.Sum(vSum);
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vSum = Vector128<float>.Zero;
            for (; i <= length - 4; i += 4) vSum += Vector128.Load(pA + i);
            sum += Vector128.Sum(vSum);
        }
        for (; i < length; i++) sum += pA[i];
        return sum;
    }

    /// <summary>
    /// Instance Normalization over time dimension for channels <c>[channels, time]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void InstanceNorm(
        ReadOnlySpan<float> input,
        Span<float> output,
        int channels,
        int time,
        float eps = 1e-5f)
    {
        if (time <= 0 || channels <= 0) return;

        fixed (float* pIn = input)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* outPtr = pOut;

            if (channels >= 4 && (long)channels * time >= 16_384)
            {
                Parallel.For(0, channels, c =>
                {
                    InstanceNormAffineChannel(inPtr + (nint)c * time, outPtr + (nint)c * time, time, eps, gamma: 1.0f, beta: 0.0f);
                });
            }
            else
            {
                for (int c = 0; c < channels; c++)
                    InstanceNormAffineChannel(inPtr + (nint)c * time, outPtr + (nint)c * time, time, eps, gamma: 1.0f, beta: 0.0f);
            }
        }
    }

    /// <summary>
    /// Fused Adaptive Instance Normalization (AdaIN) with optional InstanceNorm affine parameters:
    /// <c>out = ((InstanceNorm(x) * normW + normB) * (styleGamma + 1) + styleBeta)</c> in ONE single SIMD pass!
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AdaINWithAffine(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> styleProjection,
        ReadOnlySpan<float> normWeight,
        ReadOnlySpan<float> normBias,
        Span<float> output,
        int channels,
        int time,
        float eps = 1e-5f)
    {
        if (time <= 0 || channels <= 0) return;

        bool hasAffine = normWeight.Length >= channels && normBias.Length >= channels;
        fixed (float* pIn = input)
        fixed (float* pProj = styleProjection)
        fixed (float* pNw = normWeight)
        fixed (float* pNb = normBias)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* projPtr = pProj;
            float* nwPtr = hasAffine ? pNw : null;
            float* nbPtr = hasAffine ? pNb : null;
            float* outPtr = pOut;

            if (channels >= 4 && (long)channels * time >= 16_384)
            {
                Parallel.For(0, channels, c =>
                {
                    float g = projPtr[c] + 1.0f;
                    float b = projPtr[channels + c];
                    float effGamma = nwPtr != null ? nwPtr[c] * g : g;
                    float effBeta = nbPtr != null ? nbPtr[c] * g + b : b;
                    InstanceNormAffineChannel(inPtr + (nint)c * time, outPtr + (nint)c * time, time, eps, effGamma, effBeta);
                });
            }
            else
            {
                for (int c = 0; c < channels; c++)
                {
                    float g = projPtr[c] + 1.0f;
                    float b = projPtr[channels + c];
                    float effGamma = nwPtr != null ? nwPtr[c] * g : g;
                    float effBeta = nbPtr != null ? nbPtr[c] * g + b : b;
                    InstanceNormAffineChannel(inPtr + (nint)c * time, outPtr + (nint)c * time, time, eps, effGamma, effBeta);
                }
            }
        }
    }

    /// <summary>
    /// Adaptive Instance Normalization (AdaIN):
    /// <c>out = InstanceNorm(x) * (gamma + 1.0) + beta</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AdaIN(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> styleProjection,
        Span<float> output,
        int channels,
        int time)
        => AdaINWithAffine(input, styleProjection, ReadOnlySpan<float>.Empty, ReadOnlySpan<float>.Empty, output, channels, time);

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void InstanceNormAffineChannel(float* inSlice, float* outSlice, int time, float eps, float gamma, float beta)
    {
        float mean = SumPtr(inSlice, time) / time;

        float varSum = 0.0f;
        int t = 0;
        if (Vector512.IsHardwareAccelerated && time >= 16)
        {
            var vMean = Vector512.Create(mean);
            var vVar = Vector512<float>.Zero;
            for (; t <= time - 16; t += 16)
            {
                var diff = Vector512.Load(inSlice + t) - vMean;
                vVar = Vector512.FusedMultiplyAdd(diff, diff, vVar);
            }
            varSum += Vector512.Sum(vVar);
        }
        else if (Vector256.IsHardwareAccelerated && time >= 8)
        {
            var vMean = Vector256.Create(mean);
            var vVar = Vector256<float>.Zero;
            for (; t <= time - 8; t += 8)
            {
                var diff = Vector256.Load(inSlice + t) - vMean;
                vVar = Vector256.FusedMultiplyAdd(diff, diff, vVar);
            }
            varSum += Vector256.Sum(vVar);
        }
        for (; t < time; t++)
        {
            float diff = inSlice[t] - mean;
            varSum += diff * diff;
        }

        float invStd = 1.0f / MathF.Sqrt((varSum / time) + eps);
        float scale = invStd * gamma;
        float shift = beta - mean * scale;

        t = 0;
        if (Vector512.IsHardwareAccelerated && time >= 16)
        {
            var vScale = Vector512.Create(scale);
            var vShift = Vector512.Create(shift);
            for (; t <= time - 16; t += 16)
                Vector512.FusedMultiplyAdd(Vector512.Load(inSlice + t), vScale, vShift).Store(outSlice + t);
        }
        else if (Vector256.IsHardwareAccelerated && time >= 8)
        {
            var vScale = Vector256.Create(scale);
            var vShift = Vector256.Create(shift);
            for (; t <= time - 8; t += 8)
                Vector256.FusedMultiplyAdd(Vector256.Load(inSlice + t), vScale, vShift).Store(outSlice + t);
        }
        for (; t < time; t++)
            outSlice[t] = (inSlice[t] - mean) * scale + beta;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static void LeakyRelu(Span<float> span, float alpha = 0.2f)
    {
        int length = span.Length;
        int i = 0;
        fixed (float* p = span)
        {
            if (Vector512.IsHardwareAccelerated && length >= 16)
            {
                var zero = Vector512<float>.Zero;
                var vAlpha = Vector512.Create(alpha);
                for (; i <= length - 16; i += 16)
                {
                    var v = Vector512.Load(p + i);
                    Vector512.ConditionalSelect(Vector512.LessThan(v, zero), v * vAlpha, v).Store(p + i);
                }
            }
            else if (Vector256.IsHardwareAccelerated && length >= 8)
            {
                var zero = Vector256<float>.Zero;
                var vAlpha = Vector256.Create(alpha);
                for (; i <= length - 8; i += 8)
                {
                    var v = Vector256.Load(p + i);
                    Vector256.ConditionalSelect(Vector256.LessThan(v, zero), v * vAlpha, v).Store(p + i);
                }
            }
            for (; i < length; i++)
            {
                float v = p[i];
                if (v < 0.0f) p[i] = v * alpha;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Gelu(float x)
        => 0.5f * x * (1.0f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x)));

    public static void GeluInPlace(Span<float> span) => SimdAudioMath.GeluInPlace(span);

    public static void Softmax(Span<float> span) => SimdAudioMath.SoftmaxInPlace(span);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));
}
