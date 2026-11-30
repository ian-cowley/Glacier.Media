namespace Glacier.Media.Audio.Kitten;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

/// <summary>
/// High-performance pure C# SIMD tensor mathematical operations for StyleTTS 2 / KittenTTS.
/// Fully hardware-accelerated via .NET 10 hardware intrinsics (AVX-512 / AVX2 / NEON).
/// </summary>
public static unsafe class KittenTensorOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int length = a.Length;
        int i = 0;
        float sum = 0f;
        fixed (float* pA = a, pB = b)
        {
            if (Vector512.IsHardwareAccelerated && length >= 16)
            {
                var vSum = Vector512<float>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    vSum = Vector512.FusedMultiplyAdd(Vector512.Load(pA + i), Vector512.Load(pB + i), vSum);
                }
                sum += Vector512.Sum(vSum);
            }
            if (i < length)
            {
                if (Vector256.IsHardwareAccelerated && i <= length - 8)
                {
                    var vSum = Vector256<float>.Zero;
                    for (; i <= length - 8; i += 8)
                    {
                        vSum = Vector256.FusedMultiplyAdd(Vector256.Load(pA + i), Vector256.Load(pB + i), vSum);
                    }
                    sum += Vector256.Sum(vSum);
                }
                if (Vector128.IsHardwareAccelerated && i <= length - 4)
                {
                    var vSum = Vector128<float>.Zero;
                    for (; i <= length - 4; i += 4)
                    {
                        vSum = Vector128.FusedMultiplyAdd(Vector128.Load(pA + i), Vector128.Load(pB + i), vSum);
                    }
                    sum += Vector128.Sum(vSum);
                }
                for (; i < length; i++)
                {
                    sum += pA[i] * pB[i];
                }
            }
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotPtr(float* pA, float* pB, int length)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vSum = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16)
            {
                vSum = Vector512.FusedMultiplyAdd(Vector512.Load(pA + i), Vector512.Load(pB + i), vSum);
            }
            sum += Vector512.Sum(vSum);
            if (i == length) return sum;
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vSum = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8)
            {
                vSum = Vector256.FusedMultiplyAdd(Vector256.Load(pA + i), Vector256.Load(pB + i), vSum);
            }
            sum += Vector256.Sum(vSum);
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vSum = Vector128<float>.Zero;
            for (; i <= length - 4; i += 4)
            {
                vSum = Vector128.FusedMultiplyAdd(Vector128.Load(pA + i), Vector128.Load(pB + i), vSum);
            }
            sum += Vector128.Sum(vSum);
        }
        for (; i < length; i++)
        {
            sum += pA[i] * pB[i];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sum(ReadOnlySpan<float> a)
    {
        int length = a.Length;
        int i = 0;
        float sum = 0f;
        fixed (float* pA = a)
        {
            if (Vector512.IsHardwareAccelerated && length >= 16)
            {
                var vSum = Vector512<float>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    vSum += Vector512.Load(pA + i);
                }
                sum += Vector512.Sum(vSum);
            }
            if (Vector256.IsHardwareAccelerated && i <= length - 8)
            {
                var vSum = Vector256<float>.Zero;
                for (; i <= length - 8; i += 8)
                {
                    vSum += Vector256.Load(pA + i);
                }
                sum += Vector256.Sum(vSum);
            }
            if (Vector128.IsHardwareAccelerated && i <= length - 4)
            {
                var vSum = Vector128<float>.Zero;
                for (; i <= length - 4; i += 4)
                {
                    vSum += Vector128.Load(pA + i);
                }
                sum += Vector128.Sum(vSum);
            }
            for (; i < length; i++)
            {
                sum += pA[i];
            }
        }
        return sum;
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
                {
                    vMax = Vector512.Max(vMax, Vector512.Load(pA + i));
                }
                for (int lane = 0; lane < 16; lane++)
                {
                    float val = vMax[lane];
                    if (val > max) max = val;
                }
            }

            if (Vector256.IsHardwareAccelerated && i <= length - 8)
            {
                var vMax = Vector256.Load(pA + i);
                i += 8;
                for (; i <= length - 8; i += 8)
                {
                    vMax = Vector256.Max(vMax, Vector256.Load(pA + i));
                }
                for (int lane = 0; lane < 8; lane++)
                {
                    float val = vMax[lane];
                    if (val > max) max = val;
                }
            }

            if (Vector128.IsHardwareAccelerated && i <= length - 4)
            {
                var vMax = Vector128.Load(pA + i);
                i += 4;
                for (; i <= length - 4; i += 4)
                {
                    vMax = Vector128.Max(vMax, Vector128.Load(pA + i));
                }
                for (int lane = 0; lane < 4; lane++)
                {
                    float val = vMax[lane];
                    if (val > max) max = val;
                }
            }

            for (; i < length; i++)
            {
                float val = pA[i];
                if (val > max) max = val;
            }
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
        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pOut = output)
        fixed (float* pB = bias)
        {
            if ((long)outFeatures * inFeatures >= 524_288 && outFeatures >= 32)
            {
                float* inPtr = pIn;
                float* wPtr = pW;
                float* bPtr = pB;
                float* outPtr = pOut;
                int chunks = Math.Min(Environment.ProcessorCount, outFeatures / 16);
                int rowsPerChunk = ((outFeatures + chunks - 1) / chunks + 3) & ~3;
                int numChunks = (outFeatures + rowsPerChunk - 1) / rowsPerChunk;

                Parallel.For(0, numChunks, c =>
                {
                    int oStart = c * rowsPerChunk;
                    int oCount = Math.Min(rowsPerChunk, outFeatures - oStart);
                    if (oCount > 0)
                    {
                        LinearPtr(
                            inPtr,
                            wPtr + (nint)oStart * inFeatures,
                            bPtr != null ? bPtr + oStart : null,
                            outPtr + oStart,
                            inFeatures,
                            oCount);
                    }
                });
                return;
            }

            LinearPtr(pIn, pW, pB, pOut, inFeatures, outFeatures);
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
    /// Batched linear projection over sequence tokens: input [seqLen, inFeatures] * W^T [inFeatures, outFeatures] + b.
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
        if (seqLen <= 0 || outFeatures <= 0) return;

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        {
            if (seqLen >= 4 && (long)seqLen * inFeatures * outFeatures >= 65_536)
            {
                float* inPtr = pIn;
                float* wPtr = pW;
                float* bPtr = pB;
                float* outPtr = pOut;

                int workers = Math.Min(Environment.ProcessorCount, seqLen);
                int chunk = (seqLen + workers - 1) / workers;
                int numChunks = (seqLen + chunk - 1) / chunk;

                Parallel.For(0, numChunks, c =>
                {
                    int sStart = c * chunk;
                    int sEnd = Math.Min(sStart + chunk, seqLen);
                    for (int s = sStart; s < sEnd; s++)
                    {
                        LinearPtr(inPtr + (nint)s * inFeatures, wPtr, bPtr, outPtr + (nint)s * outFeatures, inFeatures, outFeatures);
                    }
                });
                return;
            }

            for (int s = 0; s < seqLen; s++)
            {
                LinearPtr(pIn + (nint)s * inFeatures, pW, pB, pOut + (nint)s * outFeatures, inFeatures, outFeatures);
            }
        }
    }

    /// <summary>
    /// Standard 1D Convolution over channels: input [channels, length] -> output [outChannels, outLength].
    /// Weight layout: [outChannels, inChannels, kernelSize].
    /// </summary>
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
        int effKernel = (kernelSize - 1) * dilation + 1;
        int outLength = (length + 2 * padding - effKernel) / stride + 1;
        if (outLength <= 0) return;

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* wPtr = pW;
            float* bPtr = pB;
            float* outPtr = pOut;

            Parallel.For(0, outChannels, oc =>
            {
                float baseBias = bPtr != null ? bPtr[oc] : 0.0f;
                int ocOffset = oc * outLength;
                float* pOutOc = outPtr + ocOffset;

                if (stride == 1)
                {
                    FillConstant(pOutOc, outLength, baseBias);

                    int tStart = Math.Clamp(padding, 0, outLength);
                    int tEnd = Math.Clamp(length + padding - effKernel + 1, tStart, outLength);

                    for (int t = 0; t < tStart; t++)
                    {
                        AccumulateConv1DScalarAtT(inPtr, wPtr, pOutOc, oc, inChannels, length, kernelSize, padding, stride, dilation, t);
                    }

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
                    {
                        AccumulateConv1DScalarAtT(inPtr, wPtr, pOutOc, oc, inChannels, length, kernelSize, padding, stride, dilation, t);
                    }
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
                            var inSpan = new ReadOnlySpan<float>(inPtr + ic * length + inStart, kernelSize);
                            var wSpan = new ReadOnlySpan<float>(wPtr + (oc * inChannels + ic) * kernelSize, kernelSize);
                            sum += Dot(inSpan, wSpan);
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
            });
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
        for (; i < length; i++)
        {
            dst[i] = value;
        }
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
            {
                var vDst = Vector512.Load(dst + i);
                vDst = Vector512.FusedMultiplyAdd(Vector512.Load(src + i), vW, vDst);
                vDst.Store(dst + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vW = Vector256.Create(w);
            for (; i <= length - 8; i += 8)
            {
                var vDst = Vector256.Load(dst + i);
                vDst = Vector256.FusedMultiplyAdd(Vector256.Load(src + i), vW, vDst);
                vDst.Store(dst + i);
            }
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vW = Vector128.Create(w);
            for (; i <= length - 4; i += 4)
            {
                var vDst = Vector128.Load(dst + i);
                vDst = Vector128.FusedMultiplyAdd(Vector128.Load(src + i), vW, vDst);
                vDst.Store(dst + i);
            }
        }
        for (; i < length; i++)
        {
            dst[i] += src[i] * w;
        }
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
                {
                    sum += inPtr[icInOffset + inIdx] * wPtr[icWOffset + k];
                }
            }
        }

        pOutOc[t] = sum;
    }

    /// <summary>
    /// 1D Transposed Convolution (upsampling): input [inChannels, length] -> output [outChannels, outLength].
    /// Weight layout: [inChannels, outChannels, kernelSize].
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
        if (outLength <= 0) return;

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
            float* bPtr = pB;
            float* outPtr = pOut;

            Parallel.For(0, outChannels, oc =>
            {
                float bVal = bPtr != null ? bPtr[oc] : 0.0f;
                int ocOutOffset = oc * outLength;
                float* pOutOc = outPtr + ocOutOffset;
                FillConstant(pOutOc, outLength, bVal);

                for (int ic = 0; ic < inChannels; ic++)
                {
                    int icInOffset = ic * length;
                    int wOffset = (ic * outChannels + oc) * kernelSize;
                    float* pWRow = wPtr + wOffset;

                    for (int i = 0; i < interiorStart; i++)
                    {
                        float inVal = inPtr[icInOffset + i];
                        if (inVal == 0.0f) continue;
                        int outBase = i * stride - padding;
                        for (int k = 0; k < kernelSize; k++)
                        {
                            int outIdx = outBase + k;
                            if ((uint)outIdx < (uint)outLength)
                            {
                                pOutOc[outIdx] += inVal * pWRow[k];
                            }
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
                            if ((uint)outIdx < (uint)outLength)
                            {
                                pOutOc[outIdx] += inVal * pWRow[k];
                            }
                        }
                    }
                }
            });
        }
    }

    /// <summary>
    /// Layer Normalization over the last dimension (hiddenSize).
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
            {
                LayerNormRow(pIn + (nint)c * hiddenSize, gUse, bUse, pOut + (nint)c * hiddenSize, hiddenSize, eps);
            }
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
                {
                    var norm = (Vector512.Load(src + i) - vMean) * vInvStd;
                    (norm * Vector512.Load(gamma + i)).Store(dst + i);
                }
            }
            else if (beta != null)
            {
                for (; i <= hiddenSize - 16; i += 16)
                {
                    var norm = (Vector512.Load(src + i) - vMean) * vInvStd;
                    (norm + Vector512.Load(beta + i)).Store(dst + i);
                }
            }
            else
            {
                for (; i <= hiddenSize - 16; i += 16)
                {
                    ((Vector512.Load(src + i) - vMean) * vInvStd).Store(dst + i);
                }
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
    /// Instance Normalization over time dimension for channels [channels, time].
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
                {
                    InstanceNormAffineChannel(inPtr + (nint)c * time, outPtr + (nint)c * time, time, eps, gamma: 1.0f, beta: 0.0f);
                }
            }
        }
    }

    /// <summary>
    /// Adaptive Instance Normalization (AdaIN):
    /// normed = InstanceNorm(x)
    /// out = normed * (gamma + 1.0) + beta
    /// where gamma, beta come from style projection [2 * channels].
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AdaIN(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> styleProjection,
        Span<float> output,
        int channels,
        int time)
    {
        if (time <= 0 || channels <= 0) return;

        fixed (float* pIn = input)
        fixed (float* pProj = styleProjection)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* projPtr = pProj;
            float* outPtr = pOut;

            if (channels >= 4 && (long)channels * time >= 16_384)
            {
                Parallel.For(0, channels, c =>
                {
                    InstanceNormAffineChannel(
                        inPtr + (nint)c * time,
                        outPtr + (nint)c * time,
                        time,
                        1e-5f,
                        gamma: projPtr[c] + 1.0f,
                        beta: projPtr[channels + c]);
                });
            }
            else
            {
                for (int c = 0; c < channels; c++)
                {
                    InstanceNormAffineChannel(
                        inPtr + (nint)c * time,
                        outPtr + (nint)c * time,
                        time,
                        1e-5f,
                        gamma: projPtr[c] + 1.0f,
                        beta: projPtr[channels + c]);
                }
            }
        }
    }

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
            {
                Vector512.FusedMultiplyAdd(Vector512.Load(inSlice + t), vScale, vShift).Store(outSlice + t);
            }
        }
        else if (Vector256.IsHardwareAccelerated && time >= 8)
        {
            var vScale = Vector256.Create(scale);
            var vShift = Vector256.Create(shift);
            for (; t <= time - 8; t += 8)
            {
                Vector256.FusedMultiplyAdd(Vector256.Load(inSlice + t), vScale, vShift).Store(outSlice + t);
            }
        }
        for (; t < time; t++)
        {
            outSlice[t] = (inSlice[t] - mean) * scale + beta;
        }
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
    {
        return 0.5f * x * (1.0f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    }

    public static void GeluInPlace(Span<float> span)
    {
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = Gelu(span[i]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Softmax(Span<float> span)
    {
        if (span.IsEmpty) return;
        float max = Max(span);
        float sum = 0.0f;
        int length = span.Length;
        fixed (float* p = span)
        {
            for (int i = 0; i < length; i++)
            {
                float exp = MathF.Exp(p[i] - max);
                p[i] = exp;
                sum += exp;
            }
            float invSum = 1.0f / MathF.Max(sum, 1e-9f);
            int j = 0;
            if (Vector512.IsHardwareAccelerated && length >= 16)
            {
                var vInv = Vector512.Create(invSum);
                for (; j <= length - 16; j += 16)
                {
                    (Vector512.Load(p + j) * vInv).Store(p + j);
                }
            }
            else if (Vector256.IsHardwareAccelerated && length >= 8)
            {
                var vInv = Vector256.Create(invSum);
                for (; j <= length - 8; j += 8)
                {
                    (Vector256.Load(p + j) * vInv).Store(p + j);
                }
            }
            for (; j < length; j++)
            {
                p[j] *= invSum;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x)
    {
        return 1.0f / (1.0f + MathF.Exp(-x));
    }
}
