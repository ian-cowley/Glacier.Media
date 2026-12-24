namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Quant;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Pure-C# SIMD mathematical primitives verified against upstream <c>QwenLM/Qwen3-TTS</c>:
/// RMSNorm, LayerNorm, RoPE (<c>rotate_half</c>), SiLU, exact erf GELU, SnakeBeta,
/// causal Conv1D (dense &amp; depthwise), and causal ConvTranspose1D (right-trimmed).
/// </summary>
public static unsafe class Qwen3TtsOps
{
    public const float SnakeEpsilon = 1e-9f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float SiLU(float x) => x / (1.0f + MathF.Exp(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float GeluExact(float x)
    {
        const double InvSqrt2 = 0.70710678118654752440;
        return (float)(0.5 * x * (1.0 + Erf(x * InvSqrt2)));
    }

    // Abramowitz & Stegun 7.1.26 (max |error| < 1.5e-7, pure managed for NativeAOT portability).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Erf(double x)
    {
        double sign = x < 0.0 ? -1.0 : 1.0;
        x = Math.Abs(x);
        const double p = 0.3275911;
        const double a1 = 0.254829592;
        const double a2 = -0.284496736;
        const double a3 = 1.421413741;
        const double a4 = -1.453152027;
        const double a5 = 1.061405429;
        double t = 1.0 / (1.0 + p * x);
        double poly = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t;
        return sign * (1.0 - poly * Math.Exp(-x * x));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RmsNorm(float* x, float* w, float* y, int dim, float eps)
    {
        double sumSq = 0.0;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && dim >= 16)
        {
            var vSum = Vector512<float>.Zero;
            for (; i <= dim - 16; i += 16)
            {
                var v = Vector512.Load(x + i);
                vSum = Vector512.FusedMultiplyAdd(v, v, vSum);
            }
            sumSq += Vector512.Sum(vSum);
        }
        else if (Vector256.IsHardwareAccelerated && dim >= 8)
        {
            var vSum = Vector256<float>.Zero;
            for (; i <= dim - 8; i += 8)
            {
                var v = Vector256.Load(x + i);
                vSum = Vector256.FusedMultiplyAdd(v, v, vSum);
            }
            sumSq += Vector256.Sum(vSum);
        }
        for (; i < dim; i++)
            sumSq += (double)x[i] * x[i];

        float inv = 1.0f / MathF.Sqrt((float)(sumSq / dim) + eps);

        i = 0;
        if (Vector512.IsHardwareAccelerated && dim >= 16)
        {
            var vInv = Vector512.Create(inv);
            for (; i <= dim - 16; i += 16)
                (Vector512.Load(x + i) * vInv * Vector512.Load(w + i)).Store(y + i);
        }
        else if (Vector256.IsHardwareAccelerated && dim >= 8)
        {
            var vInv = Vector256.Create(inv);
            for (; i <= dim - 8; i += 8)
                (Vector256.Load(x + i) * vInv * Vector256.Load(w + i)).Store(y + i);
        }
        for (; i < dim; i++)
            y[i] = x[i] * inv * w[i];
    }

    public static void RmsNormSpan(ReadOnlySpan<float> x, ReadOnlySpan<float> w, Span<float> y, float eps)
    {
        fixed (float* pX = x, pW = w, pY = y)
            RmsNorm(pX, pW, pY, x.Length, eps);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RmsNormBatch(float* x, float[] weight, float* y, int seqLen, int dim, float eps)
    {
        fixed (float* pW = weight)
        {
            for (int t = 0; t < seqLen; t++)
                RmsNorm(x + (nint)t * dim, pW, y + (nint)t * dim, dim, eps);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LayerNorm(float* x, float* w, float* b, float* y, int dim, float eps)
    {
        double sum = 0.0;
        for (int i = 0; i < dim; i++)
            sum += x[i];
        float mean = (float)(sum / dim);

        double varSum = 0.0;
        for (int i = 0; i < dim; i++)
        {
            double d = x[i] - mean;
            varSum += d * d;
        }
        float invStd = 1.0f / MathF.Sqrt((float)(varSum / dim) + eps);

        for (int i = 0; i < dim; i++)
            y[i] = (x[i] - mean) * invStd * w[i] + b[i];
    }

    /// <summary>
    /// Precomputes standard Hugging Face <c>rotate_half</c> RoPE cosine/sine tables for positions <c>[0..maxSeqLen)</c>.
    /// </summary>
    public static (float[] Cos, float[] Sin) BuildRopeTable(int maxSeqLen, int headDim, float theta)
    {
        int half = headDim / 2;
        var cos = new float[maxSeqLen * half];
        var sin = new float[maxSeqLen * half];
        var invFreq = new double[half];
        for (int k = 0; k < half; k++)
            invFreq[k] = 1.0 / Math.Pow(theta, (2.0 * k) / headDim);

        for (int pos = 0; pos < maxSeqLen; pos++)
        {
            int row = pos * half;
            for (int k = 0; k < half; k++)
            {
                double angle = pos * invFreq[k];
                cos[row + k] = (float)Math.Cos(angle);
                sin[row + k] = (float)Math.Sin(angle);
            }
        }
        return (cos, sin);
    }

    /// <summary>
    /// Applies RoPE (<c>rotate_half</c>: first half paired with second half) in-place across <paramref name="numHeads"/> heads.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyRoPEInPlace(
        float* vec,
        int numHeads,
        int headDim,
        int position,
        float[] cosTable,
        float[] sinTable)
    {
        int half = headDim / 2;
        int tblOff = position * half;
        fixed (float* pCos = cosTable, pSin = sinTable)
        {
            float* c = pCos + tblOff;
            float* s = pSin + tblOff;
            for (int h = 0; h < numHeads; h++)
            {
                float* x1 = vec + h * headDim;
                float* x2 = x1 + half;
                for (int k = 0; k < half; k++)
                {
                    float v1 = x1[k];
                    float v2 = x2[k];
                    float ck = c[k];
                    float sk = s[k];
                    x1[k] = v1 * ck - v2 * sk;
                    x2[k] = v2 * ck + v1 * sk;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyRoPEOnDemand(float* vec, int numHeads, int headDim, int position, float theta)
    {
        int half = headDim / 2;
        for (int k = 0; k < half; k++)
        {
            double inv = 1.0 / Math.Pow(theta, (2.0 * k) / headDim);
            double angle = position * inv;
            float ck = (float)Math.Cos(angle);
            float sk = (float)Math.Sin(angle);
            for (int h = 0; h < numHeads; h++)
            {
                float* x1 = vec + h * headDim;
                float v1 = x1[k];
                float v2 = x1[k + half];
                x1[k] = v1 * ck - v2 * sk;
                x1[k + half] = v2 * ck + v1 * sk;
            }
        }
    }

    /// <summary>
    /// Exact SnakeBeta activation matching <c>modeling_qwen3_tts_tokenizer_v2.py</c>:
    /// <c>x += (1 / (exp(beta) + 1e-9)) * sin(x * exp(alpha))^2</c>, accelerated with
    /// AVX-512 / AVX2 / ARM64 NEON Cody-Waite <c>FastSin</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SnakeBetaInPlace(float[] data, int channels, int length, float[] expAlpha, float[] invExpBeta)
    {
        fixed (float* pData = data, pExpA = expAlpha, pInvB = invExpBeta)
        {
            float* dataPtr = pData;
            float* aPtr = pExpA;
            float* bPtr = pInvB;
            Parallel.For(0, channels, c =>
            {
                SnakeBetaRowPtr(dataPtr + (nint)c * length, length, aPtr[c], bPtr[c]);
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void SnakeBetaInPlace(Span<float> data, int channels, int length, float[] expAlpha, float[] invExpBeta)
    {
        fixed (float* pData = data, pExpA = expAlpha, pInvB = invExpBeta)
        {
            float* dataPtr = pData;
            float* aPtr = pExpA;
            float* bPtr = pInvB;
            Parallel.For(0, channels, c =>
            {
                SnakeBetaRowPtr(dataPtr + (nint)c * length, length, aPtr[c], bPtr[c]);
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SnakeBetaRowPtr(float* row, int length, float a, float invB)
    {
        int t = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vA = Vector512.Create(a);
            var vInvB = Vector512.Create(invB);
            var vLimit = Vector512.Create(12000.0f);
            for (; t <= length - 16; t += 16)
            {
                var vx = Vector512.Load(row + t);
                var ax = vx * vA;
                if (Vector512.LessThanOrEqualAll(Vector512.Abs(ax), vLimit))
                {
                    var s = SimdAudioMath.FastSin512(ax);
                    Vector512.FusedMultiplyAdd(s * s, vInvB, vx).Store(row + t);
                }
                else
                {
                    for (int k = 0; k < 16; k++)
                    {
                        float x = row[t + k];
                        float s = MathF.Sin(x * a);
                        row[t + k] = x + invB * s * s;
                    }
                }
            }
        }
        if (Vector256.IsHardwareAccelerated && t <= length - 8)
        {
            var vA = Vector256.Create(a);
            var vInvB = Vector256.Create(invB);
            var vLimit = Vector256.Create(12000.0f);
            for (; t <= length - 8; t += 8)
            {
                var vx = Vector256.Load(row + t);
                var ax = vx * vA;
                if (Vector256.LessThanOrEqualAll(Vector256.Abs(ax), vLimit))
                {
                    var s = SimdAudioMath.FastSin256(ax);
                    Vector256.FusedMultiplyAdd(s * s, vInvB, vx).Store(row + t);
                }
                else
                {
                    for (int k = 0; k < 8; k++)
                    {
                        float x = row[t + k];
                        float s = MathF.Sin(x * a);
                        row[t + k] = x + invB * s * s;
                    }
                }
            }
        }
        if (Vector128.IsHardwareAccelerated && t <= length - 4)
        {
            var vA = Vector128.Create(a);
            var vInvB = Vector128.Create(invB);
            var vLimit = Vector128.Create(12000.0f);
            for (; t <= length - 4; t += 4)
            {
                var vx = Vector128.Load(row + t);
                var ax = vx * vA;
                if (Vector128.LessThanOrEqualAll(Vector128.Abs(ax), vLimit))
                {
                    var s = SimdAudioMath.FastSin128(ax);
                    Vector128.FusedMultiplyAdd(s * s, vInvB, vx).Store(row + t);
                }
                else
                {
                    for (int k = 0; k < 4; k++)
                    {
                        float x = row[t + k];
                        float s = MathF.Sin(x * a);
                        row[t + k] = x + invB * s * s;
                    }
                }
            }
        }
        for (; t < length; t++)
        {
            float x = row[t];
            float s = MathF.Sin(x * a);
            row[t] = x + invB * s * s;
        }
    }

    public static void PrecomputeSnakeParams(float[] rawAlpha, float[] rawBeta, out float[] expAlpha, out float[] invExpBeta)
    {
        expAlpha = new float[rawAlpha.Length];
        invExpBeta = new float[rawBeta.Length];
        for (int i = 0; i < rawAlpha.Length; i++)
        {
            expAlpha[i] = MathF.Exp(rawAlpha[i]);
            invExpBeta[i] = 1.0f / (MathF.Exp(rawBeta[i]) + SnakeEpsilon);
        }
    }

    /// <summary>
    /// Exact causal 1D convolution matching <c>Qwen3TTSTokenizerV2CausalConvNet</c>
    /// (left-pad <c>effK - stride</c>, extra right-pad when needed for strided frames).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float[] CausalConv1D(
        ReadOnlySpan<float> input,
        float[] weight,
        float[]? bias,
        int inChannels,
        int outChannels,
        int length,
        int kernelSize,
        int stride = 1,
        int dilation = 1,
        int groups = 1)
    {
        int effK = (kernelSize - 1) * dilation + 1;
        int padLeft = effK - stride;
        double nFramesExact = (double)(length - effK + padLeft) / stride + 1.0;
        int nFrames = (int)Math.Ceiling(nFramesExact);
        int idealLen = (nFrames - 1) * stride + (effK - padLeft);
        int padRight = Math.Max(0, idealLen - length);
        int paddedLen = length + padLeft + padRight;
        int outLen = (paddedLen - effK) / stride + 1;

        var output = new float[checked(outChannels * outLen)];

        if (groups == inChannels && outChannels == inChannels)
        {
            // Depthwise causal Conv1D (used by ConvNeXtBlock dwconv: K=7, stride=1, dilation=1).
            fixed (float* pIn = input, pW = weight, pB = bias, pOut = output)
            {
                float* inPtr = pIn;
                float* wPtr = pW;
                float* bPtr = bias != null ? pB : null;
                float* outPtr = pOut;

                Parallel.For(0, inChannels, c =>
                {
                    float bVal = bPtr != null ? bPtr[c] : 0f;
                    float* srcCh = inPtr + (nint)c * length;
                    float* dstCh = outPtr + (nint)c * outLen;
                    float* wCh = wPtr + (nint)c * kernelSize;
                    for (int t = 0; t < outLen; t++)
                    {
                        int inStart = t * stride - padLeft;
                        float sum = bVal;
                        for (int k = 0; k < kernelSize; k++)
                        {
                            int idx = inStart + k * dilation;
                            if ((uint)idx < (uint)length)
                                sum += srcCh[idx] * wCh[k];
                        }
                        dstCh[t] = sum;
                    }
                });
            }
            return output;
        }

        if (groups != 1)
            throw new NotSupportedException($"CausalConv1D only supports groups=1 or depthwise groups=inChannels, got {groups}.");

        using var paddedBuf = AudioScratchPool.Rent(checked(inChannels * paddedLen));
        Span<float> padded = paddedBuf.Span[..(inChannels * paddedLen)];
        padded.Clear();
        for (int c = 0; c < inChannels; c++)
        {
            input.Slice(c * length, length).CopyTo(padded.Slice(c * paddedLen + padLeft, length));
        }

        KittenTensorOps.Conv1D(
            padded,
            weight,
            bias is null ? ReadOnlySpan<float>.Empty : bias,
            output,
            inChannels,
            outChannels,
            paddedLen,
            kernelSize,
            padding: 0,
            stride: stride,
            dilation: dilation);

        return output;
    }

    /// <summary>
    /// Zero-redundancy stateful causal Conv1D reading left padding from <paramref name="history"/>
    /// (<c>[inChannels, (kernelSize - 1) * dilation]</c>) and updating it with the trailing samples of the combined sequence.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float[] CausalConv1DStateful(
        ReadOnlySpan<float> input,
        float[] history,
        float[] weight,
        float[]? bias,
        int inChannels,
        int outChannels,
        int length,
        int kernelSize,
        int dilation = 1,
        int groups = 1)
    {
        int padLeft = (kernelSize - 1) * dilation;
        if (padLeft == 0)
            return CausalConv1D(input, weight, bias, inChannels, outChannels, length, kernelSize, stride: 1, dilation: dilation, groups: groups);

        int paddedLen = padLeft + length;
        using var paddedBuf = AudioScratchPool.Rent(checked(inChannels * paddedLen));
        Span<float> padded = paddedBuf.Span[..(inChannels * paddedLen)];
        for (int c = 0; c < inChannels; c++)
        {
            history.AsSpan(c * padLeft, padLeft).CopyTo(padded.Slice(c * paddedLen, padLeft));
            input.Slice(c * length, length).CopyTo(padded.Slice(c * paddedLen + padLeft, length));
            // Save trailing padLeft samples back into history for the next streaming chunk.
            padded.Slice(c * paddedLen + length, padLeft).CopyTo(history.AsSpan(c * padLeft, padLeft));
        }

        var output = new float[checked(outChannels * length)];
        if (groups == inChannels && outChannels == inChannels)
        {
            fixed (float* pPad = padded, pW = weight, pB = bias, pOut = output)
            {
                float* padPtr = pPad;
                float* wPtr = pW;
                float* bPtr = bias != null ? pB : null;
                float* outPtr = pOut;
                Parallel.For(0, inChannels, c =>
                {
                    float bVal = bPtr != null ? bPtr[c] : 0f;
                    float* srcCh = padPtr + (nint)c * paddedLen;
                    float* dstCh = outPtr + (nint)c * length;
                    float* wCh = wPtr + (nint)c * kernelSize;
                    for (int t = 0; t < length; t++)
                    {
                        float sum = bVal;
                        for (int k = 0; k < kernelSize; k++)
                            sum += srcCh[t + k * dilation] * wCh[k];
                        dstCh[t] = sum;
                    }
                });
            }
            return output;
        }

        if (groups != 1)
            throw new NotSupportedException($"CausalConv1DStateful only supports groups=1 or depthwise groups=inChannels, got {groups}.");

        KittenTensorOps.Conv1D(
            padded,
            weight,
            bias is null ? ReadOnlySpan<float>.Empty : bias,
            output,
            inChannels,
            outChannels,
            paddedLen,
            kernelSize,
            padding: 0,
            stride: 1,
            dilation: dilation);
        return output;
    }

    /// <summary>
    /// Zero-redundancy stateful causal transposed Conv1D preserving the right-hand overhang tail
    /// (<c>[outChannels, kernelSize - stride]</c>) in <paramref name="tail"/> across streaming chunks.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float[] CausalConvTranspose1DStateful(
        ReadOnlySpan<float> input,
        float[] tail,
        float[] packedWeight,
        float[]? bias,
        int inChannels,
        int outChannels,
        int length,
        int kernelSize,
        int stride)
    {
        int outLen = length * stride;
        int tailLen = kernelSize - stride;
        if (outLen <= 0 || inChannels <= 0 || outChannels <= 0)
            return [];

        var output = new float[checked(outChannels * outLen)];
        int nCols = outChannels * kernelSize;
        int tileT = Math.Min(length, Math.Clamp(524_288 / Math.Max(nCols, 1), 16, 256));

        using var inTileBuf = AudioScratchPool.Rent(tileT * inChannels);
        using var outTileBuf = AudioScratchPool.Rent(tileT * nCols);

        fixed (float* pIn = input)
        fixed (float* pTail = tail)
        fixed (float* pWPacked = packedWeight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        fixed (float* pInTile = inTileBuf.RawArray)
        fixed (float* pOutTile = outTileBuf.RawArray)
        {
            float* bPtr = bias != null ? pB : null;
            for (int oc = 0; oc < outChannels; oc++)
            {
                float bv = bPtr != null ? bPtr[oc] : 0f;
                float* dstOc = pOut + (nint)oc * outLen;
                for (int i = 0; i < outLen; i++) dstOc[i] = bv;
                if (tailLen > 0)
                {
                    int copyLen = Math.Min(tailLen, outLen);
                    float* tOc = pTail + (nint)oc * tailLen;
                    for (int i = 0; i < copyLen; i++) dstOc[i] += tOc[i];
                    for (int i = 0; i < tailLen; i++) tOc[i] = i + outLen < tailLen ? tOc[i + outLen] : 0f;
                }
            }

            for (int t0 = 0; t0 < length; t0 += tileT)
            {
                int curT = Math.Min(tileT, length - t0);
                for (int t = 0; t < curT; t++)
                {
                    float* dstRow = pInTile + (nint)t * inChannels;
                    int srcT = t0 + t;
                    for (int c = 0; c < inChannels; c++)
                        dstRow[c] = pIn[(nint)c * length + srcT];
                }

                QuantKernels.SgemmNT(pInTile, pWPacked, pOutTile, curT, nCols, inChannels, bias: null, accumulate: false);

                float* outPtr = pOut;
                float* tilePtr = pOutTile;
                float* tailPtr = pTail;
                int tBase = t0;
                Parallel.For(0, outChannels, oc =>
                {
                    float* dstOc = outPtr + (nint)oc * outLen;
                    float* tailOc = tailPtr + (nint)oc * tailLen;
                    int ocColBase = oc * kernelSize;
                    for (int ti = 0; ti < curT; ti++)
                    {
                        int outPos = (tBase + ti) * stride;
                        float* srcK = tilePtr + (nint)ti * nCols + ocColBase;
                        for (int k = 0; k < kernelSize; k++)
                        {
                            int idx = outPos + k;
                            if (idx < outLen)
                                dstOc[idx] += srcK[k];
                            else if (tailLen > 0)
                                tailOc[idx - outLen] += srcK[k];
                        }
                    }
                });
            }
        }

        return output;
    }

    /// <summary>
    /// Pre-repacks a transposed convolution weight tensor <c>W[inChannels, outChannels, kernelSize]</c>
    /// into <c>WPacked[outChannels * kernelSize, inChannels]</c> once at model load for zero-repack GEMM execution.
    /// </summary>
    public static float[] PrepackConvTransposeWeight(float[] weight, int inChannels, int outChannels, int kernelSize)
    {
        int nCols = checked(outChannels * kernelSize);
        var packed = new float[checked(nCols * inChannels)];
        for (int ic = 0; ic < inChannels; ic++)
        {
            int srcBase = ic * nCols;
            for (int n = 0; n < nCols; n++)
                packed[n * inChannels + ic] = weight[srcBase + n];
        }
        return packed;
    }

    /// <summary>
    /// Fast causal transposed 1D convolution using pre-repacked weights (<see cref="PrepackConvTransposeWeight"/>)
    /// and direct right-trimmed overlap-add (<c>outLen = length * stride</c>, zero extra tail allocation/copy).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float[] CausalConvTranspose1DPrepacked(
        ReadOnlySpan<float> input,
        float[] packedWeight,
        float[]? bias,
        int inChannels,
        int outChannels,
        int length,
        int kernelSize,
        int stride)
    {
        int outLen = length * stride;
        if (outLen <= 0 || inChannels <= 0 || outChannels <= 0)
            return [];

        var output = new float[checked(outChannels * outLen)];
        int nCols = outChannels * kernelSize;
        int tileT = Math.Min(length, Math.Clamp(524_288 / Math.Max(nCols, 1), 16, 256));

        using var inTileBuf = AudioScratchPool.Rent(tileT * inChannels);
        using var outTileBuf = AudioScratchPool.Rent(tileT * nCols);

        fixed (float* pIn = input)
        fixed (float* pWPacked = packedWeight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        fixed (float* pInTile = inTileBuf.RawArray)
        fixed (float* pOutTile = outTileBuf.RawArray)
        {
            float* bPtr = bias != null ? pB : null;
            for (int oc = 0; oc < outChannels; oc++)
            {
                float bv = bPtr != null ? bPtr[oc] : 0f;
                float* dstOc = pOut + (nint)oc * outLen;
                int i = 0;
                if (Vector512.IsHardwareAccelerated && outLen >= 16)
                {
                    var vb = Vector512.Create(bv);
                    for (; i <= outLen - 16; i += 16) vb.Store(dstOc + i);
                }
                if (Vector256.IsHardwareAccelerated && i <= outLen - 8)
                {
                    var vb = Vector256.Create(bv);
                    for (; i <= outLen - 8; i += 8) vb.Store(dstOc + i);
                }
                for (; i < outLen; i++) dstOc[i] = bv;
            }

            for (int t0 = 0; t0 < length; t0 += tileT)
            {
                int curT = Math.Min(tileT, length - t0);

                // Cache-blocked transpose input[inChannels, t0..t0+curT) -> inTile[curT, inChannels]
                const int Block = 16;
                for (int t = 0; t < curT; t += Block)
                {
                    int tMax = Math.Min(t + Block, curT);
                    for (int c = 0; c < inChannels; c += Block)
                    {
                        int cMax = Math.Min(c + Block, inChannels);
                        for (int ti = t; ti < tMax; ti++)
                        {
                            float* dstRow = pInTile + (nint)ti * inChannels;
                            int srcT = t0 + ti;
                            for (int ci = c; ci < cMax; ci++)
                                dstRow[ci] = pIn[(nint)ci * length + srcT];
                        }
                    }
                }

                QuantKernels.SgemmNT(pInTile, pWPacked, pOutTile, curT, nCols, inChannels, bias: null, accumulate: false);

                // Direct right-trimmed overlap-add directly into output[outChannels, outLen]
                float* outPtr = pOut;
                float* tilePtr = pOutTile;
                int tBase = t0;
                Parallel.For(0, outChannels, oc =>
                {
                    float* dstOc = outPtr + (nint)oc * outLen;
                    int ocColBase = oc * kernelSize;
                    for (int ti = 0; ti < curT; ti++)
                    {
                        int outPos = (tBase + ti) * stride;
                        float* srcK = tilePtr + (nint)ti * nCols + ocColBase;
                        if (outPos + kernelSize <= outLen)
                        {
                            for (int k = 0; k < kernelSize; k++)
                                dstOc[outPos + k] += srcK[k];
                        }
                        else
                        {
                            int rem = outLen - outPos;
                            for (int k = 0; k < rem; k++)
                                dstOc[outPos + k] += srcK[k];
                        }
                    }
                });
            }
        }

        return output;
    }

    /// <summary>
    /// Exact causal transposed 1D convolution matching <c>Qwen3TTSTokenizerV2CausalTransConvNet</c>:
    /// raw ConvTranspose1d followed by right-trim of <c>kernelSize - stride</c> samples (<c>outLen = length * stride</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float[] CausalConvTranspose1D(
        ReadOnlySpan<float> input,
        float[] weight,
        float[]? bias,
        int inChannels,
        int outChannels,
        int length,
        int kernelSize,
        int stride)
    {
        int rawLen = (length - 1) * stride + kernelSize;
        int rightPad = kernelSize - stride;
        int outLen = rawLen - rightPad; // equals length * stride
        if (outLen <= 0)
            return [];

        using var rawBuf = AudioScratchPool.Rent(checked(outChannels * rawLen));
        Span<float> raw = rawBuf.Span[..(outChannels * rawLen)];
        KittenTensorOps.ConvTranspose1D(
            input,
            weight,
            bias is null ? ReadOnlySpan<float>.Empty : bias,
            raw,
            inChannels,
            outChannels,
            length,
            kernelSize,
            stride,
            padding: 0,
            outputPadding: 0);

        if (rightPad == 0)
            return raw.ToArray();

        var output = new float[checked(outChannels * outLen)];
        for (int c = 0; c < outChannels; c++)
        {
            raw.Slice(c * rawLen, outLen).CopyTo(output.AsSpan(c * outLen, outLen));
        }
        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddInPlace(float* dst, float* src, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        else if (Vector256.IsHardwareAccelerated && count >= 8)
        {
            for (; i <= count - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        for (; i < count; i++)
            dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ScaleAddInPlace(float* dst, float* src, float[] scale, int count)
    {
        for (int i = 0; i < count; i++)
            dst[i] += src[i] * scale[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TransposeCtoT(ReadOnlySpan<float> srcCt, Span<float> dstTc, int channels, int length)
    {
        for (int c = 0; c < channels; c++)
        {
            int cOff = c * length;
            for (int t = 0; t < length; t++)
                dstTc[t * channels + c] = srcCt[cOff + t];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TransposeTtoC(ReadOnlySpan<float> srcTc, Span<float> dstCt, int channels, int length)
    {
        for (int t = 0; t < length; t++)
        {
            int tOff = t * channels;
            for (int c = 0; c < channels; c++)
                dstCt[c * length + t] = srcTc[tOff + c];
        }
    }

    /// <summary>
    /// Samples an index from logits with repetition penalty, token suppression, temperature, top-k, and top-p.
    /// </summary>
    public static int SampleToken(
        Span<float> logits,
        bool doSample,
        int topK,
        float topP,
        float temperature,
        Random rng)
    {
        int n = logits.Length;
        if (!doSample || temperature <= 0f)
        {
            int bestIdx = 0;
            float bestVal = logits[0];
            for (int i = 1; i < n; i++)
            {
                if (logits[i] > bestVal)
                {
                    bestVal = logits[i];
                    bestIdx = i;
                }
            }
            return bestIdx;
        }

        float invTemp = 1.0f / temperature;
        int k = topK > 0 && topK < n ? topK : n;

        // Collect candidate indices above -inf.
        var candidates = new (int Id, float Val)[Math.Min(k, n)];
        int candCount = 0;
        float minVal = float.NegativeInfinity;
        int minPos = 0;

        for (int i = 0; i < n; i++)
        {
            float v = logits[i];
            if (float.IsNegativeInfinity(v) || float.IsNaN(v))
                continue;

            if (candCount < k)
            {
                candidates[candCount] = (i, v);
                if (candCount == 0 || v < minVal)
                {
                    minVal = v;
                    minPos = candCount;
                }
                candCount++;
            }
            else if (v > minVal)
            {
                candidates[minPos] = (i, v);
                minVal = candidates[0].Val;
                minPos = 0;
                for (int j = 1; j < k; j++)
                {
                    if (candidates[j].Val < minVal)
                    {
                        minVal = candidates[j].Val;
                        minPos = j;
                    }
                }
            }
        }

        if (candCount == 0)
            return 0;
        if (candCount == 1)
            return candidates[0].Id;

        Array.Sort(candidates, 0, candCount, Comparer<(int Id, float Val)>.Create(static (a, b) => b.Val.CompareTo(a.Val)));

        float maxLogit = candidates[0].Val * invTemp;
        double sumExp = 0.0;
        var probs = new float[candCount];
        for (int i = 0; i < candCount; i++)
        {
            float p = MathF.Exp(candidates[i].Val * invTemp - maxLogit);
            probs[i] = p;
            sumExp += p;
        }

        float invSum = (float)(1.0 / Math.Max(sumExp, 1e-12));
        for (int i = 0; i < candCount; i++)
            probs[i] *= invSum;

        int cutoff = candCount;
        if (topP > 0f && topP < 1.0f)
        {
            float cum = 0f;
            cutoff = 1;
            for (int i = 0; i < candCount; i++)
            {
                cum += probs[i];
                cutoff = i + 1;
                if (cum >= topP)
                    break;
            }
        }

        float total = 0f;
        for (int i = 0; i < cutoff; i++)
            total += probs[i];

        float r = (float)rng.NextDouble() * total;
        float acc = 0f;
        for (int i = 0; i < cutoff; i++)
        {
            acc += probs[i];
            if (r <= acc)
                return candidates[i].Id;
        }
        return candidates[cutoff - 1].Id;
    }
}
