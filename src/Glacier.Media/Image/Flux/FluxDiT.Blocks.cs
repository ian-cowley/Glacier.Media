namespace Glacier.Media.Image.Flux;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

public sealed unsafe partial class FluxDiT
{
    private void EnsureCpuAttnBuffers(int numTokens)
    {
        if (_cpuAttnCapacityTokens >= numTokens && _cpuAttnQ != null)
            return;

        if (_cpuAttnQ != null) { NativeMemory.AlignedFree(_cpuAttnQ); _cpuAttnQ = null; }
        if (_cpuAttnK != null) { NativeMemory.AlignedFree(_cpuAttnK); _cpuAttnK = null; }
        if (_cpuAttnV != null) { NativeMemory.AlignedFree(_cpuAttnV); _cpuAttnV = null; }

        nuint bytes = (nuint)((long)numTokens * HiddenDim * sizeof(float));
        _cpuAttnQ = (float*)NativeMemory.AlignedAlloc(bytes, 64);
        _cpuAttnK = (float*)NativeMemory.AlignedAlloc(bytes, 64);
        _cpuAttnV = (float*)NativeMemory.AlignedAlloc(bytes, 64);
        _cpuAttnCapacityTokens = numTokens;
    }

    private static void Compute3DRoPE(int numTxtTokens, int tokenH, int tokenW, float* ropeCos, float* ropeSin)
    {
        // axes_dim = {16, 56, 56}, total headDim = 128, halfDim = 64
        // Axis 0: 16 (half 8), Axis 1: 56 (half 28), Axis 2: 56 (half 28)
        float* omega1 = stackalloc float[28];
        for (int i = 0; i < 28; i++) omega1[i] = 1.0f / MathF.Pow(10000.0f, (i * 2.0f) / 56.0f);

        float* omega2 = stackalloc float[28];
        for (int i = 0; i < 28; i++) omega2[i] = 1.0f / MathF.Pow(10000.0f, (i * 2.0f) / 56.0f);

        // Text tokens: pos = 0 for all axes -> cos = 1, sin = 0
        for (int t = 0; t < numTxtTokens; t++)
        {
            float* cRow = ropeCos + (long)t * 64;
            float* sRow = ropeSin + (long)t * 64;
            for (int d = 0; d < 64; d++)
            {
                cRow[d] = 1.0f;
                sRow[d] = 0.0f;
            }
        }

        // Image tokens: axis 0 pos = 0, axis 1 pos = row, axis 2 pos = col
        for (int th = 0; th < tokenH; th++)
        {
            for (int tw = 0; tw < tokenW; tw++)
            {
                int imgIdx = th * tokenW + tw;
                int tokenIdx = numTxtTokens + imgIdx;
                float* cRow = ropeCos + (long)tokenIdx * 64;
                float* sRow = ropeSin + (long)tokenIdx * 64;

                // Axis 0 (dim 16, half 8): pos = 0
                for (int d = 0; d < 8; d++)
                {
                    cRow[d] = 1.0f;
                    sRow[d] = 0.0f;
                }
                // Axis 1 (dim 56, half 28): pos = th
                for (int d = 0; d < 28; d++)
                {
                    float angle = th * omega1[d];
                    cRow[8 + d] = MathF.Cos(angle);
                    sRow[8 + d] = MathF.Sin(angle);
                }
                // Axis 2 (dim 56, half 28): pos = tw
                for (int d = 0; d < 28; d++)
                {
                    float angle = tw * omega2[d];
                    cRow[36 + d] = MathF.Cos(angle);
                    sRow[36 + d] = MathF.Sin(angle);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyAdaLN(float* src, float* dst, float* shift, float* scale, int numTokens, int dim)
    {
        Parallel.For(0, numTokens, t =>
        {
            float* s = src + (long)t * dim;
            float* d = dst + (long)t * dim;

            float sum = 0f;
            int i = 0;
            if (Vector512.IsHardwareAccelerated && dim >= 16)
            {
                var vSum = Vector512<float>.Zero;
                for (; i <= dim - 16; i += 16) vSum += Vector512.Load(s + i);
                sum = Vector512.Sum(vSum);
            }
            else if (Vector256.IsHardwareAccelerated && dim >= 8)
            {
                var vSum = Vector256<float>.Zero;
                for (; i <= dim - 8; i += 8) vSum += Vector256.Load(s + i);
                sum = Vector256.Sum(vSum);
            }
            for (; i < dim; i++) sum += s[i];
            float mean = sum / dim;

            float var = 0f;
            i = 0;
            if (Vector512.IsHardwareAccelerated && dim >= 16)
            {
                var vMean = Vector512.Create(mean);
                var vVar = Vector512<float>.Zero;
                for (; i <= dim - 16; i += 16)
                {
                    var diff = Vector512.Load(s + i) - vMean;
                    vVar = Vector512.FusedMultiplyAdd(diff, diff, vVar);
                }
                var = Vector512.Sum(vVar);
            }
            else if (Vector256.IsHardwareAccelerated && dim >= 8)
            {
                var vMean = Vector256.Create(mean);
                var vVar = Vector256<float>.Zero;
                for (; i <= dim - 8; i += 8)
                {
                    var diff = Vector256.Load(s + i) - vMean;
                    vVar = Vector256.FusedMultiplyAdd(diff, diff, vVar);
                }
                var = Vector256.Sum(vVar);
            }
            for (; i < dim; i++)
            {
                float diff = s[i] - mean;
                var += diff * diff;
            }

            float invStd = 1.0f / MathF.Sqrt(var / dim + 1e-6f);

            // Modulate: ((x - mean) * invStd) * (1 + scale) + shift
            i = 0;
            if (Vector512.IsHardwareAccelerated && dim >= 16)
            {
                var vMean = Vector512.Create(mean);
                var vInvStd = Vector512.Create(invStd);
                var vOne = Vector512.Create(1.0f);
                for (; i <= dim - 16; i += 16)
                {
                    var norm = (Vector512.Load(s + i) - vMean) * vInvStd;
                    var sc = vOne + Vector512.Load(scale + i);
                    Vector512.FusedMultiplyAdd(norm, sc, Vector512.Load(shift + i)).Store(d + i);
                }
            }
            else if (Vector256.IsHardwareAccelerated && dim >= 8)
            {
                var vMean = Vector256.Create(mean);
                var vInvStd = Vector256.Create(invStd);
                var vOne = Vector256.Create(1.0f);
                for (; i <= dim - 8; i += 8)
                {
                    var norm = (Vector256.Load(s + i) - vMean) * vInvStd;
                    var sc = vOne + Vector256.Load(scale + i);
                    Vector256.FusedMultiplyAdd(norm, sc, Vector256.Load(shift + i)).Store(d + i);
                }
            }
            for (; i < dim; i++)
            {
                d[i] = ((s[i] - mean) * invStd) * (1.0f + scale[i]) + shift[i];
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyResidualGated(float* target, float* update, float* gate, int numTokens, int dim)
    {
        Parallel.For(0, numTokens, t =>
        {
            float* tgt = target + (long)t * dim;
            float* upd = update + (long)t * dim;
            int i = 0;
            if (Vector512.IsHardwareAccelerated && dim >= 16)
            {
                for (; i <= dim - 16; i += 16)
                {
                    Vector512.FusedMultiplyAdd(Vector512.Load(upd + i), Vector512.Load(gate + i), Vector512.Load(tgt + i))
                        .Store(tgt + i);
                }
            }
            else if (Vector256.IsHardwareAccelerated && dim >= 8)
            {
                for (; i <= dim - 8; i += 8)
                {
                    Vector256.FusedMultiplyAdd(Vector256.Load(upd + i), Vector256.Load(gate + i), Vector256.Load(tgt + i))
                        .Store(tgt + i);
                }
            }
            for (; i < dim; i++)
            {
                tgt[i] += upd[i] * gate[i];
            }
        });
    }

    /// <summary>
    /// Exact erf-based GELU matching GPU <c>flux_gelu_kernel</c> (<c>0.5 * x * (1 + erff(x * 0.70710678f))</c>)
    /// via Abramowitz &amp; Stegun 7.1.26 (max abs error &lt; 1.5e-7).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyGelu(float* x, int count)
    {
        const float invSqrt2 = 0.7071067811865475f;
        for (int i = 0; i < count; i++)
        {
            float val = x[i];
            x[i] = 0.5f * val * (1.0f + FastErf(val * invSqrt2));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float FastErf(float x)
    {
        float ax = MathF.Abs(x);
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float erf = 1.0f - poly * MathF.Exp(-ax * ax);
        return x >= 0f ? erf : -erf;
    }

    private void JointAttentionDouble(
        float* txtQkv, float* imgQkv,
        DoubleBlockWeights blk,
        float* ropeCos, float* ropeSin,
        int numTxtTokens, int numImgTokens,
        float* attnOut)
    {
        int numTotalTokens = numTxtTokens + numImgTokens;
        if (_gpu != null && blk.D_TxtQueryNorm != IntPtr.Zero)
        {
            EnsureGpuActivationBuffers(numTotalTokens);
            _gpu.MakeCurrent();

            nuint txtBytes = (nuint)((long)numTxtTokens * 9216 * sizeof(float));
            nuint imgBytes = (nuint)((long)numImgTokens * 9216 * sizeof(float));
            if (numTxtTokens > 0)
                _gpu.CopyToDevice(_dQkvMlpBuf, (IntPtr)txtQkv, txtBytes);
            _gpu.CopyToDevice(_dQkvMlpBuf + (nint)txtBytes, (IntPtr)imgQkv, imgBytes);

            int stride = 9216;
            int nHeads = NumHeads;
            int headDim = HeadDim;
            int txtOffset = 0;
            int imgOffset = numTxtTokens;
            int localNumTxt = numTxtTokens;
            int localNumImg = numImgTokens;
            int localNumTotal = numTotalTokens;

            IntPtr dQkvSrc = _dQkvMlpBuf;
            IntPtr dQ = _dQ;
            IntPtr dK = _dK;
            IntPtr dV = _dV;
            IntPtr dRopeCos = _dRopeCos;
            IntPtr dRopeSin = _dRopeSin;
            IntPtr dTxtQNorm = blk.D_TxtQueryNorm;
            IntPtr dTxtKNorm = blk.D_TxtKeyNorm;
            IntPtr dImgQNorm = blk.D_ImgQueryNorm;
            IntPtr dImgKNorm = blk.D_ImgKeyNorm;
            IntPtr dAttnOut = _dAttnOut;

            // 1. Text QKV Prep: unpack, RMSNorm, RoPE, store into _dQ, _dK, _dV
            if (numTxtTokens > 0)
            {
                void** pTxtArgs = stackalloc void*[13];
                pTxtArgs[0] = &dQkvSrc;
                pTxtArgs[1] = &dQ;
                pTxtArgs[2] = &dK;
                pTxtArgs[3] = &dV;
                pTxtArgs[4] = &dTxtQNorm;
                pTxtArgs[5] = &dTxtKNorm;
                pTxtArgs[6] = &dRopeCos;
                pTxtArgs[7] = &dRopeSin;
                pTxtArgs[8] = &stride;
                pTxtArgs[9] = &nHeads;
                pTxtArgs[10] = &headDim;
                pTxtArgs[11] = &localNumTxt;
                pTxtArgs[12] = &txtOffset;

                _gpu.LaunchKernel(
                    _fnQkvPrep, (uint)NumHeads, (uint)numTxtTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pTxtArgs,
                    "LaunchKernel(flux_qkv_prep:txt)");
            }

            // 2. Image QKV Prep: unpack, RMSNorm, RoPE, store into _dQ, _dK, _dV
            IntPtr dImgQkvSrc = _dQkvMlpBuf + (nint)txtBytes;
            void** pImgArgs = stackalloc void*[13];
            pImgArgs[0] = &dImgQkvSrc;
            pImgArgs[1] = &dQ;
            pImgArgs[2] = &dK;
            pImgArgs[3] = &dV;
            pImgArgs[4] = &dImgQNorm;
            pImgArgs[5] = &dImgKNorm;
            pImgArgs[6] = &dRopeCos;
            pImgArgs[7] = &dRopeSin;
            pImgArgs[8] = &stride;
            pImgArgs[9] = &nHeads;
            pImgArgs[10] = &headDim;
            pImgArgs[11] = &localNumImg;
            pImgArgs[12] = &imgOffset;

            _gpu.LaunchKernel(
                _fnQkvPrep, (uint)NumHeads, (uint)numImgTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pImgArgs,
                "LaunchKernel(flux_qkv_prep:img)");

            // 3. Bidirectional Multi-Head Attention: _dQ, _dK, _dV -> _dAttnOut
            float attnScale = 1.0f / MathF.Sqrt(HeadDim);
            void** pAttnArgs = stackalloc void*[8];
            pAttnArgs[0] = &dQ;
            pAttnArgs[1] = &dK;
            pAttnArgs[2] = &dV;
            pAttnArgs[3] = &dAttnOut;
            pAttnArgs[4] = &nHeads;
            pAttnArgs[5] = &headDim;
            pAttnArgs[6] = &localNumTotal;
            pAttnArgs[7] = &attnScale;

            _gpu.LaunchKernel(
                _fnAttnBidirectionalBatch, (uint)NumHeads, (uint)numTotalTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAttnArgs,
                "LaunchKernel(attention_bidirectional_batch:joint)");

            _gpu.Synchronize();
            _gpu.CopyToHost((IntPtr)attnOut, _dAttnOut, (nuint)((long)numTotalTokens * HiddenDim * sizeof(float)));
            return;
        }

        // CPU Reference Fallback with pooled Q/K/V scratch and tiled online-softmax attention
        float invSqrtHeadDim = 1.0f / MathF.Sqrt(HeadDim);

        float* txtQNormScale = (float*)_gguf.GetTensorPointer(blk.TxtQueryNorm);
        float* txtKNormScale = (float*)_gguf.GetTensorPointer(blk.TxtKeyNorm);
        float* imgQNormScale = (float*)_gguf.GetTensorPointer(blk.ImgQueryNorm);
        float* imgKNormScale = (float*)_gguf.GetTensorPointer(blk.ImgKeyNorm);

        EnsureCpuAttnBuffers(numTotalTokens);
        float* qAll = _cpuAttnQ;
        float* kAll = _cpuAttnK;
        float* vAll = _cpuAttnV;

        // 1. Unpack text stream (first numTxtTokens)
        for (int t = 0; t < numTxtTokens; t++)
        {
            float* qkv = txtQkv + (long)t * 9216;
            float* qDst = qAll + (long)t * HiddenDim;
            float* kDst = kAll + (long)t * HiddenDim;
            float* vDst = vAll + (long)t * HiddenDim;
            Buffer.MemoryCopy(qkv + 6144, vDst, HiddenDim * sizeof(float), HiddenDim * sizeof(float));

            for (int h = 0; h < NumHeads; h++)
            {
                ApplyRMSNormHead(qkv + h * HeadDim, qDst + h * HeadDim, txtQNormScale);
                ApplyRMSNormHead(qkv + 3072 + h * HeadDim, kDst + h * HeadDim, txtKNormScale);
            }
        }

        // 2. Unpack image stream (subsequent numImgTokens)
        for (int t = 0; t < numImgTokens; t++)
        {
            int totalIdx = numTxtTokens + t;
            float* qkv = imgQkv + (long)t * 9216;
            float* qDst = qAll + (long)totalIdx * HiddenDim;
            float* kDst = kAll + (long)totalIdx * HiddenDim;
            float* vDst = vAll + (long)totalIdx * HiddenDim;
            Buffer.MemoryCopy(qkv + 6144, vDst, HiddenDim * sizeof(float), HiddenDim * sizeof(float));

            for (int h = 0; h < NumHeads; h++)
            {
                ApplyRMSNormHead(qkv + h * HeadDim, qDst + h * HeadDim, imgQNormScale);
                ApplyRMSNormHead(qkv + 3072 + h * HeadDim, kDst + h * HeadDim, imgKNormScale);
            }
        }

        // 3. Apply RoPE to Q and K
        for (int t = 0; t < numTotalTokens; t++)
        {
            float* c = ropeCos + (long)t * 64;
            float* s = ropeSin + (long)t * 64;
            for (int h = 0; h < NumHeads; h++)
            {
                RotateHead(qAll + (long)t * HiddenDim + h * HeadDim, c, s);
                RotateHead(kAll + (long)t * HiddenDim + h * HeadDim, c, s);
            }
        }

        // 4. Multi-head Tiled Online-Softmax Attention (zero per-thread heap allocation)
        RunTiledOnlineAttentionCpu(qAll, kAll, vAll, attnOut, numTotalTokens, outStride: HiddenDim, invSqrtHeadDim);
    }

    private void SingleAttentionAndMlp(
        float* qkvMlp,
        GgufTensorInfo qNorm, GgufTensorInfo kNorm,
        float* ropeCos, float* ropeSin,
        int numTokens,
        float* attnOutMlp)
    {
        float invSqrtHeadDim = 1.0f / MathF.Sqrt(HeadDim);
        float* qNormScale = (float*)_gguf.GetTensorPointer(qNorm);
        float* kNormScale = (float*)_gguf.GetTensorPointer(kNorm);

        EnsureCpuAttnBuffers(numTokens);
        float* qAll = _cpuAttnQ;
        float* kAll = _cpuAttnK;
        float* vAll = _cpuAttnV;

        for (int t = 0; t < numTokens; t++)
        {
            float* row = qkvMlp + (long)t * 21504;
            float* qDst = qAll + (long)t * HiddenDim;
            float* kDst = kAll + (long)t * HiddenDim;
            float* vDst = vAll + (long)t * HiddenDim;
            Buffer.MemoryCopy(row + 6144, vDst, HiddenDim * sizeof(float), HiddenDim * sizeof(float));

            for (int h = 0; h < NumHeads; h++)
            {
                ApplyRMSNormHead(row + h * HeadDim, qDst + h * HeadDim, qNormScale);
                ApplyRMSNormHead(row + 3072 + h * HeadDim, kDst + h * HeadDim, kNormScale);
            }

            float* c = ropeCos + (long)t * 64;
            float* s = ropeSin + (long)t * 64;
            for (int h = 0; h < NumHeads; h++)
            {
                RotateHead(qDst + h * HeadDim, c, s);
                RotateHead(kDst + h * HeadDim, c, s);
            }
        }

        // Multi-head Tiled Online-Softmax Attention -> attnOutMlp[:, 0..3071]
        RunTiledOnlineAttentionCpu(qAll, kAll, vAll, attnOutMlp, numTokens, outStride: 15360, invSqrtHeadDim);

        // Fused MLP activation: copy activated MLP (12288) to position [3072..15359]
        nint qkvMlpPtr = (nint)qkvMlp;
        nint attnOutMlpPtr = (nint)attnOutMlp;

        Parallel.For(0, numTokens, t =>
        {
            float* mlpSrc = (float*)qkvMlpPtr + (long)t * 21504 + 9216;
            float* mlpDst = (float*)attnOutMlpPtr + (long)t * 15360 + 3072;
            ApplyGelu(mlpSrc, 12288);
            Buffer.MemoryCopy(mlpSrc, mlpDst, 12288 * sizeof(float), 12288 * sizeof(float));
        });
    }

    private static void RunTiledOnlineAttentionCpu(
        float* qAll, float* kAll, float* vAll, float* outBuf,
        int numTokens, int outStride, float invSqrtHeadDim)
    {
        const int blockCols = 64;
        nint qPtr = (nint)qAll;
        nint kPtr = (nint)kAll;
        nint vPtr = (nint)vAll;
        nint outPtr = (nint)outBuf;

        Parallel.For(0, NumHeads, h =>
        {
            float* pQ = (float*)qPtr;
            float* pK = (float*)kPtr;
            float* pV = (float*)vPtr;
            float* pOut = (float*)outPtr;

            int headOffset = h * HeadDim;
            float* blockScores = stackalloc float[blockCols];

            for (int i = 0; i < numTokens; i++)
            {
                float* qRow = pQ + (long)i * HiddenDim + headOffset;
                float* outRow = pOut + (long)i * outStride + headOffset;
                for (int d = 0; d < HeadDim; d++) outRow[d] = 0f;

                float m = float.NegativeInfinity;
                float l = 0f;

                for (int j0 = 0; j0 < numTokens; j0 += blockCols)
                {
                    int jEnd = Math.Min(j0 + blockCols, numTokens);
                    int len = jEnd - j0;

                    float blockMax = float.NegativeInfinity;
                    for (int jj = 0; jj < len; jj++)
                    {
                        float* kRow = pK + (long)(j0 + jj) * HiddenDim + headOffset;
                        float sc = DotHead(qRow, kRow) * invSqrtHeadDim;
                        blockScores[jj] = sc;
                        if (sc > blockMax) blockMax = sc;
                    }

                    float mNew = MathF.Max(m, blockMax);
                    float alpha = m == float.NegativeInfinity ? 0f : MathF.Exp(m - mNew);
                    if (alpha != 1f && l > 0f)
                    {
                        ScaleHead(outRow, alpha);
                    }
                    l *= alpha;
                    m = mNew;

                    for (int jj = 0; jj < len; jj++)
                    {
                        float w = MathF.Exp(blockScores[jj] - m);
                        l += w;
                        float* vRow = pV + (long)(j0 + jj) * HiddenDim + headOffset;
                        AccumulateHead(outRow, vRow, w);
                    }
                }

                float invL = 1.0f / MathF.Max(l, 1e-12f);
                ScaleHead(outRow, invL);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotHead(float* a, float* b)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var vSum0 = Vector512<float>.Zero;
            var vSum1 = Vector512<float>.Zero;
            for (int d = 0; d < HeadDim; d += 32)
            {
                vSum0 = Vector512.FusedMultiplyAdd(Vector512.Load(a + d), Vector512.Load(b + d), vSum0);
                vSum1 = Vector512.FusedMultiplyAdd(Vector512.Load(a + d + 16), Vector512.Load(b + d + 16), vSum1);
            }
            return Vector512.Sum(vSum0 + vSum1);
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var vSum0 = Vector256<float>.Zero;
            var vSum1 = Vector256<float>.Zero;
            for (int d = 0; d < HeadDim; d += 16)
            {
                vSum0 = Vector256.FusedMultiplyAdd(Vector256.Load(a + d), Vector256.Load(b + d), vSum0);
                vSum1 = Vector256.FusedMultiplyAdd(Vector256.Load(a + d + 8), Vector256.Load(b + d + 8), vSum1);
            }
            return Vector256.Sum(vSum0 + vSum1);
        }
        float dot = 0f;
        for (int d = 0; d < HeadDim; d++) dot += a[d] * b[d];
        return dot;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateHead(float* dst, float* v, float w)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var vw = Vector512.Create(w);
            for (int d = 0; d < HeadDim; d += 16)
            {
                Vector512.FusedMultiplyAdd(vw, Vector512.Load(v + d), Vector512.Load(dst + d)).Store(dst + d);
            }
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var vw = Vector256.Create(w);
            for (int d = 0; d < HeadDim; d += 8)
            {
                Vector256.FusedMultiplyAdd(vw, Vector256.Load(v + d), Vector256.Load(dst + d)).Store(dst + d);
            }
            return;
        }
        for (int d = 0; d < HeadDim; d++) dst[d] += w * v[d];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleHead(float* dst, float s)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var vs = Vector512.Create(s);
            for (int d = 0; d < HeadDim; d += 16)
                (Vector512.Load(dst + d) * vs).Store(dst + d);
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var vs = Vector256.Create(s);
            for (int d = 0; d < HeadDim; d += 8)
                (Vector256.Load(dst + d) * vs).Store(dst + d);
            return;
        }
        for (int d = 0; d < HeadDim; d++) dst[d] *= s;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyRMSNormHead(float* src, float* dst, float* scale)
    {
        float sumSq;
        if (Vector512.IsHardwareAccelerated)
        {
            var vSq = Vector512<float>.Zero;
            for (int i = 0; i < HeadDim; i += 16)
            {
                var v = Vector512.Load(src + i);
                vSq = Vector512.FusedMultiplyAdd(v, v, vSq);
            }
            sumSq = Vector512.Sum(vSq);
            float invRms = 1.0f / MathF.Sqrt(sumSq / HeadDim + 1e-6f);
            var vInv = Vector512.Create(invRms);
            for (int i = 0; i < HeadDim; i += 16)
                (Vector512.Load(src + i) * vInv * Vector512.Load(scale + i)).Store(dst + i);
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var vSq = Vector256<float>.Zero;
            for (int i = 0; i < HeadDim; i += 8)
            {
                var v = Vector256.Load(src + i);
                vSq = Vector256.FusedMultiplyAdd(v, v, vSq);
            }
            sumSq = Vector256.Sum(vSq);
            float invRms = 1.0f / MathF.Sqrt(sumSq / HeadDim + 1e-6f);
            var vInv = Vector256.Create(invRms);
            for (int i = 0; i < HeadDim; i += 8)
                (Vector256.Load(src + i) * vInv * Vector256.Load(scale + i)).Store(dst + i);
            return;
        }

        sumSq = 0f;
        for (int i = 0; i < HeadDim; i++) sumSq += src[i] * src[i];
        float invRmsScalar = 1.0f / MathF.Sqrt(sumSq / HeadDim + 1e-6f);
        for (int i = 0; i < HeadDim; i++) dst[i] = src[i] * invRmsScalar * scale[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RotateHead(float* vec, float* cos, float* sin)
    {
        for (int i = 0; i < 64; i++)
        {
            float v0 = vec[2 * i];
            float v1 = vec[2 * i + 1];
            float c = cos[i];
            float s = sin[i];
            vec[2 * i] = v0 * c - v1 * s;
            vec[2 * i + 1] = v0 * s + v1 * c;
        }
    }

    private void DispatchLinearVec(GgufTensorInfo w, GgufTensorInfo b, float* x, float* y)
    {
        byte* wPtr = _gguf.GetTensorPointer(w);
        float* bPtr = (float*)_gguf.GetTensorPointer(b);
        int nCols = (int)w.Dimensions[0];
        int nRows = (int)w.Dimensions[1];

        QuantKernels.MatVecMul(w.Type, wPtr, x, y, nCols, nRows);
        for (int i = 0; i < nRows; i++) y[i] += bPtr[i];
    }
}
