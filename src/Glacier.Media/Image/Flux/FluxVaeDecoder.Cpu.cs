namespace Glacier.Media.Image.Flux;

using System;
using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Quant;

public unsafe sealed partial class FluxVaeDecoder
{
    private void DecodeCpu(ReadOnlySpan<float> latents, int latentH, int latentW, Span<byte> outputRgb)
    {
        // For canvases larger than 64x64 latent (> 512x512 image), automatically use FP32 raised-cosine
        // tiled decoding so peak CPU activation memory stays tightly bounded.
        if (latentH > 64 || latentW > 64)
        {
            DecodeTiledCpu(latents, latentH, latentW, outputRgb, maxTileLatent: 64, minOverlapLatent: 8);
            return;
        }

        int targetH = latentH * 8;
        int targetW = latentW * 8;
        int planarLen = checked(3 * targetH * targetW);
        float[] planarRgb = ArrayPool<float>.Shared.Rent(planarLen);
        try
        {
            DecodeCpuPlanarFloat(latents, latentH, latentW, planarRgb.AsSpan(0, planarLen));
            ConvertPlanarFloatToRgb24(planarRgb.AsSpan(0, planarLen), outputRgb, targetH, targetW);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(planarRgb);
        }
    }

    /// <summary>
    /// Explicitly runs FP32 raised-cosine spatial tiled VAE decoding on CPU using
    /// <see cref="SpatialTileBlender"/> and pooled ping-pong activation buffers.
    /// Useful for high-resolution CPU decoding or tiled-vs-untiled parity verification.
    /// </summary>
    public void DecodeTiledCpu(
        ReadOnlySpan<float> latents,
        int latentH,
        int latentW,
        Span<byte> outputRgb,
        int maxTileLatent = 64,
        int minOverlapLatent = 8)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (latentH <= 0) throw new ArgumentOutOfRangeException(nameof(latentH));
        if (latentW <= 0) throw new ArgumentOutOfRangeException(nameof(latentW));

        int requiredLatents = checked(16 * latentH * latentW);
        if (latents.Length < requiredLatents)
            throw new ArgumentException($"Latent buffer too small: {latents.Length} < {requiredLatents}.", nameof(latents));

        int targetH = checked(latentH * 8);
        int targetW = checked(latentW * 8);
        int requiredBytes = checked(targetH * targetW * 3);
        if (outputRgb.Length < requiredBytes)
            throw new ArgumentException($"Output buffer too small: {outputRgb.Length} < {requiredBytes}.", nameof(outputRgb));

        TileSlice[] ySlices = SpatialTileBlender.ComputeTileSlices(latentH, maxTileLatent, minOverlapLatent);
        TileSlice[] xSlices = SpatialTileBlender.ComputeTileSlices(latentW, maxTileLatent, minOverlapLatent);

        if (ySlices.Length == 1 && xSlices.Length == 1)
        {
            int planarLen = checked(3 * targetH * targetW);
            float[] planarRgb = ArrayPool<float>.Shared.Rent(planarLen);
            try
            {
                DecodeCpuPlanarFloat(latents, latentH, latentW, planarRgb.AsSpan(0, planarLen));
                ConvertPlanarFloatToRgb24(planarRgb.AsSpan(0, planarLen), outputRgb, targetH, targetW);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(planarRgb);
            }
            return;
        }

        int totalTiles = ySlices.Length * xSlices.Length;
        GlacierDiagnostics.LogInformation(
            $"[FLUX VAE] Tiled FP32 CPU VAE Decoding active: {xSlices.Length}x{ySlices.Length} ({totalTiles} tiles) for {targetW}x{targetH} canvas...");

        int canvasPlanarLen = checked(3 * targetH * targetW);
        int canvasWeightLen = checked(targetH * targetW);
        float[] canvasPlanarAccum = ArrayPool<float>.Shared.Rent(canvasPlanarLen);
        float[] canvasWeightAccum = ArrayPool<float>.Shared.Rent(canvasWeightLen);

        try
        {
            canvasPlanarAccum.AsSpan(0, canvasPlanarLen).Clear();
            canvasWeightAccum.AsSpan(0, canvasWeightLen).Clear();

            var sw = Stopwatch.StartNew();
            int tileIdx = 0;

            for (int yi = 0; yi < ySlices.Length; yi++)
            {
                TileSlice ys = ySlices[yi];
                int sliceH = ys.Length;
                int tilePixelH = sliceH * 8;

                for (int xi = 0; xi < xSlices.Length; xi++)
                {
                    TileSlice xs = xSlices[xi];
                    tileIdx++;
                    int sliceW = xs.Length;
                    int tilePixelW = sliceW * 8;

                    int subLatentLen = checked(16 * sliceH * sliceW);
                    int tilePlanarLen = checked(3 * tilePixelH * tilePixelW);
                    float[] subLatent = ArrayPool<float>.Shared.Rent(subLatentLen);
                    float[] tilePlanarFloat = ArrayPool<float>.Shared.Rent(tilePlanarLen);

                    try
                    {
                        for (int c = 0; c < 16; c++)
                        {
                            int srcChan = c * latentH * latentW;
                            int dstChan = c * sliceH * sliceW;
                            for (int y = 0; y < sliceH; y++)
                            {
                                int srcOffset = srcChan + (ys.Start + y) * latentW + xs.Start;
                                int dstOffset = dstChan + y * sliceW;
                                latents.Slice(srcOffset, sliceW).CopyTo(subLatent.AsSpan(dstOffset, sliceW));
                            }
                        }

                        DecodeCpuPlanarFloat(subLatent.AsSpan(0, subLatentLen), sliceH, sliceW, tilePlanarFloat.AsSpan(0, tilePlanarLen));

                        SpatialTileBlender.AccumulatePlanarFloatTile(
                            tilePlanarRgb: tilePlanarFloat.AsSpan(0, tilePlanarLen),
                            tileY: ys.Start * 8,
                            tileX: xs.Start * 8,
                            tileH: tilePixelH,
                            tileW: tilePixelW,
                            overlapTop: ys.OverlapStart * 8,
                            overlapBottom: ys.OverlapEnd * 8,
                            overlapLeft: xs.OverlapStart * 8,
                            overlapRight: xs.OverlapEnd * 8,
                            canvasPlanarRgbAccum: canvasPlanarAccum.AsSpan(0, canvasPlanarLen),
                            canvasWeightAccum: canvasWeightAccum.AsSpan(0, canvasWeightLen),
                            canvasH: targetH,
                            canvasW: targetW);
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(subLatent);
                        ArrayPool<float>.Shared.Return(tilePlanarFloat);
                    }
                }
            }

            SpatialTileBlender.FinalizePlanarFloatToRgb24(
                canvasPlanarAccum.AsSpan(0, canvasPlanarLen),
                canvasWeightAccum.AsSpan(0, canvasWeightLen),
                outputRgb,
                targetH,
                targetW);

            sw.Stop();
            GlacierDiagnostics.LogInformation(
                $"[FLUX VAE] Tiled FP32 CPU VAE decode complete: {tileIdx} tiles in {sw.ElapsedMilliseconds} ms");
        }
        finally
        {
            ArrayPool<float>.Shared.Return(canvasPlanarAccum);
            ArrayPool<float>.Shared.Return(canvasWeightAccum);
        }
    }

    private void DecodeCpuPlanarFloat(ReadOnlySpan<float> latents, int latentH, int latentW, Span<float> outputPlanarRgb)
    {
        const int inC = 16;
        int spatialSize = latentH * latentW;
        int latentCount = checked(inC * spatialSize);

        int curH = latentH;
        int curW = latentW;
        int midCount = checked(512 * curH * curW);

        float[] currentFeat = ArrayPool<float>.Shared.Rent(midCount);
        try
        {
            // Step 0 + 1: Shift/scale latents and run decoder.conv_in (16 -> 512, 3x3)
            float[] scaledLatents = ArrayPool<float>.Shared.Rent(latentCount);
            try
            {
                fixed (float* pDst = scaledLatents)
                fixed (float* pSrc = latents)
                fixed (float* pA = currentFeat)
                {
                    float invScale = 1.0f / ScaleFactor;
                    int i = 0;
                    if (Vector512.IsHardwareAccelerated && latentCount >= 16)
                    {
                        var vInvScale = Vector512.Create(invScale);
                        var vShift = Vector512.Create(ShiftFactor);
                        for (; i <= latentCount - 16; i += 16)
                            Vector512.FusedMultiplyAdd(Vector512.Load(pSrc + i), vInvScale, vShift).Store(pDst + i);
                    }
                    if (Vector256.IsHardwareAccelerated && i <= latentCount - 8)
                    {
                        var vInvScale = Vector256.Create(invScale);
                        var vShift = Vector256.Create(ShiftFactor);
                        for (; i <= latentCount - 8; i += 8)
                            Vector256.FusedMultiplyAdd(Vector256.Load(pSrc + i), vInvScale, vShift).Store(pDst + i);
                    }
                    for (; i < latentCount; i++)
                    {
                        pDst[i] = (pSrc[i] * invScale) + ShiftFactor;
                    }

                    Conv3x3(pDst, pA, 16, 512, curH, curW, GetWeight("decoder.conv_in.weight"), GetWeight("decoder.conv_in.bias"));
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scaledLatents);
            }

            // Step 2-4: Mid blocks ping-pong (currentFeat <-> midBuf)
            float[] midBuf = ArrayPool<float>.Shared.Rent(midCount);
            try
            {
                fixed (float* pA = currentFeat)
                fixed (float* pB = midBuf)
                {
                    ResNetBlock(pA, pB, 512, 512, curH, curW, "decoder.mid.block_1");
                    SelfAttention(pB, pA, 512, curH, curW, "decoder.mid.attn_1");
                    ResNetBlock(pA, pB, 512, 512, curH, curW, "decoder.mid.block_2");
                }

                // Swap ownership: midBuf holds active output, return old currentFeat
                ArrayPool<float>.Shared.Return(currentFeat);
                currentFeat = midBuf;
                midBuf = null!;
            }
            finally
            {
                if (midBuf != null)
                    ArrayPool<float>.Shared.Return(midBuf);
            }

            // Step 5: Up-blocks (up.3 -> up.2 -> up.1 -> up.0) with pooled ping-pong ownership transfer
            currentFeat = RunUpStagePooled(currentFeat, 512, 512, ref curH, ref curW, "decoder.up.3", hasUpsample: true);
            currentFeat = RunUpStagePooled(currentFeat, 512, 512, ref curH, ref curW, "decoder.up.2", hasUpsample: true);
            currentFeat = RunUpStagePooled(currentFeat, 512, 256, ref curH, ref curW, "decoder.up.1", hasUpsample: true);
            currentFeat = RunUpStagePooled(currentFeat, 256, 128, ref curH, ref curW, "decoder.up.0", hasUpsample: false);

            // Step 6 & 7: decoder.norm_out (GroupNorm 32, 128) + SiLU + decoder.conv_out (128 -> 3)
            int finalCount = checked(128 * curH * curW);
            float[] finalNorm = ArrayPool<float>.Shared.Rent(finalCount);
            try
            {
                fixed (float* pIn = currentFeat)
                fixed (float* pNorm = finalNorm)
                fixed (float* pRgbF = outputPlanarRgb)
                {
                    GroupNorm(pIn, pNorm, 128, curH, curW, 32, GetWeight("decoder.norm_out.weight"), GetWeight("decoder.norm_out.bias"));
                    SiLU(pNorm, finalCount);
                    Conv3x3(pNorm, pRgbF, 128, 3, curH, curW, GetWeight("decoder.conv_out.weight"), GetWeight("decoder.conv_out.bias"));
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(finalNorm);
            }
        }
        finally
        {
            if (currentFeat != null)
                ArrayPool<float>.Shared.Return(currentFeat);
        }
    }

    private static void ConvertPlanarFloatToRgb24(ReadOnlySpan<float> planarRgb, Span<byte> outputRgb, int height, int width)
    {
        int planeSize = height * width;
        fixed (float* pRgbF = planarRgb)
        fixed (byte* pOut = outputRgb)
        {
            nint rgbPtr = (nint)pRgbF;
            nint outPtr = (nint)pOut;

            Parallel.For(0, height, y =>
            {
                float* pRgbLocal = (float*)rgbPtr;
                byte* pOutLocal = (byte*)outPtr;

                for (int x = 0; x < width; x++)
                {
                    int srcIdx = y * width + x;
                    int dstIdx = srcIdx * 3;

                    float r = pRgbLocal[srcIdx];
                    float g = pRgbLocal[planeSize + srcIdx];
                    float b = pRgbLocal[2 * planeSize + srcIdx];

                    int ir = (int)((r * 0.5f + 0.5f) * 255.0f + 0.5f);
                    int ig = (int)((g * 0.5f + 0.5f) * 255.0f + 0.5f);
                    int ib = (int)((b * 0.5f + 0.5f) * 255.0f + 0.5f);

                    pOutLocal[dstIdx]     = (byte)(ir < 0 ? 0 : (ir > 255 ? 255 : ir));
                    pOutLocal[dstIdx + 1] = (byte)(ig < 0 ? 0 : (ig > 255 ? 255 : ig));
                    pOutLocal[dstIdx + 2] = (byte)(ib < 0 ? 0 : (ib > 255 ? 255 : ib));
                }
            });
        }
    }

    private float[] RunUpStagePooled(float[] inputOwned, int inC, int outC, ref int h, ref int w, string prefix, bool hasUpsample)
    {
        int curC = inC;
        float[] cur = inputOwned;

        try
        {
            // 3 ResNet blocks per up stage
            for (int b = 0; b < 3; b++)
            {
                string blockPrefix = $"{prefix}.block.{b}";
                int bInC = (b == 0) ? curC : outC;
                int bOutC = outC;

                float[] next = ArrayPool<float>.Shared.Rent(checked(bOutC * h * w));
                try
                {
                    fixed (float* pSrc = cur)
                    fixed (float* pDst = next)
                    {
                        ResNetBlock(pSrc, pDst, bInC, bOutC, h, w, blockPrefix);
                    }
                }
                catch
                {
                    ArrayPool<float>.Shared.Return(next);
                    throw;
                }

                ArrayPool<float>.Shared.Return(cur);
                cur = next;
                curC = bOutC;
            }

            if (hasUpsample)
            {
                int newH = h * 2;
                int newW = w * 2;
                int upLen = checked(curC * newH * newW);

                float[] upsampled = ArrayPool<float>.Shared.Rent(upLen);
                try
                {
                    fixed (float* pSrc = cur)
                    fixed (float* pDst = upsampled)
                    {
                        Upsample2x(pSrc, pDst, curC, h, w);
                    }
                }
                catch
                {
                    ArrayPool<float>.Shared.Return(upsampled);
                    throw;
                }

                ArrayPool<float>.Shared.Return(cur);
                cur = upsampled;

                float[] convOut = ArrayPool<float>.Shared.Rent(upLen);
                try
                {
                    fixed (float* pUp = cur)
                    fixed (float* pOut = convOut)
                    {
                        Conv3x3(pUp, pOut, curC, curC, newH, newW, GetWeight($"{prefix}.upsample.conv.weight"), GetWeight($"{prefix}.upsample.conv.bias"));
                    }
                }
                catch
                {
                    ArrayPool<float>.Shared.Return(convOut);
                    throw;
                }

                ArrayPool<float>.Shared.Return(cur);
                cur = convOut;
                h = newH;
                w = newW;
            }

            float[] result = cur;
            cur = null!;
            return result;
        }
        finally
        {
            if (cur != null)
                ArrayPool<float>.Shared.Return(cur);
        }
    }

    private void ResNetBlock(float* src, float* dst, int inC, int outC, int h, int w, string prefix)
    {
        int spatial = h * w;
        int inElems = checked(inC * spatial);
        int outElems = checked(outC * spatial);

        float[] norm1Buf = ArrayPool<float>.Shared.Rent(inElems);
        float[] conv1Buf = ArrayPool<float>.Shared.Rent(outElems);
        float[] norm2Buf = ArrayPool<float>.Shared.Rent(outElems);

        try
        {
            fixed (float* pNorm1 = norm1Buf)
            fixed (float* pConv1 = conv1Buf)
            fixed (float* pNorm2 = norm2Buf)
            {
                // 1. norm1 (GroupNorm 32, inC) + SiLU
                GroupNorm(src, pNorm1, inC, h, w, 32, GetWeight($"{prefix}.norm1.weight"), GetWeight($"{prefix}.norm1.bias"));
                SiLU(pNorm1, inElems);

                // 2. conv1 (inC -> outC, 3x3)
                Conv3x3(pNorm1, pConv1, inC, outC, h, w, GetWeight($"{prefix}.conv1.weight"), GetWeight($"{prefix}.conv1.bias"));

                // 3. norm2 (GroupNorm 32, outC) + SiLU
                GroupNorm(pConv1, pNorm2, outC, h, w, 32, GetWeight($"{prefix}.norm2.weight"), GetWeight($"{prefix}.norm2.bias"));
                SiLU(pNorm2, outElems);

                // 4. conv2 (outC -> outC, 3x3) into dst
                Conv3x3(pNorm2, dst, outC, outC, h, w, GetWeight($"{prefix}.conv2.weight"), GetWeight($"{prefix}.conv2.bias"));

                // 5. Residual addition: dst += (nin_shortcut(src) or src)
                if (inC != outC && HasTensor($"{prefix}.nin_shortcut.weight"))
                {
                    // Reuse conv1Buf as shortcut scratch (both have size outElems)
                    Conv1x1(src, pConv1, inC, outC, h, w, GetWeight($"{prefix}.nin_shortcut.weight"), GetWeight($"{prefix}.nin_shortcut.bias"));
                    AddInPlaceSimd(dst, pConv1, outElems);
                }
                else
                {
                    AddInPlaceSimd(dst, src, outElems);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(norm1Buf);
            ArrayPool<float>.Shared.Return(conv1Buf);
            ArrayPool<float>.Shared.Return(norm2Buf);
        }
    }

    private void SelfAttention(float* src, float* dst, int channels, int h, int w, string prefix)
    {
        int spatial = h * w;
        int total = checked(channels * spatial);

        float[] normBuf = ArrayPool<float>.Shared.Rent(total);
        float[] normT = ArrayPool<float>.Shared.Rent(total);
        float[] qT = ArrayPool<float>.Shared.Rent(total);
        float[] kT = ArrayPool<float>.Shared.Rent(total);
        float[] vT = ArrayPool<float>.Shared.Rent(total);
        float[] attnT = ArrayPool<float>.Shared.Rent(total);

        try
        {
            fixed (float* pNorm = normBuf)
            fixed (float* pNormT = normT)
            fixed (float* pQT = qT)
            fixed (float* pKT = kT)
            fixed (float* pVT = vT)
            fixed (float* pAttnT = attnT)
            {
                // 1. GroupNorm + single transpose [C, spatial] -> [spatial, C]
                GroupNorm(src, pNorm, channels, h, w, 32, GetWeight($"{prefix}.norm.weight"), GetWeight($"{prefix}.norm.bias"));
                FluxVaeEncoder.TransposePlanarToInterleaved(pNorm, pNormT, channels, spatial);

                // 2. Q, K, V projections via cache-blocked AVX-512/AVX2 SgemmNT
                QuantKernels.SgemmNT(pNormT, GetWeight($"{prefix}.q.weight"), pQT, spatial, channels, channels, GetWeight($"{prefix}.q.bias"), accumulate: false);
                QuantKernels.SgemmNT(pNormT, GetWeight($"{prefix}.k.weight"), pKT, spatial, channels, channels, GetWeight($"{prefix}.k.bias"), accumulate: false);
                QuantKernels.SgemmNT(pNormT, GetWeight($"{prefix}.v.weight"), pVT, spatial, channels, channels, GetWeight($"{prefix}.v.bias"), accumulate: false);

                // 3. Contiguous AVX-512 scaled dot-product attention in [spatial, C] layout
                float scale = 1.0f / MathF.Sqrt(channels);
                nint qPtr = (nint)pQT;
                nint kPtr = (nint)pKT;
                nint vPtr = (nint)pVT;
                nint attnPtr = (nint)pAttnT;

                Parallel.For(0, spatial, i =>
                {
                    float* qRow = (float*)qPtr + (nint)i * channels;
                    float* kBase = (float*)kPtr;
                    float* vBase = (float*)vPtr;
                    float* outRow = (float*)attnPtr + (nint)i * channels;

                    float[] scoresArr = ArrayPool<float>.Shared.Rent(spatial);
                    try
                    {
                        fixed (float* pScores = scoresArr)
                        {
                            float maxScore = float.NegativeInfinity;
                            for (int j = 0; j < spatial; j++)
                            {
                                float dot = DotPtr(qRow, kBase + (nint)j * channels, channels) * scale;
                                pScores[j] = dot;
                                if (dot > maxScore) maxScore = dot;
                            }

                            float sumExp = 0.0f;
                            for (int j = 0; j < spatial; j++)
                            {
                                float exp = MathF.Exp(pScores[j] - maxScore);
                                pScores[j] = exp;
                                sumExp += exp;
                            }
                            float invSum = 1.0f / MathF.Max(sumExp, 1e-12f);
                            ScaleInPlaceSimd(pScores, spatial, invSum);

                            new Span<float>(outRow, channels).Clear();
                            for (int j = 0; j < spatial; j++)
                            {
                                FluxVaeEncoder.AxpyPtrSimd(outRow, vBase + (nint)j * channels, pScores[j], channels);
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(scoresArr);
                    }
                });

                // 4. proj_out via SgemmNT (reusing normT) + single transpose back to [C, spatial]
                QuantKernels.SgemmNT(pAttnT, GetWeight($"{prefix}.proj_out.weight"), pNormT, spatial, channels, channels, GetWeight($"{prefix}.proj_out.bias"), accumulate: false);
                FluxVaeEncoder.TransposeInterleavedToPlanar(pNormT, dst, spatial, channels);

                // 5. Residual add: dst += src
                AddInPlaceSimd(dst, src, total);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(normBuf);
            ArrayPool<float>.Shared.Return(normT);
            ArrayPool<float>.Shared.Return(qT);
            ArrayPool<float>.Shared.Return(kT);
            ArrayPool<float>.Shared.Return(vT);
            ArrayPool<float>.Shared.Return(attnT);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInPlaceSimd(float* dst, float* src, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            for (; i <= count - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        for (; i < count; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleInPlaceSimd(float* data, int count, float scale)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            var vS = Vector512.Create(scale);
            for (; i <= count - 16; i += 16)
                (Vector512.Load(data + i) * vS).Store(data + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            var vS = Vector256.Create(scale);
            for (; i <= count - 8; i += 8)
                (Vector256.Load(data + i) * vS).Store(data + i);
        }
        for (; i < count; i++) data[i] *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotPtr(float* pA, float* pB, int length)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16)
                acc = Vector512.FusedMultiplyAdd(Vector512.Load(pA + i), Vector512.Load(pB + i), acc);
            sum += Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8)
                acc = Vector256.FusedMultiplyAdd(Vector256.Load(pA + i), Vector256.Load(pB + i), acc);
            sum += Vector256.Sum(acc);
        }
        for (; i < length; i++) sum += pA[i] * pB[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GroupNorm(float* src, float* dst, int channels, int h, int w, int groups, float* weight, float* bias)
    {
        int channelsPerGroup = channels / groups;
        int spatial = h * w;
        int groupSpatial = channelsPerGroup * spatial;

        Parallel.For(0, groups, g =>
        {
            double sum = 0.0;
            double sumSq = 0.0;

            for (int c = 0; c < channelsPerGroup; c++)
            {
                int fullC = g * channelsPerGroup + c;
                float* pC = src + (nint)fullC * spatial;
                int i = 0;
                if (Vector512.IsHardwareAccelerated && spatial >= 16)
                {
                    var vSum = Vector512<float>.Zero;
                    var vSq = Vector512<float>.Zero;
                    for (; i <= spatial - 16; i += 16)
                    {
                        var v = Vector512.Load(pC + i);
                        vSum += v;
                        vSq = Vector512.FusedMultiplyAdd(v, v, vSq);
                    }
                    sum += Vector512.Sum(vSum);
                    sumSq += Vector512.Sum(vSq);
                }
                if (Vector256.IsHardwareAccelerated && i <= spatial - 8)
                {
                    var vSum = Vector256<float>.Zero;
                    var vSq = Vector256<float>.Zero;
                    for (; i <= spatial - 8; i += 8)
                    {
                        var v = Vector256.Load(pC + i);
                        vSum += v;
                        vSq = Vector256.FusedMultiplyAdd(v, v, vSq);
                    }
                    sum += Vector256.Sum(vSum);
                    sumSq += Vector256.Sum(vSq);
                }
                for (; i < spatial; i++)
                {
                    float v = pC[i];
                    sum += v;
                    sumSq += v * v;
                }
            }

            float mean = (float)(sum / groupSpatial);
            float variance = MathF.Max(0.0f, (float)(sumSq / groupSpatial) - (mean * mean));
            float invStd = 1.0f / MathF.Sqrt(variance + 1e-6f);

            for (int c = 0; c < channelsPerGroup; c++)
            {
                int fullC = g * channelsPerGroup + c;
                float scale = invStd * weight[fullC];
                float shift = bias[fullC] - mean * scale;
                float* pSrcC = src + (nint)fullC * spatial;
                float* pDstC = dst + (nint)fullC * spatial;

                int i = 0;
                if (Vector512.IsHardwareAccelerated && spatial >= 16)
                {
                    var vScale = Vector512.Create(scale);
                    var vShift = Vector512.Create(shift);
                    for (; i <= spatial - 16; i += 16)
                        Vector512.FusedMultiplyAdd(Vector512.Load(pSrcC + i), vScale, vShift).Store(pDstC + i);
                }
                if (Vector256.IsHardwareAccelerated && i <= spatial - 8)
                {
                    var vScale = Vector256.Create(scale);
                    var vShift = Vector256.Create(shift);
                    for (; i <= spatial - 8; i += 8)
                        Vector256.FusedMultiplyAdd(Vector256.Load(pSrcC + i), vScale, vShift).Store(pDstC + i);
                }
                for (; i < spatial; i++)
                {
                    pDstC[i] = pSrcC[i] * scale + shift;
                }
            }
        });
    }

    private static void SiLU(float* data, int length)
    {
        int chunks = (length + 1023) / 1024;
        Parallel.For(0, chunks, chunk =>
        {
            int start = chunk * 1024;
            int end = Math.Min(start + 1024, length);
            for (int i = start; i < end; i++)
            {
                float x = data[i];
                data[i] = x / (1.0f + MathF.Exp(-x));
            }
        });
    }

    private static void Upsample2x(float* src, float* dst, int channels, int inH, int inW)
    {
        int outH = inH * 2;
        int outW = inW * 2;

        Parallel.For(0, channels, c =>
        {
            float* pSrc = src + (nint)c * (inH * inW);
            float* pDst = dst + (nint)c * (outH * outW);

            for (int y = 0; y < inH; y++)
            {
                float* sRow = pSrc + (nint)y * inW;
                float* dRow0 = pDst + (nint)(y * 2) * outW;
                float* dRow1 = dRow0 + outW;

                for (int x = 0; x < inW; x++)
                {
                    float val = sRow[x];
                    int ox = x * 2;
                    dRow0[ox] = val;
                    dRow0[ox + 1] = val;
                    dRow1[ox] = val;
                    dRow1[ox + 1] = val;
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv1x1(float* src, float* dst, int inC, int outC, int h, int w, float* weight, float* bias)
        => FluxVaeEncoder.Conv1x1Sgemm(src, dst, inC, outC, h, w, weight, bias);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv3x3(float* src, float* dst, int inC, int outC, int h, int w, float* weight, float* bias)
        => FluxVaeEncoder.Conv3x3Sgemm(src, dst, inC, outC, h, w, weight, bias);
}
