namespace Glacier.Media.Image.Flux;

using System;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

public sealed unsafe partial class FluxDiT
{
    private void ExecuteDoubleBlocksGpu(
        float* txtTokens, float* imgTokens,
        int numTxtTokens, int numImgTokens,
        float* ropeCos, float* ropeSin,
        bool useForecaster,
        DiTStepForecaster? stepForecaster,
        int forecasterStreamIndex,
        int forecasterStepIndex,
        float timestep,
        out bool skippedRemainingBlocks)
    {
        skippedRemainingBlocks = false;
        int numTotalTokens = numTxtTokens + numImgTokens;
        EnsureGpuActivationBuffers(numTotalTokens);
        _gpu!.MakeCurrent();

        nuint singleStreamBytes = (nuint)((long)numTotalTokens * HiddenDim * sizeof(float));
        nuint txtBytes = (nuint)((long)numTxtTokens * HiddenDim * sizeof(float));
        nuint imgBytes = (nuint)((long)numImgTokens * HiddenDim * sizeof(float));

        // Upload tokens to GPU once at the start of block 0
        _gpu.CopyToDevice(_dSingleStream, (IntPtr)txtTokens, singleStreamBytes);

        IntPtr dTxtTokens = _dSingleStream;
        IntPtr dImgTokens = _dSingleStream + (nint)txtBytes;

        IntPtr dNormBufTxt = _dNormBuf;
        IntPtr dNormBufImg = _dNormBuf + (nint)txtBytes;

        nuint txtQkvBytes = (nuint)((long)numTxtTokens * 9216 * sizeof(float));
        IntPtr dTxtQkv = _dQkvMlpBuf;
        IntPtr dImgQkv = _dQkvMlpBuf + (nint)txtQkvBytes;

        int stride = 9216;
        int nHeads = NumHeads;
        int headDim = HeadDim;
        int dim = HiddenDim;
        float attnScale = 1.0f / MathF.Sqrt(HeadDim);

        int localNumTxt = numTxtTokens;
        int localNumImg = numImgTokens;
        int localNumTotal = numTotalTokens;
        int txtOffset = 0;
        int imgOffset = numTxtTokens;

        IntPtr dQ = _dQ;
        IntPtr dK = _dK;
        IntPtr dV = _dV;
        IntPtr dRopeCos = _dRopeCos;
        IntPtr dRopeSin = _dRopeSin;
        IntPtr dAttnOut = _dAttnOut;
        IntPtr dQkvMlpBuf = _dQkvMlpBuf;

        void** pAdaTxtArgs = stackalloc void*[6];
        void** pAdaImgArgs = stackalloc void*[6];
        void** pTxtQkvArgs = stackalloc void*[13];
        void** pImgQkvArgs = stackalloc void*[13];
        void** pAttnArgs = stackalloc void*[8];
        void** pGeluArgs = stackalloc void*[2];
        void** pResTxtArgs = stackalloc void*[5];
        void** pResImgArgs = stackalloc void*[5];

        int totalTxtResElements = numTxtTokens * HiddenDim;
        uint resTxtBlocks = (uint)((totalTxtResElements + 255) / 256);

        int totalImgResElements = numImgTokens * HiddenDim;
        uint resImgBlocks = (uint)((totalImgResElements + 255) / 256);

        for (int b = 0; b < DoubleBlocksCount; b++)
        {
            var blk = _doubleBlocks[b];

            // 1. Modulations computed on CPU, copied to GPU buffers (18432 floats = 72 KB each)
            DispatchLinearVec(blk.ImgModW, blk.ImgModB, _siluVecBuffer, _imgModBuffer);
            if (LoraStack is { IsEmpty: false } gpuLoraDouble)
                gpuLoraDouble.ApplyToCpu(blk.ImgModKey, _siluVecBuffer, _imgModBuffer, HiddenDim, 18432, 1);
            _gpu.CopyToDevice(_dDoubleModImg, (IntPtr)_imgModBuffer, 18432 * sizeof(float));

            if (numTxtTokens > 0)
            {
                DispatchLinearVec(blk.TxtModW, blk.TxtModB, _siluVecBuffer, _txtModBuffer);
                if (LoraStack is { IsEmpty: false } gpuLoraDoubleTxt)
                    gpuLoraDoubleTxt.ApplyToCpu(blk.TxtModKey, _siluVecBuffer, _txtModBuffer, HiddenDim, 18432, 1);
                _gpu.CopyToDevice(_dDoubleModTxt, (IntPtr)_txtModBuffer, 18432 * sizeof(float));
            }

            IntPtr dTxtShift1 = _dDoubleModTxt;
            IntPtr dTxtScale1 = _dDoubleModTxt + 3072 * sizeof(float);
            IntPtr dTxtGate1  = _dDoubleModTxt + 6144 * sizeof(float);
            IntPtr dTxtShift2 = _dDoubleModTxt + 9216 * sizeof(float);
            IntPtr dTxtScale2 = _dDoubleModTxt + 12288 * sizeof(float);
            IntPtr dTxtGate2  = _dDoubleModTxt + 15360 * sizeof(float);

            IntPtr dImgShift1 = _dDoubleModImg;
            IntPtr dImgScale1 = _dDoubleModImg + 3072 * sizeof(float);
            IntPtr dImgGate1  = _dDoubleModImg + 6144 * sizeof(float);
            IntPtr dImgShift2 = _dDoubleModImg + 9216 * sizeof(float);
            IntPtr dImgScale2 = _dDoubleModImg + 12288 * sizeof(float);
            IntPtr dImgGate2  = _dDoubleModImg + 15360 * sizeof(float);

            // 2. AdaLN 1: txt & img -> normBuf
            if (numTxtTokens > 0)
            {
                pAdaTxtArgs[0] = &dTxtTokens;
                pAdaTxtArgs[1] = &dNormBufTxt;
                pAdaTxtArgs[2] = &dTxtShift1;
                pAdaTxtArgs[3] = &dTxtScale1;
                pAdaTxtArgs[4] = &localNumTxt;
                pAdaTxtArgs[5] = &dim;
                _gpu.LaunchKernel(
                    _fnAdaLn, (uint)numTxtTokens, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAdaTxtArgs,
                    "LaunchKernel(flux_adaln_kernel:txt1)");
            }

            pAdaImgArgs[0] = &dImgTokens;
            pAdaImgArgs[1] = &dNormBufImg;
            pAdaImgArgs[2] = &dImgShift1;
            pAdaImgArgs[3] = &dImgScale1;
            pAdaImgArgs[4] = &localNumImg;
            pAdaImgArgs[5] = &dim;
            _gpu.LaunchKernel(
                _fnAdaLn, (uint)numImgTokens, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAdaImgArgs,
                "LaunchKernel(flux_adaln_kernel:img1)");

            // 3. QKV Projections (per-tensor quant type with automatic WMMA/MMA_Q8 dispatch + optional LoRA)
            if (numTxtTokens > 0)
                DispatchMatMulBatchDevice(blk.TxtQkvW.Type, blk.D_TxtQkvW, blk.D_TxtQkvB, dNormBufTxt, dTxtQkv, 3072, 9216, numTxtTokens, blk.TxtQkvKey);
            DispatchMatMulBatchDevice(blk.ImgQkvW.Type, blk.D_ImgQkvW, blk.D_ImgQkvB, dNormBufImg, dImgQkv, 3072, 9216, numImgTokens, blk.ImgQkvKey);

            // 4. QKV Prep: unpack, RMSNorm, 3D-RoPE into _dQ, _dK, _dV
            if (numTxtTokens > 0)
            {
                IntPtr dTxtQNorm = blk.D_TxtQueryNorm;
                IntPtr dTxtKNorm = blk.D_TxtKeyNorm;
                pTxtQkvArgs[0] = &dTxtQkv;
                pTxtQkvArgs[1] = &dQ;
                pTxtQkvArgs[2] = &dK;
                pTxtQkvArgs[3] = &dV;
                pTxtQkvArgs[4] = &dTxtQNorm;
                pTxtQkvArgs[5] = &dTxtKNorm;
                pTxtQkvArgs[6] = &dRopeCos;
                pTxtQkvArgs[7] = &dRopeSin;
                pTxtQkvArgs[8] = &stride;
                pTxtQkvArgs[9] = &nHeads;
                pTxtQkvArgs[10] = &headDim;
                pTxtQkvArgs[11] = &localNumTxt;
                pTxtQkvArgs[12] = &txtOffset;
                _gpu.LaunchKernel(
                    _fnQkvPrep, (uint)NumHeads, (uint)numTxtTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pTxtQkvArgs,
                    "LaunchKernel(flux_qkv_prep:txt)");
            }

            IntPtr dImgQNorm = blk.D_ImgQueryNorm;
            IntPtr dImgKNorm = blk.D_ImgKeyNorm;
            pImgQkvArgs[0] = &dImgQkv;
            pImgQkvArgs[1] = &dQ;
            pImgQkvArgs[2] = &dK;
            pImgQkvArgs[3] = &dV;
            pImgQkvArgs[4] = &dImgQNorm;
            pImgQkvArgs[5] = &dImgKNorm;
            pImgQkvArgs[6] = &dRopeCos;
            pImgQkvArgs[7] = &dRopeSin;
            pImgQkvArgs[8] = &stride;
            pImgQkvArgs[9] = &nHeads;
            pImgQkvArgs[10] = &headDim;
            pImgQkvArgs[11] = &localNumImg;
            pImgQkvArgs[12] = &imgOffset;
            _gpu.LaunchKernel(
                _fnQkvPrep, (uint)NumHeads, (uint)numImgTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pImgQkvArgs,
                "LaunchKernel(flux_qkv_prep:img)");

            // 5. FlashAttention-2 Joint Attention -> _dAttnOut [numTotalTokens, 3072]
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

            // 6. Attention Output Projections & Residual 1
            IntPtr dAttnOutImg = _dAttnOut + (nint)txtBytes;
            if (numTxtTokens > 0)
            {
                DispatchMatMulBatchDevice(blk.TxtProjW.Type, blk.D_TxtProjW, blk.D_TxtProjB, dAttnOut, dNormBufTxt, 3072, 3072, numTxtTokens, blk.TxtProjKey);
                pResTxtArgs[0] = &dTxtTokens;
                pResTxtArgs[1] = &dNormBufTxt;
                pResTxtArgs[2] = &dTxtGate1;
                pResTxtArgs[3] = &totalTxtResElements;
                pResTxtArgs[4] = &dim;
                _gpu.LaunchKernel(
                    _fnResidualGated, resTxtBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pResTxtArgs,
                    "LaunchKernel(flux_residual_gated:txt1)");
            }

            DispatchMatMulBatchDevice(blk.ImgProjW.Type, blk.D_ImgProjW, blk.D_ImgProjB, dAttnOutImg, dNormBufImg, 3072, 3072, numImgTokens, blk.ImgProjKey);
            pResImgArgs[0] = &dImgTokens;
            pResImgArgs[1] = &dNormBufImg;
            pResImgArgs[2] = &dImgGate1;
            pResImgArgs[3] = &totalImgResElements;
            pResImgArgs[4] = &dim;
            _gpu.LaunchKernel(
                _fnResidualGated, resImgBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pResImgArgs,
                "LaunchKernel(flux_residual_gated:img1)");

            // 7. AdaLN 2: txt & img -> normBuf
            if (numTxtTokens > 0)
            {
                pAdaTxtArgs[0] = &dTxtTokens;
                pAdaTxtArgs[1] = &dNormBufTxt;
                pAdaTxtArgs[2] = &dTxtShift2;
                pAdaTxtArgs[3] = &dTxtScale2;
                pAdaTxtArgs[4] = &localNumTxt;
                pAdaTxtArgs[5] = &dim;
                _gpu.LaunchKernel(
                    _fnAdaLn, (uint)numTxtTokens, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAdaTxtArgs,
                    "LaunchKernel(flux_adaln_kernel:txt2)");
            }

            pAdaImgArgs[0] = &dImgTokens;
            pAdaImgArgs[1] = &dNormBufImg;
            pAdaImgArgs[2] = &dImgShift2;
            pAdaImgArgs[3] = &dImgScale2;
            pAdaImgArgs[4] = &localNumImg;
            pAdaImgArgs[5] = &dim;
            _gpu.LaunchKernel(
                _fnAdaLn, (uint)numImgTokens, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAdaImgArgs,
                "LaunchKernel(flux_adaln_kernel:img2)");

            // 8. Txt MLP: [3072] -> [12288] -> GeLU -> [3072] + Residual
            if (numTxtTokens > 0)
            {
                DispatchMatMulBatchDevice(blk.TxtMlp0W.Type, blk.D_TxtMlp0W, blk.D_TxtMlp0B, dNormBufTxt, _dQkvMlpBuf, 3072, 12288, numTxtTokens, blk.TxtMlp0Key);
                int txtMlpCount = numTxtTokens * 12288;
                uint geluTxtBlocks = (uint)((txtMlpCount + 255) / 256);
                pGeluArgs[0] = &dQkvMlpBuf;
                pGeluArgs[1] = &txtMlpCount;
                _gpu.LaunchKernel(
                    _fnGelu, geluTxtBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pGeluArgs,
                    "LaunchKernel(flux_gelu_kernel:txt)");
                DispatchMatMulBatchDevice(blk.TxtMlp2W.Type, blk.D_TxtMlp2W, blk.D_TxtMlp2B, _dQkvMlpBuf, dNormBufTxt, 12288, 3072, numTxtTokens, blk.TxtMlp2Key);
                pResTxtArgs[0] = &dTxtTokens;
                pResTxtArgs[1] = &dNormBufTxt;
                pResTxtArgs[2] = &dTxtGate2;
                pResTxtArgs[3] = &totalTxtResElements;
                pResTxtArgs[4] = &dim;
                _gpu.LaunchKernel(
                    _fnResidualGated, resTxtBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pResTxtArgs,
                    "LaunchKernel(flux_residual_gated:txt2)");
            }

            // 9. Img MLP: [3072] -> [12288] -> GeLU -> [3072] + Residual
            DispatchMatMulBatchDevice(blk.ImgMlp0W.Type, blk.D_ImgMlp0W, blk.D_ImgMlp0B, dNormBufImg, _dQkvMlpBuf, 3072, 12288, numImgTokens, blk.ImgMlp0Key);
            int imgMlpCount = numImgTokens * 12288;
            uint geluImgBlocks = (uint)((imgMlpCount + 255) / 256);
            pGeluArgs[0] = &dQkvMlpBuf;
            pGeluArgs[1] = &imgMlpCount;
            _gpu.LaunchKernel(
                _fnGelu, geluImgBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pGeluArgs,
                "LaunchKernel(flux_gelu_kernel:img)");
            DispatchMatMulBatchDevice(blk.ImgMlp2W.Type, blk.D_ImgMlp2W, blk.D_ImgMlp2B, _dQkvMlpBuf, dNormBufImg, 12288, 3072, numImgTokens, blk.ImgMlp2Key);
            pResImgArgs[0] = &dImgTokens;
            pResImgArgs[1] = &dNormBufImg;
            pResImgArgs[2] = &dImgGate2;
            pResImgArgs[3] = &totalImgResElements;
            pResImgArgs[4] = &dim;
            _gpu.LaunchKernel(
                _fnResidualGated, resImgBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pResImgArgs,
                "LaunchKernel(flux_residual_gated:img2)");

            // Block-0 forecaster drift gate (GPU path): short-circuit remaining 56 blocks on cache hit
            if (b == 0 && useForecaster)
            {
                int imgElemCount = numImgTokens * HiddenDim;
                _gpu.Synchronize();
                fixed (float* pB0 = _forecasterBlock0Img)
                {
                    _gpu.CopyToHost((IntPtr)pB0, dImgTokens, imgBytes);
                }
                SubtractVectors(_forecasterBlock0Img!, _forecasterInputImg!, _forecasterScratch!, imgElemCount);
                if (stepForecaster!.ShouldSkipRemainingBlocks(
                    forecasterStepIndex, timestep, _forecasterScratch.AsSpan(0, imgElemCount), forecasterStreamIndex))
                {
                    stepForecaster.ForecastAndAdd(
                        _forecasterBlock0Img.AsSpan(0, imgElemCount),
                        timestep,
                        _forecasterScratch.AsSpan(0, imgElemCount),
                        forecasterStreamIndex);

                    fixed (float* pForecast = _forecasterScratch)
                    {
                        _gpu.CopyToDevice(dImgTokens, (IntPtr)pForecast, imgBytes);
                    }
                    _forecasterScratch.AsSpan(0, imgElemCount).CopyTo(new Span<float>(imgTokens, imgElemCount));
                    skippedRemainingBlocks = true;
                    return;
                }
            }
        }

        if (!_fullGpuMode)
        {
            _gpu.Synchronize();
            _gpu.CopyToHost((IntPtr)txtTokens, _dSingleStream, singleStreamBytes);
        }
    }

    private void ExecuteSingleBlocksGpu(float* singleStream, int numTotalTokens, bool alreadyOnGpu = false)
    {
        EnsureGpuActivationBuffers(numTotalTokens);
        _gpu!.MakeCurrent();

        nuint singleStreamBytes = (nuint)((long)numTotalTokens * HiddenDim * sizeof(float));
        if (!alreadyOnGpu)
        {
            _gpu.CopyToDevice(_dSingleStream, (IntPtr)singleStream, singleStreamBytes);
        }

        float attnScale = 1.0f / MathF.Sqrt(HeadDim);
        int stride1 = 21504;
        int nHeads = NumHeads;
        int headDim = HeadDim;
        int dim = HiddenDim;
        int localTotalTokens = numTotalTokens;

        IntPtr dSingleStream = _dSingleStream;
        IntPtr dNormBuf = _dNormBuf;
        IntPtr dQkvMlpBuf = _dQkvMlpBuf;
        IntPtr dAttnOut = _dAttnOut;
        IntPtr dConcatBuf = _dConcatBuf;
        IntPtr dQ = _dQ;
        IntPtr dK = _dK;
        IntPtr dV = _dV;
        IntPtr dRopeCos = _dRopeCos;
        IntPtr dRopeSin = _dRopeSin;
        IntPtr dSingleMod = _dSingleMod;

        void** pAdaArgs = stackalloc void*[6];
        void** pQkvArgs = stackalloc void*[13];
        void** pAttnArgs = stackalloc void*[8];
        void** pGeluArgs = stackalloc void*[4];
        void** pResArgs = stackalloc void*[5];

        for (int b = 0; b < SingleBlocksCount; b++)
        {
            var blk = _singleBlocks[b];

            // 1. Modulation vector on CPU -> copy 36KB to GPU
            DispatchLinearVec(blk.ModW, blk.ModB, _siluVecBuffer, _singleModBuffer);
            if (LoraStack is { IsEmpty: false } gpuLoraSingle)
                gpuLoraSingle.ApplyToCpu(blk.ModKey, _siluVecBuffer, _singleModBuffer, HiddenDim, 9216, 1);
            _gpu.CopyToDevice(dSingleMod, (IntPtr)_singleModBuffer, 9216 * sizeof(float));

            IntPtr dShift = dSingleMod;
            IntPtr dScale = dSingleMod + 3072 * sizeof(float);
            IntPtr dGate = dSingleMod + 6144 * sizeof(float);

            // 2. AdaLN: _dSingleStream -> _dNormBuf
            pAdaArgs[0] = &dSingleStream;
            pAdaArgs[1] = &dNormBuf;
            pAdaArgs[2] = &dShift;
            pAdaArgs[3] = &dScale;
            pAdaArgs[4] = &localTotalTokens;
            pAdaArgs[5] = &dim;

            _gpu.LaunchKernel(
                _fnAdaLn, (uint)numTotalTokens, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAdaArgs,
                "LaunchKernel(flux_adaln_kernel)");

            // 3. Fused Linear1: _dNormBuf [N, 3072] -> _dQkvMlpBuf [N, 21504]
            DispatchMatMulBatchDevice(blk.Lin1W.Type, blk.D_Lin1W, blk.D_Lin1B, dNormBuf, dQkvMlpBuf, 3072, 21504, numTotalTokens, blk.Lin1Key);

            // 4. Fused QKV Unpack + RMSNorm + 3D-RoPE: _dQkvMlpBuf -> _dQ, _dK, _dV
            int tokenOffset = 0;
            IntPtr dQueryNorm = blk.D_QueryNorm;
            IntPtr dKeyNorm = blk.D_KeyNorm;
            pQkvArgs[0] = &dQkvMlpBuf;
            pQkvArgs[1] = &dQ;
            pQkvArgs[2] = &dK;
            pQkvArgs[3] = &dV;
            pQkvArgs[4] = &dQueryNorm;
            pQkvArgs[5] = &dKeyNorm;
            pQkvArgs[6] = &dRopeCos;
            pQkvArgs[7] = &dRopeSin;
            pQkvArgs[8] = &stride1;
            pQkvArgs[9] = &nHeads;
            pQkvArgs[10] = &headDim;
            pQkvArgs[11] = &localTotalTokens;
            pQkvArgs[12] = &tokenOffset;

            _gpu.LaunchKernel(
                _fnQkvPrep, (uint)NumHeads, (uint)numTotalTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pQkvArgs,
                "LaunchKernel(flux_qkv_prep:single)");

            // 5. FlashAttention-2: _dQ, _dK, _dV -> _dAttnOut [N, 3072]
            pAttnArgs[0] = &dQ;
            pAttnArgs[1] = &dK;
            pAttnArgs[2] = &dV;
            pAttnArgs[3] = &dAttnOut;
            pAttnArgs[4] = &nHeads;
            pAttnArgs[5] = &headDim;
            pAttnArgs[6] = &localTotalTokens;
            pAttnArgs[7] = &attnScale;

            _gpu.LaunchKernel(
                _fnAttnBidirectionalBatch, (uint)NumHeads, (uint)numTotalTokens, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAttnArgs,
                "LaunchKernel(attention_bidirectional_batch:single)");

            // 6. Fused GELU + Concat: _dAttnOut [N, 3072] + GELU(_dQkvMlpBuf[:, 9216..]) -> _dConcatBuf [N, 15360]
            //    (_dQ/_dK/_dV are dead at this point, so aliasing _dConcatBuf is strictly hazard-free on FIFO stream.)
            int totalConcatElements = numTotalTokens * 15360;
            uint concatBlocks = (uint)((totalConcatElements + 255) / 256);
            pGeluArgs[0] = &dAttnOut;
            pGeluArgs[1] = &dQkvMlpBuf;
            pGeluArgs[2] = &dConcatBuf;
            pGeluArgs[3] = &localTotalTokens;

            _gpu.LaunchKernel(
                _fnGeluConcat, concatBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pGeluArgs,
                "LaunchKernel(flux_fused_gelu_concat)");

            // 7. Fused Linear2: _dConcatBuf [N, 15360] -> _dNormBuf [N, 3072]
            DispatchMatMulBatchDevice(blk.Lin2W.Type, blk.D_Lin2W, blk.D_Lin2B, dConcatBuf, dNormBuf, 15360, 3072, numTotalTokens, blk.Lin2Key);

            // 8. Residual Gated: _dSingleStream += _dNormBuf * gate
            int totalResElements = numTotalTokens * HiddenDim;
            uint resBlocks = (uint)((totalResElements + 255) / 256);
            pResArgs[0] = &dSingleStream;
            pResArgs[1] = &dNormBuf;
            pResArgs[2] = &dGate;
            pResArgs[3] = &totalResElements;
            pResArgs[4] = &dim;

            _gpu.LaunchKernel(
                _fnResidualGated, resBlocks, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pResArgs,
                "LaunchKernel(flux_residual_gated)");
        }

        // Copy back to host only if final layer is not going to execute on GPU
        if (_dFinalLinearW == IntPtr.Zero)
        {
            _gpu.Synchronize();
            _gpu.CopyToHost((IntPtr)singleStream, _dSingleStream, singleStreamBytes);
        }
    }

    private void ExecuteFinalLayerGpu(int numTxtTokens, int numImgTokens, float* patchifiedVel)
    {
        _gpu!.MakeCurrent();

        // 1. Final modulation vector on CPU (6144 floats = 24 KB)
        DispatchLinearVec(_finalAdaLnW, _finalAdaLnB, _siluVecBuffer, _finalModBuffer);
        _gpu.CopyToDevice(_dSingleMod, (IntPtr)_finalModBuffer, 6144 * sizeof(float));

        IntPtr dShift = _dSingleMod;
        IntPtr dScale = _dSingleMod + 3072 * sizeof(float);

        IntPtr dImgTokens = _dSingleStream + (nint)((long)numTxtTokens * HiddenDim * sizeof(float));
        IntPtr dNormBuf = _dNormBuf;
        int dim = HiddenDim;
        int localImgTokens = numImgTokens;

        void** pAdaArgs = stackalloc void*[6];
        pAdaArgs[0] = &dImgTokens;
        pAdaArgs[1] = &dNormBuf;
        pAdaArgs[2] = &dShift;
        pAdaArgs[3] = &dScale;
        pAdaArgs[4] = &localImgTokens;
        pAdaArgs[5] = &dim;

        _gpu.LaunchKernel(
            _fnAdaLn, (uint)numImgTokens, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pAdaArgs,
            "LaunchKernel(flux_adaln_kernel:final)");

        // 2. Final Linear: [numImgTokens, 3072] * [3072, 64] -> [numImgTokens, 64]
        DispatchMatMulBatchDevice(_finalLinearW.Type, _dFinalLinearW, _dFinalLinearB, dNormBuf, _dFinalOut, 3072, PatchDim, numImgTokens, "final_layer.linear");

        nuint velBytes = (nuint)((long)numImgTokens * PatchDim * sizeof(float));
        _gpu.Synchronize();
        _gpu.CopyToHost((IntPtr)patchifiedVel, _dFinalOut, velBytes);
    }

    private IntPtr UploadVector(GgufTensorInfo t, int count)
    {
        if (_gpu == null) return IntPtr.Zero;
        nuint bytes = (nuint)((long)count * sizeof(float));
        IntPtr d = _gpu.AllocateDevice(bytes);

        if (t.Type == GgufType.F32)
        {
            _gpu.CopyToDevice(d, (IntPtr)_gguf.GetTensorPointer(t), bytes);
            return d;
        }

        // Convert F16 / BF16 bias or norm vectors into contiguous FP32 before upload
        float[] tmp = new float[count];
        byte* raw = _gguf.GetTensorPointer(t);
        if (t.Type == GgufType.F16)
        {
            Half* hPtr = (Half*)raw;
            for (int i = 0; i < count; i++) tmp[i] = (float)hPtr[i];
        }
        else if (t.Type == GgufType.BF16)
        {
            ushort* uPtr = (ushort*)raw;
            for (int i = 0; i < count; i++) tmp[i] = BitConverter.UInt32BitsToSingle((uint)uPtr[i] << 16);
        }
        else
        {
            _gpu.FreeDevice(d);
            return IntPtr.Zero;
        }

        fixed (float* pTmp = tmp)
        {
            _gpu.CopyToDevice(d, (IntPtr)pTmp, bytes);
        }
        return d;
    }

    private (IntPtr dW, IntPtr dB) UploadWeightAndBias(GgufTensorInfo w, GgufTensorInfo b, int nRows)
    {
        if (_gpu == null || !_gpu.SupportsGpuMatMul(w.Type))
            return (IntPtr.Zero, IntPtr.Zero);

        nuint wBytes = (nuint)w.GetByteSize();
        IntPtr dW = _gpu.AllocateDevice(wBytes);
        IntPtr dB = IntPtr.Zero;
        try
        {
            _gpu.CopyToDevice(dW, (IntPtr)_gguf.GetTensorPointer(w), wBytes);
            dB = UploadVector(b, nRows);
            if (dB == IntPtr.Zero)
            {
                _gpu.FreeDevice(dW);
                return (IntPtr.Zero, IntPtr.Zero);
            }
            return (dW, dB);
        }
        catch
        {
            if (dW != IntPtr.Zero) _gpu.FreeDevice(dW);
            if (dB != IntPtr.Zero) _gpu.FreeDevice(dB);
            throw;
        }
    }

    private void UploadFinalLinearIfNeeded()
    {
        if (_gpu == null || _dFinalLinearW != IntPtr.Zero) return;
        (_dFinalLinearW, _dFinalLinearB) = UploadWeightAndBias(_finalLinearW, _finalLinearB, PatchDim);
    }

    private void FreeWeightAndBias(ref IntPtr dW, ref IntPtr dB)
    {
        if (_gpu != null)
        {
            if (dW != IntPtr.Zero) { _gpu.FreeDevice(dW); dW = IntPtr.Zero; }
            if (dB != IntPtr.Zero) { _gpu.FreeDevice(dB); dB = IntPtr.Zero; }
        }
    }

    private void UploadDoubleBlocks()
    {
        if (_gpu == null || _doubleBlocksLoaded) return;
        bool allUploaded = true;

        for (int i = 0; i < DoubleBlocksCount; i++)
        {
            var blk = _doubleBlocks[i];
            (blk.D_ImgQkvW, blk.D_ImgQkvB) = UploadWeightAndBias(blk.ImgQkvW, blk.ImgQkvB, 9216);
            (blk.D_TxtQkvW, blk.D_TxtQkvB) = UploadWeightAndBias(blk.TxtQkvW, blk.TxtQkvB, 9216);
            (blk.D_ImgProjW, blk.D_ImgProjB) = UploadWeightAndBias(blk.ImgProjW, blk.ImgProjB, HiddenDim);
            (blk.D_TxtProjW, blk.D_TxtProjB) = UploadWeightAndBias(blk.TxtProjW, blk.TxtProjB, HiddenDim);
            (blk.D_ImgMlp0W, blk.D_ImgMlp0B) = UploadWeightAndBias(blk.ImgMlp0W, blk.ImgMlp0B, 12288);
            (blk.D_ImgMlp2W, blk.D_ImgMlp2B) = UploadWeightAndBias(blk.ImgMlp2W, blk.ImgMlp2B, HiddenDim);
            (blk.D_TxtMlp0W, blk.D_TxtMlp0B) = UploadWeightAndBias(blk.TxtMlp0W, blk.TxtMlp0B, 12288);
            (blk.D_TxtMlp2W, blk.D_TxtMlp2B) = UploadWeightAndBias(blk.TxtMlp2W, blk.TxtMlp2B, HiddenDim);
            blk.D_ImgQueryNorm = UploadVector(blk.ImgQueryNorm, HeadDim);
            blk.D_ImgKeyNorm = UploadVector(blk.ImgKeyNorm, HeadDim);
            blk.D_TxtQueryNorm = UploadVector(blk.TxtQueryNorm, HeadDim);
            blk.D_TxtKeyNorm = UploadVector(blk.TxtKeyNorm, HeadDim);

            if (blk.D_ImgQkvW == IntPtr.Zero || blk.D_TxtQkvW == IntPtr.Zero ||
                blk.D_ImgProjW == IntPtr.Zero || blk.D_TxtProjW == IntPtr.Zero ||
                blk.D_ImgMlp0W == IntPtr.Zero || blk.D_ImgMlp2W == IntPtr.Zero ||
                blk.D_TxtMlp0W == IntPtr.Zero || blk.D_TxtMlp2W == IntPtr.Zero ||
                blk.D_ImgQueryNorm == IntPtr.Zero || blk.D_ImgKeyNorm == IntPtr.Zero ||
                blk.D_TxtQueryNorm == IntPtr.Zero || blk.D_TxtKeyNorm == IntPtr.Zero)
            {
                GlacierDiagnostics.LogWarning($"[GLACIER GPU] Unsupported weight dtype in FLUX DoubleBlock {i}; reverting DoubleBlocks to CPU fallback.");
                allUploaded = false;
                break;
            }
        }

        if (allUploaded)
        {
            _doubleBlocksLoaded = true;
        }
        else
        {
            _doubleBlocksLoaded = true; // allow FreeDoubleBlocks to release partial allocations
            FreeDoubleBlocks();
        }
    }

    private void FreeDoubleBlocks()
    {
        if (_gpu == null || !_doubleBlocksLoaded) return;
        for (int i = 0; i < DoubleBlocksCount; i++)
        {
            var blk = _doubleBlocks[i];
            FreeWeightAndBias(ref blk.D_ImgQkvW, ref blk.D_ImgQkvB);
            FreeWeightAndBias(ref blk.D_TxtQkvW, ref blk.D_TxtQkvB);
            FreeWeightAndBias(ref blk.D_ImgProjW, ref blk.D_ImgProjB);
            FreeWeightAndBias(ref blk.D_TxtProjW, ref blk.D_TxtProjB);
            FreeWeightAndBias(ref blk.D_ImgMlp0W, ref blk.D_ImgMlp0B);
            FreeWeightAndBias(ref blk.D_ImgMlp2W, ref blk.D_ImgMlp2B);
            FreeWeightAndBias(ref blk.D_TxtMlp0W, ref blk.D_TxtMlp0B);
            FreeWeightAndBias(ref blk.D_TxtMlp2W, ref blk.D_TxtMlp2B);
            if (blk.D_ImgQueryNorm != IntPtr.Zero) { _gpu.FreeDevice(blk.D_ImgQueryNorm); blk.D_ImgQueryNorm = IntPtr.Zero; }
            if (blk.D_ImgKeyNorm != IntPtr.Zero) { _gpu.FreeDevice(blk.D_ImgKeyNorm); blk.D_ImgKeyNorm = IntPtr.Zero; }
            if (blk.D_TxtQueryNorm != IntPtr.Zero) { _gpu.FreeDevice(blk.D_TxtQueryNorm); blk.D_TxtQueryNorm = IntPtr.Zero; }
            if (blk.D_TxtKeyNorm != IntPtr.Zero) { _gpu.FreeDevice(blk.D_TxtKeyNorm); blk.D_TxtKeyNorm = IntPtr.Zero; }
        }
        _doubleBlocksLoaded = false;
    }

    private void UploadSingleBlocks()
    {
        if (_gpu == null || _singleBlocksLoaded) return;
        bool allUploaded = true;

        for (int i = 0; i < SingleBlocksCount; i++)
        {
            var blk = _singleBlocks[i];
            (blk.D_Lin1W, blk.D_Lin1B) = UploadWeightAndBias(blk.Lin1W, blk.Lin1B, 21504);
            (blk.D_Lin2W, blk.D_Lin2B) = UploadWeightAndBias(blk.Lin2W, blk.Lin2B, HiddenDim);
            blk.D_QueryNorm = UploadVector(blk.QueryNorm, HeadDim);
            blk.D_KeyNorm = UploadVector(blk.KeyNorm, HeadDim);

            if (blk.D_Lin1W == IntPtr.Zero || blk.D_Lin2W == IntPtr.Zero ||
                blk.D_QueryNorm == IntPtr.Zero || blk.D_KeyNorm == IntPtr.Zero)
            {
                GlacierDiagnostics.LogWarning($"[GLACIER GPU] Unsupported weight dtype in FLUX SingleBlock {i}; reverting SingleBlocks to CPU fallback.");
                allUploaded = false;
                break;
            }
        }

        if (allUploaded)
        {
            _singleBlocksLoaded = true;
        }
        else
        {
            _singleBlocksLoaded = true; // allow FreeSingleBlocks to release partial allocations
            FreeSingleBlocks();
        }
    }

    private void FreeSingleBlocks()
    {
        if (_gpu == null || !_singleBlocksLoaded) return;
        for (int i = 0; i < SingleBlocksCount; i++)
        {
            var blk = _singleBlocks[i];
            FreeWeightAndBias(ref blk.D_Lin1W, ref blk.D_Lin1B);
            FreeWeightAndBias(ref blk.D_Lin2W, ref blk.D_Lin2B);
            if (blk.D_QueryNorm != IntPtr.Zero) { _gpu.FreeDevice(blk.D_QueryNorm); blk.D_QueryNorm = IntPtr.Zero; }
            if (blk.D_KeyNorm != IntPtr.Zero) { _gpu.FreeDevice(blk.D_KeyNorm); blk.D_KeyNorm = IntPtr.Zero; }
        }
        _singleBlocksLoaded = false;
    }

    private void EnsureGpuActivationBuffers(int numTotalTokens)
    {
        if (_gpu == null || _allocatedGpuTokens >= numTotalTokens) return;
        FreeGpuActivationBuffers();

        int n = numTotalTokens;
        _dSingleStream = _gpu.AllocateDevice((nuint)((long)n * HiddenDim * sizeof(float)));
        _dNormBuf = _gpu.AllocateDevice((nuint)((long)n * HiddenDim * sizeof(float)));
        _dQkvMlpBuf = _gpu.AllocateDevice((nuint)((long)n * 21504 * sizeof(float)));
        _dAttnOut = _gpu.AllocateDevice((nuint)((long)n * HiddenDim * sizeof(float)));

        // Alias _dQ/_dK/_dV (3 * 3072 = 9216 floats/token) inside _dConcatBuf (15360 floats/token)
        // to save ~162 MiB VRAM at 1024px without adding any synchronization hazard.
        _dConcatBuf = _gpu.AllocateDevice((nuint)((long)n * 15360 * sizeof(float)));
        nint qkvPlaneBytes = (nint)((long)n * HiddenDim * sizeof(float));
        _dQ = _dConcatBuf;
        _dK = _dConcatBuf + qkvPlaneBytes;
        _dV = _dConcatBuf + qkvPlaneBytes * 2;

        _dRopeCos = _gpu.AllocateDevice((nuint)((long)n * 64 * sizeof(float)));
        _dRopeSin = _gpu.AllocateDevice((nuint)((long)n * 64 * sizeof(float)));
        _dSingleMod = _gpu.AllocateDevice((nuint)(9216 * sizeof(float)));
        _dDoubleModImg = _gpu.AllocateDevice((nuint)(18432 * sizeof(float)));
        _dDoubleModTxt = _gpu.AllocateDevice((nuint)(18432 * sizeof(float)));
        _dFinalOut = _gpu.AllocateDevice((nuint)((long)n * PatchDim * sizeof(float)));

        _allocatedGpuTokens = n;
        _cachedRopeUploadedToGpu = false;
    }

    private void FreeGpuActivationBuffers()
    {
        if (_gpu != null)
        {
            if (_dSingleStream != IntPtr.Zero) { _gpu.FreeDevice(_dSingleStream); _dSingleStream = IntPtr.Zero; }
            if (_dNormBuf != IntPtr.Zero) { _gpu.FreeDevice(_dNormBuf); _dNormBuf = IntPtr.Zero; }
            if (_dQkvMlpBuf != IntPtr.Zero) { _gpu.FreeDevice(_dQkvMlpBuf); _dQkvMlpBuf = IntPtr.Zero; }
            if (_dAttnOut != IntPtr.Zero) { _gpu.FreeDevice(_dAttnOut); _dAttnOut = IntPtr.Zero; }
            if (_dConcatBuf != IntPtr.Zero) { _gpu.FreeDevice(_dConcatBuf); _dConcatBuf = IntPtr.Zero; }
            _dQ = IntPtr.Zero;
            _dK = IntPtr.Zero;
            _dV = IntPtr.Zero;
            if (_dRopeCos != IntPtr.Zero) { _gpu.FreeDevice(_dRopeCos); _dRopeCos = IntPtr.Zero; }
            if (_dRopeSin != IntPtr.Zero) { _gpu.FreeDevice(_dRopeSin); _dRopeSin = IntPtr.Zero; }
            if (_dSingleMod != IntPtr.Zero) { _gpu.FreeDevice(_dSingleMod); _dSingleMod = IntPtr.Zero; }
            if (_dDoubleModImg != IntPtr.Zero) { _gpu.FreeDevice(_dDoubleModImg); _dDoubleModImg = IntPtr.Zero; }
            if (_dDoubleModTxt != IntPtr.Zero) { _gpu.FreeDevice(_dDoubleModTxt); _dDoubleModTxt = IntPtr.Zero; }
            if (_dFinalOut != IntPtr.Zero) { _gpu.FreeDevice(_dFinalOut); _dFinalOut = IntPtr.Zero; }
        }
        _allocatedGpuTokens = 0;
        _cachedRopeUploadedToGpu = false;
    }

    private void PrepareDoubleStreamGpu()
    {
        if (_gpu == null) return;
        if (_fullGpuMode)
        {
            if (!_doubleBlocksLoaded) UploadDoubleBlocks();
            return;
        }
        FreeSingleBlocks();
        UploadDoubleBlocks();
    }

    private void PrepareSingleStreamGpu()
    {
        if (_gpu == null) return;
        if (_fullGpuMode)
        {
            if (!_singleBlocksLoaded) UploadSingleBlocks();
            UploadFinalLinearIfNeeded();
            return;
        }
        FreeDoubleBlocks();
        UploadSingleBlocks();
        UploadFinalLinearIfNeeded();
    }

    private void EnsureGpuScratchBuffers(int batchSize, int nCols, int nRows)
    {
        nuint neededX = (nuint)((long)batchSize * nCols * sizeof(float));
        nuint neededY = (nuint)((long)batchSize * nRows * sizeof(float));

        if (neededX > _dXDeviceCapacity)
        {
            if (_dXDevice != IntPtr.Zero) _gpu!.FreeDevice(_dXDevice);
            _dXDeviceCapacity = (nuint)(neededX * 12 / 10 + 1024 * 1024);
            _dXDevice = _gpu!.AllocateDevice(_dXDeviceCapacity);
        }

        if (neededY > _dYDeviceCapacity)
        {
            if (_dYDevice != IntPtr.Zero) _gpu!.FreeDevice(_dYDevice);
            _dYDeviceCapacity = (nuint)(neededY * 12 / 10 + 1024 * 1024);
            _dYDevice = _gpu!.AllocateDevice(_dYDeviceCapacity);
        }
    }

    private void DispatchMatMulBatch(GgufTensorInfo w, GgufTensorInfo b, float* xBatch, float* yBatch, int nCols, int nRows, int batchSize, string? loraKey = null)
        => DispatchMatMulBatch(w, b, IntPtr.Zero, IntPtr.Zero, xBatch, yBatch, nCols, nRows, batchSize, loraKey);

    private void DispatchMatMulBatch(
        GgufTensorInfo w, GgufTensorInfo b,
        IntPtr dW, IntPtr dB,
        float* xBatch, float* yBatch,
        int nCols, int nRows, int batchSize,
        string? loraKey = null)
    {
        if (loraKey != null && _gpu != null && SvdQuantWeights is { IsEmpty: false } svdHost)
        {
            float* bPtrHost = b.Type == GgufType.F32 ? (float*)_gguf.GetTensorPointer(b) : null;
            float[]? convertedBias = null;
            if (bPtrHost == null && b.Type is GgufType.F16 or GgufType.BF16)
            {
                convertedBias = new float[nRows];
                byte* raw = _gguf.GetTensorPointer(b);
                if (b.Type == GgufType.F16)
                {
                    Half* hPtr = (Half*)raw;
                    for (int r = 0; r < nRows; r++) convertedBias[r] = (float)hPtr[r];
                }
                else
                {
                    ushort* uPtr = (ushort*)raw;
                    for (int r = 0; r < nRows; r++) convertedBias[r] = BitConverter.UInt32BitsToSingle((uint)uPtr[r] << 16);
                }
            }

            bool svdRan;
            if (convertedBias != null)
            {
                fixed (float* pConvB = convertedBias)
                    svdRan = svdHost.TryDispatchHost(_gpu, loraKey, xBatch, yBatch, pConvB, nCols, nRows, batchSize);
            }
            else
            {
                svdRan = svdHost.TryDispatchHost(_gpu, loraKey, xBatch, yBatch, bPtrHost, nCols, nRows, batchSize);
            }

            if (svdRan)
            {
                if (LoraStack is { IsEmpty: false } svdHostLora)
                    svdHostLora.ApplyToCpu(loraKey, xBatch, yBatch, nCols, nRows, batchSize);
                return;
            }
        }

        if (_gpu != null && dW != IntPtr.Zero && _gpu.SupportsGpuMatMul(w.Type))
        {
            EnsureGpuScratchBuffers(batchSize, nCols, nRows);

            nuint xBytes = (nuint)((long)batchSize * nCols * sizeof(float));
            nuint yBytes = (nuint)((long)batchSize * nRows * sizeof(float));

            _gpu.CopyToDevice(_dXDevice, (IntPtr)xBatch, xBytes);
            _gpu.LaunchMatMulBatch(w.Type, dW, dB, _dXDevice, _dYDevice, nCols, nRows, batchSize);
            if (loraKey != null && LoraStack is { IsEmpty: false } gpuLora)
            {
                gpuLora.ApplyToGpu(_gpu, loraKey, _dXDevice, _dYDevice, nCols, nRows, batchSize);
            }
            _gpu.Synchronize();
            _gpu.CopyToHost((IntPtr)yBatch, _dYDevice, yBytes);
            return;
        }

        byte* wPtr = _gguf.GetTensorPointer(w);
        float* bPtr = (float*)_gguf.GetTensorPointer(b);

        QuantKernels.MatMulBatch(w.Type, wPtr, xBatch, yBatch, nCols, nRows, batchSize);

        // Add bias across batch
        nint yPtr = (nint)yBatch;
        nint bVal = (nint)bPtr;

        Parallel.For(0, batchSize, bIdx =>
        {
            float* row = (float*)yPtr + (long)bIdx * nRows;
            float* bArr = (float*)bVal;
            for (int r = 0; r < nRows; r++) row[r] += bArr[r];
        });

        if (loraKey != null && LoraStack is { IsEmpty: false } cpuLora)
        {
            cpuLora.ApplyToCpu(loraKey, xBatch, yBatch, nCols, nRows, batchSize);
        }
    }

    private void DispatchMatMulBatchDevice(
        GgufType weightType,
        IntPtr dW, IntPtr dB,
        IntPtr dX, IntPtr dY,
        int nCols, int nRows, int batchSize,
        string? loraKey = null)
    {
        if (loraKey != null && SvdQuantWeights is { IsEmpty: false } svd &&
            svd.TryDispatchDevice(_gpu!, loraKey, dX, dY, dB, nCols, nRows, batchSize))
        {
            if (LoraStack is { IsEmpty: false } svdLora)
            {
                svdLora.ApplyToGpu(_gpu!, loraKey, dX, dY, nCols, nRows, batchSize);
            }
            return;
        }

        _gpu!.LaunchMatMulBatch(weightType, dW, dB, dX, dY, nCols, nRows, batchSize);
        if (loraKey != null && LoraStack is { IsEmpty: false } gpuLora)
        {
            gpuLora.ApplyToGpu(_gpu, loraKey, dX, dY, nCols, nRows, batchSize);
        }
    }
}
