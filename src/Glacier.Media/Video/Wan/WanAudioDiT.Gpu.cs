namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;

public sealed unsafe partial class WanAudioDiT
{
    private MediaGpuRuntime? _gpu;
    private IntPtr _stream;
    private bool _ownsStream;
    private bool _gpuWeightsReady;
    private bool _ropeUploaded;
    private readonly List<IntPtr> _gpuAllocs = new();

    private IntPtr _fnF32ToF16;
    private IntPtr _fnGemmF16Async;
    private IntPtr _fnAttnBiFlash;
    private IntPtr _fnAttnBiFlashF16;
    private IntPtr _fnAttnBi;
    private IntPtr _fnAttnCrossFlash;
    private IntPtr _fnAttnCrossFlashF16;
    private IntPtr _fnAttnCross;
    private IntPtr _fnRmsNormRoPE3DF16;
    private IntPtr _fnAdaLn;
    private IntPtr _fnLayerNormAffine;
    private IntPtr _fnRmsNorm;
    private IntPtr _fnGelu;
    private IntPtr _fnResidualGated;
    private IntPtr _fnVecAdd;
    private IntPtr _fnRoPE3D;

    // Reusable GPU activation buffers
    private IntPtr _dX, _dY, _dQ, _dK, _dV, _dAttnOut, _dComb, _dFfn, _dMod, _dAudioScale;
    private IntPtr _dX16, _dKv16;
    private IntPtr _dTxt, _dImg, _dAudio, _dKA, _dVA, _dRopeCos, _dRopeSin;
    private nuint _capTokBytes, _capFfnBytes, _capX16Bytes, _capKv16Bytes, _capTxtBytes, _capImgBytes, _capAudioBytes, _capRopeBytes;
    private int _cachedKvTxtLen, _cachedKvImgLen;
    private float _uploadedAudioScale = float.NaN;

    private void InitializeGpu(MediaDevicePreference pref)
    {
        if (pref is MediaDevicePreference.Cpu or MediaDevicePreference.Metal) return;
        MediaGpuRuntime? gpu = MediaGpuRuntime.TryAcquire(pref);
        if (gpu == null) return;

        try
        {
            _fnF32ToF16 = gpu.TryGetFunction("f32_to_f16_batch");
            _fnGemmF16Async = gpu.TryGetFunction("gemm_f16_mma_async");
            _fnAttnBiFlash = gpu.TryGetFunction("attention_bidirectional_flash_batch");
            _fnAttnBiFlashF16 = gpu.TryGetFunction("attention_bidirectional_flash_f16_batch");
            _fnAttnBi = gpu.GetFunction("attention_bidirectional_batch");
            _fnAttnCrossFlash = gpu.TryGetFunction("attention_cross_flash_batch");
            _fnAttnCrossFlashF16 = gpu.TryGetFunction("attention_cross_flash_f16_batch");
            _fnAttnCross = gpu.GetFunction("attention_cross_batch");
            _fnRmsNormRoPE3DF16 = gpu.TryGetFunction("wan_rmsnorm_rope3d_f16");
            _fnAdaLn = gpu.GetFunction("flux_adaln_kernel");
            _fnLayerNormAffine = gpu.GetFunction("layer_norm_affine_kernel");
            _fnRmsNorm = gpu.GetFunction("rms_norm_batch");
            _fnGelu = gpu.GetFunction("flux_gelu_kernel");
            _fnResidualGated = gpu.GetFunction("flux_residual_gated");
            _fnVecAdd = gpu.GetFunction("vec_add_kernel");
            _fnRoPE3D = gpu.GetFunction("rope_3d_in_vram");

            if (_fnF32ToF16 == IntPtr.Zero || _fnGemmF16Async == IntPtr.Zero)
            {
                gpu.Dispose();
                return;
            }

            _gpu = gpu;
            if (_gpu.Driver.StreamCreate(out IntPtr stream, 0) == 0)
            {
                _stream = stream;
                _ownsStream = true;
            }

            UploadWeightsFp16();
            _gpuWeightsReady = true;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[GLACIER ECHO] WanAudioDiT GPU init failed, falling back to CPU: {ex.Message}");
            DisposeGpu();
        }
    }

    private IntPtr AllocTracked(nuint bytes)
    {
        IntPtr p = _gpu!.AllocateDevice(bytes);
        _gpuAllocs.Add(p);
        WeightVramBytes += bytes;
        return p;
    }

    private void UploadWeightsFp16()
    {
        void UploadLin(LinearW lin)
        {
            var w16 = new ushort[lin.W.Length];
            for (int i = 0; i < lin.W.Length; i++)
                w16[i] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(lin.W[i], -65504f, 65504f));

            nuint wBytes = checked((nuint)(w16.Length * sizeof(ushort)));
            nuint bBytes = checked((nuint)(lin.B.Length * sizeof(float)));
            lin.D_W16 = AllocTracked(wBytes);
            lin.D_B32 = AllocTracked(bBytes);

            fixed (ushort* pW = w16)
                _gpu!.CopyToDevice(lin.D_W16, (IntPtr)pW, wBytes);
            fixed (float* pB = lin.B)
                _gpu!.CopyToDevice(lin.D_B32, (IntPtr)pB, bBytes);
        }

        IntPtr UploadF32(float[] arr)
        {
            nuint bytes = checked((nuint)(arr.Length * sizeof(float)));
            IntPtr p = AllocTracked(bytes);
            fixed (float* ptr = arr)
                _gpu!.CopyToDevice(p, (IntPtr)ptr, bytes);
            return p;
        }

        foreach (var blk in _blocks)
        {
            UploadLin(blk.SelfQ); UploadLin(blk.SelfK); UploadLin(blk.SelfV); UploadLin(blk.SelfO);
            blk.D_SelfNormQ = UploadF32(blk.SelfNormQ); blk.D_SelfNormK = UploadF32(blk.SelfNormK);
            blk.D_Norm3W = UploadF32(blk.Norm3W); blk.D_Norm3B = UploadF32(blk.Norm3B);
            UploadLin(blk.CrossQ); UploadLin(blk.CrossK); UploadLin(blk.CrossV); UploadLin(blk.CrossO);
            UploadLin(blk.CrossKImg); UploadLin(blk.CrossVImg);
            UploadLin(blk.CrossKAudio); UploadLin(blk.CrossVAudio);
            blk.D_CrossNormQ = UploadF32(blk.CrossNormQ); blk.D_CrossNormK = UploadF32(blk.CrossNormK);
            blk.D_CrossNormKImg = UploadF32(blk.CrossNormKImg); blk.D_CrossNormKAudio = UploadF32(blk.CrossNormKAudio);
            UploadLin(blk.Ffn0); UploadLin(blk.Ffn2);
        }

        _dMod = AllocTracked((nuint)((long)NumLayers * 6 * Dim * sizeof(float)));
        _dAudioScale = AllocTracked((nuint)(Dim * sizeof(float)));
        _gpu!.Driver.Synchronize();
    }

    private void EnsureActivations(int totalTokens, int txtLen, int imgLen, int audioTotalTok)
    {
        nuint tokBytes = checked((nuint)((long)totalTokens * Dim * sizeof(float)));
        if (_capTokBytes < tokBytes)
        {
            FreeIfSet(ref _dX); FreeIfSet(ref _dY); FreeIfSet(ref _dQ);
            FreeIfSet(ref _dK); FreeIfSet(ref _dV); FreeIfSet(ref _dAttnOut); FreeIfSet(ref _dComb);
            _dX = _gpu!.AllocateDevice(tokBytes); _dY = _gpu.AllocateDevice(tokBytes);
            _dQ = _gpu.AllocateDevice(tokBytes); _dK = _gpu.AllocateDevice(tokBytes);
            _dV = _gpu.AllocateDevice(tokBytes); _dAttnOut = _gpu.AllocateDevice(tokBytes);
            _dComb = _gpu.AllocateDevice(tokBytes);
            _capTokBytes = tokBytes;
        }

        nuint ffnBytes = checked((nuint)((long)totalTokens * FfnDim * sizeof(float)));
        if (_capFfnBytes < ffnBytes)
        {
            FreeIfSet(ref _dFfn);
            _dFfn = _gpu!.AllocateDevice(ffnBytes);
            _capFfnBytes = ffnBytes;
        }

        int maxCols = Math.Max(3 * Dim, FfnDim);
        nuint x16Bytes = checked((nuint)((long)totalTokens * maxCols * sizeof(ushort)));
        if (_capX16Bytes < x16Bytes)
        {
            FreeIfSet(ref _dX16);
            _dX16 = _gpu!.AllocateDevice(x16Bytes);
            _capX16Bytes = x16Bytes;
        }

        int maxKv = Math.Max(Math.Max(txtLen, imgLen), audioTotalTok);
        nuint kv16Bytes = checked((nuint)((long)maxKv * Dim * sizeof(ushort)));
        if (_capKv16Bytes < kv16Bytes)
        {
            FreeIfSet(ref _dKv16);
            _dKv16 = _gpu!.AllocateDevice(kv16Bytes);
            _capKv16Bytes = kv16Bytes;
        }

        nuint txtBytes = checked((nuint)((long)txtLen * Dim * sizeof(float)));
        if (_capTxtBytes < txtBytes) { FreeIfSet(ref _dTxt); _dTxt = _gpu!.AllocateDevice(txtBytes); _capTxtBytes = txtBytes; _kvCacheValid = false; }

        nuint imgBytes = checked((nuint)((long)imgLen * Dim * sizeof(float)));
        if (_capImgBytes < imgBytes) { FreeIfSet(ref _dImg); _dImg = _gpu!.AllocateDevice(imgBytes); _capImgBytes = imgBytes; _kvCacheValid = false; }

        nuint audioBytes = checked((nuint)((long)audioTotalTok * Dim * sizeof(float)));
        if (_capAudioBytes < audioBytes)
        {
            FreeIfSet(ref _dAudio); FreeIfSet(ref _dKA); FreeIfSet(ref _dVA);
            _dAudio = _gpu!.AllocateDevice(audioBytes);
            _dKA = _gpu.AllocateDevice(audioBytes);
            _dVA = _gpu.AllocateDevice(audioBytes);
            _capAudioBytes = audioBytes;
        }

        nuint ropeBytes = checked((nuint)((long)_ropeCos.Length * sizeof(float)));
        if (_capRopeBytes < ropeBytes)
        {
            FreeIfSet(ref _dRopeCos); FreeIfSet(ref _dRopeSin);
            _dRopeCos = _gpu!.AllocateDevice(ropeBytes);
            _dRopeSin = _gpu.AllocateDevice(ropeBytes);
            _capRopeBytes = ropeBytes;
            _ropeUploaded = false;
        }
    }

    private float[] ExecuteBlocksGpu(
        float[] xTokens, float[] timeE0,
        float[] txtProj, int txtLen,
        float[] imgProj, int imgLen,
        float[] audioTokens, int latentT, int spatialTokens,
        float audioScale)
    {
        int totalTokens = latentT * spatialTokens;
        int audioTotalTok = latentT * AudioTokenCount;
        EnsureActivations(totalTokens, txtLen, imgLen, audioTotalTok);

        if (!_ropeUploaded)
        {
            fixed (float* pc = _ropeCos) fixed (float* ps = _ropeSin)
            {
                _gpu!.CopyToDevice(_dRopeCos, (IntPtr)pc, (nuint)(_ropeCos.Length * sizeof(float)));
                _gpu.CopyToDevice(_dRopeSin, (IntPtr)ps, (nuint)(_ropeSin.Length * sizeof(float)));
            }
            _ropeUploaded = true;
        }

        // Cache K_txt, V_txt, K_img, V_img per block in VRAM across all denoising steps & CFG passes!
        if (!_kvCacheValid || _cachedKvTxtLen != txtLen || _cachedKvImgLen != imgLen)
        {
            fixed (float* pt = txtProj) _gpu!.CopyToDevice(_dTxt, (IntPtr)pt, (nuint)(txtProj.Length * sizeof(float)));
            fixed (float* pi = imgProj) _gpu.CopyToDevice(_dImg, (IntPtr)pi, (nuint)(imgProj.Length * sizeof(float)));

            foreach (var blk in _blocks)
            {
                if (blk.D_CachedKTxt == IntPtr.Zero || _cachedKvTxtLen != txtLen)
                {
                    FreeIfSet(ref blk.D_CachedKTxt); FreeIfSet(ref blk.D_CachedVTxt);
                    blk.D_CachedKTxt = _gpu.AllocateDevice((nuint)((long)txtLen * Dim * sizeof(float)));
                    blk.D_CachedVTxt = _gpu.AllocateDevice((nuint)((long)txtLen * Dim * sizeof(float)));
                }
                if (blk.D_CachedKImg == IntPtr.Zero || _cachedKvImgLen != imgLen)
                {
                    FreeIfSet(ref blk.D_CachedKImg); FreeIfSet(ref blk.D_CachedVImg);
                    blk.D_CachedKImg = _gpu.AllocateDevice((nuint)((long)imgLen * Dim * sizeof(float)));
                    blk.D_CachedVImg = _gpu.AllocateDevice((nuint)((long)imgLen * Dim * sizeof(float)));
                }

                LaunchF32ToF16(_dTxt, _dKv16, txtLen * Dim);
                LaunchLinearF16(_dKv16, blk.CrossK, blk.D_CachedKTxt, txtLen);
                LaunchLinearF16(_dKv16, blk.CrossV, blk.D_CachedVTxt, txtLen);
                LaunchRmsNorm(blk.D_CachedKTxt, blk.D_CrossNormK, txtLen, Dim);

                LaunchF32ToF16(_dImg, _dKv16, imgLen * Dim);
                LaunchLinearF16(_dKv16, blk.CrossKImg, blk.D_CachedKImg, imgLen);
                LaunchLinearF16(_dKv16, blk.CrossVImg, blk.D_CachedVImg, imgLen);
                LaunchRmsNorm(blk.D_CachedKImg, blk.D_CrossNormKImg, imgLen, Dim);
            }
            _cachedKvTxtLen = txtLen;
            _cachedKvImgLen = imgLen;
            _kvCacheValid = true;
            SyncStream();
        }

        // Upload x, audio tokens, AND ALL block AdaLN modulation tables in ONE coalesced H2D transfer
        // (prevents async H2D overwrite race across loop iterations AND eliminates 29 H2D calls per step!).
        int modStride = 6 * Dim;
        var allModsHost = new float[NumLayers * modStride];
        for (int bi = 0; bi < NumLayers; bi++)
        {
            float[] bm = _blocks[bi].Modulation;
            int dstOff = bi * modStride;
            for (int i = 0; i < modStride; i++) allModsHost[dstOff + i] = bm[i] + timeE0[i];
        }
        fixed (float* px = xTokens) _gpu!.CopyToDevice(_dX, (IntPtr)px, (nuint)(xTokens.Length * sizeof(float)));
        fixed (float* pa = audioTokens) _gpu!.CopyToDevice(_dAudio, (IntPtr)pa, (nuint)(audioTokens.Length * sizeof(float)));
        fixed (float* pm = allModsHost) _gpu!.CopyToDevice(_dMod, (IntPtr)pm, (nuint)(allModsHost.Length * sizeof(float)));

        float scale = 1.0f / MathF.Sqrt(HeadDim);
        nint dimBytes = Dim * sizeof(float);
        nint modBlockBytes = (nint)modStride * sizeof(float);

        if (MathF.Abs(audioScale - 1.0f) >= 1e-5f && (!float.IsFinite(_uploadedAudioScale) || MathF.Abs(audioScale - _uploadedAudioScale) > 1e-6f))
        {
            var gArr = new float[Dim];
            Array.Fill(gArr, audioScale);
            fixed (float* pg = gArr) _gpu!.CopyToDevice(_dAudioScale, (IntPtr)pg, (nuint)(Dim * sizeof(float)));
            _uploadedAudioScale = audioScale;
        }

        // Convert constant audio tokens to FP16 ONCE per step (reused across all 30 blocks!)
        LaunchF32ToF16(_dAudio, _dKv16, audioTotalTok * Dim);

        for (int bi = 0; bi < _blocks.Length; bi++)
        {
            var blk = _blocks[bi];
            IntPtr blkMod = _dMod + bi * modBlockBytes;
            IntPtr dShift0 = blkMod, dScale0 = blkMod + dimBytes, dGate0 = blkMod + 2 * dimBytes;
            IntPtr dShift1 = blkMod + 3 * dimBytes, dScale1 = blkMod + 4 * dimBytes, dGate1 = blkMod + 5 * dimBytes;

            // 1. Self-Attention
            LaunchAdaLn(_dX, _dY, dShift0, dScale0, totalTokens, Dim);
            LaunchF32ToF16(_dY, _dX16, totalTokens * Dim);
            LaunchLinearF16(_dX16, blk.SelfQ, _dQ, totalTokens);
            LaunchLinearF16(_dX16, blk.SelfK, _dK, totalTokens);
            LaunchLinearF16(_dX16, blk.SelfV, _dV, totalTokens);
            if (_fnAttnBiFlashF16 != IntPtr.Zero && HeadDim == 128 && totalTokens >= 32)
            {
                nint qkvHalfBytes = (nint)((long)totalTokens * Dim * sizeof(ushort));
                IntPtr dQ16 = _dX16;
                IntPtr dK16 = _dX16 + qkvHalfBytes;
                IntPtr dV16 = _dX16 + qkvHalfBytes * 2;
                if (_fnRmsNormRoPE3DF16 != IntPtr.Zero)
                {
                    LaunchRmsNormRoPE3DF16(_dQ, blk.D_SelfNormQ, dQ16, totalTokens);
                    LaunchRmsNormRoPE3DF16(_dK, blk.D_SelfNormK, dK16, totalTokens);
                }
                else
                {
                    LaunchRmsNorm(_dQ, blk.D_SelfNormQ, totalTokens, Dim);
                    LaunchRmsNorm(_dK, blk.D_SelfNormK, totalTokens, Dim);
                    LaunchRoPE3D(_dQ, totalTokens);
                    LaunchRoPE3D(_dK, totalTokens);
                    LaunchF32ToF16(_dQ, dQ16, totalTokens * Dim);
                    LaunchF32ToF16(_dK, dK16, totalTokens * Dim);
                }
                LaunchF32ToF16(_dV, dV16, totalTokens * Dim);
                LaunchAttnBiF16(dQ16, dK16, dV16, _dAttnOut, totalTokens, scale);
            }
            else
            {
                LaunchRmsNorm(_dQ, blk.D_SelfNormQ, totalTokens, Dim);
                LaunchRmsNorm(_dK, blk.D_SelfNormK, totalTokens, Dim);
                LaunchRoPE3D(_dQ, totalTokens);
                LaunchRoPE3D(_dK, totalTokens);
                LaunchAttnBi(_dQ, _dK, _dV, _dAttnOut, totalTokens, scale);
            }
            LaunchF32ToF16(_dAttnOut, _dX16, totalTokens * Dim);
            LaunchLinearF16(_dX16, blk.SelfO, _dY, totalTokens);
            LaunchResidualGated(_dX, _dY, dGate0, totalTokens * Dim, Dim);

            // 2. Unified I2V + Audio Cross-Attention (with cached K/V for text & CLIP!)
            LaunchLayerNormAffine(_dX, _dY, blk.D_Norm3W, blk.D_Norm3B, totalTokens, Dim);
            LaunchF32ToF16(_dY, _dX16, totalTokens * Dim);
            LaunchLinearF16(_dX16, blk.CrossQ, _dQ, totalTokens);
            LaunchRmsNorm(_dQ, blk.D_CrossNormQ, totalTokens, Dim);

            bool useCrossF16 = _fnAttnCrossFlashF16 != IntPtr.Zero && HeadDim == 128 && totalTokens >= 32;
            IntPtr dCq16 = _dX16;
            IntPtr dCk16 = _dX16 + (nint)((long)totalTokens * Dim * sizeof(ushort));
            IntPtr dCv16 = dCk16 + (nint)((long)Math.Max(Math.Max(txtLen, imgLen), audioTotalTok) * Dim * sizeof(ushort));
            if (useCrossF16 && (long)totalTokens * Dim + 2L * Math.Max(Math.Max(txtLen, imgLen), audioTotalTok) * Dim <= (long)(_capX16Bytes / sizeof(ushort)))
            {
                LaunchF32ToF16(_dQ, dCq16, totalTokens * Dim);
                LaunchF32ToF16(blk.D_CachedKTxt, dCk16, txtLen * Dim);
                LaunchF32ToF16(blk.D_CachedVTxt, dCv16, txtLen * Dim);
                LaunchAttnCrossFlashF16(dCq16, dCk16, dCv16, _dComb, totalTokens, txtLen, 1, scale);

                LaunchF32ToF16(blk.D_CachedKImg, dCk16, imgLen * Dim);
                LaunchF32ToF16(blk.D_CachedVImg, dCv16, imgLen * Dim);
                LaunchAttnCrossFlashF16(dCq16, dCk16, dCv16, _dAttnOut, totalTokens, imgLen, 1, scale);
            }
            else
            {
                useCrossF16 = false;
                LaunchAttnCross(_dQ, blk.D_CachedKTxt, blk.D_CachedVTxt, _dComb, totalTokens, txtLen, scale);
                LaunchAttnCross(_dQ, blk.D_CachedKImg, blk.D_CachedVImg, _dAttnOut, totalTokens, imgLen, scale);
            }
            LaunchVecAdd(_dComb, _dAttnOut, totalTokens * Dim);

            // Audio cross-attn batched across ALL latentT frames in one kernel launch!
            if (MathF.Abs(audioScale) > 1e-6f)
            {
                LaunchLinearF16(_dKv16, blk.CrossKAudio, _dKA, audioTotalTok);
                LaunchLinearF16(_dKv16, blk.CrossVAudio, _dVA, audioTotalTok);
                LaunchRmsNorm(_dKA, blk.D_CrossNormKAudio, audioTotalTok, Dim);

                if (useCrossF16)
                {
                    LaunchF32ToF16(_dKA, dCk16, audioTotalTok * Dim);
                    LaunchF32ToF16(_dVA, dCv16, audioTotalTok * Dim);
                    LaunchAttnCrossFlashF16(dCq16, dCk16, dCv16, _dAttnOut, spatialTokens, AudioTokenCount, latentT, scale);
                }
                else
                {
                    nint qFrameBytes = (nint)((long)spatialTokens * Dim * sizeof(float));
                    nint kvFrameBytes = (nint)((long)AudioTokenCount * Dim * sizeof(float));
                    for (int f = 0; f < latentT; f++)
                    {
                        IntPtr qF = _dQ + f * qFrameBytes;
                        IntPtr oF = _dAttnOut + f * qFrameBytes;
                        IntPtr kaF = _dKA + f * kvFrameBytes;
                        IntPtr vaF = _dVA + f * kvFrameBytes;
                        LaunchAttnCross(qF, kaF, vaF, oF, spatialTokens, AudioTokenCount, scale);
                    }
                }
                if (MathF.Abs(audioScale - 1.0f) < 1e-5f)
                {
                    LaunchVecAdd(_dComb, _dAttnOut, totalTokens * Dim);
                }
                else
                {
                    LaunchResidualGated(_dComb, _dAttnOut, _dAudioScale, totalTokens * Dim, Dim);
                }
            }

            LaunchF32ToF16(_dComb, _dX16, totalTokens * Dim);
            LaunchLinearF16(_dX16, blk.CrossO, _dY, totalTokens);
            LaunchVecAdd(_dX, _dY, totalTokens * Dim);

            // 3. FFN
            LaunchAdaLn(_dX, _dY, dShift1, dScale1, totalTokens, Dim);
            LaunchF32ToF16(_dY, _dX16, totalTokens * Dim);
            LaunchLinearF16(_dX16, blk.Ffn0, _dFfn, totalTokens);
            LaunchGelu(_dFfn, totalTokens * FfnDim);
            LaunchF32ToF16(_dFfn, _dX16, totalTokens * FfnDim);
            LaunchLinearF16(_dX16, blk.Ffn2, _dY, totalTokens);
            LaunchResidualGated(_dX, _dY, dGate1, totalTokens * Dim, Dim);
        }

        var output = new float[xTokens.Length];
        fixed (float* po = output)
        {
            CopyDtoH(po, _dX, (nuint)(output.Length * sizeof(float)));
            SyncStream();
        }
        return output;
    }

    private float[] ExecuteBlocksGpuMultiSpeaker(
        float[] xTokens, float[] timeE0,
        float[] txtProj, int txtLen,
        float[] imgProj, int imgLen,
        float[][] speakerAudioTokens, float[][] speakerMasks,
        int latentT, int spatialTokens,
        float audioScale)
    {
        int totalTokens = latentT * spatialTokens;
        int audioTotalTok = latentT * AudioTokenCount;
        EnsureActivations(totalTokens, txtLen, imgLen, audioTotalTok);

        if (!_ropeUploaded)
        {
            fixed (float* pc = _ropeCos) fixed (float* ps = _ropeSin)
            {
                _gpu!.CopyToDevice(_dRopeCos, (IntPtr)pc, (nuint)(_ropeCos.Length * sizeof(float)));
                _gpu.CopyToDevice(_dRopeSin, (IntPtr)ps, (nuint)(_ropeSin.Length * sizeof(float)));
            }
            _ropeUploaded = true;
        }

        if (!_kvCacheValid || _cachedKvTxtLen != txtLen || _cachedKvImgLen != imgLen)
        {
            fixed (float* pt = txtProj) _gpu!.CopyToDevice(_dTxt, (IntPtr)pt, (nuint)(txtProj.Length * sizeof(float)));
            fixed (float* pi = imgProj) _gpu.CopyToDevice(_dImg, (IntPtr)pi, (nuint)(imgProj.Length * sizeof(float)));

            foreach (var blk in _blocks)
            {
                if (blk.D_CachedKTxt == IntPtr.Zero || _cachedKvTxtLen != txtLen)
                {
                    FreeIfSet(ref blk.D_CachedKTxt); FreeIfSet(ref blk.D_CachedVTxt);
                    blk.D_CachedKTxt = _gpu.AllocateDevice((nuint)((long)txtLen * Dim * sizeof(float)));
                    blk.D_CachedVTxt = _gpu.AllocateDevice((nuint)((long)txtLen * Dim * sizeof(float)));
                }
                if (blk.D_CachedKImg == IntPtr.Zero || _cachedKvImgLen != imgLen)
                {
                    FreeIfSet(ref blk.D_CachedKImg); FreeIfSet(ref blk.D_CachedVImg);
                    blk.D_CachedKImg = _gpu.AllocateDevice((nuint)((long)imgLen * Dim * sizeof(float)));
                    blk.D_CachedVImg = _gpu.AllocateDevice((nuint)((long)imgLen * Dim * sizeof(float)));
                }

                LaunchF32ToF16(_dTxt, _dKv16, txtLen * Dim);
                LaunchLinearF16(_dKv16, blk.CrossK, blk.D_CachedKTxt, txtLen);
                LaunchLinearF16(_dKv16, blk.CrossV, blk.D_CachedVTxt, txtLen);
                LaunchRmsNorm(blk.D_CachedKTxt, blk.D_CrossNormK, txtLen, Dim);

                LaunchF32ToF16(_dImg, _dKv16, imgLen * Dim);
                LaunchLinearF16(_dKv16, blk.CrossKImg, blk.D_CachedKImg, imgLen);
                LaunchLinearF16(_dKv16, blk.CrossVImg, blk.D_CachedVImg, imgLen);
                LaunchRmsNorm(blk.D_CachedKImg, blk.D_CrossNormKImg, imgLen, Dim);
            }
            _cachedKvTxtLen = txtLen;
            _cachedKvImgLen = imgLen;
            _kvCacheValid = true;
            SyncStream();
        }

        // Coalesced H2D for x + all block AdaLN tables
        int modStride = 6 * Dim;
        var allModsHost = new float[NumLayers * modStride];
        for (int bi = 0; bi < NumLayers; bi++)
        {
            float[] bm = _blocks[bi].Modulation;
            int dstOff = bi * modStride;
            for (int i = 0; i < modStride; i++) allModsHost[dstOff + i] = bm[i] + timeE0[i];
        }
        fixed (float* px = xTokens) _gpu!.CopyToDevice(_dX, (IntPtr)px, (nuint)(xTokens.Length * sizeof(float)));
        fixed (float* pm = allModsHost) _gpu!.CopyToDevice(_dMod, (IntPtr)pm, (nuint)(allModsHost.Length * sizeof(float)));

        int spkCount = speakerAudioTokens.Length;
        var spkAudio16 = new IntPtr[spkCount];
        var spkMaskDev = new IntPtr[spkCount];
        var spkActive = new bool[spkCount];
        nuint audio16Bytes = checked((nuint)((long)audioTotalTok * Dim * sizeof(ushort)));
        nuint maskBytes = checked((nuint)((long)spatialTokens * Dim * sizeof(float)));

        try
        {
            if (MathF.Abs(audioScale) > 1e-6f)
            {
                var maskExpanded = new float[spatialTokens * Dim];
                for (int s = 0; s < spkCount; s++)
                {
                    float[] mask = speakerMasks[s];
                    bool anyNonZero = false;
                    for (int p = 0; p < spatialTokens; p++)
                    {
                        float w = mask[p] * audioScale;
                        if (w != 0f) anyNonZero = true;
                        Array.Fill(maskExpanded, w, p * Dim, Dim);
                    }
                    if (!anyNonZero) continue;

                    spkActive[s] = true;
                    spkAudio16[s] = _gpu!.AllocateDevice(audio16Bytes);
                    spkMaskDev[s] = _gpu.AllocateDevice(maskBytes);

                    fixed (float* pa = speakerAudioTokens[s])
                        _gpu.CopyToDevice(_dAudio, (IntPtr)pa, (nuint)((long)speakerAudioTokens[s].Length * sizeof(float)));
                    LaunchF32ToF16(_dAudio, spkAudio16[s], audioTotalTok * Dim);
                    fixed (float* pM = maskExpanded)
                        _gpu.CopyToDevice(spkMaskDev[s], (IntPtr)pM, maskBytes);
                }
            }

            float scale = 1.0f / MathF.Sqrt(HeadDim);
            nint dimBytes = Dim * sizeof(float);
            nint modBlockBytes = (nint)modStride * sizeof(float);
            nint qFrameBytes = (nint)((long)spatialTokens * Dim * sizeof(float));
            nint kvFrameBytes = (nint)((long)AudioTokenCount * Dim * sizeof(float));

            for (int bi = 0; bi < _blocks.Length; bi++)
            {
                var blk = _blocks[bi];
                IntPtr blkMod = _dMod + bi * modBlockBytes;
                IntPtr dShift0 = blkMod, dScale0 = blkMod + dimBytes, dGate0 = blkMod + 2 * dimBytes;
                IntPtr dShift1 = blkMod + 3 * dimBytes, dScale1 = blkMod + 4 * dimBytes, dGate1 = blkMod + 5 * dimBytes;

                // 1. Self-Attention
                LaunchAdaLn(_dX, _dY, dShift0, dScale0, totalTokens, Dim);
                LaunchF32ToF16(_dY, _dX16, totalTokens * Dim);
                LaunchLinearF16(_dX16, blk.SelfQ, _dQ, totalTokens);
                LaunchLinearF16(_dX16, blk.SelfK, _dK, totalTokens);
                LaunchLinearF16(_dX16, blk.SelfV, _dV, totalTokens);
                if (_fnAttnBiFlashF16 != IntPtr.Zero && HeadDim == 128 && totalTokens >= 32)
                {
                    nint qkvHalfBytes = (nint)((long)totalTokens * Dim * sizeof(ushort));
                    IntPtr dQ16 = _dX16;
                    IntPtr dK16 = _dX16 + qkvHalfBytes;
                    IntPtr dV16 = _dX16 + qkvHalfBytes * 2;
                    if (_fnRmsNormRoPE3DF16 != IntPtr.Zero)
                    {
                        LaunchRmsNormRoPE3DF16(_dQ, blk.D_SelfNormQ, dQ16, totalTokens);
                        LaunchRmsNormRoPE3DF16(_dK, blk.D_SelfNormK, dK16, totalTokens);
                    }
                    else
                    {
                        LaunchRmsNorm(_dQ, blk.D_SelfNormQ, totalTokens, Dim);
                        LaunchRmsNorm(_dK, blk.D_SelfNormK, totalTokens, Dim);
                        LaunchRoPE3D(_dQ, totalTokens);
                        LaunchRoPE3D(_dK, totalTokens);
                        LaunchF32ToF16(_dQ, dQ16, totalTokens * Dim);
                        LaunchF32ToF16(_dK, dK16, totalTokens * Dim);
                    }
                    LaunchF32ToF16(_dV, dV16, totalTokens * Dim);
                    LaunchAttnBiF16(dQ16, dK16, dV16, _dAttnOut, totalTokens, scale);
                }
                else
                {
                    LaunchRmsNorm(_dQ, blk.D_SelfNormQ, totalTokens, Dim);
                    LaunchRmsNorm(_dK, blk.D_SelfNormK, totalTokens, Dim);
                    LaunchRoPE3D(_dQ, totalTokens);
                    LaunchRoPE3D(_dK, totalTokens);
                    LaunchAttnBi(_dQ, _dK, _dV, _dAttnOut, totalTokens, scale);
                }
                LaunchF32ToF16(_dAttnOut, _dX16, totalTokens * Dim);
                LaunchLinearF16(_dX16, blk.SelfO, _dY, totalTokens);
                LaunchResidualGated(_dX, _dY, dGate0, totalTokens * Dim, Dim);

                // 2. Unified I2V + Spatially-Masked Multi-Speaker Audio Cross-Attention
                LaunchLayerNormAffine(_dX, _dY, blk.D_Norm3W, blk.D_Norm3B, totalTokens, Dim);
                LaunchF32ToF16(_dY, _dX16, totalTokens * Dim);
                LaunchLinearF16(_dX16, blk.CrossQ, _dQ, totalTokens);
                LaunchRmsNorm(_dQ, blk.D_CrossNormQ, totalTokens, Dim);

                bool useCrossF16 = _fnAttnCrossFlashF16 != IntPtr.Zero && HeadDim == 128 && totalTokens >= 32;
                IntPtr dCq16 = _dX16;
                IntPtr dCk16 = _dX16 + (nint)((long)totalTokens * Dim * sizeof(ushort));
                IntPtr dCv16 = dCk16 + (nint)((long)Math.Max(Math.Max(txtLen, imgLen), audioTotalTok) * Dim * sizeof(ushort));
                if (useCrossF16 && (long)totalTokens * Dim + 2L * Math.Max(Math.Max(txtLen, imgLen), audioTotalTok) * Dim <= (long)(_capX16Bytes / sizeof(ushort)))
                {
                    LaunchF32ToF16(_dQ, dCq16, totalTokens * Dim);
                    LaunchF32ToF16(blk.D_CachedKTxt, dCk16, txtLen * Dim);
                    LaunchF32ToF16(blk.D_CachedVTxt, dCv16, txtLen * Dim);
                    LaunchAttnCrossFlashF16(dCq16, dCk16, dCv16, _dComb, totalTokens, txtLen, 1, scale);

                    LaunchF32ToF16(blk.D_CachedKImg, dCk16, imgLen * Dim);
                    LaunchF32ToF16(blk.D_CachedVImg, dCv16, imgLen * Dim);
                    LaunchAttnCrossFlashF16(dCq16, dCk16, dCv16, _dAttnOut, totalTokens, imgLen, 1, scale);
                }
                else
                {
                    useCrossF16 = false;
                    LaunchAttnCross(_dQ, blk.D_CachedKTxt, blk.D_CachedVTxt, _dComb, totalTokens, txtLen, scale);
                    LaunchAttnCross(_dQ, blk.D_CachedKImg, blk.D_CachedVImg, _dAttnOut, totalTokens, imgLen, scale);
                }
                LaunchVecAdd(_dComb, _dAttnOut, totalTokens * Dim);

                for (int s = 0; s < spkCount; s++)
                {
                    if (!spkActive[s]) continue;
                    LaunchLinearF16(spkAudio16[s], blk.CrossKAudio, _dKA, audioTotalTok);
                    LaunchLinearF16(spkAudio16[s], blk.CrossVAudio, _dVA, audioTotalTok);
                    LaunchRmsNorm(_dKA, blk.D_CrossNormKAudio, audioTotalTok, Dim);

                    if (useCrossF16)
                    {
                        LaunchF32ToF16(_dKA, dCk16, audioTotalTok * Dim);
                        LaunchF32ToF16(_dVA, dCv16, audioTotalTok * Dim);
                        LaunchAttnCrossFlashF16(dCq16, dCk16, dCv16, _dAttnOut, spatialTokens, AudioTokenCount, latentT, scale);
                    }
                    else
                    {
                        for (int f = 0; f < latentT; f++)
                        {
                            IntPtr qF = _dQ + f * qFrameBytes;
                            IntPtr oF = _dAttnOut + f * qFrameBytes;
                            IntPtr kaF = _dKA + f * kvFrameBytes;
                            IntPtr vaF = _dVA + f * kvFrameBytes;
                            LaunchAttnCross(qF, kaF, vaF, oF, spatialTokens, AudioTokenCount, scale);
                        }
                    }

                    // Single coalesced launch applies 2D spatial mask across ALL latentT frames!
                    LaunchResidualGated(_dComb, _dAttnOut, spkMaskDev[s], totalTokens * Dim, spatialTokens * Dim);
                }

                LaunchF32ToF16(_dComb, _dX16, totalTokens * Dim);
                LaunchLinearF16(_dX16, blk.CrossO, _dY, totalTokens);
                LaunchVecAdd(_dX, _dY, totalTokens * Dim);

                // 3. FFN
                LaunchAdaLn(_dX, _dY, dShift1, dScale1, totalTokens, Dim);
                LaunchF32ToF16(_dY, _dX16, totalTokens * Dim);
                LaunchLinearF16(_dX16, blk.Ffn0, _dFfn, totalTokens);
                LaunchGelu(_dFfn, totalTokens * FfnDim);
                LaunchF32ToF16(_dFfn, _dX16, totalTokens * FfnDim);
                LaunchLinearF16(_dX16, blk.Ffn2, _dY, totalTokens);
                LaunchResidualGated(_dX, _dY, dGate1, totalTokens * Dim, Dim);
            }

            var output = new float[xTokens.Length];
            fixed (float* po = output)
            {
                CopyDtoH(po, _dX, (nuint)(output.Length * sizeof(float)));
                SyncStream();
            }
            return output;
        }
        finally
        {
            for (int s = 0; s < spkCount; s++)
            {
                if (spkAudio16[s] != IntPtr.Zero) _gpu!.FreeDevice(spkAudio16[s]);
                if (spkMaskDev[s] != IntPtr.Zero) _gpu!.FreeDevice(spkMaskDev[s]);
            }
        }
    }

    private void LaunchF32ToF16(IntPtr dSrc, IntPtr dDst, int totalElems)
    {
        int n = totalElems;
        void** a = stackalloc void*[3];
        a[0] = &dSrc; a[1] = &dDst; a[2] = &n;
        uint grid = (uint)(((totalElems + 3) / 4 + 255) / 256);
        _gpu!.LaunchKernel(_fnF32ToF16, grid, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, "f32_to_f16_batch");
    }

    private void LaunchLinearF16(IntPtr dX16, LinearW lin, IntPtr dY, int batch)
    {
        int k = lin.InC, m = lin.OutC, b = batch;
        IntPtr dW = lin.D_W16, dBias = lin.D_B32, dRes = IntPtr.Zero;
        void** a = stackalloc void*[8];
        a[0] = &dY; a[1] = &dX16; a[2] = &dW; a[3] = &k; a[4] = &m; a[5] = &b; a[6] = &dBias; a[7] = &dRes;
        uint gridX = (uint)((m + 127) / 128);
        uint gridY = (uint)((b + 127) / 128);
        _gpu!.LaunchKernel(_fnGemmF16Async, gridX, gridY, 1, 256, 1, 1, 0, _stream, (IntPtr)a, "gemm_f16_mma_async");
    }

    private void LaunchAdaLn(IntPtr dSrc, IntPtr dDst, IntPtr dShift, IntPtr dScale, int tokens, int dim)
    {
        int t = tokens, d = dim;
        void** a = stackalloc void*[6];
        a[0] = &dSrc; a[1] = &dDst; a[2] = &dShift; a[3] = &dScale; a[4] = &t; a[5] = &d;
        _gpu!.LaunchKernel(_fnAdaLn, (uint)tokens, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, "flux_adaln_kernel");
    }

    private void LaunchLayerNormAffine(IntPtr dSrc, IntPtr dDst, IntPtr dW, IntPtr dB, int tokens, int dim)
    {
        int t = tokens, d = dim;
        void** a = stackalloc void*[6];
        a[0] = &dSrc; a[1] = &dDst; a[2] = &dW; a[3] = &dB; a[4] = &t; a[5] = &d;
        _gpu!.LaunchKernel(_fnLayerNormAffine, (uint)tokens, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)a, "layer_norm_affine_kernel");
    }

    private void LaunchRmsNorm(IntPtr dX, IntPtr dW, int tokens, int dim)
    {
        int d = dim; float eps = 1e-6f;
        void** a = stackalloc void*[5];
        a[0] = &dX; a[1] = &dW; a[2] = &dX; a[3] = &d; a[4] = &eps;
        _gpu!.LaunchKernel(_fnRmsNorm, (uint)tokens, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, "rms_norm_batch");
    }

    private void LaunchRoPE3D(IntPtr dQk, int totalTokens)
    {
        int t = totalTokens, h = NumHeads, hd = HeadDim;
        IntPtr dCos = _dRopeCos, dSin = _dRopeSin;
        void** a = stackalloc void*[6];
        a[0] = &dQk; a[1] = &dCos; a[2] = &dSin; a[3] = &t; a[4] = &h; a[5] = &hd;
        _gpu!.LaunchKernel(_fnRoPE3D, (uint)totalTokens, (uint)NumHeads, 1, 64, 1, 1, 0, _stream, (IntPtr)a, "rope_3d_in_vram");
    }

    private void LaunchAttnBi(IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int tokens, float scale)
    {
        int h = NumHeads, hd = HeadDim, t = tokens; float sc = scale;
        void** a = stackalloc void*[8];
        a[0] = &dQ; a[1] = &dK; a[2] = &dV; a[3] = &dOut; a[4] = &h; a[5] = &hd; a[6] = &t; a[7] = &sc;
        if (_fnAttnBiFlash != IntPtr.Zero && HeadDim <= 128)
            _gpu!.LaunchKernel(_fnAttnBiFlash, (uint)NumHeads, (uint)((tokens + 31) / 32), 1, 128, 1, 1, 0, _stream, (IntPtr)a, "attention_bidirectional_flash_batch");
        else
            _gpu!.LaunchKernel(_fnAttnBi, (uint)NumHeads, (uint)tokens, 1, 128, 1, 1, 0, _stream, (IntPtr)a, "attention_bidirectional_batch");
    }

    private void LaunchAttnBiF16(IntPtr dQ16, IntPtr dK16, IntPtr dV16, IntPtr dOut, int tokens, float scale)
    {
        int h = NumHeads, hd = HeadDim, t = tokens; float sc = scale;
        void** a = stackalloc void*[8];
        a[0] = &dQ16; a[1] = &dK16; a[2] = &dV16; a[3] = &dOut; a[4] = &h; a[5] = &hd; a[6] = &t; a[7] = &sc;
        _gpu!.LaunchKernel(_fnAttnBiFlashF16, (uint)NumHeads, (uint)((tokens + 127) / 128), 1, 256, 1, 1, 0, _stream, (IntPtr)a, "attention_bidirectional_flash_f16_batch");
    }

    private void LaunchRmsNormRoPE3DF16(IntPtr dSrc, IntPtr dNormW, IntPtr dDstF16, int totalTokens)
    {
        int tt = totalTokens, nH = NumHeads, ld = Dim;
        float eps = 1e-6f;
        IntPtr dCos = _dRopeCos, dSin = _dRopeSin;
        void** a = stackalloc void*[9];
        a[0] = &dSrc; a[1] = &dNormW; a[2] = &dCos; a[3] = &dSin; a[4] = &dDstF16;
        a[5] = &tt; a[6] = &nH; a[7] = &ld; a[8] = &eps;
        _gpu!.LaunchKernel(_fnRmsNormRoPE3DF16, (uint)totalTokens, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, "wan_rmsnorm_rope3d_f16");
    }

    private void LaunchAttnCrossFlashF16(IntPtr dQ16, IntPtr dK16, IntPtr dV16, IntPtr dOut, int numQ, int numKv, int numBatches, float scale)
    {
        int nH = NumHeads, hd = HeadDim, nq = numQ, nkv = numKv, nb = numBatches; float sc = scale;
        void** a = stackalloc void*[10];
        a[0] = &dQ16; a[1] = &dK16; a[2] = &dV16; a[3] = &dOut;
        a[4] = &nH; a[5] = &hd; a[6] = &nq; a[7] = &nkv; a[8] = &nb; a[9] = &sc;
        _gpu!.LaunchKernel(_fnAttnCrossFlashF16, (uint)NumHeads, (uint)((numQ + 127) / 128), (uint)numBatches, 256, 1, 1, 0, _stream, (IntPtr)a, "attention_cross_flash_f16_batch");
    }

    private void LaunchAttnCross(IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int qTokens, int kvTokens, float scale)
    {
        int h = NumHeads, hd = HeadDim, qt = qTokens, kt = kvTokens; float sc = scale;
        void** a = stackalloc void*[9];
        a[0] = &dQ; a[1] = &dK; a[2] = &dV; a[3] = &dOut; a[4] = &h; a[5] = &hd; a[6] = &qt; a[7] = &kt; a[8] = &sc;
        if (_fnAttnCrossFlash != IntPtr.Zero && HeadDim <= 128)
            _gpu!.LaunchKernel(_fnAttnCrossFlash, (uint)NumHeads, (uint)((qTokens + 31) / 32), 1, 128, 1, 1, 0, _stream, (IntPtr)a, "attention_cross_flash_batch");
        else
            _gpu!.LaunchKernel(_fnAttnCross, (uint)NumHeads, (uint)qTokens, 1, 128, 1, 1, 0, _stream, (IntPtr)a, "attention_cross_batch");
    }

    private void LaunchGelu(IntPtr dX, int count)
    {
        int c = count;
        void** a = stackalloc void*[2];
        a[0] = &dX; a[1] = &c;
        _gpu!.LaunchKernel(_fnGelu, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, "flux_gelu_kernel");
    }

    private void LaunchResidualGated(IntPtr dTarget, IntPtr dUpdate, IntPtr dGate, int totalElems, int dim)
    {
        int n = totalElems, d = dim;
        void** a = stackalloc void*[5];
        a[0] = &dTarget; a[1] = &dUpdate; a[2] = &dGate; a[3] = &n; a[4] = &d;
        _gpu!.LaunchKernel(_fnResidualGated, (uint)((totalElems + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, "flux_residual_gated");
    }

    private void LaunchVecAdd(IntPtr dTarget, IntPtr dSrc, int count)
    {
        int c = count;
        void** a = stackalloc void*[3];
        a[0] = &dTarget; a[1] = &dSrc; a[2] = &c;
        _gpu!.LaunchKernel(_fnVecAdd, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)a, "vec_add_kernel");
    }

    private void CopyHtoD(IntPtr dDst, void* pSrc, nuint bytes)
    {
        if (_ownsStream) _gpu!.Driver.Check(_gpu.Driver.MemcpyHtoDAsync(dDst, (IntPtr)pSrc, bytes, _stream), "HtoD(WanAudioDiT)");
        else _gpu!.CopyToDevice(dDst, (IntPtr)pSrc, bytes);
    }

    private void CopyDtoH(void* pDst, IntPtr dSrc, nuint bytes)
    {
        if (_ownsStream) _gpu!.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)pDst, dSrc, bytes, _stream), "DtoH(WanAudioDiT)");
        else _gpu!.CopyToHost((IntPtr)pDst, dSrc, bytes);
    }

    private void SyncStream()
    {
        if (_ownsStream) _gpu!.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), "Sync(WanAudioDiT)");
        else _gpu!.Driver.Synchronize();
    }

    private void FreeIfSet(ref IntPtr ptr)
    {
        if (ptr != IntPtr.Zero && _gpu != null) { _gpu.FreeDevice(ptr); ptr = IntPtr.Zero; }
    }

    private void DisposeGpu()
    {
        if (_gpu == null) return;
        foreach (var blk in _blocks)
        {
            FreeIfSet(ref blk.D_CachedKTxt); FreeIfSet(ref blk.D_CachedVTxt);
            FreeIfSet(ref blk.D_CachedKImg); FreeIfSet(ref blk.D_CachedVImg);
        }
        FreeIfSet(ref _dX); FreeIfSet(ref _dY); FreeIfSet(ref _dQ); FreeIfSet(ref _dK); FreeIfSet(ref _dV);
        FreeIfSet(ref _dAttnOut); FreeIfSet(ref _dComb); FreeIfSet(ref _dFfn);
        FreeIfSet(ref _dX16); FreeIfSet(ref _dKv16);
        FreeIfSet(ref _dTxt); FreeIfSet(ref _dImg); FreeIfSet(ref _dAudio);
        FreeIfSet(ref _dKA); FreeIfSet(ref _dVA);
        FreeIfSet(ref _dRopeCos); FreeIfSet(ref _dRopeSin);
        foreach (var p in _gpuAllocs) _gpu.FreeDevice(p);
        _gpuAllocs.Clear();
        if (_ownsStream && _stream != IntPtr.Zero) { _gpu.Driver.StreamDestroy(_stream); _stream = IntPtr.Zero; _ownsStream = false; }
        _gpu.Dispose();
        _gpu = null;
        _gpuWeightsReady = false;
    }
}
