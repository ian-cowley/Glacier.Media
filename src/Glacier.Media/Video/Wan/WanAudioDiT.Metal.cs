namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

public sealed unsafe partial class WanAudioDiT
{
    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;
    private WanMetalKernels? _metalWan;
    private bool _metalWeightsReady;
    private bool _metalRopeUploaded;
    private readonly List<MetalBufferSlice> _metalAllocs = new();

    private MetalBufferSlice _mX, _mY, _mQ, _mK, _mV, _mAttnOut, _mComb, _mFfn, _mMod, _mAudioScale;
    private MetalBufferSlice _mQ16, _mK16, _mV16, _mX16, _mKv16;
    private MetalBufferSlice _mTxt, _mImg, _mAudio, _mKA, _mVA, _mRopeCos, _mRopeSin;
    private readonly Dictionary<int, (MetalBufferSlice W16, MetalBufferSlice B32)> _mLinMap = new();
    private readonly Dictionary<int, MetalBufferSlice> _mArrMap = new();
    private readonly Dictionary<int, (MetalBufferSlice KTxt, MetalBufferSlice VTxt, MetalBufferSlice KImg, MetalBufferSlice VImg)> _mKvCache = new();
    private int _mCapTok, _mCapFfn, _mCapTxt, _mCapImg, _mCapAudio, _mCapRope;
    private int _mCachedKvTxtLen, _mCachedKvImgLen;
    private bool _mKvCacheValid;
    private float _mUploadedAudioScale = float.NaN;

    private bool IsMetalAccelerated => _metalCtx != null && _metalInf != null && _metalWan != null && _metalWeightsReady;

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void TryInitMetal(MediaDevicePreference pref)
    {
        if (!OperatingSystem.IsMacOS()) return;
        if (pref is MediaDevicePreference.Cpu or MediaDevicePreference.Cuda or MediaDevicePreference.Hip) return;
        if (HeadDim > 128) return;

        MetalContext? ctx = null;
        MetalInferenceKernels? inf = null;
        WanMetalKernels? wan = null;
        try
        {
            if (!MetalContext.IsSupported) return;
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            wan = new WanMetalKernels(ctx);

            _metalCtx = ctx;
            _metalInf = inf;
            _metalWan = wan;
            UploadWeightsMetalFp16();
            _metalWeightsReady = true;
            GlacierDiagnostics.LogInformation(
                $"[GLACIER ECHO] WanAudioDiT initialized Apple Metal UMA on {ctx.DeviceName} ({ctx.ArchString}; {ctx.GetMemoryTelemetrySummary()}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[GLACIER ECHO] WanAudioDiT Metal init skipped [{ex.GetType().Name}]: {ex.Message}; falling back to CPU.", ex);
            DisposeMetal();
            if (_metalCtx == null) { wan?.Dispose(); inf?.Dispose(); ctx?.Dispose(); }
        }
    }

    private MetalBufferSlice AllocMetalTracked(nuint bytes)
    {
        var s = _metalCtx!.AllocateSlice(bytes);
        _metalAllocs.Add(s);
        WeightVramBytes += bytes;
        return s;
    }

    private void UploadWeightsMetalFp16()
    {
        void UploadLin(LinearW lin)
        {
            var w16 = new ushort[lin.W.Length];
            for (int i = 0; i < lin.W.Length; i++)
                w16[i] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(lin.W[i], -65504f, 65504f));
            var dW = AllocMetalTracked((nuint)(w16.Length * sizeof(ushort)));
            var dB = AllocMetalTracked((nuint)(lin.B.Length * sizeof(float)));
            w16.AsSpan().CopyTo(new Span<ushort>((void*)dW.ContentsPtr, w16.Length));
            lin.B.AsSpan().CopyTo(new Span<float>((void*)dB.ContentsPtr, lin.B.Length));
            _mLinMap[RuntimeHelpers.GetHashCode(lin)] = (dW, dB);
        }

        void UploadArr(float[] arr)
        {
            var d = AllocMetalTracked((nuint)(arr.Length * sizeof(float)));
            arr.AsSpan().CopyTo(new Span<float>((void*)d.ContentsPtr, arr.Length));
            _mArrMap[RuntimeHelpers.GetHashCode(arr)] = d;
        }

        foreach (var blk in _blocks)
        {
            UploadLin(blk.SelfQ); UploadLin(blk.SelfK); UploadLin(blk.SelfV); UploadLin(blk.SelfO);
            UploadArr(blk.SelfNormQ); UploadArr(blk.SelfNormK);
            UploadArr(blk.Norm3W); UploadArr(blk.Norm3B);
            UploadLin(blk.CrossQ); UploadLin(blk.CrossK); UploadLin(blk.CrossV); UploadLin(blk.CrossO);
            UploadLin(blk.CrossKImg); UploadLin(blk.CrossVImg);
            UploadLin(blk.CrossKAudio); UploadLin(blk.CrossVAudio);
            UploadArr(blk.CrossNormQ); UploadArr(blk.CrossNormK); UploadArr(blk.CrossNormKImg); UploadArr(blk.CrossNormKAudio);
            UploadLin(blk.Ffn0); UploadLin(blk.Ffn2);
        }
    }

    private void EnsureMetalActivations(int totalTokens, int txtLen, int imgLen, int audioTotalTok)
    {
        MetalContext ctx = _metalCtx!;
        if (_mMod.IsEmpty)
        {
            _mMod = AllocMetalTracked((nuint)((long)NumLayers * 6 * Dim * sizeof(float)));
            _mAudioScale = AllocMetalTracked((nuint)(Dim * sizeof(float)));
        }
        if (_mCapTok < totalTokens)
        {
            FreeSlice(ref _mX); FreeSlice(ref _mY); FreeSlice(ref _mQ); FreeSlice(ref _mK); FreeSlice(ref _mV);
            FreeSlice(ref _mAttnOut); FreeSlice(ref _mComb);
            FreeSlice(ref _mQ16); FreeSlice(ref _mK16); FreeSlice(ref _mV16);
            _mX = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mY = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mQ = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mK = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mV = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mAttnOut = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mComb = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mQ16 = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(ushort)));
            _mK16 = ctx.AllocateSlice((nuint)((long)Math.Max(Math.Max(totalTokens, txtLen), Math.Max(imgLen, audioTotalTok)) * Dim * sizeof(ushort)));
            _mV16 = ctx.AllocateSlice((nuint)((long)Math.Max(Math.Max(totalTokens, txtLen), Math.Max(imgLen, audioTotalTok)) * Dim * sizeof(ushort)));
            _mCapTok = totalTokens;
            _mCapFfn = 0;
        }
        if (_mCapFfn < totalTokens)
        {
            FreeSlice(ref _mFfn); FreeSlice(ref _mX16);
            _mFfn = ctx.AllocateSlice((nuint)((long)totalTokens * FfnDim * sizeof(float)));
            _mX16 = ctx.AllocateSlice((nuint)((long)totalTokens * Math.Max(Dim, FfnDim) * sizeof(ushort)));
            _mCapFfn = totalTokens;
        }
        if (_mCapTxt < txtLen)
        {
            FreeSlice(ref _mTxt);
            _mTxt = ctx.AllocateSlice((nuint)((long)txtLen * Dim * sizeof(float)));
            _mCapTxt = txtLen;
        }
        if (_mCapImg < imgLen)
        {
            FreeSlice(ref _mImg);
            _mImg = ctx.AllocateSlice((nuint)((long)imgLen * Dim * sizeof(float)));
            _mCapImg = imgLen;
        }
        if (_mCapAudio < audioTotalTok)
        {
            FreeSlice(ref _mAudio); FreeSlice(ref _mKA); FreeSlice(ref _mVA); FreeSlice(ref _mKv16);
            _mAudio = ctx.AllocateSlice((nuint)((long)audioTotalTok * Dim * sizeof(float)));
            _mKA = ctx.AllocateSlice((nuint)((long)audioTotalTok * Dim * sizeof(float)));
            _mVA = ctx.AllocateSlice((nuint)((long)audioTotalTok * Dim * sizeof(float)));
            _mKv16 = ctx.AllocateSlice((nuint)((long)Math.Max(Math.Max(txtLen, imgLen), audioTotalTok) * Dim * sizeof(ushort)));
            _mCapAudio = audioTotalTok;
        }
        if (_mCapRope < _ropeCos.Length)
        {
            FreeSlice(ref _mRopeCos); FreeSlice(ref _mRopeSin);
            _mRopeCos = ctx.AllocateSlice((nuint)((long)_ropeCos.Length * sizeof(float)));
            _mRopeSin = ctx.AllocateSlice((nuint)((long)_ropeSin.Length * sizeof(float)));
            _mCapRope = _ropeCos.Length;
            _metalRopeUploaded = false;
        }
    }

    private void FreeSlice(ref MetalBufferSlice s)
    {
        if (!s.IsEmpty && _metalCtx != null) { _metalCtx.FreeDevice(s.ContentsPtr); s = default; }
    }

    private void MetalLinearF16(LinearW lin, MetalBufferSlice xF32, MetalBufferSlice yF32, int m)
    {
        var (dW, dB) = _mLinMap[RuntimeHelpers.GetHashCode(lin)];
        _metalInf!.LinearGemm(GgufType.F16, dW, xF32, dB, yF32, (uint)m, (uint)lin.OutC, (uint)lin.InC, hasBias: true, useFp16TensorCore: true);
    }

    private void EnsureMetalCrossKvCache(float[] txtProj, int txtLen, float[] imgProj, int imgLen)
    {
        if (_mKvCacheValid && _mCachedKvTxtLen == txtLen && _mCachedKvImgLen == imgLen) return;
        txtProj.AsSpan().CopyTo(new Span<float>((void*)_mTxt.ContentsPtr, txtProj.Length));
        imgProj.AsSpan().CopyTo(new Span<float>((void*)_mImg.ContentsPtr, imgProj.Length));

        MetalContext ctx = _metalCtx!;
        WanMetalKernels wan = _metalWan!;
        for (int bi = 0; bi < _blocks.Length; bi++)
        {
            var blk = _blocks[bi];
            int key = RuntimeHelpers.GetHashCode(blk);
            if (_mKvCache.TryGetValue(key, out var old) && (_mCachedKvTxtLen != txtLen || _mCachedKvImgLen != imgLen))
            {
                if (!old.KTxt.IsEmpty) ctx.FreeDevice(old.KTxt.ContentsPtr);
                if (!old.VTxt.IsEmpty) ctx.FreeDevice(old.VTxt.ContentsPtr);
                if (!old.KImg.IsEmpty) ctx.FreeDevice(old.KImg.ContentsPtr);
                if (!old.VImg.IsEmpty) ctx.FreeDevice(old.VImg.ContentsPtr);
                _mKvCache.Remove(key);
            }
            if (!_mKvCache.TryGetValue(key, out var entry))
            {
                entry = (
                    ctx.AllocateSlice((nuint)((long)txtLen * Dim * sizeof(float))),
                    ctx.AllocateSlice((nuint)((long)txtLen * Dim * sizeof(float))),
                    ctx.AllocateSlice((nuint)((long)imgLen * Dim * sizeof(float))),
                    ctx.AllocateSlice((nuint)((long)imgLen * Dim * sizeof(float))));
                _mKvCache[key] = entry;
            }
            ctx.BeginBatch();
            try
            {
                MetalLinearF16(blk.CrossK, _mTxt, entry.KTxt, txtLen);
                MetalLinearF16(blk.CrossV, _mTxt, entry.VTxt, txtLen);
                wan.RmsNorm(entry.KTxt, _mArrMap[RuntimeHelpers.GetHashCode(blk.CrossNormK)], txtLen, Dim);
                MetalLinearF16(blk.CrossKImg, _mImg, entry.KImg, imgLen);
                MetalLinearF16(blk.CrossVImg, _mImg, entry.VImg, imgLen);
                wan.RmsNorm(entry.KImg, _mArrMap[RuntimeHelpers.GetHashCode(blk.CrossNormKImg)], imgLen, Dim);
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); throw; }
        }
        _mCachedKvTxtLen = txtLen;
        _mCachedKvImgLen = imgLen;
        _mKvCacheValid = true;
    }

    private float[] ExecuteBlocksMetal(
        float[] xTokens, float[] timeE0,
        float[] txtProj, int txtLen,
        float[] imgProj, int imgLen,
        float[] audioTokens, int latentT, int spatialTokens, float audioScale)
    {
        return ExecuteBlocksMetalMultiSpeaker(
            xTokens, timeE0, txtProj, txtLen, imgProj, imgLen,
            [audioTokens], null, latentT, spatialTokens, audioScale);
    }

    private float[] ExecuteBlocksMetalMultiSpeaker(
        float[] xTokens, float[] timeE0,
        float[] txtProj, int txtLen,
        float[] imgProj, int imgLen,
        float[][] speakerAudioTokens, float[][]? speakerMasks,
        int latentT, int spatialTokens, float audioScale)
    {
        MetalContext ctx = _metalCtx!;
        WanMetalKernels wan = _metalWan!;
        int totalTokens = latentT * spatialTokens;
        int audioTotalTok = latentT * AudioTokenCount;
        EnsureMetalActivations(totalTokens, txtLen, imgLen, audioTotalTok);

        if (!_metalRopeUploaded)
        {
            _ropeCos.AsSpan().CopyTo(new Span<float>((void*)_mRopeCos.ContentsPtr, _ropeCos.Length));
            _ropeSin.AsSpan().CopyTo(new Span<float>((void*)_mRopeSin.ContentsPtr, _ropeSin.Length));
            _metalRopeUploaded = true;
        }

        EnsureMetalCrossKvCache(txtProj, txtLen, imgProj, imgLen);

        int modStride = 6 * Dim;
        var modSpan = new Span<float>((void*)_mMod.ContentsPtr, NumLayers * modStride);
        for (int bi = 0; bi < NumLayers; bi++)
        {
            float[] bm = _blocks[bi].Modulation;
            int off = bi * modStride;
            for (int i = 0; i < modStride; i++) modSpan[off + i] = bm[i] + timeE0[i];
        }
        xTokens.AsSpan().CopyTo(new Span<float>((void*)_mX.ContentsPtr, xTokens.Length));

        if (MathF.Abs(audioScale - 1.0f) >= 1e-5f && (!float.IsFinite(_mUploadedAudioScale) || MathF.Abs(audioScale - _mUploadedAudioScale) > 1e-6f))
        {
            new Span<float>((void*)_mAudioScale.ContentsPtr, Dim).Fill(audioScale);
            _mUploadedAudioScale = audioScale;
        }

        int spkCount = speakerAudioTokens.Length;
        var spkAudioBufs = new MetalBufferSlice[spkCount];
        var spkMaskBufs = new MetalBufferSlice[spkCount];
        var spkActive = new bool[spkCount];

        try
        {
            if (MathF.Abs(audioScale) > 1e-6f)
            {
                if (speakerMasks == null)
                {
                    spkActive[0] = true;
                    spkAudioBufs[0] = ctx.AllocateSlice((nuint)((long)speakerAudioTokens[0].Length * sizeof(float)));
                    speakerAudioTokens[0].AsSpan().CopyTo(new Span<float>((void*)spkAudioBufs[0].ContentsPtr, speakerAudioTokens[0].Length));
                }
                else
                {
                    var expanded = new float[spatialTokens * Dim];
                    for (int s = 0; s < spkCount; s++)
                    {
                        bool any = false;
                        for (int p = 0; p < spatialTokens; p++)
                        {
                            float w = speakerMasks[s][p] * audioScale;
                            if (w != 0f) any = true;
                            Array.Fill(expanded, w, p * Dim, Dim);
                        }
                        if (!any) continue;
                        spkActive[s] = true;
                        spkAudioBufs[s] = ctx.AllocateSlice((nuint)((long)speakerAudioTokens[s].Length * sizeof(float)));
                        speakerAudioTokens[s].AsSpan().CopyTo(new Span<float>((void*)spkAudioBufs[s].ContentsPtr, speakerAudioTokens[s].Length));
                        spkMaskBufs[s] = ctx.AllocateSlice((nuint)((long)expanded.Length * sizeof(float)));
                        expanded.AsSpan().CopyTo(new Span<float>((void*)spkMaskBufs[s].ContentsPtr, expanded.Length));
                    }
                }
            }

            float scale = 1.0f / MathF.Sqrt(HeadDim);
            nuint dimBytes = (nuint)(Dim * sizeof(float));
            nuint modBlockBytes = (nuint)(modStride * sizeof(float));

            // 1 DiT block per Metal command buffer (watchdog-safe!)
            for (int bi = 0; bi < _blocks.Length; bi++)
            {
                var blk = _blocks[bi];
                var kv = _mKvCache[RuntimeHelpers.GetHashCode(blk)];
                nuint mb = (nuint)bi * modBlockBytes;
                MetalBufferSlice shift0 = _mMod.SubSlice(mb, dimBytes);
                MetalBufferSlice scale0 = _mMod.SubSlice(mb + dimBytes, dimBytes);
                MetalBufferSlice gate0 = _mMod.SubSlice(mb + 2 * dimBytes, dimBytes);
                MetalBufferSlice shift1 = _mMod.SubSlice(mb + 3 * dimBytes, dimBytes);
                MetalBufferSlice scale1 = _mMod.SubSlice(mb + 4 * dimBytes, dimBytes);
                MetalBufferSlice gate1 = _mMod.SubSlice(mb + 5 * dimBytes, dimBytes);

                ctx.BeginBatch();
                try
                {
                    wan.AdaLn(_mX, _mY, shift0, scale0, totalTokens, Dim);
                    MetalLinearF16(blk.SelfQ, _mY, _mQ, totalTokens);
                    MetalLinearF16(blk.SelfK, _mY, _mK, totalTokens);
                    MetalLinearF16(blk.SelfV, _mY, _mV, totalTokens);
                    wan.RmsNormRope3DF16(_mQ, _mArrMap[RuntimeHelpers.GetHashCode(blk.SelfNormQ)], _mRopeCos, _mRopeSin, _mQ16, totalTokens, NumHeads, HeadDim);
                    wan.RmsNormRope3DF16(_mK, _mArrMap[RuntimeHelpers.GetHashCode(blk.SelfNormK)], _mRopeCos, _mRopeSin, _mK16, totalTokens, NumHeads, HeadDim);
                    wan.FloatToHalf(_mV, _mV16, totalTokens * Dim);
                    wan.AttentionBiFlashF16(_mQ16, _mK16, _mV16, _mAttnOut, NumHeads, HeadDim, totalTokens, scale);
                    MetalLinearF16(blk.SelfO, _mAttnOut, _mY, totalTokens);
                    wan.ResidualGated(_mX, _mY, gate0, totalTokens * Dim, Dim);

                    wan.LayerNormAffine(_mX, _mY, _mArrMap[RuntimeHelpers.GetHashCode(blk.Norm3W)], _mArrMap[RuntimeHelpers.GetHashCode(blk.Norm3B)], totalTokens, Dim);
                    MetalLinearF16(blk.CrossQ, _mY, _mQ, totalTokens);
                    wan.RmsNorm(_mQ, _mArrMap[RuntimeHelpers.GetHashCode(blk.CrossNormQ)], totalTokens, Dim);
                    wan.FloatToHalf(_mQ, _mQ16, totalTokens * Dim);

                    wan.FloatToHalf(kv.KTxt, _mK16, txtLen * Dim);
                    wan.FloatToHalf(kv.VTxt, _mV16, txtLen * Dim);
                    wan.AttentionCrossFlashF16(_mQ16, _mK16, _mV16, _mComb, NumHeads, HeadDim, totalTokens, txtLen, 1, scale);

                    wan.FloatToHalf(kv.KImg, _mK16, imgLen * Dim);
                    wan.FloatToHalf(kv.VImg, _mV16, imgLen * Dim);
                    wan.AttentionCrossFlashF16(_mQ16, _mK16, _mV16, _mAttnOut, NumHeads, HeadDim, totalTokens, imgLen, 1, scale);
                    wan.VecAdd(_mComb, _mAttnOut, totalTokens * Dim);

                    for (int s = 0; s < spkCount; s++)
                    {
                        if (!spkActive[s]) continue;
                        MetalLinearF16(blk.CrossKAudio, spkAudioBufs[s], _mKA, audioTotalTok);
                        MetalLinearF16(blk.CrossVAudio, spkAudioBufs[s], _mVA, audioTotalTok);
                        wan.RmsNorm(_mKA, _mArrMap[RuntimeHelpers.GetHashCode(blk.CrossNormKAudio)], audioTotalTok, Dim);
                        wan.FloatToHalf(_mKA, _mK16, audioTotalTok * Dim);
                        wan.FloatToHalf(_mVA, _mV16, audioTotalTok * Dim);
                        wan.AttentionCrossFlashF16(_mQ16, _mK16, _mV16, _mAttnOut, NumHeads, HeadDim, spatialTokens, AudioTokenCount, latentT, scale);
                        if (speakerMasks == null)
                        {
                            if (MathF.Abs(audioScale - 1.0f) < 1e-5f) wan.VecAdd(_mComb, _mAttnOut, totalTokens * Dim);
                            else wan.ResidualGated(_mComb, _mAttnOut, _mAudioScale, totalTokens * Dim, Dim);
                        }
                        else
                        {
                            wan.ResidualGated(_mComb, _mAttnOut, spkMaskBufs[s], totalTokens * Dim, spatialTokens * Dim);
                        }
                    }

                    MetalLinearF16(blk.CrossO, _mComb, _mY, totalTokens);
                    wan.VecAdd(_mX, _mY, totalTokens * Dim);

                    wan.AdaLn(_mX, _mY, shift1, scale1, totalTokens, Dim);
                    MetalLinearF16(blk.Ffn0, _mY, _mFfn, totalTokens);
                    wan.Gelu(_mFfn, totalTokens * FfnDim);
                    MetalLinearF16(blk.Ffn2, _mFfn, _mY, totalTokens);
                    wan.ResidualGated(_mX, _mY, gate1, totalTokens * Dim, Dim);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }
            }
        }
        finally
        {
            for (int s = 0; s < spkCount; s++)
            {
                FreeSlice(ref spkAudioBufs[s]);
                FreeSlice(ref spkMaskBufs[s]);
            }
        }

        var output = new float[xTokens.Length];
        new Span<float>((void*)_mX.ContentsPtr, output.Length).CopyTo(output);
        return output;
    }

    private void DisposeMetal()
    {
        _metalWeightsReady = false;
        if (_metalCtx != null)
        {
            _metalCtx.Synchronize();
            foreach (var kv in _mKvCache.Values)
            {
                if (!kv.KTxt.IsEmpty) _metalCtx.FreeDevice(kv.KTxt.ContentsPtr);
                if (!kv.VTxt.IsEmpty) _metalCtx.FreeDevice(kv.VTxt.ContentsPtr);
                if (!kv.KImg.IsEmpty) _metalCtx.FreeDevice(kv.KImg.ContentsPtr);
                if (!kv.VImg.IsEmpty) _metalCtx.FreeDevice(kv.VImg.ContentsPtr);
            }
            _mKvCache.Clear();
            foreach (var s in _metalAllocs)
                if (!s.IsEmpty) _metalCtx.FreeDevice(s.ContentsPtr);
            _metalAllocs.Clear();
            _mLinMap.Clear();
            _mArrMap.Clear();
            FreeSlice(ref _mX); FreeSlice(ref _mY); FreeSlice(ref _mQ); FreeSlice(ref _mK); FreeSlice(ref _mV);
            FreeSlice(ref _mAttnOut); FreeSlice(ref _mComb); FreeSlice(ref _mFfn);
            FreeSlice(ref _mQ16); FreeSlice(ref _mK16); FreeSlice(ref _mV16); FreeSlice(ref _mX16); FreeSlice(ref _mKv16);
            FreeSlice(ref _mTxt); FreeSlice(ref _mImg); FreeSlice(ref _mAudio);
            FreeSlice(ref _mKA); FreeSlice(ref _mVA); FreeSlice(ref _mRopeCos); FreeSlice(ref _mRopeSin);
            _mMod = default; _mAudioScale = default;
            _mCapTok = _mCapFfn = _mCapTxt = _mCapImg = _mCapAudio = _mCapRope = 0;
        }
        _metalWan?.Dispose(); _metalWan = null;
        _metalInf?.Dispose(); _metalInf = null;
        _metalCtx?.Dispose(); _metalCtx = null;
    }
}
