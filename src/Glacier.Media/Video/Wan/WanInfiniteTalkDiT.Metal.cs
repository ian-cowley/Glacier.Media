namespace Glacier.Media.Video.Wan;

using System;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

public sealed unsafe partial class WanInfiniteTalkDiT
{
    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;
    private WanMetalKernels? _metalWan;
    private bool _metalReady;
    private bool _metalRopeUploaded;

    private MetalBufferSlice[] _mResidentBlocks = Array.Empty<MetalBufferSlice>();
    private int _mResidentCount;
    private bool _mResidentAttempted;
    private readonly MetalBufferSlice[] _mSlot = new MetalBufferSlice[2];
    private BlockSlotLayout[] _mBlockLayouts = Array.Empty<BlockSlotLayout>();
    private int _mMaxSlotBytes;

    private MetalBufferSlice _mX, _mY, _mTmp, _mFfn, _mX16, _mK16, _mV16;
    private MetalBufferSlice _mTxt, _mImg, _mKTxt, _mVTxt, _mKImg, _mVImg, _mTxtH, _mImgH;
    private MetalBufferSlice _mAudio, _mAudioK, _mAudioV, _mAudio16, _mAudioK16, _mAudioV16, _mAudioPos;
    private MetalBufferSlice _mRefMasks, _mMaskInvSums, _mRefAttnMap, _mVisualPos;
    private MetalBufferSlice _mRopeCos, _mRopeSin;
    private MetalBufferSlice _mLoraMid;
    private MetalBufferSlice _mSpargeQMeans, _mSpargeKMeans, _mSpargeMask;
    private int _mCapTok, _mCapFfn, _mCapTxt, _mCapImg, _mCapAudioTok, _mCapAudioPos, _mCapRefMask, _mCapRope, _mCapLoraMid, _mCapSpargeBytes;
    private int _mSelfAttnMode; // 0=dense flash, 2=sparge flash

    private bool IsMetalAccelerated => _metalCtx != null && _metalInf != null && _metalWan != null && _metalReady;

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void TryInitMetal(MediaDevicePreference pref)
    {
        if (!OperatingSystem.IsMacOS()) return;
        if (pref is MediaDevicePreference.Cpu or MediaDevicePreference.Cuda or MediaDevicePreference.Hip) return;
        if (HeadDim > 128)
        {
            GlacierDiagnostics.LogWarning($"[InfiniteTalk] HeadDim={HeadDim} > 128 unsupported on Metal FlashAttention; falling back to CPU.");
            return;
        }

        MetalContext? ctx = null;
        MetalInferenceKernels? inf = null;
        WanMetalKernels? wan = null;
        try
        {
            if (!MetalContext.IsSupported) return;
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            wan = new WanMetalKernels(ctx);

            _mBlockLayouts = new BlockSlotLayout[NumLayers];
            _mMaxSlotBytes = 0;
            for (int i = 0; i < NumLayers; i++)
            {
                var bl = BuildSlotLayout(_blocks[i]);
                _mBlockLayouts[i] = bl;
                if (bl.TotalBytes > _mMaxSlotBytes) _mMaxSlotBytes = bl.TotalBytes;
            }
            _slotLayout = _mBlockLayouts[0];
            _mResidentBlocks = new MetalBufferSlice[NumLayers];
            BlockSlotVramBytes = (ulong)_mMaxSlotBytes;

            string? r1 = null;
            if (!ctx.TryAllocateSlice((nuint)_mMaxSlotBytes, out _mSlot[0], out string? r0) ||
                !ctx.TryAllocateSlice((nuint)_mMaxSlotBytes, out _mSlot[1], out r1))
            {
                GlacierDiagnostics.LogWarning($"[InfiniteTalk] Metal slot alloc denied ({r0 ?? r1}); falling back to CPU.");
                if (!_mSlot[0].IsEmpty) ctx.FreeDevice(_mSlot[0].ContentsPtr);
                _mSlot[0] = default;
                wan.Dispose(); inf.Dispose(); ctx.Dispose();
                return;
            }

            string? sa = Environment.GetEnvironmentVariable("GLACIER_SELF_ATTN");
            _mSelfAttnMode = string.Equals(sa, "fp16", StringComparison.OrdinalIgnoreCase) ? 0
                : string.Equals(sa, "sage2", StringComparison.OrdinalIgnoreCase) ? 0 : 2;

            _metalCtx = ctx;
            _metalInf = inf;
            _metalWan = wan;
            _metalReady = true;
            _metalRopeUploaded = false;
            GlacierDiagnostics.LogInformation(
                $"[InfiniteTalk] Initialized Apple Metal UMA on {ctx.DeviceName} ({ctx.ArchString}, Metal4={ctx.SupportsMetal4}, MPP={inf.HasMppMatMul}; {ctx.GetMemoryTelemetrySummary()}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[InfiniteTalk] Metal init skipped [{ex.GetType().Name}]: {ex.Message}; falling back to CPU.", ex);
            FreeMetalSlice(ref _mSlot[0], ctx);
            FreeMetalSlice(ref _mSlot[1], ctx);
            wan?.Dispose(); inf?.Dispose(); ctx?.Dispose();
        }
    }

    private static void FreeMetalSlice(ref MetalBufferSlice s, MetalContext? ctx)
    {
        if (!s.IsEmpty && ctx != null)
        {
            ctx.FreeDevice(s.ContentsPtr);
            s = default;
        }
    }

    private void EnsureMetalResidentBlocks()
    {
        if (_mResidentAttempted || !IsMetalAccelerated) return;
        _mResidentAttempted = true;
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_NO_RESIDENT_BLOCKS"), "1", StringComparison.Ordinal))
            return;

        // Reserve >= 2 GiB headroom inside SafeWorkingSetBudgetBytes before pinning blocks
        const ulong MarginBytes = 2UL << 30;
        var (freeBytes, _) = _metalCtx!.GetMemoryInfo();
        if (freeBytes <= MarginBytes + (ulong)_mMaxSlotBytes) return;

        ulong pinBudget = freeBytes - MarginBytes;
        int maxFit = (int)Math.Min((ulong)NumLayers, pinBudget / (ulong)_mMaxSlotBytes);
        int staticOff = Align256(6 * Dim * sizeof(float));
        int pinned = 0;

        for (int b = 0; b < maxFit; b++)
        {
            var bl = _mBlockLayouts[b];
            if (!_metalCtx.CanAllocate((nuint)(bl.TotalBytes + (long)MarginBytes), out _))
                break;
            if (!_metalCtx.TryAllocateSlice((nuint)bl.TotalBytes, out MetalBufferSlice slice, out _))
                break;
            PackBlockStatic(b, (byte*)slice.ContentsPtr, bl);
            _mResidentBlocks[b] = slice;
            pinned++;
        }
        _mResidentCount = pinned;
        if (pinned > 0)
        {
            _ = staticOff;
            GlacierDiagnostics.LogInformation(
                $"[InfiniteTalk] Metal pinned {pinned}/{NumLayers} UMA resident blocks ({_metalCtx.GetMemoryTelemetrySummary()}).");
        }
    }

    private void FreeMetalResidentBlocks()
    {
        if (_metalCtx != null && _mResidentBlocks.Length > 0)
        {
            for (int i = 0; i < _mResidentBlocks.Length; i++)
                FreeMetalSlice(ref _mResidentBlocks[i], _metalCtx);
        }
        _mResidentCount = 0;
        _mResidentAttempted = false;
    }

    private void EnsureMetalActivations(int totalTokens, int spatialTokens, int txtLen, int imgLen, int totalAudioTokens, int audioTokPerFrame)
    {
        MetalContext ctx = _metalCtx!;
        int ffnTile = Math.Min(totalTokens, FfnTileTokens);
        int maxHalfElems = Math.Max(totalTokens * Dim, ffnTile * FfnDim);
        if (_mCapTok < totalTokens)
        {
            FreeMetalSlice(ref _mX, ctx); FreeMetalSlice(ref _mY, ctx); FreeMetalSlice(ref _mTmp, ctx);
            FreeMetalSlice(ref _mX16, ctx); FreeMetalSlice(ref _mK16, ctx); FreeMetalSlice(ref _mV16, ctx);
            FreeMetalSlice(ref _mRefAttnMap, ctx); FreeMetalSlice(ref _mVisualPos, ctx);
            _mX = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mY = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mTmp = ctx.AllocateSlice((nuint)((long)totalTokens * Dim * sizeof(float)));
            _mX16 = ctx.AllocateSlice((nuint)((long)maxHalfElems * sizeof(ushort)));
            _mK16 = ctx.AllocateSlice((nuint)((long)Math.Max(Math.Max(totalTokens, txtLen), imgLen) * Dim * sizeof(ushort)));
            _mV16 = ctx.AllocateSlice((nuint)((long)Math.Max(Math.Max(totalTokens, txtLen), imgLen) * Dim * sizeof(ushort)));
            _mRefAttnMap = ctx.AllocateSlice((nuint)((long)3 * totalTokens * sizeof(float)));
            _mVisualPos = ctx.AllocateSlice((nuint)((long)totalTokens * sizeof(float)));
            _mCapTok = totalTokens;
            _mCapFfn = 0;
        }
        if (_mCapFfn < ffnTile)
        {
            FreeMetalSlice(ref _mFfn, ctx);
            _mFfn = ctx.AllocateSlice((nuint)((long)ffnTile * FfnDim * sizeof(float)));
            _mCapFfn = ffnTile;
        }
        if (_mCapTxt < txtLen)
        {
            FreeMetalSlice(ref _mTxt, ctx); FreeMetalSlice(ref _mTxtH, ctx);
            FreeMetalSlice(ref _mKTxt, ctx); FreeMetalSlice(ref _mVTxt, ctx);
            _mTxt = ctx.AllocateSlice((nuint)((long)txtLen * Dim * sizeof(float)));
            _mTxtH = ctx.AllocateSlice((nuint)((long)txtLen * Dim * sizeof(ushort)));
            _mKTxt = ctx.AllocateSlice((nuint)((long)txtLen * Dim * sizeof(float)));
            _mVTxt = ctx.AllocateSlice((nuint)((long)txtLen * Dim * sizeof(float)));
            _mCapTxt = txtLen;
        }
        if (imgLen > 0 && _mCapImg < imgLen)
        {
            FreeMetalSlice(ref _mImg, ctx); FreeMetalSlice(ref _mImgH, ctx);
            FreeMetalSlice(ref _mKImg, ctx); FreeMetalSlice(ref _mVImg, ctx);
            _mImg = ctx.AllocateSlice((nuint)((long)imgLen * Dim * sizeof(float)));
            _mImgH = ctx.AllocateSlice((nuint)((long)imgLen * Dim * sizeof(ushort)));
            _mKImg = ctx.AllocateSlice((nuint)((long)imgLen * Dim * sizeof(float)));
            _mVImg = ctx.AllocateSlice((nuint)((long)imgLen * Dim * sizeof(float)));
            _mCapImg = imgLen;
        }
        if (totalAudioTokens > 0 && _mCapAudioTok < totalAudioTokens)
        {
            FreeMetalSlice(ref _mAudio, ctx); FreeMetalSlice(ref _mAudio16, ctx);
            FreeMetalSlice(ref _mAudioK, ctx); FreeMetalSlice(ref _mAudioV, ctx);
            FreeMetalSlice(ref _mAudioK16, ctx); FreeMetalSlice(ref _mAudioV16, ctx);
            _mAudio = ctx.AllocateSlice((nuint)((long)totalAudioTokens * AudioOutDim * sizeof(float)));
            _mAudio16 = ctx.AllocateSlice((nuint)((long)totalAudioTokens * AudioOutDim * sizeof(ushort)));
            _mAudioK = ctx.AllocateSlice((nuint)((long)totalAudioTokens * Dim * sizeof(float)));
            _mAudioV = ctx.AllocateSlice((nuint)((long)totalAudioTokens * Dim * sizeof(float)));
            _mAudioK16 = ctx.AllocateSlice((nuint)((long)totalAudioTokens * Dim * sizeof(ushort)));
            _mAudioV16 = ctx.AllocateSlice((nuint)((long)totalAudioTokens * Dim * sizeof(ushort)));
            _mCapAudioTok = totalAudioTokens;
        }
        if (audioTokPerFrame > 0 && _mCapAudioPos < audioTokPerFrame)
        {
            FreeMetalSlice(ref _mAudioPos, ctx);
            _mAudioPos = ctx.AllocateSlice((nuint)((long)audioTokPerFrame * sizeof(float)));
            _mCapAudioPos = audioTokPerFrame;
        }
        if (totalAudioTokens > 0 && _mCapRefMask < spatialTokens)
        {
            FreeMetalSlice(ref _mRefMasks, ctx); FreeMetalSlice(ref _mMaskInvSums, ctx);
            _mRefMasks = ctx.AllocateSlice((nuint)(3L * spatialTokens * sizeof(float)));
            _mMaskInvSums = ctx.AllocateSlice(4 * sizeof(float));
            _mCapRefMask = spatialTokens;
        }
        if (_mCapRope < _ropeCos.Length)
        {
            FreeMetalSlice(ref _mRopeCos, ctx); FreeMetalSlice(ref _mRopeSin, ctx);
            _mRopeCos = ctx.AllocateSlice((nuint)((long)_ropeCos.Length * sizeof(float)));
            _mRopeSin = ctx.AllocateSlice((nuint)((long)_ropeSin.Length * sizeof(float)));
            _mCapRope = _ropeCos.Length;
            _metalRopeUploaded = false;
        }

        int maxRank = 0;
        for (int b = 0; b < NumLayers; b++)
        {
            var blk = _blocks[b];
            maxRank = Math.Max(maxRank, blk.SelfQ.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.SelfK.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.SelfV.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.SelfO.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.CrossQ.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.CrossK.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.CrossV.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.CrossO.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.CrossKImg?.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.CrossVImg?.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.Ffn0.Lora?.Rank ?? 0);
            maxRank = Math.Max(maxRank, blk.Ffn2.Lora?.Rank ?? 0);
        }
        if (maxRank > 0 && _mCapLoraMid < totalTokens * maxRank)
        {
            FreeMetalSlice(ref _mLoraMid, ctx);
            _mLoraMid = ctx.AllocateSlice((nuint)((long)totalTokens * maxRank * sizeof(float)));
            _mCapLoraMid = totalTokens * maxRank;
        }

        if (_mSelfAttnMode >= 2 && totalTokens >= 1024)
        {
            int nBlk = (totalTokens + 31) >> 5;
            int wpr = (nBlk + 31) >> 5;
            int maskBytes = NumHeads * nBlk * wpr * sizeof(uint);
            if (_mCapSpargeBytes < maskBytes)
            {
                FreeMetalSlice(ref _mSpargeQMeans, ctx); FreeMetalSlice(ref _mSpargeKMeans, ctx); FreeMetalSlice(ref _mSpargeMask, ctx);
                _mSpargeQMeans = ctx.AllocateSlice((nuint)((long)NumHeads * nBlk * HeadDim * sizeof(float)));
                _mSpargeKMeans = ctx.AllocateSlice((nuint)((long)NumHeads * nBlk * HeadDim * sizeof(float)));
                _mSpargeMask = ctx.AllocateSlice((nuint)maskBytes);
                _mCapSpargeBytes = maskBytes;
            }
        }
    }

    private float[] ExecuteBlocksMetal(
        float[] xTokens, float[] timeE0,
        float[] txtProj, int txtLen,
        float[]? imgProj, int imgLen,
        float[]? audioTokens, int audioTokPerFrame,
        int humanNum, float[]? refTargetMasks,
        int latentT, int spatialTokens)
    {
        MetalContext ctx = _metalCtx!;
        MetalInferenceKernels inf = _metalInf!;
        WanMetalKernels wan = _metalWan!;

        int totalTokens = latentT * spatialTokens;
        bool hasClip = Config.HasClipVision && imgProj != null && imgLen > 0;
        bool hasAudio = Config.HasAudioCrossAttn && audioTokens != null && audioTokPerFrame > 0 && humanNum > 0;
        int totalAudioTokens = hasAudio ? latentT * audioTokPerFrame : 0;
        EnsureMetalActivations(totalTokens, spatialTokens, txtLen, hasClip ? imgLen : 0, totalAudioTokens, hasAudio ? audioTokPerFrame : 0);
        EnsureMetalResidentBlocks();

        if (!_metalRopeUploaded)
        {
            _ropeCos.AsSpan().CopyTo(new Span<float>((void*)_mRopeCos.ContentsPtr, _ropeCos.Length));
            _ropeSin.AsSpan().CopyTo(new Span<float>((void*)_mRopeSin.ContentsPtr, _ropeSin.Length));
            _metalRopeUploaded = true;
        }

        xTokens.AsSpan().CopyTo(new Span<float>((void*)_mX.ContentsPtr, xTokens.Length));
        txtProj.AsSpan().CopyTo(new Span<float>((void*)_mTxt.ContentsPtr, txtProj.Length));
        if (hasClip)
            imgProj!.AsSpan().CopyTo(new Span<float>((void*)_mImg.ContentsPtr, imgProj!.Length));
        if (hasAudio)
            audioTokens!.AsSpan().CopyTo(new Span<float>((void*)_mAudio.ContentsPtr, audioTokens!.Length));

        bool useLRoPE = hasAudio && humanNum == 2 && refTargetMasks != null;
        if (useLRoPE)
        {
            var invSums = new float[4];
            for (int c = 0; c < 3; c++)
            {
                double s = 0;
                for (int r = 0; r < spatialTokens; r++) s += refTargetMasks![c * spatialTokens + r];
                invSums[c] = s > 1e-8 ? (float)(1.0 / s) : 0f;
            }
            refTargetMasks!.AsSpan(0, 3 * spatialTokens).CopyTo(new Span<float>((void*)_mRefMasks.ContentsPtr, 3 * spatialTokens));
            invSums.AsSpan().CopyTo(new Span<float>((void*)_mMaskInvSums.ContentsPtr, 4));

            var aPos = new float[audioTokPerFrame];
            int half = audioTokPerFrame / 2;
            float p1 = Config.ClassInterval * 0.5f;
            float p2 = (Config.ClassRange - Config.ClassInterval + Config.ClassRange) * 0.5f;
            for (int i = 0; i < half; i++) aPos[i] = p1;
            for (int i = half; i < audioTokPerFrame; i++) aPos[i] = p2;
            aPos.AsSpan().CopyTo(new Span<float>((void*)_mAudioPos.ContentsPtr, aPos.Length));
        }

        float scale = 1.0f / MathF.Sqrt(HeadDim);
        bool runLora = MathF.Abs(_loraScale) > 1e-6f;
        nuint sliceF32 = (nuint)(Dim * sizeof(float));

        void MetalLinear(LinearDesc l, MetalBufferSlice curSlab, int wOff, int bOff, int ldOff, int luOff,
            MetalBufferSlice xF32, MetalBufferSlice xH, MetalBufferSlice yF32, int m, int inC, int outC, bool allowHalfX)
        {
            MetalBufferSlice wSlice = curSlab.SubSlice((nuint)wOff, (nuint)l.Weight.ByteLength);
            MetalBufferSlice bSlice = curSlab.SubSlice((nuint)bOff, (nuint)(l.EffectiveBias.Length * sizeof(float)));
            bool hasBias = l.EffectiveBias.Length > 0;
            bool dispatched = false;
            if (allowHalfX && !xH.IsEmpty)
            {
                dispatched = inf.TryLinearGemmHalfX(l.Weight.QuantType, wSlice, xH, bSlice, yF32, (uint)m, (uint)outC, (uint)inC, hasBias);
            }
            if (!dispatched)
            {
                inf.LinearGemm(l.Weight.QuantType, wSlice, xF32, bSlice, yF32, (uint)m, (uint)outC, (uint)inC, hasBias, useFp16TensorCore: true);
            }
            if (runLora && l.Lora != null && ldOff >= 0 && luOff >= 0)
            {
                int r = l.Lora.Rank;
                MetalBufferSlice dDown = curSlab.SubSlice((nuint)ldOff, (nuint)(l.Lora.DownF16.Length * sizeof(ushort)));
                MetalBufferSlice dUp = curSlab.SubSlice((nuint)luOff, (nuint)(l.Lora.UpF16.Length * sizeof(ushort)));
                MetalBufferSlice mid = _mLoraMid.SubSlice(0, (nuint)((long)m * r * sizeof(float)));
                inf.LinearGemm(GgufType.F16, dDown, xF32, ctx.DummySlice, mid, (uint)m, (uint)r, (uint)inC, hasBias: false, accumulate: false, scale: 1.0f, useFp16TensorCore: true);
                inf.LinearGemm(GgufType.F16, dUp, mid, ctx.DummySlice, yF32, (uint)m, (uint)outC, (uint)r, hasBias: false, accumulate: true, scale: 1.0f, useFp16TensorCore: true);
            }
        }

        // Watchdog-safe execution: commit & wait 1 DiT block per MTLCommandBuffer!
        for (int b = 0; b < NumLayers; b++)
        {
            var L = _mBlockLayouts[b];
            var blk = _blocks[b];
            MetalBufferSlice curSlab = b < _mResidentCount ? _mResidentBlocks[b] : _mSlot[b & 1];
            byte* pBase = (byte*)curSlab.ContentsPtr;
            if (b >= _mResidentCount)
            {
                PackBlockStatic(b, pBase, L);
            }

            // Fill time-dependent AdaLN modulation slice (first 6 * Dim floats)
            var modSpan = new Span<float>((void*)((byte*)curSlab.ContentsPtr + L.OffMod), 6 * Dim);
            for (int i = 0; i < 6 * Dim; i++) modSpan[i] = blk.EffectiveModulation[i] + timeE0[i];

            MetalBufferSlice mShift0 = curSlab.SubSlice((nuint)L.OffMod, sliceF32);
            MetalBufferSlice mScale0 = curSlab.SubSlice((nuint)L.OffMod + sliceF32, sliceF32);
            MetalBufferSlice mGate0 = curSlab.SubSlice((nuint)L.OffMod + 2 * sliceF32, sliceF32);
            MetalBufferSlice mShift1 = curSlab.SubSlice((nuint)L.OffMod + 3 * sliceF32, sliceF32);
            MetalBufferSlice mScale1 = curSlab.SubSlice((nuint)L.OffMod + 4 * sliceF32, sliceF32);
            MetalBufferSlice mGate1 = curSlab.SubSlice((nuint)L.OffMod + 5 * sliceF32, sliceF32);

            ctx.BeginBatch();
            try
            {
                if (b == 0)
                {
                    if (hasAudio) wan.FloatToHalf(_mAudio, _mAudio16, totalAudioTokens * AudioOutDim);
                    wan.FloatToHalf(_mTxt, _mTxtH, txtLen * Dim);
                    if (hasClip) wan.FloatToHalf(_mImg, _mImgH, imgLen * Dim);
                }

                // 1. Self-Attention
                wan.AdaLn(_mX, _mY, mShift0, mScale0, totalTokens, Dim);
                wan.FloatToHalf(_mY, _mX16, totalTokens * Dim);
                bool canHalfDim = inf.HasMppMatMul && totalTokens >= 16 && (Dim & 255) == 0;

                MetalLinear(blk.SelfQ, curSlab, L.OffSelfQ_W, L.OffSelfQ_B, L.OffSelfQ_LD, L.OffSelfQ_LU, _mY, _mX16, _mTmp, totalTokens, Dim, Dim, canHalfDim);
                wan.RmsNormRope3DF16(_mTmp, curSlab.SubSlice((nuint)L.OffSelfNormQ, sliceF32), _mRopeCos, _mRopeSin, _mX16, totalTokens, NumHeads, HeadDim);

                MetalLinear(blk.SelfK, curSlab, L.OffSelfK_W, L.OffSelfK_B, L.OffSelfK_LD, L.OffSelfK_LU, _mY, default, _mTmp, totalTokens, Dim, Dim, false);
                wan.RmsNormRope3DF16(_mTmp, curSlab.SubSlice((nuint)L.OffSelfNormK, sliceF32), _mRopeCos, _mRopeSin, _mK16, totalTokens, NumHeads, HeadDim);

                MetalLinear(blk.SelfV, curSlab, L.OffSelfV_W, L.OffSelfV_B, L.OffSelfV_LD, L.OffSelfV_LU, _mY, default, _mTmp, totalTokens, Dim, Dim, false);
                wan.FloatToHalf(_mTmp, _mV16, totalTokens * Dim);

                MetalBufferSlice spMask = default;
                if (_mSelfAttnMode >= 2 && totalTokens >= 1024)
                {
                    int nBlk = (totalTokens + 31) >> 5;
                    wan.SpargeBlockMeansF16(_mX16, _mSpargeQMeans, NumHeads, totalTokens, HeadDim, 32);
                    wan.SpargeBlockMeansF16(_mK16, _mSpargeKMeans, NumHeads, totalTokens, HeadDim, 32);
                    wan.SpargeBuildTileMask(_mSpargeQMeans, _mSpargeKMeans, _mSpargeMask, NumHeads, nBlk, nBlk, HeadDim, scale, _spargeTau, _spargeLocalRadius);
                    spMask = _mSpargeMask;
                }
                wan.AttentionBiFlashF16(_mX16, _mK16, _mV16, _mY, NumHeads, HeadDim, totalTokens, scale, spMask);

                if (useLRoPE)
                {
                    wan.Zero(_mRefAttnMap, 3 * totalTokens);
                    wan.RefAttnMapF16(_mX16, _mK16, _mRefMasks, _mMaskInvSums, _mRefAttnMap, totalTokens, spatialTokens, NumHeads, HeadDim, 3, scale);
                    wan.LRoPEPosFromMap(_mRefAttnMap, _mVisualPos, totalTokens, 0f, Config.ClassInterval, Config.ClassRange - Config.ClassInterval, Config.ClassRange, Config.ClassRange / 2f);
                }

                wan.FloatToHalf(_mY, _mX16, totalTokens * Dim);
                MetalLinear(blk.SelfO, curSlab, L.OffSelfO_W, L.OffSelfO_B, L.OffSelfO_LD, L.OffSelfO_LU, _mY, _mX16, _mTmp, totalTokens, Dim, Dim, canHalfDim);
                wan.ResidualGated(_mX, _mTmp, mGate0, totalTokens * Dim, Dim);

                // 2. I2V Cross-Attention (Text + CLIP)
                wan.LayerNormAffine(_mX, _mY, curSlab.SubSlice((nuint)L.OffNorm3W, sliceF32), curSlab.SubSlice((nuint)L.OffNorm3B, sliceF32), totalTokens, Dim);
                wan.FloatToHalf(_mY, _mX16, totalTokens * Dim);
                MetalLinear(blk.CrossQ, curSlab, L.OffCrossQ_W, L.OffCrossQ_B, L.OffCrossQ_LD, L.OffCrossQ_LU, _mY, _mX16, _mTmp, totalTokens, Dim, Dim, canHalfDim);
                wan.RmsNorm(_mTmp, curSlab.SubSlice((nuint)L.OffCrossNormQ, sliceF32), totalTokens, Dim);
                wan.FloatToHalf(_mTmp, _mX16, totalTokens * Dim);

                bool canHalfTxt = inf.HasMppMatMul && txtLen >= 16 && (Dim & 255) == 0;
                MetalLinear(blk.CrossK, curSlab, L.OffCrossK_W, L.OffCrossK_B, L.OffCrossK_LD, L.OffCrossK_LU, _mTxt, _mTxtH, _mKTxt, txtLen, Dim, Dim, canHalfTxt);
                MetalLinear(blk.CrossV, curSlab, L.OffCrossV_W, L.OffCrossV_B, L.OffCrossV_LD, L.OffCrossV_LU, _mTxt, _mTxtH, _mVTxt, txtLen, Dim, Dim, canHalfTxt);
                wan.RmsNorm(_mKTxt, curSlab.SubSlice((nuint)L.OffCrossNormK, sliceF32), txtLen, Dim);
                wan.FloatToHalf(_mKTxt, _mK16, txtLen * Dim);
                wan.FloatToHalf(_mVTxt, _mV16, txtLen * Dim);
                wan.AttentionCrossFlashF16(_mX16, _mK16, _mV16, _mY, NumHeads, HeadDim, totalTokens, txtLen, 1, scale);

                if (hasClip && blk.CrossKImg != null && blk.CrossVImg != null)
                {
                    bool canHalfImg = inf.HasMppMatMul && imgLen >= 16 && (Dim & 255) == 0;
                    MetalLinear(blk.CrossKImg, curSlab, L.OffCrossKImg_W, L.OffCrossKImg_B, L.OffCrossKImg_LD, L.OffCrossKImg_LU, _mImg, _mImgH, _mKImg, imgLen, Dim, Dim, canHalfImg);
                    MetalLinear(blk.CrossVImg, curSlab, L.OffCrossVImg_W, L.OffCrossVImg_B, L.OffCrossVImg_LD, L.OffCrossVImg_LU, _mImg, _mImgH, _mVImg, imgLen, Dim, Dim, canHalfImg);
                    wan.RmsNorm(_mKImg, curSlab.SubSlice((nuint)L.OffCrossNormKImg, sliceF32), imgLen, Dim);
                    wan.FloatToHalf(_mKImg, _mK16, imgLen * Dim);
                    wan.FloatToHalf(_mVImg, _mV16, imgLen * Dim);
                    wan.AttentionCrossFlashF16(_mX16, _mK16, _mV16, _mTmp, totalTokens == 0 ? 1 : NumHeads, HeadDim, totalTokens, imgLen, 1, scale);
                    wan.VecAdd(_mY, _mTmp, totalTokens * Dim);
                }

                wan.FloatToHalf(_mY, _mX16, totalTokens * Dim);
                MetalLinear(blk.CrossO, curSlab, L.OffCrossO_W, L.OffCrossO_B, L.OffCrossO_LD, L.OffCrossO_LU, _mY, _mX16, _mTmp, totalTokens, Dim, Dim, canHalfDim);
                wan.VecAdd(_mX, _mTmp, totalTokens * Dim);

                // 3. InfiniteTalk SingleStreamMutiAttention (Audio + L-RoPE)
                if (hasAudio && blk.AudioQ != null && blk.AudioKv != null && blk.AudioProj != null)
                {
                    wan.LayerNormAffine(_mX, _mY, curSlab.SubSlice((nuint)L.OffNormXW, sliceF32), curSlab.SubSlice((nuint)L.OffNormXB, sliceF32), totalTokens, Dim);
                    wan.FloatToHalf(_mY, _mX16, totalTokens * Dim);
                    MetalLinear(blk.AudioQ, curSlab, L.OffAudioQ_W, L.OffAudioQ_B, -1, -1, _mY, _mX16, _mTmp, totalTokens, Dim, Dim, canHalfDim);

                    int halfKvBytes = blk.AudioKv.Weight.ByteLength / 2;
                    int halfBiasBytes = (blk.AudioKv.EffectiveBias.Length / 2) * sizeof(float);
                    bool kvHasBias = halfBiasBytes > 0;
                    MetalBufferSlice akW = curSlab.SubSlice((nuint)L.OffAudioK_W, (nuint)halfKvBytes);
                    MetalBufferSlice avW = curSlab.SubSlice((nuint)L.OffAudioV_W, (nuint)halfKvBytes);
                    MetalBufferSlice akB = kvHasBias ? curSlab.SubSlice((nuint)L.OffAudioK_B, (nuint)halfBiasBytes) : ctx.DummySlice;
                    MetalBufferSlice avB = kvHasBias ? curSlab.SubSlice((nuint)L.OffAudioV_B, (nuint)halfBiasBytes) : ctx.DummySlice;
                    inf.LinearGemm(blk.AudioKv.Weight.QuantType, akW, _mAudio, akB, _mAudioK, (uint)totalAudioTokens, (uint)Dim, (uint)AudioOutDim, kvHasBias, useFp16TensorCore: true);
                    inf.LinearGemm(blk.AudioKv.Weight.QuantType, avW, _mAudio, avB, _mAudioV, (uint)totalAudioTokens, (uint)Dim, (uint)AudioOutDim, kvHasBias, useFp16TensorCore: true);
                    if (useLRoPE)
                    {
                        wan.Rope1DPositions(_mAudioK, _mAudioPos, totalAudioTokens, NumHeads, HeadDim, audioTokPerFrame, 10000.0f);
                        wan.Rope1DPositions(_mTmp, _mVisualPos, totalTokens, NumHeads, HeadDim, totalTokens, 10000.0f);
                    }
                    wan.FloatToHalf(_mAudioK, _mAudioK16, totalAudioTokens * Dim);
                    wan.FloatToHalf(_mAudioV, _mAudioV16, totalAudioTokens * Dim);
                    wan.FloatToHalf(_mTmp, _mX16, totalTokens * Dim);
                    wan.AttentionCrossFlashF16(_mX16, _mAudioK16, _mAudioV16, _mY, NumHeads, HeadDim, spatialTokens, audioTokPerFrame, latentT, scale);

                    wan.FloatToHalf(_mY, _mX16, totalTokens * Dim);
                    MetalLinear(blk.AudioProj, curSlab, L.OffAudioProj_W, L.OffAudioProj_B, -1, -1, _mY, _mX16, _mTmp, totalTokens, Dim, Dim, canHalfDim);
                    wan.VecAdd(_mX, _mTmp, totalTokens * Dim);
                }

                // 4. Token-Tiled FFN (4096 tokens/tile)
                for (int t0 = 0; t0 < totalTokens; t0 += FfnTileTokens)
                {
                    int cnt = Math.Min(FfnTileTokens, totalTokens - t0);
                    nuint tokOff = (nuint)((long)t0 * Dim * sizeof(float));
                    nuint tokLen = (nuint)((long)cnt * Dim * sizeof(float));
                    MetalBufferSlice xTile = _mX.SubSlice(tokOff, tokLen);
                    MetalBufferSlice yTile = _mY.SubSlice(tokOff, tokLen);
                    MetalBufferSlice tmpTile = _mTmp.SubSlice(tokOff, tokLen);
                    MetalBufferSlice x16Tile = _mX16.SubSlice(0, (nuint)((long)cnt * Dim * sizeof(ushort)));
                    MetalBufferSlice ffn16Tile = _mX16.SubSlice(0, (nuint)((long)cnt * FfnDim * sizeof(ushort)));
                    bool canHalfTile = inf.HasMppMatMul && cnt >= 16 && (Dim & 255) == 0;
                    bool canHalfFfn = inf.HasMppMatMul && cnt >= 16 && (FfnDim & 255) == 0;

                    wan.AdaLn(xTile, yTile, mShift1, mScale1, cnt, Dim);
                    wan.FloatToHalf(yTile, x16Tile, cnt * Dim);
                    MetalLinear(blk.Ffn0, curSlab, L.OffFfn0_W, L.OffFfn0_B, L.OffFfn0_LD, L.OffFfn0_LU, yTile, x16Tile, _mFfn, cnt, Dim, FfnDim, canHalfTile);

                    wan.Gelu(_mFfn, cnt * FfnDim);
                    wan.FloatToHalf(_mFfn, ffn16Tile, cnt * FfnDim);
                    MetalLinear(blk.Ffn2, curSlab, L.OffFfn2_W, L.OffFfn2_B, L.OffFfn2_LD, L.OffFfn2_LU, _mFfn, ffn16Tile, tmpTile, cnt, FfnDim, Dim, canHalfFfn);
                    wan.ResidualGated(xTile, tmpTile, mGate1, cnt * Dim, Dim);
                }

                ctx.EndBatchAndWait();
            }
            catch
            {
                ctx.CancelBatch();
                throw;
            }
        }

        var output = new float[xTokens.Length];
        new Span<float>((void*)_mX.ContentsPtr, output.Length).CopyTo(output);
        return output;
    }

    private void ReleaseMetalBuffers()
    {
        if (_metalCtx == null) return;
        _metalCtx.Synchronize();
        FreeMetalResidentBlocks();
        FreeMetalSlice(ref _mX, _metalCtx); FreeMetalSlice(ref _mY, _metalCtx); FreeMetalSlice(ref _mTmp, _metalCtx);
        FreeMetalSlice(ref _mFfn, _metalCtx); FreeMetalSlice(ref _mX16, _metalCtx);
        FreeMetalSlice(ref _mK16, _metalCtx); FreeMetalSlice(ref _mV16, _metalCtx);
        FreeMetalSlice(ref _mTxt, _metalCtx); FreeMetalSlice(ref _mImg, _metalCtx);
        FreeMetalSlice(ref _mTxtH, _metalCtx); FreeMetalSlice(ref _mImgH, _metalCtx);
        FreeMetalSlice(ref _mKTxt, _metalCtx); FreeMetalSlice(ref _mVTxt, _metalCtx);
        FreeMetalSlice(ref _mKImg, _metalCtx); FreeMetalSlice(ref _mVImg, _metalCtx);
        FreeMetalSlice(ref _mAudio, _metalCtx); FreeMetalSlice(ref _mAudio16, _metalCtx);
        FreeMetalSlice(ref _mAudioK, _metalCtx); FreeMetalSlice(ref _mAudioV, _metalCtx);
        FreeMetalSlice(ref _mAudioK16, _metalCtx); FreeMetalSlice(ref _mAudioV16, _metalCtx);
        FreeMetalSlice(ref _mAudioPos, _metalCtx);
        FreeMetalSlice(ref _mRefMasks, _metalCtx); FreeMetalSlice(ref _mMaskInvSums, _metalCtx);
        FreeMetalSlice(ref _mRefAttnMap, _metalCtx); FreeMetalSlice(ref _mVisualPos, _metalCtx);
        FreeMetalSlice(ref _mLoraMid, _metalCtx);
        FreeMetalSlice(ref _mSpargeQMeans, _metalCtx); FreeMetalSlice(ref _mSpargeKMeans, _metalCtx); FreeMetalSlice(ref _mSpargeMask, _metalCtx);
        _mCapTok = _mCapFfn = _mCapTxt = _mCapImg = _mCapAudioTok = _mCapAudioPos = _mCapRefMask = _mCapLoraMid = _mCapSpargeBytes = 0;
    }

    private void DisposeMetal()
    {
        _metalReady = false;
        if (_metalCtx != null)
        {
            ReleaseMetalBuffers();
            FreeMetalSlice(ref _mRopeCos, _metalCtx); FreeMetalSlice(ref _mRopeSin, _metalCtx);
            FreeMetalSlice(ref _mSlot[0], _metalCtx); FreeMetalSlice(ref _mSlot[1], _metalCtx);
            _mCapRope = 0;
        }
        _metalWan?.Dispose(); _metalWan = null;
        _metalInf?.Dispose(); _metalInf = null;
        _metalCtx?.Dispose(); _metalCtx = null;
    }
}
