namespace Glacier.Media.Video.Ltx2;

using System;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

public sealed unsafe partial class Ltx2DiT
{
    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;
    private Ltx2MetalKernels? _metalLtx;
    private MetalWorkspace? _metalWs;
    private bool _metalRopeUploaded;
    private bool _metalZeroCopyMmap;

    private bool IsMetalAccelerated => _metalCtx != null && _metalInf != null && _metalLtx != null;
    public bool IsMetalZeroCopyMmapActive => _metalZeroCopyMmap;

    private sealed class MetalWorkspace : IDisposable
    {
        private readonly MetalContext _ctx;
        public int VideoCap, AudioCap, VTxtCap, ATxtCap;

        public MetalBufferSlice MmapSlabs;
        public ulong MmapAlignedBase;
        public MetalBufferSlice Slab0, Slab1;
        public bool UsesZeroCopyMmap => !MmapSlabs.IsEmpty;
        public MetalBufferSlice VX, VY, VQ, VK, VV, VAttn, VFfn, VTxt;
        public MetalBufferSlice VYH, VAttnH, VFfnH, VTxtH, VTxtK, VTxtV, CmVAttnH;
        public MetalBufferSlice AX, AY, AQ, AK, AV, AAttn, AFfn, ATxt;
        public MetalBufferSlice AYH, AAttnH, AFfnH, ATxtH, ATxtK, ATxtV, CmAAttnH;
        public MetalBufferSlice CmVQ, CmAK, CmAV, CmVAttn, CmAQ, CmVK, CmVV, CmAAttn;
        public MetalBufferSlice OnesV, OnesA, VMod0, VMod1, AMod0, AMod1, VCaMod0, VCaMod1, ACaMod0, ACaMod1;
        public MetalBufferSlice VModAll, AModAll, VCaModAll, ACaModAll;
        public MetalBufferSlice VModClean0, VModClean1, VCaModClean0, VCaModClean1, VModCleanAll, VCaModCleanAll;
        public MetalBufferSlice VRopeCos, VRopeSin, VCaRopeCos, VCaRopeSin, ARopeCos, ARopeSin;

        public MetalWorkspace(MetalContext ctx, nuint slabBytes, MetalBufferSlice mmapSlabs = default, ulong mmapAlignedBase = 0)
        {
            _ctx = ctx;
            MmapSlabs = mmapSlabs;
            MmapAlignedBase = mmapAlignedBase;
            if (mmapSlabs.IsEmpty)
            {
                Slab0 = ctx.AllocateSlice(slabBytes);
                Slab1 = ctx.AllocateSlice(slabBytes);
            }
        }

        public void Ensure(int vTokens, int aFrames, int vTxtTokens, int aTxtTokens, Ltx2TransformerConfig cfg)
        {
            int vDim = cfg.VideoDim, aDim = cfg.AudioDim;

            if (OnesV.IsEmpty)
            {
                OnesV = AllocOnes(vDim);
                OnesA = AllocOnes(aDim);
                if (UsesZeroCopyMmap)
                {
                    int nl = cfg.NumLayers;
                    VModAll = AllocF32(nl * 6 * vDim);
                    AModAll = AllocF32(nl * 6 * aDim);
                    VCaModAll = AllocF32(nl * 5 * vDim);
                    ACaModAll = AllocF32(nl * 5 * aDim);
                }
                else
                {
                    VMod0 = AllocF32(6 * vDim); VMod1 = AllocF32(6 * vDim);
                    AMod0 = AllocF32(6 * aDim); AMod1 = AllocF32(6 * aDim);
                    VCaMod0 = AllocF32(5 * vDim); VCaMod1 = AllocF32(5 * vDim);
                    ACaMod0 = AllocF32(5 * aDim); ACaMod1 = AllocF32(5 * aDim);
                }
            }

            if (vTokens > VideoCap)
            {
                FreeVideo();
                VideoCap = vTokens;
                VX = AllocF32(vTokens * vDim); VY = AllocF32(vTokens * vDim);
                VQ = AllocF32(vTokens * vDim); VK = AllocF32(vTokens * vDim); VV = AllocF32(vTokens * vDim);
                VAttn = AllocF32(vTokens * vDim); VFfn = AllocF32(vTokens * cfg.VideoFfnDim);
                VYH = AllocF16(vTokens * vDim); VAttnH = AllocF16(vTokens * vDim); VFfnH = AllocF16(vTokens * cfg.VideoFfnDim);
                CmVQ = AllocF32(vTokens * aDim); CmVAttn = AllocF32(vTokens * aDim); CmVAttnH = AllocF16(vTokens * aDim);
                CmVK = AllocF32(vTokens * aDim); CmVV = AllocF32(vTokens * aDim);
                VRopeCos = AllocF32(vTokens * (vDim / 2));
                VRopeSin = AllocF32(vTokens * (vDim / 2));
                VCaRopeCos = AllocF32(vTokens * (aDim / 2));
                VCaRopeSin = AllocF32(vTokens * (aDim / 2));
            }

            if (aFrames > AudioCap)
            {
                FreeAudio();
                AudioCap = aFrames;
                AX = AllocF32(aFrames * aDim); AY = AllocF32(aFrames * aDim);
                AQ = AllocF32(aFrames * aDim); AK = AllocF32(aFrames * aDim); AV = AllocF32(aFrames * aDim);
                AAttn = AllocF32(aFrames * aDim); AFfn = AllocF32(aFrames * cfg.AudioFfnDim);
                AYH = AllocF16(aFrames * aDim); AAttnH = AllocF16(aFrames * aDim); AFfnH = AllocF16(aFrames * cfg.AudioFfnDim);
                CmAK = AllocF32(aFrames * aDim); CmAV = AllocF32(aFrames * aDim);
                CmAQ = AllocF32(aFrames * aDim); CmAAttn = AllocF32(aFrames * aDim); CmAAttnH = AllocF16(aFrames * aDim);
                ARopeCos = AllocF32(aFrames * (aDim / 2));
                ARopeSin = AllocF32(aFrames * (aDim / 2));
            }

            if (vTxtTokens > VTxtCap)
            {
                Free(ref VTxt); Free(ref VTxtH); Free(ref VTxtK); Free(ref VTxtV); VTxtCap = vTxtTokens;
                int cap = Math.Max(1, vTxtTokens);
                VTxt = AllocF32(cap * cfg.CrossAttentionDim);
                VTxtH = AllocF16(cap * cfg.CrossAttentionDim);
                VTxtK = AllocF32(cap * vDim);
                VTxtV = AllocF32(cap * vDim);
            }

            if (aTxtTokens > ATxtCap)
            {
                Free(ref ATxt); Free(ref ATxtH); Free(ref ATxtK); Free(ref ATxtV); ATxtCap = aTxtTokens;
                int cap = Math.Max(1, aTxtTokens);
                ATxt = AllocF32(cap * cfg.AudioCrossAttentionDim);
                ATxtH = AllocF16(cap * cfg.AudioCrossAttentionDim);
                ATxtK = AllocF32(cap * aDim);
                ATxtV = AllocF32(cap * aDim);
            }
        }

        private MetalBufferSlice AllocF32(int count) => _ctx.AllocateSlice((nuint)checked((long)count * sizeof(float)));
        private MetalBufferSlice AllocF16(int count) => _ctx.AllocateSlice((nuint)checked((long)count * sizeof(ushort)));
        private MetalBufferSlice AllocOnes(int count)
        {
            var s = AllocF32(count);
            var span = new Span<float>((void*)s.ContentsPtr, count);
            span.Fill(1f);
            return s;
        }
        private void Free(ref MetalBufferSlice s)
        {
            if (!s.IsEmpty) { _ctx.FreeDevice(s.ContentsPtr); s = default; }
        }
        private void FreeVideo()
        {
            Free(ref VX); Free(ref VY); Free(ref VQ); Free(ref VK); Free(ref VV);
            Free(ref VAttn); Free(ref VFfn);
            Free(ref VYH); Free(ref VAttnH); Free(ref VFfnH); Free(ref CmVAttnH);
            Free(ref CmVQ); Free(ref CmVAttn); Free(ref CmVK); Free(ref CmVV);
            Free(ref VRopeCos); Free(ref VRopeSin); Free(ref VCaRopeCos); Free(ref VCaRopeSin);
        }
        private void FreeAudio()
        {
            Free(ref AX); Free(ref AY); Free(ref AQ); Free(ref AK); Free(ref AV);
            Free(ref AAttn); Free(ref AFfn);
            Free(ref AYH); Free(ref AAttnH); Free(ref AFfnH); Free(ref CmAAttnH);
            Free(ref CmAK); Free(ref CmAV); Free(ref CmAQ); Free(ref CmAAttn);
            Free(ref ARopeCos); Free(ref ARopeSin);
        }
        public void Dispose()
        {
            FreeVideo(); FreeAudio();
            Free(ref VTxt); Free(ref ATxt); Free(ref VTxtH); Free(ref ATxtH);
            Free(ref VTxtK); Free(ref VTxtV); Free(ref ATxtK); Free(ref ATxtV);
            Free(ref OnesV); Free(ref OnesA);
            Free(ref VMod0); Free(ref VMod1); Free(ref AMod0); Free(ref AMod1);
            Free(ref VCaMod0); Free(ref VCaMod1); Free(ref ACaMod0); Free(ref ACaMod1);
            Free(ref VModAll); Free(ref AModAll); Free(ref VCaModAll); Free(ref ACaModAll);
            Free(ref VModClean0); Free(ref VModClean1); Free(ref VCaModClean0); Free(ref VCaModClean1); Free(ref VModCleanAll); Free(ref VCaModCleanAll);
            Free(ref Slab0); Free(ref Slab1);
            Free(ref MmapSlabs);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void TryInitMetal(MediaDevicePreference preference)
    {
        if (!OperatingSystem.IsMacOS()) return;
        if (preference is MediaDevicePreference.Cpu or MediaDevicePreference.Cuda or MediaDevicePreference.Hip) return;
        if (WeightPrecision is not (Ltx2WeightPrecision.Bf16 or Ltx2WeightPrecision.Q8_0 or Ltx2WeightPrecision.Q4_0 or Ltx2WeightPrecision.Q4_K)) return;

        MetalContext? ctx = null;
        MetalInferenceKernels? inf = null;
        Ltx2MetalKernels? ltx = null;
        MetalBufferSlice mmapSlabs = default;
        ulong mmapAlignedBase = 0;
        try
        {
            if (!MetalContext.IsSupported) return;
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            ltx = new Ltx2MetalKernels(ctx);

            if (_slabCache != null && Config.NumLayers > 0 && BlockLayout.TotalBytes > 0)
            {
                var (firstPtr, _) = _slabCache.GetBlockPointer(0);
                ulong totalRaw = checked((ulong)Config.NumLayers * (ulong)BlockLayout.TotalBytes);
                ulong pageSize = MetalDriver.GetPageSize();
                ulong mask = ~(pageSize - 1UL);
                ulong firstAddr = (ulong)firstPtr;
                ulong alignedStart = firstAddr & mask;
                ulong endAddr = checked(firstAddr + totalRaw);
                ulong alignedEnd = checked(endAddr + pageSize - 1UL) & mask;
                ulong alignedLen = alignedEnd - alignedStart;
                if (alignedLen <= ctx.MaxBufferLength &&
                    ctx.CanAllocate((nuint)alignedLen, out string? noCopyDeny) &&
                    ctx.TryCreateBufferNoCopy((IntPtr)alignedStart, (nuint)alignedLen, out MetalBufferSlice mapped))
                {
                    mmapSlabs = mapped;
                    mmapAlignedBase = alignedStart;
                }
                else
                {
                    GlacierDiagnostics.LogInformation($"[Ltx2DiT] Skipping zero-copy mmap slab ({alignedLen / (1024.0 * 1024.0):F1} MiB); using 2-slot streaming. ({ctx.GetMemoryTelemetrySummary()})");
                }
            }

            _metalWs = new MetalWorkspace(ctx, (nuint)BlockLayout.TotalBytes, mmapSlabs, mmapAlignedBase);
            _metalZeroCopyMmap = !mmapSlabs.IsEmpty;
            _metalCtx = ctx;
            _metalInf = inf;
            _metalLtx = ltx;
            _metalRopeUploaded = false;
            GlacierDiagnostics.LogInformation($"[Ltx2DiT] Using Apple Metal UMA on {ctx.DeviceName} ({ctx.ArchString}, Metal4={ctx.SupportsMetal4}, ZeroCopyMmap={_metalZeroCopyMmap}; {ctx.GetMemoryTelemetrySummary()}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Ltx2DiT] Metal init skipped ({ex.Message}); falling back to CPU SIMD.", ex);
            _metalWs?.Dispose(); _metalWs = null;
            _metalZeroCopyMmap = false;
            ltx?.Dispose(); inf?.Dispose(); ctx?.Dispose();
        }
    }

    private void ExecuteBlocksMetal(
        float[] vX, int vTokens,
        float[] aX, int aFrames,
        float[] vTxt, int numVTxt,
        float[] aTxt, int numATxt,
        float[] vTemb, float[] aTemb,
        float[] vCaSs, float[] vCaGate,
        float[] aCaSs, float[] aCaGate,
        int prefTok = 0, int suffTok = 0,
        float[]? vTembClean = null, float[]? vCaSsClean = null, float[]? vCaGateClean = null,
        bool skipA2vCrossAttn = false)
    {
        bool hasCond = (prefTok > 0 || suffTok > 0) && vTembClean != null && vCaSsClean != null && vCaGateClean != null;
        int midTok = vTokens - prefTok - suffTok;
        MetalContext ctx = _metalCtx!;
        MetalInferenceKernels inf = _metalInf!;
        Ltx2MetalKernels ltx = _metalLtx!;
        MetalWorkspace ws = _metalWs!;
        GgufType wType = Ltx2WeightQuantizer.ToGgufType(WeightPrecision);

        ws.Ensure(vTokens, aFrames, numVTxt, numATxt, Config);

        int vDim = Config.VideoDim, aDim = Config.AudioDim;
        int vHeads = Config.NumAttentionHeads, vHeadDim = Config.AttentionHeadDim;
        int aHeads = Config.AudioNumAttentionHeads, aHeadDim = Config.AudioAttentionHeadDim;
        float vScale = 1f / MathF.Sqrt(vHeadDim), aScale = 1f / MathF.Sqrt(aHeadDim);

        if (hasCond)
        {
            if (ws.UsesZeroCopyMmap && ws.VModCleanAll.IsEmpty)
            {
                ws.VModCleanAll = ctx.AllocateSlice((nuint)checked((long)Config.NumLayers * 6 * vDim * sizeof(float)));
                ws.VCaModCleanAll = ctx.AllocateSlice((nuint)checked((long)Config.NumLayers * 5 * vDim * sizeof(float)));
            }
            else if (!ws.UsesZeroCopyMmap && ws.VModClean0.IsEmpty)
            {
                ws.VModClean0 = ctx.AllocateSlice((nuint)checked((long)6 * vDim * sizeof(float)));
                ws.VModClean1 = ctx.AllocateSlice((nuint)checked((long)6 * vDim * sizeof(float)));
                ws.VCaModClean0 = ctx.AllocateSlice((nuint)checked((long)5 * vDim * sizeof(float)));
                ws.VCaModClean1 = ctx.AllocateSlice((nuint)checked((long)5 * vDim * sizeof(float)));
            }
        }

        if (!_metalRopeUploaded)
        {
            _vRopeCos.AsSpan().CopyTo(new Span<float>((void*)ws.VRopeCos.ContentsPtr, _vRopeCos.Length));
            _vRopeSin.AsSpan().CopyTo(new Span<float>((void*)ws.VRopeSin.ContentsPtr, _vRopeSin.Length));
            _vCaRopeCos.AsSpan().CopyTo(new Span<float>((void*)ws.VCaRopeCos.ContentsPtr, _vCaRopeCos.Length));
            _vCaRopeSin.AsSpan().CopyTo(new Span<float>((void*)ws.VCaRopeSin.ContentsPtr, _vCaRopeSin.Length));
            _aRopeCos.AsSpan().CopyTo(new Span<float>((void*)ws.ARopeCos.ContentsPtr, _aRopeCos.Length));
            _aRopeSin.AsSpan().CopyTo(new Span<float>((void*)ws.ARopeSin.ContentsPtr, _aRopeSin.Length));
            _metalRopeUploaded = true;
        }

        // Zero-copy UMA writes directly into shared MTLBuffer memory
        vX.AsSpan(0, vTokens * vDim).CopyTo(new Span<float>((void*)ws.VX.ContentsPtr, vTokens * vDim));
        aX.AsSpan(0, aFrames * aDim).CopyTo(new Span<float>((void*)ws.AX.ContentsPtr, aFrames * aDim));
        if (numVTxt > 0) vTxt.AsSpan().CopyTo(new Span<float>((void*)ws.VTxt.ContentsPtr, vTxt.Length));
        if (numATxt > 0) aTxt.AsSpan().CopyTo(new Span<float>((void*)ws.ATxt.ContentsPtr, aTxt.Length));
        bool needTxtHalf = inf.HasMppMatMul && (numVTxt > 0 || numATxt > 0);

        nuint vSB = (nuint)(vDim * sizeof(float)), aSB = (nuint)(aDim * sizeof(float));

        void FillMod(int b, MetalBufferSlice dstVMod, MetalBufferSlice dstAMod, MetalBufferSlice dstVCaMod, MetalBufferSlice dstACaMod)
        {
            ReadOnlySpan<byte> slab = GetPackedBlockSpan(b);
            ReadOnlySpan<float> vTbl = SliceF32(slab, BlockLayout.VScaleShift);
            ReadOnlySpan<float> aTbl = SliceF32(slab, BlockLayout.AScaleShift);
            ReadOnlySpan<float> vCaTbl = SliceF32(slab, BlockLayout.VA2VScaleShift);
            ReadOnlySpan<float> aCaTbl = SliceF32(slab, BlockLayout.AA2VScaleShift);

            var vModSpan = new Span<float>((void*)dstVMod.ContentsPtr, 6 * vDim);
            var aModSpan = new Span<float>((void*)dstAMod.ContentsPtr, 6 * aDim);
            var vCaSpan = new Span<float>((void*)dstVCaMod.ContentsPtr, 5 * vDim);
            var aCaSpan = new Span<float>((void*)dstACaMod.ContentsPtr, 5 * aDim);

            for (int i = 0; i < 6 * vDim; i++) vModSpan[i] = vTbl[i] + vTemb[i];
            for (int i = 0; i < 6 * aDim; i++) aModSpan[i] = aTbl[i] + aTemb[i];
            for (int i = 0; i < 4 * vDim; i++) vCaSpan[i] = vCaTbl[i] + vCaSs[i];
            for (int i = 0; i < vDim; i++) vCaSpan[4 * vDim + i] = vCaTbl[4 * vDim + i] + vCaGate[i];
            for (int i = 0; i < 4 * aDim; i++) aCaSpan[i] = aCaTbl[i] + aCaSs[i];
            for (int i = 0; i < aDim; i++) aCaSpan[4 * aDim + i] = aCaTbl[4 * aDim + i] + aCaGate[i];
        }

        void FillCleanMod(int b, MetalBufferSlice dstVModC, MetalBufferSlice dstVCaModC)
        {
            ReadOnlySpan<byte> slab = GetPackedBlockSpan(b);
            ReadOnlySpan<float> vTbl = SliceF32(slab, BlockLayout.VScaleShift);
            ReadOnlySpan<float> vCaTbl = SliceF32(slab, BlockLayout.VA2VScaleShift);
            var vModSpan = new Span<float>((void*)dstVModC.ContentsPtr, 6 * vDim);
            var vCaSpan = new Span<float>((void*)dstVCaModC.ContentsPtr, 5 * vDim);
            for (int i = 0; i < 6 * vDim; i++) vModSpan[i] = vTbl[i] + vTembClean![i];
            for (int i = 0; i < 4 * vDim; i++) vCaSpan[i] = vCaTbl[i] + vCaSsClean![i];
            for (int i = 0; i < vDim; i++) vCaSpan[4 * vDim + i] = vCaTbl[4 * vDim + i] + vCaGateClean![i];
        }

        int colMask = wType == GgufType.Q4_K ? 255 : 31;
        bool forceFp32Gemm = string.Equals(Environment.GetEnvironmentVariable("GLACIER_METAL_FP32_GEMM"), "1", StringComparison.Ordinal);
        bool useMppHalf = inf.HasMppMatMul && !forceFp32Gemm && wType is GgufType.Q4_K or GgufType.Q8_0;
        Ltx2LoraWeights? activeLora = MathF.Abs(_activeLoraStrength) > 1e-8f ? _activeLora : null;

        void EncodeBlock(int layerIdx, MetalBufferSlice curSlab, MetalBufferSlice curVMod, MetalBufferSlice curAMod, MetalBufferSlice curVCaMod, MetalBufferSlice curACaMod, MetalBufferSlice curVModClean = default, MetalBufferSlice curVCaModClean = default)
        {
            MetalBufferSlice Slice(Ltx2SlabTensorSlice s) => curSlab.SubSlice((nuint)s.Offset, (nuint)s.ByteLength);
            bool hasLora = activeLora != null && activeLora.HasAnyForLayer(layerIdx);
            // Only write half-only activations (AdaLnToHalf / GeluToHalf) when TryLinearGemmHalfX is guaranteed
            // to accept the shape & type; otherwise m < 16 or unaligned cols would fall back to stale FP32 buffers.
            bool useHalfV = useMppHalf && !hasLora && vTokens >= 16 && (vDim & colMask) == 0 && (Config.VideoFfnDim & colMask) == 0;
            bool useHalfA = useMppHalf && !hasLora && aFrames >= 16 && (aDim & colMask) == 0 && (Config.AudioFfnDim & colMask) == 0;
            bool useHalfCmV = useHalfV && (aDim & colMask) == 0;
            bool useHalfVTxt = useMppHalf && !hasLora && numVTxt >= 16 && (Config.CrossAttentionDim & colMask) == 0;
            bool useHalfATxt = useMppHalf && !hasLora && numATxt >= 16 && (Config.AudioCrossAttentionDim & colMask) == 0;

            void Linear(Ltx2SlabTensorSlice w, Ltx2SlabTensorSlice b, MetalBufferSlice xF32, MetalBufferSlice xHalf, MetalBufferSlice y, int m, Ltx2LoraTarget loraTarget, bool allowHalf)
            {
                if (allowHalf && inf.TryLinearGemmHalfX(wType, Slice(w), xHalf, Slice(b), y, (uint)m, (uint)w.Rows, (uint)w.Cols, hasBias: true))
                    return;
                inf.LinearGemm(wType, Slice(w), xF32, Slice(b), y, (uint)m, (uint)w.Rows, (uint)w.Cols, hasBias: true, useFp16TensorCore: true);
                if (hasLora && activeLora!.TryGet(layerIdx, loraTarget, out var pair))
                {
                    // Zero-copy UMA: wait for pending Metal batch, apply low-rank delta directly on shared pages, resume batch.
                    bool wasBatch = ctx.IsBatchActive;
                    if (wasBatch) ctx.EndBatchAndWait();
                    int need = checked(m * pair.Rank);
                    if (_loraScratch == null || _loraScratch.Length < need)
                        _loraScratch = new float[need];
                    pair.ApplyDelta(
                        new ReadOnlySpan<float>((void*)xF32.ContentsPtr, checked(m * pair.Cols)),
                        new Span<float>((void*)y.ContentsPtr, checked(m * pair.Rows)),
                        m,
                        _activeLoraStrength,
                        _loraScratch);
                    if (wasBatch) ctx.BeginBatch();
                }
            }

            void AdaLnVideoM(bool useHalf, bool isCrossAttn, nuint shiftOff, nuint scaleOff)
            {
                MetalBufferSlice noisy = isCrossAttn ? curVCaMod : curVMod;
                MetalBufferSlice clean = isCrossAttn ? curVCaModClean : curVModClean;
                if (!hasCond)
                {
                    if (useHalf) ltx.AdaLnToHalf(ws.VX, ws.VYH, noisy.SubSlice(shiftOff, vSB), noisy.SubSlice(scaleOff, vSB), vTokens, vDim);
                    else ltx.AdaLn(ws.VX, ws.VY, noisy.SubSlice(shiftOff, vSB), noisy.SubSlice(scaleOff, vSB), vTokens, vDim);
                    return;
                }
                nuint f32TokBytes = (nuint)vDim * sizeof(float);
                nuint f16TokBytes = (nuint)vDim * sizeof(ushort);
                if (prefTok > 0)
                {
                    if (useHalf) ltx.AdaLnToHalf(ws.VX.SubSlice(0, (nuint)prefTok * f32TokBytes), ws.VYH.SubSlice(0, (nuint)prefTok * f16TokBytes), clean.SubSlice(shiftOff, vSB), clean.SubSlice(scaleOff, vSB), prefTok, vDim);
                    else ltx.AdaLn(ws.VX.SubSlice(0, (nuint)prefTok * f32TokBytes), ws.VY.SubSlice(0, (nuint)prefTok * f32TokBytes), clean.SubSlice(shiftOff, vSB), clean.SubSlice(scaleOff, vSB), prefTok, vDim);
                }
                if (midTok > 0)
                {
                    if (useHalf) ltx.AdaLnToHalf(ws.VX.SubSlice((nuint)prefTok * f32TokBytes, (nuint)midTok * f32TokBytes), ws.VYH.SubSlice((nuint)prefTok * f16TokBytes, (nuint)midTok * f16TokBytes), noisy.SubSlice(shiftOff, vSB), noisy.SubSlice(scaleOff, vSB), midTok, vDim);
                    else ltx.AdaLn(ws.VX.SubSlice((nuint)prefTok * f32TokBytes, (nuint)midTok * f32TokBytes), ws.VY.SubSlice((nuint)prefTok * f32TokBytes, (nuint)midTok * f32TokBytes), noisy.SubSlice(shiftOff, vSB), noisy.SubSlice(scaleOff, vSB), midTok, vDim);
                }
                if (suffTok > 0)
                {
                    nuint off = (nuint)(prefTok + midTok);
                    if (useHalf) ltx.AdaLnToHalf(ws.VX.SubSlice(off * f32TokBytes, (nuint)suffTok * f32TokBytes), ws.VYH.SubSlice(off * f16TokBytes, (nuint)suffTok * f16TokBytes), clean.SubSlice(shiftOff, vSB), clean.SubSlice(scaleOff, vSB), suffTok, vDim);
                    else ltx.AdaLn(ws.VX.SubSlice(off * f32TokBytes, (nuint)suffTok * f32TokBytes), ws.VY.SubSlice(off * f32TokBytes, (nuint)suffTok * f32TokBytes), clean.SubSlice(shiftOff, vSB), clean.SubSlice(scaleOff, vSB), suffTok, vDim);
                }
            }

            void ResidualGatedVideoM(MetalBufferSlice update, bool isCrossAttn, nuint gateOff)
            {
                MetalBufferSlice noisy = isCrossAttn ? curVCaMod : curVMod;
                MetalBufferSlice clean = isCrossAttn ? curVCaModClean : curVModClean;
                if (!hasCond)
                {
                    ltx.ResidualGated(ws.VX, update, noisy.SubSlice(gateOff, vSB), vTokens * vDim, vDim);
                    return;
                }
                nuint f32TokBytes = (nuint)vDim * sizeof(float);
                if (prefTok > 0)
                    ltx.ResidualGated(ws.VX.SubSlice(0, (nuint)prefTok * f32TokBytes), update.SubSlice(0, (nuint)prefTok * f32TokBytes), clean.SubSlice(gateOff, vSB), prefTok * vDim, vDim);
                if (midTok > 0)
                    ltx.ResidualGated(ws.VX.SubSlice((nuint)prefTok * f32TokBytes, (nuint)midTok * f32TokBytes), update.SubSlice((nuint)prefTok * f32TokBytes, (nuint)midTok * f32TokBytes), noisy.SubSlice(gateOff, vSB), midTok * vDim, vDim);
                if (suffTok > 0)
                {
                    nuint off = (nuint)(prefTok + midTok);
                    ltx.ResidualGated(ws.VX.SubSlice(off * f32TokBytes, (nuint)suffTok * f32TokBytes), update.SubSlice(off * f32TokBytes, (nuint)suffTok * f32TokBytes), clean.SubSlice(gateOff, vSB), suffTok * vDim, vDim);
                }
            }

            // 1a. Video Self-Attention
            AdaLnVideoM(useHalfV, isCrossAttn: false, 0, vSB);
            Linear(BlockLayout.VAttn1Q_W, BlockLayout.VAttn1Q_B, ws.VY, ws.VYH, ws.VQ, vTokens, Ltx2LoraTarget.VAttn1Q, useHalfV);
            Linear(BlockLayout.VAttn1K_W, BlockLayout.VAttn1K_B, ws.VY, ws.VYH, ws.VK, vTokens, Ltx2LoraTarget.VAttn1K, useHalfV);
            Linear(BlockLayout.VAttn1V_W, BlockLayout.VAttn1V_B, ws.VY, ws.VYH, ws.VV, vTokens, Ltx2LoraTarget.VAttn1V, useHalfV);
            ltx.RmsNormRopeSplitHeadBand(ws.VQ, Slice(BlockLayout.VAttn1NormQ), ws.VRopeCos, ws.VRopeSin, vTokens, vHeads, vHeadDim, Config.NormEps);
            ltx.RmsNormRopeSplitHeadBand(ws.VK, Slice(BlockLayout.VAttn1NormK), ws.VRopeCos, ws.VRopeSin, vTokens, vHeads, vHeadDim, Config.NormEps);
            ltx.AttentionFlash(ws.VQ, ws.VK, ws.VV, ws.VAttn, vHeads, vHeadDim, vTokens, vTokens, vScale);
            if (useHalfV) inf.FloatToHalf(ws.VAttn, ws.VAttnH, (uint)(vTokens * vDim));
            Linear(BlockLayout.VAttn1O_W, BlockLayout.VAttn1O_B, ws.VAttn, ws.VAttnH, ws.VY, vTokens, Ltx2LoraTarget.VAttn1O, useHalfV);
            ResidualGatedVideoM(ws.VY, isCrossAttn: false, 2 * vSB);

            // 1b. Audio Self-Attention
            if (useHalfA) ltx.AdaLnToHalf(ws.AX, ws.AYH, curAMod.SubSlice(0, aSB), curAMod.SubSlice(aSB, aSB), aFrames, aDim);
            else ltx.AdaLn(ws.AX, ws.AY, curAMod.SubSlice(0, aSB), curAMod.SubSlice(aSB, aSB), aFrames, aDim);
            Linear(BlockLayout.AAttn1Q_W, BlockLayout.AAttn1Q_B, ws.AY, ws.AYH, ws.AQ, aFrames, Ltx2LoraTarget.AAttn1Q, useHalfA);
            Linear(BlockLayout.AAttn1K_W, BlockLayout.AAttn1K_B, ws.AY, ws.AYH, ws.AK, aFrames, Ltx2LoraTarget.AAttn1K, useHalfA);
            Linear(BlockLayout.AAttn1V_W, BlockLayout.AAttn1V_B, ws.AY, ws.AYH, ws.AV, aFrames, Ltx2LoraTarget.AAttn1V, useHalfA);
            ltx.RmsNormRopeSplitHeadBand(ws.AQ, Slice(BlockLayout.AAttn1NormQ), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            ltx.RmsNormRopeSplitHeadBand(ws.AK, Slice(BlockLayout.AAttn1NormK), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            ltx.AttentionFlash(ws.AQ, ws.AK, ws.AV, ws.AAttn, aHeads, aHeadDim, aFrames, aFrames, aScale);
            if (useHalfA) inf.FloatToHalf(ws.AAttn, ws.AAttnH, (uint)(aFrames * aDim));
            Linear(BlockLayout.AAttn1O_W, BlockLayout.AAttn1O_B, ws.AAttn, ws.AAttnH, ws.AY, aFrames, Ltx2LoraTarget.AAttn1O, useHalfA);
            ltx.ResidualGated(ws.AX, ws.AY, curAMod.SubSlice(2 * aSB, aSB), aFrames * aDim, aDim);

            // 2a. Video Text Cross-Attention
            if (numVTxt > 0)
            {
                inf.RmsNorm(ws.VX, ws.OnesV, ws.VY, (uint)vTokens, (uint)vDim, Config.NormEps);
                if (useHalfV) inf.FloatToHalf(ws.VY, ws.VYH, (uint)(vTokens * vDim));
                Linear(BlockLayout.VAttn2Q_W, BlockLayout.VAttn2Q_B, ws.VY, ws.VYH, ws.VQ, vTokens, Ltx2LoraTarget.VAttn2Q, useHalfV);
                Linear(BlockLayout.VAttn2K_W, BlockLayout.VAttn2K_B, ws.VTxt, ws.VTxtH, ws.VTxtK, numVTxt, Ltx2LoraTarget.VAttn2K, useHalfVTxt);
                Linear(BlockLayout.VAttn2V_W, BlockLayout.VAttn2V_B, ws.VTxt, ws.VTxtH, ws.VTxtV, numVTxt, Ltx2LoraTarget.VAttn2V, useHalfVTxt);
                inf.RmsNorm(ws.VQ, Slice(BlockLayout.VAttn2NormQ), ws.VQ, (uint)vTokens, (uint)vDim, Config.NormEps);
                inf.RmsNorm(ws.VTxtK, Slice(BlockLayout.VAttn2NormK), ws.VTxtK, (uint)numVTxt, (uint)vDim, Config.NormEps);
                ltx.AttentionFlash(ws.VQ, ws.VTxtK, ws.VTxtV, ws.VAttn, vHeads, vHeadDim, vTokens, numVTxt, vScale);
                if (useHalfV) inf.FloatToHalf(ws.VAttn, ws.VAttnH, (uint)(vTokens * vDim));
                Linear(BlockLayout.VAttn2O_W, BlockLayout.VAttn2O_B, ws.VAttn, ws.VAttnH, ws.VY, vTokens, Ltx2LoraTarget.VAttn2O, useHalfV);
                ltx.VecAdd(ws.VX, ws.VY, vTokens * vDim);
            }

            // 2b. Audio Text Cross-Attention
            if (numATxt > 0)
            {
                inf.RmsNorm(ws.AX, ws.OnesA, ws.AY, (uint)aFrames, (uint)aDim, Config.NormEps);
                if (useHalfA) inf.FloatToHalf(ws.AY, ws.AYH, (uint)(aFrames * aDim));
                Linear(BlockLayout.AAttn2Q_W, BlockLayout.AAttn2Q_B, ws.AY, ws.AYH, ws.AQ, aFrames, Ltx2LoraTarget.AAttn2Q, useHalfA);
                Linear(BlockLayout.AAttn2K_W, BlockLayout.AAttn2K_B, ws.ATxt, ws.ATxtH, ws.ATxtK, numATxt, Ltx2LoraTarget.AAttn2K, useHalfATxt);
                Linear(BlockLayout.AAttn2V_W, BlockLayout.AAttn2V_B, ws.ATxt, ws.ATxtH, ws.ATxtV, numATxt, Ltx2LoraTarget.AAttn2V, useHalfATxt);
                inf.RmsNorm(ws.AQ, Slice(BlockLayout.AAttn2NormQ), ws.AQ, (uint)aFrames, (uint)aDim, Config.NormEps);
                inf.RmsNorm(ws.ATxtK, Slice(BlockLayout.AAttn2NormK), ws.ATxtK, (uint)numATxt, (uint)aDim, Config.NormEps);
                ltx.AttentionFlash(ws.AQ, ws.ATxtK, ws.ATxtV, ws.AAttn, aHeads, aHeadDim, aFrames, numATxt, aScale);
                if (useHalfA) inf.FloatToHalf(ws.AAttn, ws.AAttnH, (uint)(aFrames * aDim));
                Linear(BlockLayout.AAttn2O_W, BlockLayout.AAttn2O_B, ws.AAttn, ws.AAttnH, ws.AY, aFrames, Ltx2LoraTarget.AAttn2O, useHalfA);
                ltx.VecAdd(ws.AX, ws.AY, aFrames * aDim);
            }

            // 3. Bidirectional Audio <-> Video Cross-Modal Attention
            if (!skipA2vCrossAttn)
            {
                AdaLnVideoM(useHalfV, isCrossAttn: true, vSB, 0);
                if (useHalfA) ltx.AdaLnToHalf(ws.AX, ws.AYH, curACaMod.SubSlice(aSB, aSB), curACaMod.SubSlice(0, aSB), aFrames, aDim);
                else ltx.AdaLn(ws.AX, ws.AY, curACaMod.SubSlice(aSB, aSB), curACaMod.SubSlice(0, aSB), aFrames, aDim);
                Linear(BlockLayout.A2VQ_W, BlockLayout.A2VQ_B, ws.VY, ws.VYH, ws.CmVQ, vTokens, Ltx2LoraTarget.A2VQ, useHalfV);
                Linear(BlockLayout.A2VK_W, BlockLayout.A2VK_B, ws.AY, ws.AYH, ws.CmAK, aFrames, Ltx2LoraTarget.A2VK, useHalfA);
                Linear(BlockLayout.A2VV_W, BlockLayout.A2VV_B, ws.AY, ws.AYH, ws.CmAV, aFrames, Ltx2LoraTarget.A2VV, useHalfA);
                ltx.RmsNormRopeSplitHeadBand(ws.CmVQ, Slice(BlockLayout.A2VNormQ), ws.VCaRopeCos, ws.VCaRopeSin, vTokens, aHeads, aHeadDim, Config.NormEps);
                ltx.RmsNormRopeSplitHeadBand(ws.CmAK, Slice(BlockLayout.A2VNormK), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
                ltx.AttentionFlash(ws.CmVQ, ws.CmAK, ws.CmAV, ws.CmVAttn, aHeads, aHeadDim, vTokens, aFrames, aScale);
                if (useHalfCmV) inf.FloatToHalf(ws.CmVAttn, ws.CmVAttnH, (uint)(vTokens * aDim));
                Linear(BlockLayout.A2VO_W, BlockLayout.A2VO_B, ws.CmVAttn, ws.CmVAttnH, ws.VQ, vTokens, Ltx2LoraTarget.A2VO, useHalfCmV);
            }

            AdaLnVideoM(useHalfV, isCrossAttn: true, 3 * vSB, 2 * vSB);
            if (useHalfA) ltx.AdaLnToHalf(ws.AX, ws.AYH, curACaMod.SubSlice(3 * aSB, aSB), curACaMod.SubSlice(2 * aSB, aSB), aFrames, aDim);
            else ltx.AdaLn(ws.AX, ws.AY, curACaMod.SubSlice(3 * aSB, aSB), curACaMod.SubSlice(2 * aSB, aSB), aFrames, aDim);
            Linear(BlockLayout.V2AQ_W, BlockLayout.V2AQ_B, ws.AY, ws.AYH, ws.CmAQ, aFrames, Ltx2LoraTarget.V2AQ, useHalfA);
            Linear(BlockLayout.V2AK_W, BlockLayout.V2AK_B, ws.VY, ws.VYH, ws.CmVK, vTokens, Ltx2LoraTarget.V2AK, useHalfV);
            Linear(BlockLayout.V2AV_W, BlockLayout.V2AV_B, ws.VY, ws.VYH, ws.CmVV, vTokens, Ltx2LoraTarget.V2AV, useHalfV);
            ltx.RmsNormRopeSplitHeadBand(ws.CmAQ, Slice(BlockLayout.V2ANormQ), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            ltx.RmsNormRopeSplitHeadBand(ws.CmVK, Slice(BlockLayout.V2ANormK), ws.VCaRopeCos, ws.VCaRopeSin, vTokens, aHeads, aHeadDim, Config.NormEps);
            ltx.AttentionFlash(ws.CmAQ, ws.CmVK, ws.CmVV, ws.CmAAttn, aHeads, aHeadDim, aFrames, vTokens, aScale);
            if (useHalfA) inf.FloatToHalf(ws.CmAAttn, ws.CmAAttnH, (uint)(aFrames * aDim));
            Linear(BlockLayout.V2AO_W, BlockLayout.V2AO_B, ws.CmAAttn, ws.CmAAttnH, ws.AQ, aFrames, Ltx2LoraTarget.V2AO, useHalfA);

            if (!skipA2vCrossAttn)
                ResidualGatedVideoM(ws.VQ, isCrossAttn: true, 4 * vSB);
            ltx.ResidualGated(ws.AX, ws.AQ, curACaMod.SubSlice(4 * aSB, aSB), aFrames * aDim, aDim);

            // 4a. Video FFN
            AdaLnVideoM(useHalfV, isCrossAttn: false, 3 * vSB, 4 * vSB);
            Linear(BlockLayout.VFf0_W, BlockLayout.VFf0_B, ws.VY, ws.VYH, ws.VFfn, vTokens, Ltx2LoraTarget.VFf0, useHalfV);
            if (useHalfV) ltx.GeluToHalf(ws.VFfn, ws.VFfnH, vTokens * Config.VideoFfnDim);
            else ltx.Gelu(ws.VFfn, vTokens * Config.VideoFfnDim);
            Linear(BlockLayout.VFf2_W, BlockLayout.VFf2_B, ws.VFfn, ws.VFfnH, ws.VY, vTokens, Ltx2LoraTarget.VFf2, useHalfV);
            ResidualGatedVideoM(ws.VY, isCrossAttn: false, 5 * vSB);

            // 4b. Audio FFN
            if (useHalfA) ltx.AdaLnToHalf(ws.AX, ws.AYH, curAMod.SubSlice(3 * aSB, aSB), curAMod.SubSlice(4 * aSB, aSB), aFrames, aDim);
            else ltx.AdaLn(ws.AX, ws.AY, curAMod.SubSlice(3 * aSB, aSB), curAMod.SubSlice(4 * aSB, aSB), aFrames, aDim);
            Linear(BlockLayout.AFf0_W, BlockLayout.AFf0_B, ws.AY, ws.AYH, ws.AFfn, aFrames, Ltx2LoraTarget.AFf0, useHalfA);
            if (useHalfA) ltx.GeluToHalf(ws.AFfn, ws.AFfnH, aFrames * Config.AudioFfnDim);
            else ltx.Gelu(ws.AFfn, aFrames * Config.AudioFfnDim);
            Linear(BlockLayout.AFf2_W, BlockLayout.AFf2_B, ws.AFfn, ws.AFfnH, ws.AY, aFrames, Ltx2LoraTarget.AFf2, useHalfA);
            ltx.ResidualGated(ws.AX, ws.AY, curAMod.SubSlice(5 * aSB, aSB), aFrames * aDim, aDim);
        }

        if (ws.UsesZeroCopyMmap)
        {
            // Zero-copy mmap fast path: pre-fill all block modulations upfront and encode ALL blocks
            // into ONE single MTLCommandBuffer (48 round-trips/step -> 1 round-trip/step, 0 slab memcpy!).
            nuint vModStride = 6 * vSB, aModStride = 6 * aSB, vCaStride = 5 * vSB, aCaStride = 5 * aSB;
            for (int b = 0; b < Config.NumLayers; b++)
            {
                FillMod(
                    b,
                    ws.VModAll.SubSlice((nuint)b * vModStride, vModStride),
                    ws.AModAll.SubSlice((nuint)b * aModStride, aModStride),
                    ws.VCaModAll.SubSlice((nuint)b * vCaStride, vCaStride),
                    ws.ACaModAll.SubSlice((nuint)b * aCaStride, aCaStride));
                if (hasCond)
                    FillCleanMod(
                        b,
                        ws.VModCleanAll.SubSlice((nuint)b * vModStride, vModStride),
                        ws.VCaModCleanAll.SubSlice((nuint)b * vCaStride, vCaStride));
            }

            // Flush 1 block at a time for HD (vTokens >= 2048), or <= 4 blocks otherwise, so no single
            // MTLCommandBuffer trips the macOS GPU watchdog timer.
            int blocksPerBatch = vTokens >= 2048
                ? 1
                : (Config.NumLayers >= 16 && BlockLayout.TotalBytes >= 16 * 1024 * 1024) ? 4 : Math.Min(4, Config.NumLayers);
            for (int b0 = 0; b0 < Config.NumLayers; b0 += blocksPerBatch)
            {
                int bEnd = Math.Min(Config.NumLayers, b0 + blocksPerBatch);
                ctx.BeginBatch();
                try
                {
                    if (b0 == 0 && needTxtHalf)
                    {
                        if (numVTxt > 0) inf.FloatToHalf(ws.VTxt, ws.VTxtH, (uint)vTxt.Length);
                        if (numATxt > 0) inf.FloatToHalf(ws.ATxt, ws.ATxtH, (uint)aTxt.Length);
                    }
                    for (int b = b0; b < bEnd; b++)
                    {
                        var (blockHostPtr, _) = _slabCache!.GetBlockPointer(b);
                        nuint relOff = (nuint)((ulong)blockHostPtr - ws.MmapAlignedBase);
                        MetalBufferSlice curSlab = ws.MmapSlabs.SubSlice(relOff, (nuint)BlockLayout.TotalBytes);
                        EncodeBlock(
                            b,
                            curSlab,
                            ws.VModAll.SubSlice((nuint)b * vModStride, vModStride),
                            ws.AModAll.SubSlice((nuint)b * aModStride, aModStride),
                            ws.VCaModAll.SubSlice((nuint)b * vCaStride, vCaStride),
                            ws.ACaModAll.SubSlice((nuint)b * aCaStride, aCaStride),
                            hasCond ? ws.VModCleanAll.SubSlice((nuint)b * vModStride, vModStride) : default,
                            hasCond ? ws.VCaModCleanAll.SubSlice((nuint)b * vCaStride, vCaStride) : default);
                    }
                    ctx.EndBatchAndWait();
                }
                catch
                {
                    ctx.CancelBatch();
                    throw;
                }
            }
        }
        else
        {
            // Double-buffered async command-buffer fallback for unaligned/in-memory synthetic slabs.
            IntPtr prevCb = IntPtr.Zero, prevPrevCb = IntPtr.Zero;
            try
            {
                for (int b = 0; b < Config.NumLayers; b++)
                {
                    if (prevPrevCb != IntPtr.Zero)
                    {
                        ctx.WaitAndReleaseBatch(prevPrevCb);
                        prevPrevCb = IntPtr.Zero;
                    }

                    int slot = b & 1;
                    MetalBufferSlice curSlab = slot == 0 ? ws.Slab0 : ws.Slab1;
                    MetalBufferSlice curVMod = slot == 0 ? ws.VMod0 : ws.VMod1;
                    MetalBufferSlice curAMod = slot == 0 ? ws.AMod0 : ws.AMod1;
                    MetalBufferSlice curVCaMod = slot == 0 ? ws.VCaMod0 : ws.VCaMod1;
                    MetalBufferSlice curACaMod = slot == 0 ? ws.ACaMod0 : ws.ACaMod1;

                    ReadOnlySpan<byte> slab = GetPackedBlockSpan(b);
                    slab.CopyTo(new Span<byte>((void*)curSlab.ContentsPtr, slab.Length));
                    MetalBufferSlice curVModClean = slot == 0 ? ws.VModClean0 : ws.VModClean1;
                    MetalBufferSlice curVCaModClean = slot == 0 ? ws.VCaModClean0 : ws.VCaModClean1;
                    FillMod(b, curVMod, curAMod, curVCaMod, curACaMod);
                    if (hasCond)
                        FillCleanMod(b, curVModClean, curVCaModClean);

                    ctx.BeginBatch();
                    try
                    {
                        if (b == 0 && needTxtHalf)
                        {
                            if (numVTxt > 0) inf.FloatToHalf(ws.VTxt, ws.VTxtH, (uint)vTxt.Length);
                            if (numATxt > 0) inf.FloatToHalf(ws.ATxt, ws.ATxtH, (uint)aTxt.Length);
                        }
                        EncodeBlock(b, curSlab, curVMod, curAMod, curVCaMod, curACaMod,
                            hasCond ? curVModClean : default,
                            hasCond ? curVCaModClean : default);
                        IntPtr curCb = ctx.EndBatchAsync();
                        prevPrevCb = prevCb;
                        prevCb = curCb;
                    }
                    catch
                    {
                        ctx.CancelBatch();
                        throw;
                    }
                }
            }
            finally
            {
                if (prevPrevCb != IntPtr.Zero) ctx.WaitAndReleaseBatch(prevPrevCb);
                if (prevCb != IntPtr.Zero) ctx.WaitAndReleaseBatch(prevCb);
            }
        }

        new Span<float>((void*)ws.VX.ContentsPtr, vTokens * vDim).CopyTo(vX.AsSpan(0, vTokens * vDim));
        new Span<float>((void*)ws.AX.ContentsPtr, aFrames * aDim).CopyTo(aX.AsSpan(0, aFrames * aDim));
    }

    private void DisposeMetal()
    {
        _metalWs?.Dispose(); _metalWs = null;
        _metalZeroCopyMmap = false;
        _metalLtx?.Dispose(); _metalLtx = null;
        _metalInf?.Dispose(); _metalInf = null;
        _metalCtx?.Dispose(); _metalCtx = null;
    }
}
