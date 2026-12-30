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
        public MetalBufferSlice AX, AY, AQ, AK, AV, AAttn, AFfn, ATxt;
        public MetalBufferSlice CmVQ, CmAK, CmAV, CmVAttn, CmAQ, CmVK, CmVV, CmAAttn;
        public MetalBufferSlice OnesV, OnesA, VMod0, VMod1, AMod0, AMod1, VCaMod0, VCaMod1, ACaMod0, ACaMod1;
        public MetalBufferSlice VModAll, AModAll, VCaModAll, ACaModAll;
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
                CmVQ = AllocF32(vTokens * aDim); CmVAttn = AllocF32(vTokens * aDim);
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
                CmAK = AllocF32(aFrames * aDim); CmAV = AllocF32(aFrames * aDim);
                CmAQ = AllocF32(aFrames * aDim); CmAAttn = AllocF32(aFrames * aDim);
                ARopeCos = AllocF32(aFrames * (aDim / 2));
                ARopeSin = AllocF32(aFrames * (aDim / 2));
            }

            if (vTxtTokens > VTxtCap)
            {
                Free(ref VTxt); VTxtCap = vTxtTokens;
                VTxt = AllocF32(Math.Max(1, vTxtTokens) * cfg.CrossAttentionDim);
            }

            if (aTxtTokens > ATxtCap)
            {
                Free(ref ATxt); ATxtCap = aTxtTokens;
                ATxt = AllocF32(Math.Max(1, aTxtTokens) * cfg.AudioCrossAttentionDim);
            }
        }

        private MetalBufferSlice AllocF32(int count) => _ctx.AllocateSlice((nuint)checked((long)count * sizeof(float)));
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
            Free(ref CmVQ); Free(ref CmVAttn); Free(ref CmVK); Free(ref CmVV);
            Free(ref VRopeCos); Free(ref VRopeSin); Free(ref VCaRopeCos); Free(ref VCaRopeSin);
        }
        private void FreeAudio()
        {
            Free(ref AX); Free(ref AY); Free(ref AQ); Free(ref AK); Free(ref AV);
            Free(ref AAttn); Free(ref AFfn);
            Free(ref CmAK); Free(ref CmAV); Free(ref CmAQ); Free(ref CmAAttn);
            Free(ref ARopeCos); Free(ref ARopeSin);
        }
        public void Dispose()
        {
            FreeVideo(); FreeAudio();
            Free(ref VTxt); Free(ref ATxt);
            Free(ref OnesV); Free(ref OnesA);
            Free(ref VMod0); Free(ref VMod1); Free(ref AMod0); Free(ref AMod1);
            Free(ref VCaMod0); Free(ref VCaMod1); Free(ref ACaMod0); Free(ref ACaMod1);
            Free(ref VModAll); Free(ref AModAll); Free(ref VCaModAll); Free(ref ACaModAll);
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
                    ctx.TryCreateBufferNoCopy((IntPtr)alignedStart, (nuint)alignedLen, out MetalBufferSlice mapped))
                {
                    mmapSlabs = mapped;
                    mmapAlignedBase = alignedStart;
                }
            }

            _metalWs = new MetalWorkspace(ctx, (nuint)BlockLayout.TotalBytes, mmapSlabs, mmapAlignedBase);
            _metalZeroCopyMmap = !mmapSlabs.IsEmpty;
            _metalCtx = ctx;
            _metalInf = inf;
            _metalLtx = ltx;
            _metalRopeUploaded = false;
            GlacierDiagnostics.LogInformation($"[Ltx2DiT] Using Apple Metal UMA on {ctx.DeviceName} ({ctx.ArchString}, Metal4={ctx.SupportsMetal4}, ZeroCopyMmap={_metalZeroCopyMmap}).");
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
        float[] aCaSs, float[] aCaGate)
    {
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

        void EncodeBlock(MetalBufferSlice curSlab, MetalBufferSlice curVMod, MetalBufferSlice curAMod, MetalBufferSlice curVCaMod, MetalBufferSlice curACaMod)
        {
            MetalBufferSlice Slice(Ltx2SlabTensorSlice s) => curSlab.SubSlice((nuint)s.Offset, (nuint)s.ByteLength);

            // 1a. Video Self-Attention
            ltx.AdaLn(ws.VX, ws.VY, curVMod.SubSlice(0, vSB), curVMod.SubSlice(vSB, vSB), vTokens, vDim);
            inf.LinearGemm(wType, Slice(BlockLayout.VAttn1Q_W), ws.VY, Slice(BlockLayout.VAttn1Q_B), ws.VQ, (uint)vTokens, (uint)BlockLayout.VAttn1Q_W.Rows, (uint)BlockLayout.VAttn1Q_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.VAttn1K_W), ws.VY, Slice(BlockLayout.VAttn1K_B), ws.VK, (uint)vTokens, (uint)BlockLayout.VAttn1K_W.Rows, (uint)BlockLayout.VAttn1K_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.VAttn1V_W), ws.VY, Slice(BlockLayout.VAttn1V_B), ws.VV, (uint)vTokens, (uint)BlockLayout.VAttn1V_W.Rows, (uint)BlockLayout.VAttn1V_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.RmsNormRopeSplitHeadBand(ws.VQ, Slice(BlockLayout.VAttn1NormQ), ws.VRopeCos, ws.VRopeSin, vTokens, vHeads, vHeadDim, Config.NormEps);
            ltx.RmsNormRopeSplitHeadBand(ws.VK, Slice(BlockLayout.VAttn1NormK), ws.VRopeCos, ws.VRopeSin, vTokens, vHeads, vHeadDim, Config.NormEps);
            ltx.AttentionFlash(ws.VQ, ws.VK, ws.VV, ws.VAttn, vHeads, vHeadDim, vTokens, vTokens, vScale);
            inf.LinearGemm(wType, Slice(BlockLayout.VAttn1O_W), ws.VAttn, Slice(BlockLayout.VAttn1O_B), ws.VY, (uint)vTokens, (uint)BlockLayout.VAttn1O_W.Rows, (uint)BlockLayout.VAttn1O_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.ResidualGated(ws.VX, ws.VY, curVMod.SubSlice(2 * vSB, vSB), vTokens * vDim, vDim);

            // 1b. Audio Self-Attention
            ltx.AdaLn(ws.AX, ws.AY, curAMod.SubSlice(0, aSB), curAMod.SubSlice(aSB, aSB), aFrames, aDim);
            inf.LinearGemm(wType, Slice(BlockLayout.AAttn1Q_W), ws.AY, Slice(BlockLayout.AAttn1Q_B), ws.AQ, (uint)aFrames, (uint)BlockLayout.AAttn1Q_W.Rows, (uint)BlockLayout.AAttn1Q_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.AAttn1K_W), ws.AY, Slice(BlockLayout.AAttn1K_B), ws.AK, (uint)aFrames, (uint)BlockLayout.AAttn1K_W.Rows, (uint)BlockLayout.AAttn1K_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.AAttn1V_W), ws.AY, Slice(BlockLayout.AAttn1V_B), ws.AV, (uint)aFrames, (uint)BlockLayout.AAttn1V_W.Rows, (uint)BlockLayout.AAttn1V_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.RmsNormRopeSplitHeadBand(ws.AQ, Slice(BlockLayout.AAttn1NormQ), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            ltx.RmsNormRopeSplitHeadBand(ws.AK, Slice(BlockLayout.AAttn1NormK), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            ltx.AttentionFlash(ws.AQ, ws.AK, ws.AV, ws.AAttn, aHeads, aHeadDim, aFrames, aFrames, aScale);
            inf.LinearGemm(wType, Slice(BlockLayout.AAttn1O_W), ws.AAttn, Slice(BlockLayout.AAttn1O_B), ws.AY, (uint)aFrames, (uint)BlockLayout.AAttn1O_W.Rows, (uint)BlockLayout.AAttn1O_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.ResidualGated(ws.AX, ws.AY, curAMod.SubSlice(2 * aSB, aSB), aFrames * aDim, aDim);

            // 2a. Video Text Cross-Attention
            if (numVTxt > 0)
            {
                inf.RmsNorm(ws.VX, ws.OnesV, ws.VY, (uint)vTokens, (uint)vDim, Config.NormEps);
                inf.LinearGemm(wType, Slice(BlockLayout.VAttn2Q_W), ws.VY, Slice(BlockLayout.VAttn2Q_B), ws.VQ, (uint)vTokens, (uint)BlockLayout.VAttn2Q_W.Rows, (uint)BlockLayout.VAttn2Q_W.Cols, hasBias: true, useFp16TensorCore: true);
                inf.LinearGemm(wType, Slice(BlockLayout.VAttn2K_W), ws.VTxt, Slice(BlockLayout.VAttn2K_B), ws.VK, (uint)numVTxt, (uint)BlockLayout.VAttn2K_W.Rows, (uint)BlockLayout.VAttn2K_W.Cols, hasBias: true, useFp16TensorCore: true);
                inf.LinearGemm(wType, Slice(BlockLayout.VAttn2V_W), ws.VTxt, Slice(BlockLayout.VAttn2V_B), ws.VV, (uint)numVTxt, (uint)BlockLayout.VAttn2V_W.Rows, (uint)BlockLayout.VAttn2V_W.Cols, hasBias: true, useFp16TensorCore: true);
                inf.RmsNorm(ws.VQ, Slice(BlockLayout.VAttn2NormQ), ws.VQ, (uint)vTokens, (uint)vDim, Config.NormEps);
                inf.RmsNorm(ws.VK, Slice(BlockLayout.VAttn2NormK), ws.VK, (uint)numVTxt, (uint)vDim, Config.NormEps);
                ltx.AttentionFlash(ws.VQ, ws.VK, ws.VV, ws.VAttn, vHeads, vHeadDim, vTokens, numVTxt, vScale);
                inf.LinearGemm(wType, Slice(BlockLayout.VAttn2O_W), ws.VAttn, Slice(BlockLayout.VAttn2O_B), ws.VY, (uint)vTokens, (uint)BlockLayout.VAttn2O_W.Rows, (uint)BlockLayout.VAttn2O_W.Cols, hasBias: true, useFp16TensorCore: true);
                ltx.VecAdd(ws.VX, ws.VY, vTokens * vDim);
            }

            // 2b. Audio Text Cross-Attention
            if (numATxt > 0)
            {
                inf.RmsNorm(ws.AX, ws.OnesA, ws.AY, (uint)aFrames, (uint)aDim, Config.NormEps);
                inf.LinearGemm(wType, Slice(BlockLayout.AAttn2Q_W), ws.AY, Slice(BlockLayout.AAttn2Q_B), ws.AQ, (uint)aFrames, (uint)BlockLayout.AAttn2Q_W.Rows, (uint)BlockLayout.AAttn2Q_W.Cols, hasBias: true, useFp16TensorCore: true);
                inf.LinearGemm(wType, Slice(BlockLayout.AAttn2K_W), ws.ATxt, Slice(BlockLayout.AAttn2K_B), ws.AK, (uint)numATxt, (uint)BlockLayout.AAttn2K_W.Rows, (uint)BlockLayout.AAttn2K_W.Cols, hasBias: true, useFp16TensorCore: true);
                inf.LinearGemm(wType, Slice(BlockLayout.AAttn2V_W), ws.ATxt, Slice(BlockLayout.AAttn2V_B), ws.AV, (uint)numATxt, (uint)BlockLayout.AAttn2V_W.Rows, (uint)BlockLayout.AAttn2V_W.Cols, hasBias: true, useFp16TensorCore: true);
                inf.RmsNorm(ws.AQ, Slice(BlockLayout.AAttn2NormQ), ws.AQ, (uint)aFrames, (uint)aDim, Config.NormEps);
                inf.RmsNorm(ws.AK, Slice(BlockLayout.AAttn2NormK), ws.AK, (uint)numATxt, (uint)aDim, Config.NormEps);
                ltx.AttentionFlash(ws.AQ, ws.AK, ws.AV, ws.AAttn, aHeads, aHeadDim, aFrames, numATxt, aScale);
                inf.LinearGemm(wType, Slice(BlockLayout.AAttn2O_W), ws.AAttn, Slice(BlockLayout.AAttn2O_B), ws.AY, (uint)aFrames, (uint)BlockLayout.AAttn2O_W.Rows, (uint)BlockLayout.AAttn2O_W.Cols, hasBias: true, useFp16TensorCore: true);
                ltx.VecAdd(ws.AX, ws.AY, aFrames * aDim);
            }

            // 3. Bidirectional Audio <-> Video Cross-Modal Attention
            ltx.AdaLn(ws.VX, ws.VY, curVCaMod.SubSlice(vSB, vSB), curVCaMod.SubSlice(0, vSB), vTokens, vDim);
            ltx.AdaLn(ws.AX, ws.AY, curACaMod.SubSlice(aSB, aSB), curACaMod.SubSlice(0, aSB), aFrames, aDim);
            inf.LinearGemm(wType, Slice(BlockLayout.A2VQ_W), ws.VY, Slice(BlockLayout.A2VQ_B), ws.CmVQ, (uint)vTokens, (uint)BlockLayout.A2VQ_W.Rows, (uint)BlockLayout.A2VQ_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.A2VK_W), ws.AY, Slice(BlockLayout.A2VK_B), ws.CmAK, (uint)aFrames, (uint)BlockLayout.A2VK_W.Rows, (uint)BlockLayout.A2VK_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.A2VV_W), ws.AY, Slice(BlockLayout.A2VV_B), ws.CmAV, (uint)aFrames, (uint)BlockLayout.A2VV_W.Rows, (uint)BlockLayout.A2VV_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.RmsNormRopeSplitHeadBand(ws.CmVQ, Slice(BlockLayout.A2VNormQ), ws.VCaRopeCos, ws.VCaRopeSin, vTokens, aHeads, aHeadDim, Config.NormEps);
            ltx.RmsNormRopeSplitHeadBand(ws.CmAK, Slice(BlockLayout.A2VNormK), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            ltx.AttentionFlash(ws.CmVQ, ws.CmAK, ws.CmAV, ws.CmVAttn, aHeads, aHeadDim, vTokens, aFrames, aScale);
            inf.LinearGemm(wType, Slice(BlockLayout.A2VO_W), ws.CmVAttn, Slice(BlockLayout.A2VO_B), ws.VQ, (uint)vTokens, (uint)BlockLayout.A2VO_W.Rows, (uint)BlockLayout.A2VO_W.Cols, hasBias: true, useFp16TensorCore: true);

            ltx.AdaLn(ws.VX, ws.VY, curVCaMod.SubSlice(3 * vSB, vSB), curVCaMod.SubSlice(2 * vSB, vSB), vTokens, vDim);
            ltx.AdaLn(ws.AX, ws.AY, curACaMod.SubSlice(3 * aSB, aSB), curACaMod.SubSlice(2 * aSB, aSB), aFrames, aDim);
            inf.LinearGemm(wType, Slice(BlockLayout.V2AQ_W), ws.AY, Slice(BlockLayout.V2AQ_B), ws.CmAQ, (uint)aFrames, (uint)BlockLayout.V2AQ_W.Rows, (uint)BlockLayout.V2AQ_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.V2AK_W), ws.VY, Slice(BlockLayout.V2AK_B), ws.CmVK, (uint)vTokens, (uint)BlockLayout.V2AK_W.Rows, (uint)BlockLayout.V2AK_W.Cols, hasBias: true, useFp16TensorCore: true);
            inf.LinearGemm(wType, Slice(BlockLayout.V2AV_W), ws.VY, Slice(BlockLayout.V2AV_B), ws.CmVV, (uint)vTokens, (uint)BlockLayout.V2AV_W.Rows, (uint)BlockLayout.V2AV_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.RmsNormRopeSplitHeadBand(ws.CmAQ, Slice(BlockLayout.V2ANormQ), ws.ARopeCos, ws.ARopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            ltx.RmsNormRopeSplitHeadBand(ws.CmVK, Slice(BlockLayout.V2ANormK), ws.VCaRopeCos, ws.VCaRopeSin, vTokens, aHeads, aHeadDim, Config.NormEps);
            ltx.AttentionFlash(ws.CmAQ, ws.CmVK, ws.CmVV, ws.CmAAttn, aHeads, aHeadDim, aFrames, vTokens, aScale);
            inf.LinearGemm(wType, Slice(BlockLayout.V2AO_W), ws.CmAAttn, Slice(BlockLayout.V2AO_B), ws.AQ, (uint)aFrames, (uint)BlockLayout.V2AO_W.Rows, (uint)BlockLayout.V2AO_W.Cols, hasBias: true, useFp16TensorCore: true);

            ltx.ResidualGated(ws.VX, ws.VQ, curVCaMod.SubSlice(4 * vSB, vSB), vTokens * vDim, vDim);
            ltx.ResidualGated(ws.AX, ws.AQ, curACaMod.SubSlice(4 * aSB, aSB), aFrames * aDim, aDim);

            // 4a. Video FFN
            ltx.AdaLn(ws.VX, ws.VY, curVMod.SubSlice(3 * vSB, vSB), curVMod.SubSlice(4 * vSB, vSB), vTokens, vDim);
            inf.LinearGemm(wType, Slice(BlockLayout.VFf0_W), ws.VY, Slice(BlockLayout.VFf0_B), ws.VFfn, (uint)vTokens, (uint)BlockLayout.VFf0_W.Rows, (uint)BlockLayout.VFf0_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.Gelu(ws.VFfn, vTokens * Config.VideoFfnDim);
            inf.LinearGemm(wType, Slice(BlockLayout.VFf2_W), ws.VFfn, Slice(BlockLayout.VFf2_B), ws.VY, (uint)vTokens, (uint)BlockLayout.VFf2_W.Rows, (uint)BlockLayout.VFf2_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.ResidualGated(ws.VX, ws.VY, curVMod.SubSlice(5 * vSB, vSB), vTokens * vDim, vDim);

            // 4b. Audio FFN
            ltx.AdaLn(ws.AX, ws.AY, curAMod.SubSlice(3 * aSB, aSB), curAMod.SubSlice(4 * aSB, aSB), aFrames, aDim);
            inf.LinearGemm(wType, Slice(BlockLayout.AFf0_W), ws.AY, Slice(BlockLayout.AFf0_B), ws.AFfn, (uint)aFrames, (uint)BlockLayout.AFf0_W.Rows, (uint)BlockLayout.AFf0_W.Cols, hasBias: true, useFp16TensorCore: true);
            ltx.Gelu(ws.AFfn, aFrames * Config.AudioFfnDim);
            inf.LinearGemm(wType, Slice(BlockLayout.AFf2_W), ws.AFfn, Slice(BlockLayout.AFf2_B), ws.AY, (uint)aFrames, (uint)BlockLayout.AFf2_W.Rows, (uint)BlockLayout.AFf2_W.Cols, hasBias: true, useFp16TensorCore: true);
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
            }

            // Flush every 4 blocks for large 19B models so no single MTLCommandBuffer hits macOS
            // GPU watchdog timeouts while keeping command-buffer overhead negligible (~0.01%).
            int blocksPerBatch = (Config.NumLayers >= 16 && BlockLayout.TotalBytes >= 16 * 1024 * 1024) ? 4 : Config.NumLayers;
            for (int b0 = 0; b0 < Config.NumLayers; b0 += blocksPerBatch)
            {
                int bEnd = Math.Min(Config.NumLayers, b0 + blocksPerBatch);
                ctx.BeginBatch();
                try
                {
                    for (int b = b0; b < bEnd; b++)
                    {
                        var (blockHostPtr, _) = _slabCache!.GetBlockPointer(b);
                        nuint relOff = (nuint)((ulong)blockHostPtr - ws.MmapAlignedBase);
                        MetalBufferSlice curSlab = ws.MmapSlabs.SubSlice(relOff, (nuint)BlockLayout.TotalBytes);
                        EncodeBlock(
                            curSlab,
                            ws.VModAll.SubSlice((nuint)b * vModStride, vModStride),
                            ws.AModAll.SubSlice((nuint)b * aModStride, aModStride),
                            ws.VCaModAll.SubSlice((nuint)b * vCaStride, vCaStride),
                            ws.ACaModAll.SubSlice((nuint)b * aCaStride, aCaStride));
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
                    FillMod(b, curVMod, curAMod, curVCaMod, curACaMod);

                    ctx.BeginBatch();
                    try
                    {
                        EncodeBlock(curSlab, curVMod, curAMod, curVCaMod, curACaMod);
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
