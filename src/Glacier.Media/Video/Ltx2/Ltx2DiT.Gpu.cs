namespace Glacier.Media.Video.Ltx2;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Memory;

public sealed unsafe partial class Ltx2DiT
{
    private const ulong MiB = 1024UL * 1024UL;
    private const ulong DefaultDiscreteWindowsVramReserveBytes = 1792UL * MiB; // 1.75 GiB: verified Video VAE peak <= 860 MiB (512x320) / ~1.53 GiB (HD tiled) + Upscaler <= 180 MiB + WDDM safety
    private const ulong DefaultDiscreteLinuxVramReserveBytes = 2048UL * MiB;   // 2.0 GiB for Video VAE decode + transient scratch
    private const ulong MaxAutoHostRegisterTailBytes = 4096UL * MiB;             // 4.0 GiB cap to avoid locking entire 12 GB file on constrained RAM

    private sealed class GpuWorkspace : IDisposable
    {
        private readonly MediaGpuRuntime _gpu;
        public int VideoCap, AudioCap, VTxtCap, ATxtCap;
        public int ModTotalBytes;
        public int NumLayers;

        public float[]? UploadedVTxtRef, UploadedATxtRef;
        public int UploadedVTxtTok, UploadedATxtTok;
        public bool VTxtPreQuantized, ATxtPreQuantized;

        public IntPtr DVX, DVY, DVQ, DVK, DVV, DVAttn, DVFfn, DVTxt, DVTxtK, DVTxtV;
        public IntPtr DAX, DAY, DAQ, DAK, DAV, DAAttn, DAFfn, DATxt, DATxtK, DATxtV;
        public IntPtr DVYQ, DVYDS, DVFfnQ, DVFfnDS, DAYQ, DAYDS, DAFfnQ, DAFfnDS, DVTxtQ, DVTxtDS, DATxtQ, DATxtDS;
        public IntPtr DCmVQ, DCmAK, DCmAV, DCmVAttn, DCmAQ, DCmVK, DCmVV, DCmAAttn;
        public IntPtr DOnesV, DOnesA, DModPacked, DVModShifted, DAModShifted, DVCaMod, DACaMod;
        public IntPtr DModCleanPacked, DVModClean, DVCaModClean;
        public int CleanModTotalBytes;
        public IntPtr PinnedMods;
        public IntPtr DVRopeCos, DVRopeSin, DVCaRopeCos, DVCaRopeSin, DARopeCos, DARopeSin;

        // Pre-allocated, CUDA-Graph-capturable SageAttention2++ scratch buffers (only allocated when active)
        public int SageCapTokens, SageHeads, SageHeadDim;
        public IntPtr DSageQPacked, DSageQScales, DSageKPacked, DSageKScales, DSageVCentered, DSageMuK, DSageMuV;

        // Cached CPU copies of base AdaLN modulation tables for resident blocks (avoids cold mmap reads)
        public float[]?[]? ResidentModTables;

        // Captured CUDA/HIP Graphs for both permanently resident blocks (unique dSlab per block)
        // and the 2 ping-pong streamed ring slots.
        public IntPtr[] ResidentBlockGraphs = [];
        public readonly IntPtr[] StreamSlotGraphs = new IntPtr[2];
        public int GraphVTokens, GraphAFrames, GraphVTxt, GraphATxt, GraphResidentCount;
        public IntPtr GraphSlot0, GraphSlot1;
        public bool GraphsDisabled;

        public GpuWorkspace(MediaGpuRuntime gpu) => _gpu = gpu;

        public void Ensure(int vTokens, int aFrames, int vTxtTokens, int aTxtTokens, Ltx2TransformerConfig cfg)
        {
            int vDim = cfg.VideoDim, aDim = cfg.AudioDim;
            NumLayers = cfg.NumLayers;
            if (ResidentBlockGraphs.Length != NumLayers)
            {
                DestroyGraphs();
                ResidentBlockGraphs = new IntPtr[NumLayers];
            }

            if (DOnesV == IntPtr.Zero)
            {
                DOnesV = AllocOnes(vDim);
                DOnesA = AllocOnes(aDim);
                int modFloats = 6 * vDim + 6 * aDim + 5 * vDim + 5 * aDim;
                ModTotalBytes = modFloats * sizeof(float);
                DModPacked = AllocF32(modFloats);
                nint vSB = vDim * sizeof(float), aSB = aDim * sizeof(float);
                DVModShifted = DModPacked;
                DAModShifted = DVModShifted + 6 * vSB;
                DVCaMod = DAModShifted + 6 * aSB;
                DACaMod = DVCaMod + 5 * vSB;
                if (_gpu.Driver.MemHostAlloc(out IntPtr pinned, (nuint)((long)cfg.NumLayers * ModTotalBytes), 0) == 0)
                    PinnedMods = pinned;
            }

            if (vTokens > VideoCap)
            {
                FreeVideo();
                VideoCap = vTokens;
                DVX = AllocF32(vTokens * vDim); DVY = AllocF32(vTokens * vDim);
                DVQ = AllocF32(vTokens * vDim); DVK = AllocF32(vTokens * vDim); DVV = AllocF32(vTokens * vDim);
                DVAttn = AllocF32(vTokens * vDim); DVFfn = AllocF32(vTokens * cfg.VideoFfnDim);
                DVYQ = _gpu.AllocateDevice((nuint)((long)vTokens * vDim));
                DVYDS = _gpu.AllocateDevice((nuint)((long)vTokens * ((vDim + 31) >> 5) * 8L));
                DVFfnQ = _gpu.AllocateDevice((nuint)((long)vTokens * cfg.VideoFfnDim));
                DVFfnDS = _gpu.AllocateDevice((nuint)((long)vTokens * ((cfg.VideoFfnDim + 31) >> 5) * 8L));
                DCmVQ = AllocF32(vTokens * aDim); DCmVAttn = AllocF32(vTokens * aDim);
                DCmVK = AllocF32(vTokens * aDim); DCmVV = AllocF32(vTokens * aDim);
                DVRopeCos = AllocF32(vTokens * (vDim / 2));
                DVRopeSin = AllocF32(vTokens * (vDim / 2));
                DVCaRopeCos = AllocF32(vTokens * (aDim / 2));
                DVCaRopeSin = AllocF32(vTokens * (aDim / 2));
            }

            if (aFrames > AudioCap)
            {
                FreeAudio();
                AudioCap = aFrames;
                DAX = AllocF32(aFrames * aDim); DAY = AllocF32(aFrames * aDim);
                DAQ = AllocF32(aFrames * aDim); DAK = AllocF32(aFrames * aDim); DAV = AllocF32(aFrames * aDim);
                DAAttn = AllocF32(aFrames * aDim); DAFfn = AllocF32(aFrames * cfg.AudioFfnDim);
                DAYQ = _gpu.AllocateDevice((nuint)((long)aFrames * aDim));
                DAYDS = _gpu.AllocateDevice((nuint)((long)aFrames * ((aDim + 31) >> 5) * 8L));
                DAFfnQ = _gpu.AllocateDevice((nuint)((long)aFrames * cfg.AudioFfnDim));
                DAFfnDS = _gpu.AllocateDevice((nuint)((long)aFrames * ((cfg.AudioFfnDim + 31) >> 5) * 8L));
                DCmAK = AllocF32(aFrames * aDim); DCmAV = AllocF32(aFrames * aDim);
                DCmAQ = AllocF32(aFrames * aDim); DCmAAttn = AllocF32(aFrames * aDim);
                DARopeCos = AllocF32(aFrames * (aDim / 2));
                DARopeSin = AllocF32(aFrames * (aDim / 2));
            }

            if (vTxtTokens > VTxtCap)
            {
                FreePtr(ref DVTxt); FreePtr(ref DVTxtQ); FreePtr(ref DVTxtDS); FreePtr(ref DVTxtK); FreePtr(ref DVTxtV);
                VTxtCap = vTxtTokens;
                UploadedVTxtRef = null; UploadedVTxtTok = 0; VTxtPreQuantized = false;
                int nTok = Math.Max(1, vTxtTokens);
                DVTxt = AllocF32(nTok * cfg.CrossAttentionDim);
                DVTxtQ = _gpu.AllocateDevice((nuint)((long)nTok * cfg.CrossAttentionDim));
                DVTxtDS = _gpu.AllocateDevice((nuint)((long)nTok * ((cfg.CrossAttentionDim + 31) >> 5) * 8L));
                DVTxtK = AllocF32(nTok * vDim);
                DVTxtV = AllocF32(nTok * vDim);
            }

            if (aTxtTokens > ATxtCap)
            {
                FreePtr(ref DATxt); FreePtr(ref DATxtQ); FreePtr(ref DATxtDS); FreePtr(ref DATxtK); FreePtr(ref DATxtV);
                ATxtCap = aTxtTokens;
                UploadedATxtRef = null; UploadedATxtTok = 0; ATxtPreQuantized = false;
                int nTok = Math.Max(1, aTxtTokens);
                DATxt = AllocF32(nTok * cfg.AudioCrossAttentionDim);
                DATxtQ = _gpu.AllocateDevice((nuint)((long)nTok * cfg.AudioCrossAttentionDim));
                DATxtDS = _gpu.AllocateDevice((nuint)((long)nTok * ((cfg.AudioCrossAttentionDim + 31) >> 5) * 8L));
                DATxtK = AllocF32(nTok * aDim);
                DATxtV = AllocF32(nTok * aDim);
            }
        }

        public void EnsureGraphsFor(
            int vTokens, int aFrames, int vTxtTokens, int aTxtTokens,
            int residentCount, IntPtr slot0, IntPtr slot1)
        {
            if (GraphVTokens != vTokens || GraphAFrames != aFrames ||
                GraphVTxt != vTxtTokens || GraphATxt != aTxtTokens ||
                GraphResidentCount != residentCount ||
                GraphSlot0 != slot0 || GraphSlot1 != slot1)
            {
                DestroyGraphs();
                GraphVTokens = vTokens; GraphAFrames = aFrames;
                GraphVTxt = vTxtTokens; GraphATxt = aTxtTokens;
                GraphResidentCount = residentCount;
                GraphSlot0 = slot0; GraphSlot1 = slot1;
            }
        }

        public void DestroyGraphs()
        {
            for (int i = 0; i < StreamSlotGraphs.Length; i++)
            {
                if (StreamSlotGraphs[i] != IntPtr.Zero)
                {
                    _gpu.Driver.GraphExecDestroy(StreamSlotGraphs[i]);
                    StreamSlotGraphs[i] = IntPtr.Zero;
                }
            }
            for (int i = 0; i < ResidentBlockGraphs.Length; i++)
            {
                if (ResidentBlockGraphs[i] != IntPtr.Zero)
                {
                    _gpu.Driver.GraphExecDestroy(ResidentBlockGraphs[i]);
                    ResidentBlockGraphs[i] = IntPtr.Zero;
                }
            }
        }

        private IntPtr AllocF32(int count) => _gpu.AllocateDevice((nuint)checked((long)count * sizeof(float)));
        private IntPtr AllocOnes(int count)
        {
            var ones = new float[count]; Array.Fill(ones, 1f);
            IntPtr ptr = AllocF32(count);
            fixed (float* p = ones) _gpu.CopyToDevice(ptr, (IntPtr)p, (nuint)(count * sizeof(float)));
            return ptr;
        }
        private void FreePtr(ref IntPtr ptr) { if (ptr != IntPtr.Zero) { _gpu.FreeDevice(ptr); ptr = IntPtr.Zero; } }

        public void EnsureSage(int tokens, int heads, int headDim)
        {
            if (tokens <= SageCapTokens && heads == SageHeads && headDim == SageHeadDim && DSageQPacked != IntPtr.Zero)
                return;
            FreeSage();
            int dim = heads * headDim;
            SageCapTokens = tokens;
            SageHeads = heads;
            SageHeadDim = headDim;
            DSageQPacked = _gpu.AllocateDevice((nuint)((long)tokens * dim));
            DSageQScales = AllocF32(tokens * heads);
            DSageKPacked = _gpu.AllocateDevice((nuint)((long)tokens * dim));
            DSageKScales = AllocF32(tokens * heads);
            DSageVCentered = AllocF32(tokens * dim);
            DSageMuK = AllocF32(dim);
            DSageMuV = AllocF32(dim);
        }

        private void FreeSage()
        {
            FreePtr(ref DSageQPacked); FreePtr(ref DSageQScales);
            FreePtr(ref DSageKPacked); FreePtr(ref DSageKScales);
            FreePtr(ref DSageVCentered); FreePtr(ref DSageMuK); FreePtr(ref DSageMuV);
            SageCapTokens = 0; SageHeads = 0; SageHeadDim = 0;
        }

        private void FreeVideo()
        {
            DestroyGraphs();
            FreeSage();
            FreePtr(ref DVX); FreePtr(ref DVY); FreePtr(ref DVQ); FreePtr(ref DVK); FreePtr(ref DVV);
            FreePtr(ref DVAttn); FreePtr(ref DVFfn);
            FreePtr(ref DVYQ); FreePtr(ref DVYDS); FreePtr(ref DVFfnQ); FreePtr(ref DVFfnDS);
            FreePtr(ref DCmVQ); FreePtr(ref DCmVAttn); FreePtr(ref DCmVK); FreePtr(ref DCmVV);
            FreePtr(ref DVRopeCos); FreePtr(ref DVRopeSin); FreePtr(ref DVCaRopeCos); FreePtr(ref DVCaRopeSin);
        }
        private void FreeAudio()
        {
            DestroyGraphs();
            FreePtr(ref DAX); FreePtr(ref DAY); FreePtr(ref DAQ); FreePtr(ref DAK); FreePtr(ref DAV);
            FreePtr(ref DAAttn); FreePtr(ref DAFfn);
            FreePtr(ref DAYQ); FreePtr(ref DAYDS); FreePtr(ref DAFfnQ); FreePtr(ref DAFfnDS);
            FreePtr(ref DCmAK); FreePtr(ref DCmAV); FreePtr(ref DCmAQ); FreePtr(ref DCmAAttn);
            FreePtr(ref DARopeCos); FreePtr(ref DARopeSin);
        }
        public void Dispose()
        {
            DestroyGraphs();
            FreeVideo(); FreeAudio();
            FreePtr(ref DVTxt); FreePtr(ref DVTxtQ); FreePtr(ref DVTxtDS); FreePtr(ref DVTxtK); FreePtr(ref DVTxtV);
            FreePtr(ref DATxt); FreePtr(ref DATxtQ); FreePtr(ref DATxtDS); FreePtr(ref DATxtK); FreePtr(ref DATxtV);
            FreePtr(ref DOnesV); FreePtr(ref DOnesA);
            FreePtr(ref DModPacked);
            FreePtr(ref DModCleanPacked);
            DVModShifted = DAModShifted = DVCaMod = DACaMod = DVModClean = DVCaModClean = IntPtr.Zero;
            ResidentModTables = null;
            if (PinnedMods != IntPtr.Zero) { _gpu.Driver.MemFreeHost(PinnedMods); PinnedMods = IntPtr.Zero; }
        }
    }

    private IntPtr _fnAttnBiFlash;
    private IntPtr _fnAttnCrossFlash;
    private IntPtr _fnRmsNormRopeSplit;
    private IntPtr _fnSageSmoothKvMeans;
    private IntPtr _fnSageQuantQ;
    private IntPtr _fnSageSmoothQuantK;
    private IntPtr _fnSagePrefillDp4a;
    private IntPtr _fnAdaLnQ8_1;
    private IntPtr _fnGeluQ8_1;
    private IntPtr _fnRmsNormQ8_1;
    private bool _residencyAttempted;
    private long _lastResidencyPinMs;
    private long _lastPinOnlyMs;
    private long _lastHostRegMs;

    public long LastPinOnlyMilliseconds => _lastPinOnlyMs;
    public long LastHostRegisterMilliseconds => _lastHostRegMs;

    public bool IsFusedQ8ActActive => _gpu != null && _gpu.IsMmaQ8Available && _fnAdaLnQ8_1 != IntPtr.Zero && _fnGeluQ8_1 != IntPtr.Zero;

    public bool IsFlashAttentionActive => (_gpu != null && _streamer != null && _fnAttnBiFlash != IntPtr.Zero && _fnAttnCrossFlash != IntPtr.Zero) || IsMetalAccelerated;
    public bool IsFusedRmsNormRopeActive => (_gpu != null && _fnRmsNormRopeSplit != IntPtr.Zero) || IsMetalAccelerated;
    public bool IsSageAttention2Available =>
        _gpu != null && _gpu.WarpSize == 32 &&
        _fnSageSmoothKvMeans != IntPtr.Zero && _fnSageQuantQ != IntPtr.Zero &&
        _fnSageSmoothQuantK != IntPtr.Zero && _fnSagePrefillDp4a != IntPtr.Zero;
    public bool IsSageAttention2EnabledFor(int tokens, int headDim)
    {
        if (!IsSageAttention2Available || headDim <= 0 || headDim > 512 || (headDim & 3) != 0)
            return false;
        // Opt-in only: live RTX 4060 / Radeon 890M benchmarks at vTokens=2048 showed the current
        // 1-query/CTA dp4a kernel is 18-28% slower than tiled FlashAttention (BR=32).
        return string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_SAGE_ATTN"), "1", StringComparison.Ordinal);
    }
    public bool IsCudaGraphEnabled => _gpu != null && !_gpu.IsHip && !string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPH"), "1", StringComparison.Ordinal) && !(_gpuWs?.GraphsDisabled ?? false);
    public bool IsHipGraphEnabled => _gpu != null && _gpu.IsHip && string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_HIP_GRAPH"), "1", StringComparison.Ordinal) && !(_gpuWs?.GraphsDisabled ?? false);
    public long LastResidencyPinMilliseconds => _lastResidencyPinMs;

    private void TryInitGpu(MediaDevicePreference preference)
    {
        if (preference == MediaDevicePreference.Cpu) return;
        if (preference == MediaDevicePreference.Metal)
        {
            TryInitMetal(preference);
            return;
        }
        MediaGpuRuntime? gpu = null; AsyncBlockStreamer? streamer = null;
        try
        {
            gpu = MediaGpuRuntime.TryAcquire(preference);
            if (gpu == null)
            {
                if (preference == MediaDevicePreference.Auto && OperatingSystem.IsMacOS())
                    TryInitMetal(preference);
                return;
            }
            if (!gpu.SupportsGpuMatMul(Ltx2WeightQuantizer.ToGgufType(WeightPrecision))) { gpu.Dispose(); return; }

            _fnAttnBidirectional = gpu.GetFunction("attention_bidirectional_batch");
            _fnAttnCross = gpu.GetFunction("attention_cross_batch");
            _fnAttnBiFlash = gpu.TryGetFunction("attention_bidirectional_flash_batch");
            _fnAttnCrossFlash = gpu.TryGetFunction("attention_cross_flash_batch");
            _fnGelu = gpu.GetFunction("flux_gelu_kernel");
            _fnRmsNorm = gpu.GetFunction("rms_norm_batch");
            _fnAdaLn = gpu.GetFunction("flux_adaln_kernel");
            _fnResidualGated = gpu.GetFunction("flux_residual_gated");
            _fnVecAdd = gpu.GetFunction("vec_add_kernel");
            _fnRopeSplit = gpu.TryGetFunction("rope_split_headband_in_vram");
            _fnRmsNormRopeSplit = gpu.TryGetFunction("rmsnorm_rope_split_headband_f32");
            _fnSageSmoothKvMeans = gpu.TryGetFunction("sage_attn2_smooth_kv_means_kernel");
            _fnSageQuantQ = gpu.TryGetFunction("sage_attn2_quant_q_int8_kernel");
            _fnSageSmoothQuantK = gpu.TryGetFunction("sage_attn2_smooth_quant_k_int8_kernel");
            _fnSagePrefillDp4a = gpu.TryGetFunction("sage_attn2_prefill_int8_dp4a_kernel");
            _fnAdaLnQ8_1 = gpu.TryGetFunction("flux_adaln_q8_1_f32");
            _fnGeluQ8_1 = gpu.TryGetFunction("flux_gelu_q8_1_f32");
            _fnRmsNormQ8_1 = gpu.TryGetFunction("rms_norm_q8_1_batch");

            // Defer ping-pong ring allocation until first ExecuteBlocksGpu so VRAM residency budgeting
            // sees live free VRAM after Gemma3/VAE load and can skip ring allocation if all blocks fit!
            streamer = new AsyncBlockStreamer(gpu, (nuint)BlockLayout.TotalBytes, usePinnedStaging: true, allocateStreamSlots: false);
            _gpu = gpu; _streamer = streamer; _gpuWs = new GpuWorkspace(gpu);
            _residencyAttempted = false;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Ltx2DiT] GPU init skipped ({ex.Message}); running on CPU SIMD.", ex);
            streamer?.Dispose(); gpu?.Dispose();
        }
    }

    private static ulong ResolveResidencyReserveBytes(MediaGpuRuntime gpu)
    {
        string? reserveEnv = Environment.GetEnvironmentVariable("GLACIER_LTX2_VRAM_RESERVE_MB");
        if (int.TryParse(reserveEnv, out int reserveMb) && reserveMb >= 0)
            return WddmVramGuard.ResolveExplicitReserveBytes(reserveMb)!.Value;

        return gpu.IsIntegratedApu
            ? WddmVramGuard.CalculateSafetyReserveBytes(gpu.TotalVramBytes, OperatingSystem.IsWindows(), isUnifiedMemory: true)
            : Math.Max(
                WddmVramGuard.CalculateSafetyReserveBytes(gpu.TotalVramBytes, OperatingSystem.IsWindows(), isUnifiedMemory: false),
                OperatingSystem.IsWindows() ? DefaultDiscreteWindowsVramReserveBytes : DefaultDiscreteLinuxVramReserveBytes);
    }

    private int PinBlocksCore(AsyncBlockStreamer streamer, int maxToPin, bool releaseStreamSlotsIfAllResident)
    {
        if (_slabCache != null)
        {
            return streamer.PinResidentBlocks(
                maxToPin,
                b => _slabCache.GetBlockPointer(b),
                totalBlockCount: Config.NumLayers,
                releaseStreamSlotsIfAllResident: releaseStreamSlotsIfAllResident);
        }

        var slabs = _blockSlabs!;
        var handles = new GCHandle[Math.Min(maxToPin, slabs.Length)];
        try
        {
            for (int i = 0; i < handles.Length; i++)
                handles[i] = GCHandle.Alloc(slabs[i], GCHandleType.Pinned);

            return streamer.PinResidentBlocks(
                maxToPin,
                b => (handles[b].AddrOfPinnedObject(), (nuint)slabs[b].Length),
                totalBlockCount: Config.NumLayers,
                releaseStreamSlotsIfAllResident: releaseStreamSlotsIfAllResident);
        }
        finally
        {
            for (int i = 0; i < handles.Length; i++)
            {
                if (handles[i].IsAllocated) handles[i].Free();
            }
        }
    }

    private void EnsureResidentBlocksPinned()
    {
        if (_residencyAttempted || _gpu == null || _streamer == null || _gpuWs == null)
            return;
        _residencyAttempted = true;

        MediaGpuRuntime gpu = _gpu;
        AsyncBlockStreamer streamer = _streamer;
        GpuWorkspace ws = _gpuWs;

        bool noResidency = string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_VRAM_RESIDENCY"), "1", StringComparison.Ordinal);
        bool forceApuResidency = string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_FORCE_APU_RESIDENCY"), "1", StringComparison.Ordinal);

        int maxToPin = 0;
        if (!noResidency && (!gpu.IsIntegratedApu || forceApuResidency))
        {
            ulong reserve = ResolveResidencyReserveBytes(gpu);
            VramHeadroomSnapshot headroom = gpu.QueryVramHeadroom(reserve);
            int alreadyPinned = streamer.ResidentBlockCount;
            int remaining = Math.Max(0, Config.NumLayers - alreadyPinned);
            int additionalFit = streamer.AreStreamSlotsAllocated
                ? (int)Math.Min((ulong)Math.Max(0, remaining - 1), headroom.SafeAvailableBytes / (ulong)BlockLayout.TotalBytes)
                : AsyncBlockStreamer.ComputeMaxResidentBlockCount(
                    remaining,
                    (nuint)BlockLayout.TotalBytes,
                    headroom.SafeAvailableBytes,
                    allowZeroRingWhenFull: true);
            maxToPin = Math.Min(Config.NumLayers, alreadyPinned + additionalFit);

            string? maxBlocksEnv = Environment.GetEnvironmentVariable("GLACIER_LTX2_MAX_RESIDENT_BLOCKS");
            if (int.TryParse(maxBlocksEnv, out int cap) && cap >= 0)
                maxToPin = Math.Min(maxToPin, cap);

            GlacierDiagnostics.LogInformation(
                $"[Ltx2DiT] VRAM residency budget on {gpu.DeviceName}: alreadyPinned={alreadyPinned}, safeAvail={headroom.SafeAvailableBytes / (double)MiB:F0} MiB (reserve={headroom.SafetyReserveBytes / (double)MiB:F0} MiB) -> pinning up to {maxToPin}/{Config.NumLayers} blocks ({BlockLayout.TotalBytes / (double)MiB:F1} MiB/block).");
        }

        var pinSw = System.Diagnostics.Stopwatch.StartNew();
        int pinned = PinBlocksCore(streamer, maxToPin, releaseStreamSlotsIfAllResident: true);
        _lastPinOnlyMs = pinSw.ElapsedMilliseconds;

        var regSw = System.Diagnostics.Stopwatch.StartNew();
        if (_slabCache != null && pinned < Config.NumLayers)
        {
            // Optionally page-lock ONLY the non-resident tail (capped at 4 GiB unless forced) for direct zero-copy H2D DMA.
            var (tailPtr, slabSize) = _slabCache.GetBlockPointer(pinned);
            nuint tailBytes = checked((nuint)((long)(Config.NumLayers - pinned) * (long)slabSize));
            bool forceHostReg = string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_FORCE_HOST_REGISTER"), "1", StringComparison.Ordinal);
            if (tailBytes <= MaxAutoHostRegisterTailBytes || forceHostReg)
                streamer.TryRegisterHostRange(tailPtr, tailBytes);
        }
        _lastHostRegMs = regSw.ElapsedMilliseconds;

        // Cache tiny AdaLN modulation tables (~270 KB/block) for resident blocks so steps 1..N never touch cold mmap pages.
        if (pinned > 0)
        {
            int vDim = Config.VideoDim, aDim = Config.AudioDim;
            int modFloats = 6 * vDim + 6 * aDim + 5 * vDim + 5 * aDim;
            var cache = new float[]?[pinned];
            for (int b = 0; b < pinned; b++)
            {
                ReadOnlySpan<byte> slab = GetPackedBlockSpan(b);
                var table = new float[modFloats];
                int vOff = 0, aOff = 6 * vDim, vcOff = aOff + 6 * aDim, acOff = vcOff + 5 * vDim;
                SliceF32(slab, BlockLayout.VScaleShift).CopyTo(table.AsSpan(vOff, 6 * vDim));
                SliceF32(slab, BlockLayout.AScaleShift).CopyTo(table.AsSpan(aOff, 6 * aDim));
                SliceF32(slab, BlockLayout.VA2VScaleShift).CopyTo(table.AsSpan(vcOff, 5 * vDim));
                SliceF32(slab, BlockLayout.AA2VScaleShift).CopyTo(table.AsSpan(acOff, 5 * aDim));
                cache[b] = table;
            }
            ws.ResidentModTables = cache;
        }
        else
        {
            ws.ResidentModTables = null;
        }

        _lastResidencyPinMs = _lastPinOnlyMs + _lastHostRegMs;
        GlacierDiagnostics.LogInformation(
            $"[Ltx2DiT] Residency active: {pinned}/{Config.NumLayers} blocks pinned in VRAM ({streamer.ResidentWeightVramBytes / (double)MiB:F1} MiB), streamRing={streamer.StreamRingVramBytes / (double)MiB:F1} MiB, hostRegRanges={streamer.RegisteredHostRangeCount}, pinMs={_lastResidencyPinMs}.");
    }

    public void ReleaseResidentVram()
    {
        if (_gpuWs != null)
        {
            _gpuWs.DestroyGraphs();
            _gpuWs.ResidentModTables = null;
        }
        _streamer?.ReleaseResidentBlocks();
        _residencyAttempted = true;
    }

    private void ExecuteBlocksGpu(
        float[] vX, int vTokens,
        float[] aX, int aFrames,
        float[] vTxt, int numVTxt,
        float[] aTxt, int numATxt,
        float[] vTemb, float[] aTemb,
        float[] vCaSs, float[] vCaGate,
        float[] aCaSs, float[] aCaGate,
        int prefTok = 0, int suffTok = 0,
        float[]? vTembClean = null, float[]? vCaSsClean = null, float[]? vCaGateClean = null,
        bool condAudioClean = false,
        bool skipA2vCrossAttn = false)
    {
        bool hasCond = (prefTok > 0 || suffTok > 0) && vTembClean != null && vCaSsClean != null && vCaGateClean != null;
        int midTok = vTokens - prefTok - suffTok;
        MediaGpuRuntime gpu = _gpu!;
        AsyncBlockStreamer streamer = _streamer!;
        GpuWorkspace ws = _gpuWs!;
        GgufType wType = Ltx2WeightQuantizer.ToGgufType(WeightPrecision);

        // If workspace must grow (e.g. Stage-2 2x high-res latent refinement), release pinned resident blocks
        // BEFORE reallocating larger activation/scratch buffers, then re-pin safely for the new live VRAM budget.
        bool growingWorkspace = ws.VideoCap > 0 && (vTokens > ws.VideoCap || aFrames > ws.AudioCap);
        if (growingWorkspace && _residencyAttempted)
        {
            ws.DestroyGraphs();
            streamer.ReleaseResidentBlocks();
            ws.ResidentModTables = null;
            _residencyAttempted = false;
        }

        ws.Ensure(vTokens, aFrames, numVTxt, numATxt, Config);

        int vDim = Config.VideoDim, aDim = Config.AudioDim;
        int vHeads = Config.NumAttentionHeads, vHeadDim = Config.AttentionHeadDim;
        int aHeads = Config.AudioNumAttentionHeads, aHeadDim = Config.AudioAttentionHeadDim;
        float vScale = 1f / MathF.Sqrt(vHeadDim), aScale = 1f / MathF.Sqrt(aHeadDim);

        float[]? cleanModHost = null;
        if (hasCond)
        {
            int cleanFloats = 11 * vDim;
            if (ws.DModCleanPacked == IntPtr.Zero)
            {
                ws.CleanModTotalBytes = cleanFloats * sizeof(float);
                ws.DModCleanPacked = gpu.AllocateDevice((nuint)ws.CleanModTotalBytes);
                ws.DVModClean = ws.DModCleanPacked;
                ws.DVCaModClean = ws.DVModClean + (nint)(6 * vDim * sizeof(float));
            }
            cleanModHost = new float[cleanFloats];
        }

        if (!_ropeUploadedToGpu)
        {
            fixed (float* pVC = _vRopeCos) fixed (float* pVS = _vRopeSin)
            fixed (float* pCC = _vCaRopeCos) fixed (float* pCS = _vCaRopeSin)
            fixed (float* pAC = _aRopeCos) fixed (float* pAS = _aRopeSin)
            {
                gpu.CopyToDevice(ws.DVRopeCos, (IntPtr)pVC, (nuint)(_vRopeCos.Length * sizeof(float)));
                gpu.CopyToDevice(ws.DVRopeSin, (IntPtr)pVS, (nuint)(_vRopeSin.Length * sizeof(float)));
                gpu.CopyToDevice(ws.DVCaRopeCos, (IntPtr)pCC, (nuint)(_vCaRopeCos.Length * sizeof(float)));
                gpu.CopyToDevice(ws.DVCaRopeSin, (IntPtr)pCS, (nuint)(_vCaRopeSin.Length * sizeof(float)));
                gpu.CopyToDevice(ws.DARopeCos, (IntPtr)pAC, (nuint)(_aRopeCos.Length * sizeof(float)));
                gpu.CopyToDevice(ws.DARopeSin, (IntPtr)pAS, (nuint)(_aRopeSin.Length * sizeof(float)));
            }
            _ropeUploadedToGpu = true;
        }

        // Pre-size mma_q8 scratch + optional SageAttention2 scratch BEFORE residency budgeting and stream capture.
        int maxCols = Math.Max(Math.Max(vDim, Config.VideoFfnDim), Math.Max(Config.CrossAttentionDim, Config.AudioFfnDim));
        int maxBatch = Math.Max(Math.Max(vTokens, aFrames), Math.Max(numVTxt, numATxt));
        gpu.EnsureMmaQ8ScratchCapacity(streamer.ComputeStream, maxCols, maxBatch);
        bool useSageVideo = IsSageAttention2EnabledFor(vTokens, vHeadDim);
        if (useSageVideo)
            ws.EnsureSage(vTokens, vHeads, vHeadDim);

        // Lazily pin as many blocks as safely fit in live remaining VRAM (after VAE/Gemma/activations).
        EnsureResidentBlocksPinned();

        fixed (float* pVX = vX) fixed (float* pAX = aX)
        {
            gpu.CopyToDevice(ws.DVX, (IntPtr)pVX, (nuint)(vTokens * vDim * sizeof(float)));
            gpu.CopyToDevice(ws.DAX, (IntPtr)pAX, (nuint)(aFrames * aDim * sizeof(float)));
        }

        // Upload & Q8_1-quantize projected text context ONCE per cached prompt (zero H2D/quantize on steps 1..7!)
        bool vTxtPreQ;
        if (numVTxt > 0)
        {
            if (!ReferenceEquals(vTxt, ws.UploadedVTxtRef) || numVTxt != ws.UploadedVTxtTok)
            {
                fixed (float* pVTxt = vTxt)
                    gpu.CopyToDevice(ws.DVTxt, (IntPtr)pVTxt, (nuint)(vTxt.Length * sizeof(float)));
                ws.VTxtPreQuantized = gpu.TryQuantizeInputQ8_1(ws.DVTxt, ws.DVTxtQ, ws.DVTxtDS, Config.CrossAttentionDim, numVTxt, streamer.ComputeStream);
                ws.UploadedVTxtRef = vTxt;
                ws.UploadedVTxtTok = numVTxt;
            }
            vTxtPreQ = ws.VTxtPreQuantized;
        }
        else
        {
            ws.UploadedVTxtRef = null; ws.UploadedVTxtTok = 0; ws.VTxtPreQuantized = false;
            vTxtPreQ = false;
        }

        bool aTxtPreQ;
        if (numATxt > 0)
        {
            if (!ReferenceEquals(aTxt, ws.UploadedATxtRef) || numATxt != ws.UploadedATxtTok)
            {
                fixed (float* pATxt = aTxt)
                    gpu.CopyToDevice(ws.DATxt, (IntPtr)pATxt, (nuint)(aTxt.Length * sizeof(float)));
                ws.ATxtPreQuantized = gpu.TryQuantizeInputQ8_1(ws.DATxt, ws.DATxtQ, ws.DATxtDS, Config.AudioCrossAttentionDim, numATxt, streamer.ComputeStream);
                ws.UploadedATxtRef = aTxt;
                ws.UploadedATxtTok = numATxt;
            }
            aTxtPreQ = ws.ATxtPreQuantized;
        }
        else
        {
            ws.UploadedATxtRef = null; ws.UploadedATxtTok = 0; ws.ATxtPreQuantized = false;
            aTxtPreQ = false;
        }

        int residentCount = Math.Min(streamer.ResidentBlockCount, Config.NumLayers);
        Ltx2LoraWeights? activeLora = MathF.Abs(_activeLoraStrength) > 1e-8f ? _activeLora : null;
        bool useGraphs = activeLora == null && !hasCond && !skipA2vCrossAttn && (IsCudaGraphEnabled || IsHipGraphEnabled);
        float[]? loraHostX = null, loraHostY = null;
        if (useGraphs)
        {
            IntPtr slot0 = residentCount < Config.NumLayers ? streamer.GetDeviceSlotPointer(0) : IntPtr.Zero;
            IntPtr slot1 = residentCount < Config.NumLayers ? streamer.GetDeviceSlotPointer(1) : IntPtr.Zero;
            ws.EnsureGraphsFor(vTokens, aFrames, numVTxt, numATxt, residentCount, slot0, slot1);
        }

        float[]? modHostFallback = ws.PinnedMods == IntPtr.Zero ? new float[ws.ModTotalBytes / sizeof(float)] : null;
        float[]? vQkHost = (_fnRmsNormRopeSplit == IntPtr.Zero && _fnRopeSplit == IntPtr.Zero) ? new float[vTokens * vDim] : null;
        float[]? aQkHost = (_fnRmsNormRopeSplit == IntPtr.Zero && _fnRopeSplit == IntPtr.Zero) ? new float[aFrames * aDim] : null;

        // Pre-pack ALL block AdaLN modulation tables in parallel using Vector<float> SIMD BEFORE GPU launch
        // so the critical GraphLaunch loop never stalls on CPU arithmetic between blocks.
        if (ws.PinnedMods != IntPtr.Zero)
        {
            nint pinnedBase = (nint)ws.PinnedMods;
            int modStrideBytes = ws.ModTotalBytes;
            int vOff0 = 0, aOff0 = 6 * vDim, vcOff0 = aOff0 + 6 * aDim, acOff0 = vcOff0 + 5 * vDim;
            System.Threading.Tasks.Parallel.For(0, Config.NumLayers, b =>
            {
                ReadOnlySpan<float> vTbl, aTbl, vCaTbl, aCaTbl;
                float[]? cachedMod = ws.ResidentModTables != null && (uint)b < (uint)ws.ResidentModTables.Length
                    ? ws.ResidentModTables[b]
                    : null;
                if (cachedMod != null)
                {
                    vTbl = cachedMod.AsSpan(vOff0, 6 * vDim);
                    aTbl = cachedMod.AsSpan(aOff0, 6 * aDim);
                    vCaTbl = cachedMod.AsSpan(vcOff0, 5 * vDim);
                    aCaTbl = cachedMod.AsSpan(acOff0, 5 * aDim);
                }
                else
                {
                    ReadOnlySpan<byte> slab = GetPackedBlockSpan(b);
                    vTbl = SliceF32(slab, BlockLayout.VScaleShift);
                    aTbl = SliceF32(slab, BlockLayout.AScaleShift);
                    vCaTbl = SliceF32(slab, BlockLayout.VA2VScaleShift);
                    aCaTbl = SliceF32(slab, BlockLayout.AA2VScaleShift);
                }

                float* dst = (float*)(pinnedBase + (nint)((long)b * modStrideBytes));
                AddVectorsSimd(vTbl, vTemb, new Span<float>(dst + vOff0, 6 * vDim));
                AddVectorsSimd(aTbl, aTemb, new Span<float>(dst + aOff0, 6 * aDim));
                AddVectorsSimd(vCaTbl.Slice(0, 4 * vDim), vCaSs.AsSpan(0, 4 * vDim), new Span<float>(dst + vcOff0, 4 * vDim));
                AddVectorsSimd(vCaTbl.Slice(4 * vDim, vDim), vCaGate.AsSpan(0, vDim), new Span<float>(dst + vcOff0 + 4 * vDim, vDim));
                AddVectorsSimd(aCaTbl.Slice(0, 4 * aDim), aCaSs.AsSpan(0, 4 * aDim), new Span<float>(dst + acOff0, 4 * aDim));
                AddVectorsSimd(aCaTbl.Slice(4 * aDim, aDim), aCaGate.AsSpan(0, aDim), new Span<float>(dst + acOff0 + 4 * aDim, aDim));
            });
        }

        bool noFusedAct = string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_FUSED_Q8_ACT"), "1", StringComparison.Ordinal);
        bool canFusedV = !noFusedAct && gpu.IsMmaQ8Available && vTokens >= 16 && (vDim & 255) == 0 && (Config.VideoFfnDim & 255) == 0 &&
                         wType is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0;
        bool canFusedA = !noFusedAct && gpu.IsMmaQ8Available && aFrames >= 16 && (aDim & 255) == 0 && (Config.AudioFfnDim & 255) == 0 &&
                         wType is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0;
        bool canFusedResV = canFusedV && _fnAdaLnQ8_1 != IntPtr.Zero; // dummy alias avoided; exact check below
        bool canMmaQ8ResV = !noFusedAct && gpu.IsMmaQ8Available && vTokens >= 16 && (vDim & 255) == 0 &&
                            wType is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0;
        bool canMmaQ8ResA = !noFusedAct && gpu.IsMmaQ8Available && aFrames >= 16 && (aDim & 255) == 0 &&
                            wType is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0;
        _ = canFusedResV;

        void EnqueueBlockKernels(int blockIndex, IntPtr dSlab, IntPtr stream)
        {
            nint vSB = vDim * sizeof(float), aSB = aDim * sizeof(float);
            IntPtr Ptr(Ltx2SlabTensorSlice s) => dSlab + s.Offset;
            bool hasLora = activeLora != null && activeLora.HasAnyForLayer(blockIndex);
            bool blkFusedV = canFusedV && !hasLora;
            bool blkFusedA = canFusedA && !hasLora;
            bool blkMmaQ8ResV = canMmaQ8ResV && !hasLora;
            bool blkMmaQ8ResA = canMmaQ8ResA && !hasLora;

            void ApplyLora(Ltx2LoraTarget target, IntPtr dX, IntPtr dY, int m)
            {
                if (!hasLora || !activeLora!.TryGet(blockIndex, target, out var pair))
                    return;
                gpu.Driver.StreamSynchronize(stream);
                int xLen = checked(m * pair.Cols);
                int yLen = checked(m * pair.Rows);
                int scratchLen = checked(m * pair.Rank);
                if (loraHostX == null || loraHostX.Length < xLen) loraHostX = new float[xLen];
                if (loraHostY == null || loraHostY.Length < yLen) loraHostY = new float[yLen];
                if (_loraScratch == null || _loraScratch.Length < scratchLen) _loraScratch = new float[scratchLen];
                fixed (float* px = loraHostX) fixed (float* py = loraHostY)
                {
                    gpu.CopyToHost((IntPtr)px, dX, (nuint)((long)xLen * sizeof(float)));
                    gpu.CopyToHost((IntPtr)py, dY, (nuint)((long)yLen * sizeof(float)));
                    pair.ApplyDelta(loraHostX.AsSpan(0, xLen), loraHostY.AsSpan(0, yLen), m, _activeLoraStrength, _loraScratch);
                    gpu.CopyToDevice(dY, (IntPtr)py, (nuint)((long)yLen * sizeof(float)));
                }
            }

            // Contiguous slice helpers for official per-token t=0.0 I2V/FLF2V conditioning (zero new GPU kernels!)
            long q8DsStride = ((vDim + 31) >> 5) * 8L;
            bool AdaLnQ8_1Video(int modOffBytes, bool isCrossAttn, int shiftOffBytes, int scaleOffBytes, bool allow)
            {
                IntPtr noisyBase = isCrossAttn ? ws.DVCaMod : ws.DVModShifted;
                if (!hasCond)
                    return TryLaunchAdaLnQ8_1(gpu, stream, ws.DVX, ws.DVYQ, ws.DVYDS, noisyBase + shiftOffBytes, noisyBase + scaleOffBytes, vTokens, vDim, allow);
                _ = modOffBytes;
                IntPtr cleanBase = isCrossAttn ? ws.DVCaModClean : ws.DVModClean;
                if (prefTok > 0 && !TryLaunchAdaLnQ8_1(gpu, stream, ws.DVX, ws.DVYQ, ws.DVYDS, cleanBase + shiftOffBytes, cleanBase + scaleOffBytes, prefTok, vDim, allow))
                    return false;
                if (midTok > 0 && !TryLaunchAdaLnQ8_1(gpu, stream,
                        ws.DVX + (nint)((long)prefTok * vDim * sizeof(float)),
                        ws.DVYQ + (nint)((long)prefTok * vDim),
                        ws.DVYDS + (nint)((long)prefTok * q8DsStride),
                        noisyBase + shiftOffBytes, noisyBase + scaleOffBytes, midTok, vDim, allow))
                    return false;
                if (suffTok > 0 && !TryLaunchAdaLnQ8_1(gpu, stream,
                        ws.DVX + (nint)((long)(prefTok + midTok) * vDim * sizeof(float)),
                        ws.DVYQ + (nint)((long)(prefTok + midTok) * vDim),
                        ws.DVYDS + (nint)((long)(prefTok + midTok) * q8DsStride),
                        cleanBase + shiftOffBytes, cleanBase + scaleOffBytes, suffTok, vDim, allow))
                    return false;
                return true;
            }

            void AdaLnF32Video(bool isCrossAttn, int shiftOffBytes, int scaleOffBytes)
            {
                IntPtr noisyBase = isCrossAttn ? ws.DVCaMod : ws.DVModShifted;
                if (!hasCond)
                {
                    LaunchAdaLn(gpu, stream, ws.DVX, ws.DVY, noisyBase + shiftOffBytes, noisyBase + scaleOffBytes, vTokens, vDim);
                    return;
                }
                IntPtr cleanBase = isCrossAttn ? ws.DVCaModClean : ws.DVModClean;
                if (prefTok > 0)
                    LaunchAdaLn(gpu, stream, ws.DVX, ws.DVY, cleanBase + shiftOffBytes, cleanBase + scaleOffBytes, prefTok, vDim);
                if (midTok > 0)
                    LaunchAdaLn(gpu, stream,
                        ws.DVX + (nint)((long)prefTok * vDim * sizeof(float)),
                        ws.DVY + (nint)((long)prefTok * vDim * sizeof(float)),
                        noisyBase + shiftOffBytes, noisyBase + scaleOffBytes, midTok, vDim);
                if (suffTok > 0)
                    LaunchAdaLn(gpu, stream,
                        ws.DVX + (nint)((long)(prefTok + midTok) * vDim * sizeof(float)),
                        ws.DVY + (nint)((long)(prefTok + midTok) * vDim * sizeof(float)),
                        cleanBase + shiftOffBytes, cleanBase + scaleOffBytes, suffTok, vDim);
            }

            void ResidualGatedVideo(IntPtr dUpdate, bool isCrossAttn, int gateOffBytes)
            {
                IntPtr noisyBase = isCrossAttn ? ws.DVCaMod : ws.DVModShifted;
                if (!hasCond)
                {
                    LaunchResidualGated(gpu, stream, ws.DVX, dUpdate, noisyBase + gateOffBytes, vTokens * vDim, vDim);
                    return;
                }
                IntPtr cleanBase = isCrossAttn ? ws.DVCaModClean : ws.DVModClean;
                if (prefTok > 0)
                    LaunchResidualGated(gpu, stream, ws.DVX, dUpdate, cleanBase + gateOffBytes, prefTok * vDim, vDim);
                if (midTok > 0)
                    LaunchResidualGated(gpu, stream,
                        ws.DVX + (nint)((long)prefTok * vDim * sizeof(float)),
                        dUpdate + (nint)((long)prefTok * vDim * sizeof(float)),
                        noisyBase + gateOffBytes, midTok * vDim, vDim);
                if (suffTok > 0)
                    LaunchResidualGated(gpu, stream,
                        ws.DVX + (nint)((long)(prefTok + midTok) * vDim * sizeof(float)),
                        dUpdate + (nint)((long)(prefTok + midTok) * vDim * sizeof(float)),
                        cleanBase + gateOffBytes, suffTok * vDim, vDim);
            }

            // 1a. Video Self-Attention
            bool vq = AdaLnQ8_1Video(0, isCrossAttn: false, 0, (int)vSB, blkFusedV);
            if (!vq)
            {
                AdaLnF32Video(isCrossAttn: false, 0, (int)vSB);
                vq = !hasLora && gpu.TryQuantizeInputQ8_1(ws.DVY, ws.DVYQ, ws.DVYDS, vDim, vTokens, stream);
            }
            if (vq)
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VAttn1Q_W), Ptr(BlockLayout.VAttn1Q_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DVQ, BlockLayout.VAttn1Q_W.Cols, BlockLayout.VAttn1Q_W.Rows, vTokens, stream: stream);
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VAttn1K_W), Ptr(BlockLayout.VAttn1K_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DVK, BlockLayout.VAttn1K_W.Cols, BlockLayout.VAttn1K_W.Rows, vTokens, stream: stream);
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VAttn1V_W), Ptr(BlockLayout.VAttn1V_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DVV, BlockLayout.VAttn1V_W.Cols, BlockLayout.VAttn1V_W.Rows, vTokens, stream: stream);
            }
            else
            {
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1Q_W), Ptr(BlockLayout.VAttn1Q_B), ws.DVY, ws.DVQ, BlockLayout.VAttn1Q_W.Cols, BlockLayout.VAttn1Q_W.Rows, vTokens, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1K_W), Ptr(BlockLayout.VAttn1K_B), ws.DVY, ws.DVK, BlockLayout.VAttn1K_W.Cols, BlockLayout.VAttn1K_W.Rows, vTokens, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1V_W), Ptr(BlockLayout.VAttn1V_B), ws.DVY, ws.DVV, BlockLayout.VAttn1V_W.Cols, BlockLayout.VAttn1V_W.Rows, vTokens, stream: stream);
                ApplyLora(Ltx2LoraTarget.VAttn1Q, ws.DVY, ws.DVQ, vTokens);
                ApplyLora(Ltx2LoraTarget.VAttn1K, ws.DVY, ws.DVK, vTokens);
                ApplyLora(Ltx2LoraTarget.VAttn1V, ws.DVY, ws.DVV, vTokens);
            }
            LaunchRmsNormRopeSplit(gpu, stream, ws.DVQ, Ptr(BlockLayout.VAttn1NormQ), ws.DVRopeCos, ws.DVRopeSin, vQkHost, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim, Config.NormEps);
            LaunchRmsNormRopeSplit(gpu, stream, ws.DVK, Ptr(BlockLayout.VAttn1NormK), ws.DVRopeCos, ws.DVRopeSin, vQkHost, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim, Config.NormEps);
            LaunchAttnBi(gpu, stream, ws, ws.DVQ, ws.DVK, ws.DVV, ws.DVAttn, vHeads, vHeadDim, vTokens, vScale, allowSage: useSageVideo);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1O_W), Ptr(BlockLayout.VAttn1O_B), ws.DVAttn, ws.DVY, BlockLayout.VAttn1O_W.Cols, BlockLayout.VAttn1O_W.Rows, vTokens, stream: stream);
            ApplyLora(Ltx2LoraTarget.VAttn1O, ws.DVAttn, ws.DVY, vTokens);
            ResidualGatedVideo(ws.DVY, isCrossAttn: false, 2 * (int)vSB);

            // 1b. Audio Self-Attention
            bool aq = TryLaunchAdaLnQ8_1(gpu, stream, ws.DAX, ws.DAYQ, ws.DAYDS, ws.DAModShifted, ws.DAModShifted + aSB, aFrames, aDim, blkFusedA);
            if (!aq)
            {
                LaunchAdaLn(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted, ws.DAModShifted + aSB, aFrames, aDim);
                aq = !hasLora && gpu.TryQuantizeInputQ8_1(ws.DAY, ws.DAYQ, ws.DAYDS, aDim, aFrames, stream);
            }
            if (aq)
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AAttn1Q_W), Ptr(BlockLayout.AAttn1Q_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DAQ, BlockLayout.AAttn1Q_W.Cols, BlockLayout.AAttn1Q_W.Rows, aFrames, stream: stream);
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AAttn1K_W), Ptr(BlockLayout.AAttn1K_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DAK, BlockLayout.AAttn1K_W.Cols, BlockLayout.AAttn1K_W.Rows, aFrames, stream: stream);
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AAttn1V_W), Ptr(BlockLayout.AAttn1V_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DAV, BlockLayout.AAttn1V_W.Cols, BlockLayout.AAttn1V_W.Rows, aFrames, stream: stream);
            }
            else
            {
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1Q_W), Ptr(BlockLayout.AAttn1Q_B), ws.DAY, ws.DAQ, BlockLayout.AAttn1Q_W.Cols, BlockLayout.AAttn1Q_W.Rows, aFrames, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1K_W), Ptr(BlockLayout.AAttn1K_B), ws.DAY, ws.DAK, BlockLayout.AAttn1K_W.Cols, BlockLayout.AAttn1K_W.Rows, aFrames, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1V_W), Ptr(BlockLayout.AAttn1V_B), ws.DAY, ws.DAV, BlockLayout.AAttn1V_W.Cols, BlockLayout.AAttn1V_W.Rows, aFrames, stream: stream);
                ApplyLora(Ltx2LoraTarget.AAttn1Q, ws.DAY, ws.DAQ, aFrames);
                ApplyLora(Ltx2LoraTarget.AAttn1K, ws.DAY, ws.DAK, aFrames);
                ApplyLora(Ltx2LoraTarget.AAttn1V, ws.DAY, ws.DAV, aFrames);
            }
            LaunchRmsNormRopeSplit(gpu, stream, ws.DAQ, Ptr(BlockLayout.AAttn1NormQ), ws.DARopeCos, ws.DARopeSin, aQkHost, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            LaunchRmsNormRopeSplit(gpu, stream, ws.DAK, Ptr(BlockLayout.AAttn1NormK), ws.DARopeCos, ws.DARopeSin, aQkHost, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            LaunchAttnBi(gpu, stream, ws, ws.DAQ, ws.DAK, ws.DAV, ws.DAAttn, aHeads, aHeadDim, aFrames, aScale, allowSage: false);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1O_W), Ptr(BlockLayout.AAttn1O_B), ws.DAAttn, ws.DAY, BlockLayout.AAttn1O_W.Cols, BlockLayout.AAttn1O_W.Rows, aFrames, stream: stream);
            ApplyLora(Ltx2LoraTarget.AAttn1O, ws.DAAttn, ws.DAY, aFrames);
            LaunchResidualGated(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted + 2 * aSB, aFrames * aDim, aDim);

            // 2a. Video Text Cross-Attention
            if (numVTxt > 0)
            {
                if (TryLaunchRmsNormQ8_1(gpu, stream, ws.DVX, IntPtr.Zero, ws.DVYQ, ws.DVYDS, vTokens, vDim, Config.NormEps, blkMmaQ8ResV))
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VAttn2Q_W), Ptr(BlockLayout.VAttn2Q_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DVQ, BlockLayout.VAttn2Q_W.Cols, BlockLayout.VAttn2Q_W.Rows, vTokens, stream: stream);
                }
                else
                {
                    LaunchRmsNorm(gpu, stream, ws.DVX, ws.DOnesV, ws.DVY, vDim, vTokens, Config.NormEps);
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2Q_W), Ptr(BlockLayout.VAttn2Q_B), ws.DVY, ws.DVQ, BlockLayout.VAttn2Q_W.Cols, BlockLayout.VAttn2Q_W.Rows, vTokens, stream: stream);
                    ApplyLora(Ltx2LoraTarget.VAttn2Q, ws.DVY, ws.DVQ, vTokens);
                }
                if (vTxtPreQ && !hasLora)
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VAttn2K_W), Ptr(BlockLayout.VAttn2K_B), ws.DVTxtQ, ws.DVTxtDS, ws.DVTxt, ws.DVTxtK, BlockLayout.VAttn2K_W.Cols, BlockLayout.VAttn2K_W.Rows, numVTxt, stream: stream);
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VAttn2V_W), Ptr(BlockLayout.VAttn2V_B), ws.DVTxtQ, ws.DVTxtDS, ws.DVTxt, ws.DVTxtV, BlockLayout.VAttn2V_W.Cols, BlockLayout.VAttn2V_W.Rows, numVTxt, stream: stream);
                }
                else
                {
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2K_W), Ptr(BlockLayout.VAttn2K_B), ws.DVTxt, ws.DVTxtK, BlockLayout.VAttn2K_W.Cols, BlockLayout.VAttn2K_W.Rows, numVTxt, stream: stream);
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2V_W), Ptr(BlockLayout.VAttn2V_B), ws.DVTxt, ws.DVTxtV, BlockLayout.VAttn2V_W.Cols, BlockLayout.VAttn2V_W.Rows, numVTxt, stream: stream);
                    ApplyLora(Ltx2LoraTarget.VAttn2K, ws.DVTxt, ws.DVTxtK, numVTxt);
                    ApplyLora(Ltx2LoraTarget.VAttn2V, ws.DVTxt, ws.DVTxtV, numVTxt);
                }
                LaunchRmsNorm(gpu, stream, ws.DVQ, Ptr(BlockLayout.VAttn2NormQ), ws.DVQ, vDim, vTokens, Config.NormEps);
                LaunchRmsNorm(gpu, stream, ws.DVTxtK, Ptr(BlockLayout.VAttn2NormK), ws.DVTxtK, vDim, numVTxt, Config.NormEps);
                LaunchAttnCross(gpu, stream, ws.DVQ, ws.DVTxtK, ws.DVTxtV, ws.DVAttn, vHeads, vHeadDim, vTokens, numVTxt, vScale);
                if (blkMmaQ8ResV && gpu.TryQuantizeInputQ8_1(ws.DVAttn, ws.DVYQ, ws.DVYDS, vDim, vTokens, stream))
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VAttn2O_W), Ptr(BlockLayout.VAttn2O_B), ws.DVYQ, ws.DVYDS, ws.DVAttn, IntPtr.Zero, BlockLayout.VAttn2O_W.Cols, BlockLayout.VAttn2O_W.Rows, vTokens, dResidual: ws.DVX, stream: stream);
                }
                else
                {
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2O_W), Ptr(BlockLayout.VAttn2O_B), ws.DVAttn, ws.DVY, BlockLayout.VAttn2O_W.Cols, BlockLayout.VAttn2O_W.Rows, vTokens, stream: stream);
                    ApplyLora(Ltx2LoraTarget.VAttn2O, ws.DVAttn, ws.DVY, vTokens);
                    LaunchVecAdd(gpu, stream, ws.DVX, ws.DVY, vTokens * vDim);
                }
            }

            // 2b. Audio Text Cross-Attention
            if (numATxt > 0)
            {
                if (TryLaunchRmsNormQ8_1(gpu, stream, ws.DAX, IntPtr.Zero, ws.DAYQ, ws.DAYDS, aFrames, aDim, Config.NormEps, blkMmaQ8ResA))
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AAttn2Q_W), Ptr(BlockLayout.AAttn2Q_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DAQ, BlockLayout.AAttn2Q_W.Cols, BlockLayout.AAttn2Q_W.Rows, aFrames, stream: stream);
                }
                else
                {
                    LaunchRmsNorm(gpu, stream, ws.DAX, ws.DOnesA, ws.DAY, aDim, aFrames, Config.NormEps);
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2Q_W), Ptr(BlockLayout.AAttn2Q_B), ws.DAY, ws.DAQ, BlockLayout.AAttn2Q_W.Cols, BlockLayout.AAttn2Q_W.Rows, aFrames, stream: stream);
                    ApplyLora(Ltx2LoraTarget.AAttn2Q, ws.DAY, ws.DAQ, aFrames);
                }
                if (aTxtPreQ && !hasLora)
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AAttn2K_W), Ptr(BlockLayout.AAttn2K_B), ws.DATxtQ, ws.DATxtDS, ws.DATxt, ws.DATxtK, BlockLayout.AAttn2K_W.Cols, BlockLayout.AAttn2K_W.Rows, numATxt, stream: stream);
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AAttn2V_W), Ptr(BlockLayout.AAttn2V_B), ws.DATxtQ, ws.DATxtDS, ws.DATxt, ws.DATxtV, BlockLayout.AAttn2V_W.Cols, BlockLayout.AAttn2V_W.Rows, numATxt, stream: stream);
                }
                else
                {
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2K_W), Ptr(BlockLayout.AAttn2K_B), ws.DATxt, ws.DATxtK, BlockLayout.AAttn2K_W.Cols, BlockLayout.AAttn2K_W.Rows, numATxt, stream: stream);
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2V_W), Ptr(BlockLayout.AAttn2V_B), ws.DATxt, ws.DATxtV, BlockLayout.AAttn2V_W.Cols, BlockLayout.AAttn2V_W.Rows, numATxt, stream: stream);
                    ApplyLora(Ltx2LoraTarget.AAttn2K, ws.DATxt, ws.DATxtK, numATxt);
                    ApplyLora(Ltx2LoraTarget.AAttn2V, ws.DATxt, ws.DATxtV, numATxt);
                }
                LaunchRmsNorm(gpu, stream, ws.DAQ, Ptr(BlockLayout.AAttn2NormQ), ws.DAQ, aDim, aFrames, Config.NormEps);
                LaunchRmsNorm(gpu, stream, ws.DATxtK, Ptr(BlockLayout.AAttn2NormK), ws.DATxtK, aDim, numATxt, Config.NormEps);
                LaunchAttnCross(gpu, stream, ws.DAQ, ws.DATxtK, ws.DATxtV, ws.DAAttn, aHeads, aHeadDim, aFrames, numATxt, aScale);
                if (blkMmaQ8ResA && gpu.TryQuantizeInputQ8_1(ws.DAAttn, ws.DAYQ, ws.DAYDS, aDim, aFrames, stream))
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AAttn2O_W), Ptr(BlockLayout.AAttn2O_B), ws.DAYQ, ws.DAYDS, ws.DAAttn, IntPtr.Zero, BlockLayout.AAttn2O_W.Cols, BlockLayout.AAttn2O_W.Rows, aFrames, dResidual: ws.DAX, stream: stream);
                }
                else
                {
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2O_W), Ptr(BlockLayout.AAttn2O_B), ws.DAAttn, ws.DAY, BlockLayout.AAttn2O_W.Cols, BlockLayout.AAttn2O_W.Rows, aFrames, stream: stream);
                    ApplyLora(Ltx2LoraTarget.AAttn2O, ws.DAAttn, ws.DAY, aFrames);
                    LaunchVecAdd(gpu, stream, ws.DAX, ws.DAY, aFrames * aDim);
                }
            }

            // 3. Bidirectional Audio <-> Video Cross-Modal Attention
            if (!skipA2vCrossAttn)
            {
                bool a2vVQ = AdaLnQ8_1Video(0, isCrossAttn: true, (int)vSB, 0, blkMmaQ8ResV);
                if (a2vVQ)
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.A2VQ_W), Ptr(BlockLayout.A2VQ_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DCmVQ, BlockLayout.A2VQ_W.Cols, BlockLayout.A2VQ_W.Rows, vTokens, stream: stream);
                }
                else
                {
                    AdaLnF32Video(isCrossAttn: true, (int)vSB, 0);
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VQ_W), Ptr(BlockLayout.A2VQ_B), ws.DVY, ws.DCmVQ, BlockLayout.A2VQ_W.Cols, BlockLayout.A2VQ_W.Rows, vTokens, stream: stream);
                    ApplyLora(Ltx2LoraTarget.A2VQ, ws.DVY, ws.DCmVQ, vTokens);
                }
                bool a2vQ = TryLaunchAdaLnQ8_1(gpu, stream, ws.DAX, ws.DAYQ, ws.DAYDS, ws.DACaMod + aSB, ws.DACaMod, aFrames, aDim, blkMmaQ8ResA);
                if (!a2vQ)
                {
                    LaunchAdaLn(gpu, stream, ws.DAX, ws.DAY, ws.DACaMod + aSB, ws.DACaMod, aFrames, aDim);
                    a2vQ = !hasLora && gpu.TryQuantizeInputQ8_1(ws.DAY, ws.DAYQ, ws.DAYDS, aDim, aFrames, stream);
                }
                if (a2vQ)
                {
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.A2VK_W), Ptr(BlockLayout.A2VK_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DCmAK, BlockLayout.A2VK_W.Cols, BlockLayout.A2VK_W.Rows, aFrames, stream: stream);
                    gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.A2VV_W), Ptr(BlockLayout.A2VV_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DCmAV, BlockLayout.A2VV_W.Cols, BlockLayout.A2VV_W.Rows, aFrames, stream: stream);
                }
                else
                {
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VK_W), Ptr(BlockLayout.A2VK_B), ws.DAY, ws.DCmAK, BlockLayout.A2VK_W.Cols, BlockLayout.A2VK_W.Rows, aFrames, stream: stream);
                    gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VV_W), Ptr(BlockLayout.A2VV_B), ws.DAY, ws.DCmAV, BlockLayout.A2VV_W.Cols, BlockLayout.A2VV_W.Rows, aFrames, stream: stream);
                    ApplyLora(Ltx2LoraTarget.A2VK, ws.DAY, ws.DCmAK, aFrames);
                    ApplyLora(Ltx2LoraTarget.A2VV, ws.DAY, ws.DCmAV, aFrames);
                }
                LaunchRmsNormRopeSplit(gpu, stream, ws.DCmVQ, Ptr(BlockLayout.A2VNormQ), ws.DVCaRopeCos, ws.DVCaRopeSin, aQkHost, _vCaRopeCos, _vCaRopeSin, vTokens, aHeads, aHeadDim, Config.NormEps);
                LaunchRmsNormRopeSplit(gpu, stream, ws.DCmAK, Ptr(BlockLayout.A2VNormK), ws.DARopeCos, ws.DARopeSin, aQkHost, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
                LaunchAttnCross(gpu, stream, ws.DCmVQ, ws.DCmAK, ws.DCmAV, ws.DCmVAttn, aHeads, aHeadDim, vTokens, aFrames, aScale);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VO_W), Ptr(BlockLayout.A2VO_B), ws.DCmVAttn, ws.DVQ, BlockLayout.A2VO_W.Cols, BlockLayout.A2VO_W.Rows, vTokens, stream: stream);
                ApplyLora(Ltx2LoraTarget.A2VO, ws.DCmVAttn, ws.DVQ, vTokens);
            }

            bool v2aAQ = TryLaunchAdaLnQ8_1(gpu, stream, ws.DAX, ws.DAYQ, ws.DAYDS, ws.DACaMod + 3 * aSB, ws.DACaMod + 2 * aSB, aFrames, aDim, blkMmaQ8ResA);
            if (v2aAQ)
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.V2AQ_W), Ptr(BlockLayout.V2AQ_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DCmAQ, BlockLayout.V2AQ_W.Cols, BlockLayout.V2AQ_W.Rows, aFrames, stream: stream);
            }
            else
            {
                LaunchAdaLn(gpu, stream, ws.DAX, ws.DAY, ws.DACaMod + 3 * aSB, ws.DACaMod + 2 * aSB, aFrames, aDim);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AQ_W), Ptr(BlockLayout.V2AQ_B), ws.DAY, ws.DCmAQ, BlockLayout.V2AQ_W.Cols, BlockLayout.V2AQ_W.Rows, aFrames, stream: stream);
                ApplyLora(Ltx2LoraTarget.V2AQ, ws.DAY, ws.DCmAQ, aFrames);
            }
            bool v2aQ = AdaLnQ8_1Video(0, isCrossAttn: true, 3 * (int)vSB, 2 * (int)vSB, blkMmaQ8ResV);
            if (!v2aQ)
            {
                AdaLnF32Video(isCrossAttn: true, 3 * (int)vSB, 2 * (int)vSB);
                v2aQ = !hasLora && gpu.TryQuantizeInputQ8_1(ws.DVY, ws.DVYQ, ws.DVYDS, vDim, vTokens, stream);
            }
            if (v2aQ)
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.V2AK_W), Ptr(BlockLayout.V2AK_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DCmVK, BlockLayout.V2AK_W.Cols, BlockLayout.V2AK_W.Rows, vTokens, stream: stream);
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.V2AV_W), Ptr(BlockLayout.V2AV_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DCmVV, BlockLayout.V2AV_W.Cols, BlockLayout.V2AV_W.Rows, vTokens, stream: stream);
            }
            else
            {
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AK_W), Ptr(BlockLayout.V2AK_B), ws.DVY, ws.DCmVK, BlockLayout.V2AK_W.Cols, BlockLayout.V2AK_W.Rows, vTokens, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AV_W), Ptr(BlockLayout.V2AV_B), ws.DVY, ws.DCmVV, BlockLayout.V2AV_W.Cols, BlockLayout.V2AV_W.Rows, vTokens, stream: stream);
                ApplyLora(Ltx2LoraTarget.V2AK, ws.DVY, ws.DCmVK, vTokens);
                ApplyLora(Ltx2LoraTarget.V2AV, ws.DVY, ws.DCmVV, vTokens);
            }
            LaunchRmsNormRopeSplit(gpu, stream, ws.DCmAQ, Ptr(BlockLayout.V2ANormQ), ws.DARopeCos, ws.DARopeSin, aQkHost, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim, Config.NormEps);
            LaunchRmsNormRopeSplit(gpu, stream, ws.DCmVK, Ptr(BlockLayout.V2ANormK), ws.DVCaRopeCos, ws.DVCaRopeSin, aQkHost, _vCaRopeCos, _vCaRopeSin, vTokens, aHeads, aHeadDim, Config.NormEps);
            LaunchAttnCross(gpu, stream, ws.DCmAQ, ws.DCmVK, ws.DCmVV, ws.DCmAAttn, aHeads, aHeadDim, aFrames, vTokens, aScale);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AO_W), Ptr(BlockLayout.V2AO_B), ws.DCmAAttn, ws.DAQ, BlockLayout.V2AO_W.Cols, BlockLayout.V2AO_W.Rows, aFrames, stream: stream);
            ApplyLora(Ltx2LoraTarget.V2AO, ws.DCmAAttn, ws.DAQ, aFrames);

            if (!skipA2vCrossAttn)
                ResidualGatedVideo(ws.DVQ, isCrossAttn: true, 4 * (int)vSB);
            LaunchResidualGated(gpu, stream, ws.DAX, ws.DAQ, ws.DACaMod + 4 * aSB, aFrames * aDim, aDim);

            // 4a. Video FFN
            if (AdaLnQ8_1Video(0, isCrossAttn: false, 3 * (int)vSB, 4 * (int)vSB, blkFusedV))
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VFf0_W), Ptr(BlockLayout.VFf0_B), ws.DVYQ, ws.DVYDS, ws.DVY, ws.DVFfn, BlockLayout.VFf0_W.Cols, BlockLayout.VFf0_W.Rows, vTokens, stream: stream);
            }
            else
            {
                AdaLnF32Video(isCrossAttn: false, 3 * (int)vSB, 4 * (int)vSB);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VFf0_W), Ptr(BlockLayout.VFf0_B), ws.DVY, ws.DVFfn, BlockLayout.VFf0_W.Cols, BlockLayout.VFf0_W.Rows, vTokens, stream: stream);
                ApplyLora(Ltx2LoraTarget.VFf0, ws.DVY, ws.DVFfn, vTokens);
            }
            if (TryLaunchGeluQ8_1(gpu, stream, ws.DVFfn, ws.DVFfnQ, ws.DVFfnDS, vTokens, Config.VideoFfnDim, blkFusedV))
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.VFf2_W), Ptr(BlockLayout.VFf2_B), ws.DVFfnQ, ws.DVFfnDS, ws.DVFfn, ws.DVY, BlockLayout.VFf2_W.Cols, BlockLayout.VFf2_W.Rows, vTokens, stream: stream);
            }
            else
            {
                LaunchGelu(gpu, stream, ws.DVFfn, vTokens * Config.VideoFfnDim);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VFf2_W), Ptr(BlockLayout.VFf2_B), ws.DVFfn, ws.DVY, BlockLayout.VFf2_W.Cols, BlockLayout.VFf2_W.Rows, vTokens, stream: stream);
                ApplyLora(Ltx2LoraTarget.VFf2, ws.DVFfn, ws.DVY, vTokens);
            }
            ResidualGatedVideo(ws.DVY, isCrossAttn: false, 5 * (int)vSB);

            // 4b. Audio FFN
            if (TryLaunchAdaLnQ8_1(gpu, stream, ws.DAX, ws.DAYQ, ws.DAYDS, ws.DAModShifted + 3 * aSB, ws.DAModShifted + 4 * aSB, aFrames, aDim, blkFusedA))
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AFf0_W), Ptr(BlockLayout.AFf0_B), ws.DAYQ, ws.DAYDS, ws.DAY, ws.DAFfn, BlockLayout.AFf0_W.Cols, BlockLayout.AFf0_W.Rows, aFrames, stream: stream);
            }
            else
            {
                LaunchAdaLn(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted + 3 * aSB, ws.DAModShifted + 4 * aSB, aFrames, aDim);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AFf0_W), Ptr(BlockLayout.AFf0_B), ws.DAY, ws.DAFfn, BlockLayout.AFf0_W.Cols, BlockLayout.AFf0_W.Rows, aFrames, stream: stream);
                ApplyLora(Ltx2LoraTarget.AFf0, ws.DAY, ws.DAFfn, aFrames);
            }
            if (TryLaunchGeluQ8_1(gpu, stream, ws.DAFfn, ws.DAFfnQ, ws.DAFfnDS, aFrames, Config.AudioFfnDim, blkFusedA))
            {
                gpu.LaunchMatMulBatchPreQuantized(wType, Ptr(BlockLayout.AFf2_W), Ptr(BlockLayout.AFf2_B), ws.DAFfnQ, ws.DAFfnDS, ws.DAFfn, ws.DAY, BlockLayout.AFf2_W.Cols, BlockLayout.AFf2_W.Rows, aFrames, stream: stream);
            }
            else
            {
                LaunchGelu(gpu, stream, ws.DAFfn, aFrames * Config.AudioFfnDim);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AFf2_W), Ptr(BlockLayout.AFf2_B), ws.DAFfn, ws.DAY, BlockLayout.AFf2_W.Cols, BlockLayout.AFf2_W.Rows, aFrames, stream: stream);
                ApplyLora(Ltx2LoraTarget.AFf2, ws.DAFfn, ws.DAY, aFrames);
            }
            LaunchResidualGated(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted + 5 * aSB, aFrames * aDim, aDim);
        }

        Action<int, IntPtr, IntPtr> execBlock = (blockIndex, dSlab, stream) =>
        {
            // Fast path: modulation tables were already pre-packed in parallel via Vector<float> SIMD.
            if (ws.PinnedMods != IntPtr.Zero)
            {
                IntPtr pSlot = ws.PinnedMods + (nint)((long)blockIndex * ws.ModTotalBytes);
                gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(ws.DModPacked, pSlot, (nuint)ws.ModTotalBytes, stream), "HtoD(modPacked)");
            }
            else
            {
                int vOff = 0, aOff = 6 * vDim, vcOff = aOff + 6 * aDim, acOff = vcOff + 5 * vDim;
                ReadOnlySpan<float> vTbl, aTbl, vCaTbl, aCaTbl;
                float[]? cachedMod = ws.ResidentModTables != null && (uint)blockIndex < (uint)ws.ResidentModTables.Length
                    ? ws.ResidentModTables[blockIndex]
                    : null;
                if (cachedMod != null)
                {
                    vTbl = cachedMod.AsSpan(vOff, 6 * vDim);
                    aTbl = cachedMod.AsSpan(aOff, 6 * aDim);
                    vCaTbl = cachedMod.AsSpan(vcOff, 5 * vDim);
                    aCaTbl = cachedMod.AsSpan(acOff, 5 * aDim);
                }
                else
                {
                    ReadOnlySpan<byte> slab = GetPackedBlockSpan(blockIndex);
                    vTbl = SliceF32(slab, BlockLayout.VScaleShift);
                    aTbl = SliceF32(slab, BlockLayout.AScaleShift);
                    vCaTbl = SliceF32(slab, BlockLayout.VA2VScaleShift);
                    aCaTbl = SliceF32(slab, BlockLayout.AA2VScaleShift);
                }
                float[] dst = modHostFallback!;
                AddVectorsSimd(vTbl, vTemb, dst.AsSpan(vOff, 6 * vDim));
                AddVectorsSimd(aTbl, aTemb, dst.AsSpan(aOff, 6 * aDim));
                AddVectorsSimd(vCaTbl.Slice(0, 4 * vDim), vCaSs.AsSpan(0, 4 * vDim), dst.AsSpan(vcOff, 4 * vDim));
                AddVectorsSimd(vCaTbl.Slice(4 * vDim, vDim), vCaGate.AsSpan(0, vDim), dst.AsSpan(vcOff + 4 * vDim, vDim));
                AddVectorsSimd(aCaTbl.Slice(0, 4 * aDim), aCaSs.AsSpan(0, 4 * aDim), dst.AsSpan(acOff, 4 * aDim));
                AddVectorsSimd(aCaTbl.Slice(4 * aDim, aDim), aCaGate.AsSpan(0, aDim), dst.AsSpan(acOff + 4 * aDim, aDim));
                fixed (float* pM = dst)
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(ws.DModPacked, (IntPtr)pM, (nuint)ws.ModTotalBytes, stream), "HtoD(modPacked)");
            }

            if (hasCond)
            {
                int vOffC = 0, vcOffC = 6 * vDim + 6 * aDim;
                ReadOnlySpan<float> vTblC, vCaTblC;
                float[]? cachedModC = ws.ResidentModTables != null && (uint)blockIndex < (uint)ws.ResidentModTables.Length
                    ? ws.ResidentModTables[blockIndex]
                    : null;
                if (cachedModC != null)
                {
                    vTblC = cachedModC.AsSpan(vOffC, 6 * vDim);
                    vCaTblC = cachedModC.AsSpan(vcOffC, 5 * vDim);
                }
                else
                {
                    ReadOnlySpan<byte> slabC = GetPackedBlockSpan(blockIndex);
                    vTblC = SliceF32(slabC, BlockLayout.VScaleShift);
                    vCaTblC = SliceF32(slabC, BlockLayout.VA2VScaleShift);
                }
                AddVectorsSimd(vTblC, vTembClean!, cleanModHost!.AsSpan(0, 6 * vDim));
                AddVectorsSimd(vCaTblC.Slice(0, 4 * vDim), vCaSsClean!.AsSpan(0, 4 * vDim), cleanModHost.AsSpan(6 * vDim, 4 * vDim));
                AddVectorsSimd(vCaTblC.Slice(4 * vDim, vDim), vCaGateClean!.AsSpan(0, vDim), cleanModHost.AsSpan(10 * vDim, vDim));
                fixed (float* pC = cleanModHost)
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(ws.DModCleanPacked, (IntPtr)pC, (nuint)ws.CleanModTotalBytes, stream), "HtoD(modCleanPacked)");
            }

            if (useGraphs && !ws.GraphsDisabled)
            {
                bool isResident = blockIndex < residentCount;
                IntPtr cachedGraph;
                int streamSlot = -1;
                if (isResident)
                {
                    cachedGraph = ws.ResidentBlockGraphs[blockIndex];
                }
                else
                {
                    streamSlot = dSlab == ws.GraphSlot0 ? 0 : (dSlab == ws.GraphSlot1 ? 1 : -1);
                    cachedGraph = streamSlot >= 0 ? ws.StreamSlotGraphs[streamSlot] : IntPtr.Zero;
                }

                if (isResident || streamSlot >= 0)
                {
                    if (cachedGraph != IntPtr.Zero)
                    {
                        gpu.Driver.Check(gpu.Driver.GraphLaunch(cachedGraph, stream), "GraphLaunch(ltx2Block)");
                        return;
                    }

                    // Prefer ThreadLocal (1) capture mode so concurrent GPU threads aren't blocked; fall back to Relaxed (2) / Global (0).
                    int capRes = gpu.Driver.StreamBeginCapture(stream, 1u);
                    if (capRes != 0) capRes = gpu.Driver.StreamBeginCapture(stream, 2u);
                    if (capRes != 0) capRes = gpu.Driver.StreamBeginCapture(stream, 0u);
                    if (capRes == 0)
                    {
                        try
                        {
                            EnqueueBlockKernels(blockIndex, dSlab, stream);
                        }
                        catch
                        {
                            gpu.Driver.StreamEndCapture(stream, out IntPtr dead);
                            if (dead != IntPtr.Zero) gpu.Driver.GraphDestroy(dead);
                            throw;
                        }

                        int endRes = gpu.Driver.StreamEndCapture(stream, out IntPtr graph);
                        if (endRes == 0 && graph != IntPtr.Zero)
                        {
                            int instRes = gpu.Driver.GraphInstantiateWithFlags(out IntPtr exec, graph, 0);
                            gpu.Driver.GraphDestroy(graph);
                            if (instRes == 0 && exec != IntPtr.Zero)
                            {
                                if (isResident) ws.ResidentBlockGraphs[blockIndex] = exec;
                                else ws.StreamSlotGraphs[streamSlot] = exec;
                                gpu.Driver.Check(gpu.Driver.GraphLaunch(exec, stream), "GraphLaunch(ltx2Block)");
                                return;
                            }
                        }
                    }

                    // Graceful fallback if driver rejects graph capture
                    ws.GraphsDisabled = true;
                    ws.DestroyGraphs();
                }
            }

            EnqueueBlockKernels(blockIndex, dSlab, stream);
        };

        if (_fbEnabled && !hasCond && !condAudioClean && !skipA2vCrossAttn && Config.NumLayers >= 2)
        {
            PrepareFirstBlockCacheForStep(vTokens, aFrames, vTxt, numVTxt, aTxt, numATxt);
            nuint vBytes = (nuint)(vTokens * vDim * sizeof(float));
            nuint aBytes = (nuint)(aFrames * aDim * sizeof(float));
            EnsureLen(ref _fbScratchVB0, vTokens * vDim);
            EnsureLen(ref _fbScratchAB0, aFrames * aDim);

            // Run Block 0 only, evaluate Dual-Stream First-Block L1 drift against cached reference step.
            if (_slabCache != null)
                streamer.StreamBlockRange(0, 1, b => _slabCache.GetBlockPointer(b), execBlock);
            else
                streamer.StreamBlockRange(0, 1, _blockSlabs!, execBlock);

            fixed (float* pVB0 = _fbScratchVB0!) fixed (float* pAB0 = _fbScratchAB0!)
            {
                gpu.CopyToHost((IntPtr)pVB0, ws.DVX, vBytes);
                gpu.CopyToHost((IntPtr)pAB0, ws.DAX, aBytes);
            }

            if (TryEvaluateFirstBlockCache(vX.AsSpan(0, vTokens * vDim), _fbScratchVB0!, aX.AsSpan(0, aFrames * aDim), _fbScratchAB0!))
            {
                _fbScratchVB0!.AsSpan(0, vTokens * vDim).CopyTo(vX);
                _fbScratchAB0!.AsSpan(0, aFrames * aDim).CopyTo(aX);
                ApplyCachedTailResidual(vX.AsSpan(0, vTokens * vDim), aX.AsSpan(0, aFrames * aDim));
                return;
            }

            // Cache miss or protected/refresh step: run blocks 1..N-1 and refresh cached tail residuals.
            if (_slabCache != null)
                streamer.StreamBlockRange(1, Config.NumLayers, b => _slabCache.GetBlockPointer(b), execBlock);
            else
                streamer.StreamBlockRange(1, Config.NumLayers, _blockSlabs!, execBlock);

            var vOut = new float[vTokens * vDim];
            var aOut = new float[aFrames * aDim];
            fixed (float* pVO = vOut) fixed (float* pAO = aOut)
            {
                gpu.CopyToHost((IntPtr)pVO, ws.DVX, vBytes);
                gpu.CopyToHost((IntPtr)pAO, ws.DAX, aBytes);
            }

            UpdateFirstBlockCache(vX.AsSpan(0, vTokens * vDim), _fbScratchVB0!, vOut, aX.AsSpan(0, aFrames * aDim), _fbScratchAB0!, aOut);
            vOut.AsSpan().CopyTo(vX);
            aOut.AsSpan().CopyTo(aX);
            return;
        }

        if (_slabCache != null)
        {
            // Resident blocks run directly from VRAM; only non-resident tail streams from mmap GLTX2SLB.
            streamer.StreamBlocks(Config.NumLayers, b => _slabCache.GetBlockPointer(b), execBlock);
        }
        else
        {
            streamer.StreamBlocks(_blockSlabs!, execBlock);
        }

        fixed (float* pVX = vX) fixed (float* pAX = aX)
        {
            gpu.CopyToHost((IntPtr)pVX, ws.DVX, (nuint)(vTokens * vDim * sizeof(float)));
            gpu.CopyToHost((IntPtr)pAX, ws.DAX, (nuint)(aFrames * aDim * sizeof(float)));
        }
    }

    private void LaunchRmsNormRopeSplit(
        MediaGpuRuntime gpu, IntPtr stream,
        IntPtr dQk, IntPtr dWeight, IntPtr dCos, IntPtr dSin,
        float[]? hostFallbackBuf, float[] cosHost, float[] sinHost,
        int tokens, int heads, int headDim, float eps)
    {
        if (_fnRmsNormRopeSplit != IntPtr.Zero)
        {
            int t = tokens, h = heads, hd = headDim;
            float e = eps;
            void** a = stackalloc void*[8];
            a[0] = &dQk; a[1] = &dWeight; a[2] = &dCos; a[3] = &dSin;
            a[4] = &t; a[5] = &h; a[6] = &hd; a[7] = &e;
            gpu.LaunchKernel(_fnRmsNormRopeSplit, (uint)tokens, 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "rmsnorm_rope_split_headband_f32");
            return;
        }
        LaunchRmsNorm(gpu, stream, dQk, dWeight, dQk, heads * headDim, tokens, eps);
        DispatchSplitRoPE(gpu, stream, dQk, dCos, dSin, hostFallbackBuf, cosHost, sinHost, tokens, heads, headDim);
    }

    private void DispatchSplitRoPE(
        MediaGpuRuntime gpu, IntPtr stream,
        IntPtr dQk, IntPtr dCos, IntPtr dSin,
        float[]? hostFallbackBuf, float[] cosHost, float[] sinHost,
        int tokens, int heads, int headDim)
    {
        if (_fnRopeSplit != IntPtr.Zero)
        {
            int t = tokens, h = heads, hd = headDim;
            uint blockDim = (uint)Math.Min(64, Math.Max(1, headDim / 2));
            void** a = stackalloc void*[6];
            a[0] = &dQk; a[1] = &dCos; a[2] = &dSin; a[3] = &t; a[4] = &h; a[5] = &hd;
            gpu.LaunchKernel(_fnRopeSplit, (uint)tokens, (uint)heads, 1, blockDim, 1, 1, 0, stream, (IntPtr)a, "rope_split_headband_in_vram");
            return;
        }

        // Legacy fallback if running against an older CUBIN lacking rope_split_headband_in_vram
        int count = tokens * heads * headDim;
        nuint bytes = (nuint)(count * sizeof(float));
        gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "Sync(before split RoPE fallback)");
        fixed (float* p = hostFallbackBuf!)
        {
            gpu.CopyToHost((IntPtr)p, dQk, bytes);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(hostFallbackBuf.AsSpan(0, count), cosHost, sinHost, tokens, heads, headDim);
            gpu.CopyToDevice(dQk, (IntPtr)p, bytes);
        }
    }

    private bool TryLaunchAdaLnQ8_1(MediaGpuRuntime gpu, IntPtr stream, IntPtr dSrc, IntPtr dQ8Q, IntPtr dQ8DS, IntPtr dShift, IntPtr dScale, int tokens, int dim, bool allow)
    {
        if (!allow || _fnAdaLnQ8_1 == IntPtr.Zero || dQ8Q == IntPtr.Zero || dQ8DS == IntPtr.Zero || (dim & 31) != 0)
            return false;
        int t = tokens, d = dim;
        void** a = stackalloc void*[7];
        a[0] = &dSrc; a[1] = &dQ8Q; a[2] = &dQ8DS; a[3] = &dShift; a[4] = &dScale; a[5] = &t; a[6] = &d;
        gpu.LaunchKernel(_fnAdaLnQ8_1, (uint)tokens, 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "flux_adaln_q8_1_f32");
        return true;
    }

    private bool TryLaunchGeluQ8_1(MediaGpuRuntime gpu, IntPtr stream, IntPtr dSrc, IntPtr dQ8Q, IntPtr dQ8DS, int tokens, int dim, bool allow)
    {
        if (!allow || _fnGeluQ8_1 == IntPtr.Zero || dQ8Q == IntPtr.Zero || dQ8DS == IntPtr.Zero || (dim & 31) != 0)
            return false;
        int t = tokens, d = dim;
        void** a = stackalloc void*[5];
        a[0] = &dSrc; a[1] = &dQ8Q; a[2] = &dQ8DS; a[3] = &t; a[4] = &d;
        gpu.LaunchKernel(_fnGeluQ8_1, (uint)(((dim >> 5) + 31) / 32), (uint)tokens, 1, 256, 1, 1, 0, stream, (IntPtr)a, "flux_gelu_q8_1_f32");
        return true;
    }

    private bool TryLaunchRmsNormQ8_1(MediaGpuRuntime gpu, IntPtr stream, IntPtr dSrc, IntPtr dWeight, IntPtr dQ8Q, IntPtr dQ8DS, int tokens, int dim, float eps, bool allow)
    {
        if (!allow || _fnRmsNormQ8_1 == IntPtr.Zero || dQ8Q == IntPtr.Zero || dQ8DS == IntPtr.Zero || (dim & 31) != 0)
            return false;
        int t = tokens, d = dim; float e = eps;
        void** a = stackalloc void*[7];
        a[0] = &dSrc; a[1] = &dWeight; a[2] = &dQ8Q; a[3] = &dQ8DS; a[4] = &t; a[5] = &d; a[6] = &e;
        gpu.LaunchKernel(_fnRmsNormQ8_1, (uint)tokens, 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "rms_norm_q8_1_batch");
        return true;
    }

    private static void AddVectorsSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst)
    {
        int len = dst.Length;
        int vw = System.Numerics.Vector<float>.Count;
        int simdEnd = len - (len % vw);
        int i = 0;
        for (; i < simdEnd; i += vw)
        {
            var v = System.Numerics.Vector.LoadUnsafe(ref MemoryMarshal.GetReference(a), (nuint)i)
                  + System.Numerics.Vector.LoadUnsafe(ref MemoryMarshal.GetReference(b), (nuint)i);
            v.CopyTo(dst.Slice(i, vw));
        }
        for (; i < len; i++) dst[i] = a[i] + b[i];
    }

    private void LaunchAdaLn(MediaGpuRuntime gpu, IntPtr stream, IntPtr dSrc, IntPtr dDst, IntPtr dShift, IntPtr dScale, int tokens, int dim)
    {
        int t = tokens, d = dim;
        uint bDim = dim >= 1024 ? 256u : 128u;
        void** a = stackalloc void*[6];
        a[0] = &dSrc; a[1] = &dDst; a[2] = &dShift; a[3] = &dScale; a[4] = &t; a[5] = &d;
        gpu.LaunchKernel(_fnAdaLn, (uint)tokens, 1, 1, bDim, 1, 1, 0, stream, (IntPtr)a, "flux_adaln_kernel");
    }

    private void LaunchRmsNorm(MediaGpuRuntime gpu, IntPtr stream, IntPtr dX, IntPtr dW, IntPtr dDst, int size, int tokens, float eps)
    {
        int s = size; float e = eps;
        void** a = stackalloc void*[5];
        a[0] = &dX; a[1] = &dW; a[2] = &dDst; a[3] = &s; a[4] = &e;
        gpu.LaunchKernel(_fnRmsNorm, (uint)tokens, 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "rms_norm_batch");
    }

    private void LaunchAttnBi(MediaGpuRuntime gpu, IntPtr stream, GpuWorkspace ws, IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int heads, int headDim, int tokens, float scale, bool allowSage)
    {
        if (allowSage &&
            IsSageAttention2Available &&
            ws.DSageQPacked != IntPtr.Zero &&
            tokens <= ws.SageCapTokens &&
            heads == ws.SageHeads &&
            headDim == ws.SageHeadDim)
        {
            IntPtr dQPacked = ws.DSageQPacked, dQScales = ws.DSageQScales;
            IntPtr dKPacked = ws.DSageKPacked, dKScales = ws.DSageKScales;
            IntPtr dVCentered = ws.DSageVCentered, dMuK = ws.DSageMuK, dMuV = ws.DSageMuV;
            int seqQ = tokens, seqK = tokens, nHQ = heads, nHKV = heads, hd = headDim, causal = 0, qOff = 0;
            float sc = scale;

            uint meanThreads = (uint)Math.Clamp(headDim, 32, 256);
            void** mArgs = stackalloc void*[8];
            mArgs[0] = &dK; mArgs[1] = &dV; mArgs[2] = &dMuK; mArgs[3] = &dMuV;
            mArgs[4] = &dVCentered; mArgs[5] = &seqK; mArgs[6] = &nHKV; mArgs[7] = &hd;
            gpu.LaunchKernel(_fnSageSmoothKvMeans, (uint)nHKV, 1, 1, meanThreads, 1, 1, 0, stream, (IntPtr)mArgs, "sage_attn2_smooth_kv_means_kernel");

            void** qArgs = stackalloc void*[6];
            qArgs[0] = &dQ; qArgs[1] = &dQPacked; qArgs[2] = &dQScales; qArgs[3] = &seqQ; qArgs[4] = &nHQ; qArgs[5] = &hd;
            gpu.LaunchKernel(_fnSageQuantQ, (uint)seqQ, (uint)nHQ, 1, 32u, 1, 1, 0, stream, (IntPtr)qArgs, "sage_attn2_quant_q_int8_kernel");

            void** kArgs = stackalloc void*[7];
            kArgs[0] = &dK; kArgs[1] = &dMuK; kArgs[2] = &dKPacked; kArgs[3] = &dKScales; kArgs[4] = &seqK; kArgs[5] = &nHKV; kArgs[6] = &hd;
            gpu.LaunchKernel(_fnSageSmoothQuantK, (uint)seqK, (uint)nHKV, 1, 32u, 1, 1, 0, stream, (IntPtr)kArgs, "sage_attn2_smooth_quant_k_int8_kernel");

            void** sArgs = stackalloc void*[15];
            sArgs[0] = &dQPacked; sArgs[1] = &dQScales; sArgs[2] = &dKPacked; sArgs[3] = &dKScales;
            sArgs[4] = &dVCentered; sArgs[5] = &dMuV; sArgs[6] = &dOut;
            sArgs[7] = &seqQ; sArgs[8] = &seqK; sArgs[9] = &nHQ; sArgs[10] = &nHKV; sArgs[11] = &hd;
            sArgs[12] = &causal; sArgs[13] = &qOff; sArgs[14] = &sc;
            gpu.LaunchKernel(_fnSagePrefillDp4a, (uint)seqQ, (uint)nHQ, 1, 128u, 1, 1, 0, stream, (IntPtr)sArgs, "sage_attn2_prefill_int8_dp4a_kernel");
            return;
        }

        int h = heads, hdF = headDim, t = tokens; float scF = scale;
        void** a = stackalloc void*[8];
        a[0] = &dQ; a[1] = &dK; a[2] = &dV; a[3] = &dOut; a[4] = &h; a[5] = &hdF; a[6] = &t; a[7] = &scF;
        if (_fnAttnBiFlash != IntPtr.Zero && headDim <= 128)
        {
            gpu.LaunchKernel(_fnAttnBiFlash, (uint)heads, (uint)((tokens + 31) / 32), 1, 128, 1, 1, 0, stream, (IntPtr)a, "attention_bidirectional_flash_batch");
            return;
        }
        gpu.LaunchKernel(_fnAttnBidirectional, (uint)heads, (uint)tokens, 1, 128, 1, 1, 0, stream, (IntPtr)a, "attention_bidirectional_batch");
    }

    private void LaunchAttnCross(MediaGpuRuntime gpu, IntPtr stream, IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int heads, int headDim, int qTokens, int kvTokens, float scale)
    {
        int h = heads, hd = headDim, qt = qTokens, kt = kvTokens; float sc = scale;
        void** a = stackalloc void*[9];
        a[0] = &dQ; a[1] = &dK; a[2] = &dV; a[3] = &dOut; a[4] = &h; a[5] = &hd; a[6] = &qt; a[7] = &kt; a[8] = &sc;
        if (_fnAttnCrossFlash != IntPtr.Zero && headDim <= 128)
        {
            gpu.LaunchKernel(_fnAttnCrossFlash, (uint)heads, (uint)((qTokens + 31) / 32), 1, 128, 1, 1, 0, stream, (IntPtr)a, "attention_cross_flash_batch");
            return;
        }
        gpu.LaunchKernel(_fnAttnCross, (uint)heads, (uint)qTokens, 1, 128, 1, 1, 0, stream, (IntPtr)a, "attention_cross_batch");
    }

    private void LaunchGelu(MediaGpuRuntime gpu, IntPtr stream, IntPtr dX, int count)
    {
        int c = count;
        void** a = stackalloc void*[2];
        a[0] = &dX; a[1] = &c;
        gpu.LaunchKernel(_fnGelu, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "flux_gelu_kernel");
    }

    private void LaunchResidualGated(MediaGpuRuntime gpu, IntPtr stream, IntPtr dTarget, IntPtr dUpdate, IntPtr dGate, int total, int dim)
    {
        int tot = total, d = dim;
        void** a = stackalloc void*[5];
        a[0] = &dTarget; a[1] = &dUpdate; a[2] = &dGate; a[3] = &tot; a[4] = &d;
        gpu.LaunchKernel(_fnResidualGated, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "flux_residual_gated");
    }

    private void LaunchVecAdd(MediaGpuRuntime gpu, IntPtr stream, IntPtr dTarget, IntPtr dSrc, int count)
    {
        int c = count;
        void** a = stackalloc void*[3];
        a[0] = &dTarget; a[1] = &dSrc; a[2] = &c;
        gpu.LaunchKernel(_fnVecAdd, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "vec_add_kernel");
    }

    private void DisposeGpu()
    {
        _gpuWs?.Dispose(); _gpuWs = null;
        _streamer?.Dispose(); _streamer = null;
        _gpu?.Dispose(); _gpu = null;
    }
}
