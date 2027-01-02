namespace Glacier.Media.Video.Wan;

using System;
using System.Diagnostics;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;

public sealed unsafe partial class WanInfiniteTalkDiT
{
    private const int FfnTileTokens = 4096;

    private sealed class BlockSlotLayout
    {
        public int OffMod;
        public int OffSelfQ_W, OffSelfQ_B, OffSelfQ_LD, OffSelfQ_LU;
        public int OffSelfK_W, OffSelfK_B, OffSelfK_LD, OffSelfK_LU;
        public int OffSelfV_W, OffSelfV_B, OffSelfV_LD, OffSelfV_LU;
        public int OffSelfO_W, OffSelfO_B, OffSelfO_LD, OffSelfO_LU;
        public int OffSelfNormQ, OffSelfNormK;
        public int OffNorm3W, OffNorm3B;
        public int OffCrossQ_W, OffCrossQ_B, OffCrossQ_LD, OffCrossQ_LU;
        public int OffCrossK_W, OffCrossK_B, OffCrossK_LD, OffCrossK_LU;
        public int OffCrossV_W, OffCrossV_B, OffCrossV_LD, OffCrossV_LU;
        public int OffCrossO_W, OffCrossO_B, OffCrossO_LD, OffCrossO_LU;
        public int OffCrossKImg_W, OffCrossKImg_B, OffCrossKImg_LD, OffCrossKImg_LU;
        public int OffCrossVImg_W, OffCrossVImg_B, OffCrossVImg_LD, OffCrossVImg_LU;
        public int OffCrossNormQ, OffCrossNormK, OffCrossNormKImg;
        public int OffNormXW, OffNormXB;
        public int OffAudioQ_W, OffAudioQ_B;
        public int OffAudioK_W, OffAudioK_B;   // First half of AudioKv
        public int OffAudioV_W, OffAudioV_B;   // Second half of AudioKv
        public int OffAudioProj_W, OffAudioProj_B;
        public int OffFfn0_W, OffFfn0_B, OffFfn0_LD, OffFfn0_LU;
        public int OffFfn2_W, OffFfn2_B, OffFfn2_LD, OffFfn2_LU;
        public int TotalBytes;
    }

    private MediaGpuRuntime? _gpu;
    private bool _gpuReady;
    private bool _ropeUploaded;
    private bool _profileBlock0;

    private IntPtr _computeStream;
    private IntPtr _copyStream;
    private readonly IntPtr[] _slotReadyEv = new IntPtr[2];
    private readonly IntPtr[] _slotDoneEv = new IntPtr[2];
    private readonly IntPtr[] _hostFreeEv = new IntPtr[2];
    private readonly IntPtr[] _dSlot = new IntPtr[2];
    private readonly IntPtr[] _hStage = new IntPtr[2];
    private BlockSlotLayout _slotLayout = null!;
    private bool _hasPinnedStaging;

    // Pre-resolved GPU kernel handles
    private IntPtr _fnAttnBiFlashF16;
    private IntPtr _fnAttnBi;
    private IntPtr _fnAttnCrossFlashF16;
    private IntPtr _fnAttnCross;
    private IntPtr _fnRefAttnMapF16;
    private IntPtr _fnLRoPEPosFromMap;
    private IntPtr _fnRoPE1D;
    private IntPtr _fnRoPE3D;
    private IntPtr _fnZeroF32;
    private IntPtr _fnAdaLn;
    private IntPtr _fnLayerNormAffine;
    private IntPtr _fnRmsNorm;
    private IntPtr _fnGelu;
    private IntPtr _fnResidualGated;
    private IntPtr _fnVecAdd;

    // Ultra-lean VRAM activations: ONLY 3 [totalTokens, Dim] FP32 buffers + 4k-tiled FFN!
    // Drops 832x480 81f footprint from ~9.0 GB -> ~4.4 GB (fits RTX 4060 8GB with >2 GB free!).
    private IntPtr _dX, _dY, _dTmp, _dFfn, _dX16, _dKv16;
    private IntPtr _dTxt, _dImg, _dKTxt, _dVTxt, _dKImg, _dVImg;
    private IntPtr _dAudio, _dAudioK, _dAudioV, _dAudio16, _dAudioK16, _dAudioV16, _dAudioPos;
    private IntPtr _dRefMasks, _dMaskInvSums, _dRefAttnMap, _dVisualPos;
    private IntPtr _dRopeCos, _dRopeSin;
    private IntPtr _dLoraMid, _dLoraMid16;
    private IntPtr _dQ8Q, _dQ8DS;

    private nuint _capTokBytes, _capFfnBytes, _capX16Bytes, _capKv16Bytes;
    private nuint _capTxtBytes, _capImgBytes, _capAudioTokBytes, _capAudioPosBytes;
    private nuint _capRefMaskBytes, _capRefMapBytes, _capRopeBytes;
    private nuint _capLoraMidBytes, _capQ8QBytes, _capQ8DSBytes;

    private void InitializeGpu(MediaDevicePreference pref)
    {
        if (pref is MediaDevicePreference.Cpu or MediaDevicePreference.Metal) return;
        if (HeadDim != 128)
        {
            GlacierDiagnostics.LogWarning($"[InfiniteTalk] HeadDim={HeadDim} != 128; rope_3d_in_vram requires HeadDim=128, falling back to CPU.");
            return;
        }
        MediaGpuRuntime? gpu = MediaGpuRuntime.TryAcquire(pref);
        if (gpu == null) return;

        try
        {
            _fnAttnBiFlashF16 = gpu.TryGetFunction("attention_bidirectional_flash_f16_batch");
            _fnAttnBi = gpu.TryGetFunction("attention_bidirectional_batch");
            _fnAttnCrossFlashF16 = gpu.TryGetFunction("attention_cross_flash_f16_batch");
            _fnAttnCross = gpu.TryGetFunction("attention_cross_batch");
            _fnRefAttnMapF16 = gpu.TryGetFunction("infinitetalk_ref_attn_map_f16");
            _fnLRoPEPosFromMap = gpu.TryGetFunction("infinitetalk_lrope_pos_from_map");
            _fnRoPE1D = gpu.TryGetFunction("rope_1d_positions_f32");
            _fnRoPE3D = gpu.TryGetFunction("rope_3d_in_vram");
            _fnZeroF32 = gpu.TryGetFunction("zero_f32_buf");
            _fnAdaLn = gpu.TryGetFunction("flux_adaln_kernel");
            _fnLayerNormAffine = gpu.TryGetFunction("layer_norm_affine_kernel");
            _fnRmsNorm = gpu.TryGetFunction("rms_norm_batch");
            _fnGelu = gpu.TryGetFunction("flux_gelu_kernel");
            _fnResidualGated = gpu.TryGetFunction("flux_residual_gated");
            _fnVecAdd = gpu.TryGetFunction("vec_add_kernel");

            if (_fnAttnBi == IntPtr.Zero || _fnAttnCross == IntPtr.Zero ||
                _fnAttnCrossFlashF16 == IntPtr.Zero || _fnRefAttnMapF16 == IntPtr.Zero ||
                _fnLRoPEPosFromMap == IntPtr.Zero || _fnRoPE1D == IntPtr.Zero ||
                _fnRoPE3D == IntPtr.Zero || _fnAdaLn == IntPtr.Zero ||
                _fnLayerNormAffine == IntPtr.Zero || _fnRmsNorm == IntPtr.Zero ||
                _fnGelu == IntPtr.Zero || _fnResidualGated == IntPtr.Zero || _fnVecAdd == IntPtr.Zero)
            {
                GlacierDiagnostics.LogWarning($"[InfiniteTalk] Required GPU kernel missing in {gpu.ActiveBackend} module ({gpu.ArchString}); falling back to CPU.");
                gpu.Dispose();
                return;
            }

            _profileBlock0 = string.Equals(Environment.GetEnvironmentVariable("GLACIER_PROFILE_BLOCK"), "1", StringComparison.Ordinal);

            _gpu = gpu;
            _slotLayout = BuildSlotLayout(_blocks[0]);
            BlockSlotVramBytes = (ulong)_slotLayout.TotalBytes;

            _computeStream = _gpu.CreateStream();
            _copyStream = _gpu.CreateStream();
            for (int i = 0; i < 2; i++)
            {
                _slotReadyEv[i] = _gpu.CreateEvent();
                _slotDoneEv[i] = _gpu.CreateEvent();
                _hostFreeEv[i] = _gpu.CreateEvent();
                _dSlot[i] = _gpu.AllocateDevice((nuint)_slotLayout.TotalBytes);
            }

            _hStage[0] = _gpu.AllocHostPinned((nuint)_slotLayout.TotalBytes);
            _hStage[1] = _gpu.AllocHostPinned((nuint)_slotLayout.TotalBytes);
            _hasPinnedStaging = _hStage[0] != IntPtr.Zero && _hStage[1] != IntPtr.Zero;
            if (!_hasPinnedStaging)
            {
                if (_hStage[0] != IntPtr.Zero) { _gpu.FreeHostPinned(_hStage[0]); _hStage[0] = IntPtr.Zero; }
                if (_hStage[1] != IntPtr.Zero) { _gpu.FreeHostPinned(_hStage[1]); _hStage[1] = IntPtr.Zero; }
            }

            _gpuReady = true;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[InfiniteTalk] GPU init failed, falling back to CPU: {ex.Message}");
            DisposeGpu();
        }
    }

    private void InvalidateGpuBlockUploadCache() { }

    private static int Align256(int v) => (v + 255) & ~255;

    private BlockSlotLayout BuildSlotLayout(BlockDesc blk)
    {
        int cur = 0;
        int Alloc(int bytes)
        {
            int off = cur;
            cur = Align256(cur + bytes);
            return off;
        }

        int AllocLin(LinearDesc l, out int wOff, out int bOff, out int ldOff, out int luOff)
        {
            wOff = Alloc(l.Weight.ByteLength);
            bOff = Alloc(l.EffectiveBias.Length * sizeof(float));
            if (l.Lora != null)
            {
                ldOff = Alloc(l.Lora.DownF16.Length * sizeof(ushort));
                luOff = Alloc(l.Lora.UpF16.Length * sizeof(ushort));
            }
            else
            {
                ldOff = -1;
                luOff = -1;
            }
            return cur;
        }

        var layout = new BlockSlotLayout();
        layout.OffMod = Alloc(6 * Dim * sizeof(float));
        AllocLin(blk.SelfQ, out layout.OffSelfQ_W, out layout.OffSelfQ_B, out layout.OffSelfQ_LD, out layout.OffSelfQ_LU);
        AllocLin(blk.SelfK, out layout.OffSelfK_W, out layout.OffSelfK_B, out layout.OffSelfK_LD, out layout.OffSelfK_LU);
        AllocLin(blk.SelfV, out layout.OffSelfV_W, out layout.OffSelfV_B, out layout.OffSelfV_LD, out layout.OffSelfV_LU);
        AllocLin(blk.SelfO, out layout.OffSelfO_W, out layout.OffSelfO_B, out layout.OffSelfO_LD, out layout.OffSelfO_LU);
        layout.OffSelfNormQ = Alloc(Dim * sizeof(float));
        layout.OffSelfNormK = Alloc(Dim * sizeof(float));
        layout.OffNorm3W = Alloc(Dim * sizeof(float));
        layout.OffNorm3B = Alloc(Dim * sizeof(float));
        AllocLin(blk.CrossQ, out layout.OffCrossQ_W, out layout.OffCrossQ_B, out layout.OffCrossQ_LD, out layout.OffCrossQ_LU);
        AllocLin(blk.CrossK, out layout.OffCrossK_W, out layout.OffCrossK_B, out layout.OffCrossK_LD, out layout.OffCrossK_LU);
        AllocLin(blk.CrossV, out layout.OffCrossV_W, out layout.OffCrossV_B, out layout.OffCrossV_LD, out layout.OffCrossV_LU);
        AllocLin(blk.CrossO, out layout.OffCrossO_W, out layout.OffCrossO_B, out layout.OffCrossO_LD, out layout.OffCrossO_LU);
        AllocLin(blk.CrossKImg, out layout.OffCrossKImg_W, out layout.OffCrossKImg_B, out layout.OffCrossKImg_LD, out layout.OffCrossKImg_LU);
        AllocLin(blk.CrossVImg, out layout.OffCrossVImg_W, out layout.OffCrossVImg_B, out layout.OffCrossVImg_LD, out layout.OffCrossVImg_LU);
        layout.OffCrossNormQ = Alloc(Dim * sizeof(float));
        layout.OffCrossNormK = Alloc(Dim * sizeof(float));
        layout.OffCrossNormKImg = Alloc(Dim * sizeof(float));
        layout.OffNormXW = Alloc(Dim * sizeof(float));
        layout.OffNormXB = Alloc(Dim * sizeof(float));
        layout.OffAudioQ_W = Alloc(blk.AudioQ.Weight.ByteLength);
        layout.OffAudioQ_B = Alloc(blk.AudioQ.EffectiveBias.Length * sizeof(float));
        int halfKvBytes = blk.AudioKv.Weight.ByteLength / 2;
        layout.OffAudioK_W = Alloc(halfKvBytes);
        layout.OffAudioK_B = Alloc(Dim * sizeof(float));
        layout.OffAudioV_W = Alloc(halfKvBytes);
        layout.OffAudioV_B = Alloc(Dim * sizeof(float));
        layout.OffAudioProj_W = Alloc(blk.AudioProj.Weight.ByteLength);
        layout.OffAudioProj_B = Alloc(blk.AudioProj.EffectiveBias.Length * sizeof(float));
        AllocLin(blk.Ffn0, out layout.OffFfn0_W, out layout.OffFfn0_B, out layout.OffFfn0_LD, out layout.OffFfn0_LU);
        AllocLin(blk.Ffn2, out layout.OffFfn2_W, out layout.OffFfn2_B, out layout.OffFfn2_LD, out layout.OffFfn2_LU);
        layout.TotalBytes = cur;
        return layout;
    }

    private void StageAndEnqueueBlockUpload(int blockIdx, int slot, float[] timeE0)
    {
        var blk = _blocks[blockIdx];
        var L = _slotLayout;
        IntPtr dBase = _dSlot[slot];

        if (_hasPinnedStaging)
        {
            byte* hBase = (byte*)_hStage[slot];
            float* pMod = (float*)(hBase + L.OffMod);
            int modLen = 6 * Dim;
            for (int i = 0; i < modLen; i++) pMod[i] = blk.Modulation[i] + timeE0[i];

            void PackLin(LinearDesc lin, int wOff, int bOff, int ldOff, int luOff)
            {
                Buffer.MemoryCopy(lin.Weight.DataPtr(), hBase + wOff, lin.Weight.ByteLength, lin.Weight.ByteLength);
                fixed (float* pb = lin.EffectiveBias)
                    Buffer.MemoryCopy(pb, hBase + bOff, lin.EffectiveBias.Length * sizeof(float), lin.EffectiveBias.Length * sizeof(float));
                if (lin.Lora != null && ldOff >= 0)
                {
                    int dBytes = lin.Lora.DownF16.Length * sizeof(ushort);
                    fixed (ushort* pd = lin.Lora.DownF16) Buffer.MemoryCopy(pd, hBase + ldOff, dBytes, dBytes);
                    int uLen = lin.Lora.UpF16.Length;
                    if (MathF.Abs(_loraScale - 1.0f) < 1e-6f)
                    {
                        fixed (ushort* pu = lin.Lora.UpF16) Buffer.MemoryCopy(pu, hBase + luOff, uLen * sizeof(ushort), uLen * sizeof(ushort));
                    }
                    else
                    {
                        ushort* dst = (ushort*)(hBase + luOff);
                        ushort[] up = lin.Lora.UpF16;
                        for (int i = 0; i < uLen; i++)
                        {
                            float v = (float)BitConverter.UInt16BitsToHalf(up[i]) * _loraScale;
                            dst[i] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(v, -65504f, 65504f));
                        }
                    }
                }
            }

            void PackF32(float[] arr, int off)
            {
                fixed (float* p = arr) Buffer.MemoryCopy(p, hBase + off, arr.Length * sizeof(float), arr.Length * sizeof(float));
            }

            PackLin(blk.SelfQ, L.OffSelfQ_W, L.OffSelfQ_B, L.OffSelfQ_LD, L.OffSelfQ_LU);
            PackLin(blk.SelfK, L.OffSelfK_W, L.OffSelfK_B, L.OffSelfK_LD, L.OffSelfK_LU);
            PackLin(blk.SelfV, L.OffSelfV_W, L.OffSelfV_B, L.OffSelfV_LD, L.OffSelfV_LU);
            PackLin(blk.SelfO, L.OffSelfO_W, L.OffSelfO_B, L.OffSelfO_LD, L.OffSelfO_LU);
            PackF32(blk.SelfNormQ.EffectiveW, L.OffSelfNormQ);
            PackF32(blk.SelfNormK.EffectiveW, L.OffSelfNormK);
            PackF32(blk.Norm3.EffectiveW, L.OffNorm3W);
            PackF32(blk.Norm3.EffectiveB!, L.OffNorm3B);
            PackLin(blk.CrossQ, L.OffCrossQ_W, L.OffCrossQ_B, L.OffCrossQ_LD, L.OffCrossQ_LU);
            PackLin(blk.CrossK, L.OffCrossK_W, L.OffCrossK_B, L.OffCrossK_LD, L.OffCrossK_LU);
            PackLin(blk.CrossV, L.OffCrossV_W, L.OffCrossV_B, L.OffCrossV_LD, L.OffCrossV_LU);
            PackLin(blk.CrossO, L.OffCrossO_W, L.OffCrossO_B, L.OffCrossO_LD, L.OffCrossO_LU);
            PackLin(blk.CrossKImg, L.OffCrossKImg_W, L.OffCrossKImg_B, L.OffCrossKImg_LD, L.OffCrossKImg_LU);
            PackLin(blk.CrossVImg, L.OffCrossVImg_W, L.OffCrossVImg_B, L.OffCrossVImg_LD, L.OffCrossVImg_LU);
            PackF32(blk.CrossNormQ.EffectiveW, L.OffCrossNormQ);
            PackF32(blk.CrossNormK.EffectiveW, L.OffCrossNormK);
            PackF32(blk.CrossNormKImg.EffectiveW, L.OffCrossNormKImg);
            PackF32(blk.NormX.EffectiveW, L.OffNormXW);
            PackF32(blk.NormX.EffectiveB!, L.OffNormXB);
            PackLin(blk.AudioQ, L.OffAudioQ_W, L.OffAudioQ_B, -1, -1);
            int halfKvBytes = blk.AudioKv.Weight.ByteLength / 2;
            byte* kvPtr = blk.AudioKv.Weight.DataPtr();
            Buffer.MemoryCopy(kvPtr, hBase + L.OffAudioK_W, halfKvBytes, halfKvBytes);
            Buffer.MemoryCopy(kvPtr + halfKvBytes, hBase + L.OffAudioV_W, halfKvBytes, halfKvBytes);
            fixed (float* kb = blk.AudioKv.EffectiveBias)
            {
                Buffer.MemoryCopy(kb, hBase + L.OffAudioK_B, Dim * sizeof(float), Dim * sizeof(float));
                Buffer.MemoryCopy(kb + Dim, hBase + L.OffAudioV_B, Dim * sizeof(float), Dim * sizeof(float));
            }
            PackLin(blk.AudioProj, L.OffAudioProj_W, L.OffAudioProj_B, -1, -1);
            PackLin(blk.Ffn0, L.OffFfn0_W, L.OffFfn0_B, L.OffFfn0_LD, L.OffFfn0_LU);
            PackLin(blk.Ffn2, L.OffFfn2_W, L.OffFfn2_B, L.OffFfn2_LD, L.OffFfn2_LU);

            _gpu!.CopyToDeviceAsync(dBase, _hStage[slot], (nuint)L.TotalBytes, _copyStream);
            _gpu.RecordEvent(_hostFreeEv[slot], _copyStream);
        }
        else
        {
            var mod = new float[6 * Dim];
            for (int i = 0; i < mod.Length; i++) mod[i] = blk.Modulation[i] + timeE0[i];
            fixed (float* pm = mod) _gpu!.CopyToDevice(dBase + L.OffMod, (IntPtr)pm, (nuint)(mod.Length * sizeof(float)));

            void UploadLin(LinearDesc lin, int wOff, int bOff, int ldOff, int luOff)
            {
                _gpu.CopyToDevice(dBase + wOff, (IntPtr)lin.Weight.DataPtr(), (nuint)lin.Weight.ByteLength);
                fixed (float* pb = lin.EffectiveBias) _gpu.CopyToDevice(dBase + bOff, (IntPtr)pb, (nuint)(lin.EffectiveBias.Length * sizeof(float)));
                if (lin.Lora != null && ldOff >= 0)
                {
                    fixed (ushort* pd = lin.Lora.DownF16) _gpu.CopyToDevice(dBase + ldOff, (IntPtr)pd, (nuint)(lin.Lora.DownF16.Length * sizeof(ushort)));
                    var upScaled = new ushort[lin.Lora.UpF16.Length];
                    for (int i = 0; i < upScaled.Length; i++)
                    {
                        float v = (float)BitConverter.UInt16BitsToHalf(lin.Lora.UpF16[i]) * _loraScale;
                        upScaled[i] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(v, -65504f, 65504f));
                    }
                    fixed (ushort* pu = upScaled) _gpu.CopyToDevice(dBase + luOff, (IntPtr)pu, (nuint)(upScaled.Length * sizeof(ushort)));
                }
            }
            void UploadF32(float[] arr, int off) { fixed (float* p = arr) _gpu.CopyToDevice(dBase + off, (IntPtr)p, (nuint)(arr.Length * sizeof(float))); }

            UploadLin(blk.SelfQ, L.OffSelfQ_W, L.OffSelfQ_B, L.OffSelfQ_LD, L.OffSelfQ_LU);
            UploadLin(blk.SelfK, L.OffSelfK_W, L.OffSelfK_B, L.OffSelfK_LD, L.OffSelfK_LU);
            UploadLin(blk.SelfV, L.OffSelfV_W, L.OffSelfV_B, L.OffSelfV_LD, L.OffSelfV_LU);
            UploadLin(blk.SelfO, L.OffSelfO_W, L.OffSelfO_B, L.OffSelfO_LD, L.OffSelfO_LU);
            UploadF32(blk.SelfNormQ.EffectiveW, L.OffSelfNormQ);
            UploadF32(blk.SelfNormK.EffectiveW, L.OffSelfNormK);
            UploadF32(blk.Norm3.EffectiveW, L.OffNorm3W);
            UploadF32(blk.Norm3.EffectiveB!, L.OffNorm3B);
            UploadLin(blk.CrossQ, L.OffCrossQ_W, L.OffCrossQ_B, L.OffCrossQ_LD, L.OffCrossQ_LU);
            UploadLin(blk.CrossK, L.OffCrossK_W, L.OffCrossK_B, L.OffCrossK_LD, L.OffCrossK_LU);
            UploadLin(blk.CrossV, L.OffCrossV_W, L.OffCrossV_B, L.OffCrossV_LD, L.OffCrossV_LU);
            UploadLin(blk.CrossO, L.OffCrossO_W, L.OffCrossO_B, L.OffCrossO_LD, L.OffCrossO_LU);
            UploadLin(blk.CrossKImg, L.OffCrossKImg_W, L.OffCrossKImg_B, L.OffCrossKImg_LD, L.OffCrossKImg_LU);
            UploadLin(blk.CrossVImg, L.OffCrossVImg_W, L.OffCrossVImg_B, L.OffCrossVImg_LD, L.OffCrossVImg_LU);
            UploadF32(blk.CrossNormQ.EffectiveW, L.OffCrossNormQ);
            UploadF32(blk.CrossNormK.EffectiveW, L.OffCrossNormK);
            UploadF32(blk.CrossNormKImg.EffectiveW, L.OffCrossNormKImg);
            UploadF32(blk.NormX.EffectiveW, L.OffNormXW);
            UploadF32(blk.NormX.EffectiveB!, L.OffNormXB);
            UploadLin(blk.AudioQ, L.OffAudioQ_W, L.OffAudioQ_B, -1, -1);
            int halfKvBytes = blk.AudioKv.Weight.ByteLength / 2;
            byte* kvPtr = blk.AudioKv.Weight.DataPtr();
            _gpu.CopyToDevice(dBase + L.OffAudioK_W, (IntPtr)kvPtr, (nuint)halfKvBytes);
            _gpu.CopyToDevice(dBase + L.OffAudioV_W, (IntPtr)(kvPtr + halfKvBytes), (nuint)halfKvBytes);
            fixed (float* kb = blk.AudioKv.EffectiveBias)
            {
                _gpu.CopyToDevice(dBase + L.OffAudioK_B, (IntPtr)kb, (nuint)(Dim * sizeof(float)));
                _gpu.CopyToDevice(dBase + L.OffAudioV_B, (IntPtr)(kb + Dim), (nuint)(Dim * sizeof(float)));
            }
            UploadLin(blk.AudioProj, L.OffAudioProj_W, L.OffAudioProj_B, -1, -1);
            UploadLin(blk.Ffn0, L.OffFfn0_W, L.OffFfn0_B, L.OffFfn0_LD, L.OffFfn0_LU);
            UploadLin(blk.Ffn2, L.OffFfn2_W, L.OffFfn2_B, L.OffFfn2_LD, L.OffFfn2_LU);
        }

        _gpu.RecordEvent(_slotReadyEv[slot], _copyStream);
    }

    private void EnsureActivations(int totalTokens, int spatialTokens, int txtLen, int imgLen, int totalAudioTokens, int audioTokPerFrame)
    {
        // Only 3 full-sequence FP32 buffers: _dX, _dY, _dTmp (~2.0 GB @ 832x480 81f vs 4.7 GB before!)
        nuint tokBytes = checked((nuint)((long)totalTokens * Dim * sizeof(float)));
        if (_capTokBytes < tokBytes)
        {
            FreeDev(ref _dX); FreeDev(ref _dY); FreeDev(ref _dTmp);
            _dX = _gpu!.AllocateDevice(tokBytes);
            _dY = _gpu.AllocateDevice(tokBytes);
            _dTmp = _gpu.AllocateDevice(tokBytes);
            _capTokBytes = tokBytes;
        }

        // Tiled FFN buffer: capped at 4096 tokens (~226 MB max vs 1.81 GB before!)
        int ffnTile = Math.Min(totalTokens, FfnTileTokens);
        nuint ffnBytes = checked((nuint)((long)ffnTile * FfnDim * sizeof(float)));
        if (_capFfnBytes < ffnBytes)
        {
            FreeDev(ref _dFfn);
            _dFfn = _gpu!.AllocateDevice(ffnBytes);
            _capFfnBytes = ffnBytes;
        }

        // 3x token-half region for Q16/K16/V16 during FA2 self-attn (~1.0 GB @ 832x480 81f)
        nuint x16Bytes = checked((nuint)Math.Max((long)totalTokens * Dim * 3L, (long)ffnTile * FfnDim) * sizeof(ushort));
        if (_capX16Bytes < x16Bytes)
        {
            FreeDev(ref _dX16);
            _dX16 = _gpu!.AllocateDevice(x16Bytes);
            _capX16Bytes = x16Bytes;
        }

        int maxKvTok = Math.Max(txtLen, Math.Max(imgLen, totalAudioTokens));
        nuint kv16Bytes = checked((nuint)((long)maxKvTok * Dim * sizeof(ushort)));
        if (_capKv16Bytes < kv16Bytes)
        {
            FreeDev(ref _dKv16);
            _dKv16 = _gpu!.AllocateDevice(kv16Bytes);
            _capKv16Bytes = kv16Bytes;
        }

        nuint txtBytes = checked((nuint)((long)txtLen * Dim * sizeof(float)));
        if (_capTxtBytes < txtBytes)
        {
            FreeDev(ref _dTxt); FreeDev(ref _dKTxt); FreeDev(ref _dVTxt);
            _dTxt = _gpu!.AllocateDevice(txtBytes);
            _dKTxt = _gpu.AllocateDevice(txtBytes);
            _dVTxt = _gpu.AllocateDevice(txtBytes);
            _capTxtBytes = txtBytes;
        }

        nuint imgBytes = checked((nuint)((long)imgLen * Dim * sizeof(float)));
        if (_capImgBytes < imgBytes)
        {
            FreeDev(ref _dImg); FreeDev(ref _dKImg); FreeDev(ref _dVImg);
            _dImg = _gpu!.AllocateDevice(imgBytes);
            _dKImg = _gpu.AllocateDevice(imgBytes);
            _dVImg = _gpu.AllocateDevice(imgBytes);
            _capImgBytes = imgBytes;
        }

        nuint audioInBytes = checked((nuint)((long)totalAudioTokens * AudioOutDim * sizeof(float)));
        nuint audioKVBytes = checked((nuint)((long)totalAudioTokens * Dim * sizeof(float)));
        if (_capAudioTokBytes < audioKVBytes)
        {
            FreeDev(ref _dAudio); FreeDev(ref _dAudio16);
            FreeDev(ref _dAudioK); FreeDev(ref _dAudioV);
            FreeDev(ref _dAudioK16); FreeDev(ref _dAudioV16);
            _dAudio = _gpu!.AllocateDevice(audioInBytes);
            _dAudio16 = _gpu.AllocateDevice(checked((nuint)((long)totalAudioTokens * AudioOutDim * sizeof(ushort))));
            _dAudioK = _gpu.AllocateDevice(audioKVBytes);
            _dAudioV = _gpu.AllocateDevice(audioKVBytes);
            _dAudioK16 = _gpu.AllocateDevice(checked((nuint)((long)totalAudioTokens * Dim * sizeof(ushort))));
            _dAudioV16 = _gpu.AllocateDevice(checked((nuint)((long)totalAudioTokens * Dim * sizeof(ushort))));
            _capAudioTokBytes = audioKVBytes;
        }

        nuint aPosBytes = checked((nuint)(audioTokPerFrame * sizeof(float)));
        if (_capAudioPosBytes < aPosBytes)
        {
            FreeDev(ref _dAudioPos);
            _dAudioPos = _gpu!.AllocateDevice(aPosBytes);
            _capAudioPosBytes = aPosBytes;
        }

        nuint refMaskBytes = checked((nuint)(3L * spatialTokens * sizeof(float)));
        if (_capRefMaskBytes < refMaskBytes)
        {
            FreeDev(ref _dRefMasks); FreeDev(ref _dMaskInvSums);
            _dRefMasks = _gpu!.AllocateDevice(refMaskBytes);
            _dMaskInvSums = _gpu.AllocateDevice(4 * sizeof(float));
            _capRefMaskBytes = refMaskBytes;
        }

        nuint refMapBytes = checked((nuint)(3L * totalTokens * sizeof(float)));
        if (_capRefMapBytes < refMapBytes)
        {
            FreeDev(ref _dRefAttnMap); FreeDev(ref _dVisualPos);
            _dRefAttnMap = _gpu!.AllocateDevice(refMapBytes);
            _dVisualPos = _gpu.AllocateDevice(checked((nuint)(totalTokens * sizeof(float))));
            _capRefMapBytes = refMapBytes;
        }

        nuint ropeBytes = checked((nuint)(_ropeCos.Length * sizeof(float)));
        if (_capRopeBytes < ropeBytes)
        {
            FreeDev(ref _dRopeCos); FreeDev(ref _dRopeSin);
            _dRopeCos = _gpu!.AllocateDevice(ropeBytes);
            _dRopeSin = _gpu.AllocateDevice(ropeBytes);
            _capRopeBytes = ropeBytes;
            _ropeUploaded = false;
        }

        int maxRank = _blocks[0].SelfQ.Lora?.Rank ?? 0;
        if (maxRank > 0)
        {
            nuint loraMidBytes = checked((nuint)((long)totalTokens * maxRank * sizeof(float)));
            if (_capLoraMidBytes < loraMidBytes)
            {
                FreeDev(ref _dLoraMid); FreeDev(ref _dLoraMid16);
                _dLoraMid = _gpu!.AllocateDevice(loraMidBytes);
                _dLoraMid16 = _gpu.AllocateDevice(checked((nuint)((long)totalTokens * maxRank * sizeof(ushort))));
                _capLoraMidBytes = loraMidBytes;
            }
        }

        // Q8_1 scratch sized for max(totalTokens * Dim, ffnTile * FfnDim) (~175 MB vs 453 MB before!)
        long maxQ8Elems = Math.Max((long)totalTokens * Dim, (long)ffnTile * FfnDim);
        long maxQ8Blocks = Math.Max((long)totalTokens * ((Dim + 31) >> 5), (long)ffnTile * ((FfnDim + 31) >> 5));
        nuint q8QBytes = checked((nuint)maxQ8Elems);
        nuint q8DSBytes = checked((nuint)(maxQ8Blocks * 8L));
        if (_capQ8QBytes < q8QBytes)
        {
            FreeDev(ref _dQ8Q);
            _dQ8Q = _gpu!.AllocateDevice(q8QBytes);
            _capQ8QBytes = q8QBytes;
        }
        if (_capQ8DSBytes < q8DSBytes)
        {
            FreeDev(ref _dQ8DS);
            _dQ8DS = _gpu!.AllocateDevice(q8DSBytes);
            _capQ8DSBytes = q8DSBytes;
        }
    }

    private float[] ExecuteBlocksGpu(
        float[] xTokens, float[] timeE0,
        float[] txtProj, int txtLen,
        float[] imgProj, int imgLen,
        float[] audioTokens, int audioTokPerFrame,
        int humanNum, float[]? refTargetMasks,
        int latentT, int spatialTokens)
    {
        int totalTokens = latentT * spatialTokens;
        int totalAudioTokens = latentT * audioTokPerFrame;
        EnsureActivations(totalTokens, spatialTokens, txtLen, imgLen, totalAudioTokens, audioTokPerFrame);

        if (!_ropeUploaded)
        {
            fixed (float* pc = _ropeCos) fixed (float* ps = _ropeSin)
            {
                _gpu!.CopyToDevice(_dRopeCos, (IntPtr)pc, (nuint)(_ropeCos.Length * sizeof(float)));
                _gpu.CopyToDevice(_dRopeSin, (IntPtr)ps, (nuint)(_ropeSin.Length * sizeof(float)));
            }
            _ropeUploaded = true;
        }

        fixed (float* px = xTokens) _gpu!.CopyToDevice(_dX, (IntPtr)px, (nuint)(xTokens.Length * sizeof(float)));
        fixed (float* pt = txtProj) _gpu!.CopyToDevice(_dTxt, (IntPtr)pt, (nuint)(txtProj.Length * sizeof(float)));
        fixed (float* pi = imgProj) _gpu!.CopyToDevice(_dImg, (IntPtr)pi, (nuint)(imgProj.Length * sizeof(float)));
        fixed (float* pa = audioTokens) _gpu!.CopyToDevice(_dAudio, (IntPtr)pa, (nuint)(audioTokens.Length * sizeof(float)));

        _gpu!.CastF32ToF16(_dAudio, _dAudio16, totalAudioTokens * AudioOutDim, _computeStream);

        bool useLRoPE = humanNum == 2 && refTargetMasks != null;
        if (useLRoPE)
        {
            var invSums = new float[4];
            for (int c = 0; c < 3; c++)
            {
                double s = 0;
                for (int r = 0; r < spatialTokens; r++) s += refTargetMasks![c * spatialTokens + r];
                invSums[c] = s > 1e-8 ? (float)(1.0 / s) : 0f;
            }
            fixed (float* pm = refTargetMasks) _gpu.CopyToDevice(_dRefMasks, (IntPtr)pm, (nuint)(3L * spatialTokens * sizeof(float)));
            fixed (float* piv = invSums) _gpu.CopyToDevice(_dMaskInvSums, (IntPtr)piv, 4 * sizeof(float));

            var aPos = new float[audioTokPerFrame];
            int half = audioTokPerFrame / 2;
            float p1 = Config.ClassInterval * 0.5f;
            float p2 = (Config.ClassRange - Config.ClassInterval + Config.ClassRange) * 0.5f;
            for (int i = 0; i < half; i++) aPos[i] = p1;
            for (int i = half; i < audioTokPerFrame; i++) aPos[i] = p2;
            fixed (float* pap = aPos) _gpu.CopyToDevice(_dAudioPos, (IntPtr)pap, (nuint)(aPos.Length * sizeof(float)));
        }

        var L = _slotLayout;
        float scale = 1.0f / MathF.Sqrt(HeadDim);
        bool runLora = MathF.Abs(_loraScale) > 1e-6f;
        long pcieWaitTicks = 0;
        var swCompute = Stopwatch.StartNew();

        nint qkvHalfBytes = (nint)((long)totalTokens * Dim * sizeof(ushort));
        IntPtr dQ16 = _dX16;
        IntPtr dK16 = _dX16 + qkvHalfBytes;
        IntPtr dV16 = _dX16 + qkvHalfBytes * 2;

        StageAndEnqueueBlockUpload(0, 0, timeE0);

        for (int b = 0; b < NumLayers; b++)
        {
            int curSlot = b & 1;
            int nextSlot = curSlot ^ 1;
            IntPtr dBase = _dSlot[curSlot];
            var blk = _blocks[b];
            bool prof = _profileBlock0 && b == 0;
            var swP = prof ? Stopwatch.StartNew() : null;
            long tQkv = 0, tSa = 0, tRef = 0, tCross = 0, tAud = 0, tFfn = 0;

            long tWaitStart = Stopwatch.GetTimestamp();
            _gpu.StreamWaitEvent(_computeStream, _slotReadyEv[curSlot]);
            pcieWaitTicks += Stopwatch.GetTimestamp() - tWaitStart;

            if (b + 1 < NumLayers)
            {
                if (_hasPinnedStaging && b >= 1)
                {
                    _gpu.EventSynchronize(_hostFreeEv[nextSlot]);
                    _gpu.StreamWaitEvent(_copyStream, _slotDoneEv[nextSlot]);
                }
                StageAndEnqueueBlockUpload(b + 1, nextSlot, timeE0);
            }

            nint sliceF32 = Dim * sizeof(float);
            IntPtr dShift0 = dBase + L.OffMod;
            IntPtr dScale0 = dShift0 + sliceF32;
            IntPtr dGate0 = dShift0 + sliceF32 * 2;
            IntPtr dShift1 = dShift0 + sliceF32 * 3;
            IntPtr dScale1 = dShift0 + sliceF32 * 4;
            IntPtr dGate1 = dShift0 + sliceF32 * 5;

            // 1. Self-Attention (zero extra FP32 buffers: stream Q/K/V through _dTmp -> dQ16/dK16/dV16!)
            LaunchAdaLn(_dX, _dY, dShift0, dScale0, totalTokens, Dim);
            bool yPreQ = _gpu.TryQuantizeInputQ8_1(_dY, _dQ8Q, _dQ8DS, Dim, totalTokens, _computeStream);

            // Note: Q/K/V LoRA side-branch needs X_f16; use _dKv16? No, Q/K/V cast into dQ16/dK16/dV16,
            // so compute Q->dQ16, K->dK16, V->dV16 cleanly: dK16 holds y16 temporarily until Q finishes!
            // Actually even simpler: dV16 holds y16 while Q and K run, then overwrite dV16 last!
            bool yF16InV16 = false;
            void EnsureYF16InV16()
            {
                if (!yF16InV16) { _gpu.CastF32ToF16(_dY, dV16, totalTokens * Dim, _computeStream); yF16InV16 = true; }
            }

            LaunchBaseLinear(blk.SelfQ, dBase + L.OffSelfQ_W, dBase + L.OffSelfQ_B, _dY, _dTmp, Dim, Dim, totalTokens, yPreQ, dV16, EnsureYF16InV16, dBase + L.OffSelfQ_LD, dBase + L.OffSelfQ_LU, runLora);
            LaunchRmsNorm(_dTmp, dBase + L.OffSelfNormQ, totalTokens, Dim);
            LaunchRoPE3D(_dTmp, totalTokens);
            _gpu.CastF32ToF16(_dTmp, dQ16, totalTokens * Dim, _computeStream);

            LaunchBaseLinear(blk.SelfK, dBase + L.OffSelfK_W, dBase + L.OffSelfK_B, _dY, _dTmp, Dim, Dim, totalTokens, yPreQ, dV16, EnsureYF16InV16, dBase + L.OffSelfK_LD, dBase + L.OffSelfK_LU, runLora);
            LaunchRmsNorm(_dTmp, dBase + L.OffSelfNormK, totalTokens, Dim);
            LaunchRoPE3D(_dTmp, totalTokens);
            _gpu.CastF32ToF16(_dTmp, dK16, totalTokens * Dim, _computeStream);

            // V needs y16 during LoRA before casting V->dV16; run V into _dTmp while y16 is still live in dV16!
            LaunchBaseLinear(blk.SelfV, dBase + L.OffSelfV_W, dBase + L.OffSelfV_B, _dY, _dTmp, Dim, Dim, totalTokens, yPreQ, dV16, EnsureYF16InV16, dBase + L.OffSelfV_LD, dBase + L.OffSelfV_LU, runLora);
            _gpu.CastF32ToF16(_dTmp, dV16, totalTokens * Dim, _computeStream);
            if (prof) { _gpu.StreamSynchronize(_computeStream); tQkv = swP!.ElapsedMilliseconds; swP.Restart(); }

            if (_fnAttnBiFlashF16 != IntPtr.Zero && HeadDim == 128 && totalTokens >= 32)
            {
                LaunchAttnBiFlashF16(dQ16, dK16, dV16, _dY, totalTokens, scale);
            }
            else
            {
                // Non-FA2 fallback: not expected on sm_80+ HeadDim=128
                LaunchAttnBi(_dTmp, _dTmp, _dTmp, _dY, totalTokens, scale);
            }
            if (prof) { _gpu.StreamSynchronize(_computeStream); tSa = swP!.ElapsedMilliseconds; swP.Restart(); }

            // Compute L-RoPE visual positions directly in VRAM on _computeStream (ZERO sync!)
            if (useLRoPE)
            {
                LaunchZeroF32(_dRefAttnMap, 3 * totalTokens);
                LaunchRefAttnMapF16(dQ16, dK16, _dRefMasks, _dMaskInvSums, _dRefAttnMap, totalTokens, spatialTokens, scale);
                LaunchLRoPEPosFromMap(_dRefAttnMap, _dVisualPos, totalTokens);
            }
            if (prof)
            {
                _gpu.StreamSynchronize(_computeStream);
                tRef = swP!.ElapsedMilliseconds;
                swP.Restart();
                if (useLRoPE)
                {
                    var posHost = new float[totalTokens];
                    fixed (float* pp = posHost) _gpu.CopyToHost((IntPtr)pp, _dVisualPos, (nuint)(totalTokens * sizeof(float)));
                    int cM = 0, cF = 0, cB = 0;
                    for (int i = 0; i < totalTokens; i++)
                    {
                        float p = posHost[i];
                        if (p <= Config.ClassInterval + 0.01f) cM++;
                        else if (p >= Config.ClassRange - Config.ClassInterval - 0.01f) cF++;
                        else cB++;
                    }
                    Console.WriteLine($"[Profile L-RoPE Block 0] total={totalTokens} P1(left)={cM} ({100.0*cM/totalTokens:F1}%) P2(right)={cF} ({100.0*cF/totalTokens:F1}%) BG={cB} ({100.0*cB/totalTokens:F1}%)");
                }
            }

            _gpu.CastF32ToF16(_dY, _dX16, totalTokens * Dim, _computeStream);
            bool aoPreQ = _gpu.TryQuantizeInputQ8_1(_dY, _dQ8Q, _dQ8DS, Dim, totalTokens, _computeStream);
            LaunchBaseLinear(blk.SelfO, dBase + L.OffSelfO_W, dBase + L.OffSelfO_B, _dY, _dTmp, Dim, Dim, totalTokens, aoPreQ, _dX16, () => { }, dBase + L.OffSelfO_LD, dBase + L.OffSelfO_LU, runLora);
            LaunchResidualGated(_dX, _dTmp, dGate0, totalTokens * Dim, Dim);

            // 2. I2V Cross-Attention (Text + CLIP) using BR=128 Tensor-Core MMA Flash Cross-Attention!
            LaunchLayerNormAffine(_dX, _dY, dBase + L.OffNorm3W, dBase + L.OffNorm3B, totalTokens, Dim);
            yPreQ = _gpu.TryQuantizeInputQ8_1(_dY, _dQ8Q, _dQ8DS, Dim, totalTokens, _computeStream);
            bool cyF16Ready = false;
            void EnsureCYF16() { if (!cyF16Ready) { _gpu.CastF32ToF16(_dY, _dX16, totalTokens * Dim, _computeStream); cyF16Ready = true; } }
            LaunchBaseLinear(blk.CrossQ, dBase + L.OffCrossQ_W, dBase + L.OffCrossQ_B, _dY, _dTmp, Dim, Dim, totalTokens, yPreQ, _dX16, EnsureCYF16, dBase + L.OffCrossQ_LD, dBase + L.OffCrossQ_LU, runLora);
            LaunchRmsNorm(_dTmp, dBase + L.OffCrossNormQ, totalTokens, Dim);
            _gpu.CastF32ToF16(_dTmp, _dX16, totalTokens * Dim, _computeStream);

            bool tPreQ = _gpu.TryQuantizeInputQ8_1(_dTxt, _dQ8Q, _dQ8DS, Dim, txtLen, _computeStream);
            bool tF16Ready = false;
            void EnsureTF16() { if (!tF16Ready) { _gpu.CastF32ToF16(_dTxt, _dKv16, txtLen * Dim, _computeStream); tF16Ready = true; } }
            LaunchBaseLinear(blk.CrossK, dBase + L.OffCrossK_W, dBase + L.OffCrossK_B, _dTxt, _dKTxt, Dim, Dim, txtLen, tPreQ, _dKv16, EnsureTF16, dBase + L.OffCrossK_LD, dBase + L.OffCrossK_LU, runLora);
            LaunchBaseLinear(blk.CrossV, dBase + L.OffCrossV_W, dBase + L.OffCrossV_B, _dTxt, _dVTxt, Dim, Dim, txtLen, tPreQ, _dKv16, EnsureTF16, dBase + L.OffCrossV_LD, dBase + L.OffCrossV_LU, runLora);
            LaunchRmsNorm(_dKTxt, dBase + L.OffCrossNormK, txtLen, Dim);

            bool iPreQ = _gpu.TryQuantizeInputQ8_1(_dImg, _dQ8Q, _dQ8DS, Dim, imgLen, _computeStream);
            bool iF16Ready = false;
            void EnsureIF16() { if (!iF16Ready) { _gpu.CastF32ToF16(_dImg, _dKv16, imgLen * Dim, _computeStream); iF16Ready = true; } }
            LaunchBaseLinear(blk.CrossKImg, dBase + L.OffCrossKImg_W, dBase + L.OffCrossKImg_B, _dImg, _dKImg, Dim, Dim, imgLen, iPreQ, _dKv16, EnsureIF16, dBase + L.OffCrossKImg_LD, dBase + L.OffCrossKImg_LU, runLora);
            LaunchBaseLinear(blk.CrossVImg, dBase + L.OffCrossVImg_W, dBase + L.OffCrossVImg_B, _dImg, _dVImg, Dim, Dim, imgLen, iPreQ, _dKv16, EnsureIF16, dBase + L.OffCrossVImg_LD, dBase + L.OffCrossVImg_LU, runLora);
            LaunchRmsNorm(_dKImg, dBase + L.OffCrossNormKImg, imgLen, Dim);

            IntPtr cv16 = _dX16 + qkvHalfBytes;
            _gpu.CastF32ToF16(_dKTxt, _dKv16, txtLen * Dim, _computeStream);
            _gpu.CastF32ToF16(_dVTxt, cv16, txtLen * Dim, _computeStream);
            LaunchAttnCrossFlashF16(_dX16, _dKv16, cv16, _dY, totalTokens, txtLen, 1, scale);
            _gpu.CastF32ToF16(_dKImg, _dKv16, imgLen * Dim, _computeStream);
            _gpu.CastF32ToF16(_dVImg, cv16, imgLen * Dim, _computeStream);
            LaunchAttnCrossFlashF16(_dX16, _dKv16, cv16, _dTmp, totalTokens, imgLen, 1, scale);
            LaunchVecAdd(_dY, _dTmp, totalTokens * Dim);

            _gpu.CastF32ToF16(_dY, _dX16, totalTokens * Dim, _computeStream);
            bool cPreQ = _gpu.TryQuantizeInputQ8_1(_dY, _dQ8Q, _dQ8DS, Dim, totalTokens, _computeStream);
            LaunchBaseLinear(blk.CrossO, dBase + L.OffCrossO_W, dBase + L.OffCrossO_B, _dY, _dTmp, Dim, Dim, totalTokens, cPreQ, _dX16, () => { }, dBase + L.OffCrossO_LD, dBase + L.OffCrossO_LU, runLora);
            LaunchVecAdd(_dX, _dTmp, totalTokens * Dim);
            if (prof) { _gpu.StreamSynchronize(_computeStream); tCross = swP!.ElapsedMilliseconds; swP.Restart(); }

            // 3. InfiniteTalk SingleStreamMutiAttention (Audio + L-RoPE!)
            LaunchLayerNormAffine(_dX, _dY, dBase + L.OffNormXW, dBase + L.OffNormXB, totalTokens, Dim);
            _gpu.CastF32ToF16(_dY, _dX16, totalTokens * Dim, _computeStream);
            LaunchF16Linear(dBase + L.OffAudioQ_W, dBase + L.OffAudioQ_B, _dX16, _dY, _dTmp, Dim, Dim, totalTokens);
            LaunchF16Linear(dBase + L.OffAudioK_W, dBase + L.OffAudioK_B, _dAudio16, _dAudio, _dAudioK, AudioOutDim, Dim, totalAudioTokens);
            LaunchF16Linear(dBase + L.OffAudioV_W, dBase + L.OffAudioV_B, _dAudio16, _dAudio, _dAudioV, AudioOutDim, Dim, totalAudioTokens);

            if (useLRoPE)
            {
                LaunchRoPE1D(_dTmp, _dVisualPos, totalTokens, totalTokens);
                LaunchRoPE1D(_dAudioK, _dAudioPos, totalAudioTokens, audioTokPerFrame);
            }

            _gpu.CastF32ToF16(_dTmp, _dX16, totalTokens * Dim, _computeStream);
            _gpu.CastF32ToF16(_dAudioK, _dAudioK16, totalAudioTokens * Dim, _computeStream);
            _gpu.CastF32ToF16(_dAudioV, _dAudioV16, totalAudioTokens * Dim, _computeStream);
            LaunchAttnCrossFlashF16(_dX16, _dAudioK16, _dAudioV16, _dY, spatialTokens, audioTokPerFrame, latentT, scale);

            _gpu.CastF32ToF16(_dY, _dX16, totalTokens * Dim, _computeStream);
            LaunchF16Linear(dBase + L.OffAudioProj_W, dBase + L.OffAudioProj_B, _dX16, _dY, _dTmp, Dim, Dim, totalTokens);
            LaunchVecAdd(_dX, _dTmp, totalTokens * Dim);
            if (prof) { _gpu.StreamSynchronize(_computeStream); tAud = swP!.ElapsedMilliseconds; swP.Restart(); }

            // 4. Token-Tiled FFN (4096 tokens/tile -> saves ~1.87 GB VRAM with zero speed penalty!)
            for (int t0 = 0; t0 < totalTokens; t0 += FfnTileTokens)
            {
                int cnt = Math.Min(FfnTileTokens, totalTokens - t0);
                nint offBytes = (nint)((long)t0 * Dim * sizeof(float));
                IntPtr dXTile = _dX + offBytes;
                IntPtr dYTile = _dY + offBytes;
                IntPtr dTmpTile = _dTmp + offBytes;

                LaunchAdaLn(dXTile, dYTile, dShift1, dScale1, cnt, Dim);
                bool tyPreQ = _gpu.TryQuantizeInputQ8_1(dYTile, _dQ8Q, _dQ8DS, Dim, cnt, _computeStream);
                bool tyF16 = false;
                void EnsureTYF16() { if (!tyF16) { _gpu.CastF32ToF16(dYTile, _dX16, cnt * Dim, _computeStream); tyF16 = true; } }
                LaunchBaseLinear(blk.Ffn0, dBase + L.OffFfn0_W, dBase + L.OffFfn0_B, dYTile, _dFfn, Dim, FfnDim, cnt, tyPreQ, _dX16, EnsureTYF16, dBase + L.OffFfn0_LD, dBase + L.OffFfn0_LU, runLora);
                LaunchGelu(_dFfn, cnt * FfnDim);

                bool tfPreQ = _gpu.TryQuantizeInputQ8_1(_dFfn, _dQ8Q, _dQ8DS, FfnDim, cnt, _computeStream);
                bool tfF16 = false;
                void EnsureTFF16() { if (!tfF16) { _gpu.CastF32ToF16(_dFfn, _dX16, cnt * FfnDim, _computeStream); tfF16 = true; } }
                LaunchBaseLinear(blk.Ffn2, dBase + L.OffFfn2_W, dBase + L.OffFfn2_B, _dFfn, dTmpTile, FfnDim, Dim, cnt, tfPreQ, _dX16, EnsureTFF16, dBase + L.OffFfn2_LD, dBase + L.OffFfn2_LU, runLora);
                LaunchResidualGated(dXTile, dTmpTile, dGate1, cnt * Dim, Dim);
            }
            if (prof)
            {
                _gpu.StreamSynchronize(_computeStream);
                tFfn = swP!.ElapsedMilliseconds;
                Console.WriteLine($"[Profile Block 0] QKV={tQkv}ms SelfAttn={tSa}ms RefMap={tRef}ms CrossAttn={tCross}ms AudioAttn={tAud}ms FFN={tFfn}ms TOTAL={tQkv+tSa+tRef+tCross+tAud+tFfn}ms (est pass={40*(tQkv+tSa+tRef+tCross+tAud+tFfn)/1000.0:F1}s)");
            }

            _gpu.RecordEvent(_slotDoneEv[curSlot], _computeStream);
        }

        _gpu.StreamSynchronize(_computeStream);
        LastComputeMs = swCompute.ElapsedMilliseconds;
        LastPcieWaitMs = (long)(pcieWaitTicks * 1000.0 / Stopwatch.Frequency);

        var output = new float[xTokens.Length];
        fixed (float* po = output)
            _gpu.CopyToHost((IntPtr)po, _dX, (nuint)(output.Length * sizeof(float)));
        return output;
    }

    private void LaunchBaseLinear(
        LinearDesc lin, IntPtr dW, IntPtr dB,
        IntPtr dX32, IntPtr dY,
        int inC, int outC, int batchSize,
        bool hasPreQuantQ8, IntPtr dX16, Action ensureX16,
        IntPtr dLoraDown, IntPtr dLoraUp, bool runLora)
    {
        if (lin.Weight.QuantType == GgufType.F16 && _gpu!.HasF16MmaAsync && batchSize >= 16 && (inC & 31) == 0)
        {
            ensureX16();
            _gpu.TryLaunchGemmF16MmaAsync(dW, dB, dX16, dY, inC, outC, batchSize, default, _computeStream);
        }
        else if (hasPreQuantQ8 && lin.Weight.QuantType is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0)
        {
            _gpu!.LaunchMatMulBatchPreQuantized(lin.Weight.QuantType, dW, dB, _dQ8Q, _dQ8DS, dX32, dY, inC, outC, batchSize, default, _computeStream);
        }
        else
        {
            _gpu!.LaunchMatMulBatch(lin.Weight.QuantType, dW, dB, dX32, dY, inC, outC, batchSize, default, _computeStream);
        }

        if (runLora && lin.Lora != null && dLoraDown != IntPtr.Zero && dLoraUp != IntPtr.Zero)
        {
            int rank = lin.Lora.Rank;
            ensureX16();
            if (!_gpu.TryLaunchGemmF16MmaAsync(dLoraDown, IntPtr.Zero, dX16, _dLoraMid, inC, rank, batchSize, default, _computeStream))
            {
                _gpu.LaunchMatMulBatch(GgufType.F16, dLoraDown, IntPtr.Zero, dX32, _dLoraMid, inC, rank, batchSize, default, _computeStream);
            }
            _gpu.CastF32ToF16(_dLoraMid, _dLoraMid16, batchSize * rank, _computeStream);
            if (!_gpu.TryLaunchGemmF16MmaAsync(dLoraUp, IntPtr.Zero, _dLoraMid16, IntPtr.Zero, rank, outC, batchSize, dY, _computeStream))
            {
                _gpu.LaunchMatMulBatch(GgufType.F16, dLoraUp, IntPtr.Zero, _dLoraMid, IntPtr.Zero, rank, outC, batchSize, dY, _computeStream);
            }
        }
    }

    private void LaunchF16Linear(IntPtr dW, IntPtr dB, IntPtr dX16, IntPtr dX32, IntPtr dY, int inC, int outC, int batchSize)
    {
        if (!_gpu!.TryLaunchGemmF16MmaAsync(dW, dB, dX16, dY, inC, outC, batchSize, default, _computeStream))
        {
            _gpu.LaunchMatMulBatch(GgufType.F16, dW, dB, dX32, dY, inC, outC, batchSize, default, _computeStream);
        }
    }

    private void LaunchZeroF32(IntPtr dDst, int count)
    {
        if (_fnZeroF32 != IntPtr.Zero)
        {
            int lc = count;
            int nVec4 = (count + 3) >> 2;
            void** args = stackalloc void*[2];
            args[0] = &dDst; args[1] = &lc;
            _gpu!.LaunchKernel(_fnZeroF32, (uint)((nVec4 + 255) >> 8), 1, 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "zero_f32_buf");
        }
        else
        {
            _gpu!.StreamSynchronize(_computeStream);
            _gpu.MemsetZero(dDst, (nuint)((long)count * sizeof(float)));
        }
    }

    private void LaunchAttnBiFlashF16(IntPtr dQ16, IntPtr dK16, IntPtr dV16, IntPtr dOut, int numTokens, float scale)
    {
        int nH = NumHeads, hd = HeadDim, nt = numTokens;
        float sc = scale;
        void** args = stackalloc void*[8];
        args[0] = &dQ16; args[1] = &dK16; args[2] = &dV16; args[3] = &dOut;
        args[4] = &nH; args[5] = &hd; args[6] = &nt; args[7] = &sc;
        _gpu!.LaunchKernel(_fnAttnBiFlashF16, (uint)NumHeads, (uint)((numTokens + 127) / 128), 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "attention_bidirectional_flash_f16_batch");
    }

    private void LaunchAttnBi(IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int numTokens, float scale)
    {
        int nH = NumHeads, hd = HeadDim, nt = numTokens; float sc = scale;
        void** args = stackalloc void*[8];
        args[0] = &dQ; args[1] = &dK; args[2] = &dV; args[3] = &dOut;
        args[4] = &nH; args[5] = &hd; args[6] = &nt; args[7] = &sc;
        _gpu!.LaunchKernel(_fnAttnBi, (uint)NumHeads, (uint)numTokens, 1, 128, 1, 1, 0, _computeStream, (IntPtr)args, "attention_bidirectional_batch");
    }

    private void LaunchAttnCrossFlashF16(IntPtr dQ16, IntPtr dK16, IntPtr dV16, IntPtr dOut, int numQ, int numKv, int numBatches, float scale)
    {
        int nH = NumHeads, hd = HeadDim, nq = numQ, nkv = numKv, nb = numBatches; float sc = scale;
        void** args = stackalloc void*[10];
        args[0] = &dQ16; args[1] = &dK16; args[2] = &dV16; args[3] = &dOut;
        args[4] = &nH; args[5] = &hd; args[6] = &nq; args[7] = &nkv; args[8] = &nb; args[9] = &sc;
        _gpu!.LaunchKernel(_fnAttnCrossFlashF16, (uint)NumHeads, (uint)((numQ + 127) / 128), (uint)numBatches, 256, 1, 1, 0, _computeStream, (IntPtr)args, "attention_cross_flash_f16_batch");
    }

    private void LaunchRefAttnMapF16(IntPtr dQ16, IntPtr dK16, IntPtr dRefMasks, IntPtr dMaskInvSums, IntPtr dOutMap, int seqLen, int refLen, float scale)
    {
        int sl = seqLen, rl = refLen, nH = NumHeads, hd = HeadDim, cn = 3; float sc = scale;
        void** args = stackalloc void*[11];
        args[0] = &dQ16; args[1] = &dK16; args[2] = &dRefMasks; args[3] = &dMaskInvSums; args[4] = &dOutMap;
        args[5] = &sl; args[6] = &rl; args[7] = &nH; args[8] = &hd; args[9] = &cn; args[10] = &sc;
        _gpu!.LaunchKernel(_fnRefAttnMapF16, (uint)NumHeads, (uint)((seqLen + 127) / 128), 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "infinitetalk_ref_attn_map_f16");
    }

    private void LaunchLRoPEPosFromMap(IntPtr dAttnMap, IntPtr dOutPos, int seqLen)
    {
        int sl = seqLen;
        float h1Min = 0f, h1Max = Config.ClassInterval;
        float h2Min = Config.ClassRange - Config.ClassInterval, h2Max = Config.ClassRange;
        float bak = Config.ClassRange / 2;
        void** args = stackalloc void*[8];
        args[0] = &dAttnMap; args[1] = &dOutPos; args[2] = &sl;
        args[3] = &h1Min; args[4] = &h1Max; args[5] = &h2Min; args[6] = &h2Max; args[7] = &bak;
        _gpu!.LaunchKernel(_fnLRoPEPosFromMap, 1, 1, 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "infinitetalk_lrope_pos_from_map");
    }

    private void LaunchRoPE1D(IntPtr dData, IntPtr dPos, int totalTokens, int posLen)
    {
        int tt = totalTokens, nH = NumHeads, hd = HeadDim, pl = posLen; float theta = 10000.0f;
        void** args = stackalloc void*[7];
        args[0] = &dData; args[1] = &dPos; args[2] = &tt; args[3] = &nH; args[4] = &hd; args[5] = &pl; args[6] = &theta;
        _gpu!.LaunchKernel(_fnRoPE1D, (uint)totalTokens, (uint)NumHeads, 1, (uint)(HeadDim / 2), 1, 1, 0, _computeStream, (IntPtr)args, "rope_1d_positions_f32");
    }

    private void LaunchRoPE3D(IntPtr dQk, int totalTokens)
    {
        int tt = totalTokens, nH = NumHeads, hd = HeadDim;
        IntPtr dCos = _dRopeCos, dSin = _dRopeSin;
        void** args = stackalloc void*[6];
        args[0] = &dQk; args[1] = &dCos; args[2] = &dSin;
        args[3] = &tt; args[4] = &nH; args[5] = &hd;
        _gpu!.LaunchKernel(_fnRoPE3D, (uint)totalTokens, (uint)NumHeads, 1, (uint)(HeadDim / 2), 1, 1, 0, _computeStream, (IntPtr)args, "rope_3d_in_vram");
    }

    private void LaunchAdaLn(IntPtr dSrc, IntPtr dDst, IntPtr dShift, IntPtr dScale, int tokens, int dim)
    {
        int lt = tokens, ld = dim;
        void** args = stackalloc void*[6];
        args[0] = &dSrc; args[1] = &dDst; args[2] = &dShift; args[3] = &dScale; args[4] = &lt; args[5] = &ld;
        _gpu!.LaunchKernel(_fnAdaLn, (uint)tokens, 1, 1, 128, 1, 1, 0, _computeStream, (IntPtr)args, "flux_adaln_kernel");
    }

    private void LaunchLayerNormAffine(IntPtr dSrc, IntPtr dDst, IntPtr dW, IntPtr dB, int tokens, int dim)
    {
        int lt = tokens, ld = dim;
        void** args = stackalloc void*[6];
        args[0] = &dSrc; args[1] = &dDst; args[2] = &dW; args[3] = &dB; args[4] = &lt; args[5] = &ld;
        _gpu!.LaunchKernel(_fnLayerNormAffine, (uint)tokens, 1, 1, 128, 1, 1, 0, _computeStream, (IntPtr)args, "layer_norm_affine_kernel");
    }

    private void LaunchRmsNorm(IntPtr dX, IntPtr dW, int tokens, int dim)
    {
        int ld = dim; float eps = 1e-6f;
        void** args = stackalloc void*[5];
        args[0] = &dX; args[1] = &dW; args[2] = &dX; args[3] = &ld; args[4] = &eps;
        _gpu!.LaunchKernel(_fnRmsNorm, (uint)tokens, 1, 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "rms_norm_batch");
    }

    private void LaunchGelu(IntPtr dX, int count)
    {
        int lc = count;
        void** args = stackalloc void*[2];
        args[0] = &dX; args[1] = &lc;
        _gpu!.LaunchKernel(_fnGelu, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "flux_gelu_kernel");
    }

    private void LaunchResidualGated(IntPtr dTarget, IntPtr dUpdate, IntPtr dGate, int totalElems, int dim)
    {
        int le = totalElems, ld = dim;
        void** args = stackalloc void*[5];
        args[0] = &dTarget; args[1] = &dUpdate; args[2] = &dGate; args[3] = &le; args[4] = &ld;
        _gpu!.LaunchKernel(_fnResidualGated, (uint)((totalElems + 255) / 256), 1, 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "flux_residual_gated");
    }

    private void LaunchVecAdd(IntPtr dTarget, IntPtr dSrc, int count)
    {
        int lc = count;
        void** args = stackalloc void*[3];
        args[0] = &dTarget; args[1] = &dSrc; args[2] = &lc;
        _gpu!.LaunchKernel(_fnVecAdd, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, _computeStream, (IntPtr)args, "vec_add_kernel");
    }

    private void FreeDev(ref IntPtr ptr)
    {
        if (ptr != IntPtr.Zero && _gpu != null) { _gpu.FreeDevice(ptr); ptr = IntPtr.Zero; }
    }

    private void DisposeGpu()
    {
        _gpuReady = false;
        if (_gpu == null) return;
        try
        {
            _gpu.Synchronize();
            for (int i = 0; i < 2; i++)
            {
                if (_slotReadyEv[i] != IntPtr.Zero) { _gpu.DestroyEvent(_slotReadyEv[i]); _slotReadyEv[i] = IntPtr.Zero; }
                if (_slotDoneEv[i] != IntPtr.Zero) { _gpu.DestroyEvent(_slotDoneEv[i]); _slotDoneEv[i] = IntPtr.Zero; }
                if (_hostFreeEv[i] != IntPtr.Zero) { _gpu.DestroyEvent(_hostFreeEv[i]); _hostFreeEv[i] = IntPtr.Zero; }
                FreeDev(ref _dSlot[i]);
                if (_hStage[i] != IntPtr.Zero) { _gpu.FreeHostPinned(_hStage[i]); _hStage[i] = IntPtr.Zero; }
            }
            if (_computeStream != IntPtr.Zero) { _gpu.DestroyStream(_computeStream); _computeStream = IntPtr.Zero; }
            if (_copyStream != IntPtr.Zero) { _gpu.DestroyStream(_copyStream); _copyStream = IntPtr.Zero; }
            FreeDev(ref _dX); FreeDev(ref _dY); FreeDev(ref _dTmp); FreeDev(ref _dFfn); FreeDev(ref _dX16); FreeDev(ref _dKv16);
            FreeDev(ref _dTxt); FreeDev(ref _dImg); FreeDev(ref _dKTxt); FreeDev(ref _dVTxt); FreeDev(ref _dKImg); FreeDev(ref _dVImg);
            FreeDev(ref _dAudio); FreeDev(ref _dAudio16); FreeDev(ref _dAudioK); FreeDev(ref _dAudioV); FreeDev(ref _dAudioK16); FreeDev(ref _dAudioV16); FreeDev(ref _dAudioPos);
            FreeDev(ref _dRefMasks); FreeDev(ref _dMaskInvSums); FreeDev(ref _dRefAttnMap); FreeDev(ref _dVisualPos);
            FreeDev(ref _dRopeCos); FreeDev(ref _dRopeSin);
            FreeDev(ref _dLoraMid); FreeDev(ref _dLoraMid16);
            FreeDev(ref _dQ8Q); FreeDev(ref _dQ8DS);
        }
        finally
        {
            _gpu.Dispose();
            _gpu = null;
        }
    }
}
