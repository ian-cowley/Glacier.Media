namespace Glacier.Media.Video.Ltx2;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;

public sealed unsafe partial class Ltx2DiT
{
    private sealed class GpuWorkspace : IDisposable
    {
        private readonly MediaGpuRuntime _gpu;
        public int VideoCap;
        public int AudioCap;
        public int VTxtCap;
        public int ATxtCap;

        public IntPtr DVX, DVY, DVQ, DVK, DVV, DVAttn, DVFfn, DVTxt;
        public IntPtr DAX, DAY, DAQ, DAK, DAV, DAAttn, DAFfn, DATxt;
        public IntPtr DCmVQ, DCmAK, DCmAV, DCmVAttn, DCmAQ, DCmVK, DCmVV, DCmAAttn;
        public IntPtr DOnesV, DOnesA, DVModShifted, DAModShifted;

        public GpuWorkspace(MediaGpuRuntime gpu) => _gpu = gpu;

        public void Ensure(int vTokens, int aFrames, int vTxtTokens, int aTxtTokens, Ltx2TransformerConfig cfg)
        {
            int vDim = cfg.VideoDim;
            int aDim = cfg.AudioDim;

            if (DOnesV == IntPtr.Zero)
            {
                DOnesV = AllocOnes(vDim);
                DOnesA = AllocOnes(aDim);
                DVModShifted = _gpu.AllocateDevice((nuint)(6 * vDim * sizeof(float)));
                DAModShifted = _gpu.AllocateDevice((nuint)(6 * aDim * sizeof(float)));
            }

            if (vTokens > VideoCap)
            {
                FreeVideo();
                VideoCap = vTokens;
                DVX = AllocF32(vTokens * vDim);
                DVY = AllocF32(vTokens * vDim);
                DVQ = AllocF32(vTokens * vDim);
                DVK = AllocF32(vTokens * vDim);
                DVV = AllocF32(vTokens * vDim);
                DVAttn = AllocF32(vTokens * vDim);
                DVFfn = AllocF32(vTokens * cfg.VideoFfnDim);
                DCmVQ = AllocF32(vTokens * aDim);
                DCmVAttn = AllocF32(vTokens * aDim);
                DCmVK = AllocF32(vTokens * aDim);
                DCmVV = AllocF32(vTokens * aDim);
            }

            if (aFrames > AudioCap)
            {
                FreeAudio();
                AudioCap = aFrames;
                DAX = AllocF32(aFrames * aDim);
                DAY = AllocF32(aFrames * aDim);
                DAQ = AllocF32(aFrames * aDim);
                DAK = AllocF32(aFrames * aDim);
                DAV = AllocF32(aFrames * aDim);
                DAAttn = AllocF32(aFrames * aDim);
                DAFfn = AllocF32(aFrames * cfg.AudioFfnDim);
                DCmAK = AllocF32(aFrames * aDim);
                DCmAV = AllocF32(aFrames * aDim);
                DCmAQ = AllocF32(aFrames * aDim);
                DCmAAttn = AllocF32(aFrames * aDim);
            }

            if (vTxtTokens > VTxtCap)
            {
                FreePtr(ref DVTxt);
                VTxtCap = vTxtTokens;
                DVTxt = AllocF32(Math.Max(1, vTxtTokens) * cfg.CrossAttentionDim);
            }

            if (aTxtTokens > ATxtCap)
            {
                FreePtr(ref DATxt);
                ATxtCap = aTxtTokens;
                DATxt = AllocF32(Math.Max(1, aTxtTokens) * cfg.AudioCrossAttentionDim);
            }
        }

        private IntPtr AllocF32(int count) => _gpu.AllocateDevice((nuint)checked((long)count * sizeof(float)));

        private IntPtr AllocOnes(int count)
        {
            var ones = new float[count];
            Array.Fill(ones, 1f);
            IntPtr ptr = AllocF32(count);
            fixed (float* p = ones)
                _gpu.CopyToDevice(ptr, (IntPtr)p, (nuint)(count * sizeof(float)));
            return ptr;
        }

        private void FreePtr(ref IntPtr ptr)
        {
            if (ptr != IntPtr.Zero)
            {
                _gpu.FreeDevice(ptr);
                ptr = IntPtr.Zero;
            }
        }

        private void FreeVideo()
        {
            FreePtr(ref DVX); FreePtr(ref DVY); FreePtr(ref DVQ); FreePtr(ref DVK);
            FreePtr(ref DVV); FreePtr(ref DVAttn); FreePtr(ref DVFfn);
            FreePtr(ref DCmVQ); FreePtr(ref DCmVAttn); FreePtr(ref DCmVK); FreePtr(ref DCmVV);
        }

        private void FreeAudio()
        {
            FreePtr(ref DAX); FreePtr(ref DAY); FreePtr(ref DAQ); FreePtr(ref DAK);
            FreePtr(ref DAV); FreePtr(ref DAAttn); FreePtr(ref DAFfn);
            FreePtr(ref DCmAK); FreePtr(ref DCmAV); FreePtr(ref DCmAQ); FreePtr(ref DCmAAttn);
        }

        public void Dispose()
        {
            FreeVideo();
            FreeAudio();
            FreePtr(ref DVTxt);
            FreePtr(ref DATxt);
            FreePtr(ref DOnesV);
            FreePtr(ref DOnesA);
            FreePtr(ref DVModShifted);
            FreePtr(ref DAModShifted);
        }
    }

    private void TryInitGpu(MediaDevicePreference preference)
    {
        if (preference == MediaDevicePreference.Cpu)
            return;

        MediaGpuRuntime? gpu = null;
        AsyncBlockStreamer? streamer = null;
        try
        {
            gpu = MediaGpuRuntime.TryAcquire(preference);
            if (gpu == null)
                return;

            GgufType gType = Ltx2WeightQuantizer.ToGgufType(WeightPrecision);
            if (!gpu.SupportsGpuMatMul(gType))
            {
                gpu.Dispose();
                return;
            }

            IntPtr fnAttnBi = gpu.GetFunction("attention_bidirectional_batch");
            IntPtr fnAttnCross = gpu.GetFunction("attention_cross_batch");
            IntPtr fnGelu = gpu.GetFunction("flux_gelu_kernel");
            IntPtr fnRms = gpu.GetFunction("rms_norm_batch");
            IntPtr fnAdaLn = gpu.GetFunction("flux_adaln_kernel");
            IntPtr fnResGated = gpu.GetFunction("flux_residual_gated");
            IntPtr fnVecAdd = gpu.GetFunction("vec_add_kernel");

            // 2-slot ping-pong VRAM ring bounds resident DiT weight memory to 2 * BlockSlabBytes
            streamer = new AsyncBlockStreamer(gpu, (nuint)BlockLayout.TotalBytes, usePinnedStaging: false);

            _gpu = gpu;
            _streamer = streamer;
            _fnAttnBidirectional = fnAttnBi;
            _fnAttnCross = fnAttnCross;
            _fnGelu = fnGelu;
            _fnRmsNorm = fnRms;
            _fnAdaLn = fnAdaLn;
            _fnResidualGated = fnResGated;
            _fnVecAdd = fnVecAdd;
            _gpuWs = new GpuWorkspace(gpu);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Ltx2DiT] GPU init skipped ({ex.Message}); running on CPU SIMD.", ex);
            streamer?.Dispose();
            gpu?.Dispose();
        }
    }

    private void ExecuteBlocksGpu(
        float[] vX, int vTokens,
        float[] aX, int aFrames,
        float[] vTxt, int numVTxt,
        float[] aTxt, int numATxt,
        float timeBias)
    {
        MediaGpuRuntime gpu = _gpu!;
        AsyncBlockStreamer streamer = _streamer!;
        GpuWorkspace ws = _gpuWs!;
        GgufType wType = Ltx2WeightQuantizer.ToGgufType(WeightPrecision);

        ws.Ensure(vTokens, aFrames, numVTxt, numATxt, Config);

        int vDim = Config.VideoDim;
        int aDim = Config.AudioDim;
        int vHeads = Config.NumAttentionHeads;
        int vHeadDim = Config.AttentionHeadDim;
        int aHeads = Config.AudioNumAttentionHeads;
        int aHeadDim = Config.AudioAttentionHeadDim;
        float vScale = 1f / MathF.Sqrt(vHeadDim);
        float aScale = 1f / MathF.Sqrt(aHeadDim);

        // Scratch host buffers for split FP64 RoPE and AdaLN timeBias addition
        var vQkHost = new float[vTokens * vDim];
        var aQkHost = new float[aFrames * aDim];
        var vModHost = new float[6 * vDim];
        var aModHost = new float[6 * aDim];

        fixed (float* pVX = vX)
        fixed (float* pAX = aX)
        fixed (float* pVTxt = vTxt)
        fixed (float* pATxt = aTxt)
        {
            gpu.CopyToDevice(ws.DVX, (IntPtr)pVX, (nuint)(vTokens * vDim * sizeof(float)));
            gpu.CopyToDevice(ws.DAX, (IntPtr)pAX, (nuint)(aFrames * aDim * sizeof(float)));
            if (numVTxt > 0)
                gpu.CopyToDevice(ws.DVTxt, (IntPtr)pVTxt, (nuint)(vTxt.Length * sizeof(float)));
            if (numATxt > 0)
                gpu.CopyToDevice(ws.DATxt, (IntPtr)pATxt, (nuint)(aTxt.Length * sizeof(float)));
        }

        // Stream all blocks through the 2-slot ping-pong VRAM ring (DMA block b+1 || compute block b)
        streamer.StreamBlocks(_blockSlabs, (blockIndex, dSlab, stream) =>
        {
            // Prepare AdaLN scale/shift vectors with timeBias on host (tiny FP32 copy)
            ReadOnlySpan<float> vModSrc = SliceF32(_blockSlabs[blockIndex], BlockLayout.VScaleShift);
            ReadOnlySpan<float> aModSrc = SliceF32(_blockSlabs[blockIndex], BlockLayout.AScaleShift);
            vModSrc.CopyTo(vModHost);
            aModSrc.CopyTo(aModHost);
            for (int i = 0; i < vDim; i++)
            {
                vModHost[vDim + i] += timeBias;
                vModHost[4 * vDim + i] += timeBias;
            }
            for (int i = 0; i < aDim; i++)
            {
                aModHost[aDim + i] += timeBias;
                aModHost[4 * aDim + i] += timeBias;
            }
            fixed (float* pVm = vModHost)
            fixed (float* pAm = aModHost)
            {
                gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(ws.DVModShifted, (IntPtr)pVm, (nuint)(vModHost.Length * sizeof(float)), stream), "HtoD(vMod)");
                gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(ws.DAModShifted, (IntPtr)pAm, (nuint)(aModHost.Length * sizeof(float)), stream), "HtoD(aMod)");
            }

            nint vSliceBytes = vDim * sizeof(float);
            nint aSliceBytes = aDim * sizeof(float);

            IntPtr Ptr(Ltx2SlabTensorSlice s) => dSlab + s.Offset;

            // 1a. Video Self-Attention
            LaunchAdaLn(gpu, stream, ws.DVX, ws.DVY, ws.DVModShifted, ws.DVModShifted + vSliceBytes, vTokens, vDim);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1Q_W), Ptr(BlockLayout.VAttn1Q_B), ws.DVY, ws.DVQ, BlockLayout.VAttn1Q_W.Cols, BlockLayout.VAttn1Q_W.Rows, vTokens, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1K_W), Ptr(BlockLayout.VAttn1K_B), ws.DVY, ws.DVK, BlockLayout.VAttn1K_W.Cols, BlockLayout.VAttn1K_W.Rows, vTokens, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1V_W), Ptr(BlockLayout.VAttn1V_B), ws.DVY, ws.DVV, BlockLayout.VAttn1V_W.Cols, BlockLayout.VAttn1V_W.Rows, vTokens, stream: stream);
            LaunchRmsNorm(gpu, stream, ws.DVQ, Ptr(BlockLayout.VAttn1NormQ), ws.DVQ, vDim, vTokens, Config.NormEps);
            LaunchRmsNorm(gpu, stream, ws.DVK, Ptr(BlockLayout.VAttn1NormK), ws.DVK, vDim, vTokens, Config.NormEps);
            ApplySplitRoPEViaHost(gpu, stream, ws.DVQ, vQkHost, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim);
            ApplySplitRoPEViaHost(gpu, stream, ws.DVK, vQkHost, _vRopeCos, _vRopeSin, vTokens, vHeads, vHeadDim);
            LaunchAttnBi(gpu, stream, ws.DVQ, ws.DVK, ws.DVV, ws.DVAttn, vHeads, vHeadDim, vTokens, vScale);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn1O_W), Ptr(BlockLayout.VAttn1O_B), ws.DVAttn, ws.DVY, BlockLayout.VAttn1O_W.Cols, BlockLayout.VAttn1O_W.Rows, vTokens, stream: stream);
            LaunchResidualGated(gpu, stream, ws.DVX, ws.DVY, ws.DVModShifted + 2 * vSliceBytes, vTokens * vDim, vDim);

            // 1b. Audio Self-Attention
            LaunchAdaLn(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted, ws.DAModShifted + aSliceBytes, aFrames, aDim);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1Q_W), Ptr(BlockLayout.AAttn1Q_B), ws.DAY, ws.DAQ, BlockLayout.AAttn1Q_W.Cols, BlockLayout.AAttn1Q_W.Rows, aFrames, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1K_W), Ptr(BlockLayout.AAttn1K_B), ws.DAY, ws.DAK, BlockLayout.AAttn1K_W.Cols, BlockLayout.AAttn1K_W.Rows, aFrames, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1V_W), Ptr(BlockLayout.AAttn1V_B), ws.DAY, ws.DAV, BlockLayout.AAttn1V_W.Cols, BlockLayout.AAttn1V_W.Rows, aFrames, stream: stream);
            LaunchRmsNorm(gpu, stream, ws.DAQ, Ptr(BlockLayout.AAttn1NormQ), ws.DAQ, aDim, aFrames, Config.NormEps);
            LaunchRmsNorm(gpu, stream, ws.DAK, Ptr(BlockLayout.AAttn1NormK), ws.DAK, aDim, aFrames, Config.NormEps);
            ApplySplitRoPEViaHost(gpu, stream, ws.DAQ, aQkHost, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
            ApplySplitRoPEViaHost(gpu, stream, ws.DAK, aQkHost, _aRopeCos, _aRopeSin, aFrames, aHeads, aHeadDim);
            LaunchAttnBi(gpu, stream, ws.DAQ, ws.DAK, ws.DAV, ws.DAAttn, aHeads, aHeadDim, aFrames, aScale);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn1O_W), Ptr(BlockLayout.AAttn1O_B), ws.DAAttn, ws.DAY, BlockLayout.AAttn1O_W.Cols, BlockLayout.AAttn1O_W.Rows, aFrames, stream: stream);
            LaunchResidualGated(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted + 2 * aSliceBytes, aFrames * aDim, aDim);

            // 2a. Video Text Cross-Attention
            if (numVTxt > 0)
            {
                LaunchRmsNorm(gpu, stream, ws.DVX, ws.DOnesV, ws.DVY, vDim, vTokens, Config.NormEps);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2Q_W), Ptr(BlockLayout.VAttn2Q_B), ws.DVY, ws.DVQ, BlockLayout.VAttn2Q_W.Cols, BlockLayout.VAttn2Q_W.Rows, vTokens, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2K_W), Ptr(BlockLayout.VAttn2K_B), ws.DVTxt, ws.DVK, BlockLayout.VAttn2K_W.Cols, BlockLayout.VAttn2K_W.Rows, numVTxt, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2V_W), Ptr(BlockLayout.VAttn2V_B), ws.DVTxt, ws.DVV, BlockLayout.VAttn2V_W.Cols, BlockLayout.VAttn2V_W.Rows, numVTxt, stream: stream);
                LaunchRmsNorm(gpu, stream, ws.DVQ, Ptr(BlockLayout.VAttn2NormQ), ws.DVQ, vDim, vTokens, Config.NormEps);
                LaunchRmsNorm(gpu, stream, ws.DVK, Ptr(BlockLayout.VAttn2NormK), ws.DVK, vDim, numVTxt, Config.NormEps);
                LaunchAttnCross(gpu, stream, ws.DVQ, ws.DVK, ws.DVV, ws.DVAttn, vHeads, vHeadDim, vTokens, numVTxt, vScale);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VAttn2O_W), Ptr(BlockLayout.VAttn2O_B), ws.DVAttn, ws.DVY, BlockLayout.VAttn2O_W.Cols, BlockLayout.VAttn2O_W.Rows, vTokens, stream: stream);
                LaunchVecAdd(gpu, stream, ws.DVX, ws.DVY, vTokens * vDim);
            }

            // 2b. Audio Text Cross-Attention
            if (numATxt > 0)
            {
                LaunchRmsNorm(gpu, stream, ws.DAX, ws.DOnesA, ws.DAY, aDim, aFrames, Config.NormEps);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2Q_W), Ptr(BlockLayout.AAttn2Q_B), ws.DAY, ws.DAQ, BlockLayout.AAttn2Q_W.Cols, BlockLayout.AAttn2Q_W.Rows, aFrames, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2K_W), Ptr(BlockLayout.AAttn2K_B), ws.DATxt, ws.DAK, BlockLayout.AAttn2K_W.Cols, BlockLayout.AAttn2K_W.Rows, numATxt, stream: stream);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2V_W), Ptr(BlockLayout.AAttn2V_B), ws.DATxt, ws.DAV, BlockLayout.AAttn2V_W.Cols, BlockLayout.AAttn2V_W.Rows, numATxt, stream: stream);
                LaunchRmsNorm(gpu, stream, ws.DAQ, Ptr(BlockLayout.AAttn2NormQ), ws.DAQ, aDim, aFrames, Config.NormEps);
                LaunchRmsNorm(gpu, stream, ws.DAK, Ptr(BlockLayout.AAttn2NormK), ws.DAK, aDim, numATxt, Config.NormEps);
                LaunchAttnCross(gpu, stream, ws.DAQ, ws.DAK, ws.DAV, ws.DAAttn, aHeads, aHeadDim, aFrames, numATxt, aScale);
                gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AAttn2O_W), Ptr(BlockLayout.AAttn2O_B), ws.DAAttn, ws.DAY, BlockLayout.AAttn2O_W.Cols, BlockLayout.AAttn2O_W.Rows, aFrames, stream: stream);
                LaunchVecAdd(gpu, stream, ws.DAX, ws.DAY, aFrames * aDim);
            }

            // 3. Bidirectional Audio <-> Video Cross-Modal Attention
            LaunchRmsNorm(gpu, stream, ws.DVX, ws.DOnesV, ws.DVY, vDim, vTokens, Config.NormEps);
            LaunchRmsNorm(gpu, stream, ws.DAX, ws.DOnesA, ws.DAY, aDim, aFrames, Config.NormEps);

            // Audio -> Video
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VQ_W), Ptr(BlockLayout.A2VQ_B), ws.DVY, ws.DCmVQ, BlockLayout.A2VQ_W.Cols, BlockLayout.A2VQ_W.Rows, vTokens, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VK_W), Ptr(BlockLayout.A2VK_B), ws.DAY, ws.DCmAK, BlockLayout.A2VK_W.Cols, BlockLayout.A2VK_W.Rows, aFrames, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VV_W), Ptr(BlockLayout.A2VV_B), ws.DAY, ws.DCmAV, BlockLayout.A2VV_W.Cols, BlockLayout.A2VV_W.Rows, aFrames, stream: stream);
            LaunchRmsNorm(gpu, stream, ws.DCmVQ, Ptr(BlockLayout.A2VNormQ), ws.DCmVQ, aDim, vTokens, Config.NormEps);
            LaunchRmsNorm(gpu, stream, ws.DCmAK, Ptr(BlockLayout.A2VNormK), ws.DCmAK, aDim, aFrames, Config.NormEps);
            LaunchAttnCross(gpu, stream, ws.DCmVQ, ws.DCmAK, ws.DCmAV, ws.DCmVAttn, aHeads, aHeadDim, vTokens, aFrames, aScale);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.A2VO_W), Ptr(BlockLayout.A2VO_B), ws.DCmVAttn, ws.DVQ, BlockLayout.A2VO_W.Cols, BlockLayout.A2VO_W.Rows, vTokens, stream: stream);

            // Video -> Audio
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AQ_W), Ptr(BlockLayout.V2AQ_B), ws.DAY, ws.DCmAQ, BlockLayout.V2AQ_W.Cols, BlockLayout.V2AQ_W.Rows, aFrames, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AK_W), Ptr(BlockLayout.V2AK_B), ws.DVY, ws.DCmVK, BlockLayout.V2AK_W.Cols, BlockLayout.V2AK_W.Rows, vTokens, stream: stream);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AV_W), Ptr(BlockLayout.V2AV_B), ws.DVY, ws.DCmVV, BlockLayout.V2AV_W.Cols, BlockLayout.V2AV_W.Rows, vTokens, stream: stream);
            LaunchRmsNorm(gpu, stream, ws.DCmAQ, Ptr(BlockLayout.V2ANormQ), ws.DCmAQ, aDim, aFrames, Config.NormEps);
            LaunchRmsNorm(gpu, stream, ws.DCmVK, Ptr(BlockLayout.V2ANormK), ws.DCmVK, aDim, vTokens, Config.NormEps);
            LaunchAttnCross(gpu, stream, ws.DCmAQ, ws.DCmVK, ws.DCmVV, ws.DCmAAttn, aHeads, aHeadDim, aFrames, vTokens, aScale);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.V2AO_W), Ptr(BlockLayout.V2AO_B), ws.DCmAAttn, ws.DAQ, BlockLayout.V2AO_W.Cols, BlockLayout.V2AO_W.Rows, aFrames, stream: stream);

            LaunchVecAdd(gpu, stream, ws.DVX, ws.DVQ, vTokens * vDim);
            LaunchVecAdd(gpu, stream, ws.DAX, ws.DAQ, aFrames * aDim);

            // 4a. Video FFN
            LaunchAdaLn(gpu, stream, ws.DVX, ws.DVY, ws.DVModShifted + 3 * vSliceBytes, ws.DVModShifted + 4 * vSliceBytes, vTokens, vDim);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VFf0_W), Ptr(BlockLayout.VFf0_B), ws.DVY, ws.DVFfn, BlockLayout.VFf0_W.Cols, BlockLayout.VFf0_W.Rows, vTokens, stream: stream);
            LaunchGelu(gpu, stream, ws.DVFfn, vTokens * Config.VideoFfnDim);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.VFf2_W), Ptr(BlockLayout.VFf2_B), ws.DVFfn, ws.DVY, BlockLayout.VFf2_W.Cols, BlockLayout.VFf2_W.Rows, vTokens, stream: stream);
            LaunchResidualGated(gpu, stream, ws.DVX, ws.DVY, ws.DVModShifted + 5 * vSliceBytes, vTokens * vDim, vDim);

            // 4b. Audio FFN
            LaunchAdaLn(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted + 3 * aSliceBytes, ws.DAModShifted + 4 * aSliceBytes, aFrames, aDim);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AFf0_W), Ptr(BlockLayout.AFf0_B), ws.DAY, ws.DAFfn, BlockLayout.AFf0_W.Cols, BlockLayout.AFf0_W.Rows, aFrames, stream: stream);
            LaunchGelu(gpu, stream, ws.DAFfn, aFrames * Config.AudioFfnDim);
            gpu.LaunchMatMulBatch(wType, Ptr(BlockLayout.AFf2_W), Ptr(BlockLayout.AFf2_B), ws.DAFfn, ws.DAY, BlockLayout.AFf2_W.Cols, BlockLayout.AFf2_W.Rows, aFrames, stream: stream);
            LaunchResidualGated(gpu, stream, ws.DAX, ws.DAY, ws.DAModShifted + 5 * aSliceBytes, aFrames * aDim, aDim);
        });

        fixed (float* pVX = vX)
        fixed (float* pAX = aX)
        {
            gpu.CopyToHost((IntPtr)pVX, ws.DVX, (nuint)(vTokens * vDim * sizeof(float)));
            gpu.CopyToHost((IntPtr)pAX, ws.DAX, (nuint)(aFrames * aDim * sizeof(float)));
        }
    }

    private static void ApplySplitRoPEViaHost(
        MediaGpuRuntime gpu,
        IntPtr stream,
        IntPtr dQk,
        float[] hostBuf,
        float[] cos,
        float[] sin,
        int tokens,
        int heads,
        int headDim)
    {
        nuint bytes = (nuint)(tokens * heads * headDim * sizeof(float));
        gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "Sync(before split RoPE)");
        fixed (float* p = hostBuf)
        {
            gpu.CopyToHost((IntPtr)p, dQk, bytes);
            Ltx2RoPE.ApplySplitRoPECpu(hostBuf.AsSpan(0, tokens * heads * headDim), cos, sin, tokens, heads, headDim);
            gpu.CopyToDevice(dQk, (IntPtr)p, bytes);
        }
    }

    private void LaunchAdaLn(MediaGpuRuntime gpu, IntPtr stream, IntPtr dSrc, IntPtr dDst, IntPtr dShift, IntPtr dScale, int tokens, int dim)
    {
        int t = tokens, d = dim;
        void** a = stackalloc void*[6];
        a[0] = &dSrc; a[1] = &dDst; a[2] = &dShift; a[3] = &dScale; a[4] = &t; a[5] = &d;
        gpu.LaunchKernel(_fnAdaLn, (uint)tokens, 1, 1, 128, 1, 1, 0, stream, (IntPtr)a, "flux_adaln_kernel");
    }

    private void LaunchRmsNorm(MediaGpuRuntime gpu, IntPtr stream, IntPtr dX, IntPtr dW, IntPtr dDst, int size, int tokens, float eps)
    {
        int s = size; float e = eps;
        void** a = stackalloc void*[5];
        a[0] = &dX; a[1] = &dW; a[2] = &dDst; a[3] = &s; a[4] = &e;
        gpu.LaunchKernel(_fnRmsNorm, (uint)tokens, 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "rms_norm_batch");
    }

    private void LaunchAttnBi(MediaGpuRuntime gpu, IntPtr stream, IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int heads, int headDim, int tokens, float scale)
    {
        int h = heads, hd = headDim, t = tokens; float sc = scale;
        void** a = stackalloc void*[8];
        a[0] = &dQ; a[1] = &dK; a[2] = &dV; a[3] = &dOut; a[4] = &h; a[5] = &hd; a[6] = &t; a[7] = &sc;
        gpu.LaunchKernel(_fnAttnBidirectional, (uint)heads, (uint)tokens, 1, 128, 1, 1, 0, stream, (IntPtr)a, "attention_bidirectional_batch");
    }

    private void LaunchAttnCross(MediaGpuRuntime gpu, IntPtr stream, IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int heads, int headDim, int qTokens, int kvTokens, float scale)
    {
        int h = heads, hd = headDim, qt = qTokens, kt = kvTokens; float sc = scale;
        void** a = stackalloc void*[9];
        a[0] = &dQ; a[1] = &dK; a[2] = &dV; a[3] = &dOut; a[4] = &h; a[5] = &hd; a[6] = &qt; a[7] = &kt; a[8] = &sc;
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
        _gpuWs?.Dispose();
        _gpuWs = null;
        _streamer?.Dispose();
        _streamer = null;
        _gpu?.Dispose();
        _gpu = null;
    }
}
