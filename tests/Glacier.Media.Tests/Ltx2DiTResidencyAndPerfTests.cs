namespace Glacier.Media.Tests;

using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

[Collection("Ltx2ResidencySequential")]
public sealed class Ltx2DiTResidencyAndPerfTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2DiTResidencyAndPerfTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void ComputeMaxResidentBlockCount_RespectsZeroRingAndPartialBoundaries()
    {
        const nuint blockBytes = 256u * 1024u * 1024u; // 256 MiB

        // Exact fit for all 8 blocks with zero ring
        Assert.Equal(8, AsyncBlockStreamer.ComputeMaxResidentBlockCount(8, blockBytes, 8UL * blockBytes, allowZeroRingWhenFull: true));

        // 7.5 blocks available -> cannot fit 8; must reserve 2 ring slots -> 5 resident blocks
        Assert.Equal(5, AsyncBlockStreamer.ComputeMaxResidentBlockCount(8, blockBytes, 7UL * blockBytes + (blockBytes / 2), allowZeroRingWhenFull: true));

        // When zero-ring is disallowed, even 10 blocks available leaves at most total-1 resident
        Assert.Equal(7, AsyncBlockStreamer.ComputeMaxResidentBlockCount(8, blockBytes, 10UL * blockBytes, allowZeroRingWhenFull: false));

        // Exactly 2 blocks available -> only enough for ring, 0 resident
        Assert.Equal(0, AsyncBlockStreamer.ComputeMaxResidentBlockCount(8, blockBytes, 2UL * blockBytes, allowZeroRingWhenFull: true));

        // Less than 2 blocks available -> 0 resident
        Assert.Equal(0, AsyncBlockStreamer.ComputeMaxResidentBlockCount(8, blockBytes, blockBytes, allowZeroRingWhenFull: true));
        Assert.Equal(0, AsyncBlockStreamer.ComputeMaxResidentBlockCount(8, blockBytes, 0, allowZeroRingWhenFull: true));
        Assert.Equal(0, AsyncBlockStreamer.ComputeMaxResidentBlockCount(0, blockBytes, 10UL * blockBytes, allowZeroRingWhenFull: true));
    }

    [CudaFact(requireModel: false)]
    public void AsyncBlockStreamer_HybridResidency_ZeroPartialFullAndRelease_Cuda()
        => VerifyHybridResidency(MediaDevicePreference.Cuda, "Cuda");

    [HipFact]
    public void AsyncBlockStreamer_HybridResidency_ZeroPartialFullAndRelease_Hip()
        => VerifyHybridResidency(MediaDevicePreference.Hip, "Hip");

    private unsafe void VerifyHybridResidency(MediaDevicePreference pref, string label)
    {
        using var gpu = MediaGpuRuntime.TryAcquire(pref);
        Assert.NotNull(gpu);

        const int blockCount = 7; // Odd total to stress odd/even ring slot alignment
        const int elems = 4096;
        const int blockBytes = elems * sizeof(float);
        var hostBlocks = new byte[blockCount][];
        var expected = new float[elems];
        var rng = new Random(2026);
        for (int b = 0; b < blockCount; b++)
        {
            hostBlocks[b] = new byte[blockBytes];
            var fSpan = MemoryMarshal.Cast<byte, float>(hostBlocks[b].AsSpan());
            for (int i = 0; i < elems; i++)
            {
                float v = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.5);
                fSpan[i] = v;
                expected[i] += v;
            }
        }

        IntPtr fnAdd = gpu.GetFunction("vec_add_kernel");

        // Test 0-resident, odd partial (3), even partial (4), tail-of-1 (6), and full (7, zero-ring)
        foreach (int pinTarget in new[] { 0, 3, 4, 6, 7 })
        {
            using var streamer = new AsyncBlockStreamer(gpu, (nuint)blockBytes, usePinnedStaging: true, allocateStreamSlots: false);
            var handles = new GCHandle[blockCount];
            try
            {
                for (int i = 0; i < blockCount; i++)
                    handles[i] = GCHandle.Alloc(hostBlocks[i], GCHandleType.Pinned);

                int pinned = streamer.PinResidentBlocks(
                    pinTarget,
                    b => (handles[b].AddrOfPinnedObject(), (nuint)blockBytes),
                    totalBlockCount: blockCount,
                    releaseStreamSlotsIfAllResident: true);
                Assert.Equal(pinTarget, pinned);

                if (pinTarget == blockCount)
                {
                    Assert.Equal(0UL, streamer.StreamRingVramBytes);
                    Assert.False(streamer.AreStreamSlotsAllocated);
                    Assert.Equal((ulong)blockCount * blockBytes, streamer.PeakResidentVramBytes);
                }
                else
                {
                    Assert.Equal((ulong)2 * blockBytes, streamer.StreamRingVramBytes);
                    Assert.True(streamer.AreStreamSlotsAllocated);
                    Assert.Equal((ulong)(pinTarget + 2) * blockBytes, streamer.PeakResidentVramBytes);
                }

                IntPtr dAcc = gpu.AllocateDevice((nuint)blockBytes);
                try
                {
                    gpu.Driver.Check(gpu.Driver.MemsetD8(dAcc, 0, (nuint)blockBytes), "MemsetD8");
                    streamer.StreamBlocks(
                        blockCount,
                        b => (handles[b].AddrOfPinnedObject(), (nuint)blockBytes),
                        (b, dSlab, stream) =>
                        {
                            IntPtr accPtr = dAcc;
                            int count = elems;
                            void** args = stackalloc void*[3];
                            args[0] = &accPtr;
                            args[1] = &dSlab;
                            args[2] = &count;
                            gpu.LaunchKernel(fnAdd, (uint)((elems + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "vec_add");
                        });

                    Assert.Equal(pinTarget, streamer.BlocksServedFromVram);
                    Assert.Equal(blockCount - pinTarget, streamer.BlocksStreamed);

                    var actual = new float[elems];
                    fixed (float* p = actual)
                        gpu.CopyToHost((IntPtr)p, dAcc, (nuint)blockBytes);
                    float maxDiff = MaxAbsDiff(expected, actual);
                    Assert.True(maxDiff <= 1e-5f, $"[{label}] pin={pinTarget}/{blockCount} maxDiff={maxDiff:E3}");

                    // Verify ReleaseResidentBlocks() cleanly falls back to ring streaming
                    if (pinTarget == blockCount)
                    {
                        streamer.ReleaseResidentBlocks();
                        Assert.Equal(0, streamer.ResidentBlockCount);
                        Assert.Equal(0UL, streamer.ResidentWeightVramBytes);
                        gpu.Driver.Check(gpu.Driver.MemsetD8(dAcc, 0, (nuint)blockBytes), "MemsetD8");
                        streamer.StreamBlocks(
                            blockCount,
                            b => (handles[b].AddrOfPinnedObject(), (nuint)blockBytes),
                            (b, dSlab, stream) =>
                            {
                                IntPtr accPtr = dAcc;
                                int count = elems;
                                void** args = stackalloc void*[3];
                                args[0] = &accPtr;
                                args[1] = &dSlab;
                                args[2] = &count;
                                gpu.LaunchKernel(fnAdd, (uint)((elems + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "vec_add");
                            });
                        Assert.True(streamer.AreStreamSlotsAllocated);
                        fixed (float* p = actual)
                            gpu.CopyToHost((IntPtr)p, dAcc, (nuint)blockBytes);
                        Assert.True(MaxAbsDiff(expected, actual) <= 1e-5f);
                    }
                }
                finally
                {
                    gpu.FreeDevice(dAcc);
                }
            }
            finally
            {
                for (int i = 0; i < handles.Length; i++)
                    if (handles[i].IsAllocated) handles[i].Free();
            }
        }
        _output.WriteLine($"[{label}] Hybrid residency 0/3/4/6/7 + release fallback verified (maxDiff <= 1e-5).");
    }

    [CudaFact(requireModel: false)]
    public void Ltx2DiT_ResidencyAndCudaGraphBitExactParity_Cuda()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 6, videoHeads: 8, videoHeadDim: 128, audioHeads: 8, audioHeadDim: 64, captionDim: 512, latentChannels: 16).Transformer;

        var vLat1 = MakeRamp(2 * 4 * 4 * cfg.InChannels, 0.1f);
        var aLat1 = MakeRamp(32 * cfg.AudioInChannels, -0.15f);
        var vCtx1 = MakeRamp(32 * cfg.CaptionChannels, 0.05f);
        var aCtx1 = MakeRamp(32 * cfg.CaptionChannels, 0.08f);

        var vLat2 = MakeRamp(2 * 4 * 4 * cfg.InChannels, -0.07f);
        var aLat2 = MakeRamp(32 * cfg.AudioInChannels, 0.12f);
        var vCtx2 = MakeRamp(32 * cfg.CaptionChannels, -0.06f);
        var aCtx2 = MakeRamp(32 * cfg.CaptionChannels, 0.04f);

        string? prevNoRes = Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_VRAM_RESIDENCY");
        string? prevMaxRes = Environment.GetEnvironmentVariable("GLACIER_LTX2_MAX_RESIDENT_BLOCKS");
        string? prevNoGraph = Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPH");
        try
        {
            foreach (var precision in new[] { Ltx2WeightPrecision.Q8_0, Ltx2WeightPrecision.Q4_K })
            {
                using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 91, precision, MediaDevicePreference.Cpu);
                var cpuV1 = new float[vLat1.Length]; var cpuA1 = new float[aLat1.Length];
                var cpuV2 = new float[vLat2.Length]; var cpuA2 = new float[aLat2.Length];
                cpuDit.PredictVelocity(vLat1, 2, 4, 4, aLat1, 32, 0.725f, vCtx1, 32, aCtx1, 32, cpuV1, cpuA1);
                cpuDit.PredictVelocity(vLat2, 2, 4, 4, aLat2, 32, 0.3125f, vCtx2, 32, aCtx2, 32, cpuV2, cpuA2);

                // Modes: 0-residency, odd partial residency (3/6), full residency (6/6)
                foreach (var mode in new[] { (Name: "zero", NoRes: true, MaxBlocks: 0, ExpectedRes: 0),
                                             (Name: "partial3", NoRes: false, MaxBlocks: 3, ExpectedRes: 3),
                                             (Name: "full6", NoRes: false, MaxBlocks: 6, ExpectedRes: 6) })
                {
                    Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_VRAM_RESIDENCY", mode.NoRes ? "1" : null);
                    Environment.SetEnvironmentVariable("GLACIER_LTX2_MAX_RESIDENT_BLOCKS", mode.NoRes ? null : mode.MaxBlocks.ToString());

                    float[]? noGraphV2 = null, noGraphA2 = null;
                    float[]? graphV2 = null, graphA2 = null;

                    foreach (bool disableGraph in new[] { true, false })
                    {
                        Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPH", disableGraph ? "1" : null);
                        using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 91, precision, MediaDevicePreference.Cuda);
                        Assert.True(gpuDit.IsGpuAccelerated);
                        Assert.Equal(!disableGraph, gpuDit.IsCudaGraphEnabled);

                        var gpuV1 = new float[vLat1.Length]; var gpuA1 = new float[aLat1.Length];
                        var gpuV2 = new float[vLat2.Length]; var gpuA2 = new float[aLat2.Length];

                        gpuDit.PredictVelocity(vLat1, 2, 4, 4, aLat1, 32, 0.725f, vCtx1, 32, aCtx1, 32, gpuV1, gpuA1);
                        Assert.Equal(mode.ExpectedRes, gpuDit.ResidentBlockCount);
                        Assert.Equal(mode.ExpectedRes, gpuDit.BlocksServedFromVram);
                        Assert.Equal(6 - mode.ExpectedRes, gpuDit.BlocksStreamedOverPcie);

                        gpuDit.PredictVelocity(vLat2, 2, 4, 4, aLat2, 32, 0.3125f, vCtx2, 32, aCtx2, 32, gpuV2, gpuA2);
                        Assert.Equal(mode.ExpectedRes * 2, gpuDit.BlocksServedFromVram);
                        Assert.Equal((6 - mode.ExpectedRes) * 2, gpuDit.BlocksStreamedOverPcie);

                        double cosV1 = Cosine(cpuV1, gpuV1), cosA1 = Cosine(cpuA1, gpuA1);
                        double cosV2 = Cosine(cpuV2, gpuV2), cosA2 = Cosine(cpuA2, gpuA2);
                        Assert.True(cosV1 >= 0.999, $"[{precision} {mode.Name} graph={!disableGraph}] step1 V cos={cosV1:F6}");
                        Assert.True(cosA1 >= 0.999, $"[{precision} {mode.Name} graph={!disableGraph}] step1 A cos={cosA1:F6}");
                        Assert.True(cosV2 >= 0.999, $"[{precision} {mode.Name} graph={!disableGraph}] step2 V cos={cosV2:F6}");
                        Assert.True(cosA2 >= 0.999, $"[{precision} {mode.Name} graph={!disableGraph}] step2 A cos={cosA2:F6}");

                        if (disableGraph) { noGraphV2 = gpuV2; noGraphA2 = gpuA2; }
                        else { graphV2 = gpuV2; graphA2 = gpuA2; }

                        if (mode.ExpectedRes == 6 && !disableGraph)
                        {
                            // Verify ReleaseResidentVram() mid-run falls back to 2-slot streaming cleanly
                            gpuDit.ReleaseResidentVram();
                            Assert.Equal(0, gpuDit.ResidentBlockCount);
                            var postRelV = new float[vLat2.Length]; var postRelA = new float[aLat2.Length];
                            gpuDit.PredictVelocity(vLat2, 2, 4, 4, aLat2, 32, 0.3125f, vCtx2, 32, aCtx2, 32, postRelV, postRelA);
                            Assert.Equal(0.0f, MaxAbsDiff(gpuV2, postRelV));
                            Assert.Equal(0.0f, MaxAbsDiff(gpuA2, postRelA));
                        }
                    }

                    // Bit-exact CUDA Graph vs non-graph parity
                    float graphDiffV = MaxAbsDiff(noGraphV2!, graphV2!);
                    float graphDiffA = MaxAbsDiff(noGraphA2!, graphA2!);
                    _output.WriteLine($"[CUDA {precision} {mode.Name}] graph vs noGraph maxDiffV={graphDiffV:E3} maxDiffA={graphDiffA:E3}");
                    Assert.Equal(0.0f, graphDiffV);
                    Assert.Equal(0.0f, graphDiffA);
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_VRAM_RESIDENCY", prevNoRes);
            Environment.SetEnvironmentVariable("GLACIER_LTX2_MAX_RESIDENT_BLOCKS", prevMaxRes);
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPH", prevNoGraph);
        }
    }

    [CudaFact(requireModel: false)]
    public void Ltx2SlabCacheFile_HostRegisterAndResidency_EndToEnd_Cuda()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 6, videoHeads: 8, videoHeadDim: 128, audioHeads: 8, audioHeadDim: 64, captionDim: 512, latentChannels: 16).Transformer;
        string tmpFile = Path.Combine(Path.GetTempPath(), $"glacier_ltx2_res_{Guid.NewGuid():N}.ltx2q4k");

        string? prevNoRes = Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_VRAM_RESIDENCY");
        string? prevMaxRes = Environment.GetEnvironmentVariable("GLACIER_LTX2_MAX_RESIDENT_BLOCKS");
        string? prevNoReg = Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_HOST_REGISTER");
        try
        {
            using (var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 55, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Cpu))
                Ltx2SlabCacheFile.Save(tmpFile, cpuDit);

            var vLat = MakeRamp(2 * 4 * 4 * cfg.InChannels, 0.1f);
            var aLat = MakeRamp(32 * cfg.AudioInChannels, -0.15f);
            var vCtx = MakeRamp(32 * cfg.CaptionChannels, 0.05f);
            var aCtx = MakeRamp(32 * cfg.CaptionChannels, 0.08f);

            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_VRAM_RESIDENCY", null);
            Environment.SetEnvironmentVariable("GLACIER_LTX2_MAX_RESIDENT_BLOCKS", "3");
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_HOST_REGISTER", null);

            using var regDit = Ltx2DiT.LoadFromSlabCache(cfg, tmpFile, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Cuda);
            var regV = new float[vLat.Length]; var regA = new float[aLat.Length];
            regDit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, regV, regA);
            Assert.Equal(3, regDit.ResidentBlockCount);

            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_HOST_REGISTER", "1");
            using var stageDit = Ltx2DiT.LoadFromSlabCache(cfg, tmpFile, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Cuda);
            var stageV = new float[vLat.Length]; var stageA = new float[aLat.Length];
            stageDit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, stageV, stageA);
            Assert.Equal(0, stageDit.RegisteredHostRangeCount);

            Assert.Equal(0.0f, MaxAbsDiff(regV, stageV));
            Assert.Equal(0.0f, MaxAbsDiff(regA, stageA));
            _output.WriteLine($"[SlabCache CUDA] hostRegRanges={regDit.RegisteredHostRangeCount}, partial 3/6 bit-exact vs staging fallback.");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_VRAM_RESIDENCY", prevNoRes);
            Environment.SetEnvironmentVariable("GLACIER_LTX2_MAX_RESIDENT_BLOCKS", prevMaxRes);
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_HOST_REGISTER", prevNoReg);
            if (File.Exists(tmpFile)) File.Delete(tmpFile);
        }
    }

    [HipFact]
    public void Ltx2DiT_ApuGuardAndHipGraphBenchmark_Hip()
    {
        using var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Hip);
        Assert.NotNull(gpu);

        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 6, videoHeads: 8, videoHeadDim: 128, audioHeads: 8, audioHeadDim: 64, captionDim: 512, latentChannels: 16).Transformer;
        var vLat = MakeRamp(2 * 4 * 4 * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(32 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(32 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(32 * cfg.CaptionChannels, 0.08f);

        string? prevHipGraph = Environment.GetEnvironmentVariable("GLACIER_LTX2_HIP_GRAPH");
        string? prevForceApu = Environment.GetEnvironmentVariable("GLACIER_LTX2_FORCE_APU_RESIDENCY");
        try
        {
            using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 77, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Cpu);
            var cpuV = new float[vLat.Length]; var cpuA = new float[aLat.Length];
            cpuDit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, cpuV, cpuA);

            // Verify default APU guard keeps unified-RAM residency at 0 on integrated APUs.
            Environment.SetEnvironmentVariable("GLACIER_LTX2_FORCE_APU_RESIDENCY", null);
            Environment.SetEnvironmentVariable("GLACIER_LTX2_HIP_GRAPH", null);
            using var noGraphDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 77, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Hip);
            var ngV = new float[vLat.Length]; var ngA = new float[aLat.Length];
            noGraphDit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, ngV, ngA);
            if (gpu.IsIntegratedApu)
                Assert.Equal(0, noGraphDit.ResidentBlockCount);

            // Warmup & measure non-graph HIP
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < 4; i++)
                noGraphDit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, ngV, ngA);
            double noGraphMs = sw.Elapsed.TotalMilliseconds / 4.0;

            double cosNgV = Cosine(cpuV, ngV), cosNgA = Cosine(cpuA, ngA);
            Assert.True(cosNgV >= 0.999, $"HIP noGraph V cos={cosNgV:F6}");
            Assert.True(cosNgA >= 0.999, $"HIP noGraph A cos={cosNgA:F6}");

            // Measure opt-in HIP Graphs on same hardware
            Environment.SetEnvironmentVariable("GLACIER_LTX2_HIP_GRAPH", "1");
            using var graphDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 77, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Hip);
            var gV = new float[vLat.Length]; var gA = new float[aLat.Length];
            graphDit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, gV, gA);
            sw.Restart();
            for (int i = 0; i < 4; i++)
                graphDit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, gV, gA);
            double graphMs = sw.Elapsed.TotalMilliseconds / 4.0;

            double cosGV = Cosine(cpuV, gV), cosGA = Cosine(cpuA, gA);
            float gDiffV = MaxAbsDiff(ngV, gV), gDiffA = MaxAbsDiff(ngA, gA);
            _output.WriteLine($"[HIP {gpu.DeviceName} APU={gpu.IsIntegratedApu}] noGraph={noGraphMs:F2} ms | hipGraph={graphMs:F2} ms (active={graphDit.IsHipGraphEnabled}) | cosV={cosGV:F6} cosA={cosGA:F6} | graphDiffV={gDiffV:E3} graphDiffA={gDiffA:E3}");
            Assert.True(cosGV >= 0.999, $"HIP graph V cos={cosGV:F6}");
            Assert.True(cosGA >= 0.999, $"HIP graph A cos={cosGA:F6}");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_HIP_GRAPH", prevHipGraph);
            Environment.SetEnvironmentVariable("GLACIER_LTX2_FORCE_APU_RESIDENCY", prevForceApu);
        }
    }

    [CudaFact(requireModel: false)]
    public void AsyncBlockStreamer_BandwidthBenchmark_StagingVsHostRegisterVsResident_Cuda()
    {
        using var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda);
        Assert.NotNull(gpu);

        // 16 blocks x 64 MiB = 1 GiB total (safe on 8 GB RTX 4060 Laptop)
        const int blocks = 16;
        const int blockBytes = 64 * 1024 * 1024;
        string tmpFile = Path.Combine(Path.GetTempPath(), $"glacier_bw_{Guid.NewGuid():N}.bin");
        using var fs = new FileStream(tmpFile, FileMode.Create, FileAccess.ReadWrite, FileShare.None);
        fs.SetLength((long)blocks * blockBytes);
        fs.Flush();
        fs.Dispose();

        try
        {
            using var mmf = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(tmpFile, FileMode.Open, null, 0, System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
            using var acc = mmf.CreateViewAccessor(0, 0, System.IO.MemoryMappedFiles.MemoryMappedFileAccess.Read);
            unsafe
            {
                byte* ptr = null;
                acc.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
                try
                {
                    IntPtr basePtr = (IntPtr)ptr;
                    double Run(string name, bool pinnedStaging, bool hostReg, int pinCount)
                    {
                        using var s = new AsyncBlockStreamer(gpu, (nuint)blockBytes, usePinnedStaging: pinnedStaging, allocateStreamSlots: false);
                        if (pinCount > 0)
                            s.PinResidentBlocks(pinCount, b => (basePtr + b * blockBytes, (nuint)blockBytes), blocks, releaseStreamSlotsIfAllResident: true);
                        bool regOk = hostReg && pinCount < blocks && s.TryRegisterHostRange(basePtr + pinCount * blockBytes, (nuint)((blocks - pinCount) * blockBytes));
                        // Warmup pass
                        s.StreamBlocks(blocks, b => (basePtr + b * blockBytes, (nuint)blockBytes), (_, _, _) => { });
                        var sw = Stopwatch.StartNew();
                        const int iters = 3;
                        for (int i = 0; i < iters; i++)
                            s.StreamBlocks(blocks, b => (basePtr + b * blockBytes, (nuint)blockBytes), (_, _, _) => { });
                        double ms = sw.Elapsed.TotalMilliseconds / iters;
                        double effGbps = ((double)blocks * blockBytes / 1073741824.0) / Math.Max(1e-6, ms / 1000.0);
                        _output.WriteLine($"[BW {gpu.DeviceName}] {name}: {ms:F2} ms/pass ({effGbps:F2} GB/s effective) | res={s.ResidentBlockCount}/{blocks} hostReg={regOk} vram={s.PeakResidentVramBytes / 1048576.0:F0} MiB");
                        return ms;
                    }

                    double pageableMs = Run("0-res pageable", pinnedStaging: false, hostReg: false, pinCount: 0);
                    double stagedMs = Run("0-res pinnedStaging", pinnedStaging: true, hostReg: false, pinCount: 0);
                    double hostRegMs = Run("0-res hostRegister", pinnedStaging: true, hostReg: true, pinCount: 0);
                    double partMs = Run("12/16-res staged", pinnedStaging: true, hostReg: false, pinCount: 12);
                    double fullMs = Run("16/16-res full", pinnedStaging: true, hostReg: false, pinCount: 16);
                    Assert.True(fullMs < stagedMs, $"Expected full residency ({fullMs:F2} ms) < staged ({stagedMs:F2} ms)");
                    Assert.True(partMs < stagedMs, $"Expected partial residency ({partMs:F2} ms) < staged ({stagedMs:F2} ms)");
                }
                finally
                {
                    acc.SafeMemoryMappedViewHandle.ReleasePointer();
                }
            }
        }
        finally
        {
            if (File.Exists(tmpFile)) File.Delete(tmpFile);
        }
    }

    private static float[] MakeRamp(int count, float scale)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = MathF.Sin(i * 0.137f) * scale;
        return arr;
    }

    private static double Cosine(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
        return na > 0 && nb > 0 ? dot / (Math.Sqrt(na) * Math.Sqrt(nb)) : 0;
    }

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        float max = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (d > max) max = d; }
        return max;
    }

    [CudaFact(requireModel: false)]
    public void Ltx2DiT_CaptionProjectionCache_ReusesAcrossStepsAndInvalidatesOnMutation_Cuda()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 2, videoHeads: 8, videoHeadDim: 128, audioHeads: 8, audioHeadDim: 64, captionDim: 512, latentChannels: 16).Transformer;
        var vLat = MakeRamp(2 * 4 * 4 * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(32 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(32 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(32 * cfg.CaptionChannels, 0.08f);

        using var dit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 101, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Cuda);
        var outV1 = new float[vLat.Length]; var outA1 = new float[aLat.Length];
        var outV2 = new float[vLat.Length]; var outA2 = new float[aLat.Length];
        var outV3 = new float[vLat.Length]; var outA3 = new float[aLat.Length];

        // Step 1 populates caption cache; Step 2 reuses cached projections & GPU Q8_1 context (must be bit-exact)
        dit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, outV1, outA1);
        dit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, outV2, outA2);
        Assert.Equal(0.0f, MaxAbsDiff(outV1, outV2));
        Assert.Equal(0.0f, MaxAbsDiff(outA1, outA2));

        // Mutate prompt buffer in place -> cache must invalidate and produce a different output
        vCtx[0] += 5.0f;
        dit.PredictVelocity(vLat, 2, 4, 4, aLat, 32, 0.5f, vCtx, 32, aCtx, 32, outV3, outA3);
        Assert.True(MaxAbsDiff(outV1, outV3) > 1e-4f, "Expected in-place prompt mutation to invalidate caption cache.");
    }
}
