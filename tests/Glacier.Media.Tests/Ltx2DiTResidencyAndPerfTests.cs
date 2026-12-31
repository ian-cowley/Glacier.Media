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

    private static double Norm(float[] a)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += (double)a[i] * a[i];
        return Math.Sqrt(s);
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

    [Fact]
    public void FirstBlockCache_DefaultOffOn8StepDistilled_AndResetsCleanly_Cpu()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 4, videoHeads: 4, videoHeadDim: 32, audioHeads: 4, audioHeadDim: 16, captionDim: 64, latentChannels: 16).Transformer;
        var vLat = MakeRamp(2 * 2 * 2 * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(8 * cfg.AudioInChannels, -0.1f);
        var vCtx = MakeRamp(8 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(8 * cfg.CaptionChannels, 0.05f);

        using var baseDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 33, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var fbDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 33, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);

        // Default OFF on 8-step distilled schedule
        fbDit.BeginDenoisingSchedule(totalSteps: 8);
        Assert.False(fbDit.IsFirstBlockCacheEnabled);

        var baseV = new float[vLat.Length]; var baseA = new float[aLat.Length];
        var fbV = new float[vLat.Length]; var fbA = new float[aLat.Length];
        float[] sigmas = [1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f];
        for (int s = 0; s < 8; s++)
        {
            baseDit.PredictVelocity(vLat, 2, 2, 2, aLat, 8, sigmas[s], vCtx, 8, aCtx, 8, baseV, baseA);
            fbDit.PredictVelocity(vLat, 2, 2, 2, aLat, 8, sigmas[s], vCtx, 8, aCtx, 8, fbV, fbA);
            Assert.Equal(0.0f, MaxAbsDiff(baseV, fbV));
            Assert.Equal(0.0f, MaxAbsDiff(baseA, fbA));
        }
        Assert.Equal(0, fbDit.FirstBlockCacheHits);

        // Explicit enable on 20-step smooth schedule: verify hits, protected end steps, and prompt-change reset
        fbDit.BeginDenoisingSchedule(totalSteps: 20, enableFirstBlockCache: true, threshold: 0.05f, maxConsecutiveSkips: 2);
        Assert.True(fbDit.IsFirstBlockCacheEnabled);

        int hits = 0;
        for (int s = 0; s < 20; s++)
        {
            float t = 1.0f - s * 0.002f; // Very smooth trajectory
            fbDit.PredictVelocity(vLat, 2, 2, 2, aLat, 8, t, vCtx, 8, aCtx, 8, fbV, fbA);
            if (s == 0 || s >= 18)
                Assert.False(fbDit.LastFirstBlockCacheHit, $"Protected step {s} must never be skipped.");
            if (fbDit.LastFirstBlockCacheHit) hits++;
        }
        Assert.True(hits >= 10, $"Expected >= 10 FBCache hits on smooth 20-step CPU trajectory, got {hits}.");

        // Mutating prompt must auto-invalidate cache so next step runs full compute
        vCtx[0] += 3.0f;
        fbDit.PredictVelocity(vLat, 2, 2, 2, aLat, 8, 0.96f, vCtx, 8, aCtx, 8, fbV, fbA);
        Assert.False(fbDit.LastFirstBlockCacheHit, "Prompt mutation must invalidate FBCache.");

        // Explicit reset clears counters & cache
        fbDit.ResetFirstBlockCache();
        Assert.Equal(0, fbDit.FirstBlockCacheHits);
        Assert.Equal(0, fbDit.FirstBlockCacheEvaluations);
    }

    [CudaFact(requireModel: false)]
    public void FirstBlockCache_20StepSmoothTrajectory_SavesComputeAndPreservesParity_Cuda()
        => VerifyFirstBlockCache20Step(MediaDevicePreference.Cuda, "Cuda");

    [HipFact]
    public void FirstBlockCache_20StepSmoothTrajectory_SavesComputeAndPreservesParity_Hip()
        => VerifyFirstBlockCache20Step(MediaDevicePreference.Hip, "Hip");

    private void VerifyFirstBlockCache20Step(MediaDevicePreference pref, string label)
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 6, videoHeads: 8, videoHeadDim: 128, audioHeads: 8, audioHeadDim: 64, captionDim: 512, latentChannels: 16).Transformer;

        var vInit = MakeRamp(2 * 4 * 4 * cfg.InChannels, 0.1f);
        var aInit = MakeRamp(32 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(32 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(32 * cfg.CaptionChannels, 0.08f);

        const int steps = 20;
        using var baseDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 123, Ltx2WeightPrecision.Q4_K, pref);
        using var fbDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 123, Ltx2WeightPrecision.Q4_K, pref);

        baseDit.BeginDenoisingSchedule(steps, enableFirstBlockCache: false);
        fbDit.BeginDenoisingSchedule(steps, enableFirstBlockCache: true, threshold: 0.05f, maxConsecutiveSkips: 2);

        var bv = (float[])vInit.Clone(); var ba = (float[])aInit.Clone();
        var fv = (float[])vInit.Clone(); var fa = (float[])aInit.Clone();
        var bVelV = new float[bv.Length]; var bVelA = new float[ba.Length];
        var fVelV = new float[fv.Length]; var fVelA = new float[fa.Length];

        int maxRun = 0, curRun = 0;
        for (int s = 0; s < steps; s++)
        {
            float t = 1.0f - (s / (float)steps) * 0.08f; // Smooth flow trajectory across 20 steps
            baseDit.PredictVelocity(bv, 2, 4, 4, ba, 32, t, vCtx, 32, aCtx, 32, bVelV, bVelA);
            fbDit.PredictVelocity(fv, 2, 4, 4, fa, 32, t, vCtx, 32, aCtx, 32, fVelV, fVelA);

            if (s == 0 || s >= steps - 2)
                Assert.False(fbDit.LastFirstBlockCacheHit, $"[{label}] Protected step {s} must not be skipped.");

            if (fbDit.LastFirstBlockCacheHit)
            {
                curRun++;
                if (curRun > maxRun) maxRun = curRun;
            }
            else
            {
                curRun = 0;
            }

            // Advance with realistic small relative step (0.5% of latent norm per step)
            float dtV = 0.005f * (float)(Norm(bv) / Math.Max(1e-6, Norm(bVelV)));
            float dtA = 0.005f * (float)(Norm(ba) / Math.Max(1e-6, Norm(bVelA)));
            for (int i = 0; i < bv.Length; i++) { bv[i] += bVelV[i] * dtV; fv[i] += fVelV[i] * dtV; }
            for (int i = 0; i < ba.Length; i++) { ba[i] += bVelA[i] * dtA; fa[i] += fVelA[i] * dtA; }
        }

        long baseBlocks = baseDit.BlocksServedFromVram + baseDit.BlocksStreamedOverPcie;
        long fbBlocks = fbDit.BlocksServedFromVram + fbDit.BlocksStreamedOverPcie;
        double savedPct = 100.0 * (baseBlocks - fbBlocks) / Math.Max(1, baseBlocks);
        double cosV = Cosine(bv, fv);
        double cosA = Cosine(ba, fa);

        _output.WriteLine($"[{label} FBCache 20-step] hits={fbDit.FirstBlockCacheHits}/{fbDit.FirstBlockCacheEvaluations} maxRun={maxRun} blocks={fbBlocks}/{baseBlocks} (saved {savedPct:F1}%) cosV={cosV:F6} cosA={cosA:F6}");

        Assert.True(maxRun <= 2, $"[{label}] maxConsecutiveSkips=2 violated: maxRun={maxRun}");
        Assert.True(fbDit.FirstBlockCacheHits > 0, $"[{label}] Expected FBCache hits on smooth 20-step trajectory.");
        Assert.True(savedPct >= 35.0, $"[{label}] Expected >=35% block savings, got {savedPct:F1}%");
        Assert.True(cosV >= 0.99, $"[{label}] FBCache video cosine too low: {cosV:F6}");
        Assert.True(cosA >= 0.99, $"[{label}] FBCache audio cosine too low: {cosA:F6}");

        // Verify prompt change invalidates cache cleanly
        vCtx[0] += 4.0f;
        fbDit.PredictVelocity(fv, 2, 4, 4, fa, 32, 0.9f, vCtx, 32, aCtx, 32, fVelV, fVelA);
        Assert.False(fbDit.LastFirstBlockCacheHit, $"[{label}] Expected prompt change to invalidate FBCache.");
    }

    [CudaFact(requireModel: false)]
    public void SageAttention2_InVram2048Tokens_ParityAndPerf_Cuda()
        => VerifySageAttention2(MediaDevicePreference.Cuda, "Cuda");

    [HipFact]
    public void SageAttention2_InVram2048Tokens_ParityAndPerf_Hip()
        => VerifySageAttention2(MediaDevicePreference.Hip, "Hip");

    private void VerifySageAttention2(MediaDevicePreference pref, string label)
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 2, videoHeads: 8, videoHeadDim: 128, audioHeads: 8, audioHeadDim: 64, captionDim: 512, latentChannels: 16).Transformer;

        // 8 x 16 x 16 = 2,048 video tokens (exact auto-enable threshold for HD / 2x-upscaled clips)
        const int vF = 8, vH = 16, vW = 16, aF = 32, txtTok = 16;
        var vLat = MakeRamp(vF * vH * vW * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(aF * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(txtTok * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(txtTok * cfg.CaptionChannels, 0.08f);

        string? prevSage = Environment.GetEnvironmentVariable("GLACIER_LTX2_SAGE_ATTN");
        try
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_SAGE_ATTN", null);
            using var defaultDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 141, Ltx2WeightPrecision.Q4_K, pref);
            Assert.True(defaultDit.IsSageAttention2Available, $"[{label}] Expected SageAttention2 kernels in loaded module.");
            // Default stays OFF (tiled FlashAttention BR=32 beats current 1-query/CTA dp4a kernel at vTokens=2048).
            Assert.False(defaultDit.IsSageAttention2EnabledFor(1120, 128), $"[{label}] 512x320 (vTokens=1120) must keep FlashAttention.");
            Assert.False(defaultDit.IsSageAttention2EnabledFor(2048, 128), $"[{label}] Default should keep FlashAttention until dp4a kernel uses multi-query tiling.");

            // Measure FlashAttention baseline (default)
            var flashV = new float[vLat.Length]; var flashA = new float[aLat.Length];
            defaultDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.5f, vCtx, txtTok, aCtx, txtTok, flashV, flashA);
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < 3; i++)
                defaultDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.5f, vCtx, txtTok, aCtx, txtTok, flashV, flashA);
            double flashMs = sw.Elapsed.TotalMilliseconds / 3.0;

            // Measure opt-in in-VRAM SageAttention2 (GLACIER_LTX2_SAGE_ATTN=1, graph-capturable)
            Environment.SetEnvironmentVariable("GLACIER_LTX2_SAGE_ATTN", "1");
            Assert.True(defaultDit.IsSageAttention2EnabledFor(2048, 128));
            using var sageDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 141, Ltx2WeightPrecision.Q4_K, pref);
            var sageV = new float[vLat.Length]; var sageA = new float[aLat.Length];
            sageDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.5f, vCtx, txtTok, aCtx, txtTok, sageV, sageA);
            sw.Restart();
            for (int i = 0; i < 3; i++)
                sageDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.5f, vCtx, txtTok, aCtx, txtTok, sageV, sageA);
            double sageMs = sw.Elapsed.TotalMilliseconds / 3.0;

            double cosV = Cosine(flashV, sageV);
            double cosA = Cosine(flashA, sageA);
            float maxV = MaxAbsDiff(flashV, sageV);
            float maxA = MaxAbsDiff(flashA, sageA);
            _output.WriteLine($"[{label} SageAttn2 vTokens=2048] flash={flashMs:F2} ms | sage={sageMs:F2} ms | cosV={cosV:F6} cosA={cosA:F6} maxV={maxV:E3} maxA={maxA:E3}");

            Assert.True(cosV >= 0.998, $"[{label}] SageAttention2 video cosine too low: {cosV:F6}");
            Assert.True(cosA >= 0.998, $"[{label}] SageAttention2 audio cosine too low: {cosA:F6}");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_SAGE_ATTN", prevSage);
        }
    }

    [CudaFact(requireModel: false)]
    public void RealLtx2_BeastHillClimbProfile_Cuda()
    {
        string? ltx2Dir = Environment.GetEnvironmentVariable("GLACIER_LTX2_DIR");
        if (string.IsNullOrWhiteSpace(ltx2Dir) || !Directory.Exists(ltx2Dir))
            return;

        string cachePath = Environment.GetEnvironmentVariable("GLACIER_LTX2_CACHE_PATH")
            ?? Path.Combine(ltx2Dir, "ltx2_19b_distilled.ltx2q4k");
        string? gemmaCache = Environment.GetEnvironmentVariable("GLACIER_LTX2_GEMMA_CACHE_PATH");
        string outDir = Environment.GetEnvironmentVariable("GLACIER_LTX2_HC_OUT_DIR")
            ?? Path.Combine(Path.GetTempPath(), "glacier_ltx2_hc");
        bool upscale2x = string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_UPSCALE_2X"), "1", StringComparison.Ordinal);
        string tag = upscale2x ? "HD 1024x640" : "SD 512x320";

        var loadSw = Stopwatch.StartNew();
        using var pipe = Ltx2GenerationPipeline.LoadFromDirectory(
            ltx2Dir,
            precision: Ltx2WeightPrecision.Q4_K,
            devicePreference: MediaDevicePreference.Cuda,
            slabCachePath: cachePath,
            loadRealTextAndDecoders: true,
            gemmaCachePath: gemmaCache);
        long loadMs = loadSw.ElapsedMilliseconds;

        var opts = new Ltx2GenerationOptions
        {
            Width = 512,
            Height = 320,
            DurationSec = 2.0f,
            Fps = 24,
            NumSteps = 8,
            Seed = 42,
            Upscale2x = upscale2x,
            UseDistilledSchedule = true,
            WeightPrecision = Ltx2WeightPrecision.Q4_K,
            DevicePreference = MediaDevicePreference.Cuda
        };

        var genSw = Stopwatch.StartNew();
        var res = pipe.Generate(
            "A cinematic slow push-in shot of a rain-slicked futuristic server room with glowing cyan fiber optic racks and crisp reflections",
            opts);
        long genMs = genSw.ElapsedMilliseconds;

        // Also log single-step steady-state DiT breakdown (step 8 of warm VRAM residency)
        _output.WriteLine($"[HC {tag}] LastStepMs={pipe.DiT.LastStepMilliseconds:F1} (AdaLnCpu={pipe.DiT.LastStepAdaLnCpuMilliseconds:F1}, BlkExec={pipe.DiT.LastStepBlockExecMilliseconds:F1}, ProjInOut={pipe.DiT.LastStepProjMilliseconds:F1})");

        Directory.CreateDirectory(outDir);
        int[] picks = [0, res.Frames.Count / 2, res.Frames.Count - 1];
        foreach (int fi in picks)
        {
            string png = Path.Combine(outDir, $"frame_{fi:D2}.png");
            Glacier.Media.Image.PngWriter.SavePng24(png, res.Frames[fi], res.Width, res.Height);
        }

        _output.WriteLine($"[HC {tag}] LoadMs={loadMs} | EncodeMs={pipe.LastEncodeMilliseconds:F1} (Gemma={pipe.LastGemmaEncodeMilliseconds:F1}, Conn={pipe.LastConnectorsMilliseconds:F1}) | DenoiseMs={pipe.LastDenoiseMilliseconds:F1} | DecodeMs={pipe.LastDecodeMilliseconds:F1} (Up={pipe.LastUpscaleMilliseconds:F1}, Vid={pipe.LastVideoDecodeMilliseconds:F1}, Aud={pipe.LastAudioDecodeMilliseconds:F1}) | TotalGenMs={genMs}");
        _output.WriteLine($"[HC {tag}] Res={pipe.DiT.ResidentBlockCount}/{pipe.DiT.TotalBlockCount} | ResVRAM={pipe.DiT.ResidentWeightVramBytes / 1048576.0:F1} MiB | PeakStreamVRAM={pipe.PeakStreamVramBytes / 1048576.0:F1} MiB | HostReg={pipe.DiT.RegisteredHostRangeCount} | PinMs={pipe.DiT.LastResidencyPinMilliseconds} (fgPin={pipe.DiT.LastPinOnlyMilliseconds}, hostReg={pipe.DiT.LastHostRegisterMilliseconds}) | FusedQ8Act={pipe.DiT.IsFusedQ8ActActive} | CudaGraph={pipe.DiT.IsCudaGraphEnabled} | Out={res.Width}x{res.Height}x{res.Frames.Count}f | Audio={res.AudioSamples?.Length ?? 0}");

        Assert.True(res.Frames.Count > 0 && res.HasAudio);
    }
}
