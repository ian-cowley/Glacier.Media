namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Media;
using Glacier.Media.Audio;
using Glacier.Media.Image;
using Glacier.Media.Image.Flux;
using Glacier.Media.Video.Wan;
using Xunit;
using Xunit.Abstractions;

[CollectionDefinition("SequentialGpu", DisableParallelization = true)]
public sealed class SequentialGpuCollectionDefinition
{
}

[Collection("SequentialGpu")]
public sealed unsafe class MediaStageAndInteropTests
{
    private readonly ITestOutputHelper _output;

    public MediaStageAndInteropTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // =========================================================================
    // 1. MediaStageOrchestrator Deterministic Topology Planning
    // =========================================================================

    [Fact]
    public void MediaStageOrchestrator_BuildPlacementPlan_CoversDualGpuSingleGpuAndCpuTopologies()
    {
        var rtx4060 = new MediaDeviceProbe(
            MediaDevicePreference.Cuda, "NVIDIA GeForce RTX 4060 Laptop GPU", "sm_89",
            TotalVramBytes: 8UL * 1024 * 1024 * 1024,
            SafeAvailableBytes: 6400UL * 1024 * 1024,
            IsIntegratedApu: false, IsWmmaAvailable: true, IsMmaQ8Available: true, WarpSize: 32);

        var radeon890m = new MediaDeviceProbe(
            MediaDevicePreference.Hip, "AMD Radeon 890M Graphics", "gfx1150",
            TotalVramBytes: 16UL * 1024 * 1024 * 1024,
            SafeAvailableBytes: 11400UL * 1024 * 1024,
            IsIntegratedApu: true, IsWmmaAvailable: true, IsMmaQ8Available: true, WarpSize: 32);

        // Dual-GPU Disaggregated
        MediaPlacementPlan dual = MediaStageOrchestrator.BuildPlacementPlan(rtx4060, radeon890m);
        Assert.Equal(MediaExecutionTopology.DualGpuDisaggregated, dual.Topology);
        Assert.Equal(MediaDevicePreference.Cuda, dual.DitDevice);
        Assert.Equal(MediaDevicePreference.Hip, dual.VaeDevice);
        Assert.Equal(MediaDevicePreference.Hip, dual.TextEncoderDevice);
        Assert.False(dual.RequiresDitEvictionBeforeVae);
        Assert.True(dual.SupportsConcurrentStageOverlap);

        // Single-GPU WDDM Managed (large combined DiT + VAE triggers eviction)
        MediaPlacementPlan single = MediaStageOrchestrator.BuildPlacementPlan(
            rtx4060, hipProbe: null,
            estimatedDitWeightBytes: 5_500_000_000UL,
            estimatedVaeWorkingBytes: 1_500_000_000UL);
        Assert.Equal(MediaExecutionTopology.SingleGpuWddmManaged, single.Topology);
        Assert.Equal(MediaDevicePreference.Cuda, single.DitDevice);
        Assert.Equal(MediaDevicePreference.Cuda, single.VaeDevice);
        Assert.True(single.RequiresDitEvictionBeforeVae);
        Assert.False(single.SupportsConcurrentStageOverlap);

        // CPU Only
        MediaPlacementPlan cpu = MediaStageOrchestrator.BuildPlacementPlan(null, null);
        Assert.Equal(MediaExecutionTopology.CpuOnly, cpu.Topology);
        Assert.Equal(MediaDevicePreference.Cpu, cpu.DitDevice);
        Assert.Equal(MediaDevicePreference.Cpu, cpu.VaeDevice);
        Assert.False(cpu.SupportsConcurrentStageOverlap);
    }

    [Fact]
    public async Task MediaStageOrchestrator_SingleGpuPlan_InvokesEvictionCallbackSequentially()
    {
        var singleGpu = new MediaDeviceProbe(
            MediaDevicePreference.Cuda, "Synthetic 8GB GPU", "sm_89",
            TotalVramBytes: 8UL * 1024 * 1024 * 1024,
            SafeAvailableBytes: 5000UL * 1024 * 1024,
            IsIntegratedApu: false, IsWmmaAvailable: true, IsMmaQ8Available: true, WarpSize: 32);

        MediaPlacementPlan plan = MediaStageOrchestrator.BuildPlacementPlan(
            singleGpu, null, estimatedDitWeightBytes: 4_500_000_000UL, estimatedVaeWorkingBytes: 1_200_000_000UL);

        var order = new List<string>();
        var (a, b) = await MediaStageOrchestrator.RunDisaggregatedAsync(
            primaryStage: dev => { order.Add($"primary:{dev}"); return 10; },
            evictPrimaryBeforeSecondary: () => order.Add("evict"),
            secondaryStage: dev => { order.Add($"secondary:{dev}"); return 20; },
            plan: plan);

        Assert.Equal(10, a);
        Assert.Equal(20, b);
        Assert.Equal(["primary:Cuda", "evict", "secondary:Cuda"], order);
    }

    // =========================================================================
    // 2. Real Dual-GPU Concurrent Execution + Parity + 10-Iter Zero-VRAM-Leak
    // =========================================================================

    [CudaFact(false)]
    [Trait("Hardware", "Gpu")]
    public async Task MediaStageOrchestrator_DualGpuConcurrent_CudaAeAndHipWanVae_ParityAndZeroVramLeak()
    {
        if (!MediaGpuRuntime.IsHipAvailable)
        {
            _output.WriteLine("[SKIP-SOFT] AMD ROCm/HIP GPU unavailable; skipping dual-GPU concurrent test.");
            return;
        }

        string? aePath = FindLocalModelFile("ae.safetensors");
        string? wanPath = FindLocalModelFile("wan_2.1_vae.safetensors");
        if (aePath == null || wanPath == null)
        {
            _output.WriteLine("[SKIP-SOFT] Local ae.safetensors or wan_2.1_vae.safetensors not found.");
            return;
        }

        MediaPlacementPlan plan = MediaStageOrchestrator.PlanForHardware();
        Assert.Equal(MediaExecutionTopology.DualGpuDisaggregated, plan.Topology);
        Assert.True(plan.SupportsConcurrentStageOverlap);

        using var fluxVaeCuda = FluxVaeDecoder.Open(aePath, MediaDevicePreference.Cuda);
        using var wanVaeHip = Wan3DVaeDecoder.Open(wanPath, MediaDevicePreference.Hip);
        Assert.Equal("Cuda", fluxVaeCuda.ActiveBackend);
        Assert.Equal("Hip", wanVaeHip.ActiveBackend);

        float[] fluxLatents = CreateDeterministicLatents(16 * 32 * 32, seed: 2026);
        float[] wanLatents = CreateDeterministicLatents(2 * 16 * 4 * 4, seed: 2027);

        // Sequential baseline
        var swSeq = Stopwatch.StartNew();
        byte[] seqFluxRgb = new byte[256 * 256 * 3];
        fluxVaeCuda.Decode(fluxLatents, 32, 32, seqFluxRgb);
        List<byte[]> seqWanFrames = wanVaeHip.DecodeVideo(wanLatents, temporalLatentFrames: 2, targetFrames: 5, latentH: 4, latentW: 4);
        swSeq.Stop();

        // Concurrent dual-GPU execution via MediaStageOrchestrator
        var swConc = Stopwatch.StartNew();
        var (concFluxRgb, concWanFrames) = await MediaStageOrchestrator.RunDisaggregatedAsync(
            primaryStage: _ =>
            {
                byte[] rgb = new byte[256 * 256 * 3];
                fluxVaeCuda.Decode(fluxLatents, 32, 32, rgb);
                return rgb;
            },
            secondaryStage: _ => wanVaeHip.DecodeVideo(wanLatents, temporalLatentFrames: 2, targetFrames: 5, latentH: 4, latentW: 4),
            plan: plan);
        swConc.Stop();

        // Verify bit-exact parity between concurrent dual-GPU and sequential ground truth
        Assert.Equal(seqFluxRgb, concFluxRgb);
        Assert.Equal(seqWanFrames.Count, concWanFrames.Count);
        for (int f = 0; f < seqWanFrames.Count; f++)
        {
            Assert.Equal(seqWanFrames[f], concWanFrames[f]);
        }

        // 10-iteration zero-VRAM-leak stress test across BOTH RTX 4060 CUDA and Radeon 890M HIP
        using MediaGpuRuntime? cudaRt = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda, shared: true);
        using MediaGpuRuntime? hipRt = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Hip, shared: true);
        Assert.NotNull(cudaRt);
        Assert.NotNull(hipRt);

        ulong cudaFreeAfterWarmup = cudaRt.GetMemoryInfo().FreeBytes;
        ulong hipFreeAfterWarmup = hipRt.GetMemoryInfo().FreeBytes;

        for (int iter = 0; iter < 10; iter++)
        {
            await MediaStageOrchestrator.RunDisaggregatedAsync(
                primaryStage: _ =>
                {
                    byte[] rgb = new byte[256 * 256 * 3];
                    fluxVaeCuda.Decode(fluxLatents, 32, 32, rgb);
                    return rgb;
                },
                secondaryStage: _ => wanVaeHip.DecodeVideo(wanLatents, temporalLatentFrames: 2, targetFrames: 5, latentH: 4, latentW: 4),
                plan: plan);
        }

        Assert.Equal(0UL, cudaRt.BufferPool.ActiveRentedBytes);
        Assert.Equal(0UL, hipRt.BufferPool.ActiveRentedBytes);
        Assert.True(hipRt.BufferPool.CacheHits > 0, "Expected HIP BufferPool cache reuse across 10 concurrent Wan3DVaeDecoder iterations.");

        ulong cudaFreeEnd = cudaRt.GetMemoryInfo().FreeBytes;
        ulong hipFreeEnd = hipRt.GetMemoryInfo().FreeBytes;

        long cudaDropMiB = ((long)cudaFreeAfterWarmup - (long)cudaFreeEnd) / (1024L * 1024L);
        long hipDropMiB = ((long)hipFreeAfterWarmup - (long)hipFreeEnd) / (1024L * 1024L);

        // Allow up to 64 MiB OS/WDDM desktop jitter; genuine per-iter leaks would grow by hundreds of MiB over 10 iters
        Assert.True(cudaDropMiB <= 64, $"CUDA VRAM leaked over 10 concurrent iterations: dropped {cudaDropMiB} MiB.");
        Assert.True(hipDropMiB <= 64, $"HIP VRAM leaked over 10 concurrent iterations: dropped {hipDropMiB} MiB.");

        _output.WriteLine(
            $"[Dual-GPU Concurrent] Seq={swSeq.ElapsedMilliseconds}ms | Concurrent={swConc.ElapsedMilliseconds}ms | " +
            $"10-iter VRAM delta: CUDA={cudaDropMiB} MiB, HIP={hipDropMiB} MiB | Plan: {plan.Rationale}");
    }

    // =========================================================================
    // 3. AsyncBlockStreamer 2-Slot Ping-Pong Parity (CUDA & AMD ROCm/HIP)
    // =========================================================================

    [CudaFact(false)]
    [Trait("Hardware", "Gpu")]
    public void AsyncBlockStreamer_TwoSlotPingPong_MatchesResidentExecution_Cuda()
        => VerifyAsyncBlockStreamer(MediaDevicePreference.Cuda, "Cuda");

    [HipFact]
    [Trait("Hardware", "Gpu")]
    public void AsyncBlockStreamer_TwoSlotPingPong_MatchesResidentExecution_Hip()
        => VerifyAsyncBlockStreamer(MediaDevicePreference.Hip, "Hip");

    private void VerifyAsyncBlockStreamer(MediaDevicePreference pref, string expectedBackend)
    {
        using MediaGpuRuntime? gpu = MediaGpuRuntime.TryAcquire(pref);
        Assert.NotNull(gpu);
        Assert.Equal(expectedBackend, gpu.ActiveBackend);

        const int blockCount = 12;
        const int nCols = 512;
        const int nRows = 256;
        const int batchSize = 32;
        const GgufType fmt = GgufType.Q4_K;

        var rng = new Random(777);
        float[] xHost = new float[batchSize * nCols];
        for (int i = 0; i < xHost.Length; i++) xHost[i] = (float)(rng.NextDouble() * 1.5 - 0.75);

        int rowBytes = (int)GgufTypes.GetRowBytes(fmt, nCols);
        int blockBytes = nRows * rowBytes;
        var hostBlocks = new List<byte[]>(blockCount);
        for (int b = 0; b < blockCount; b++)
            hostBlocks.Add(BuildSyntheticQ4KWeights(nRows, nCols, seed: 900 + b));

        IntPtr dX = gpu.AllocateDevice((nuint)((long)xHost.Length * sizeof(float)));
        IntPtr dYStreamed = gpu.AllocateDevice((nuint)((long)batchSize * nRows * sizeof(float)));
        IntPtr dYResident = gpu.AllocateDevice((nuint)((long)batchSize * nRows * sizeof(float)));
        IntPtr dAccumStreamed = gpu.AllocateDevice((nuint)((long)batchSize * nRows * sizeof(float)));
        IntPtr dAccumResident = gpu.AllocateDevice((nuint)((long)batchSize * nRows * sizeof(float)));
        IntPtr fnVecAdd = gpu.GetFunction("vec_add_kernel");

        try
        {
            fixed (float* pX = xHost)
                gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)xHost.Length * sizeof(float)));

            gpu.Driver.Check(gpu.Driver.MemsetD8(dAccumStreamed, 0, (nuint)((long)batchSize * nRows * sizeof(float))), "MemsetD8");
            gpu.Driver.Check(gpu.Driver.MemsetD8(dAccumResident, 0, (nuint)((long)batchSize * nRows * sizeof(float))), "MemsetD8");

            // Reference: synchronous upload + compute per block
            IntPtr dWRef = gpu.AllocateDevice((nuint)blockBytes);
            try
            {
                for (int b = 0; b < blockCount; b++)
                {
                    fixed (byte* pW = hostBlocks[b])
                        gpu.CopyToDevice(dWRef, (IntPtr)pW, (nuint)blockBytes);
                    gpu.LaunchMatMulBatch(fmt, dWRef, IntPtr.Zero, dX, dYResident, nCols, nRows, batchSize);
                    LaunchVecAdd(gpu, fnVecAdd, dAccumResident, dYResident, batchSize * nRows, IntPtr.Zero);
                }
                gpu.Synchronize();
            }
            finally
            {
                gpu.FreeDevice(dWRef);
            }

            // Streamed: 2-slot ping-pong ring with overlapped MemcpyHtoDAsync
            using var streamer = new AsyncBlockStreamer(gpu, (nuint)blockBytes, usePinnedStaging: true);
            Assert.Equal((ulong)blockBytes * 2UL, streamer.PeakResidentVramBytes);
            Assert.True(streamer.PeakResidentVramBytes < 2_500_000_000UL);

            streamer.StreamBlocks(hostBlocks, (blkIdx, dSlotW, computeStream) =>
            {
                gpu.LaunchMatMulBatch(fmt, dSlotW, IntPtr.Zero, dX, dYStreamed, nCols, nRows, batchSize, stream: computeStream);
                LaunchVecAdd(gpu, fnVecAdd, dAccumStreamed, dYStreamed, batchSize * nRows, computeStream);
            });

            Assert.Equal(blockCount, streamer.BlocksStreamed);

            float[] resRef = new float[batchSize * nRows];
            float[] resStream = new float[batchSize * nRows];
            fixed (float* pRef = resRef, pStr = resStream)
            {
                gpu.CopyToHost((IntPtr)pRef, dAccumResident, (nuint)((long)resRef.Length * sizeof(float)));
                gpu.CopyToHost((IntPtr)pStr, dAccumStreamed, (nuint)((long)resStream.Length * sizeof(float)));
            }

            float maxDiff = 0f;
            for (int i = 0; i < resRef.Length; i++)
            {
                Assert.True(float.IsFinite(resStream[i]));
                float d = MathF.Abs(resRef[i] - resStream[i]);
                if (d > maxDiff) maxDiff = d;
            }
            Assert.True(maxDiff <= 1e-4f, $"{expectedBackend} AsyncBlockStreamer parity error: maxDiff={maxDiff:E3}");
            _output.WriteLine($"[{expectedBackend} AsyncBlockStreamer] 12 Q4_K blocks streamed, PeakVram={streamer.PeakResidentVramBytes / 1024} KiB, maxDiff={maxDiff:E3}");
        }
        finally
        {
            gpu.FreeDevice(dX);
            gpu.FreeDevice(dYStreamed);
            gpu.FreeDevice(dYResident);
            gpu.FreeDevice(dAccumStreamed);
            gpu.FreeDevice(dAccumResident);
        }
    }

    // =========================================================================
    // 4. DiTStepForecaster Hook Contract & Multi-Stream Trajectory Verification
    // =========================================================================

    [Fact]
    public void DiTStepForecaster_FluxAndWanHookProtocol_SkipsBlocksWithTightForecastAccuracy()
    {
        // Verify compile-time signature contracts on FluxDiT and WanDiT (optional stepForecaster & streamIndex)
        var fluxParams = typeof(FluxDiT).GetMethod(nameof(FluxDiT.PredictVelocity))!.GetParameters();
        Assert.Equal("stepForecaster", fluxParams[^2].Name);
        Assert.Equal("forecasterStreamIndex", fluxParams[^1].Name);
        Assert.True(fluxParams[^2].HasDefaultValue);

        var wanParams = typeof(WanDiT).GetMethod(nameof(WanDiT.PredictVelocity))!.GetParameters();
        Assert.Equal("stepForecaster", wanParams[^2].Name);
        Assert.Equal("forecasterStreamIndex", wanParams[^1].Name);
        Assert.True(wanParams[^2].HasDefaultValue);

        // Exercise the exact block-0 probe + macro-residual hook used in FluxDiT & WanDiT across 2 CFG streams
        const int dim = 256;
        const int steps = 12;
        var forecaster = new DiTStepForecaster(new DiTStepForecasterOptions
        {
            Mode = DiTForecastMode.TaylorSeer,
            TaylorOrder = 2,
            TaylorInterval = 3,
            WarmupSteps = 3,
            MaxConsecutiveSkips = 2,
            StreamCount = 2,
            ForceFinalStepFull = true
        });
        forecaster.BeginTrajectory(steps, dim);

        float[] hIn = new float[dim];
        float[] hAfterB0 = new float[dim];
        float[] probe = new float[dim];
        float[] outTokens = new float[dim];

        double maxErr = 0.0;
        for (int step = 0; step < steps; step++)
        {
            float t = 1.0f - (float)step / steps;
            for (int stream = 0; stream < 2; stream++)
            {
                float sign = stream == 0 ? 1.0f : -0.7f;
                for (int i = 0; i < dim; i++)
                {
                    hIn[i] = MathF.Sin(i * 0.05f + t);
                    hAfterB0[i] = hIn[i] + 0.1f * sign * MathF.Cos(i * 0.03f);
                    probe[i] = hAfterB0[i] - hIn[i];
                }

                // Exact quadratic macro block-stack residual R(t) = a + b*t + c*t^2
                float[] exactMacro = new float[dim];
                for (int i = 0; i < dim; i++)
                    exactMacro[i] = sign * (0.5f + 0.3f * t - 0.2f * t * t + 0.01f * (i % 13));

                int inferredStep = forecaster.TotalSteps / forecaster.StreamCount;
                Assert.Equal(step, inferredStep);

                if (forecaster.ShouldSkipRemainingBlocks(inferredStep, t, probe, stream))
                {
                    forecaster.ForecastAndAdd(hAfterB0, t, outTokens, stream);
                    for (int i = 0; i < dim; i++)
                    {
                        double err = Math.Abs(outTokens[i] - (hAfterB0[i] + exactMacro[i]));
                        if (err > maxErr) maxErr = err;
                    }
                }
                else
                {
                    forecaster.RecordFullResidual(t, exactMacro, stream);
                }
            }
        }

        Assert.True(forecaster.CacheHits >= 8, $"Expected >= 8 skipped CFG evaluations, got {forecaster.CacheHits}");
        Assert.True(maxErr < 1e-4, $"Expected exact quadratic TaylorSeer forecast error < 1e-4, got {maxErr:E3}");
    }

    // =========================================================================
    // 5. MediaRagInterop Zero-Copy Image / Audio / Video / PlatoKey Bridges
    // =========================================================================

    [Fact]
    public void MediaRagInterop_BridgesImagesWav16kKeyframesAndPlatoKeyPoolingCleanly()
    {
        // 1. Image decode interop (PNG + QOI + real JPEG banner if present)
        const int w = 24, h = 16;
        byte[] rgb = new byte[w * h * 3];
        for (int i = 0; i < w * h; i++)
        {
            rgb[i * 3 + 0] = (byte)(i % 256);
            rgb[i * 3 + 1] = (byte)((i * 3) % 256);
            rgb[i * 3 + 2] = (byte)((i * 7) % 256);
        }

        byte[] pngBytes = PngWriter.EncodePng24(rgb, w, h);
        DecodedRgbImage decodedPng = MediaRagInterop.DecodeImageToRgb24(pngBytes, ".png");
        Assert.Equal(w, decodedPng.Width);
        Assert.Equal(h, decodedPng.Height);
        Assert.Equal(rgb, decodedPng.Rgb24);

        byte[] qoiBytes = QoiCodec.Encode(rgb, w, h, channels: 3);
        DecodedRgbImage decodedQoi = MediaRagInterop.DecodeImageToRgb24(qoiBytes, ".qoi");
        Assert.Equal(w, decodedQoi.Width);
        Assert.Equal(h, decodedQoi.Height);
        Assert.Equal(rgb, decodedQoi.Rgb24);

        // 2. WAV 24 kHz -> 16 kHz mono PCM interop
        float[] pcm24k = new float[2400]; // 100 ms @ 24 kHz
        for (int i = 0; i < pcm24k.Length; i++)
            pcm24k[i] = 0.5f * MathF.Sin(2f * MathF.PI * 440f * i / 24000f);

        using var ms = new MemoryStream();
        WavWriter.WritePcm16(ms, pcm24k, sampleRate: 24000, channels: 1);
        PreparedAudioClip clip16k = MediaRagInterop.DecodeWavTo16kMono(ms.ToArray());
        Assert.Equal(MediaRagInterop.EmbeddingAudioSampleRate, clip16k.SampleRate);
        Assert.Equal(24000, clip16k.SourceSampleRate);
        Assert.InRange(clip16k.Pcm16kMono.Length, 1598, 1602);

        // 3. Motion-aware video keyframe sampling interop
        var frames = new List<byte[]>(12);
        for (int f = 0; f < 12; f++)
        {
            byte val = f < 4 ? (byte)20 : (f < 8 ? (byte)200 : (byte)90);
            byte[] frame = new byte[16 * 16 * 3];
            Array.Fill(frame, val);
            frames.Add(frame);
        }
        SampledVideoKeyframes sampled = MediaRagInterop.SampleVideoKeyframesForEmbedding(frames, 16, 16, maxKeyframes: 4, motionThreshold: 0.2f);
        Assert.Equal(4, sampled.KeyframesRgb24.Count);
        Assert.Contains(0, sampled.SelectedIndices);
        Assert.Contains(4, sampled.SelectedIndices);
        Assert.Contains(8, sampled.SelectedIndices);
        Assert.Contains(11, sampled.SelectedIndices);

        // 4. PlatoKey token pooling interop (zero-alloc L2-normalized retrieval vector)
        float[] seq = new float[6 * 64];
        for (int i = 0; i < seq.Length; i++) seq[i] = MathF.Sin(i * 0.13f);
        float[] pooled = new float[64];
        MediaRagInterop.PoolTokenSequenceForRetrieval(seq, tokenCount: 6, dim: 64, pooled, TokenPoolingMode.NormWeighted, l2Normalize: true);
        double normSq = 0;
        for (int i = 0; i < pooled.Length; i++) normSq += (double)pooled[i] * pooled[i];
        Assert.InRange(Math.Sqrt(normSq), 0.9999, 1.0001);
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static void LaunchVecAdd(MediaGpuRuntime gpu, IntPtr fnVecAdd, IntPtr dTarget, IntPtr dSource, int count, IntPtr stream)
    {
        uint gridX = (uint)((count + 255) / 256);
        int localCount = count;
        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dTarget;
        pArgs[1] = &dSource;
        pArgs[2] = &localCount;
        gpu.LaunchKernel(fnVecAdd, gridX, 1, 1, 256, 1, 1, 0, stream, (IntPtr)pArgs, "LaunchKernel(vec_add_kernel)");
    }

    private static byte[] BuildSyntheticQ4KWeights(int nRows, int nCols, int seed)
    {
        var rng = new Random(seed);
        int rowBytes = (int)GgufTypes.GetRowBytes(GgufType.Q4_K, nCols);
        byte[] buffer = new byte[nRows * rowBytes];
        int nb = nCols / 256;

        fixed (byte* pBuf = buffer)
        {
            for (int r = 0; r < nRows; r++)
            {
                BlockQ4_K* blocks = (BlockQ4_K*)(pBuf + (long)r * rowBytes);
                for (int b = 0; b < nb; b++)
                {
                    blocks[b].Delta = (Half)(0.01f + (float)rng.NextDouble() * 0.015f);
                    blocks[b].DeltaMin = (Half)(0.005f + (float)rng.NextDouble() * 0.01f);
                    for (int s = 0; s < 12; s++) blocks[b].Scales[s] = (byte)rng.Next(1, 63);
                    for (int q = 0; q < 128; q++) blocks[b].Qs[q] = (byte)rng.Next(0, 256);
                }
            }
        }
        return buffer;
    }

    private static float[] CreateDeterministicLatents(int count, int seed)
    {
        var rng = new Random(seed);
        float[] data = new float[count];
        for (int i = 0; i < count; i++)
            data[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.75);
        return data;
    }

    private static string? FindLocalModelFile(string fileName)
    {
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int depth = 0; depth < 8 && dir != null; depth++)
        {
            string candidate = Path.Combine(dir.FullName, "Glacier.Inference", "models", fileName);
            if (File.Exists(candidate)) return candidate;
            string direct = Path.Combine(dir.FullName, "models", fileName);
            if (File.Exists(direct)) return direct;
            dir = dir.Parent;
        }
        return null;
    }
}
