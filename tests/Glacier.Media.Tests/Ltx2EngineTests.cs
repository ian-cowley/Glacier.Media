namespace Glacier.Media.Tests;

using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Media.Video;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

public sealed class Ltx2EngineTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2EngineTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void ConfigParsesExactLtx2JsonSchema()
    {
        const string txJson = """
        {
          "_class_name": "LTX2VideoTransformer3DModel",
          "attention_head_dim": 128,
          "num_attention_heads": 32,
          "num_layers": 48,
          "audio_attention_head_dim": 64,
          "audio_num_attention_heads": 32,
          "audio_cross_attention_dim": 2048,
          "cross_attention_dim": 4096,
          "caption_channels": 3840,
          "in_channels": 128,
          "out_channels": 128,
          "rope_double_precision": true,
          "rope_type": "split",
          "vae_scale_factors": [8, 32, 32]
        }
        """;

        var cfg = JsonSerializer.Deserialize(txJson, Ltx2JsonContext.Default.Ltx2TransformerConfig);
        Assert.NotNull(cfg);
        Assert.Equal(48, cfg.NumLayers);
        Assert.Equal(4096, cfg.VideoDim);
        Assert.Equal(2048, cfg.AudioDim);
        Assert.Equal(16384, cfg.VideoFfnDim);
        Assert.Equal(8192, cfg.AudioFfnDim);
        Assert.True(cfg.RopeDoublePrecision);
        Assert.Equal("split", cfg.RopeType);
        Assert.Equal(8, cfg.TemporalCompression);
        Assert.Equal(32, cfg.SpatialCompression);
    }

    [Fact]
    public void ShardedSafetensorsStoreOpensMultiShardAndGuardsTraversal()
    {
        string dir = Path.Combine(Path.GetTempPath(), "glacier_ltx2_st_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            WriteMinimalSafetensors(Path.Combine(dir, "model-00001-of-00002.safetensors"), "layer.a", [1.0f, -2.5f, 3.25f, 0.5f]);
            WriteMinimalSafetensors(Path.Combine(dir, "model-00002-of-00002.safetensors"), "layer.b", [0.25f, 4.0f]);
            File.WriteAllText(
                Path.Combine(dir, "model.safetensors.index.json"),
                """
                {"weight_map": {"layer.a": "model-00001-of-00002.safetensors", "layer.b": "model-00002-of-00002.safetensors"}}
                """);

            using (var store = ShardedSafetensorsStore.Open(dir))
            {
                Assert.Equal(2, store.ShardCount);
                Assert.Equal(2, store.TensorCount);
                float[] a = store.ReadAsFloat32Array("layer.a");
                float[] b = store.ReadAsFloat32Array("layer.b");
                Assert.Equal([1.0f, -2.5f, 3.25f, 0.5f], a);
                Assert.Equal([0.25f, 4.0f], b);
            }

            // Path traversal guard
            string badDir = Path.Combine(dir, "bad");
            Directory.CreateDirectory(badDir);
            File.WriteAllText(
                Path.Combine(badDir, "model.safetensors.index.json"),
                """{"weight_map": {"x": "../model-00001-of-00002.safetensors"}}""");
            Assert.Throws<InvalidDataException>(() => ShardedSafetensorsStore.Open(badDir));
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void QuantizerBf16ToQ8AndQ4AccuracyAndLoraFusion()
    {
        const int rows = 32;
        const int cols = 128;
        var rng = new Random(123);
        var w = new float[rows * cols];
        var bf16 = new ushort[rows * cols];
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.5);
            bf16[i] = ShardedSafetensorsStore.FloatToBf16(w[i]);
        }

        var q8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0)];
        var q4 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q4_0)];
        Ltx2WeightQuantizer.QuantizeBf16ToQ8_0(bf16, q8, rows, cols);
        Ltx2WeightQuantizer.QuantizeBf16ToQ4_0(bf16, q4, rows, cols);

        var dq8 = new float[w.Length];
        var dq4 = new float[w.Length];
        Ltx2WeightQuantizer.DequantizeQ8_0ToFloat(q8, dq8, rows, cols);
        Ltx2WeightQuantizer.DequantizeQ4_0ToFloat(q4, dq4, rows, cols);

        double cosQ8 = Cosine(w, dq8);
        double cosQ4 = Cosine(w, dq4);
        _output.WriteLine($"Q8_0 cos={cosQ8:F6}, Q4_0 cos={cosQ4:F6}");
        Assert.True(cosQ8 > 0.999, $"Expected Q8_0 cosine > 0.999, got {cosQ8}");
        Assert.True(cosQ4 > 0.985, $"Expected Q4_0 cosine > 0.985, got {cosQ4}");

        // Exact LoRA fusion check: W += (alpha/rank) * (B @ A)
        var baseW = new float[] { 1, 2, 3, 4 }; // [2, 2]
        var loraA = new float[] { 1, 0 };       // [1, 2]
        var loraB = new float[] { 2, 3 };       // [2, 1]
        Ltx2WeightQuantizer.FuseLoraDelta(baseW, 2, 2, loraA, loraB, rank: 1, alpha: 0.5f);
        Assert.Equal([2f, 2f, 4.5f, 4f], baseW);
    }

    [Fact]
    public void SchedulerDistilled8StepAndDynamicMuShift()
    {
        var cfg = new Ltx2SchedulerConfig();
        float[] distilled = Ltx2Scheduler.BuildSigmas(8, 1024, cfg, useDistilledSchedule: true);
        Assert.Equal(9, distilled.Length);
        Assert.Equal(1.0f, distilled[0]);
        Assert.Equal(0.0f, distilled[^1]);
        for (int i = 1; i < distilled.Length; i++)
            Assert.True(distilled[i] < distilled[i - 1], $"Sigmas not strictly descending at {i}");

        float[] dynamic = Ltx2Scheduler.BuildSigmas(12, 2048, cfg, useDistilledSchedule: false);
        Assert.Equal(13, dynamic.Length);
        Assert.Equal(0.0f, dynamic[^1]);
        for (int i = 1; i < dynamic.Length; i++)
            Assert.True(dynamic[i] < dynamic[i - 1]);

        Assert.Equal(25, Ltx2Scheduler.ClampNumFrames(1.0f, fps: 24));
        Assert.Equal(49, Ltx2Scheduler.ClampNumFrames(2.0f, fps: 24));
        Assert.Equal(512, Ltx2Scheduler.ClampDimension(520));
    }

    [Fact]
    public void SplitRoPEPreservesNormInDoublePrecision()
    {
        const int tokens = 8;
        const int heads = 4;
        const int headDim = 64;
        var (cos, sin) = Ltx2RoPE.BuildVideo3D(2, 2, 2, headDim, theta: 10000.0, maxPos: 20.0);
        var rng = new Random(7);
        var q = new float[tokens * heads * headDim];
        for (int i = 0; i < q.Length; i++)
            q[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        double normBefore = Norm(q);
        Ltx2RoPE.ApplySplitRoPECpu(q, cos, sin, tokens, heads, headDim);
        double normAfter = Norm(q);
        Assert.InRange(Math.Abs(normBefore - normAfter), 0.0, 1e-4);
    }

    [Fact]
    public void TinyLtx2DiTDualStreamAndCrossModalInfluence()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 1).Transformer;
        using var dit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 19, Ltx2WeightPrecision.Bf16, MediaDevicePreference.Cpu);

        var vLat = MakeRamp(2 * 2 * 2 * cfg.InChannels, 0.1f);
        var aLat1 = MakeRamp(4 * cfg.AudioInChannels, 0.2f);
        var aLat2 = MakeRamp(4 * cfg.AudioInChannels, -0.4f);
        var vCtx = MakeRamp(3 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(3 * cfg.CaptionChannels, -0.05f);

        var vOut1 = new float[vLat.Length]; var aOut1 = new float[aLat1.Length];
        var vOut2 = new float[vLat.Length]; var aOut2 = new float[aLat2.Length];

        dit.PredictVelocity(vLat, 2, 2, 2, aLat1, 4, 0.5f, vCtx, 3, aCtx, 3, vOut1, aOut1);
        dit.PredictVelocity(vLat, 2, 2, 2, aLat2, 4, 0.5f, vCtx, 3, aCtx, 3, vOut2, aOut2);

        Assert.All(vOut1, f => Assert.True(float.IsFinite(f)));
        Assert.All(aOut1, f => Assert.True(float.IsFinite(f)));

        float crossModalDiff = MaxAbsDiff(vOut1, vOut2);
        _output.WriteLine($"A2V cross-modal velocity shift maxAbsDiff={crossModalDiff:E4}");
        Assert.True(crossModalDiff > 1e-5f, $"Expected audio change to affect video velocity via A2V attention, got {crossModalDiff}");
    }

    [CudaFact(requireModel: false)]
    public void TinyLtx2DiTCpuVsGpuParity()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2).Transformer;
        var vLat = MakeRamp(2 * 2 * 2 * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(4 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(4 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(4 * cfg.CaptionChannels, 0.08f);

        foreach (var precision in new[] { Ltx2WeightPrecision.Bf16, Ltx2WeightPrecision.Q8_0, Ltx2WeightPrecision.Q4_0 })
        {
            using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 31, precision, MediaDevicePreference.Cpu);
            using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 31, precision, MediaDevicePreference.Cuda);

            Assert.Equal("Cpu", cpuDit.ActiveBackend);
            Assert.True(gpuDit.IsGpuAccelerated, $"Expected CUDA acceleration for {precision}");
            Assert.True(gpuDit.IsInVramSplitRopeActive, $"Expected in-VRAM rope_split_in_vram kernel for {precision}");

            var cpuV = new float[vLat.Length]; var cpuA = new float[aLat.Length];
            var gpuV = new float[vLat.Length]; var gpuA = new float[aLat.Length];

            cpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 4, 0.725f, vCtx, 4, aCtx, 4, cpuV, cpuA);
            gpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 4, 0.725f, vCtx, 4, aCtx, 4, gpuV, gpuA);

            double cosV = Cosine(cpuV, gpuV);
            double cosA = Cosine(cpuA, gpuA);
            float maxV = MaxAbsDiff(cpuV, gpuV);
            float maxA = MaxAbsDiff(cpuA, gpuA);
            _output.WriteLine($"{precision}: gpu={gpuDit.GpuDeviceName}, inVramRope={gpuDit.IsInVramSplitRopeActive}, slab={gpuDit.BlockSlabBytes / 1024.0:F1}KB, cosV={cosV:F6}, cosA={cosA:F6}, maxV={maxV:E3}, maxA={maxA:E3}");

            Assert.True(cosV > 0.9999, $"Video cosine parity failed for {precision}: {cosV}");
            Assert.True(cosA > 0.9999, $"Audio cosine parity failed for {precision}: {cosA}");
            Assert.True(maxV < 5e-2f, $"Video maxAbsDiff too large for {precision}: {maxV}");
            Assert.True(maxA < 5e-2f, $"Audio maxAbsDiff too large for {precision}: {maxA}");
        }
    }

    [Fact]
    public void SlabCacheFile_RoundTripMmapMatchesInMemoryDiT()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2).Transformer;
        var vLat = MakeRamp(2 * 2 * 2 * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(4 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(4 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(4 * cfg.CaptionChannels, 0.08f);

        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_ltx2_slab_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string cachePath = Path.Combine(tmpDir, "tiny.ltx2q4");
            var memV = new float[vLat.Length];
            var memA = new float[aLat.Length];
            using (var memDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 77, Ltx2WeightPrecision.Q4_0, MediaDevicePreference.Cpu))
            {
                Assert.False(memDit.IsMmapBacked);
                memDit.PredictVelocity(vLat, 2, 2, 2, aLat, 4, 0.5f, vCtx, 4, aCtx, 4, memV, memA);
                Ltx2SlabCacheFile.Save(cachePath, memDit);
            }

            Assert.True(File.Exists(cachePath));
            using var mmapDit = Ltx2DiT.LoadFromSlabCache(cfg, cachePath, Ltx2WeightPrecision.Q4_0, MediaDevicePreference.Cpu);
            Assert.True(mmapDit.IsMmapBacked);
            Assert.Equal(cfg.NumLayers, mmapDit.Config.NumLayers);

            var mmapV = new float[vLat.Length];
            var mmapA = new float[aLat.Length];
            mmapDit.PredictVelocity(vLat, 2, 2, 2, aLat, 4, 0.5f, vCtx, 4, aCtx, 4, mmapV, mmapA);

            float maxV = MaxAbsDiff(memV, mmapV);
            float maxA = MaxAbsDiff(memA, mmapA);
            _output.WriteLine($"SlabCache mmap round-trip: fileBytes={new FileInfo(cachePath).Length}, openMs={mmapDit.LoadMilliseconds}, maxV={maxV:E3}, maxA={maxA:E3}");
            Assert.Equal(0.0f, maxV);
            Assert.Equal(0.0f, maxA);
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void Ltx2PipelineEndToEndGeneratesSyncedVideoAudioAndCachesPrompt()
    {
        var tinyCfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 1);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(tinyCfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);

        var opts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 2,
            Seed = 42,
            Upscale2x = true,
            UseDistilledSchedule = false,
            PromptTokenCount = 4
        };

        var r1 = pipe.Generate("glacier server corridor with cyan status LEDs", opts);
        Assert.False(pipe.LastPromptCacheHit);
        Assert.Equal(128, r1.Width);
        Assert.Equal(128, r1.Height);
        Assert.True(r1.HasAudio);
        Assert.Equal(24000, r1.AudioSampleRate);
        Assert.Equal(2, r1.AudioChannels);

        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_ltx2_pipe_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string wavPath = Path.Combine(tmpDir, "audio.wav");
            string mp4Path = Path.Combine(tmpDir, "video.mp4");
            r1.SaveWav(wavPath);
            r1.SaveMp4(mp4Path);
            Assert.True(new FileInfo(wavPath).Length > 1000);
            Assert.True(new FileInfo(mp4Path).Length > 1000);
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }

        // Second call with same prompt & new seed must hit LRU PromptEmbedCache
        var r2 = pipe.Generate("glacier server corridor with cyan status LEDs", opts with { Seed = 43 });
        Assert.True(pipe.LastPromptCacheHit);
        Assert.Equal(0.0, pipe.LastEncodeMilliseconds);
        Assert.True(r2.HasAudio);
    }

    [Fact]
    public void RealLtx2CheckpointMmapPackAndStreamBenchmark()
    {
        string? ltx2Dir = Environment.GetEnvironmentVariable("GLACIER_LTX2_DIR");
        if (string.IsNullOrWhiteSpace(ltx2Dir) || !Directory.Exists(ltx2Dir))
            return;

        string txDir = Path.Combine(ltx2Dir, "transformer");
        Assert.True(Directory.Exists(txDir), $"Missing transformer dir: {txDir}");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var cfg = Ltx2ModelConfig.LoadFromDirectory(ltx2Dir);
        using var store = ShardedSafetensorsStore.Open(txDir);
        long openMs = sw.ElapsedMilliseconds;
        _output.WriteLine($"[REAL LTX-2] mmap open: {openMs} ms | shards={store.ShardCount} | tensors={store.TensorCount}");
        Assert.True(store.TensorCount >= 3500);

        var bf16Layout = new Ltx2BlockSlabLayout(cfg.Transformer, Ltx2WeightPrecision.Bf16);
        var q8Layout = new Ltx2BlockSlabLayout(cfg.Transformer, Ltx2WeightPrecision.Q8_0);
        var q4Layout = new Ltx2BlockSlabLayout(cfg.Transformer, Ltx2WeightPrecision.Q4_0);
        _output.WriteLine($"[REAL LTX-2] Block 0 slab size: BF16={bf16Layout.TotalBytes / 1048576.0:F2} MB | Q8_0={q8Layout.TotalBytes / 1048576.0:F2} MB | Q4_0={q4Layout.TotalBytes / 1048576.0:F2} MB");
        _output.WriteLine($"[REAL LTX-2] Est 48-block DiT size: BF16={48.0 * bf16Layout.TotalBytes / 1073741824.0:F2} GB | Q8_0={48.0 * q8Layout.TotalBytes / 1073741824.0:F2} GB | Q4_0={48.0 * q4Layout.TotalBytes / 1073741824.0:F2} GB");

        sw.Restart();
        var (q8Slab, _) = Ltx2DiT.PackBlockFromStore(cfg.Transformer, q8Layout, store, blockIndex: 0);
        long packQ8Ms = sw.ElapsedMilliseconds;

        sw.Restart();
        var (q4Slab, _) = Ltx2DiT.PackBlockFromStore(cfg.Transformer, q4Layout, store, blockIndex: 0);
        long packQ4Ms = sw.ElapsedMilliseconds;
        _output.WriteLine($"[REAL LTX-2] Pack block 0 from BF16 mmap: Q8_0={packQ8Ms} ms | Q4_0={packQ4Ms} ms");

        using (var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda))
        {
            if (gpu != null)
            {
                using (var streamer = new AsyncBlockStreamer(gpu, (nuint)q4Slab.Length, usePinnedStaging: false))
                {
                    byte[][] ring = [q4Slab, q4Slab, q4Slab, q4Slab];
                    sw.Restart();
                    streamer.StreamBlocks(ring, (_, _, _) => { });
                    double streamMs = sw.Elapsed.TotalMilliseconds;
                    double gbps = (4.0 * q4Slab.Length / 1073741824.0) / Math.Max(1e-6, streamMs / 1000.0);
                    _output.WriteLine($"[REAL LTX-2] CUDA {gpu.DeviceName} AsyncBlockStreamer Q4_0 (4 blocks): {streamMs:F2} ms ({gbps:F2} GB/s H2D), peak VRAM={streamer.PeakResidentVramBytes / 1048576.0:F1} MB");
                }
                using (var streamer = new AsyncBlockStreamer(gpu, (nuint)q8Slab.Length, usePinnedStaging: false))
                {
                    byte[][] ring = [q8Slab, q8Slab, q8Slab, q8Slab];
                    sw.Restart();
                    streamer.StreamBlocks(ring, (_, _, _) => { });
                    double streamMs = sw.Elapsed.TotalMilliseconds;
                    double gbps = (4.0 * q8Slab.Length / 1073741824.0) / Math.Max(1e-6, streamMs / 1000.0);
                    _output.WriteLine($"[REAL LTX-2] CUDA {gpu.DeviceName} AsyncBlockStreamer Q8_0 (4 blocks): {streamMs:F2} ms ({gbps:F2} GB/s H2D), peak VRAM={streamer.PeakResidentVramBytes / 1048576.0:F1} MB");
                }
            }
        }

        if (Environment.GetEnvironmentVariable("GLACIER_LTX2_FULL_BENCH") != "1")
            return;

        string cachePath = Environment.GetEnvironmentVariable("GLACIER_LTX2_CACHE_PATH")
            ?? Path.Combine(ltx2Dir, "ltx2_19b_distilled.ltx2q4");
        string? loraPath = Environment.GetEnvironmentVariable("GLACIER_LTX2_LORA_PATH");
        if (string.IsNullOrWhiteSpace(loraPath))
        {
            string autoLora = Path.Combine(ltx2Dir, "ltx-2-19b-distilled-lora-384.safetensors");
            if (File.Exists(autoLora))
                loraPath = autoLora;
        }

        if (!File.Exists(cachePath))
        {
            using var loraStore = !string.IsNullOrWhiteSpace(loraPath) && File.Exists(loraPath)
                ? ShardedSafetensorsStore.Open(loraPath)
                : null;
            _output.WriteLine($"[REAL LTX-2 FULL] Building .ltx2q4 slab cache: {cachePath} (lora={loraPath ?? "none"})");
            sw.Restart();
            using var built = Ltx2DiT.LoadFromStore(cfg.Transformer, store, Ltx2WeightPrecision.Q4_0, loraStore, MediaDevicePreference.Cpu);
            long buildMs = sw.ElapsedMilliseconds;
            sw.Restart();
            Ltx2SlabCacheFile.Save(cachePath, built);
            long saveMs = sw.ElapsedMilliseconds;
            _output.WriteLine($"[REAL LTX-2 FULL] Built 48 Q4_0 blocks in {buildMs} ms (fused LoRA tensors={built.DistilledLoraTensorsFused}), saved {new FileInfo(cachePath).Length / 1073741824.0:F2} GB in {saveMs} ms");
        }

        sw.Restart();
        using var dit = Ltx2DiT.LoadFromSlabCache(cfg.Transformer, cachePath, Ltx2WeightPrecision.Q4_0, MediaDevicePreference.Cuda);
        long cachedOpenMs = sw.ElapsedMilliseconds;
        _output.WriteLine($"[REAL LTX-2 FULL] Cached mmap open: {cachedOpenMs} ms | backend={dit.ActiveBackend} | gpu={dit.GpuDeviceName} | inVramRope={dit.IsInVramSplitRopeActive} | loraFused={dit.DistilledLoraTensorsFused}");
        Assert.True(dit.IsMmapBacked);
        Assert.True(dit.IsGpuAccelerated);
        Assert.True(dit.IsInVramSplitRopeActive);

        // Real 512x320, 2.0s (49 frames @ 24 fps) => 7x10x16 = 1,120 video tokens + 50 audio frames
        const int vF = 7, vH = 10, vW = 16, aF = 50, txtTok = 16;
        var vLat = MakeRamp(vF * vH * vW * cfg.Transformer.InChannels, 0.5f);
        var aLat = MakeRamp(aF * cfg.Transformer.AudioInChannels, 0.5f);
        var vVel = new float[vLat.Length];
        var aVel = new float[aLat.Length];
        var vCtx = MakeRamp(txtTok * cfg.Transformer.CaptionChannels, 0.1f);
        var aCtx = MakeRamp(txtTok * cfg.Transformer.CaptionChannels, 0.1f);
        float[] sigmas = Ltx2Scheduler.BuildSigmas(8, vF * vH * vW, cfg.Scheduler, useDistilledSchedule: true);

        var totalSw = System.Diagnostics.Stopwatch.StartNew();
        for (int s = 0; s < sigmas.Length - 1; s++)
        {
            sw.Restart();
            dit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, sigmas[s], vCtx, txtTok, aCtx, txtTok, vVel, aVel);
            Ltx2Scheduler.EulerStep(vLat, vVel, sigmas[s], sigmas[s + 1]);
            Ltx2Scheduler.EulerStep(aLat, aVel, sigmas[s], sigmas[s + 1]);
            _output.WriteLine($"[REAL LTX-2 FULL] Step {s + 1}/8 (sigma {sigmas[s]:F3}->{sigmas[s + 1]:F3}): {sw.Elapsed.TotalMilliseconds:F1} ms | peakVRAM={dit.PeakStreamVramBytes / 1048576.0:F1} MB");
        }
        double totalSec = totalSw.Elapsed.TotalSeconds;
        _output.WriteLine($"[REAL LTX-2 FULL] 48-block x 8-step 512x320 2.0s TOTAL: {totalSec:F2} s ({totalSec / 8.0:F2} s/step) | peakVRAM={dit.PeakStreamVramBytes / 1048576.0:F1} MB | normV={Norm(vLat):F3} | normA={Norm(aLat):F3}");

        Assert.All(vLat, f => Assert.True(float.IsFinite(f)));
        Assert.All(aLat, f => Assert.True(float.IsFinite(f)));
        Assert.True(Norm(vLat) > 0.0);
        Assert.True(Norm(aLat) > 0.0);
    }

    private static void WriteMinimalSafetensors(string path, string tensorName, float[] values)
    {
        byte[] data = MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        string headerJson = $"{{\"{tensorName}\":{{\"dtype\":\"F32\",\"shape\":[{values.Length}],\"data_offsets\":[0,{data.Length}]}}}}";
        byte[] headerBytes = Encoding.UTF8.GetBytes(headerJson);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        Span<byte> lenBuf = stackalloc byte[8];
        BitConverter.TryWriteBytes(lenBuf, (ulong)headerBytes.Length);
        fs.Write(lenBuf);
        fs.Write(headerBytes);
        fs.Write(data);
    }

    private static float[] MakeRamp(int count, float scale)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = MathF.Sin((i + 1) * 0.37f) * scale;
        return arr;
    }

    private static double Norm(ReadOnlySpan<float> x)
    {
        double s = 0;
        for (int i = 0; i < x.Length; i++) s += (double)x[i] * x[i];
        return Math.Sqrt(s);
    }

    private static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / Math.Max(1e-12, Math.Sqrt(na * nb));
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++)
            m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }
}
