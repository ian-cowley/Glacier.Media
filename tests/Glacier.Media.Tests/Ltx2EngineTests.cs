namespace Glacier.Media.Tests;

using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Media.Image;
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

        // Also validate 256-element super-block Q4_K accuracy
        var w256 = new float[16 * 256];
        for (int i = 0; i < w256.Length; i++)
            w256[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.5);
        var q4k = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(16, 256, Ltx2WeightPrecision.Q4_K)];
        Ltx2WeightQuantizer.QuantizeFloatToQ4_K(w256, q4k, 16, 256);
        var dq4k = new float[w256.Length];
        Ltx2WeightQuantizer.DequantizeQ4_KToFloat(q4k, dq4k, 16, 256);
        double cosQ4K = Cosine(w256, dq4k);

        _output.WriteLine($"Q8_0 cos={cosQ8:F6}, Q4_0 cos={cosQ4:F6}, Q4_K cos={cosQ4K:F6}");
        Assert.True(cosQ8 > 0.999, $"Expected Q8_0 cosine > 0.999, got {cosQ8}");
        Assert.True(cosQ4 > 0.985, $"Expected Q4_0 cosine > 0.985, got {cosQ4}");
        Assert.True(cosQ4K > 0.99, $"Expected Q4_K cosine > 0.99, got {cosQ4K}");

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
        // Use 256-aligned inner dims so Q4_K INT8 Tensor Core mma_q8 path runs end-to-end
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 2, videoHeads: 8, videoHeadDim: 32, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        var vLat = MakeRamp(2 * 2 * 4 * cfg.InChannels, 0.1f); // 16 tokens -> triggers mma_q8 (batchSize >= 16)
        var aLat = MakeRamp(16 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(4 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(4 * cfg.CaptionChannels, 0.08f);

        foreach (var precision in new[] { Ltx2WeightPrecision.Bf16, Ltx2WeightPrecision.Q8_0, Ltx2WeightPrecision.Q4_0, Ltx2WeightPrecision.Q4_K })
        {
            using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 31, precision, MediaDevicePreference.Cpu);
            using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 31, precision, MediaDevicePreference.Cuda);

            Assert.Equal("Cpu", cpuDit.ActiveBackend);
            Assert.True(gpuDit.IsGpuAccelerated, $"Expected CUDA acceleration for {precision}");
            Assert.True(gpuDit.IsInVramSplitRopeActive, $"Expected in-VRAM rope_split_headband_in_vram kernel for {precision}");
            Assert.True(gpuDit.IsFlashAttentionActive, $"Expected FlashAttention kernels (attention_bidirectional_flash_batch / attention_cross_flash_batch) for {precision}");

            var cpuV = new float[vLat.Length]; var cpuA = new float[aLat.Length];
            var gpuV = new float[vLat.Length]; var gpuA = new float[aLat.Length];

            cpuDit.PredictVelocity(vLat, 2, 2, 4, aLat, 16, 0.725f, vCtx, 4, aCtx, 4, cpuV, cpuA);
            gpuDit.PredictVelocity(vLat, 2, 2, 4, aLat, 16, 0.725f, vCtx, 4, aCtx, 4, gpuV, gpuA);

            double cosV = Cosine(cpuV, gpuV);
            double cosA = Cosine(cpuA, gpuA);
            float maxV = MaxAbsDiff(cpuV, gpuV);
            float maxA = MaxAbsDiff(cpuA, gpuA);
            _output.WriteLine($"{precision}: gpu={gpuDit.GpuDeviceName}, inVramRope={gpuDit.IsInVramSplitRopeActive}, flashAttn={gpuDit.IsFlashAttentionActive}, slab={gpuDit.BlockSlabBytes / 1024.0:F1}KB, cosV={cosV:F6}, cosA={cosA:F6}, maxV={maxV:E3}, maxA={maxA:E3}");

            double minCos = precision switch
            {
                Ltx2WeightPrecision.Q4_K => 0.995, // Q8_1 activation quant on INT8 Tensor Cores
                Ltx2WeightPrecision.Q8_0 => 0.9995, // Q8_1 activation quant on INT8 Tensor Cores
                _ => 0.9999
            };
            float maxTol = precision is Ltx2WeightPrecision.Q4_K or Ltx2WeightPrecision.Q8_0 ? 0.15f : 5e-2f;
            Assert.True(cosV > minCos, $"Video cosine parity failed for {precision}: {cosV}");
            Assert.True(cosA > minCos, $"Audio cosine parity failed for {precision}: {cosA}");
            Assert.True(maxV < maxTol, $"Video maxAbsDiff too large for {precision}: {maxV}");
            Assert.True(maxA < maxTol, $"Audio maxAbsDiff too large for {precision}: {maxA}");
        }
    }

    [CudaFact(requireModel: false)]
    public void Ltx2DiT_MultiLayerLargeDimsAndPreQuantText_CpuVsGpuParity()
    {
        // Exercises v1.10.0 fast paths missed by tiny 2-layer test:
        // - numLayers = 6 -> BlockGraphs[0..1] re-launched on blocks 2..5
        // - vDim = 1024 -> LaunchAdaLn uses 256 threads
        // - numVTxt = 32, numATxt = 32 -> vTxtPreQ = true, aTxtPreQ = true
        // - AsyncBlockStreamer triple-overlap slot reuse across 6 layers & 2 consecutive steps
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 6, videoHeads: 8, videoHeadDim: 128, audioHeads: 8, audioHeadDim: 64, captionDim: 512, latentChannels: 16).Transformer;
        var vLat1 = MakeRamp(2 * 4 * 4 * cfg.InChannels, 0.1f); // 32 video tokens
        var aLat1 = MakeRamp(32 * cfg.AudioInChannels, -0.15f);
        var vCtx1 = MakeRamp(32 * cfg.CaptionChannels, 0.05f);
        var aCtx1 = MakeRamp(32 * cfg.CaptionChannels, 0.08f);

        var vLat2 = MakeRamp(2 * 4 * 4 * cfg.InChannels, -0.07f);
        var aLat2 = MakeRamp(32 * cfg.AudioInChannels, 0.12f);
        var vCtx2 = MakeRamp(32 * cfg.CaptionChannels, -0.06f);
        var aCtx2 = MakeRamp(32 * cfg.CaptionChannels, 0.04f);

        string? prevNoGraph = Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPH");
        try
        {
            foreach (bool disableGraph in new[] { false, true })
            {
                Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPH", disableGraph ? "1" : null);
                foreach (var precision in new[] { Ltx2WeightPrecision.Q8_0, Ltx2WeightPrecision.Q4_K })
                {
                    using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 73, precision, MediaDevicePreference.Cpu);
                    using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 73, precision, MediaDevicePreference.Cuda);

                    Assert.True(gpuDit.IsGpuAccelerated);
                    Assert.Equal(!disableGraph, gpuDit.IsCudaGraphEnabled);

                    var cpuV = new float[vLat1.Length]; var cpuA = new float[aLat1.Length];
                    var gpuV = new float[vLat1.Length]; var gpuA = new float[aLat1.Length];

                    // Step 1 (captures graphs for slot 0/1 when enabled, re-launches on blocks 2..5)
                    cpuDit.PredictVelocity(vLat1, 2, 4, 4, aLat1, 32, 0.725f, vCtx1, 32, aCtx1, 32, cpuV, cpuA);
                    gpuDit.PredictVelocity(vLat1, 2, 4, 4, aLat1, 32, 0.725f, vCtx1, 32, aCtx1, 32, gpuV, gpuA);

                    double cosV1 = Cosine(cpuV, gpuV);
                    double cosA1 = Cosine(cpuA, gpuA);
                    float maxV1 = MaxAbsDiff(cpuV, gpuV);
                    float maxA1 = MaxAbsDiff(cpuA, gpuA);

                    // Step 2 (re-uses captured graphs on all 6 blocks with new activations & text context)
                    cpuDit.PredictVelocity(vLat2, 2, 4, 4, aLat2, 32, 0.3125f, vCtx2, 32, aCtx2, 32, cpuV, cpuA);
                    gpuDit.PredictVelocity(vLat2, 2, 4, 4, aLat2, 32, 0.3125f, vCtx2, 32, aCtx2, 32, gpuV, gpuA);

                    double cosV2 = Cosine(cpuV, gpuV);
                    double cosA2 = Cosine(cpuA, gpuA);
                    float maxV2 = MaxAbsDiff(cpuV, gpuV);
                    float maxA2 = MaxAbsDiff(cpuA, gpuA);

                    _output.WriteLine($"[MultiLayer {precision} graph={!disableGraph}] step1 cosV={cosV1:F6} cosA={cosA1:F6} maxV={maxV1:E3} maxA={maxA1:E3} | step2 cosV={cosV2:F6} cosA={cosA2:F6} maxV={maxV2:E3} maxA={maxA2:E3}");
                    Assert.True(cosV1 > 0.995, $"Step1 V parity failed ({precision}, graph={!disableGraph}): cos={cosV1}");
                    Assert.True(cosA1 > 0.995, $"Step1 A parity failed ({precision}, graph={!disableGraph}): cos={cosA1}");
                    Assert.True(cosV2 > 0.995, $"Step2 V parity failed ({precision}, graph={!disableGraph}): cos={cosV2}");
                    Assert.True(cosA2 > 0.995, $"Step2 A parity failed ({precision}, graph={!disableGraph}): cos={cosA2}");
                }
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPH", prevNoGraph);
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

        string precEnv = (Environment.GetEnvironmentVariable("GLACIER_LTX2_PRECISION") ?? "q4_k").Trim().ToLowerInvariant();
        Ltx2WeightPrecision benchPrec = precEnv switch
        {
            "q4_k" => Ltx2WeightPrecision.Q4_K,
            "q8_0" => Ltx2WeightPrecision.Q8_0,
            "q4_0" => Ltx2WeightPrecision.Q4_0,
            _ => Ltx2WeightPrecision.Q4_K
        };
        string defaultExt = benchPrec switch
        {
            Ltx2WeightPrecision.Q4_K => "ltx2q4k",
            Ltx2WeightPrecision.Q8_0 => "ltx2q8",
            _ => "ltx2q4"
        };
        string cachePath = Environment.GetEnvironmentVariable("GLACIER_LTX2_CACHE_PATH")
            ?? Path.Combine(ltx2Dir, $"ltx2_19b_distilled.{defaultExt}");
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
            _output.WriteLine($"[REAL LTX-2 FULL] Building {benchPrec} slab cache: {cachePath} (lora={loraPath ?? "none"})");
            sw.Restart();
            using var built = Ltx2DiT.LoadFromStore(cfg.Transformer, store, benchPrec, loraStore, MediaDevicePreference.Cpu);
            long buildMs = sw.ElapsedMilliseconds;
            sw.Restart();
            Ltx2SlabCacheFile.Save(cachePath, built);
            long saveMs = sw.ElapsedMilliseconds;
            _output.WriteLine($"[REAL LTX-2 FULL] Built 48 {benchPrec} blocks in {buildMs} ms (fused LoRA tensors={built.DistilledLoraTensorsFused}), saved {new FileInfo(cachePath).Length / 1073741824.0:F2} GB in {saveMs} ms");
        }

        sw.Restart();
        using var dit = Ltx2DiT.LoadFromSlabCache(cfg.Transformer, cachePath, benchPrec, MediaDevicePreference.Cuda);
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

    [Fact]
    public void Gemma3JsonTokenizer_EncodesLeftPaddedWithBosAndMerges()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_gemma3_tok_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string tokPath = Path.Combine(tmpDir, "tokenizer.json");
            File.WriteAllText(tokPath, """
            {
              "added_tokens": [
                {"id": 0, "content": "<pad>"},
                {"id": 1, "content": "<eos>"},
                {"id": 2, "content": "<bos>"},
                {"id": 3, "content": "<unk>"}
              ],
              "model": {
                "vocab": {
                  "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
                  "a": 4, "b": 5, "ab": 6, "\u2581": 7, "\u2581c": 8, "c": 9
                },
                "merges": ["a b", "\u2581 c"]
              }
            }
            """);

            var tok = new Gemma3JsonTokenizer(tokPath);
            var (ids, mask) = tok.EncodeLeftPadded("ab c", maxLength: 8);
            Assert.Equal(8, ids.Length);
            Assert.Equal(8, mask.Length);
            // Expected body: <bos>(2), ab(6), _c(8) => 5 leading pads
            Assert.Equal([0, 0, 0, 0, 0, 2, 6, 8], ids);
            Assert.Equal([0, 0, 0, 0, 0, 1, 1, 1], mask);
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void Ltx2RoPE_ExactHeadBandVideoAudioAndConnector_PreservesNorm()
    {
        void Check(float[] cos, float[] sin, int tokens, int heads, int headDim)
        {
            Assert.Equal(tokens * heads * (headDim / 2), cos.Length);
            Assert.Equal(cos.Length, sin.Length);
            var rng = new Random(17 + headDim);
            var q = new float[tokens * heads * headDim];
            for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            double before = Norm(q);
            Ltx2RoPE.ApplyHeadBandSplitRoPECpu(q, cos, sin, tokens, heads, headDim);
            double after = Norm(q);
            Assert.InRange(Math.Abs(before - after), 0.0, 1e-3);
        }

        var (vc, vs) = Ltx2RoPE.BuildExactVideo3D(2, 3, 4, numHeads: 4, headDim: 32);
        Check(vc, vs, tokens: 24, heads: 4, headDim: 32);

        var (cac, cas) = Ltx2RoPE.BuildExactVideoCrossAttn1D(2, 3, 4, audioHeads: 4, audioHeadDim: 16);
        Check(cac, cas, tokens: 24, heads: 4, headDim: 16);

        var (ac, as_) = Ltx2RoPE.BuildExactAudio1D(6, audioHeads: 4, audioHeadDim: 16);
        Check(ac, as_, tokens: 6, heads: 4, headDim: 16);

        var (cc, cs) = Ltx2RoPE.BuildExactConnector1D(8, numHeads: 4, headDim: 32);
        Check(cc, cs, tokens: 8, heads: 4, headDim: 32);
    }

    [Fact]
    public void RealLtx2EndToEndPhotorealisticMp4AndWav()
    {
        string? ltx2Dir = Environment.GetEnvironmentVariable("GLACIER_LTX2_DIR");
        string? outDir = Environment.GetEnvironmentVariable("GLACIER_LTX2_E2E_OUT_DIR");
        if (string.IsNullOrWhiteSpace(ltx2Dir) || string.IsNullOrWhiteSpace(outDir) || !Directory.Exists(ltx2Dir))
            return;

        Directory.CreateDirectory(outDir);
        string cachePath = Environment.GetEnvironmentVariable("GLACIER_LTX2_CACHE_PATH")
            ?? Path.Combine(ltx2Dir, "ltx2_19b_distilled.ltx2q4k");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var pipe = Ltx2GenerationPipeline.LoadFromDirectory(
            ltx2Dir,
            Ltx2WeightPrecision.Q4_K,
            devicePreference: MediaDevicePreference.Cuda,
            slabCachePath: cachePath,
            loadRealTextAndDecoders: true);
        long loadMs = sw.ElapsedMilliseconds;
        Assert.True(pipe.HasTrainedTextEncoder, "Expected real Gemma 3 + Connectors loaded.");
        Assert.True(pipe.HasTrainedDecoders, "Expected real Video VAE + Audio VAE + Vocoder loaded.");

        const string prompt = "A cinematic close-up of a glowing cyan server rack in a dark modern data center with soft rain tapping against a glass window, gentle camera dolly in, realistic lighting, crisp mechanical fan hum and rain audio";
        var opts = new Ltx2GenerationOptions
        {
            Width = 512,
            Height = 320,
            DurationSec = 2.0f,
            Fps = 24,
            NumSteps = 8,
            Seed = 42,
            Upscale2x = false,
            UseDistilledSchedule = true,
            PromptTokenCount = 128,
            WeightPrecision = Ltx2WeightPrecision.Q4_K,
            DevicePreference = MediaDevicePreference.Cuda
        };

        sw.Restart();
        VideoGenerationResult res = pipe.Generate(prompt, opts);
        long genMs = sw.ElapsedMilliseconds;

        string mp4Path = Path.Combine(outDir, "ltx2_native.mp4");
        string wavPath = Path.Combine(outDir, "ltx2_native.wav");
        res.SaveMp4(mp4Path);
        res.SaveWav(wavPath);

        int[] keyIdx = [0, res.Frames.Count / 2, res.Frames.Count - 1];
        foreach (int fi in keyIdx)
        {
            byte[] rgb = res.Frames[fi];
            string pngPath = Path.Combine(outDir, $"frame_{fi:D2}.png");
            PngWriter.SavePng24(pngPath, rgb, res.Width, res.Height);

            byte mn = 255, mx = 0;
            double sum = 0, sumSq = 0;
            for (int i = 0; i < rgb.Length; i++)
            {
                byte v = rgb[i];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += v;
                sumSq += (double)v * v;
            }
            double mean = sum / rgb.Length;
            double std = Math.Sqrt(Math.Max(0.0, sumSq / rgb.Length - mean * mean));
            _output.WriteLine($"[E2E LTX-2] frame_{fi:D2}.png: min={mn} max={mx} mean={mean:F2} std={std:F2}");
            Assert.True(std > 2.0, $"Frame {fi} looks flat/degenerate (std={std:F2})");
        }

        float[] pcm = res.AudioSamples ?? [];
        double aSumSq = 0, aPeak = 0;
        for (int i = 0; i < pcm.Length; i++)
        {
            double a = Math.Abs(pcm[i]);
            if (a > aPeak) aPeak = a;
            aSumSq += a * a;
        }
        double aRms = pcm.Length > 0 ? Math.Sqrt(aSumSq / pcm.Length) : 0.0;
        _output.WriteLine($"[E2E LTX-2] VaeGpuIm2Col={pipe.IsVideoVaeGpuIm2ColActive} | LoadMs={loadMs} | EncodeMs={pipe.LastEncodeMilliseconds:F1} | DenoiseMs={pipe.LastDenoiseMilliseconds:F1} | DecodeMs={pipe.LastDecodeMilliseconds:F1} | TotalGenMs={genMs} | PeakVRAM={pipe.PeakStreamVramBytes / 1048576.0:F1} MB");
        _output.WriteLine($"[E2E LTX-2] Audio: samples={pcm.Length} sr={res.AudioSampleRate} ch={res.AudioChannels} rms={aRms:F4} peak={aPeak:F4} | mp4={new FileInfo(mp4Path).Length} B | wav={new FileInfo(wavPath).Length} B");
        Assert.True(res.HasAudio && pcm.Length > 0 && aPeak > 1e-4);
    }

    [Fact]
    public void TinyLtx2DiTCpuVsHipParity()
    {
        if (!MediaGpuRuntime.IsHipAvailable)
        {
            _output.WriteLine("AMD HIP runtime not detected; skipping HIP DiT parity test.");
            return;
        }

        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 2, videoHeads: 8, videoHeadDim: 32, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        var vLat = MakeRamp(2 * 2 * 4 * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(16 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(4 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(4 * cfg.CaptionChannels, 0.08f);

        foreach (var precision in new[] { Ltx2WeightPrecision.Bf16, Ltx2WeightPrecision.Q8_0, Ltx2WeightPrecision.Q4_K })
        {
            using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 41, precision, MediaDevicePreference.Cpu);
            using var hipDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 41, precision, MediaDevicePreference.Hip);

            Assert.Equal("Hip", hipDit.ActiveBackend);
            Assert.True(hipDit.IsGpuAccelerated, $"Expected HIP acceleration for {precision}");
            Assert.True(hipDit.IsInVramSplitRopeActive, $"Expected HIP in-VRAM split RoPE for {precision}");
            Assert.True(hipDit.IsFlashAttentionActive, $"Expected HIP FlashAttention for {precision}");

            var cpuV = new float[vLat.Length]; var cpuA = new float[aLat.Length];
            var hipV = new float[vLat.Length]; var hipA = new float[aLat.Length];
            cpuDit.PredictVelocity(vLat, 2, 2, 4, aLat, 16, 0.725f, vCtx, 4, aCtx, 4, cpuV, cpuA);
            hipDit.PredictVelocity(vLat, 2, 2, 4, aLat, 16, 0.725f, vCtx, 4, aCtx, 4, hipV, hipA);

            double cosV = Cosine(cpuV, hipV);
            double cosA = Cosine(cpuA, hipA);
            _output.WriteLine($"[HIP] {precision}: dev={hipDit.GpuDeviceName}, flash={hipDit.IsFlashAttentionActive}, cosV={cosV:F6}, cosA={cosA:F6}");
            double minCos = precision == Ltx2WeightPrecision.Q4_K ? 0.995 : (precision == Ltx2WeightPrecision.Q8_0 ? 0.9995 : 0.9999);
            Assert.True(cosV > minCos, $"HIP Video cosine parity failed for {precision}: {cosV}");
            Assert.True(cosA > minCos, $"HIP Audio cosine parity failed for {precision}: {cosA}");
        }
    }

    [Fact]
    public void TinyLtx2DiTCpuVsMetalParity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            _output.WriteLine("Not macOS; skipping Apple Metal DiT parity test.");
            return;
        }

        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 2, videoHeads: 8, videoHeadDim: 32, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        var vLat = MakeRamp(2 * 2 * 4 * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(16 * cfg.AudioInChannels, -0.15f);
        var vCtx = MakeRamp(4 * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(4 * cfg.CaptionChannels, 0.08f);

        foreach (var precision in new[] { Ltx2WeightPrecision.Bf16, Ltx2WeightPrecision.Q8_0, Ltx2WeightPrecision.Q4_K })
        {
            using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 53, precision, MediaDevicePreference.Cpu);
            using var metalDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 53, precision, MediaDevicePreference.Metal);

            Assert.Equal("Metal", metalDit.ActiveBackend);
            Assert.True(metalDit.IsGpuAccelerated, $"Expected Metal acceleration for {precision}");
            Assert.True(metalDit.IsInVramSplitRopeActive, $"Expected Metal split RoPE for {precision}");
            Assert.True(metalDit.IsFlashAttentionActive, $"Expected Metal FlashAttention for {precision}");

            var cpuV = new float[vLat.Length]; var cpuA = new float[aLat.Length];
            var mtlV = new float[vLat.Length]; var mtlA = new float[aLat.Length];
            cpuDit.PredictVelocity(vLat, 2, 2, 4, aLat, 16, 0.725f, vCtx, 4, aCtx, 4, cpuV, cpuA);
            metalDit.PredictVelocity(vLat, 2, 2, 4, aLat, 16, 0.725f, vCtx, 4, aCtx, 4, mtlV, mtlA);

            double cosV = Cosine(cpuV, mtlV);
            double cosA = Cosine(cpuA, mtlA);
            _output.WriteLine($"[METAL] {precision}: dev={metalDit.GpuDeviceName}, flash={metalDit.IsFlashAttentionActive}, cosV={cosV:F6}, cosA={cosA:F6}");
            Assert.True(cosV > 0.995, $"Metal Video cosine parity failed for {precision}: {cosV}");
            Assert.True(cosA > 0.995, $"Metal Audio cosine parity failed for {precision}: {cosA}");
        }
    }

    [Fact]
    public void Ltx2VideoVaeEncoderDecoder_RoundTripAndI2VConditioningTest()
    {
        const int w = 64, h = 64;
        var img = new byte[w * h * 3];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int o = (y * w + x) * 3;
                img[o] = (byte)(x * 4);
                img[o + 1] = (byte)(y * 4);
                img[o + 2] = (byte)((x + y) * 2);
            }

        using var cpuEnc = Ltx2RealVideoVaeEncoder.CreateSyntheticForTest(latentChannels: 16, devicePreference: MediaDevicePreference.Cpu, seed: 101);
        var (cpuLat, latT, latH, latW) = cpuEnc.EncodeImage(img, w, h);
        Assert.Equal(1, latT);
        Assert.Equal(2, latH);
        Assert.Equal(2, latW);
        Assert.All(cpuLat, f => Assert.True(float.IsFinite(f)));

        if (MediaGpuRuntime.IsCudaAvailable)
        {
            using var cudaEnc = Ltx2RealVideoVaeEncoder.CreateSyntheticForTest(latentChannels: 16, devicePreference: MediaDevicePreference.Cuda, seed: 101);
            Assert.True(cudaEnc.IsGpuIm2ColActive);
            Assert.True(cudaEnc.IsFullGpuResidentActive);
            var (gpuLat, _, _, _) = cudaEnc.EncodeImage(img, w, h);
            double cos = Cosine(cpuLat, gpuLat);
            _output.WriteLine($"[VAE Enc] CUDA resident vs CPU cos={cos:F6}");
            Assert.True(cos > 0.999, $"Expected CUDA VAE encoder cosine > 0.999, got {cos}");
        }

        if (MediaGpuRuntime.IsHipAvailable)
        {
            using var hipEnc = Ltx2RealVideoVaeEncoder.CreateSyntheticForTest(latentChannels: 16, devicePreference: MediaDevicePreference.Hip, seed: 101);
            Assert.True(hipEnc.IsGpuIm2ColActive);
            Assert.True(hipEnc.IsFullGpuResidentActive);
            var (hipLat, _, _, _) = hipEnc.EncodeImage(img, w, h);
            double cos = Cosine(cpuLat, hipLat);
            _output.WriteLine($"[VAE Enc] HIP resident vs CPU cos={cos:F6}");
            Assert.True(cos > 0.999, $"Expected HIP VAE encoder cosine > 0.999, got {cos}");
        }

        if (OperatingSystem.IsMacOS())
        {
            using var mtlEnc = Ltx2RealVideoVaeEncoder.CreateSyntheticForTest(latentChannels: 16, devicePreference: MediaDevicePreference.Metal, seed: 101);
            Assert.True(mtlEnc.IsMetalAccelerated);
            var (mtlLat, _, _, _) = mtlEnc.EncodeImage(img, w, h);
            double cos = Cosine(cpuLat, mtlLat);
            _output.WriteLine($"[VAE Enc] Metal resident vs CPU cos={cos:F6}");
            Assert.True(cos > 0.995, $"Expected Metal VAE encoder cosine > 0.995, got {cos}");
        }

        // Verify I2V + FLF2V conditioning alters output cleanly vs unconditioned T2V
        var tinyCfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 1);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(tinyCfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        var baseOpts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 2,
            Seed = 99,
            Upscale2x = false,
            UseDistilledSchedule = false,
            PromptTokenCount = 4
        };
        var t2v = pipe.Generate("glowing server rack", baseOpts);
        var flf = pipe.Generate("glowing server rack", baseOpts with
        {
            FirstFrameRgb = img,
            FirstFrameWidth = w,
            FirstFrameHeight = h,
            LastFrameRgb = img,
            LastFrameWidth = w,
            LastFrameHeight = h,
            ConditioningStrength = 1.0f
        });
        Assert.True(flf.HasAudio && flf.Frames.Count == t2v.Frames.Count);
        int diffBytes = 0;
        for (int i = 0; i < t2v.Frames[0].Length; i++)
            if (t2v.Frames[0][i] != flf.Frames[0][i]) diffBytes++;
        Assert.True(diffBytes > 100, "Expected I2V/FLF2V conditioning to change generated frame 0.");
    }

    [Fact]
    public void RealLtx2ImageToVideoEndToEnd()
    {
        string? ltx2Dir = Environment.GetEnvironmentVariable("GLACIER_LTX2_DIR");
        string? inputPng = Environment.GetEnvironmentVariable("GLACIER_LTX2_I2V_INPUT_PNG");
        string? outDir = Environment.GetEnvironmentVariable("GLACIER_LTX2_I2V_OUT_DIR");
        if (string.IsNullOrWhiteSpace(ltx2Dir) || string.IsNullOrWhiteSpace(inputPng) || string.IsNullOrWhiteSpace(outDir) || !File.Exists(inputPng))
            return;

        Directory.CreateDirectory(outDir);
        string cachePath = Environment.GetEnvironmentVariable("GLACIER_LTX2_CACHE_PATH")
            ?? Path.Combine(ltx2Dir, "ltx2_19b_distilled.ltx2q4k");

        var (rgb, inW, inH) = ImageDecoder.Load(inputPng);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var pipe = Ltx2GenerationPipeline.LoadFromDirectory(
            ltx2Dir,
            Ltx2WeightPrecision.Q4_K,
            devicePreference: MediaDevicePreference.Cuda,
            slabCachePath: cachePath,
            loadRealTextAndDecoders: true);
        long loadMs = sw.ElapsedMilliseconds;

        const string prompt = "Slow cinematic camera zoom into the glowing cyan server rack as LEDs pulse subtly and soft rain streaks down the dark glass window, crisp fan hum and gentle rain audio";
        var opts = new Ltx2GenerationOptions
        {
            Width = 512,
            Height = 320,
            DurationSec = 2.0f,
            Fps = 24,
            NumSteps = 8,
            Seed = 77,
            Upscale2x = false,
            UseDistilledSchedule = true,
            PromptTokenCount = 128,
            WeightPrecision = Ltx2WeightPrecision.Q4_K,
            DevicePreference = MediaDevicePreference.Cuda,
            FirstFrameRgb = rgb,
            FirstFrameWidth = inW,
            FirstFrameHeight = inH,
            ConditioningStrength = 1.0f
        };

        sw.Restart();
        VideoGenerationResult res = pipe.Generate(prompt, opts);
        long genMs = sw.ElapsedMilliseconds;

        string mp4Path = Path.Combine(outDir, "i2v_native.mp4");
        string wavPath = Path.Combine(outDir, "i2v_native.wav");
        res.SaveMp4(mp4Path);
        res.SaveWav(wavPath);

        int[] keyIdx = [0, res.Frames.Count / 2, res.Frames.Count - 1];
        foreach (int fi in keyIdx)
            PngWriter.SavePng24(Path.Combine(outDir, $"i2v_frame_{fi:D2}.png"), res.Frames[fi], res.Width, res.Height);

        _output.WriteLine($"[I2V LTX-2] VaeGpuIm2Col={pipe.IsVideoVaeGpuIm2ColActive} | LoadMs={loadMs} | ImgEncMs={pipe.LastImageEncodeMilliseconds:F1} | TxtEncMs={pipe.LastEncodeMilliseconds:F1} | DenoiseMs={pipe.LastDenoiseMilliseconds:F1} | DecodeMs={pipe.LastDecodeMilliseconds:F1} | TotalGenMs={genMs} | mp4={new FileInfo(mp4Path).Length} B | wav={new FileInfo(wavPath).Length} B");
        Assert.True(res.HasAudio && res.Frames.Count > 10 && new FileInfo(mp4Path).Length > 50_000);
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
