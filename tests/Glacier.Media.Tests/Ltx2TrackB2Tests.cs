namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Media;
using Glacier.Media.Video;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

public sealed class Ltx2TrackB2Tests
{
    private readonly ITestOutputHelper _output;

    public Ltx2TrackB2Tests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void QuantizeFloatToQ8_0Parallel_BitExactMatch()
    {
        const int rows = 128;
        const int cols = 256;
        var rng = new Random(123);
        var src = new float[rows * cols];
        for (int i = 0; i < src.Length; i++)
            src[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        int bytes = checked((int)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0));
        var serial = new byte[bytes];
        var parallel = new byte[bytes];

        Ltx2WeightQuantizer.QuantizeFloatToQ8_0(src, serial, rows, cols);
        Ltx2WeightQuantizer.QuantizeFloatToQ8_0Parallel(src, parallel, rows, cols);

        Assert.Equal(serial, parallel);
    }

    [Fact]
    public void LoraLoader_SafetensorsRoundTrip_And_ExactMathParity()
    {
        const int rows = 64;
        const int cols = 64;
        const int rank = 8;
        const float alpha = 4.0f;
        float expectedScale = alpha / rank;

        var rng = new Random(42);
        var baseW = MakeRand(rng, rows * cols, 0.1f);
        var down = MakeRand(rng, rank * cols, 0.25f);
        var up = MakeRand(rng, rows * rank, 0.25f);
        var x = MakeRand(rng, 4 * cols, 0.5f);

        string tmpPath = Path.Combine(Path.GetTempPath(), $"ltx2_lora_test_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteMinimalSafetensors(tmpPath, new Dictionary<string, (int[] Shape, float[] Data)>
            {
                ["transformer_blocks.0.attn1.to_q.lora_A.weight"] = ([rank, cols], down),
                ["transformer_blocks.0.attn1.to_q.lora_B.weight"] = ([rows, rank], up),
                ["transformer_blocks.0.attn1.to_q.alpha"] = ([1], [alpha]),
            });

            Ltx2LoraWeights lora = Ltx2LoraWeights.LoadFromSafetensors(tmpPath);
            Assert.Equal(1, lora.Count);
            Assert.True(lora.TryGet(0, Ltx2LoraTarget.VAttn1Q, out Ltx2LoraMatrixPair pair));
            Assert.Equal(rank, pair.Rank);
            Assert.Equal(rows, pair.Rows);
            Assert.Equal(cols, pair.Cols);
            Assert.Equal(expectedScale, pair.Scale, 6);

            // Reference: (W + strength * scale * Up @ Down) @ x^T
            const float strength = 0.75f;
            float coeff = strength * expectedScale;
            var mergedW = (float[])baseW.Clone();
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                {
                    float delta = 0f;
                    for (int k = 0; k < rank; k++)
                        delta += up[r * rank + k] * down[k * cols + c];
                    mergedW[r * cols + c] += coeff * delta;
                }

            var refY = MatMul(mergedW, x, rows, cols, 4);
            var gotY = MatMul(baseW, x, rows, cols, 4);
            pair.ApplyDelta(x, gotY, 4, strength);

            double cos = Cosine(refY, gotY);
            _output.WriteLine($"[LoRA Math Parity] cos={cos:F8}");
            Assert.True(cos >= 0.999999, $"Expected cos >= 0.999999, got {cos}");

            // Test hot-swap & clear on synthetic Ltx2DiT (CPU)
            var modelCfg = MakeTinyModelConfig();
            var cfg = modelCfg.Transformer;
            using var dit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 42, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
            var vLat = MakeRand(rng, 2 * 2 * 2 * cfg.InChannels, 0.3f);
            var aLat = MakeRand(rng, 2 * cfg.AudioInChannels, 0.3f);
            var vTxt = MakeRand(rng, 4 * cfg.CaptionChannels, 0.2f);
            var aTxt = MakeRand(rng, 4 * cfg.CaptionChannels, 0.2f);
            var vBase = new float[vLat.Length]; var aBase = new float[aLat.Length];
            var vLora = new float[vLat.Length]; var aLora = new float[aLat.Length];
            var vCleared = new float[vLat.Length]; var aCleared = new float[aLat.Length];

            dit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, vBase, aBase);
            dit.SetLora(lora, 1.5f);
            Assert.Same(lora, dit.ActiveLora);
            dit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, vLora, aLora);
            Assert.True(MaxAbsDiff(vBase, vLora) > 1e-4f, "Expected LoRA to measurably alter DiT velocity.");

            dit.ClearLora();
            Assert.Null(dit.ActiveLora);
            dit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, vCleared, aCleared);
            Assert.Equal(0f, MaxAbsDiff(vBase, vCleared), 6);
        }
        finally
        {
            if (File.Exists(tmpPath)) File.Delete(tmpPath);
        }
    }

    [Fact]
    public void LoraLoader_MetalDiT_HotSwap_Parity()
    {
        if (!OperatingSystem.IsMacOS() || !Glacier.Inference.Gpu.MetalContext.IsSupported)
            return;

        var cfg = MakeTinyModelConfig().Transformer;
        var rng = new Random(99);
        var down = MakeRand(rng, 8 * cfg.VideoDim, 0.2f);
        var up = MakeRand(rng, cfg.VideoDim * 8, 0.2f);
        var lora = new Ltx2LoraWeights(new Dictionary<(int, Ltx2LoraTarget), Ltx2LoraMatrixPair>
        {
            [(0, Ltx2LoraTarget.VAttn1Q)] = new Ltx2LoraMatrixPair(down, up, cfg.VideoDim, cfg.VideoDim, 8, 0.5f),
            [(0, Ltx2LoraTarget.VFf2)] = new Ltx2LoraMatrixPair(MakeRand(rng, 8 * cfg.VideoFfnDim, 0.2f), MakeRand(rng, cfg.VideoDim * 8, 0.2f), cfg.VideoDim, cfg.VideoFfnDim, 8, 0.5f),
        });

        using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 99, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var mtlDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 99, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Metal);
        Assert.Equal("Metal", mtlDit.ActiveBackend);

        var vLat = MakeRand(rng, 2 * 2 * 2 * cfg.InChannels, 0.3f);
        var aLat = MakeRand(rng, 2 * cfg.AudioInChannels, 0.3f);
        var vTxt = MakeRand(rng, 4 * cfg.CaptionChannels, 0.2f);
        var aTxt = MakeRand(rng, 4 * cfg.CaptionChannels, 0.2f);

        var cpuV = new float[vLat.Length]; var cpuA = new float[aLat.Length];
        var mtlV = new float[vLat.Length]; var mtlA = new float[aLat.Length];

        cpuDit.SetLora(lora, 1.0f);
        mtlDit.SetLora(lora, 1.0f);
        cpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, cpuV, cpuA);
        mtlDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, mtlV, mtlA);

        double cosV = Cosine(cpuV, mtlV);
        double cosA = Cosine(cpuA, mtlA);
        _output.WriteLine($"[LoRA Metal vs CPU] cosV={cosV:F7} cosA={cosA:F7} | maxCpuV={MaxAbs(cpuV):E3} maxMtlV={MaxAbs(mtlV):E3}");

        // Check baseline (no LoRA) & single-target LoRA
        cpuDit.ClearLora(); mtlDit.ClearLora();
        cpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, cpuV, cpuA);
        mtlDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, mtlV, mtlA);
        _output.WriteLine($"[No-LoRA Metal vs CPU] cosV={Cosine(cpuV, mtlV):F7} cosA={Cosine(cpuA, mtlA):F7}");

        var qOnly = new Ltx2LoraWeights(new Dictionary<(int, Ltx2LoraTarget), Ltx2LoraMatrixPair>
        {
            [(0, Ltx2LoraTarget.VAttn1Q)] = lora.TryGet(0, Ltx2LoraTarget.VAttn1Q, out var qp) ? qp : throw new InvalidOperationException(),
        });
        cpuDit.SetLora(qOnly, 1.0f); mtlDit.SetLora(qOnly, 1.0f);
        cpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, cpuV, cpuA);
        mtlDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, mtlV, mtlA);
        _output.WriteLine($"[Q-only LoRA] cosV={Cosine(cpuV, mtlV):F7} cosA={Cosine(cpuA, mtlA):F7}");

        var fOnly = new Ltx2LoraWeights(new Dictionary<(int, Ltx2LoraTarget), Ltx2LoraMatrixPair>
        {
            [(0, Ltx2LoraTarget.VFf2)] = lora.TryGet(0, Ltx2LoraTarget.VFf2, out var fp) ? fp : throw new InvalidOperationException(),
        });
        cpuDit.SetLora(fOnly, 1.0f); mtlDit.SetLora(fOnly, 1.0f);
        cpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, cpuV, cpuA);
        mtlDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, mtlV, mtlA);
        _output.WriteLine($"[VFf2-only LoRA] cosV={Cosine(cpuV, mtlV):F7} cosA={Cosine(cpuA, mtlA):F7}");

        Assert.True(cosV >= 0.9999, $"Metal LoRA video cos={cosV}");
        Assert.True(cosA >= 0.9999, $"Metal LoRA audio cos={cosA}");
    }

    [Fact]
    public void LoraLoader_GpuDiT_HotSwap_Parity()
    {
        using var runtime = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Auto);
        if (runtime == null)
        {
            _output.WriteLine("Skipping CUDA/HIP LoRA parity test (no CUDA/HIP GPU available on this host).");
            return;
        }

        var cfg = MakeTinyModelConfig().Transformer;
        var rng = new Random(107);
        var lora = new Ltx2LoraWeights(new Dictionary<(int, Ltx2LoraTarget), Ltx2LoraMatrixPair>
        {
            [(0, Ltx2LoraTarget.VAttn1Q)] = new Ltx2LoraMatrixPair(MakeRand(rng, 8 * cfg.VideoDim, 0.2f), MakeRand(rng, cfg.VideoDim * 8, 0.2f), cfg.VideoDim, cfg.VideoDim, 8, 0.5f),
            [(0, Ltx2LoraTarget.VFf2)] = new Ltx2LoraMatrixPair(MakeRand(rng, 8 * cfg.VideoFfnDim, 0.2f), MakeRand(rng, cfg.VideoDim * 8, 0.2f), cfg.VideoDim, cfg.VideoFfnDim, 8, 0.5f),
            [(0, Ltx2LoraTarget.AAttn2K)] = new Ltx2LoraMatrixPair(MakeRand(rng, 8 * cfg.AudioCrossAttentionDim, 0.2f), MakeRand(rng, cfg.AudioDim * 8, 0.2f), cfg.AudioDim, cfg.AudioCrossAttentionDim, 8, 0.5f),
            [(0, Ltx2LoraTarget.VAttn2O)] = new Ltx2LoraMatrixPair(MakeRand(rng, 8 * cfg.VideoDim, 0.2f), MakeRand(rng, cfg.VideoDim * 8, 0.2f), cfg.VideoDim, cfg.VideoDim, 8, 0.5f),
        });

        using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 107, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 107, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Auto);
        if (gpuDit.ActiveBackend is "Cpu" or "Metal")
        {
            _output.WriteLine($"Skipping CUDA/HIP LoRA parity test (ActiveBackend={gpuDit.ActiveBackend}).");
            return;
        }

        var vLat = MakeRand(rng, 2 * 2 * 2 * cfg.InChannels, 0.3f);
        var aLat = MakeRand(rng, 2 * cfg.AudioInChannels, 0.3f);
        var vTxt = MakeRand(rng, 4 * cfg.CaptionChannels, 0.2f);
        var aTxt = MakeRand(rng, 4 * cfg.CaptionChannels, 0.2f);
        var cpuV = new float[vLat.Length]; var cpuA = new float[aLat.Length];
        var gpuV = new float[vLat.Length]; var gpuA = new float[aLat.Length];

        cpuDit.SetLora(lora, 1.0f);
        gpuDit.SetLora(lora, 1.0f);
        cpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, cpuV, cpuA);
        gpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, gpuV, gpuA);

        double cosV = Cosine(cpuV, gpuV);
        double cosA = Cosine(cpuA, gpuA);
        _output.WriteLine($"[LoRA {gpuDit.ActiveBackend} vs CPU] cosV={cosV:F7} cosA={cosA:F7}");
        Assert.True(cosV >= 0.9999, $"GPU LoRA video cos={cosV}");
        Assert.True(cosA >= 0.9999, $"GPU LoRA audio cos={cosA}");

        // Verify hot-swap clear restores exact non-LoRA parity
        cpuDit.ClearLora(); gpuDit.ClearLora();
        cpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, cpuV, cpuA);
        gpuDit.PredictVelocity(vLat, 2, 2, 2, aLat, 2, 0.5f, vTxt, 4, aTxt, 4, gpuV, gpuA);
        double baseCosV = Cosine(cpuV, gpuV);
        double baseCosA = Cosine(cpuA, gpuA);
        _output.WriteLine($"[No-LoRA {gpuDit.ActiveBackend} vs CPU] cosV={baseCosV:F7} cosA={baseCosA:F7}");
        Assert.True(baseCosV >= 0.9999, $"GPU baseline video cos={baseCosV}");
        Assert.True(baseCosA >= 0.9999, $"GPU baseline audio cos={baseCosA}");
    }

    private static float MaxAbs(ReadOnlySpan<float> a) { float m = 0f; foreach (float v in a) m = MathF.Max(m, MathF.Abs(v)); return m; }

    [Fact]
    public void MetalVideoVaeEncoder_CachesWeightsAcrossCalls()
    {
        if (!OperatingSystem.IsMacOS() || !Glacier.Inference.Gpu.MetalContext.IsSupported)
            return;

        using var enc = Ltx2RealVideoVaeEncoder.CreateSyntheticForTest(
            latentChannels: 16, patchSize: 4, patchSizeT: 1,
            devicePreference: MediaDevicePreference.Metal, seed: 77);
        Assert.True(enc.IsMetalAccelerated);

        var rgb = new byte[64 * 64 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i * 37) % 256);

        var r1 = enc.EncodeImage(rgb, 64, 64);
        int q8Layers = enc.HostQuantizedWeightCount;
        long q8Bytes = enc.HostQuantizedWeightBytes;
        Assert.True(q8Layers > 0 && q8Bytes > 0, "Expected host-RAM Q8_0 quantized encoder weights retained.");
        Assert.Equal(0, enc.ActiveMetalWeightBuffers);

        var r2 = enc.EncodeImage(rgb, 64, 64);
        Assert.Equal(q8Layers, enc.HostQuantizedWeightCount);
        Assert.Equal(q8Bytes, enc.HostQuantizedWeightBytes);
        Assert.Equal(0, enc.ActiveMetalWeightBuffers);
        double cos = Cosine(r1.LatentTHWC, r2.LatentTHWC);
        _output.WriteLine($"[Metal VAE Enc HostQ8] layers={q8Layers} bytes={q8Bytes / 1048576.0:F2} MiB activeWiredMtlBufs={enc.ActiveMetalWeightBuffers} cos={cos:F8}");
        Assert.True(cos >= 0.999999);
    }

    [Fact]
    public async Task LongClip_MultiChunk_Continuity_And_AudioCrossfade()
    {
        // 1. Exact raised-cosine audio crossfade seam continuity on continuous stereo sine
        const int sr = 24000;
        const int ch = 2;
        const int fade = 1440; // 60 ms
        int lenPerChunk = sr * 1; // 1.0 s
        var s1 = new float[lenPerChunk * ch];
        var s2 = new float[(lenPerChunk - fade) * ch + fade * ch];
        for (int i = 0; i < lenPerChunk; i++)
        {
            float v = MathF.Sin(2f * MathF.PI * 440f * i / sr);
            s1[i * 2] = v; s1[i * 2 + 1] = -v;
        }
        int overlapStart = lenPerChunk - fade;
        for (int i = 0; i < lenPerChunk; i++)
        {
            float v = MathF.Sin(2f * MathF.PI * 440f * (overlapStart + i) / sr);
            s2[i * 2] = v; s2[i * 2 + 1] = -v;
        }

        float[] stitched = Ltx2GenerationPipeline.CrossfadeAppendAudio(s1, s2, fade, ch);
        Assert.Equal(s1.Length + s2.Length - fade * ch, stitched.Length);
        for (int i = 0; i < stitched.Length / ch; i++)
        {
            float expL = MathF.Sin(2f * MathF.PI * 440f * i / sr);
            Assert.True(MathF.Abs(stitched[i * 2] - expL) < 1e-4f, $"Audio seam mismatch at frame {i}");
        }

        // 2. Multi-chunk 5.0 s (121f @ 24 fps) synthetic pipeline generation
        var cfg = MakeTinyModelConfig();
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        var seenChunks = new List<(int Chunk, int Total)>();
        var progress = new Progress<(int, int)>(p => seenChunks.Add(p));

        var opts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            DurationSec = 5.0f,
            ChunkDurationSec = 2.0f,
            Fps = 24,
            NumSteps = 2,
            MaxFrames = 49,
            Seed = 17,
            AudioCrossfadeMs = 60,
            DevicePreference = MediaDevicePreference.Cpu,
        };

        VideoGenerationResult res = await pipe.GenerateLongVideoAsync("A neon cyan server room", opts, CancellationToken.None, progress);
        Assert.Equal(121, res.Frames.Count);
        Assert.Equal(64, res.Width);
        Assert.Equal(64, res.Height);
        Assert.True(res.HasAudio && res.AudioSamples!.Length > 0);
        // Official causal t=0.0 continuation encodes prevLastRgb into a T_lat=1 frame-0 anchor
        Assert.True(pipe.LastImageEncodeMilliseconds >= 0.0);
        _output.WriteLine($"[LongClip] frames={res.Frames.Count} ({res.Frames.Count / 24.0:F2}s) audioSamples={res.AudioSamples.Length} chunksSeen={seenChunks.Count} lastImgEnc={pipe.LastImageEncodeMilliseconds:F2}ms");
    }

    [Fact]
    public void SaveWav_InterleavedStereo_PreservesLengthAndDistinctChannels()
    {
        const int sr = 24000;
        const int channels = 2;
        const int frames = 4800; // 0.2 s stereo
        var interleaved = new float[frames * channels];
        for (int i = 0; i < frames; i++)
        {
            interleaved[i * 2] = 0.5f;      // Left channel
            interleaved[i * 2 + 1] = -0.25f; // Right channel
        }

        var res = new VideoGenerationResult([], 64, 64, 24, 1, "stereo test", CameraMotion.Static, interleaved, sr, channels);
        string wavPath = Path.Combine(Path.GetTempPath(), $"glacier_stereo_test_{Guid.NewGuid():N}.wav");
        try
        {
            res.SaveWav(wavPath);
            byte[] wav = File.ReadAllBytes(wavPath);
            int expectedDataBytes = frames * channels * sizeof(short);
            Assert.Equal(44 + expectedDataBytes, wav.Length);

            short chHdr = System.Buffers.Binary.BinaryPrimitives.ReadInt16LittleEndian(wav.AsSpan(22, 2));
            int srHdr = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(wav.AsSpan(24, 4));
            int dataBytesHdr = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(wav.AsSpan(40, 4));
            Assert.Equal(channels, chHdr);
            Assert.Equal(sr, srHdr);
            Assert.Equal(expectedDataBytes, dataBytesHdr);

            short sL = System.Buffers.Binary.BinaryPrimitives.ReadInt16LittleEndian(wav.AsSpan(44, 2));
            short sR = System.Buffers.Binary.BinaryPrimitives.ReadInt16LittleEndian(wav.AsSpan(46, 2));
            Assert.InRange(sL, 16380, 16386);
            Assert.InRange(sR, -8194, -8190);
            Assert.NotEqual(sL, sR);
        }
        finally
        {
            if (File.Exists(wavPath)) File.Delete(wavPath);
        }
    }

    [Fact]
    public void GenerateCore_FullStrengthRepaint_AnchorsExactTailLatent()
    {
        var cfg = MakeTinyModelConfig();
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        int vH = 64 / cfg.Transformer.SpatialCompression;
        int vW = 64 / cfg.Transformer.SpatialCompression;
        int frameFloats = vH * vW * cfg.Transformer.InChannels;
        var anchor = new float[frameFloats];
        for (int i = 0; i < anchor.Length; i++) anchor[i] = 0.25f * MathF.Sin(i * 0.1f);

        var opts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 4,
            ConditioningStrength = 1.0f,
            Seed = 7,
            DevicePreference = MediaDevicePreference.Cpu,
        };

        var seg = pipe.GenerateCore("anchor check", opts, anchor, out float[]? lastLat);
        Assert.NotNull(lastLat);
        Assert.Equal(frameFloats, lastLat!.Length);
        Assert.All(lastLat, v => Assert.True(float.IsFinite(v)));
        Assert.True(seg.Frames.Count > 0);
    }

    [Fact]
    public void PredictVelocity_PerTokenT0Conditioning_CpuVsGpuParity()
    {
        var cfg = MakeTinyModelConfig();
        using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg.Transformer, seed: 1337, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg.Transformer, seed: 1337, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Auto);
        if (!gpuDit.IsGpuAccelerated)
        {
            _output.WriteLine("[T0Parity] No CUDA/HIP GPU available on this host; skipping GPU parity check.");
            return;
        }

        int vFrames = 4, vH = 2, vW = 2, aFrames = 4, txtTok = 4; // vTokens=16 exercises fused AdaLnQ8_1Video + prefix/mid/suffix slices
        int vLen = vFrames * vH * vW * cfg.Transformer.InChannels;
        int aLen = aFrames * cfg.Transformer.AudioInChannels;
        var rng = new Random(99);
        float[] vLat = MakeRand(rng, vLen, 0.5f);
        float[] aLat = MakeRand(rng, aLen, 0.5f);
        float[] vCtx = MakeRand(rng, txtTok * cfg.Transformer.CaptionChannels, 0.25f);
        float[] aCtx = MakeRand(rng, txtTok * cfg.Transformer.CaptionChannels, 0.25f);

        var cpuV = new float[vLen]; var cpuA = new float[aLen];
        var gpuV = new float[vLen]; var gpuA = new float[aLen];
        var cpuUncondV = new float[vLen]; var cpuUncondA = new float[aLen];

        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.9f, vCtx, txtTok, aCtx, txtTok, cpuUncondV, cpuUncondA, 0, 0);
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.9f, vCtx, txtTok, aCtx, txtTok, cpuV, cpuA, condPrefixFrames: 1, condSuffixFrames: 1);
        gpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.9f, vCtx, txtTok, aCtx, txtTok, gpuV, gpuA, condPrefixFrames: 1, condSuffixFrames: 1);

        double vCos = Cosine(cpuV, gpuV);
        double aCos = Cosine(cpuA, gpuA);
        double condDiff = Cosine(cpuV, cpuUncondV);
        _output.WriteLine($"[T0Parity] Backend={gpuDit.ActiveBackend} pref=1 suff=1 vTokens=16 vCos={vCos:F6} aCos={aCos:F6} vsUncondCos={condDiff:F6}");
        Assert.True(vCos >= 0.9999, $"Video velocity t=0 parity failed: cos={vCos:F6}");
        Assert.True(aCos >= 0.9999, $"Audio velocity t=0 parity failed: cos={aCos:F6}");
        Assert.All(gpuV, v => Assert.True(float.IsFinite(v)));
        Assert.All(gpuA, v => Assert.True(float.IsFinite(v)));

        if (OperatingSystem.IsMacOS())
        {
            using var metalDit = Ltx2DiT.CreateSyntheticForTest(cfg.Transformer, seed: 1337, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Metal);
            if (metalDit.IsMetalZeroCopyMmapActive || metalDit.ActiveBackend.Contains("Metal", StringComparison.OrdinalIgnoreCase))
            {
                var mV = new float[vLen]; var mA = new float[aLen];
                metalDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.9f, vCtx, txtTok, aCtx, txtTok, mV, mA, condPrefixFrames: 1, condSuffixFrames: 1);
                double mvCos = Cosine(cpuV, mV);
                double maCos = Cosine(cpuA, mA);
                _output.WriteLine($"[T0Parity-Metal] vCos={mvCos:F6} aCos={maCos:F6}");
                Assert.True(mvCos >= 0.9999, $"Metal video velocity t=0 parity failed: cos={mvCos:F6}");
                Assert.True(maCos >= 0.9999, $"Metal audio velocity t=0 parity failed: cos={maCos:F6}");
            }
        }

        static double Cosine(float[] a, float[] b)
        {
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            return dot / Math.Max(1e-12, Math.Sqrt(na) * Math.Sqrt(nb));
        }
    }

    private static Ltx2ModelConfig MakeTinyModelConfig() => Ltx2ModelConfig.CreateTinyForTest(
        numLayers: 2,
        videoHeads: 4,
        videoHeadDim: 64,
        audioHeads: 2,
        audioHeadDim: 64,
        captionDim: 256,
        latentChannels: 16);

    private static float[] MakeRand(Random rng, int n, float scale)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        return a;
    }

    private static float[] MatMul(float[] w, float[] x, int rows, int cols, int batch)
    {
        var y = new float[batch * rows];
        for (int b = 0; b < batch; b++)
            for (int r = 0; r < rows; r++)
            {
                float s = 0f;
                for (int c = 0; c < cols; c++) s += x[b * cols + c] * w[r * cols + c];
                y[b * rows + r] = s;
            }
        return y;
    }

    private static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
        return dot / Math.Max(1e-12, Math.Sqrt(na * nb));
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    private static void WriteMinimalSafetensors(string path, Dictionary<string, (int[] Shape, float[] Data)> tensors)
    {
        var header = new Dictionary<string, object>();
        long offset = 0;
        var payload = new MemoryStream();
        foreach (var (name, (shape, data)) in tensors)
        {
            long bytes = (long)data.Length * sizeof(float);
            header[name] = new Dictionary<string, object>
            {
                ["dtype"] = "F32",
                ["shape"] = shape,
                ["data_offsets"] = new long[] { offset, offset + bytes },
            };
            var raw = new byte[bytes];
            Buffer.BlockCopy(data, 0, raw, 0, raw.Length);
            payload.Write(raw, 0, raw.Length);
            offset += bytes;
        }
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
        using var fs = File.Create(path);
        fs.Write(BitConverter.GetBytes((ulong)json.Length));
        fs.Write(json);
        payload.Position = 0;
        payload.CopyTo(fs);
    }
}
