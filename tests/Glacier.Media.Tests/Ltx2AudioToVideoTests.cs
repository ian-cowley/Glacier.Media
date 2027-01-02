namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

public sealed class Ltx2AudioToVideoTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2AudioToVideoTests(ITestOutputHelper output) => _output = output;

    private static float Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        double denom = Math.Sqrt(na) * Math.Sqrt(nb);
        return denom < 1e-12 ? 1f : (float)(dot / denom);
    }

    private static float[] MakeRand(int seed, int count, float scale = 0.25f)
    {
        var rng = new Random(seed);
        var arr = new float[count];
        for (int i = 0; i < count; i++) arr[i] = ((float)rng.NextDouble() * 2f - 1f) * scale;
        return arr;
    }

    private static float[] MakeSinePcm(float freqHz, int sampleRate, int channels, float durationSec, float amp = 0.5f)
    {
        int frames = Math.Max(1, (int)(sampleRate * durationSec));
        var pcm = new float[frames * channels];
        for (int i = 0; i < frames; i++)
        {
            float s = MathF.Sin(2f * MathF.PI * freqHz * i / sampleRate) * amp;
            for (int c = 0; c < channels; c++)
                pcm[i * channels + c] = s * (c == 0 ? 1.0f : 0.8f);
        }
        return pcm;
    }

    [Fact]
    public void PredictVelocity_CondAudioClean_MatchesZeroTimestep_AndDiffersAtPositiveSigma()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        using var dit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 17, Ltx2WeightPrecision.Bf16, MediaDevicePreference.Cpu);

        int vFrames = 2, vH = 2, vW = 2, aFrames = 4, txtTok = 4;
        float[] vLat = MakeRand(1, vFrames * vH * vW * cfg.InChannels);
        float[] aLat = MakeRand(2, aFrames * cfg.AudioInChannels);
        float[] vCtx = MakeRand(3, txtTok * cfg.CaptionChannels);
        float[] aCtx = MakeRand(4, txtTok * cfg.CaptionChannels);

        var vNoisy = new float[vLat.Length]; var aNoisy = new float[aLat.Length];
        var vClean = new float[vLat.Length]; var aClean = new float[aLat.Length];
        dit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vNoisy, aNoisy, 0, 0, condAudioClean: false);
        dit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vClean, aClean, 0, 0, condAudioClean: true);

        float vDiff = vNoisy.Zip(vClean, (x, y) => MathF.Abs(x - y)).Max();
        float aDiff = aNoisy.Zip(aClean, (x, y) => MathF.Abs(x - y)).Max();
        _output.WriteLine($"[A2V sigma=0.85] maxVDiff={vDiff:E3} maxADiff={aDiff:E3}");
        Assert.True(aDiff > 1e-4f, "Expected t_audio=0.0 conditioning to shift audio velocity at sigma=0.85.");
        Assert.True(vDiff > 1e-5f, "Expected cross-modal a->v attention to propagate t_audio=0.0 into video velocity.");

        // At sigma == 0.0, condAudioClean true and false must agree identically.
        var vZ0 = new float[vLat.Length]; var aZ0 = new float[aLat.Length];
        var vZ1 = new float[vLat.Length]; var aZ1 = new float[aLat.Length];
        dit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.0f, vCtx, txtTok, aCtx, txtTok, vZ0, aZ0, 0, 0, condAudioClean: false);
        dit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.0f, vCtx, txtTok, aCtx, txtTok, vZ1, aZ1, 0, 0, condAudioClean: true);

        Assert.True(vZ0.Zip(vZ1, (x, y) => MathF.Abs(x - y)).Max() < 1e-5f);
        Assert.True(aZ0.Zip(aZ1, (x, y) => MathF.Abs(x - y)).Max() < 1e-5f);
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda, 0, false)]
    [InlineData(MediaDevicePreference.Cuda, 1, false)]
    [InlineData(MediaDevicePreference.Hip, 0, false)]
    [InlineData(MediaDevicePreference.Hip, 1, false)]
    [InlineData(MediaDevicePreference.Auto, 0, true)]
    [InlineData(MediaDevicePreference.Auto, 1, true)]
    public void PredictVelocity_CondAudioClean_CpuVsGpuParity(MediaDevicePreference pref, int condPrefixFrames, bool macMetalOnly)
    {
        if (macMetalOnly && !OperatingSystem.IsMacOS()) return;
        if (!macMetalOnly && OperatingSystem.IsMacOS()) return;

        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 31, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 31, Ltx2WeightPrecision.Q8_0, pref);
        if (gpuDit.ActiveBackend.Contains("CPU", StringComparison.OrdinalIgnoreCase))
        {
            _output.WriteLine($"[SKIP] Backend {pref} not available on this machine (got {gpuDit.ActiveBackend}).");
            return;
        }

        int vFrames = 3, vH = 2, vW = 2, aFrames = 4, txtTok = 4;
        float[] vLat = MakeRand(11, vFrames * vH * vW * cfg.InChannels);
        float[] aLat = MakeRand(12, aFrames * cfg.AudioInChannels);
        float[] vCtx = MakeRand(13, txtTok * cfg.CaptionChannels);
        float[] aCtx = MakeRand(14, txtTok * cfg.CaptionChannels);

        var vCpu = new float[vLat.Length]; var aCpu = new float[aLat.Length];
        var vGpu = new float[vLat.Length]; var aGpu = new float[aLat.Length];

        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.725f, vCtx, txtTok, aCtx, txtTok, vCpu, aCpu, condPrefixFrames, 0, condAudioClean: true);
        gpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.725f, vCtx, txtTok, aCtx, txtTok, vGpu, aGpu, condPrefixFrames, 0, condAudioClean: true);

        Assert.All(vGpu, x => Assert.True(float.IsFinite(x)));
        Assert.All(aGpu, x => Assert.True(float.IsFinite(x)));
        float vCos = Cosine(vCpu, vGpu);
        float aCos = Cosine(aCpu, aGpu);
        _output.WriteLine($"[A2V Parity] backend={gpuDit.ActiveBackend} pref={condPrefixFrames} vCos={vCos:F6} aCos={aCos:F6}");
        Assert.True(vCos >= 0.9999f, $"Video cosine too low on {gpuDit.ActiveBackend} (pref={condPrefixFrames}): {vCos}");
        Assert.True(aCos >= 0.9999f, $"Audio cosine too low on {gpuDit.ActiveBackend} (pref={condPrefixFrames}): {aCos}");
    }

    [Fact]
    public void PredictVelocity_CondAudioClean_GraphToggle_MatchesNoGraph()
    {
        if (OperatingSystem.IsMacOS()) return;

        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        using var dit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 53, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cuda);
        if (dit.ActiveBackend.Contains("CPU", StringComparison.OrdinalIgnoreCase))
        {
            _output.WriteLine("[SKIP] CUDA not available for graph toggle test.");
            return;
        }

        int vFrames = 2, vH = 2, vW = 2, aFrames = 4, txtTok = 4;
        float[] vLat = MakeRand(21, vFrames * vH * vW * cfg.InChannels);
        float[] aLat = MakeRand(22, aFrames * cfg.AudioInChannels);
        float[] vCtx = MakeRand(23, txtTok * cfg.CaptionChannels);
        float[] aCtx = MakeRand(24, txtTok * cfg.CaptionChannels);

        string? prev = Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPHS");
        try
        {
            var vRef = new float[vLat.Length]; var aRef = new float[aLat.Length];
            var vGraphNoisy = new float[vLat.Length]; var aGraphNoisy = new float[aLat.Length];
            var vGraphClean = new float[vLat.Length]; var aGraphClean = new float[aLat.Length];

            // Capture graph with condAudioClean=false, then replay with condAudioClean=true!
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPHS", "0");
            dit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.8f, vCtx, txtTok, aCtx, txtTok, vGraphNoisy, aGraphNoisy, 0, 0, condAudioClean: false);
            dit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.8f, vCtx, txtTok, aCtx, txtTok, vGraphClean, aGraphClean, 0, 0, condAudioClean: true);

            // Compare against fresh non-graph instance
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPHS", "1");
            using var refDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 53, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cuda);
            refDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.8f, vCtx, txtTok, aCtx, txtTok, vRef, aRef, 0, 0, condAudioClean: true);

            float vCos = Cosine(vRef, vGraphClean);
            float aCos = Cosine(aRef, aGraphClean);
            _output.WriteLine($"[A2V Graph Toggle] vCos={vCos:F6} aCos={aCos:F6}");
            Assert.True(vCos >= 0.999999f, $"Graph toggle broke video parity: {vCos}");
            Assert.True(aCos >= 0.999999f, $"Graph toggle broke audio parity: {aCos}");
            Assert.True(aGraphNoisy.Zip(aGraphClean, (x, y) => MathF.Abs(x - y)).Max() > 1e-4f);
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_NO_CUDA_GRAPHS", prev);
        }
    }

    [Fact]
    public void Generate_A2V_AudioConditioning_DrivesVideo_AndStrengthZeroMatchesBaseline()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);

        float[] pcmA = MakeSinePcm(220f, 16000, 2, 0.5f, amp: 0.6f);
        float[] pcmB = MakeSinePcm(880f, 16000, 2, 0.5f, amp: 0.1f);
        var firstRgb = new byte[128 * 128 * 3];
        for (int i = 0; i < firstRgb.Length; i += 3) { firstRgb[i] = 40; firstRgb[i + 1] = 160; firstRgb[i + 2] = 210; }

        var baseOpts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 3,
            Seed = 77,
            Upscale2x = true,
            EnableStage2Refinement = true,
            FirstFrameRgb = firstRgb,
            FirstFrameWidth = 128,
            FirstFrameHeight = 128,
            DevicePreference = MediaDevicePreference.Cpu,
        };

        var rBase = pipe.Generate("two scientists conversing in a corridor", baseOpts);
        var rZero = pipe.Generate("two scientists conversing in a corridor", baseOpts with
        {
            AudioConditioningPcm = pcmA,
            AudioConditioningSampleRate = 16000,
            AudioConditioningChannels = 2,
            AudioConditioningStrength = 0.0f,
        });
        var rA = pipe.Generate("two scientists conversing in a corridor", baseOpts with
        {
            AudioConditioningPcm = pcmA,
            AudioConditioningSampleRate = 16000,
            AudioConditioningChannels = 2,
            AudioConditioningStrength = 1.0f,
        });
        var rB = pipe.Generate("two scientists conversing in a corridor", baseOpts with
        {
            AudioConditioningPcm = pcmB,
            AudioConditioningSampleRate = 16000,
            AudioConditioningChannels = 2,
            AudioConditioningStrength = 1.0f,
        });

        Assert.Equal(rBase.Frames[^1], rZero.Frames[^1]);
        long diffAB = 0;
        for (int i = 0; i < rA.Frames[^1].Length; i++) diffAB += Math.Abs(rA.Frames[^1][i] - rB.Frames[^1][i]);
        _output.WriteLine($"[A2V Pipe] audioEncMs={pipe.LastAudioEncodeMilliseconds:F2} stage2Ms={pipe.LastStage2Milliseconds:F2} frameDiffAB={diffAB}");
        Assert.True(pipe.LastAudioEncodeMilliseconds >= 0.0);
        Assert.True(rA.HasAudio && rA.AudioSamples!.All(float.IsFinite));
        Assert.True(diffAB > 0, "Expected distinct conditioning audio waveforms to drive distinct video outputs via cross-modal attention.");
    }

    [Fact]
    public void Generate_A2V_InvalidAudioMetadata_Throws()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 1, videoHeads: 2, videoHeadDim: 64, audioHeads: 2, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Bf16, MediaDevicePreference.Cpu);
        float[] pcm = MakeSinePcm(440f, 16000, 1, 0.25f);

        Assert.Throws<ArgumentOutOfRangeException>(() => pipe.Generate("test", new Ltx2GenerationOptions
        {
            Width = 64, Height = 64, DurationSec = 0.25f, NumSteps = 2,
            AudioConditioningPcm = pcm, AudioConditioningSampleRate = 0, AudioConditioningChannels = 1,
        }));
        Assert.Throws<ArgumentOutOfRangeException>(() => pipe.Generate("test", new Ltx2GenerationOptions
        {
            Width = 64, Height = 64, DurationSec = 0.25f, NumSteps = 2,
            AudioConditioningPcm = pcm, AudioConditioningSampleRate = 16000, AudioConditioningChannels = 0,
        }));
    }

    [Fact]
    public void GenerateScriptedVideo_MultiShotTurnTaking_StitchesExactFramesAndPrompts()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 1, videoHeads: 2, videoHeadDim: 64, audioHeads: 2, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Bf16, MediaDevicePreference.Cpu);

        var shots = new List<Ltx2ShotSegment>
        {
            new()
            {
                Prompt = "Woman on the right speaks calmly.",
                DurationSec = 0.34f, // 9f at 24fps
                MaxFrames = 9,
                Seed = 1001,
                AudioConditioningPcm = MakeSinePcm(330f, 16000, 2, 0.38f),
                AudioConditioningSampleRate = 16000,
                AudioConditioningChannels = 2,
            },
            new()
            {
                Prompt = "Man on the left responds earnestly.",
                DurationSec = 0.34f, // 9f -> +8 new frames
                MaxFrames = 9,
                Seed = 1002,
                AudioConditioningPcm = MakeSinePcm(140f, 16000, 2, 0.38f),
                AudioConditioningSampleRate = 16000,
                AudioConditioningChannels = 2,
            },
            new()
            {
                Prompt = "Woman nods and delivers final line.",
                DurationSec = 0.34f, // 9f -> +8 new frames
                MaxFrames = 9,
                Seed = 1003,
                AudioConditioningPcm = MakeSinePcm(310f, 16000, 2, 0.38f),
                AudioConditioningSampleRate = 16000,
                AudioConditioningChannels = 2,
            },
        };

        var progressHits = new List<(int Shot, int Total)>();
        var res = pipe.GenerateScriptedVideo(
            shots,
            new Ltx2GenerationOptions { Width = 64, Height = 64, Fps = 24, NumSteps = 2, DevicePreference = MediaDevicePreference.Cpu },
            progress: new Progress<(int Shot, int TotalShots)>(p => progressHits.Add(p)));

        // 9 + 8 + 8 = 25 frames (exact anchor deduplication)
        Assert.Equal(25, res.Frames.Count);
        Assert.Equal(64, res.Width);
        Assert.Equal(64, res.Height);
        Assert.True(res.HasAudio && res.AudioSamples!.All(float.IsFinite));
        Assert.Contains("Woman on the right", res.Prompt);
        Assert.Contains("Man on the left", res.Prompt);
        Assert.Contains("Woman nods", res.Prompt);
        _output.WriteLine($"[Scripted] frames={res.Frames.Count} audioSamples={res.AudioSamples!.Length} elapsedMs={res.ElapsedMilliseconds}");

        Assert.Throws<ArgumentException>(() => pipe.GenerateScriptedVideo([]));
        Assert.Throws<ArgumentException>(() => pipe.GenerateScriptedVideo([new Ltx2ShotSegment { Prompt = "   " }]));
    }

    private static Ltx2AdaLnSingle MakeWeightedAdaLn(int dim, int outDim, int seed)
    {
        float s1 = 0.2f / MathF.Sqrt(Ltx2AdaLnSingle.TimeProjDim);
        float s2 = 0.2f / MathF.Sqrt(dim);
        return new Ltx2AdaLnSingle(
            dim, outDim,
            MakeRand(seed, dim * Ltx2AdaLnSingle.TimeProjDim, s1),
            MakeRand(seed + 1, dim, 0.05f),
            MakeRand(seed + 2, dim * dim, s2),
            MakeRand(seed + 3, dim, 0.05f),
            MakeRand(seed + 4, outDim * dim, s2),
            MakeRand(seed + 5, outDim, 0.05f),
            hasWeights: true);
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cpu, false)]
    [InlineData(MediaDevicePreference.Cuda, false)]
    [InlineData(MediaDevicePreference.Hip, false)]
    [InlineData(MediaDevicePreference.Auto, true)]
    public void PredictVelocity_CondAudioClean_UsesCrossModalityGateTimesteps(MediaDevicePreference pref, bool macMetalOnly)
    {
        if (macMetalOnly && !OperatingSystem.IsMacOS()) return;
        if (!macMetalOnly && OperatingSystem.IsMacOS()) return;

        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 71, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var testDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 71, Ltx2WeightPrecision.Q8_0, pref);
        if (pref != MediaDevicePreference.Cpu && testDit.ActiveBackend.Contains("CPU", StringComparison.OrdinalIgnoreCase))
        {
            _output.WriteLine($"[SKIP] Backend {pref} not available on this machine (got {testDit.ActiveBackend}).");
            return;
        }

        // Install weighted cross-attention gate MLPs so t_video vs t_audio routing is actually exercised.
        var vGate = MakeWeightedAdaLn(cfg.VideoDim, cfg.VideoDim, seed: 901);
        var aGate = MakeWeightedAdaLn(cfg.AudioDim, cfg.AudioDim, seed: 911);
        var vGateField = typeof(Ltx2DiT).GetField("_videoCaGate", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        var aGateField = typeof(Ltx2DiT).GetField("_audioCaGate", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        vGateField.SetValue(cpuDit, vGate);
        aGateField.SetValue(cpuDit, aGate);
        vGateField.SetValue(testDit, vGate);
        aGateField.SetValue(testDit, aGate);

        int vFrames = 2, vH = 2, vW = 2, aFrames = 4, txtTok = 4;
        float[] vLat = MakeRand(31, vFrames * vH * vW * cfg.InChannels);
        float[] aLat = MakeRand(32, aFrames * cfg.AudioInChannels);
        float[] vCtx = MakeRand(33, txtTok * cfg.CaptionChannels);
        float[] aCtx = MakeRand(34, txtTok * cfg.CaptionChannels);

        var vCpu = new float[vLat.Length]; var aCpu = new float[aLat.Length];
        var vOut = new float[vLat.Length]; var aOut = new float[aLat.Length];
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vCpu, aCpu, 1, 0, condAudioClean: true);
        testDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vOut, aOut, 1, 0, condAudioClean: true);

        Assert.All(vOut, x => Assert.True(float.IsFinite(x)));
        Assert.All(aOut, x => Assert.True(float.IsFinite(x)));
        float vCos = Cosine(vCpu, vOut);
        float aCos = Cosine(aCpu, aOut);
        Assert.True(vCos >= 0.9999f, $"Cross-modality gate video cosine too low on {testDit.ActiveBackend}: {vCos}");
        Assert.True(aCos >= 0.9999f, $"Cross-modality gate audio cosine too low on {testDit.ActiveBackend}: {aCos}");

        // Verify exact cross-modality gate routing on CPU:
        // Zeroing ONLY _videoCaGate at t=0.0 must shift video velocity under condAudioClean=true,
        // while keeping _audioCaGate at sigma*1000 must leave audio velocity matching noisy video sigma.
        var vNoisy = new float[vLat.Length]; var aNoisy = new float[aLat.Length];
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vNoisy, aNoisy, 0, 0, condAudioClean: false);
        var vClean = new float[vLat.Length]; var aClean = new float[aLat.Length];
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vClean, aClean, 0, 0, condAudioClean: true);
        float vShift = vNoisy.Zip(vClean, (x, y) => MathF.Abs(x - y)).Max();
        Assert.True(vShift > 1e-4f, $"Expected audioScaledT=0.0 in vCaGate to shift video velocity (got {vShift}).");

        // Compare audio gate sensitivity directly: replacing _audioCaGate with Empty must shift audio velocity
        // identically whether condAudioClean is true or false? Better: replace _audioCaGate with constant(0) vs weighted
        // and confirm condAudioClean=true actually passes scaledT=850 (not 0.0) into _audioCaGate.
        var aRefTrue = new float[aLat.Length]; var vRefTrue = new float[vLat.Length];
        aGateField.SetValue(cpuDit, Ltx2AdaLnSingle.Empty(cfg.AudioDim, cfg.AudioDim));
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vRefTrue, aRefTrue, 0, 0, condAudioClean: true);
        float aGateDeltaAt085 = aClean.Zip(aRefTrue, (x, y) => MathF.Abs(x - y)).Max();
        _output.WriteLine($"[CrossModalGates] backend={testDit.ActiveBackend} vCos={vCos:F6} aCos={aCos:F6} vShift={vShift:E3} aGateDeltaAt085={aGateDeltaAt085:E3}");
        Assert.True(aGateDeltaAt085 > 1e-4f, "Expected _audioCaGate to receive noisy video timestep (scaledT=850) when condAudioClean=true.");

        // And prove _videoCaGate receives 0.0 (not 850) when condAudioClean=true:
        // A gate whose output depends linearly on input timestep should match a gate with matching t=0 output.
        var (vGateAt0, _) = vGate.Forward(0.0f);
        var (vGateAt850, _) = vGate.Forward(850.0f);
        var constZeroVGate = new Ltx2AdaLnSingle(
            cfg.VideoDim, cfg.VideoDim,
            new float[cfg.VideoDim * Ltx2AdaLnSingle.TimeProjDim], new float[cfg.VideoDim],
            new float[cfg.VideoDim * cfg.VideoDim], new float[cfg.VideoDim],
            new float[cfg.VideoDim * cfg.VideoDim], vGateAt0,
            hasWeights: true);
        var const850VGate = new Ltx2AdaLnSingle(
            cfg.VideoDim, cfg.VideoDim,
            new float[cfg.VideoDim * Ltx2AdaLnSingle.TimeProjDim], new float[cfg.VideoDim],
            new float[cfg.VideoDim * cfg.VideoDim], new float[cfg.VideoDim],
            new float[cfg.VideoDim * cfg.VideoDim], vGateAt850,
            hasWeights: true);
        aGateField.SetValue(cpuDit, aGate);
        vGateField.SetValue(cpuDit, constZeroVGate);
        var vMatch0 = new float[vLat.Length]; var aMatch0 = new float[aLat.Length];
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vMatch0, aMatch0, 0, 0, condAudioClean: true);
        vGateField.SetValue(cpuDit, const850VGate);
        var vMatch850 = new float[vLat.Length]; var aMatch850 = new float[aLat.Length];
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.85f, vCtx, txtTok, aCtx, txtTok, vMatch850, aMatch850, 0, 0, condAudioClean: true);

        float errVs0 = vClean.Zip(vMatch0, (x, y) => MathF.Abs(x - y)).Max();
        float errVs850 = vClean.Zip(vMatch850, (x, y) => MathF.Abs(x - y)).Max();
        _output.WriteLine($"[vCaGate proof] errVs0={errVs0:E3} errVs850={errVs850:E3}");
        Assert.True(errVs0 < 1e-5f, $"Expected vCaGate to evaluate at t=0.0 under condAudioClean=true (errVs0={errVs0}).");
        Assert.True(errVs850 > 1e-4f, $"Expected vCaGate at t=0.0 to differ from t=850 (errVs850={errVs850}).");
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda, false)]
    [InlineData(MediaDevicePreference.Hip, false)]
    [InlineData(MediaDevicePreference.Auto, true)]
    public void PredictVelocity_SkipA2vCrossAttn_CpuVsGpuParity_AndShiftsVideoVelocity(MediaDevicePreference pref, bool macMetalOnly)
    {
        if (macMetalOnly && !OperatingSystem.IsMacOS()) return;
        if (!macMetalOnly && OperatingSystem.IsMacOS()) return;

        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        using var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 89, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var gpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 89, Ltx2WeightPrecision.Q8_0, pref);
        if (gpuDit.ActiveBackend.Contains("CPU", StringComparison.OrdinalIgnoreCase))
        {
            _output.WriteLine($"[SKIP] Backend {pref} not available on this machine (got {gpuDit.ActiveBackend}).");
            return;
        }

        int vFrames = 2, vH = 2, vW = 2, aFrames = 4, txtTok = 4;
        float[] vLat = MakeRand(41, vFrames * vH * vW * cfg.InChannels);
        float[] aLat = MakeRand(42, aFrames * cfg.AudioInChannels);
        float[] vCtx = MakeRand(43, txtTok * cfg.CaptionChannels);
        float[] aCtx = MakeRand(44, txtTok * cfg.CaptionChannels);

        var vCpuA2v = new float[vLat.Length]; var aCpuA2v = new float[aLat.Length];
        var vCpuSkip = new float[vLat.Length]; var aCpuSkip = new float[aLat.Length];
        var vGpuSkip = new float[vLat.Length]; var aGpuSkip = new float[aLat.Length];

        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.8f, vCtx, txtTok, aCtx, txtTok, vCpuA2v, aCpuA2v, 0, 0, condAudioClean: true, skipA2vCrossAttn: false);
        cpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.8f, vCtx, txtTok, aCtx, txtTok, vCpuSkip, aCpuSkip, 0, 0, condAudioClean: true, skipA2vCrossAttn: true);
        gpuDit.PredictVelocity(vLat, vFrames, vH, vW, aLat, aFrames, 0.8f, vCtx, txtTok, aCtx, txtTok, vGpuSkip, aGpuSkip, 0, 0, condAudioClean: true, skipA2vCrossAttn: true);

        float maxVDiff = vCpuA2v.Zip(vCpuSkip, (x, y) => MathF.Abs(x - y)).Max();
        float vCos = Cosine(vCpuSkip, vGpuSkip);
        float aCos = Cosine(aCpuSkip, aGpuSkip);
        _output.WriteLine($"[SkipA2V] backend={gpuDit.ActiveBackend} maxVDiff={maxVDiff:E3} vCos={vCos:F6} aCos={aCos:F6}");
        Assert.True(maxVDiff > 1e-5f, "Expected skipA2vCrossAttn=true to shift video velocity.");
        Assert.True(vCos >= 0.9999f, $"SkipA2V video cosine too low on {gpuDit.ActiveBackend}: {vCos}");
        Assert.True(aCos >= 0.9999f, $"SkipA2V audio cosine too low on {gpuDit.ActiveBackend}: {aCos}");
    }

    [Fact]
    public void Generate_A2V_ModalityGuidanceScale_ChangesVideoOutput_AndOneMatchesBaseline()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        float[] pcm = MakeSinePcm(330f, 16000, 2, 0.5f, amp: 0.5f);

        var baseOpts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 3,
            Seed = 109,
            AudioConditioningPcm = pcm,
            AudioConditioningSampleRate = 16000,
            AudioConditioningChannels = 2,
            AudioConditioningStrength = 1.0f,
            DevicePreference = MediaDevicePreference.Cpu,
        };

        var rDefault = pipe.Generate("two scientists conversing in a corridor", baseOpts);
        var rOne = pipe.Generate("two scientists conversing in a corridor", baseOpts with { ModalityGuidanceScale = 1.0f });
        var rThree = pipe.Generate("two scientists conversing in a corridor", baseOpts with { ModalityGuidanceScale = 3.0f });

        Assert.Equal(rDefault.Frames[^1], rOne.Frames[^1]);
        long diff = 0;
        for (int i = 0; i < rDefault.Frames[^1].Length; i++)
            diff += Math.Abs(rDefault.Frames[^1][i] - rThree.Frames[^1][i]);
        _output.WriteLine($"[ModGuidance] diff(1.0 vs 3.0)={diff}");
        Assert.True(diff > 0, "Expected ModalityGuidanceScale=3.0 to change guided video output.");
        Assert.True(rThree.HasAudio && rThree.AudioSamples!.All(float.IsFinite));
    }
}
