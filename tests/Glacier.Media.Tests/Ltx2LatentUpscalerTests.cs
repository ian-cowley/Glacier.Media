namespace Glacier.Media.Tests;

using System;
using System.Diagnostics;
using Glacier.Media;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

public sealed class Ltx2LatentUpscalerTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2LatentUpscalerTests(ITestOutputHelper output) => _output = output;

    [CudaFact(requireModel: false)]
    public void LatentUpscaler_CpuVsCuda_ParityAndSpeedup()
    {
        VerifyParity(MediaDevicePreference.Cuda, inC: 16, midC: 64, numGroups: 8, numPre: 2, numPost: 2, t: 3, h: 6, w: 8);
    }

    [HipFact]
    public void LatentUpscaler_CpuVsHip_ParityAndSpeedup()
    {
        VerifyParity(MediaDevicePreference.Hip, inC: 16, midC: 64, numGroups: 8, numPre: 2, numPost: 2, t: 3, h: 6, w: 8);
    }

    [CudaFact(requireModel: false)]
    public void LatentUpscaler_RealScaleShape_CudaBenchmark()
    {
        // Exact LTX-2 latent shape for 512x320x25f -> 1024x640x25f (128 -> 1024 -> PixelShuffle 2x -> 128)
        using var upscaler = Ltx2SpatialLatentUpscaler.CreateSyntheticForTest(
            inChannels: 128, midChannels: 1024, numGroups: 32, numPreBlocks: 1, numPostBlocks: 1,
            seed: 17, devicePreference: MediaDevicePreference.Cuda);

        Assert.True(upscaler.IsGpuAccelerated);
        Assert.Equal("Cuda", upscaler.ActiveBackend);

        var lat = MakeInput(4, 10, 16, 128, seed: 5);
        var sw = Stopwatch.StartNew();
        float[] up = upscaler.Upsample2x(lat, 4, 10, 16, 128);
        sw.Stop();

        Assert.Equal(4 * 20 * 32 * 128, up.Length);
        Assert.All(up, x => Assert.True(float.IsFinite(x)));
        _output.WriteLine(
            $"[LatentUpscaler Real-Scale CUDA 128->1024->2x] {sw.Elapsed.TotalMilliseconds:F1}ms, " +
            $"peakVRAM={upscaler.PeakVramBytes / (1024.0 * 1024.0):F1}MB");
        Assert.True(upscaler.PeakVramBytes < 512UL * 1024 * 1024, $"Peak VRAM {upscaler.PeakVramBytes} exceeded 512 MB cap");
    }

    [Fact]
    public void Pipeline_Upscale2x_UsesRealSpatialLatentUpscalerWithDenormRenorm()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(latentChannels: 16);
        using var dit = Ltx2DiT.CreateSyntheticForTest(cfg.Transformer, seed: 11, Ltx2WeightPrecision.Bf16, MediaDevicePreference.Cpu);
        using var realUp = Ltx2SpatialLatentUpscaler.CreateSyntheticForTest(
            inChannels: 16, midChannels: 32, numGroups: 8, numPreBlocks: 1, numPostBlocks: 1,
            seed: 13, devicePreference: MediaDevicePreference.Cpu);

        var mean = new float[16];
        var std = new float[16];
        Array.Fill(mean, 0.25f);
        Array.Fill(std, 1.5f);

        using var pipe = new Ltx2GenerationPipeline(
            cfg, dit, ownsDiT: false,
            realUpscaler: realUp, vaeLatentsMean: mean, vaeLatentsStd: std);

        Assert.True(pipe.HasTrainedUpscaler);
        Assert.True(pipe.Upsampler.HasTrainedWeights);

        var result = pipe.Generate("test hd upscale", new Ltx2GenerationOptions
        {
            Width = 128,
            Height = 96,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 2,
            Upscale2x = true,
            Seed = 21
        });

        Assert.Equal(256, result.Width);
        Assert.Equal(192, result.Height);
        Assert.True(pipe.LastUpscaleMilliseconds > 0.0);
        Assert.NotEmpty(result.Frames);
    }

    private void VerifyParity(MediaDevicePreference pref, int inC, int midC, int numGroups, int numPre, int numPost, int t, int h, int w)
    {
        var input = MakeInput(t, h, w, inC, seed: 31);

        using var cpu = Ltx2SpatialLatentUpscaler.CreateSyntheticForTest(inC, midC, numGroups, numPre, numPost, seed: 7, MediaDevicePreference.Cpu);
        using var dev = Ltx2SpatialLatentUpscaler.CreateSyntheticForTest(inC, midC, numGroups, numPre, numPost, seed: 7, pref);

        Assert.True(dev.IsGpuAccelerated, $"Expected {pref} acceleration for Ltx2SpatialLatentUpscaler.");
        Assert.Equal(pref.ToString(), dev.ActiveBackend);

        var swCpu = Stopwatch.StartNew();
        float[] cpuOut = cpu.Upsample2x(input, t, h, w, inC);
        swCpu.Stop();

        var swDev = Stopwatch.StartNew();
        float[] devOut = dev.Upsample2x(input, t, h, w, inC);
        swDev.Stop();

        Assert.Equal(t * (h * 2) * (w * 2) * inC, devOut.Length);
        Assert.All(devOut, x => Assert.True(float.IsFinite(x)));

        double cos = Cosine(cpuOut, devOut);
        float maxDiff = MaxAbsDiff(cpuOut, devOut);
        _output.WriteLine(
            $"[LatentUpscaler {pref}] CPU={swCpu.Elapsed.TotalMilliseconds:F1}ms, {pref}={swDev.Elapsed.TotalMilliseconds:F1}ms, " +
            $"speedup={swCpu.Elapsed.TotalMilliseconds / Math.Max(0.1, swDev.Elapsed.TotalMilliseconds):F1}x, " +
            $"peakVRAM={dev.PeakVramBytes / (1024.0 * 1024.0):F1}MB, cos={cos:F6}, maxDiff={maxDiff:E3}");

        Assert.True(cos >= 0.999, $"{pref} LatentUpscaler cosine {cos:F6} < 0.999");
    }

    private static float[] MakeInput(int t, int h, int w, int c, int seed)
    {
        var rng = new Random(seed);
        var arr = new float[checked(t * h * w * c)];
        for (int i = 0; i < arr.Length; i++)
            arr[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.75);
        return arr;
    }

    private static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double x = a[i], y = b[i];
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        double denom = Math.Sqrt(na) * Math.Sqrt(nb);
        return denom > 0 ? dot / denom : 0.0;
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > m) m = d;
        }
        return m;
    }
}
