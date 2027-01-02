namespace Glacier.Media.Tests;

using System;
using Glacier.Media.Video.Wan;
using Xunit;
using Xunit.Abstractions;

public sealed class Wan22I2vTests
{
    private readonly ITestOutputHelper _output;

    public Wan22I2vTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void Wan22Schedule_BoundarySplitAt0900_IsExact()
    {
        var (s4, h4, l4) = Wan22I2vPipeline.BuildSchedule(4, shift: 5.0f, boundaryRatio: 0.900f);
        Assert.Equal(5, s4.Length);
        Assert.Equal(1.0f, s4[0], 4);
        Assert.Equal(0.0f, s4[^1], 6);
        Assert.True(h4 >= 1 && l4 >= 1 && h4 + l4 == 4);
        for (int i = 0; i < 4; i++) Assert.True(s4[i] > s4[i + 1]);
        _output.WriteLine($"4-step shift=5.0: sigmas=[{string.Join(", ", Array.ConvertAll(s4, v => v.ToString("F3")))}] High={h4} Low={l4}");

        var (s6, h6, l6) = Wan22I2vPipeline.BuildSchedule(6, shift: 5.0f, boundaryRatio: 0.900f);
        Assert.Equal(7, s6.Length);
        Assert.Equal(6, h6 + l6);
        Assert.True(h6 >= 1 && l6 >= 1);
        _output.WriteLine($"6-step shift=5.0: sigmas=[{string.Join(", ", Array.ConvertAll(s6, v => v.ToString("F3")))}] High={h6} Low={l6}");
    }

    [Fact]
    public void Wan22StandaloneDiT_CpuVsGpu_Parity_NoClipNoAudio()
    {
        var cfg = new WanInfiniteTalkConfig
        {
            Dim = 256,
            FfnDim = 512,
            NumHeads = 2,
            NumLayers = 2,
            InChannels = 36,
            OutChannels = 16,
            TextDim = 128,
            TextLen = 8,
            FreqDim = 64,
            HasClipVision = false,
            HasAudioCrossAttn = false,
        };

        const int latT = 2, latH = 8, latW = 8;
        int hw = latH * latW;
        var rng = new Random(123);
        var x = new float[latT * 16 * hw];
        var y = new float[latT * 20 * hw];
        var txt = new float[cfg.TextLen * cfg.TextDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * 0.4f;
        for (int i = 0; i < y.Length; i++) y[i] = (float)(rng.NextDouble() * 2 - 1) * 0.4f;
        for (int i = 0; i < txt.Length; i++) txt[i] = (float)(rng.NextDouble() * 2 - 1) * 0.3f;

        using var cpu = WanInfiniteTalkDiT.CreateSynthetic(cfg, loraRank: 16, loraScale: 1.0f, seed: 31, devicePreference: MediaDevicePreference.Cpu);
        using var gpu = WanInfiniteTalkDiT.CreateSynthetic(cfg, loraRank: 16, loraScale: 1.0f, seed: 31, devicePreference: MediaDevicePreference.Cuda);

        float[] outCpu = cpu.ForwardI2v(x, y, 900.0f, txt, cfg.TextLen, null, latT, latH, latW);
        Assert.Equal(latT * 16 * hw, outCpu.Length);
        foreach (float v in outCpu) Assert.True(float.IsFinite(v));

        if (!gpu.IsGpuAccelerated)
        {
            _output.WriteLine("CUDA unavailable; CPU standalone Wan2.2 forward verified finite.");
            return;
        }

        float[] outGpu = gpu.ForwardI2v(x, y, 900.0f, txt, cfg.TextLen, null, latT, latH, latW);
        double cos = CosineSimilarity(outCpu, outGpu);
        _output.WriteLine($"Wan2.2 standalone DiT ({gpu.ActiveBackend}): cos={cos:F6}");
        Assert.True(cos >= 0.9995, $"Expected Wan2.2 standalone CPU-vs-GPU cos >= 0.9995, got {cos:F6}");

        // Verify live LoRA scaling changes output (exercises DiffModulation + HeadDiffMod + LoRA)
        gpu.SetLoraScale(0.0f);
        float[] outNoLora = gpu.ForwardI2v(x, y, 900.0f, txt, cfg.TextLen, null, latT, latH, latW);
        double diff = 0;
        for (int i = 0; i < outGpu.Length; i++) diff += Math.Abs(outGpu[i] - outNoLora[i]);
        Assert.True(diff > 1e-2, $"Expected LoRA scale 1.0 vs 0.0 to change velocity output, diff={diff}");
    }

    private static double CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
    }
}
