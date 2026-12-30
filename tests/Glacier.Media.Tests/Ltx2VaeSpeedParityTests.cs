namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Media;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public sealed class Ltx2VaeSpeedParityTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2VaeSpeedParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (double CosSim, int MaxByteDiff, double MeanAbsByteDiff) CompareFrames(
        IReadOnlyList<byte[]> reference,
        IReadOnlyList<byte[]> actual)
    {
        Assert.Equal(reference.Count, actual.Count);
        double dot = 0, normR = 0, normA = 0, sumAbs = 0;
        int maxDiff = 0;
        long count = 0;
        for (int f = 0; f < reference.Count; f++)
        {
            byte[] r = reference[f];
            byte[] a = actual[f];
            Assert.Equal(r.Length, a.Length);
            for (int i = 0; i < r.Length; i++)
            {
                double rv = r[i] / 255.0;
                double av = a[i] / 255.0;
                dot += rv * av;
                normR += rv * rv;
                normA += av * av;
                int d = Math.Abs(r[i] - a[i]);
                if (d > maxDiff) maxDiff = d;
                sumAbs += d;
                count++;
            }
        }
        double cos = (normR > 0 && normA > 0) ? dot / (Math.Sqrt(normR) * Math.Sqrt(normA)) : 1.0;
        return (cos, maxDiff, sumAbs / Math.Max(1, count));
    }

    private static (double CosSim, float MaxAbs, bool HasNonFinite) CompareFloats(ReadOnlySpan<float> reference, ReadOnlySpan<float> actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double dot = 0, normR = 0, normA = 0;
        float maxAbs = 0f;
        bool nonFinite = false;
        for (int i = 0; i < reference.Length; i++)
        {
            float r = reference[i], a = actual[i];
            if (!float.IsFinite(a)) nonFinite = true;
            float d = MathF.Abs(r - a);
            if (d > maxAbs) maxAbs = d;
            dot += (double)r * a;
            normR += (double)r * r;
            normA += (double)a * a;
        }
        double cos = (normR > 0 && normA > 0) ? dot / (Math.Sqrt(normR) * Math.Sqrt(normA)) : 1.0;
        return (cos, maxAbs, nonFinite);
    }

    private static float[] MakeDeterministicLatents(int t, int h, int w, int c, int seed = 77)
    {
        var rng = new Random(seed);
        var arr = new float[t * h * w * c];
        for (int i = 0; i < arr.Length; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return arr;
    }

    private static List<byte[]> MakeDeterministicRgbFrames(int frames, int width, int height, int seed = 88)
    {
        var rng = new Random(seed);
        var list = new List<byte[]>(frames);
        for (int f = 0; f < frames; f++)
        {
            var rgb = new byte[width * height * 3];
            rng.NextBytes(rgb);
            list.Add(rgb);
        }
        return list;
    }

    private void VerifyDecoderParity(MediaDevicePreference gpuPref, string label)
    {
        const int vFrames = 3, vH = 4, vW = 6, latC = 32;
        var latents = MakeDeterministicLatents(vFrames, vH, vW, latC);

        using var cpuDec = Ltx2RealVideoVaeDecoder.CreateSyntheticForTest(
            latentChannels: latC, baseChannels: 32, numUpBlocks: 2, resnetsPerBlock: 1,
            devicePreference: MediaDevicePreference.Cpu, seed: 303);
        var cpuFrames = cpuDec.Decode(latents, vFrames, vH, vW, latC);

        using var gpuDec = Ltx2RealVideoVaeDecoder.CreateSyntheticForTest(
            latentChannels: latC, baseChannels: 32, numUpBlocks: 2, resnetsPerBlock: 1,
            devicePreference: gpuPref, seed: 303);
        Assert.True(gpuDec.IsGpuImplicitGemmActive, $"{label}: expected IsGpuImplicitGemmActive == true");
        var gpuFrames = gpuDec.Decode(latents, vFrames, vH, vW, latC);

        var (cos, maxDiff, meanAbs) = CompareFrames(cpuFrames, gpuFrames);
        _output.WriteLine($"[{label}] Synthetic Decoder Parity (CPU vs Implicit-GEMM): frames={gpuFrames.Count}, cos={cos:F6}, maxByteDiff={maxDiff}, meanAbs={meanAbs:F3}");
        Assert.True(cos >= 0.9995, $"[{label}] Decoder cosine {cos:F6} < 0.9995");
        Assert.True(maxDiff <= 3, $"[{label}] Decoder maxByteDiff {maxDiff} > 3");
    }

    private void VerifyEncoderParity(MediaDevicePreference gpuPref, string label)
    {
        const int frames = 5, width = 64, height = 64, latC = 16;
        var rgb = MakeDeterministicRgbFrames(frames, width, height);

        using var cpuEnc = Ltx2RealVideoVaeEncoder.CreateSyntheticForTest(
            latentChannels: latC, devicePreference: MediaDevicePreference.Cpu, seed: 404);
        var (cpuLat, ct, ch, cw) = cpuEnc.EncodeFrames(rgb, width, height);

        using var gpuEnc = Ltx2RealVideoVaeEncoder.CreateSyntheticForTest(
            latentChannels: latC, devicePreference: gpuPref, seed: 404);
        Assert.True(gpuEnc.IsGpuImplicitGemmActive, $"{label}: expected Encoder IsGpuImplicitGemmActive == true");
        var (gpuLat, gt, gh, gw) = gpuEnc.EncodeFrames(rgb, width, height);

        Assert.Equal((ct, ch, cw), (gt, gh, gw));
        var (cos, maxAbs, nonFinite) = CompareFloats(cpuLat, gpuLat);
        _output.WriteLine($"[{label}] Synthetic Encoder Parity (CPU vs Implicit-GEMM): out=({gt}x{gh}x{gw}x{latC}), cos={cos:F6}, maxAbs={maxAbs:E2}");
        Assert.False(nonFinite);
        Assert.True(cos >= 0.9995, $"[{label}] Encoder cosine {cos:F6} < 0.9995");
    }

    private void BenchmarkDecoderBeforeAfter(MediaDevicePreference gpuPref, string label)
    {
        // Realistic LTX-2 latent -> 512x320x49f geometry with 3 up-blocks (128 base channels -> 1024 mid, 2 resnets/block)
        const int vFrames = 7, vH = 10, vW = 16, latC = 128;
        var latents = MakeDeterministicLatents(vFrames, vH, vW, latC, seed: 99);

        string? prevEnv = Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM");
        try
        {
            // 1. Legacy im2col + Q8_0 baseline
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM", "1");
            double legacyMs;
            List<byte[]> legacyFrames;
            using (var legacyDec = Ltx2RealVideoVaeDecoder.CreateSyntheticForTest(
                latentChannels: latC, baseChannels: 128, numUpBlocks: 3, resnetsPerBlock: 1,
                devicePreference: gpuPref, seed: 505))
            {
                Assert.False(legacyDec.IsGpuImplicitGemmActive);
                Assert.True(legacyDec.IsFullGpuResidentActive);
                _ = legacyDec.Decode(latents, vFrames, vH, vW, latC); // warmup
                var sw = Stopwatch.StartNew();
                legacyFrames = legacyDec.Decode(latents, vFrames, vH, vW, latC);
                sw.Stop();
                legacyMs = sw.Elapsed.TotalMilliseconds;
            }

            // 2. New Implicit-GEMM FP16 Tensor Core / WMMA path
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM", null);
            double implicitColdMs, implicitWarmMs;
            List<byte[]> implicitFrames;
            using (var implicitDec = Ltx2RealVideoVaeDecoder.CreateSyntheticForTest(
                latentChannels: latC, baseChannels: 128, numUpBlocks: 3, resnetsPerBlock: 1,
                devicePreference: gpuPref, seed: 505))
            {
                Assert.True(implicitDec.IsGpuImplicitGemmActive);
                var swCold = Stopwatch.StartNew();
                _ = implicitDec.Decode(latents, vFrames, vH, vW, latC);
                swCold.Stop();
                implicitColdMs = swCold.Elapsed.TotalMilliseconds;

                var swWarm = Stopwatch.StartNew();
                implicitFrames = implicitDec.Decode(latents, vFrames, vH, vW, latC);
                swWarm.Stop();
                implicitWarmMs = swWarm.Elapsed.TotalMilliseconds;
            }

            var (cos, maxDiff, meanAbs) = CompareFrames(legacyFrames, implicitFrames);
            double speedup = legacyMs / Math.Max(0.1, implicitWarmMs);
            _output.WriteLine($"[{label}] LTX-2 512x320x49f VAE Decoder (128->1024->512->256->128, 1 res/blk): Legacy im2col={legacyMs:F1} ms | Implicit-GEMM cold={implicitColdMs:F1} ms, warm={implicitWarmMs:F1} ms | Speedup={speedup:F2}x | cos={cos:F6}, maxByteDiff={maxDiff}, meanAbs={meanAbs:F3}");
            Assert.True(cos >= 0.999, $"[{label}] Legacy vs Implicit-GEMM cosine {cos:F6} < 0.999");
            Assert.True(implicitWarmMs < legacyMs, $"[{label}] Expected Implicit-GEMM ({implicitWarmMs:F1} ms) to beat legacy im2col ({legacyMs:F1} ms)");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_NO_IMPLICIT_GEMM", prevEnv);
        }
    }

    [Fact]
    public void VideoVae_Cuda_ImplicitGemm_ParityAndSpeedup()
    {
        if (!MediaGpuRuntime.IsCudaAvailable)
        {
            _output.WriteLine("CUDA not available; skipping.");
            return;
        }
        VerifyDecoderParity(MediaDevicePreference.Cuda, "CUDA");
        VerifyEncoderParity(MediaDevicePreference.Cuda, "CUDA");
        BenchmarkDecoderBeforeAfter(MediaDevicePreference.Cuda, "CUDA");
    }

    [Fact]
    public void VideoVae_Hip_ImplicitGemm_ParityAndSpeedup()
    {
        if (!MediaGpuRuntime.IsHipAvailable)
        {
            _output.WriteLine("AMD HIP not available; skipping.");
            return;
        }
        VerifyDecoderParity(MediaDevicePreference.Hip, "HIP");
        VerifyEncoderParity(MediaDevicePreference.Hip, "HIP");
        BenchmarkDecoderBeforeAfter(MediaDevicePreference.Hip, "HIP");
    }
}
