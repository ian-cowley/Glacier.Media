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

    private static double ComputePsnr(IReadOnlyList<byte[]> reference, IReadOnlyList<byte[]> actual)
    {
        Assert.Equal(reference.Count, actual.Count);
        double mse = 0;
        long count = 0;
        for (int f = 0; f < reference.Count; f++)
        {
            byte[] r = reference[f], a = actual[f];
            Assert.Equal(r.Length, a.Length);
            for (int i = 0; i < r.Length; i++)
            {
                double d = r[i] - a[i];
                mse += d * d;
                count++;
            }
        }
        mse /= Math.Max(1, count);
        if (mse <= 1e-12) return 99.0;
        return 10.0 * Math.Log10((255.0 * 255.0) / mse);
    }

    private void VerifyTemporalTilingParity(MediaDevicePreference gpuPref, string label)
    {
        // Multi-frame latent (T=9 -> 33 output frames with 2 up-blocks, or 65 frames with 3 up-blocks)
        const int vFrames = 9, vH = 6, vW = 8, latC = 32;
        var latents = MakeDeterministicLatents(vFrames, vH, vW, latC, seed: 707);

        string? prevTileEnv = Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T");
        try
        {
            using var dec = Ltx2RealVideoVaeDecoder.CreateSyntheticForTest(
                latentChannels: latC, baseChannels: 32, numUpBlocks: 3, resnetsPerBlock: 1,
                devicePreference: gpuPref, seed: 707);
            Assert.True(dec.IsGpuImplicitGemmActive, $"{label}: expected Implicit-GEMM active");

            // 1. Untiled reference decode (65 frames = (9 - 1) * 8 + 1)
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T", null);
            var untiled = dec.Decode(latents, vFrames, vH, vW, latC);
            Assert.False(dec.LastDecodeUsedTemporalTiling);
            Assert.Equal(1, dec.LastDecodeTemporalTileCount);
            Assert.Equal(65, untiled.Count);

            // 2. Forced temporal tiling with tileT=5 (halo=2 -> 3 overlapping tiles)
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T", "5");
            var tiled = dec.Decode(latents, vFrames, vH, vW, latC);
            Assert.True(dec.LastDecodeUsedTemporalTiling);
            Assert.True(dec.LastDecodeTemporalTileCount >= 2, $"Expected >= 2 tiles, got {dec.LastDecodeTemporalTileCount}");
            Assert.Equal(5, dec.LastDecodeTemporalTileSize);
            Assert.Equal(untiled.Count, tiled.Count);

            var (cos, maxDiff, meanAbs) = CompareFrames(untiled, tiled);
            double psnr = ComputePsnr(untiled, tiled);
            _output.WriteLine($"[{label}] Temporal Tiling Parity (T={vFrames}->{tiled.Count}f, tileT=5, tiles={dec.LastDecodeTemporalTileCount}): PSNR={psnr:F2} dB, cos={cos:F6}, maxByteDiff={maxDiff}, meanAbs={meanAbs:F3}");
            Assert.True(psnr >= 40.0, $"[{label}] Tiled vs untiled PSNR {psnr:F2} dB < 40 dB");
            Assert.True(cos >= 0.9995, $"[{label}] Tiled vs untiled cosine {cos:F6} < 0.9995");
            Assert.True(maxDiff <= 2, $"[{label}] Tiled vs untiled maxByteDiff {maxDiff} > 2");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T", prevTileEnv);
        }
    }

    private void VerifyHd1280x720MemoryBoundTiling(MediaDevicePreference gpuPref, string label)
    {
        // 1280x704x49f (h=22, w=40, t=7 -> out 704x1280x49f; 1280x720 padded to /32 = 1280x736: h=23, w=40 -> 736x1280x49f!)
        const int vFrames = 7, vH = 23, vW = 40, latC = 128;
        var latents = MakeDeterministicLatents(vFrames, vH, vW, latC, seed: 808);

        string? prevTileEnv = Environment.GetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T");
        try
        {
            using var dec = Ltx2RealVideoVaeDecoder.CreateSyntheticForTest(
                latentChannels: latC, baseChannels: 128, numUpBlocks: 3, resnetsPerBlock: 1,
                devicePreference: gpuPref, seed: 808);
            Assert.True(dec.IsGpuImplicitGemmActive);

            // Verify untiled activation estimate exceeds 0.45 * 4 GiB (triggering auto-tiling on 8-12 GB discrete GPUs)
            long untiledEst = dec.EstimatePeakActivationBytes(vFrames, vH, vW);
            int autoTileFor8Gb = dec.ResolveTemporalTileSize(vFrames, vH, vW, safeAvailableBytes: 3_000UL * 1024 * 1024);
            Assert.True(untiledEst > 3_000L * 1024 * 1024, $"Expected HD untiled peak > 3 GiB, got {untiledEst / (1024.0 * 1024.0):F1} MiB");
            Assert.True(autoTileFor8Gb < vFrames && autoTileFor8Gb >= 3, $"Expected auto tileT in [3..6] for 3 GiB headroom, got {autoTileFor8Gb}");

            // Verify 512x320x49f stays UNTILED at 3 GiB headroom (zero slowdown!)
            int sdTileFor8Gb = dec.ResolveTemporalTileSize(7, 10, 16, safeAvailableBytes: 3_000UL * 1024 * 1024);
            Assert.Equal(7, sdTileFor8Gb);

            // Execute live HD 1280x736x49f decode tiled with tileT=3 on real GPU to verify zero OOM & fast speed!
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T", "3");
            var sw = Stopwatch.StartNew();
            var hdFrames = dec.Decode(latents, vFrames, vH, vW, latC);
            sw.Stop();

            Assert.True(dec.LastDecodeUsedTemporalTiling);
            Assert.Equal(49, hdFrames.Count);
            Assert.Equal(1280 * 736 * 3, hdFrames[0].Length);
            _output.WriteLine($"[{label}] Live HD 1280x736x49f Temporal-Tiled Decode (untiledEst={untiledEst / (1024.0 * 1024.0):F0} MiB, tileT=3, tiles={dec.LastDecodeTemporalTileCount}, autoTile@3GB={autoTileFor8Gb}): {sw.Elapsed.TotalMilliseconds:F1} ms (ZERO OOM!)");
        }
        finally
        {
            Environment.SetEnvironmentVariable("GLACIER_LTX2_VAE_TILE_T", prevTileEnv);
        }
    }

    [Fact]
    public void VideoVae_Cuda_TemporalTiling_ParityAndHd720p()
    {
        if (!MediaGpuRuntime.IsCudaAvailable)
        {
            _output.WriteLine("CUDA not available; skipping.");
            return;
        }
        VerifyTemporalTilingParity(MediaDevicePreference.Cuda, "CUDA");
        VerifyHd1280x720MemoryBoundTiling(MediaDevicePreference.Cuda, "CUDA");
    }

    [Fact]
    public void VideoVae_Hip_TemporalTiling_ParityAndHd720p()
    {
        if (!MediaGpuRuntime.IsHipAvailable)
        {
            _output.WriteLine("AMD HIP not available; skipping.");
            return;
        }
        VerifyTemporalTilingParity(MediaDevicePreference.Hip, "HIP");
        VerifyHd1280x720MemoryBoundTiling(MediaDevicePreference.Hip, "HIP");
    }
}
