namespace Glacier.Media.Tests;

using System;
using System.IO;
using Glacier.Media.Video.Ltx2;
using Xunit;

public sealed class Ltx2AudioVaeEncoderTests
{
    [Fact]
    public void TryLoad_MissingDirectory_ReturnsNull()
    {
        string missing = Path.Combine(Path.GetTempPath(), "glacier_missing_audio_vae_" + Guid.NewGuid().ToString("N"));
        Assert.Null(Ltx2RealAudioVaeEncoder.TryLoad(missing));
    }

    [Fact]
    public void PrepareStereoWaveform_MonoAndDownsample_ProducesExactLengthAndFinite()
    {
        int srcSr = 48000;
        int srcFrames = srcSr / 2; // 0.5 s
        var mono = new float[srcFrames];
        for (int i = 0; i < srcFrames; i++)
            mono[i] = 0.5f * MathF.Sin(2f * MathF.PI * 440f * i / srcSr);

        int targetFrames = 8000; // 0.5 s @ 16 kHz
        float[] stereo = Ltx2RealAudioVaeEncoder.PrepareStereoWaveform(mono, srcSr, 1, 16000, targetFrames);

        Assert.Equal(targetFrames * 2, stereo.Length);
        double maxAbs = 0;
        for (int i = 0; i < targetFrames; i++)
        {
            Assert.True(float.IsFinite(stereo[i * 2]));
            Assert.Equal(stereo[i * 2], stereo[i * 2 + 1], 6);
            maxAbs = Math.Max(maxAbs, Math.Abs(stereo[i * 2]));
        }
        Assert.InRange(maxAbs, 0.40, 0.55);
    }

    [Fact]
    public void ComputeStereoLogMelSpectrogram_SineWaveHasPeakEnergyNearTargetBin()
    {
        using var enc = Ltx2RealAudioVaeEncoder.CreateSyntheticForTest(latentCh: 8, melBins: 64, baseCh: 16, devicePreference: MediaDevicePreference.Cpu);
        int sr = 16000;
        int samples = 16000; // 1.0 s
        int frames = samples / 160 + 1;
        var stereo = new float[samples * 2];
        for (int i = 0; i < samples; i++)
        {
            float l = 0.6f * MathF.Sin(2f * MathF.PI * 1000f * i / sr);
            float r = 0.0f; // Silence on R channel to verify stereo separation
            stereo[i * 2] = l;
            stereo[i * 2 + 1] = r;
        }

        float[] mel = enc.ComputeStereoLogMelSpectrogram(stereo, samples, frames);
        Assert.Equal(2 * frames * 64, mel.Length);

        int midFrame = frames / 2;
        float maxL = float.NegativeInfinity;
        int peakBinL = -1;
        float maxR = float.NegativeInfinity;
        for (int m = 0; m < 64; m++)
        {
            float vl = mel[(0 * frames + midFrame) * 64 + m];
            float vr = mel[(1 * frames + midFrame) * 64 + m];
            Assert.True(float.IsFinite(vl) && float.IsFinite(vr));
            Assert.True(vl >= MathF.Log(Ltx2RealAudioVaeEncoder.MelLogClampMin) - 1e-4f);
            if (vl > maxL) { maxL = vl; peakBinL = m; }
            if (vr > maxR) maxR = vr;
        }

        Assert.True(maxL > maxR + 5.0f, $"Expected left 1kHz tone ({maxL:F2}) well above silent right ({maxR:F2}).");
        Assert.InRange(peakBinL, 12, 22);
    }

    [Fact]
    public void EncodeAudio_CpuVsGpuParity_AndExactShape()
    {
        int sr = 24000;
        int frames = sr / 2; // 0.5 s
        var pcm = new float[frames * 2];
        for (int i = 0; i < frames; i++)
        {
            pcm[i * 2] = 0.35f * MathF.Sin(2f * MathF.PI * 330f * i / sr);
            pcm[i * 2 + 1] = 0.25f * MathF.Sin(2f * MathF.PI * 660f * i / sr);
        }

        int targetLatentFrames = 13;
        using var cpu = Ltx2RealAudioVaeEncoder.CreateSyntheticForTest(latentCh: 8, melBins: 64, baseCh: 32, seed: 77, devicePreference: MediaDevicePreference.Cpu);
        float[] refLat = cpu.EncodeAudio(pcm, sr, 2, targetLatentFrames);

        Assert.Equal(targetLatentFrames * 128, refLat.Length);
        foreach (float v in refLat) Assert.True(float.IsFinite(v));

        using var cuda = Ltx2RealAudioVaeEncoder.CreateSyntheticForTest(latentCh: 8, melBins: 64, baseCh: 32, seed: 77, devicePreference: MediaDevicePreference.Cuda);
        if (cuda.IsGpuAccelerated)
        {
            float[] gpuLat = cuda.EncodeAudio(pcm, sr, 2, targetLatentFrames);
            Assert.Equal(refLat.Length, gpuLat.Length);
            double cos = CosineSimilarity(refLat, gpuLat);
            Assert.True(cos >= 0.999, $"CUDA vs CPU AudioVaeEncoder cos={cos:F6} < 0.999");
        }

        using var rocm = Ltx2RealAudioVaeEncoder.CreateSyntheticForTest(latentCh: 8, melBins: 64, baseCh: 32, seed: 77, devicePreference: MediaDevicePreference.Hip);
        if (rocm.IsGpuAccelerated)
        {
            float[] hipLat = rocm.EncodeAudio(pcm, sr, 2, targetLatentFrames);
            double cos = CosineSimilarity(refLat, hipLat);
            Assert.True(cos >= 0.999, $"HIP vs CPU AudioVaeEncoder cos={cos:F6} < 0.999");
        }

        if (OperatingSystem.IsMacOS())
        {
            using var metal = Ltx2RealAudioVaeEncoder.CreateSyntheticForTest(latentCh: 8, melBins: 64, baseCh: 32, seed: 77, devicePreference: MediaDevicePreference.Metal);
            if (metal.IsMetalAccelerated)
            {
                float[] mLat = metal.EncodeAudio(pcm, sr, 2, targetLatentFrames);
                double cos = CosineSimilarity(refLat, mLat);
                Assert.True(cos >= 0.999, $"Metal vs CPU AudioVaeEncoder cos={cos:F6} < 0.999");
            }
        }
    }

    [Fact]
    public void EncodeAudio_ShorterAndLongerInputs_PadAndTrimCleanly()
    {
        using var enc = Ltx2RealAudioVaeEncoder.CreateSyntheticForTest(latentCh: 8, melBins: 64, baseCh: 16, seed: 19, devicePreference: MediaDevicePreference.Cpu);

        // Very short (0.05 s) into 10 latent frames
        var shortPcm = new float[800];
        Array.Fill(shortPcm, 0.1f);
        float[] zShort = enc.EncodeAudio(shortPcm, 16000, 1, 10);
        Assert.Equal(10 * 128, zShort.Length);
        foreach (float v in zShort) Assert.True(float.IsFinite(v));

        // Long (2.0 s) trimmed to 8 latent frames
        var longPcm = new float[32000 * 2];
        for (int i = 0; i < 32000; i++)
        {
            longPcm[i * 2] = 0.2f * MathF.Sin(2f * MathF.PI * 220f * i / 32000f);
            longPcm[i * 2 + 1] = longPcm[i * 2];
        }
        float[] zLong = enc.EncodeAudio(longPcm, 32000, 2, 8);
        Assert.Equal(8 * 128, zLong.Length);
        foreach (float v in zLong) Assert.True(float.IsFinite(v));
    }

    private static double CosineSimilarity(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        double denom = Math.Sqrt(na * nb);
        return denom > 0 ? dot / denom : 0;
    }
}
