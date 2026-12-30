namespace Glacier.Media.Tests;

using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Glacier.Inference.Gpu;
using Glacier.Media;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

public sealed class Ltx2ConnectorsAndAudioGpuTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2ConnectorsAndAudioGpuTests(ITestOutputHelper output) => _output = output;

    private sealed class MetalFactAttribute : FactAttribute
    {
        public MetalFactAttribute()
        {
            if (!OperatingSystem.IsMacOS())
            {
                Skip = "Apple Silicon Metal backend is only available on macOS.";
            }
            else if (!IsMetalRuntimeSupported())
            {
                Skip = "No Metal-capable Apple Silicon GPU detected.";
            }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool IsMetalRuntimeSupported()
        {
            try { return MetalContext.IsSupported; }
            catch { return false; }
        }
    }

    [CudaFact(requireModel: false)]
    public void TextConnectors_CpuVsCuda_Bf16AndF32_Parity()
    {
        VerifyConnectorsParity(MediaDevicePreference.Cuda, useBf16: true, seqLen: 128, validTokens: 24);
        VerifyConnectorsParity(MediaDevicePreference.Cuda, useBf16: false, seqLen: 128, validTokens: 24);
    }

    [HipFact]
    public void TextConnectors_CpuVsHip_Bf16AndF32_Parity()
    {
        VerifyConnectorsParity(MediaDevicePreference.Hip, useBf16: true, seqLen: 128, validTokens: 24);
        VerifyConnectorsParity(MediaDevicePreference.Hip, useBf16: false, seqLen: 128, validTokens: 24);
    }

    [MetalFact]
    public void TextConnectors_CpuVsMetal_Bf16AndF32_Parity()
    {
        VerifyConnectorsParity(MediaDevicePreference.Metal, useBf16: true, seqLen: 128, validTokens: 24);
        VerifyConnectorsParity(MediaDevicePreference.Metal, useBf16: false, seqLen: 128, validTokens: 24);
    }

    [CudaFact(requireModel: false)]
    public void TextConnectors_ChunkedProjIn_CudaVsCpu_ParityAndPeakVram()
    {
        // textProjIn = [256, 256*200] -> wait: keep small RAM footprint while verifying double-buffered chunking:
        // Use CaptionChannels=1024, TextProjInFactor=49 -> 1024 x 50176 BF16 = 102.7 MB (> 64 MB chunk cap -> triggers 2-stream async double-buffer!)
        var cfg = new Ltx2ConnectorsConfig
        {
            CaptionChannels = 1024,
            VideoConnectorNumAttentionHeads = 8,
            VideoConnectorAttentionHeadDim = 128,
            VideoConnectorNumLayers = 1,
            VideoConnectorNumLearnableRegisters = 16,
            AudioConnectorNumAttentionHeads = 8,
            AudioConnectorAttentionHeadDim = 128,
            AudioConnectorNumLayers = 1,
            AudioConnectorNumLearnableRegisters = 16,
            TextProjInFactor = 49
        };

        const int seqLen = 128;
        const int validTokens = 16;
        var (hidden, mask) = MakeHiddenStates(seqLen, validTokens, cfg.CaptionChannels, cfg.TextProjInFactor, leftPadded: true, seed: 77);

        using var cpu = Ltx2TextConnectors.CreateSyntheticForTest(cfg, ffnMult: 2, useBf16: true, seed: 101, MediaDevicePreference.Cpu);
        using var cuda = Ltx2TextConnectors.CreateSyntheticForTest(cfg, ffnMult: 2, useBf16: true, seed: 101, MediaDevicePreference.Cuda);

        Assert.True(cuda.IsGpuAccelerated);
        Assert.Equal("Cuda", cuda.ActiveBackend);

        var swCpu = Stopwatch.StartNew();
        var (cpuV, cpuA) = cpu.Forward(hidden, seqLen, mask, leftPadded: true);
        swCpu.Stop();

        var swGpu = Stopwatch.StartNew();
        var (gpuV, gpuA) = cuda.Forward(hidden, seqLen, mask, leftPadded: true);
        swGpu.Stop();

        double cosV = Cosine(cpuV, gpuV);
        double cosA = Cosine(cpuA, gpuA);
        double maxV = MaxAbsDiff(cpuV, gpuV);
        double maxA = MaxAbsDiff(cpuA, gpuA);
        double peakMb = cuda.PeakVramBytes / (1024.0 * 1024.0);

        _output.WriteLine(
            $"[Chunked Connectors CUDA] CPU={swCpu.Elapsed.TotalMilliseconds:F1}ms, CUDA={swGpu.Elapsed.TotalMilliseconds:F1}ms " +
            $"(proj={cuda.LastProjInMilliseconds:F1}ms, conn={cuda.LastConnectorsMilliseconds:F1}ms), " +
            $"speedup={swCpu.Elapsed.TotalMilliseconds / Math.Max(0.1, swGpu.Elapsed.TotalMilliseconds):F1}x, " +
            $"peakVRAM={peakMb:F1}MB, cosV={cosV:F6}, cosA={cosA:F6}, maxV={maxV:E3}, maxA={maxA:E3}");

        Assert.True(cosV >= 0.9999, $"Chunked CUDA video cosine {cosV:F6} < 0.9999");
        Assert.True(cosA >= 0.9999, $"Chunked CUDA audio cosine {cosA:F6} < 0.9999");
        Assert.True(peakMb <= 384.0, $"Expected chunked peak VRAM <= 384 MB, got {peakMb:F1} MB");
    }

    [CudaFact(requireModel: false)]
    public void AudioVaeVocoder_CpuVsCuda_ParityAndSpeedup()
    {
        VerifyAudioParityAndSpeedup(MediaDevicePreference.Cuda, latentCh: 8, melBins: 16, baseCh: 64, vocHidden: 128, aFrames: 6);
    }

    [CudaFact(requireModel: false)]
    public void AudioVaeVocoder_RealScaleChannels_CudaVsCpu_Speedup()
    {
        VerifyAudioParityAndSpeedup(MediaDevicePreference.Cuda, latentCh: 8, melBins: 64, baseCh: 128, vocHidden: 1024, aFrames: 6);
    }

    [HipFact]
    public void AudioVaeVocoder_CpuVsHip_ParityAndSpeedup()
    {
        VerifyAudioParityAndSpeedup(MediaDevicePreference.Hip, latentCh: 8, melBins: 16, baseCh: 64, vocHidden: 128, aFrames: 6);
    }

    [MetalFact]
    public void AudioVaeVocoder_CpuVsMetal_ParityAndSpeedup()
    {
        VerifyAudioParityAndSpeedup(MediaDevicePreference.Metal, latentCh: 8, melBins: 16, baseCh: 64, vocHidden: 128, aFrames: 6);
    }

    [Fact]
    public void TextConnectors_RightPaddedAndZeroValidTokens_SucceedsOnCpu()
    {
        var cfg = new Ltx2ConnectorsConfig
        {
            CaptionChannels = 64,
            VideoConnectorNumAttentionHeads = 2,
            VideoConnectorAttentionHeadDim = 32,
            VideoConnectorNumLayers = 1,
            VideoConnectorNumLearnableRegisters = 8,
            AudioConnectorNumAttentionHeads = 2,
            AudioConnectorAttentionHeadDim = 32,
            AudioConnectorNumLayers = 1,
            AudioConnectorNumLearnableRegisters = 8,
            TextProjInFactor = 2
        };

        using var cpu = Ltx2TextConnectors.CreateSyntheticForTest(cfg, ffnMult: 2, useBf16: true, seed: 13, MediaDevicePreference.Cpu);
        var (hidden, mask) = MakeHiddenStates(16, 0, cfg.CaptionChannels, cfg.TextProjInFactor, leftPadded: false, seed: 9);
        var (v, a) = cpu.Forward(hidden, 16, mask, leftPadded: false);
        Assert.Equal(16 * 64, v.Length);
        Assert.Equal(16 * 64, a.Length);
        Assert.All(v, x => Assert.True(float.IsFinite(x)));
        Assert.All(a, x => Assert.True(float.IsFinite(x)));
    }

    [CudaFact(requireModel: false)]
    public void TextConnectors_RealScaleConnectorBlocks_CudaSpeedup()
    {
        // Mirrors exact LTX-2 connector block geometry (dim=3840, heads=30, headDim=128, ffn=15360, seqLen=128)
        // with compact textProjInFactor=1 to measure real connector transformer block latency without allocating 1.44 GB synthetic RAM.
        var cfg = new Ltx2ConnectorsConfig
        {
            CaptionChannels = 3840,
            VideoConnectorNumAttentionHeads = 30,
            VideoConnectorAttentionHeadDim = 128,
            VideoConnectorNumLayers = 2,
            VideoConnectorNumLearnableRegisters = 128,
            AudioConnectorNumAttentionHeads = 30,
            AudioConnectorAttentionHeadDim = 128,
            AudioConnectorNumLayers = 2,
            AudioConnectorNumLearnableRegisters = 128,
            TextProjInFactor = 1
        };

        const int seqLen = 128;
        const int validTokens = 24;
        var (hidden, mask) = MakeHiddenStates(seqLen, validTokens, cfg.CaptionChannels, cfg.TextProjInFactor, leftPadded: true, seed: 55);
        using var cuda = Ltx2TextConnectors.CreateSyntheticForTest(cfg, ffnMult: 4, useBf16: true, seed: 77, MediaDevicePreference.Cuda);

        // Warmup skipped deliberately — measure cold Forward()!
        var sw = Stopwatch.StartNew();
        var (v, a) = cuda.Forward(hidden, seqLen, mask, leftPadded: true);
        sw.Stop();

        double peakMb = cuda.PeakVramBytes / (1024.0 * 1024.0);
        _output.WriteLine(
            $"[Full-Scale 4x3840 Connector Blocks Cold CUDA] total={sw.Elapsed.TotalMilliseconds:F1}ms " +
            $"(proj={cuda.LastProjInMilliseconds:F1}ms, conn={cuda.LastConnectorsMilliseconds:F1}ms), peakVRAM={peakMb:F1}MB");

        Assert.All(v, x => Assert.True(float.IsFinite(x)));
        Assert.All(a, x => Assert.True(float.IsFinite(x)));
        Assert.True(sw.Elapsed.TotalMilliseconds < 2000.0, $"Cold 4x3840 connector blocks took {sw.Elapsed.TotalMilliseconds:F1}ms (> 2000ms)");
    }

    private void VerifyConnectorsParity(MediaDevicePreference pref, bool useBf16, int seqLen, int validTokens)
    {
        var cfg = new Ltx2ConnectorsConfig
        {
            CaptionChannels = 256,
            VideoConnectorNumAttentionHeads = 4,
            VideoConnectorAttentionHeadDim = 64,
            VideoConnectorNumLayers = 2,
            VideoConnectorNumLearnableRegisters = 16,
            AudioConnectorNumAttentionHeads = 4,
            AudioConnectorAttentionHeadDim = 64,
            AudioConnectorNumLayers = 2,
            AudioConnectorNumLearnableRegisters = 16,
            TextProjInFactor = 4
        };

        var (hidden, mask) = MakeHiddenStates(seqLen, validTokens, cfg.CaptionChannels, cfg.TextProjInFactor, leftPadded: true, seed: 23);

        using var cpu = Ltx2TextConnectors.CreateSyntheticForTest(cfg, ffnMult: 4, useBf16: useBf16, seed: 42, MediaDevicePreference.Cpu);
        using var dev = Ltx2TextConnectors.CreateSyntheticForTest(cfg, ffnMult: 4, useBf16: useBf16, seed: 42, pref);

        Assert.True(dev.IsGpuAccelerated, $"Expected {pref} acceleration for Ltx2TextConnectors.");
        Assert.Equal(pref.ToString(), dev.ActiveBackend);

        var swCpu = Stopwatch.StartNew();
        var (cpuV, cpuA) = cpu.Forward(hidden, seqLen, mask, leftPadded: true);
        swCpu.Stop();

        var swDev = Stopwatch.StartNew();
        var (devV, devA) = dev.Forward(hidden, seqLen, mask, leftPadded: true);
        swDev.Stop();

        double cosV = Cosine(cpuV, devV);
        double cosA = Cosine(cpuA, devA);
        double maxV = MaxAbsDiff(cpuV, devV);
        double maxA = MaxAbsDiff(cpuA, devA);

        _output.WriteLine(
            $"[Connectors {pref} {(useBf16 ? "BF16" : "F32")}] CPU={swCpu.Elapsed.TotalMilliseconds:F1}ms, {pref}={swDev.Elapsed.TotalMilliseconds:F1}ms " +
            $"(proj={dev.LastProjInMilliseconds:F1}ms, conn={dev.LastConnectorsMilliseconds:F1}ms), " +
            $"cosV={cosV:F6}, cosA={cosA:F6}, maxV={maxV:E3}, maxA={maxA:E3}");

        Assert.True(cosV >= 0.9999, $"{pref} {(useBf16 ? "BF16" : "F32")} video cosine {cosV:F6} < 0.9999");
        Assert.True(cosA >= 0.9999, $"{pref} {(useBf16 ? "BF16" : "F32")} audio cosine {cosA:F6} < 0.9999");
    }

    private void VerifyAudioParityAndSpeedup(MediaDevicePreference pref, int latentCh, int melBins, int baseCh, int vocHidden, int aFrames)
    {
        int packedCh = latentCh * (melBins / 4);
        var rng = new Random(99);
        var latents = new float[aFrames * packedCh];
        for (int i = 0; i < latents.Length; i++)
            latents[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.5);

        using var cpu = Ltx2RealAudioVaeVocoder.CreateSyntheticForTest(latentCh, melBins, baseCh, vocHidden, seed: 37, MediaDevicePreference.Cpu);
        using var dev = Ltx2RealAudioVaeVocoder.CreateSyntheticForTest(latentCh, melBins, baseCh, vocHidden, seed: 37, pref);

        Assert.True(dev.IsGpuAccelerated, $"Expected {pref} acceleration for Ltx2RealAudioVaeVocoder.");
        Assert.Equal(pref.ToString(), dev.ActiveBackend);

        var swCpu = Stopwatch.StartNew();
        float[] cpuPcm = cpu.Decode(latents, aFrames, packedCh);
        swCpu.Stop();

        // First call populates lazy device weight cache
        var swCold = Stopwatch.StartNew();
        float[] devPcm = dev.Decode(latents, aFrames, packedCh);
        swCold.Stop();
        ulong coldPeakBytes = dev.PeakVramBytes;

        // Second call reuses cached device weights
        var swWarm = Stopwatch.StartNew();
        float[] devPcm2 = dev.Decode(latents, aFrames, packedCh);
        swWarm.Stop();
        ulong warmPeakBytes = dev.PeakVramBytes;

        Assert.Equal(cpuPcm.Length, devPcm.Length);
        Assert.All(devPcm, x => Assert.True(float.IsFinite(x)));
        Assert.True(warmPeakBytes >= coldPeakBytes, $"Expected warm PeakVramBytes ({warmPeakBytes}) >= cold ({coldPeakBytes})");

        double cos1 = Cosine(cpuPcm, devPcm);
        double max1 = MaxAbsDiff(cpuPcm, devPcm);
        double cpuPeak = MaxAbs(cpuPcm);
        double relErr = cpuPeak > 1e-12 ? max1 / cpuPeak : max1;
        double cosRepeat = Cosine(devPcm, devPcm2);
        double peakMb = dev.PeakVramBytes / (1024.0 * 1024.0);

        _output.WriteLine(
            $"[AudioVaeVocoder {pref} baseCh={baseCh} voc={vocHidden} aF={aFrames}] CPU={swCpu.Elapsed.TotalMilliseconds:F1}ms, " +
            $"{pref} cold={swCold.Elapsed.TotalMilliseconds:F1}ms, warm={swWarm.Elapsed.TotalMilliseconds:F1}ms " +
            $"(aVae={dev.LastAudioVaeMilliseconds:F1}ms, voc={dev.LastVocoderMilliseconds:F1}ms), " +
            $"speedup={swCpu.Elapsed.TotalMilliseconds / Math.Max(0.1, swWarm.Elapsed.TotalMilliseconds):F1}x, " +
            $"peakVRAM={peakMb:F1}MB, cos={cos1:F6}, max={max1:E3}, cpuPeak={cpuPeak:E3}, rel={relErr:E3}, repeatCos={cosRepeat:F6}");

        Assert.True(cos1 >= 0.9995, $"{pref} AudioVaeVocoder cosine {cos1:F6} < 0.9995");
        Assert.True(cosRepeat >= 0.99999, $"{pref} repeated decode drift: cos={cosRepeat:F6}");
    }

    private static (float[] Hidden, int[] Mask) MakeHiddenStates(int seqLen, int validTokens, int dim, int layers, bool leftPadded, int seed)
    {
        var rng = new Random(seed);
        var hidden = new float[seqLen * dim * layers];
        var mask = new int[seqLen];
        int start = leftPadded ? (seqLen - validTokens) : 0;
        for (int t = 0; t < validTokens; t++)
            mask[start + t] = 1;
        for (int i = 0; i < hidden.Length; i++)
            hidden[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 3.0);
        return (hidden, mask);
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

    private static float MaxAbs(ReadOnlySpan<float> a)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float v = MathF.Abs(a[i]);
            if (v > m) m = v;
        }
        return m;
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
