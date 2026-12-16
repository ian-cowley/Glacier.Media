namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Media;
using Glacier.Media.Image;
using Glacier.Media.Video;
using Glacier.Media.Video.Wan;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public unsafe sealed class WanWorkflowUpgradeTests
{
    private readonly ITestOutputHelper _output;

    public WanWorkflowUpgradeTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static byte[] MakePhotographicFrame(int width, int height, float phaseShift = 0f, float hueShift = 0f)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            float ny = (float)y / Math.Max(1, height - 1);
            for (int x = 0; x < width; x++)
            {
                float nx = (float)x / Math.Max(1, width - 1);
                float sx = nx + phaseShift;
                float r = 0.50f + 0.35f * MathF.Sin(sx * MathF.PI * 2.0f + hueShift) * MathF.Cos(ny * MathF.PI * 1.2f);
                float g = 0.48f + 0.35f * MathF.Cos(ny * MathF.PI * 1.5f + sx * 2.4f - hueShift * 0.5f);
                float b = 0.25f + 0.55f * (1.0f - ny) + 0.12f * MathF.Sin((sx + ny) * 4.5f + hueShift);
                int o = (y * width + x) * 3;
                rgb[o + 0] = (byte)Math.Clamp((int)MathF.Round(r * 255f), 0, 255);
                rgb[o + 1] = (byte)Math.Clamp((int)MathF.Round(g * 255f), 0, 255);
                rgb[o + 2] = (byte)Math.Clamp((int)MathF.Round(b * 255f), 0, 255);
            }
        }
        return rgb;
    }

    private static double ComputePsnr(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        Assert.Equal(a.Length, b.Length);
        double mse = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            mse += d * d;
        }
        mse /= a.Length;
        if (mse <= 1e-12) return 99.0;
        return 10.0 * Math.Log10((255.0 * 255.0) / mse);
    }

    private static string WriteMinimalWanGguf(int inChannels)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_wan_in{inChannels}_{Guid.NewGuid():N}.gguf");
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        bw.Write(0x46554747u); // 'GGUF'
        bw.Write(3u);          // Version 3
        bw.Write(1UL);         // 1 tensor
        bw.Write(0UL);         // 0 metadata KV

        // TensorInfo: "patch_embedding.weight", dims [2, 2, inChannels, 4] (4D <= MaxDimensionsCount, exact byte payload)
        byte[] nameBytes = Encoding.UTF8.GetBytes("patch_embedding.weight");
        const int hiddenRows = 4;
        bw.Write((ulong)nameBytes.Length);
        bw.Write(nameBytes);
        bw.Write(4u); // n_dims = 4
        bw.Write(2UL);
        bw.Write(2UL);
        bw.Write((ulong)inChannels);
        bw.Write((ulong)hiddenRows);
        bw.Write(0u);  // GgufType.F32
        bw.Write(0UL); // offset

        // Pad to 32-byte alignment
        long pad = (32 - (fs.Position % 32)) % 32;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);

        // Exact F32 tensor payload so GgufFile.ValidateTensorBoundsAndAlignment passes cleanly
        bw.Write(new byte[2 * 2 * inChannels * hiddenRows * sizeof(float)]);
        return path;
    }

    private sealed class MockPromptConditioningProvider : IPromptConditioningProvider
    {
        public int EmbeddingDim { get; }
        public int MaxSequenceLength { get; }
        public int CallCount { get; private set; }

        public MockPromptConditioningProvider(int embeddingDim = 4096, int maxSeqLen = 64)
        {
            EmbeddingDim = embeddingDim;
            MaxSequenceLength = maxSeqLen;
        }

        public (float[] SequenceEmbeddings, int SeqLen, float[]? PooledEmbedding) EncodePrompt(string prompt, int? maxTokens = null)
        {
            CallCount++;
            int seqLen = Math.Clamp(Math.Max(1, prompt.Length), 1, maxTokens ?? MaxSequenceLength);
            float[] embeds = new float[seqLen * EmbeddingDim];
            float seedVal = (prompt.GetHashCode(StringComparison.Ordinal) & 0xFF) / 255.0f;
            for (int t = 0; t < seqLen; t++)
            {
                embeds[t * EmbeddingDim] = 0.5f + seedVal;
                embeds[t * EmbeddingDim + 1] = (t + 1) * 0.01f;
            }
            return (embeds, seqLen, null);
        }

        public void Dispose() { }
    }

    // =========================================================================
    // 1. Wan3DVaeEncoder: Exact Shapes & Real-Weight 1-Frame + 5-Frame Roundtrip
    // =========================================================================

    [Theory]
    [InlineData(1, 64, 64, 16, 1, 8, 8)]
    [InlineData(5, 64, 64, 16, 2, 8, 8)]
    [InlineData(9, 128, 96, 16, 3, 16, 12)]
    [InlineData(17, 480, 832, 16, 5, 60, 104)]
    [InlineData(81, 480, 832, 16, 21, 60, 104)]
    public void Wan3DVaeEncoder_ComputeLatentShape_MatchesOfficialCausalMapping(
        int frames, int h, int w, int expC, int expT, int expH, int expW)
    {
        var (c, t, lh, lw) = Wan3DVaeEncoder.ComputeLatentShape(frames, h, w);
        Assert.Equal(expC, c);
        Assert.Equal(expT, t);
        Assert.Equal(expH, lh);
        Assert.Equal(expW, lw);
    }

    [LocalModelFact("wan_2.1_vae.safetensors")]
    public void Wan3DVaeEncoder_AndDecoder_RealWeights_1FrameAnd5FrameCausalRoundtrip_Exceeds24DbPsnr()
    {
        string vaePath = LocalModelFactAttribute.ResolveRequired("wan_2.1_vae.safetensors");

        const int width = 64;
        const int height = 64;
        const int expLatH = height / 8; // 8
        const int expLatW = width / 8;  // 8

        var frames5 = Enumerable.Range(0, 5)
            .Select(f => MakePhotographicFrame(width, height, phaseShift: f * 0.04f, hueShift: f * 0.12f))
            .ToList();

        using var encoder = Wan3DVaeEncoder.Open(vaePath);
        using var decoder = Wan3DVaeDecoder.Open(vaePath, enableGpu: true);

        // --- A. 1-Frame Encode -> Decode ---
        var sw1Enc = Stopwatch.StartNew();
        float[] latents1 = encoder.EncodeVideo([frames5[0]], width, height, out int tLat1, out int lh1, out int lw1);
        sw1Enc.Stop();

        Assert.Equal(1, tLat1);
        Assert.Equal(expLatH, lh1);
        Assert.Equal(expLatW, lw1);
        Assert.Equal(16 * 1 * expLatH * expLatW, latents1.Length);
        Assert.All(latents1, v => Assert.True(float.IsFinite(v)));

        // EncodeImage convenience API must match 1-frame EncodeVideo bit-for-bit
        float[] imgLatent = encoder.EncodeImage(frames5[0], width, height);
        Assert.Equal(latents1.Length, imgLatent.Length);
        for (int i = 0; i < latents1.Length; i++)
            Assert.True(MathF.Abs(latents1[i] - imgLatent[i]) < 1e-6f);

        var sw1Dec = Stopwatch.StartNew();
        List<byte[]> decoded1 = decoder.DecodeVideo(latents1, tLat1, targetFrames: 1, lh1, lw1);
        sw1Dec.Stop();

        Assert.Single(decoded1);
        double psnr1 = ComputePsnr(frames5[0], decoded1[0]);
        _output.WriteLine($"[Wan3DVae Real 1-Frame 64x64] Enc={sw1Enc.ElapsedMilliseconds}ms, Dec({decoder.ActiveBackend})={sw1Dec.ElapsedMilliseconds}ms, PSNR={psnr1:F2} dB");
        Assert.True(psnr1 > 24.0, $"Expected 1-frame Wan 3D VAE roundtrip PSNR > 24.0 dB, got {psnr1:F2} dB");

        // --- B. 5-Frame Causal Encode -> Decode ---
        var sw5Enc = Stopwatch.StartNew();
        float[] latents5 = encoder.EncodeVideo(frames5, width, height, out int tLat5, out int lh5, out int lw5);
        sw5Enc.Stop();

        Assert.Equal(2, tLat5);
        Assert.Equal(expLatH, lh5);
        Assert.Equal(expLatW, lw5);
        Assert.Equal(16 * 2 * expLatH * expLatW, latents5.Length);
        Assert.All(latents5, v => Assert.True(float.IsFinite(v)));

        // Strict causal isolation invariant: latent frame 0 of 5-frame clip MUST match 1-frame encode bit-for-bit
        int singleFrameLen = 16 * expLatH * expLatW;
        float maxCausalLeak = 0f;
        for (int i = 0; i < singleFrameLen; i++)
        {
            float d = MathF.Abs(latents5[i] - latents1[i]);
            if (d > maxCausalLeak) maxCausalLeak = d;
        }
        Assert.True(maxCausalLeak < 1e-5f, $"Causal leak detected into frame 0 latent: maxDiff={maxCausalLeak:E3}");

        var sw5Dec = Stopwatch.StartNew();
        List<byte[]> decoded5 = decoder.DecodeVideo(latents5, tLat5, targetFrames: 5, lh5, lw5);
        sw5Dec.Stop();

        Assert.Equal(5, decoded5.Count);
        double[] psnrs5 = new double[5];
        for (int f = 0; f < 5; f++)
        {
            psnrs5[f] = ComputePsnr(frames5[f], decoded5[f]);
            Assert.True(psnrs5[f] > 24.0, $"Expected 5-frame Wan 3D VAE frame {f} PSNR > 24.0 dB, got {psnrs5[f]:F2} dB");
        }
        _output.WriteLine(
            $"[Wan3DVae Real 5-Frame 64x64] Enc={sw5Enc.ElapsedMilliseconds}ms, Dec({decoder.ActiveBackend})={sw5Dec.ElapsedMilliseconds}ms, " +
            $"CausalLeak={maxCausalLeak:E2}, Per-Frame PSNR=[{string.Join(", ", psnrs5.Select(p => $"{p:F2}"))}] dB (Min={psnrs5.Min():F2} dB)");
    }

    // =========================================================================
    // 2. Wan3DVaeDecoder.Kernels: RMSNorm CPU/GPU Parity, SgemmNT Speedup & GC
    // =========================================================================

    [Theory]
    [InlineData(96, 1024, false)]
    [InlineData(96, 1024, true)]
    [InlineData(384, 1024, false)]
    [InlineData(384, 1024, true)]
    public void Wan3DVaeDecoderKernels_RmsNormSilu_ExactCpuVsGpuParity_IncludingNearZero(
        int channels, int spatial, bool applySilu)
    {
        var rng = new Random(1337 + channels + (applySilu ? 1 : 0));
        float[] src = new float[channels * spatial];
        float[] gamma = new float[channels];
        float[] cpuOut = new float[channels * spatial];
        float[] refOut = new float[channels * spatial];

        for (int c = 0; c < channels; c++)
            gamma[c] = (float)(rng.NextDouble() * 1.6 + 0.2);

        for (int s = 0; s < spatial; s++)
        {
            // Include exact-zero and near-zero columns where old 1e-12/C bug diverged by up to sqrt(C) = 19.6x!
            float mag = s == 0 ? 0.0f : (s == 1 ? 1e-7f : (s == 2 ? 1e-6f : 1.5f));
            for (int c = 0; c < channels; c++)
            {
                src[c * spatial + s] = mag * (float)(rng.NextDouble() * 2.0 - 1.0);
            }
        }

        // Exact analytical GPU formula oracle: invRms = 1 / sqrt(sumSq / C + 1e-12f)
        for (int s = 0; s < spatial; s++)
        {
            double sumSq = 0.0;
            for (int c = 0; c < channels; c++)
            {
                double v = src[c * spatial + s];
                sumSq += v * v;
            }
            float invRms = 1.0f / MathF.Sqrt((float)(sumSq / channels) + 1e-12f);
            for (int c = 0; c < channels; c++)
            {
                float norm = src[c * spatial + s] * invRms * gamma[c];
                if (applySilu) norm /= (1.0f + MathF.Exp(-norm));
                refOut[c * spatial + s] = norm;
            }
        }

        fixed (float* pSrc = src, pDst = cpuOut, pG = gamma)
        {
            Wan3DVaeDecoder.WanRMSNorm(pSrc, pDst, pG, channels, spatial, applySilu);
        }

        float maxRefDiff = 0f;
        for (int i = 0; i < cpuOut.Length; i++)
        {
            float d = MathF.Abs(cpuOut[i] - refOut[i]);
            if (d > maxRefDiff) maxRefDiff = d;
        }
        Assert.True(maxRefDiff < 1e-5f, $"CPU WanRMSNorm (C={channels}, silu={applySilu}) vs analytical oracle maxDiff={maxRefDiff:E3}");

        // Live hardware GPU kernel parity check (CUDA / HIP)
        using MediaGpuRuntime? gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Auto);
        if (gpu != null)
        {
            gpu.MakeCurrent();
            IntPtr fn = gpu.GetFunction("wan_rmsnorm_silu");
            nuint dataBytes = (nuint)((long)src.Length * sizeof(float));
            nuint gammaBytes = (nuint)((long)gamma.Length * sizeof(float));
            IntPtr dSrc = gpu.AllocateDevice(dataBytes);
            IntPtr dDst = gpu.AllocateDevice(dataBytes);
            IntPtr dG = gpu.AllocateDevice(gammaBytes);
            float[] gpuOut = new float[cpuOut.Length];

            try
            {
                fixed (float* pSrc = src, pG = gamma, pGpuOut = gpuOut)
                {
                    gpu.CopyToDevice(dSrc, (IntPtr)pSrc, dataBytes);
                    gpu.CopyToDevice(dG, (IntPtr)pG, gammaBytes);

                    uint gridX = (uint)((spatial + 255) / 256);
                    int siluFlag = applySilu ? 1 : 0;
                    void** pArgs = stackalloc void*[6];
                    pArgs[0] = &dSrc;
                    pArgs[1] = &dDst;
                    pArgs[2] = &dG;
                    pArgs[3] = &channels;
                    pArgs[4] = &spatial;
                    pArgs[5] = &siluFlag;

                    gpu.LaunchKernel(fn, gridX, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "wan_rmsnorm_silu");
                    gpu.Synchronize();
                    gpu.CopyToHost((IntPtr)pGpuOut, dDst, dataBytes);
                }

                float maxGpuDiff = 0f;
                for (int i = 0; i < cpuOut.Length; i++)
                {
                    float d = MathF.Abs(cpuOut[i] - gpuOut[i]);
                    if (d > maxGpuDiff) maxGpuDiff = d;
                }

                _output.WriteLine(
                    $"[WanRMSNorm C={channels} S={spatial} SiLU={applySilu}] CPU vs Oracle={maxRefDiff:E2}, CPU vs Live {gpu.ActiveBackend} ({gpu.DeviceName})={maxGpuDiff:E2}");
                Assert.True(maxGpuDiff < 1e-4f,
                    $"CPU vs GPU ({gpu.ActiveBackend}) WanRMSNorm maxDiff={maxGpuDiff:E3} >= 1e-4");
            }
            finally
            {
                gpu.FreeDevice(dSrc);
                gpu.FreeDevice(dDst);
                gpu.FreeDevice(dG);
            }
        }
    }

    [Fact]
    public void Wan3DVaeDecoderKernels_Conv2d1x1_SgemmNt_ParitySpeedupAndGcReduction()
    {
        const int inC = 384;
        const int outC = 1152;
        const int spatial = 1024;

        var rng = new Random(2026);
        float[] src = new float[inC * spatial];
        float[] weight = new float[outC * inC];
        float[] bias = new float[outC];
        float[] dstSgemm = new float[outC * spatial];
        float[] dstDirect = new float[outC * spatial];

        for (int i = 0; i < src.Length; i++) src[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < weight.Length; i++) weight[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 0.5 - 0.25);

        fixed (float* pSrc = src, pW = weight, pB = bias, pSgemm = dstSgemm, pDirect = dstDirect)
        {
            // Warmup both paths + pool
            Wan3DVaeDecoder.Conv2D_1x1(pSrc, pSgemm, pW, pB, inC, outC, spatial);
            Wan3DVaeDecoder.Conv2D_1x1_Direct(pSrc, pDirect, pW, pB, inC, outC, spatial);

            // 1. Numerical parity
            double diffSq = 0.0, refSq = 0.0;
            float maxDiff = 0f;
            for (int i = 0; i < dstSgemm.Length; i++)
            {
                float d = MathF.Abs(dstSgemm[i] - dstDirect[i]);
                if (d > maxDiff) maxDiff = d;
                diffSq += (double)d * d;
                refSq += (double)dstDirect[i] * dstDirect[i];
            }
            double relL2 = Math.Sqrt(diffSq / Math.Max(refSq, 1e-12));
            Assert.True(relL2 < 1e-4, $"Conv2D_1x1 SgemmNT vs Direct relL2={relL2:E3}, maxDiff={maxDiff:E3}");

            // 2. Speedup benchmark (5 interleaved paired trials taking per-mode min ticks):
            //    (a) Conv2D_1x1 (8x32 AVX-512 / 4x16 AVX2 register-blocked) vs Conv2D_1x1_Direct
            const int trials = 5;
            long minDirectTicks = long.MaxValue;
            long minOptTicks = long.MaxValue;
            for (int t = 0; t < trials; t++)
            {
                if ((t & 1) == 0)
                {
                    long ts0 = Stopwatch.GetTimestamp();
                    Wan3DVaeDecoder.Conv2D_1x1_Direct(pSrc, pDirect, pW, pB, inC, outC, spatial);
                    long ts1 = Stopwatch.GetTimestamp();
                    Wan3DVaeDecoder.Conv2D_1x1(pSrc, pSgemm, pW, pB, inC, outC, spatial);
                    long ts2 = Stopwatch.GetTimestamp();

                    minDirectTicks = Math.Min(minDirectTicks, ts1 - ts0);
                    minOptTicks = Math.Min(minOptTicks, ts2 - ts1);
                }
                else
                {
                    long ts0 = Stopwatch.GetTimestamp();
                    Wan3DVaeDecoder.Conv2D_1x1(pSrc, pSgemm, pW, pB, inC, outC, spatial);
                    long ts1 = Stopwatch.GetTimestamp();
                    Wan3DVaeDecoder.Conv2D_1x1_Direct(pSrc, pDirect, pW, pB, inC, outC, spatial);
                    long ts2 = Stopwatch.GetTimestamp();

                    minOptTicks = Math.Min(minOptTicks, ts1 - ts0);
                    minDirectTicks = Math.Min(minDirectTicks, ts2 - ts1);
                }
            }

            // Also verify Conv2D_1x1_Sgemm exact parity
            float[] dstSgemmExplicit = new float[outC * spatial];
            fixed (float* pSgemmExp = dstSgemmExplicit)
            {
                Wan3DVaeDecoder.Conv2D_1x1_Sgemm(pSrc, pSgemmExp, pW, pB, inC, outC, spatial);
            }
            double sgemmDiffSq = 0.0;
            for (int i = 0; i < dstSgemmExplicit.Length; i++)
            {
                double d = dstSgemmExplicit[i] - dstDirect[i];
                sgemmDiffSq += d * d;
            }
            double sgemmRelL2 = Math.Sqrt(sgemmDiffSq / Math.Max(refSq, 1e-12));
            Assert.True(sgemmRelL2 < 1e-4, $"Conv2D_1x1_Sgemm vs Direct relL2={sgemmRelL2:E3}");

            double minDirectMs = (double)minDirectTicks * 1000.0 / Stopwatch.Frequency;
            double minOptMs = (double)minOptTicks * 1000.0 / Stopwatch.Frequency;
            double speedup1x1 = (double)minDirectTicks / Math.Max(minOptTicks, 1);
            _output.WriteLine(
                $"[Wan Conv2D_1x1 {inC}->{outC} @ {spatial}] Direct={minDirectMs:F2}ms, " +
                $"Optimized={minOptMs:F2}ms, Speedup={speedup1x1:F2}x, RelL2={relL2:E2}, SgemmRelL2={sgemmRelL2:E2}");
            Assert.True(speedup1x1 > 1.2, $"Expected optimized Conv2D_1x1 speedup > 1.2x over direct SIMD loop, got {speedup1x1:F2}x");

            //    (b) Conv3D_Causal (im2col + QuantKernels.SgemmNT) vs Conv3D_Causal_Direct (row-wise AccumulateConv3x3Row)
            const int c3In = 192, c3Out = 192, c3H = 16, c3W = 16;
            float[] t0 = new float[c3In * c3H * c3W];
            float[] t1 = new float[c3In * c3H * c3W];
            float[] t2 = new float[c3In * c3H * c3W];
            float[] w3 = new float[c3Out * c3In * 27];
            float[] b3 = new float[c3Out];
            float[] out3Sgemm = new float[c3Out * c3H * c3W];
            float[] out3Direct = new float[c3Out * c3H * c3W];
            for (int i = 0; i < t0.Length; i++) { t0[i] = (float)(rng.NextDouble() * 2.0 - 1.0); t1[i] = t0[i] * 0.5f; t2[i] = -t0[i] * 0.7f; }
            for (int i = 0; i < w3.Length; i++) w3[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
            for (int i = 0; i < b3.Length; i++) b3[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

            fixed (float* pT0 = t0, pT1 = t1, pT2 = t2, pW3 = w3, pB3 = b3, pO3S = out3Sgemm, pO3D = out3Direct)
            {
                Wan3DVaeDecoder.Conv3D_Causal(pT0, pT1, pT2, pO3S, pW3, pB3, c3In, c3Out, c3H, c3W);
                Wan3DVaeDecoder.Conv3D_Causal_Direct(pT0, pT1, pT2, pO3D, pW3, pB3, c3In, c3Out, c3H, c3W);

                double d3Sq = 0.0, r3Sq = 0.0;
                for (int i = 0; i < out3Sgemm.Length; i++)
                {
                    double d = out3Sgemm[i] - out3Direct[i];
                    d3Sq += d * d;
                    r3Sq += (double)out3Direct[i] * out3Direct[i];
                }
                double rel3 = Math.Sqrt(d3Sq / Math.Max(r3Sq, 1e-12));
                Assert.True(rel3 < 1e-4, $"Conv3D_Causal SgemmNT vs Direct relL2={rel3:E3}");

                long minDirect3Ticks = long.MaxValue;
                long minSgemm3Ticks = long.MaxValue;
                for (int t = 0; t < trials; t++)
                {
                    if ((t & 1) == 0)
                    {
                        long ts0 = Stopwatch.GetTimestamp();
                        Wan3DVaeDecoder.Conv3D_Causal_Direct(pT0, pT1, pT2, pO3D, pW3, pB3, c3In, c3Out, c3H, c3W);
                        long ts1 = Stopwatch.GetTimestamp();
                        Wan3DVaeDecoder.Conv3D_Causal(pT0, pT1, pT2, pO3S, pW3, pB3, c3In, c3Out, c3H, c3W);
                        long ts2 = Stopwatch.GetTimestamp();

                        minDirect3Ticks = Math.Min(minDirect3Ticks, ts1 - ts0);
                        minSgemm3Ticks = Math.Min(minSgemm3Ticks, ts2 - ts1);
                    }
                    else
                    {
                        long ts0 = Stopwatch.GetTimestamp();
                        Wan3DVaeDecoder.Conv3D_Causal(pT0, pT1, pT2, pO3S, pW3, pB3, c3In, c3Out, c3H, c3W);
                        long ts1 = Stopwatch.GetTimestamp();
                        Wan3DVaeDecoder.Conv3D_Causal_Direct(pT0, pT1, pT2, pO3D, pW3, pB3, c3In, c3Out, c3H, c3W);
                        long ts2 = Stopwatch.GetTimestamp();

                        minSgemm3Ticks = Math.Min(minSgemm3Ticks, ts1 - ts0);
                        minDirect3Ticks = Math.Min(minDirect3Ticks, ts2 - ts1);
                    }
                }

                double minDirect3Ms = (double)minDirect3Ticks * 1000.0 / Stopwatch.Frequency;
                double minSgemm3Ms = (double)minSgemm3Ticks * 1000.0 / Stopwatch.Frequency;
                double speedup3d = (double)minDirect3Ticks / Math.Max(minSgemm3Ticks, 1);
                _output.WriteLine(
                    $"[Wan Conv3D_Causal {c3In}->{c3Out} @ {c3H}x{c3W}] Direct={minDirect3Ms:F2}ms, " +
                    $"SgemmNT={minSgemm3Ms:F2}ms, Speedup={speedup3d:F2}x, RelL2={rel3:E2}");
                Assert.True(speedup3d > 1.2, $"Expected Conv3D_Causal SgemmNT speedup > 1.2x over direct loop, got {speedup3d:F2}x");
            }

            // 3. Steady-state GC allocation reduction check (pooled Resample2DInto + Conv2D_1x1 vs unpooled baseline)
            const int rInC = 192, rOutC = 96, rInH = 32, rInW = 32;
            float[] rSrc = new float[rInC * rInH * rInW];
            float[] rDst = new float[rOutC * (rInH * 2) * (rInW * 2)];
            float[] rW = new float[rOutC * rInC * 9];
            float[] rB = new float[rOutC];

            fixed (float* pRSrc = rSrc, pRDst = rDst, pRW = rW, pRB = rB)
            {
                // Warm pool
                Wan3DVaeDecoder.Resample2DInto(pRSrc, pRDst, pRW, pRB, rInC, rOutC, rInH, rInW);

                long allocBefore = GC.GetAllocatedBytesForCurrentThread();
                for (int it = 0; it < 3; it++)
                {
                    Wan3DVaeDecoder.Conv2D_1x1(pSrc, pSgemm, pW, pB, inC, outC, spatial);
                    Wan3DVaeDecoder.Resample2DInto(pRSrc, pRDst, pRW, pRB, rInC, rOutC, rInH, rInW);
                }
                long allocDelta = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

                // Unpooled transient upsampled alone was 3 * (192 * 64 * 64 * 4) = 9.44 MiB (plus im2col/srcT)
                long unpooledTransientBytes = 3L * rInC * (rInH * 2) * (rInW * 2) * sizeof(float);
                double reductionPct = (1.0 - (double)allocDelta / unpooledTransientBytes) * 100.0;
                _output.WriteLine(
                    $"[Wan Kernels Pooled GC] 3x(Conv1x1 + Resample2D): {allocDelta} B vs unpooled transient {unpooledTransientBytes:N0} B ({reductionPct:F2}% reduction)");
                Assert.True(allocDelta < unpooledTransientBytes / 10,
                    $"Expected >90% transient GC reduction via WanScratchPool, got {allocDelta} B vs {unpooledTransientBytes} B");
            }
        }
    }

    // =========================================================================
    // 3. VideoGenerationPipeline: Lazy Ctor (No 64 MB Spike), RIFLEx, I2V/FLF2V
    // =========================================================================

    [Fact]
    public void VideoGenerationPipeline_Constructor_LazyAllocatesSpatioTemporalDiT_No64MbSpike()
    {
        // Warm up JIT for constructor
        using (var warm = new VideoGenerationPipeline(modelPath: "", t5Path: "", vaePath: ""))
        {
            Assert.False(warm.IsProceduralDiTInitialized);
        }

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        using var pipeline = new VideoGenerationPipeline(modelPath: "", t5Path: "", vaePath: "");
        long allocAfterCtor = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        _output.WriteLine($"[VideoGenerationPipeline Lazy Ctor] Managed alloc = {allocAfterCtor:N0} B (IsProceduralDiTInitialized={pipeline.IsProceduralDiTInitialized})");
        Assert.False(pipeline.IsProceduralDiTInitialized);
        Assert.True(allocAfterCtor < 4 * 1024 * 1024,
            $"Expected lazy VideoGenerationPipeline ctor < 4 MiB (no eager 64 MiB SpatioTemporalDiT), got {allocAfterCtor:N0} B");

        // Accessing experimental DiT property lazily initializes it on demand
#pragma warning disable GLACIER_EXP001
        using var smallLazy = new VideoGenerationPipeline(modelPath: "", t5Path: "", vaePath: "", numLayers: 1, hiddenDim: 64, numHeads: 2);
        Assert.False(smallLazy.IsProceduralDiTInitialized);
        var dit = smallLazy.DiT;
        Assert.NotNull(dit);
        Assert.True(smallLazy.IsProceduralDiTInitialized);
#pragma warning restore GLACIER_EXP001
    }

    [Fact]
    public void VideoGenerationPipeline_RiflexExtrapolation_ActivatesBeyondTrainedLength()
    {
        var shortRope = VideoGenerationPipeline.CreateTemporalRoPE(temporalLatentFrames: 16);
        Assert.False(shortRope.RiflexEnabled);

        var longRope = VideoGenerationPipeline.CreateTemporalRoPE(temporalLatentFrames: 42);
        Assert.True(longRope.RiflexEnabled);
        Assert.Equal(21, longRope.TrainedTemporalLength);
        Assert.Equal(42, longRope.TargetTemporalLength);
        Assert.True(longRope.IntrinsicFrequencyIndex >= 0);

        float intrinsicFreq = longRope.TemporalFrequencies[longRope.IntrinsicFrequencyIndex];
        float maxPhase = 42 * intrinsicFreq;
        Assert.True(maxPhase < 2.0f * MathF.PI, $"Expected RIFLEx intrinsic phase < 2*pi across 42 latent frames, got {maxPhase:F3}");
    }

    [Fact]
    public void VideoGenerationPipeline_Detects36ChI2vGguf_AndRoutesPromptConditioningProvider()
    {
        string path16 = WriteMinimalWanGguf(16);
        string path36 = WriteMinimalWanGguf(36);
        try
        {
            Assert.Equal(16, VideoGenerationPipeline.DetectModelInputChannels(path16));
            Assert.Equal(36, VideoGenerationPipeline.DetectModelInputChannels(path36));
        }
        finally
        {
            if (File.Exists(path16)) File.Delete(path16);
            if (File.Exists(path36)) File.Delete(path36);
        }

        // Verify IPromptConditioningProvider routing without requiring T5-XXL
        using var provider = new MockPromptConditioningProvider(embeddingDim: 4096, maxSeqLen: 64);
        using var pipeline = new VideoGenerationPipeline(
            modelPath: "", t5Path: "", vaePath: "", conditioningProvider: provider);

        Assert.Same(provider, pipeline.ConditioningProvider);
        var (ctx, validCount) = pipeline.EncodePromptContext("aerial drone shot over icy fjord", targetSeqLen: 64);
        Assert.Equal(1, provider.CallCount);
        Assert.Equal(64 * 4096, ctx.Length);
        Assert.True(validCount > 0 && validCount <= 64);
        Assert.NotEqual(0f, ctx[0]);

        // Verify 36-channel Wan I2V/FLF2V tensor assembly [16 noisy | 4 mask | 16 cond]
        const int tLat = 3, lH = 4, lW = 4;
        int spatial = lH * lW;
        float[] noisy = Enumerable.Range(0, tLat * 16 * spatial).Select(i => 0.1f * (i % 7)).ToArray();
        float[] cond = Enumerable.Range(0, tLat * 16 * spatial).Select(i => 1.0f + 0.05f * (i % 5)).ToArray();
        bool[] flfMask = [true, false, true]; // FLF2V: frame 0 and frame 2 anchored, frame 1 generated
        float[] packed36 = new float[tLat * 36 * spatial];

        VideoGenerationPipeline.BuildWanI2v36ChannelInput(noisy, cond, flfMask, tLat, lH, lW, packed36);

        for (int f = 0; f < tLat; f++)
        {
            int off36 = f * 36 * spatial;
            int off16 = f * 16 * spatial;
            bool anchored = flfMask[f];

            // Channels 0..15 == noisy
            for (int i = 0; i < 16 * spatial; i++)
                Assert.Equal(noisy[off16 + i], packed36[off36 + i]);
            // Channels 16..19 == binary mask
            float expectedMask = anchored ? 1.0f : 0.0f;
            for (int i = 0; i < 4 * spatial; i++)
                Assert.Equal(expectedMask, packed36[off36 + 16 * spatial + i]);
            // Channels 20..35 == cond on anchored frames, 0 on unanchored frames
            for (int i = 0; i < 16 * spatial; i++)
                Assert.Equal(anchored ? cond[off16 + i] : 0.0f, packed36[off36 + 20 * spatial + i]);
        }
    }

    [LocalModelFact("wan_2.1_vae.safetensors")]
    public void VideoGenerationPipeline_RealVaeEncoder_I2vAndFlf2vSDEditTrajectory_PreservesAnchoredBoundaries()
    {
        string vaePath = LocalModelFactAttribute.ResolveRequired("wan_2.1_vae.safetensors");

        const int width = 64, height = 64, lH = 8, lW = 8;
        const int tLat = 3; // 9 video frames (frame 0 = start, frame 8 = end)
        int frameLatSize = 16 * lH * lW;
        int totalLatSize = tLat * frameLatSize;

        byte[] firstRgb = MakePhotographicFrame(width, height, phaseShift: 0.0f, hueShift: 0.0f);
        byte[] lastRgb = MakePhotographicFrame(width, height, phaseShift: 0.45f, hueShift: 1.8f);

        using var encoder = Wan3DVaeEncoder.Open(vaePath);
        using var decoder = Wan3DVaeDecoder.Open(vaePath, enableGpu: true);

        // 1. Real Wan3DVaeEncoder FLF2V latent conditioning
        var (cleanLatents, anchorMask) = VideoGenerationPipeline.PrepareI2vOrFlf2vConditioningLatents(
            encoder, firstRgb, width, height, lastRgb, width, height, width, height, tLat);

        Assert.Equal([true, false, true], anchorMask);
        Assert.Equal(totalLatSize, cleanLatents.Length);

        // 2. Run Flow-Matching SDEdit FLF2V with UniPC-2M + CFG-Zero* + DiTStepForecaster (dual stream)
        var rng = new Random(77);
        float[] noise = Enumerable.Range(0, totalLatSize).Select(_ => (float)(rng.NextDouble() * 2.0 - 1.0)).ToArray();
        var scheduler = new FlowMatchingScheduler(numSteps: 8, timeShift: 3.0f);
        ReadOnlySpan<float> subT = scheduler.SliceForStrength(0.65f);

        float[] latents = new float[totalLatSize];
        FlowMatchingScheduler.AddFlowNoise(cleanLatents, noise, subT[0], latents);

        float[] condTxt = new float[16 * 4096];
        float[] uncondTxt = new float[16 * 4096];
        var opts = new VideoGenerationOptions
        {
            Solver = FlowSolverKind.UniPc2M,
            GuidanceMode = FlowGuidanceMode.CfgZeroStar,
            CfgZeroStar = new CfgZeroStarOptions(ZeroInitSteps: 1),
            Forecaster = new DiTStepForecasterOptions
            {
                Mode = DiTForecastMode.TaylorSeer,
                Preset = DiTForecastPreset.Wan21T2v1_3B,
                StreamCount = 2
            },
            AnchorConditionedFrames = true
        };

        int predictorCalls = 0;
        var observedStreams = new HashSet<int>();
        bool sawForecaster = false;

        VideoGenerationPipeline.RunFlowMatchingTrajectory(
            latents: latents,
            temporalLatentFrames: tLat,
            latentH: lH,
            latentW: lW,
            timesteps: subT,
            condTxt: condTxt,
            uncondTxt: uncondTxt,
            textSeqLen: 16,
            guidanceScale: 5.0f,
            options: opts,
            predictor: (state, tf, lh, lw, t, txt, txtLen, velOut, fc, streamIdx) =>
            {
                predictorCalls++;
                observedStreams.Add(streamIdx);
                if (fc != null) sawForecaster = true;

                // Ground-truth rectified-flow velocity field with slight cond/uncond offset
                float bias = streamIdx == 0 ? 0.0f : 0.05f;
                for (int i = 0; i < velOut.Length; i++)
                {
                    velOut[i] = (noise[i] - cleanLatents[i]) + bias;
                }
            },
            anchorCleanLatents: cleanLatents,
            anchorNoise: noise,
            anchoredLatentFrames: anchorMask);

        // CFG-Zero* zero-init skipped step 0 (so (steps - 1) * 2 calls), and dual-stream forecaster was wired
        int expectedCalls = (subT.Length - 2) * 2;
        Assert.Equal(expectedCalls, predictorCalls);
        Assert.Contains(0, observedStreams);
        Assert.Contains(1, observedStreams);
        Assert.True(sawForecaster);

        // Verify exact boundary anchoring on frame 0 and frame tLat-1
        float maxStartDiff = 0f, maxEndDiff = 0f;
        for (int i = 0; i < frameLatSize; i++)
        {
            maxStartDiff = MathF.Max(maxStartDiff, MathF.Abs(latents[i] - cleanLatents[i]));
            maxEndDiff = MathF.Max(maxEndDiff, MathF.Abs(latents[(tLat - 1) * frameLatSize + i] - cleanLatents[(tLat - 1) * frameLatSize + i]));
        }
        Assert.True(maxStartDiff < 1e-5f, $"FLF2V frame 0 anchor drift: {maxStartDiff:E3}");
        Assert.True(maxEndDiff < 1e-5f, $"FLF2V last frame anchor drift: {maxEndDiff:E3}");

        // 3. Also verify DPM++2M + APG path completes cleanly with finite latents
        float[] latentsApg = new float[totalLatSize];
        FlowMatchingScheduler.AddFlowNoise(cleanLatents, noise, subT[0], latentsApg);
        var apgOpts = new VideoGenerationOptions
        {
            Solver = FlowSolverKind.DpmSolverPlusPlus2M,
            GuidanceMode = FlowGuidanceMode.AdaptiveProjectedGuidance,
            Apg = ApgOptions.Default,
            AnchorConditionedFrames = true
        };
        VideoGenerationPipeline.RunFlowMatchingTrajectory(
            latentsApg, tLat, lH, lW, subT, condTxt, uncondTxt, 16, 4.0f, apgOpts,
            (state, tf, lh, lw, t, txt, txtLen, velOut, fc, streamIdx) =>
            {
                float s = streamIdx == 0 ? 1.0f : 0.85f;
                for (int i = 0; i < velOut.Length; i++) velOut[i] = (noise[i] - cleanLatents[i]) * s;
            },
            cleanLatents, noise, anchorMask);
        Assert.All(latentsApg, v => Assert.True(float.IsFinite(v)));

        // 4. Decode FLF2V latents through real Wan3DVaeDecoder and check start/end frame fidelity
        List<byte[]> decodedFlf = decoder.DecodeVideo(latents, tLat, targetFrames: 9, lH, lW);
        Assert.Equal(9, decodedFlf.Count);
        double psnrStart = ComputePsnr(firstRgb, decodedFlf[0]);
        double psnrEnd = ComputePsnr(lastRgb, decodedFlf[^1]);
        _output.WriteLine(
            $"[Wan FLF2V Real VAE] StartPSNR={psnrStart:F2} dB, EndPSNR={psnrEnd:F2} dB, " +
            $"CFG-Zero* Calls={predictorCalls}/{2 * (subT.Length - 1)}, ForecasterWired={sawForecaster}");
        Assert.True(psnrStart > 24.0, $"Expected FLF2V anchored start frame PSNR > 24 dB, got {psnrStart:F2} dB");
        Assert.True(psnrEnd > 24.0, $"Expected FLF2V anchored end frame PSNR > 24 dB, got {psnrEnd:F2} dB");
    }

    // =========================================================================
    // 4. VideoPipeline: Temporal DivPrune & ToMe Token Compression
    // =========================================================================

#pragma warning disable GLACIER_EXP001
    [Fact]
    public void VideoPipeline_TemporalTokenCompression_DivPruneAndToMe_CompressAndPreserveInvariants()
    {
        using var pipeline = new VideoPipeline(numLayers: 2, visionDim: 128, llmDim: 64, patchSize: 14);

        const int w = 64, h = 64;
        var frames = Enumerable.Range(0, 6)
            .Select(f => MakePhotographicFrame(w, h, phaseShift: f * 0.15f, hueShift: f * 0.4f))
            .ToList();

        // 1. End-to-end DivPrune compression on multi-frame clip (4 keyframes * 256 = 1024 -> 256 tokens)
        var divResult = pipeline.ProcessVideoCompressed(
            frames, w, h, targetKeyframes: 4, channels: 3,
            compressionMode: TemporalTokenCompressionMode.DivPrune, keepRatio: 0.25f);

        Assert.Equal(1024, divResult.OriginalTokenCount);
        Assert.Equal(256, divResult.CompressedTokenCount);
        Assert.Equal(64, divResult.EmbeddingDim);
        Assert.Equal(256 * 64, divResult.Embeddings.Length);
        Assert.NotNull(divResult.SelectedTokenIndices);
        Assert.Equal(256, divResult.SelectedTokenIndices!.Length);
        Assert.InRange(divResult.RetentionRatio, 0.249f, 0.251f);
        Assert.All(divResult.Embeddings, v => Assert.True(float.IsFinite(v)));

        // Selected temporal-spatial indices must be strictly ascending & unique for 3D-RoPE order preservation
        for (int i = 1; i < divResult.SelectedTokenIndices.Length; i++)
        {
            Assert.True(divResult.SelectedTokenIndices[i] > divResult.SelectedTokenIndices[i - 1],
                "DivPrune selected indices must be strictly sorted in ascending temporal-spatial order.");
        }

        // 2. Iterative ToMe compression (1024 -> 256) conserving total token mass & weighted centroid
        var (rawCount, rawEmb, meta) = pipeline.ProcessVideo(frames, w, h, targetKeyframes: 4, channels: 3);
        Assert.All(rawEmb, v => Assert.True(float.IsFinite(v)));
        var tomeResult = VideoPipeline.CompressTemporalTokens(
            rawEmb, rawCount, 64, meta, TemporalTokenCompressionMode.ToMe, keepRatio: 0.25f);

        Assert.Equal(256, tomeResult.CompressedTokenCount);
        Assert.NotNull(tomeResult.TokenMasses);
        float totalMass = tomeResult.TokenMasses!.Sum();
        Assert.InRange(totalMass, rawCount - 1e-3f, rawCount + 1e-3f);

        // Verify mass-weighted centroid matches uncompressed mean
        for (int d = 0; d < 64; d++)
        {
            double origSum = 0.0;
            for (int t = 0; t < rawCount; t++) origSum += rawEmb[t * 64 + d];
            double mergedSum = 0.0;
            for (int t = 0; t < tomeResult.CompressedTokenCount; t++)
                mergedSum += tomeResult.TokenMasses![t] * tomeResult.Embeddings[t * 64 + d];
            Assert.True(Math.Abs(origSum - mergedSum) < 1e-2,
                $"ToMe centroid conservation violated at dim {d}: orig={origSum:F4}, merged={mergedSum:F4}");
        }

        // 3. Synthetic 10-temporal-cluster DivPrune recall check (1000 temporal tokens -> 10 tokens => 10/10 recall)
        const int numClusters = 10, perCluster = 100, dim = 32;
        float[] synthTokens = new float[numClusters * perCluster * dim];
        var rng = new Random(99);
        for (int c = 0; c < numClusters; c++)
        {
            for (int m = 0; m < perCluster; m++)
            {
                int off = (c * perCluster + m) * dim;
                synthTokens[off + c * 3] = 1.0f;
                for (int d = 0; d < dim; d++)
                    synthTokens[off + d] += (float)(rng.NextDouble() * 0.02 - 0.01);
            }
        }
        var clusterRes = VideoPipeline.CompressTemporalTokens(
            synthTokens, numClusters * perCluster, dim, meta,
            TemporalTokenCompressionMode.DivPrune, maxOutputTokens: numClusters);

        var recalledClusters = clusterRes.SelectedTokenIndices!.Select(idx => idx / perCluster).Distinct().Count();
        Assert.Equal(numClusters, recalledClusters);
        _output.WriteLine(
            $"[VideoPipeline Temporal Compression] DivPrune {divResult.OriginalTokenCount}->{divResult.CompressedTokenCount} " +
            $"(10-cluster recall={recalledClusters}/{numClusters}), ToMe mass={totalMass:F1}");
    }
#pragma warning restore GLACIER_EXP001
}
