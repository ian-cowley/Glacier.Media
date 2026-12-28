namespace Glacier.Media.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using Glacier.Inference.Gpu;
using Glacier.Inference.Gguf;
using Glacier.Media.Image.Flux;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public sealed unsafe class FluxSvdQuantTests
{
    private readonly ITestOutputHelper _output;

    public FluxSvdQuantTests(ITestOutputHelper output) => _output = output;

    private static float[] MakeWeights(int mRows, int kCols, int seed, bool withLowRankSpikes = true)
    {
        var rng = new Random(seed);
        var w = new float[(long)mRows * kCols];
        float invSqrtK = 1.0f / MathF.Sqrt(kCols);
        for (long i = 0; i < w.Length; i++)
            w[i] = ((float)rng.NextDouble() * 2f - 1f) * invSqrtK;

        if (withLowRankSpikes)
        {
            const int rSpike = 8;
            var u = new float[mRows * rSpike];
            var v = new float[rSpike * kCols];
            for (int i = 0; i < u.Length; i++) u[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int m = 0; m < mRows; m++)
                for (int k = 0; k < kCols; k++)
                {
                    float s = 0f;
                    for (int r = 0; r < rSpike; r++) s += u[m * rSpike + r] * v[r * kCols + k];
                    w[(long)m * kCols + k] += s * 0.15f;
                }
        }
        return w;
    }

    private static float[] MakeArray(int len, int seed, float scale = 0.5f)
    {
        var rng = new Random(seed);
        var arr = new float[len];
        for (int i = 0; i < len; i++)
            arr[i] = ((float)rng.NextDouble() * 2f - 1f) * scale;
        return arr;
    }

    private static (double CosSim, double MaxAbsErr, bool HasNonFinite) Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        double dot = 0, na = 0, nb = 0, maxErr = 0;
        bool nonFinite = false;
        for (int i = 0; i < actual.Length; i++)
        {
            float a = actual[i], b = expected[i];
            if (!float.IsFinite(a) || !float.IsFinite(b)) nonFinite = true;
            double d = Math.Abs((double)a - b);
            if (d > maxErr) maxErr = d;
            dot += (double)a * b;
            na += (double)a * a;
            nb += (double)b * b;
        }
        double cos = (na > 0 && nb > 0) ? dot / Math.Sqrt(na * nb) : 0.0;
        return (cos, maxErr, nonFinite);
    }

    private static float[] ReferenceFp64(SvdQuantPackedMatrix mat, ReadOnlySpan<float> x, int batchSize, ReadOnlySpan<float> fallbackBias)
    {
        // Exact FP64 reference matching W4A4 quantized activation inputs:
        // X rounded to FP16 -> per-group signed s4 (scale rounded to FP16), H = (X_f16 @ L2^T) rounded to FP16.
        int m = mat.M, k = mat.K, gSize = mat.GroupSize;
        int kU32 = k >> 3;
        int nGroups = k / gSize;
        int uPerG = gSize >> 3;
        var y = new float[batchSize * m];
        var xF32 = new float[k];
        var xQ = new int[k];
        var xSc = new double[nGroups];
        var hVec = new double[32];

        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < k; c++)
                xF32[c] = (float)(Half)x[b * k + c];

            if (mat.HasLora)
            {
                for (int r = 0; r < 32; r++)
                {
                    double hs = 0.0;
                    for (int c = 0; c < k; c++)
                        hs += (double)xF32[c] * (double)BitConverter.UInt16BitsToHalf(mat.L2Fp16![r * k + c]);
                    hVec[r] = (double)(Half)(float)hs;
                }
            }

            for (int g = 0; g < nGroups; g++)
            {
                float amax = 0f;
                for (int i = 0; i < gSize; i++)
                    amax = MathF.Max(amax, MathF.Abs(xF32[g * gSize + i]));
                double sc = (double)(Half)(amax / 7.0f);
                float inv = amax > 1e-8f ? 7.0f / amax : 0f;
                xSc[g] = sc;
                for (int i = 0; i < gSize; i++)
                    xQ[g * gSize + i] = Math.Clamp((int)MathF.Round(xF32[g * gSize + i] * inv), -7, 7);
            }

            for (int r = 0; r < m; r++)
            {
                double acc = mat.Bias != null ? mat.Bias[r] : (fallbackBias.Length > 0 ? fallbackBias[r] : 0.0);
                for (int g = 0; g < nGroups; g++)
                {
                    double sw = (double)BitConverter.UInt16BitsToHalf(mat.WScFp16[r * nGroups + g]);
                    int isum = 0;
                    for (int u = 0; u < uPerG; u++)
                    {
                        uint packed = mat.WS4[r * kU32 + g * uPerG + u];
                        int kBase = g * gSize + (u << 3);
                        for (int j = 0; j < 8; j++)
                        {
                            int wq = ((int)(packed << (28 - j * 4))) >> 28;
                            isum += xQ[kBase + j] * wq;
                        }
                    }
                    acc += isum * xSc[g] * sw;
                }
                if (mat.HasLora)
                {
                    for (int l = 0; l < 32; l++)
                        acc += hVec[l] * (double)BitConverter.UInt16BitsToHalf(mat.L1Fp16![r * 32 + l]);
                }
                y[b * m + r] = (float)acc;
            }
        }
        return y;
    }

    private static void WriteSingleLoraSafetensors(string path, string keyPrefix, float[] down, float[] up, int inDim, int outDim, int rank, float alpha)
    {
        byte[] EncodeF32(float[] data)
        {
            var raw = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, raw, 0, raw.Length);
            return raw;
        }

        var tensors = new List<(string Name, long[] Shape, byte[] Raw)>
        {
            (keyPrefix + ".lora_A.weight", new long[] { rank, inDim }, EncodeF32(down)),
            (keyPrefix + ".lora_B.weight", new long[] { outDim, rank }, EncodeF32(up)),
            (keyPrefix + ".alpha", new long[] { 1 }, EncodeF32(new[] { alpha }))
        };

        using var ms = new MemoryStream();
        using (var writer = new Utf8JsonWriter(ms))
        {
            writer.WriteStartObject();
            ulong off = 0;
            foreach (var (name, shape, raw) in tensors)
            {
                writer.WriteStartObject(name);
                writer.WriteString("dtype", "F32");
                writer.WriteStartArray("shape");
                foreach (long d in shape) writer.WriteNumberValue(d);
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(off);
                off += (ulong)raw.Length;
                writer.WriteNumberValue(off);
                writer.WriteEndArray();
                writer.WriteEndObject();
            }
            writer.WriteEndObject();
        }
        byte[] header = ms.ToArray();
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)header.Length);
        fs.Write(lenBuf);
        fs.Write(header);
        foreach (var (_, _, raw) in tensors) fs.Write(raw);
    }

    [Fact]
    public void FluxSvdQuantWeights_AttachValidateVramEstimateAndDispose_Cpu()
    {
        using var weights = new FluxSvdQuantWeights();
        Assert.True(weights.IsEmpty);
        Assert.Equal(0, weights.Count);
        Assert.Equal(0.0, weights.EstimateTotalVramReductionFactor());
        Assert.False(FluxSvdQuantWeights.IsSupportedOnRuntime(null));

        var w = MakeWeights(128, 256, seed: 42);
        SvdQuantPackedMatrix packed;
        fixed (float* pW = w)
            packed = SvdQuantizer.PackWithResidualRank32(pW, 128, 256, groupSize: 128, powerIters: 2, bias: MakeArray(128, 99));

        weights.Attach("double_blocks.0.img_attn.proj", packed);
        Assert.False(weights.IsEmpty);
        Assert.Equal(1, weights.Count);
        Assert.True(weights.IsAttached("double_blocks.0.img_attn.proj"));
        Assert.True(weights.TotalPackedBytes > 0);
        Assert.True(weights.EstimateTotalVramReductionFactor() > 1.5);

        Assert.Throws<ArgumentException>(() => weights.Attach("", packed));
        Assert.Throws<ArgumentNullException>(() => weights.Attach("k", null!));

        // Corrupt array length must fail closed
        var bad = new SvdQuantPackedMatrix
        {
            M = 128,
            K = 256,
            GroupSize = 128,
            Rank = 0,
            WS4 = new uint[1],
            WScFp16 = new ushort[1]
        };
        Assert.Throws<ArgumentException>(() => weights.Attach("bad", bad));

        Assert.True(weights.Remove("double_blocks.0.img_attn.proj"));
        Assert.True(weights.IsEmpty);
        weights.Clear();
    }

    [Trait("Hardware", "Gpu")]
    [Theory]
    [InlineData(128, 37, 193, true, true)]
    [InlineData(64, 37, 193, true, false)]
    [InlineData(128, 128, 256, false, true)]
    [InlineData(64, 128, 256, false, false)]
    public void FluxSvdQuantWeights_LiveCuda_ParityFusedAndFallbackBias(
        int groupSize, int batchSize, int mRows, bool withLora, bool fusedBias)
    {
        using var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda);
        if (gpu == null || !FluxSvdQuantWeights.IsSupportedOnRuntime(gpu))
        {
            _output.WriteLine("Skipping live CUDA SVDQuant test (no SM80+ CUDA GPU).");
            return;
        }

        const int kCols = 256;
        const string key = "double_blocks.0.img_attn.proj";
        float[] w = MakeWeights(mRows, kCols, seed: 700 + groupSize + mRows);
        float[] x = MakeArray(batchSize * kCols, seed: 901 + batchSize);
        float[] b = MakeArray(mRows, seed: 1103, scale: 0.2f);

        SvdQuantPackedMatrix packed;
        fixed (float* pW = w)
        {
            packed = withLora
                ? SvdQuantizer.PackWithResidualRank32(pW, mRows, kCols, groupSize, powerIters: 4, bias: fusedBias ? b : null)
                : SvdQuantizer.PackPlainW4(pW, mRows, kCols, groupSize, bias: fusedBias ? b : null);
        }

        float[] expected = ReferenceFp64(packed, x, batchSize, fusedBias ? ReadOnlySpan<float>.Empty : b);

        using var svd = new FluxSvdQuantWeights().Attach(key, packed);
        nuint xBytes = (nuint)((long)batchSize * kCols * sizeof(float));
        nuint yBytes = (nuint)((long)batchSize * mRows * sizeof(float));
        nuint bBytes = (nuint)((long)mRows * sizeof(float));
        IntPtr dX = gpu.AllocateDevice(xBytes);
        IntPtr dY = gpu.AllocateDevice(yBytes);
        IntPtr dB = gpu.AllocateDevice(bBytes);
        var actual = new float[batchSize * mRows];
        try
        {
            fixed (float* pX = x) gpu.CopyToDevice(dX, (IntPtr)pX, xBytes);
            fixed (float* pB = b) gpu.CopyToDevice(dB, (IntPtr)pB, bBytes);

            Assert.True(svd.TryDispatchDevice(gpu, key, dX, dY, dB, kCols, mRows, batchSize));
            gpu.Synchronize();
            fixed (float* pY = actual) gpu.CopyToHost((IntPtr)pY, dY, yBytes);

            var (cos, maxErr, nonFin) = Compare(actual, expected);
            _output.WriteLine($"[SVDQuant] g={groupSize} B={batchSize} M={mRows} lora={withLora} fusedBias={fusedBias} -> cos={cos:F8} maxErr={maxErr:E3} nonFin={nonFin}");
            Assert.False(nonFin);
            Assert.True(cos >= 0.9999, $"Expected cos >= 0.9999, got {cos:F8}");

            // Host-pointer helper parity
            var actualHost = new float[batchSize * mRows];
            fixed (float* pX = x, pY = actualHost, pB = b)
                Assert.True(svd.TryDispatchHost(gpu, key, pX, pY, fusedBias ? null : pB, kCols, mRows, batchSize));
            var (cosHost, _, nonFinHost) = Compare(actualHost, expected);
            Assert.False(nonFinHost);
            Assert.True(cosHost >= 0.9999, $"Host dispatch expected cos >= 0.9999, got {cosHost:F8}");

            // Shape mismatch must fail closed
            Assert.Throws<InvalidOperationException>(() =>
                svd.TryDispatchDevice(gpu, key, dX, dY, dB, kCols, mRows + 1, batchSize));
        }
        finally
        {
            svd.EvictGpuCache(gpu);
            gpu.FreeDevice(dB);
            gpu.FreeDevice(dY);
            gpu.FreeDevice(dX);
        }
    }

    [Trait("Hardware", "Gpu")]
    [Fact]
    public void FluxSvdQuantWeights_ComposesWithFluxLoraStack_MatchesFp64Reference()
    {
        using var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda);
        if (gpu == null || !FluxSvdQuantWeights.IsSupportedOnRuntime(gpu))
        {
            _output.WriteLine("Skipping live CUDA SVDQuant+LoRA test (no SM80+ CUDA GPU).");
            return;
        }

        const int mRows = 256, kCols = 256, bSize = 64, loraRank = 16;
        const float alpha = 8.0f, strength = 0.75f;
        const string key = "single_blocks.0.linear2";
        const string loraPrefix = "diffusion_model." + key;

        float[] w = MakeWeights(mRows, kCols, seed: 303);
        float[] x = MakeArray(bSize * kCols, seed: 404);
        float[] b = MakeArray(mRows, seed: 505, scale: 0.1f);
        float[] down = MakeArray(loraRank * kCols, seed: 606, scale: 0.1f);
        float[] up = MakeArray(mRows * loraRank, seed: 707, scale: 0.1f);

        SvdQuantPackedMatrix packed;
        fixed (float* pW = w)
            packed = SvdQuantizer.PackWithResidualRank32(pW, mRows, kCols, groupSize: 128, powerIters: 4, bias: b);

        float[] expected = ReferenceFp64(packed, x, bSize, ReadOnlySpan<float>.Empty);
        float effScale = (alpha / loraRank) * strength;
        for (int bi = 0; bi < bSize; bi++)
        {
            var h = new double[loraRank];
            for (int r = 0; r < loraRank; r++)
            {
                double acc = 0;
                for (int c = 0; c < kCols; c++) acc += (double)x[bi * kCols + c] * down[r * kCols + c];
                h[r] = acc;
            }
            for (int r = 0; r < mRows; r++)
            {
                double acc = 0;
                for (int l = 0; l < loraRank; l++) acc += h[l] * up[r * loraRank + l];
                expected[bi * mRows + r] += (float)(effScale * acc);
            }
        }

        string tempFile = Path.Combine(Path.GetTempPath(), $"glacier_svd_lora_{Guid.NewGuid():N}.safetensors");
        WriteSingleLoraSafetensors(tempFile, loraPrefix, down, up, kCols, mRows, loraRank, alpha);
        try
        {
            using var loraStack = new FluxLoraStack().AddFromFile(tempFile, strength);
            using var svd = new FluxSvdQuantWeights().Attach(key, packed);

            nuint xBytes = (nuint)((long)bSize * kCols * sizeof(float));
            nuint yBytes = (nuint)((long)bSize * mRows * sizeof(float));
            IntPtr dX = gpu.AllocateDevice(xBytes);
            IntPtr dY = gpu.AllocateDevice(yBytes);
            var actual = new float[bSize * mRows];
            try
            {
                fixed (float* pX = x) gpu.CopyToDevice(dX, (IntPtr)pX, xBytes);
                Assert.True(svd.TryDispatchDevice(gpu, key, dX, dY, IntPtr.Zero, kCols, mRows, bSize));
                loraStack.ApplyToGpu(gpu, key, dX, dY, kCols, mRows, bSize);
                gpu.Synchronize();
                fixed (float* pY = actual) gpu.CopyToHost((IntPtr)pY, dY, yBytes);

                var (cos, maxErr, nonFin) = Compare(actual, expected);
                _output.WriteLine($"[SVDQuant+LoRA] cos={cos:F8} maxErr={maxErr:E3} nonFin={nonFin}");
                Assert.False(nonFin);
                Assert.True(cos >= 0.9999, $"Expected cos >= 0.9999, got {cos:F8}");
            }
            finally
            {
                loraStack.EvictGpuCache(gpu);
                svd.EvictGpuCache(gpu);
                gpu.FreeDevice(dY);
                gpu.FreeDevice(dX);
            }
        }
        finally
        {
            if (File.Exists(tempFile)) File.Delete(tempFile);
        }
    }

    [Trait("Hardware", "Gpu")]
    [Fact]
    public void FluxSvdQuantWeights_BenchmarkFlux1Projections_LiveCuda()
    {
        using var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda);
        if (gpu == null || !FluxSvdQuantWeights.IsSupportedOnRuntime(gpu))
        {
            _output.WriteLine("Skipping live CUDA FLUX.1 SVDQuant benchmark (no SM80+ CUDA GPU).");
            return;
        }

        const int batchSize = 256;
        var layers = new (string Key, int K, int M)[]
        {
            ("double_blocks.0.img_attn.proj", 3072, 3072),
            ("double_blocks.0.img_attn.qkv", 3072, 9216),
            ("double_blocks.0.img_mlp.0", 3072, 12288),
        };

        var svd = new FluxSvdQuantWeights();
        try
        {
            foreach (var (key, k, m) in layers)
            {
                // Pack fast synthetic matrix directly (skip expensive 4-iter SVD for 12K x 3K bench setup)
                var w = new uint[(long)m * (k >> 3)];
                var sc = new ushort[(long)m * (k / 128)];
                var l1 = new ushort[(long)m * 32];
                var l2 = new ushort[(long)32 * k];
                var b = new float[m];
                ushort oneHalf = BitConverter.HalfToUInt16Bits((Half)0.01f);
                Array.Fill(sc, oneHalf);
                Array.Fill(l1, oneHalf);
                Array.Fill(l2, oneHalf);
                for (int i = 0; i < w.Length; i++) w[i] = 0x12345678u;

                var packed = new SvdQuantPackedMatrix
                {
                    M = m, K = k, GroupSize = 128, Rank = 32,
                    WS4 = w, WScFp16 = sc, L1Fp16 = l1, L2Fp16 = l2, Bias = b
                };
                svd.Attach(key, packed);

                // Baseline FP16 + Q4_K buffers in MediaGpuRuntime (zero-initialized to avoid denormal/NaN timing artifacts)
                nuint fp16Bytes = (nuint)((long)m * k * sizeof(ushort));
                nuint q4kBytes = (nuint)((long)m * (k / 256) * 144L);
                nuint xBytes = (nuint)((long)batchSize * k * sizeof(float));
                nuint yBytes = (nuint)((long)batchSize * m * sizeof(float));
                nuint bBytes = (nuint)((long)m * sizeof(float));

                IntPtr dX = gpu.AllocateDevice(xBytes);
                IntPtr dY = gpu.AllocateDevice(yBytes);
                IntPtr dB = gpu.AllocateDevice(bBytes);
                IntPtr dWF16 = gpu.AllocateDevice(fp16Bytes);
                IntPtr dWQ4K = gpu.AllocateDevice(q4kBytes);
                gpu.Driver.Check(gpu.Driver.MemsetD8(dX, 0x3C, xBytes), "memset(dX)");
                gpu.Driver.Check(gpu.Driver.MemsetD8(dB, 0, bBytes), "memset(dB)");
                gpu.Driver.Check(gpu.Driver.MemsetD8(dWF16, 0x38, fp16Bytes), "memset(dWF16)");
                gpu.Driver.Check(gpu.Driver.MemsetD8(dWQ4K, 0x11, q4kBytes), "memset(dWQ4K)");
                try
                {
                    // Warmup
                    for (int i = 0; i < 5; i++)
                    {
                        svd.TryDispatchDevice(gpu, key, dX, dY, dB, k, m, batchSize);
                        gpu.LaunchMatMulBatch(GgufType.F16, dWF16, dB, dX, dY, k, m, batchSize);
                        gpu.LaunchMatMulBatch(GgufType.Q4_K, dWQ4K, dB, dX, dY, k, m, batchSize);
                    }
                    gpu.Synchronize();

                    const int iters = 30;
                    var swSvd = Stopwatch.StartNew();
                    for (int i = 0; i < iters; i++)
                        Assert.True(svd.TryDispatchDevice(gpu, key, dX, dY, dB, k, m, batchSize));
                    gpu.Synchronize();
                    swSvd.Stop();

                    var swF16 = Stopwatch.StartNew();
                    for (int i = 0; i < iters; i++)
                        gpu.LaunchMatMulBatch(GgufType.F16, dWF16, dB, dX, dY, k, m, batchSize);
                    gpu.Synchronize();
                    swF16.Stop();

                    var swQ4K = Stopwatch.StartNew();
                    for (int i = 0; i < iters; i++)
                        gpu.LaunchMatMulBatch(GgufType.Q4_K, dWQ4K, dB, dX, dY, k, m, batchSize);
                    gpu.Synchronize();
                    swQ4K.Stop();

                    double svdUs = swSvd.Elapsed.TotalMilliseconds * 1000.0 / iters;
                    double f16Us = swF16.Elapsed.TotalMilliseconds * 1000.0 / iters;
                    double q4kUs = swQ4K.Elapsed.TotalMilliseconds * 1000.0 / iters;
                    double ops = 2.0 * batchSize * m * k;
                    double svdTops = ops / (svdUs * 1e6);
                    double vramRed = (double)fp16Bytes / packed.PackedBytes;

                    _output.WriteLine(
                        $"[FLUX.1 {gpu.DeviceName}] {key} ({k}->{m}, B={batchSize}): " +
                        $"SVDQuant={svdUs:F1} us ({svdTops:F2} TOPS) vs MediaQ4K={q4kUs:F1} us ({q4kUs / svdUs:F2}x) vs MediaF16={f16Us:F1} us ({f16Us / svdUs:F2}x) | " +
                        $"VRAM={(double)packed.PackedBytes / (1024 * 1024):F1} vs Q4K={(double)q4kBytes / (1024 * 1024):F1} vs F16={(double)fp16Bytes / (1024 * 1024):F1} MiB ({vramRed:F2}x vs F16)");
                    Assert.True(svdUs > 0 && f16Us > 0 && q4kUs > 0);
                }
                finally
                {
                    svd.EvictGpuCache(gpu);
                    gpu.FreeDevice(dWQ4K);
                    gpu.FreeDevice(dWF16);
                    gpu.FreeDevice(dB);
                    gpu.FreeDevice(dY);
                    gpu.FreeDevice(dX);
                }
            }
        }
        finally
        {
            svd.Dispose();
        }
    }
}
