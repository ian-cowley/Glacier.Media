namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Media;
using Glacier.Media.Image.Flux;
using Glacier.Media.Video.Wan;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public sealed unsafe class MediaGpuRuntimeUpgradeTests
{
    private readonly ITestOutputHelper _output;

    public MediaGpuRuntimeUpgradeTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // =========================================================================
    // 1. CPU Unit Tests: SpatialTileBlender & MediaGpuRuntime CPU Preference
    // =========================================================================

    [Fact]
    public void SpatialTileBlender_1DWeights_SatisfyExactPartitionOfUnity()
    {
        (int Total, int MaxTile, int MinOverlap)[] cases =
        [
            (100, 40, 12),
            (128, 64, 8),
            (60, 32, 8),
            (104, 32, 8),
            (33, 16, 4),
            (49, 32, 16),
            (48, 64, 8)
        ];

        foreach (var (total, maxTile, minOverlap) in cases)
        {
            TileSlice[] slices = SpatialTileBlender.ComputeTileSlices(total, maxTile, minOverlap);
            Assert.NotEmpty(slices);
            Assert.Equal(0, slices[0].Start);
            Assert.Equal(total, slices[^1].End);

            float[] sumWeights = new float[total];
            foreach (TileSlice slice in slices)
            {
                Assert.True(slice.Length <= maxTile);
                float[] w = new float[slice.Length];
                SpatialTileBlender.Compute1DWeights(w, slice.Length, slice.OverlapStart, slice.OverlapEnd);

                for (int i = 0; i < slice.Length; i++)
                {
                    Assert.True(float.IsFinite(w[i]) && w[i] >= 0f && w[i] <= 1f);
                    sumWeights[slice.Start + i] += w[i];
                }
            }

            float maxErr = 0f;
            for (int i = 0; i < total; i++)
            {
                float err = MathF.Abs(sumWeights[i] - 1.0f);
                if (err > maxErr) maxErr = err;
            }
            Assert.True(maxErr <= 1e-5f, $"Partition of unity violated for ({total},{maxTile},{minOverlap}): maxErr={maxErr}");
        }
    }

    [Fact]
    public void SpatialTileBlender_AlignMultiple4_Covers1280x544WithAlignedPartitionOfUnity()
    {
        TileSlice[] ySlices = SpatialTileBlender.ComputeTileSlices(68, 64, 8, alignMultiple: 4);
        TileSlice[] xSlices = SpatialTileBlender.ComputeTileSlices(160, 64, 8, alignMultiple: 4);

        Assert.Equal(0, ySlices[0].Start);
        Assert.Equal(68, ySlices[^1].End);
        Assert.Equal(0, xSlices[0].Start);
        Assert.Equal(160, xSlices[^1].End);

        foreach (TileSlice s in ySlices)
        {
            Assert.Equal(0, s.Length % 4);
            Assert.Equal(0, s.Start % 4);
        }
        foreach (TileSlice s in xSlices)
        {
            Assert.Equal(0, s.Length % 4);
            Assert.Equal(0, s.Start % 4);
        }
        Assert.Equal(60, xSlices[0].Length);
        Assert.Equal(40, ySlices[0].Length);
    }

    [Fact]
    public void SpatialTileBlender_2DConstantAndSmoothGradient_ReconstructsWithZeroSeamError()
    {
        const int canvasH = 104;
        const int canvasW = 136;
        const int spatial = canvasH * canvasW;

        // Ground-truth continuous planar float32 RGB in [-1, 1]
        float[] gtPlanar = new float[3 * spatial];
        for (int y = 0; y < canvasH; y++)
        {
            for (int x = 0; x < canvasW; x++)
            {
                int idx = y * canvasW + x;
                gtPlanar[0 * spatial + idx] = -0.8f + 1.6f * ((float)x / (canvasW - 1));
                gtPlanar[1 * spatial + idx] = 0.7f - 1.4f * ((float)y / (canvasH - 1));
                gtPlanar[2 * spatial + idx] = 0.35f; // constant plane
            }
        }

        byte[] gtRgb = new byte[spatial * 3];
        float[] ones = new float[spatial];
        Array.Fill(ones, 1.0f);
        SpatialTileBlender.FinalizePlanarFloatToRgb24(gtPlanar, ones, gtRgb, canvasH, canvasW);

        TileSlice[] ySlices = SpatialTileBlender.ComputeTileSlices(canvasH, maxTileLength: 40, minOverlap: 12);
        TileSlice[] xSlices = SpatialTileBlender.ComputeTileSlices(canvasW, maxTileLength: 48, minOverlap: 16);
        Assert.True(ySlices.Length >= 3 && xSlices.Length >= 3);

        float[] accum = new float[3 * spatial];
        float[] weight = new float[spatial];

        foreach (TileSlice ys in ySlices)
        {
            foreach (TileSlice xs in xSlices)
            {
                int tileSpatial = ys.Length * xs.Length;
                float[] tile = new float[3 * tileSpatial];
                for (int c = 0; c < 3; c++)
                {
                    for (int ty = 0; ty < ys.Length; ty++)
                    {
                        Array.Copy(
                            gtPlanar,
                            c * spatial + (ys.Start + ty) * canvasW + xs.Start,
                            tile,
                            c * tileSpatial + ty * xs.Length,
                            xs.Length);
                    }
                }

                SpatialTileBlender.AccumulatePlanarFloatTile(
                    tile,
                    tileY: ys.Start,
                    tileX: xs.Start,
                    tileH: ys.Length,
                    tileW: xs.Length,
                    overlapTop: ys.OverlapStart,
                    overlapBottom: ys.OverlapEnd,
                    overlapLeft: xs.OverlapStart,
                    overlapRight: xs.OverlapEnd,
                    canvasPlanarRgbAccum: accum,
                    canvasWeightAccum: weight,
                    canvasH: canvasH,
                    canvasW: canvasW);
            }
        }

        // Verify exact continuous FP32 reconstruction across all channels (zero floating-point seam)
        float maxFloatErr = 0f;
        for (int c = 0; c < 3; c++)
        {
            int planeOff = c * spatial;
            for (int i = 0; i < spatial; i++)
            {
                float reconstructed = accum[planeOff + i] / weight[i];
                float err = MathF.Abs(reconstructed - gtPlanar[planeOff + i]);
                if (err > maxFloatErr) maxFloatErr = err;
            }
        }
        Assert.True(maxFloatErr <= 1e-5f, $"FP32 tiled reconstruction error too high: {maxFloatErr:E3}");

        byte[] blendedRgb = new byte[spatial * 3];
        SpatialTileBlender.FinalizePlanarFloatToRgb24(accum, weight, blendedRgb, canvasH, canvasW);

        // Constant B plane has zero half-integer tie risk (0.675 * 255 = 172.125 -> 172 identically)
        int maxConstDiff = 0;
        int maxGradDiff = 0;
        for (int i = 0; i < spatial; i++)
        {
            int dR = Math.Abs(gtRgb[i * 3 + 0] - blendedRgb[i * 3 + 0]);
            int dG = Math.Abs(gtRgb[i * 3 + 1] - blendedRgb[i * 3 + 1]);
            int dB = Math.Abs(gtRgb[i * 3 + 2] - blendedRgb[i * 3 + 2]);
            if (dR > maxGradDiff) maxGradDiff = dR;
            if (dG > maxGradDiff) maxGradDiff = dG;
            if (dB > maxConstDiff) maxConstDiff = dB;
        }
        Assert.Equal(0, maxConstDiff);
        Assert.True(maxGradDiff <= 1, $"Gradient 8-bit quantization diff exceeded 1 LSB tie tolerance: {maxGradDiff}");
    }

    [Fact]
    public void MediaGpuRuntime_CpuPreference_ReturnsNullCleanly()
    {
        using MediaGpuRuntime? rt = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cpu);
        Assert.Null(rt);
    }

    // =========================================================================
    // 2. Dual-Vendor Runtime Ref-Counting & Buffer Pool (CUDA + AMD ROCm/HIP)
    // =========================================================================

    [CudaFact(false)]
    [Trait("Hardware", "Gpu")]
    public void MediaGpuRuntime_SharedRefCount_AndBufferPool_Cuda()
        => VerifySharedRuntimeAndPool(MediaDevicePreference.Cuda, expectedBackend: "Cuda");

    [HipFact]
    [Trait("Hardware", "Gpu")]
    public void MediaGpuRuntime_SharedRefCount_AndBufferPool_Hip()
        => VerifySharedRuntimeAndPool(MediaDevicePreference.Hip, expectedBackend: "Hip");

    private void VerifySharedRuntimeAndPool(MediaDevicePreference pref, string expectedBackend)
    {
        using MediaGpuRuntime? rt1 = MediaGpuRuntime.TryAcquire(pref, shared: true);
        Assert.NotNull(rt1);
        Assert.Equal(expectedBackend, rt1.ActiveBackend);

        var headroom = rt1.QueryVramHeadroom();
        Assert.True(headroom.DedicatedVramBytes > 0);
        _output.WriteLine(
            $"[{expectedBackend}] Device={rt1.DeviceName} Arch={rt1.ArchString} Wave{rt1.WarpSize} WMMA={rt1.IsWmmaAvailable} MmaQ8={rt1.IsMmaQ8Available} SafeAvail={headroom.SafeAvailableBytes / (1024UL * 1024UL)} MiB");

        MediaGpuRuntime? rt2 = MediaGpuRuntime.TryAcquire(pref, shared: true);
        Assert.NotNull(rt2);
        Assert.Equal(rt1.DeviceName, rt2.DeviceName);
        Assert.Same(rt1.BufferPool, rt2.BufferPool);

        // Disposing rt2 must keep shared rt1 alive
        rt2.Dispose();

        var pool = rt1.BufferPool;
        pool.Trim();
        long hitsBefore = pool.CacheHits;
        var (p1, c1) = pool.Rent(128 * 1024);
        Assert.NotEqual(IntPtr.Zero, p1);
        Assert.True(pool.ActiveRentedBytes >= c1);
        pool.Return(p1, c1);
        Assert.Equal(0UL, pool.ActiveRentedBytes);

        var (p2, c2) = pool.Rent(128 * 1024);
        Assert.Equal(p1, p2);
        Assert.Equal(c1, c2);
        Assert.True(pool.CacheHits > hitsBefore);
        pool.Return(p2, c2);

        pool.Trim();
        Assert.Equal(0UL, pool.PooledBytes);
        Assert.Equal(0UL, pool.ActiveRentedBytes);
    }

    // =========================================================================
    // 3. Quantized GEMM Parity: Batch vs FP16 WMMA vs INT8 MMA_Q8 vs CPU
    // =========================================================================

    [CudaFact(false)]
    [Trait("Hardware", "Gpu")]
    public void MediaGpuRuntime_QuantizedGemm_Batch_Wmma_MmaQ8_Parity_Cuda()
        => VerifyQuantizedGemmParity(MediaDevicePreference.Cuda, expectedBackend: "Cuda");

    [HipFact]
    [Trait("Hardware", "Gpu")]
    public void MediaGpuRuntime_QuantizedGemm_Batch_Wmma_MmaQ8_Parity_Hip()
        => VerifyQuantizedGemmParity(MediaDevicePreference.Hip, expectedBackend: "Hip");

    [CudaFact(false)]
    [Trait("Hardware", "Gpu")]
    public void MediaGpuRuntime_CudaVsHip_QuantizedGemm_CrossVendorParity()
    {
        if (!MediaGpuRuntime.IsHipAvailable)
            return;

        using MediaGpuRuntime? cuda = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda);
        using MediaGpuRuntime? hip = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Hip);
        if (cuda == null || hip == null)
            return;

        const int nCols = 512;
        const int nRows = 256;
        const int batchSize = 64;

        var rng = new Random(20261215);
        float[] xHost = new float[batchSize * nCols];
        for (int i = 0; i < xHost.Length; i++) xHost[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        float[] biasHost = new float[nRows];
        for (int i = 0; i < nRows; i++) biasHost[i] = (float)(rng.NextDouble() * 0.4 - 0.2);

        GgufType[] formats = [GgufType.Q4_K, GgufType.Q5_K, GgufType.Q6_K, GgufType.Q8_0, GgufType.F32];

        foreach (GgufType fmt in formats)
        {
            byte[] wHost = BuildSyntheticQuantizedWeights(fmt, nRows, nCols, seed: 300 + (int)fmt);
            float[] yCuda = RunSingleMatMul(cuda, fmt, wHost, biasHost, xHost, nCols, nRows, batchSize, allowMmaQ8: false, allowWmma: false);
            float[] yHip = RunSingleMatMul(hip, fmt, wHost, biasHost, xHost, nCols, nRows, batchSize, allowMmaQ8: false, allowWmma: false);
            AssertParity($"CUDA-vs-HIP/{fmt}/Batch", yCuda, yHip, minCosSim: 0.99999, maxRelL2: 1e-4);

            if (cuda.IsMmaQ8Available && hip.IsMmaQ8Available && fmt is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0)
            {
                float[] yCudaQ8 = RunSingleMatMul(cuda, fmt, wHost, biasHost, xHost, nCols, nRows, batchSize, allowMmaQ8: true, allowWmma: true);
                float[] yHipQ8 = RunSingleMatMul(hip, fmt, wHost, biasHost, xHost, nCols, nRows, batchSize, allowMmaQ8: true, allowWmma: true);
                AssertParity($"CUDA-vs-HIP/{fmt}/MMA_Q8", yCudaQ8, yHipQ8, minCosSim: 0.9999, maxRelL2: 1e-3);
            }
        }
    }

    private static float[] RunSingleMatMul(
        MediaGpuRuntime gpu,
        GgufType fmt,
        byte[] wHost,
        float[] biasHost,
        float[] xHost,
        int nCols,
        int nRows,
        int batchSize,
        bool allowMmaQ8,
        bool allowWmma)
    {
        IntPtr dW = gpu.AllocateDevice((nuint)wHost.Length);
        IntPtr dB = gpu.AllocateDevice((nuint)((long)biasHost.Length * sizeof(float)));
        IntPtr dX = gpu.AllocateDevice((nuint)((long)xHost.Length * sizeof(float)));
        IntPtr dY = gpu.AllocateDevice((nuint)((long)batchSize * nRows * sizeof(float)));
        try
        {
            fixed (byte* pW = wHost)
            fixed (float* pB = biasHost, pX = xHost)
            {
                gpu.CopyToDevice(dW, (IntPtr)pW, (nuint)wHost.Length);
                gpu.CopyToDevice(dB, (IntPtr)pB, (nuint)((long)biasHost.Length * sizeof(float)));
                gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)xHost.Length * sizeof(float)));
            }
            gpu.LaunchMatMulBatch(fmt, dW, dB, dX, dY, nCols, nRows, batchSize, allowMmaQ8: allowMmaQ8, allowWmma: allowWmma);
            gpu.Synchronize();

            float[] yOut = new float[batchSize * nRows];
            fixed (float* pY = yOut)
                gpu.CopyToHost((IntPtr)pY, dY, (nuint)((long)yOut.Length * sizeof(float)));
            return yOut;
        }
        finally
        {
            gpu.FreeDevice(dW);
            gpu.FreeDevice(dB);
            gpu.FreeDevice(dX);
            gpu.FreeDevice(dY);
        }
    }

    private void VerifyQuantizedGemmParity(MediaDevicePreference pref, string expectedBackend)
    {
        using MediaGpuRuntime? gpu = MediaGpuRuntime.TryAcquire(pref);
        Assert.NotNull(gpu);
        Assert.Equal(expectedBackend, gpu.ActiveBackend);

        const int nCols = 512;
        const int nRows = 256;
        const int batchSize = 64;

        var rng = new Random(20261214);
        float[] xHost = new float[batchSize * nCols];
        for (int i = 0; i < xHost.Length; i++)
            xHost[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        float[] biasHost = new float[nRows];
        for (int i = 0; i < nRows; i++)
            biasHost[i] = (float)(rng.NextDouble() * 0.4 - 0.2);

        GgufType[] formats = [GgufType.Q4_K, GgufType.Q5_K, GgufType.Q6_K, GgufType.Q8_0, GgufType.F32];

        IntPtr dX = gpu.AllocateDevice((nuint)((long)xHost.Length * sizeof(float)));
        IntPtr dB = gpu.AllocateDevice((nuint)((long)biasHost.Length * sizeof(float)));
        IntPtr dY = gpu.AllocateDevice((nuint)((long)batchSize * nRows * sizeof(float)));

        try
        {
            fixed (float* pX = xHost, pB = biasHost)
            {
                gpu.CopyToDevice(dX, (IntPtr)pX, (nuint)((long)xHost.Length * sizeof(float)));
                gpu.CopyToDevice(dB, (IntPtr)pB, (nuint)((long)biasHost.Length * sizeof(float)));
            }

            foreach (GgufType fmt in formats)
            {
                Assert.True(gpu.SupportsGpuMatMul(fmt), $"{expectedBackend} should support {fmt}");

                byte[] wHost = BuildSyntheticQuantizedWeights(fmt, nRows, nCols, seed: 100 + (int)fmt);

                // Exact FP32 mathematical ground-truth: dequantize each row to FP32 and compute X * W_deq^T + bias via SgemmNT.
                // (QuantKernels.MatMulBatch on AVX-512 VNNI CPUs quantizes activations to Q8_Act64 for Q4_K, adding ~0.38% INT8 act noise.)
                float[] wDequant = new float[nRows * nCols];
                float[] yExactFp32 = new float[batchSize * nRows];
                fixed (byte* pW = wHost)
                fixed (float* pWDeq = wDequant, pX = xHost, pB = biasHost, pY = yExactFp32)
                {
                    for (int r = 0; r < nRows; r++)
                        QuantKernels.ExtractEmbedding(fmt, pW, r, pWDeq + (long)r * nCols, nCols);

                    QuantKernels.SgemmNT(pX, pWDeq, pY, batchSize, nRows, nCols, pB);
                }

                IntPtr dW = gpu.AllocateDevice((nuint)wHost.Length);
                try
                {
                    fixed (byte* pW = wHost)
                        gpu.CopyToDevice(dW, (IntPtr)pW, (nuint)wHost.Length);

                    // Path 1: Warp-batched exact-FP32-activation GEMM
                    float[] yBatch = RunTimedMatMul(gpu, fmt, dW, dB, dX, dY, nCols, nRows, batchSize, allowMmaQ8: false, allowWmma: false, out double batchMs);
                    AssertParity($"{expectedBackend}/{fmt}/Batch", yExactFp32, yBatch, minCosSim: 0.99999, maxRelL2: 1e-4);

                    // Path 2: FP16 WMMA (for Q4_K / Q5_K / Q6_K)
                    double wmmaMs = double.NaN;
                    if (gpu.IsWmmaAvailable && fmt is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K)
                    {
                        float[] yWmma = RunTimedMatMul(gpu, fmt, dW, dB, dX, dY, nCols, nRows, batchSize, allowMmaQ8: false, allowWmma: true, out wmmaMs);
                        AssertParity($"{expectedBackend}/{fmt}/WMMA", yExactFp32, yWmma, minCosSim: 0.9995, maxRelL2: 5e-3);
                    }

                    // Path 3: INT8 MMA_Q8 (for Q4_K / Q5_K / Q6_K / Q8_0)
                    double mmaQ8Ms = double.NaN;
                    if (gpu.IsMmaQ8Available && fmt is GgufType.Q4_K or GgufType.Q5_K or GgufType.Q6_K or GgufType.Q8_0)
                    {
                        float[] yMmaQ8 = RunTimedMatMul(gpu, fmt, dW, dB, dX, dY, nCols, nRows, batchSize, allowMmaQ8: true, allowWmma: true, out mmaQ8Ms);
                        AssertParity($"{expectedBackend}/{fmt}/MMA_Q8", yExactFp32, yMmaQ8, minCosSim: 0.9995, maxRelL2: 2e-2);
                    }

                    double flops = 2.0 * batchSize * nRows * nCols;
                    _output.WriteLine(
                        $"[{expectedBackend} GEMM {fmt} {batchSize}x{nCols}x{nRows}] Batch={batchMs:F3}ms ({flops / (batchMs * 1e6):F1} GF/s) | WMMA={wmmaMs:F3}ms | MMA_Q8={mmaQ8Ms:F3}ms");
                }
                finally
                {
                    gpu.FreeDevice(dW);
                }
            }
        }
        finally
        {
            gpu.FreeDevice(dX);
            gpu.FreeDevice(dB);
            gpu.FreeDevice(dY);
        }
    }

    private static float[] RunTimedMatMul(
        MediaGpuRuntime gpu,
        GgufType fmt,
        IntPtr dW, IntPtr dB, IntPtr dX, IntPtr dY,
        int nCols, int nRows, int batchSize,
        bool allowMmaQ8, bool allowWmma,
        out double elapsedMs)
    {
        // Warmup
        gpu.LaunchMatMulBatch(fmt, dW, dB, dX, dY, nCols, nRows, batchSize, allowMmaQ8: allowMmaQ8, allowWmma: allowWmma);
        gpu.Synchronize();

        const int iters = 5;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            gpu.LaunchMatMulBatch(fmt, dW, dB, dX, dY, nCols, nRows, batchSize, allowMmaQ8: allowMmaQ8, allowWmma: allowWmma);
        }
        gpu.Synchronize();
        sw.Stop();
        elapsedMs = sw.Elapsed.TotalMilliseconds / iters;

        float[] yOut = new float[batchSize * nRows];
        fixed (float* pOut = yOut)
        {
            gpu.CopyToHost((IntPtr)pOut, dY, (nuint)((long)yOut.Length * sizeof(float)));
        }
        return yOut;
    }

    // =========================================================================
    // 4. FLUX VAE P0 256->512 Buffer Growth Regression & Dual-GPU Parity
    // =========================================================================

    [CudaFact(false)]
    [Trait("Hardware", "Gpu")]
    public void FluxVaeDecoder_P0BufferGrowth_256To512_AndParity_Cuda()
        => VerifyFluxVaeUpgrade(MediaDevicePreference.Cuda, expectedBackend: "Cuda");

    [HipFact]
    [Trait("Hardware", "Gpu")]
    public void FluxVaeDecoder_P0BufferGrowth_256To512_AndParity_Hip()
        => VerifyFluxVaeUpgrade(MediaDevicePreference.Hip, expectedBackend: "Hip");

    private void VerifyFluxVaeUpgrade(MediaDevicePreference pref, string expectedBackend)
    {
        string? aePath = FindLocalModelFile("ae.safetensors");
        if (aePath == null)
        {
            _output.WriteLine($"[SKIP-SOFT] Local ae.safetensors not found; skipping real-weight FLUX VAE test on {expectedBackend}.");
            return;
        }

        using var vaeGpu = FluxVaeDecoder.Open(aePath, pref);
        Assert.True(vaeGpu.IsGpuAccelerated);
        Assert.Equal(expectedBackend, vaeGpu.ActiveBackend);

        // 1. CPU vs GPU Parity on 8x8 latent (64x64 RGB) for fast deterministic reference check
        const int smallLat = 8;
        float[] latSmall = CreateDeterministicLatents(16 * smallLat * smallLat, seed: 77);
        byte[] rgbCpu = new byte[(smallLat * 8) * (smallLat * 8) * 3];
        byte[] rgbGpu = new byte[(smallLat * 8) * (smallLat * 8) * 3];

        using (var vaeCpu = FluxVaeDecoder.Open(aePath, MediaDevicePreference.Cpu))
        {
            Assert.Equal("Cpu", vaeCpu.ActiveBackend);
            vaeCpu.Decode(latSmall, smallLat, smallLat, rgbCpu);
        }
        vaeGpu.Decode(latSmall, smallLat, smallLat, rgbGpu);

        AssertByteImageParity($"FLUX VAE {expectedBackend} vs CPU (64x64)", rgbCpu, rgbGpu, maxAllowedByteDiff: 2, minCosSim: 0.9995);

        // 2. P0 Regression: 256x256 (32x32 latent) followed by 512x512 (64x64 latent) on the SAME decoder instance
        float[] lat32 = CreateDeterministicLatents(16 * 32 * 32, seed: 101);
        byte[] rgb256 = new byte[256 * 256 * 3];
        vaeGpu.Decode(lat32, 32, 32, rgb256);

        float[] lat64 = CreateDeterministicLatents(16 * 64 * 64, seed: 202);
        byte[] rgb512 = new byte[512 * 512 * 3];
        var sw512 = Stopwatch.StartNew();
        vaeGpu.Decode(lat64, 64, 64, rgb512);
        sw512.Stop();

        // Verify non-degenerate decoded 512x512 output (no zeroed / corrupted heap)
        int minByte = 255, maxByte = 0;
        for (int i = 0; i < rgb512.Length; i++)
        {
            if (rgb512[i] < minByte) minByte = rgb512[i];
            if (rgb512[i] > maxByte) maxByte = rgb512[i];
        }
        Assert.True(maxByte - minByte > 20, $"FLUX VAE 512x512 output appears degenerate: range [{minByte}, {maxByte}]");

        // 3. Tiled FP32 SpatialTileBlender parity against single-shot GPU on 24x24 latent (192x192 RGB)
        float[] lat24 = CreateDeterministicLatents(16 * 24 * 24, seed: 303);
        byte[] rgbSingle = new byte[192 * 192 * 3];
        byte[] rgbTiled = new byte[192 * 192 * 3];
        vaeGpu.Decode(lat24, 24, 24, rgbSingle);
        vaeGpu.DecodeTiled(lat24, 24, 24, rgbTiled, maxTileLatent: 16, minOverlapLatent: 6);

        double tiledCos = ComputeByteCosineSimilarity(rgbSingle, rgbTiled);
        Assert.True(tiledCos >= 0.995, $"FLUX VAE {expectedBackend} tiled vs untiled cosine similarity too low: {tiledCos:F6}");

        _output.WriteLine(
            $"[{expectedBackend} FLUX VAE] 64x64 CPU parity OK | P0 256->512 growth OK ({sw512.ElapsedMilliseconds} ms) | 192x192 Tiled CosSim={tiledCos:F6}");
    }

    // =========================================================================
    // 5. Wan 3D Causal VAE Dual-GPU Parity, Buffer Pooling & Spatial-Temporal Tiling
    // =========================================================================

    [CudaFact(false)]
    [Trait("Hardware", "Gpu")]
    public void Wan3DVaeDecoder_DualGpuParity_AndTiledDecode_Cuda()
        => VerifyWan3DVaeUpgrade(MediaDevicePreference.Cuda, expectedBackend: "Cuda");

    [HipFact]
    [Trait("Hardware", "Gpu")]
    public void Wan3DVaeDecoder_DualGpuParity_AndTiledDecode_Hip()
        => VerifyWan3DVaeUpgrade(MediaDevicePreference.Hip, expectedBackend: "Hip");

    private void VerifyWan3DVaeUpgrade(MediaDevicePreference pref, string expectedBackend)
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"glacier_wan_upgrade_{expectedBackend}_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteMinimalWanVaeSafetensors(tempPath, "F16");

            using var cpuVae = Wan3DVaeDecoder.Open(tempPath, MediaDevicePreference.Cpu);
            using var gpuVae = Wan3DVaeDecoder.Open(tempPath, pref);

            Assert.Equal("Cpu", cpuVae.ActiveBackend);
            Assert.True(gpuVae.IsGpuAccelerated);
            Assert.Equal(expectedBackend, gpuVae.ActiveBackend);

            // 1. CPU vs GPU Parity on 2x2 latent x 2 temporal chunks (5 frames @ 16x16)
            const int tLat = 2;
            const int targetFrames = 5;
            float[] lat2 = CreateDeterministicLatents(tLat * 16 * 2 * 2, seed: 404);
            var cpuFrames = cpuVae.DecodeVideo(lat2, tLat, targetFrames, 2, 2);
            var gpuFrames = gpuVae.DecodeVideo(lat2, tLat, targetFrames, 2, 2);

            Assert.Equal(targetFrames, cpuFrames.Count);
            Assert.Equal(targetFrames, gpuFrames.Count);
            for (int f = 0; f < targetFrames; f++)
            {
                AssertByteImageParity($"Wan3D VAE {expectedBackend} vs CPU frame {f}", cpuFrames[f], gpuFrames[f], maxAllowedByteDiff: 2, minCosSim: 0.9995);
            }

            // 2. Spatial-Temporal Tiled Decode (6x6 latent = 48x48 x 5 frames, 2x2 spatial tiles of 4x4 with 2 overlap)
            float[] lat6 = CreateDeterministicLatents(tLat * 16 * 6 * 6, seed: 505);
            gpuVae.MaxGpuTileLatentSize = 0; // force untiled reference
            var untiledFrames = gpuVae.DecodeVideo(lat6, tLat, targetFrames, 6, 6);

            var tiledFrames = gpuVae.DecodeVideoTiled(lat6, tLat, targetFrames, 6, 6, maxTileLatent: 4, minOverlapLatent: 2);
            Assert.Equal(targetFrames, untiledFrames.Count);
            Assert.Equal(targetFrames, tiledFrames.Count);

            double minTiledCos = 1.0;
            for (int f = 0; f < targetFrames; f++)
            {
                Assert.Equal(48 * 48 * 3, tiledFrames[f].Length);
                double cos = ComputeByteCosineSimilarity(untiledFrames[f], tiledFrames[f]);
                if (cos < minTiledCos) minTiledCos = cos;
            }
            Assert.True(minTiledCos >= 0.990, $"Wan3D VAE {expectedBackend} tiled vs untiled cosine similarity too low: {minTiledCos:F6}");

            // 3. Real wan_2.1_vae.safetensors parity check if present on disk
            string? realWanPath = FindLocalModelFile("wan_2.1_vae.safetensors");
            if (realWanPath != null)
            {
                using var realCpu = Wan3DVaeDecoder.Open(realWanPath, MediaDevicePreference.Cpu);
                using var realGpu = Wan3DVaeDecoder.Open(realWanPath, pref);
                Assert.Equal(expectedBackend, realGpu.ActiveBackend);

                var realCpuFrames = realCpu.DecodeVideo(lat2, tLat, targetFrames, 2, 2);
                var realGpuFrames = realGpu.DecodeVideo(lat2, tLat, targetFrames, 2, 2);
                for (int f = 0; f < targetFrames; f++)
                {
                    AssertByteImageParity($"Real Wan2.1 VAE {expectedBackend} vs CPU frame {f}", realCpuFrames[f], realGpuFrames[f], maxAllowedByteDiff: 2, minCosSim: 0.9995);
                }

                // Tiled real-weight check (6x6 latent -> 2x2 spatial tiles, causal history per tile)
                realGpu.MaxGpuTileLatentSize = 0;
                var realUntiled = realGpu.DecodeVideo(lat6, tLat, targetFrames, 6, 6);
                var realTiled = realGpu.DecodeVideoTiled(lat6, tLat, targetFrames, 6, 6, maxTileLatent: 4, minOverlapLatent: 2);
                double realTiledCos = ComputeByteCosineSimilarity(realUntiled[0], realTiled[0]);
                Assert.True(realTiledCos >= 0.985, $"Real Wan2.1 VAE {expectedBackend} tiled CosSim too low: {realTiledCos:F6}");

                _output.WriteLine(
                    $"[{expectedBackend} Wan3D VAE] Synthetic CPU+Tiled OK (minCos={minTiledCos:F6}) | Real wan_2.1_vae.safetensors CPU+Tiled OK (frame0 tiledCos={realTiledCos:F6})");
            }
            else
            {
                _output.WriteLine($"[{expectedBackend} Wan3D VAE] Synthetic CPU+Tiled OK (minCos={minTiledCos:F6})");
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static string? FindLocalModelFile(string fileName)
    {
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int depth = 0; depth < 8 && dir != null; depth++)
        {
            string candidate = Path.Combine(dir.FullName, "Glacier.Inference", "models", fileName);
            if (File.Exists(candidate)) return candidate;

            string direct = Path.Combine(dir.FullName, "models", fileName);
            if (File.Exists(direct)) return direct;

            dir = dir.Parent;
        }
        return null;
    }

    private static float[] CreateDeterministicLatents(int count, int seed)
    {
        var rng = new Random(seed);
        float[] data = new float[count];
        for (int i = 0; i < count; i++)
            data[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.75);
        return data;
    }

    private static byte[] BuildSyntheticQuantizedWeights(GgufType type, int nRows, int nCols, int seed)
    {
        var rng = new Random(seed);
        int rowBytes = (int)GgufTypes.GetRowBytes(type, nCols);
        byte[] buffer = new byte[nRows * rowBytes];

        fixed (byte* pBuf = buffer)
        {
            for (int r = 0; r < nRows; r++)
            {
                byte* rowPtr = pBuf + (long)r * rowBytes;
                switch (type)
                {
                    case GgufType.F32:
                    {
                        float* f = (float*)rowPtr;
                        for (int c = 0; c < nCols; c++)
                            f[c] = (float)(rng.NextDouble() * 0.5 - 0.25);
                        break;
                    }
                    case GgufType.Q8_0:
                    {
                        int nb = nCols / 32;
                        BlockQ8_0* blocks = (BlockQ8_0*)rowPtr;
                        for (int b = 0; b < nb; b++)
                        {
                            blocks[b].Delta = (Half)(0.01f + (float)rng.NextDouble() * 0.02f);
                            for (int i = 0; i < 32; i++)
                                blocks[b].Qs[i] = (sbyte)rng.Next(-120, 121);
                        }
                        break;
                    }
                    case GgufType.Q4_K:
                    {
                        int nb = nCols / 256;
                        BlockQ4_K* blocks = (BlockQ4_K*)rowPtr;
                        for (int b = 0; b < nb; b++)
                        {
                            blocks[b].Delta = (Half)(0.01f + (float)rng.NextDouble() * 0.015f);
                            blocks[b].DeltaMin = (Half)(0.005f + (float)rng.NextDouble() * 0.01f);
                            for (int s = 0; s < 12; s++) blocks[b].Scales[s] = (byte)rng.Next(1, 63);
                            for (int q = 0; q < 128; q++) blocks[b].Qs[q] = (byte)rng.Next(0, 256);
                        }
                        break;
                    }
                    case GgufType.Q5_K:
                    {
                        int nb = nCols / 256;
                        BlockQ5_K* blocks = (BlockQ5_K*)rowPtr;
                        for (int b = 0; b < nb; b++)
                        {
                            blocks[b].Delta = (Half)(0.01f + (float)rng.NextDouble() * 0.015f);
                            blocks[b].DeltaMin = (Half)(0.005f + (float)rng.NextDouble() * 0.01f);
                            for (int s = 0; s < 12; s++) blocks[b].Scales[s] = (byte)rng.Next(1, 63);
                            for (int h = 0; h < 32; h++) blocks[b].Qh[h] = (byte)rng.Next(0, 256);
                            for (int q = 0; q < 128; q++) blocks[b].Qs[q] = (byte)rng.Next(0, 256);
                        }
                        break;
                    }
                    case GgufType.Q6_K:
                    {
                        int nb = nCols / 256;
                        BlockQ6_K* blocks = (BlockQ6_K*)rowPtr;
                        for (int b = 0; b < nb; b++)
                        {
                            blocks[b].Delta = (Half)(0.01f + (float)rng.NextDouble() * 0.015f);
                            for (int s = 0; s < 16; s++) blocks[b].Scales[s] = (sbyte)rng.Next(-32, 33);
                            for (int q = 0; q < 128; q++) blocks[b].Ql[q] = (byte)rng.Next(0, 256);
                            for (int h = 0; h < 64; h++) blocks[b].Qh[h] = (byte)rng.Next(0, 256);
                        }
                        break;
                    }
                    default:
                        throw new NotSupportedException($"Synthetic weight builder does not implement {type}.");
                }
            }
        }

        return buffer;
    }

    private static void AssertParity(string label, float[] reference, float[] actual, double minCosSim, double maxRelL2)
    {
        Assert.Equal(reference.Length, actual.Length);
        double dot = 0, normA = 0, normB = 0, diffSq = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            float r = reference[i];
            float a = actual[i];
            Assert.True(float.IsFinite(a), $"{label}: non-finite value at index {i}: {a}");
            dot += (double)r * a;
            normA += (double)r * r;
            normB += (double)a * a;
            double d = a - r;
            diffSq += d * d;
        }

        double cosSim = dot / Math.Max(Math.Sqrt(normA * normB), 1e-12);
        double relL2 = Math.Sqrt(diffSq) / Math.Max(Math.Sqrt(normA), 1e-12);

        Assert.True(cosSim >= minCosSim, $"{label}: CosineSimilarity={cosSim:F6} < {minCosSim}");
        Assert.True(relL2 <= maxRelL2, $"{label}: RelL2={relL2:E3} > {maxRelL2:E3}");
    }

    private static void AssertByteImageParity(string label, byte[] reference, byte[] actual, int maxAllowedByteDiff, double minCosSim)
    {
        Assert.Equal(reference.Length, actual.Length);
        int maxDiff = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            int d = Math.Abs(reference[i] - actual[i]);
            if (d > maxDiff) maxDiff = d;
        }
        double cos = ComputeByteCosineSimilarity(reference, actual);
        Assert.True(maxDiff <= maxAllowedByteDiff, $"{label}: maxByteDiff={maxDiff} > {maxAllowedByteDiff}");
        Assert.True(cos >= minCosSim, $"{label}: CosineSimilarity={cos:F6} < {minCosSim}");
    }

    private static double ComputeByteCosineSimilarity(byte[] a, byte[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i];
            double vb = b[i];
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        return dot / Math.Max(Math.Sqrt(na * nb), 1e-12);
    }

    private static void WriteMinimalWanVaeSafetensors(string path, string dtype)
    {
        int elemBytes = dtype == "F16" ? 2 : 4;
        var specs = new List<(string Name, int[] Shape)>
        {
            ("conv2.weight", [16, 16, 1, 1]),
            ("conv2.bias", [16]),
            ("decoder.conv1.weight", [384, 16, 3, 3, 3]),
            ("decoder.conv1.bias", [384]),
            ("decoder.middle.1.norm.gamma", [384]),
            ("decoder.middle.1.to_qkv.weight", [384 * 3, 384]),
            ("decoder.middle.1.to_qkv.bias", [384 * 3]),
            ("decoder.middle.1.proj.weight", [384, 384]),
            ("decoder.middle.1.proj.bias", [384]),
            ("decoder.head.0.gamma", [96]),
            ("decoder.head.2.weight", [3, 96, 3, 3, 3]),
            ("decoder.head.2.bias", [3])
        };

        void AddResNet(string prefix, int inC, int outC, bool withShortcut = false)
        {
            if (withShortcut)
            {
                specs.Add(($"{prefix}.shortcut.weight", [outC, inC]));
                specs.Add(($"{prefix}.shortcut.bias", [outC]));
            }
            specs.Add(($"{prefix}.residual.0.gamma", [inC]));
            specs.Add(($"{prefix}.residual.2.weight", [outC, inC, 3, 3, 3]));
            specs.Add(($"{prefix}.residual.2.bias", [outC]));
            specs.Add(($"{prefix}.residual.3.gamma", [outC]));
            specs.Add(($"{prefix}.residual.6.weight", [outC, outC, 3, 3, 3]));
            specs.Add(($"{prefix}.residual.6.bias", [outC]));
        }

        AddResNet("decoder.middle.0", 384, 384);
        AddResNet("decoder.middle.2", 384, 384);
        AddResNet("decoder.upsamples.0", 384, 384);
        AddResNet("decoder.upsamples.1", 384, 384);
        AddResNet("decoder.upsamples.2", 384, 384);
        specs.Add(("decoder.upsamples.3.time_conv.weight", [768, 384, 3]));
        specs.Add(("decoder.upsamples.3.time_conv.bias", [768]));
        specs.Add(("decoder.upsamples.3.resample.1.weight", [192, 384, 3, 3]));
        specs.Add(("decoder.upsamples.3.resample.1.bias", [192]));
        AddResNet("decoder.upsamples.4", 192, 384, withShortcut: true);
        AddResNet("decoder.upsamples.5", 384, 384);
        AddResNet("decoder.upsamples.6", 384, 384);
        specs.Add(("decoder.upsamples.7.time_conv.weight", [768, 384, 3]));
        specs.Add(("decoder.upsamples.7.time_conv.bias", [768]));
        specs.Add(("decoder.upsamples.7.resample.1.weight", [192, 384, 3, 3]));
        specs.Add(("decoder.upsamples.7.resample.1.bias", [192]));
        AddResNet("decoder.upsamples.8", 192, 192);
        AddResNet("decoder.upsamples.9", 192, 192);
        AddResNet("decoder.upsamples.10", 192, 192);
        specs.Add(("decoder.upsamples.11.resample.1.weight", [96, 192, 3, 3]));
        specs.Add(("decoder.upsamples.11.resample.1.bias", [96]));
        AddResNet("decoder.upsamples.12", 96, 96);
        AddResNet("decoder.upsamples.13", 96, 96);
        AddResNet("decoder.upsamples.14", 96, 96);

        ulong maxBytes = 0;
        var sb = new StringBuilder("{");
        for (int i = 0; i < specs.Count; i++)
        {
            if (i > 0) sb.Append(',');
            ulong elems = 1;
            foreach (int d in specs[i].Shape) elems *= (ulong)d;
            ulong bytes = elems * (ulong)elemBytes;
            if (bytes > maxBytes) maxBytes = bytes;

            sb.Append(System.Text.Json.JsonSerializer.Serialize(specs[i].Name));
            sb.Append(':');
            sb.Append($$"""{"dtype":"{{dtype}}","shape":[{{string.Join(',', specs[i].Shape)}}],"data_offsets":[0,{{bytes}}]}""");
        }
        sb.Append('}');

        byte[] headerBytes = Encoding.UTF8.GetBytes(sb.ToString());
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);
        bw.Write((ulong)headerBytes.Length);
        bw.Write(headerBytes);

        int count = (int)(maxBytes / (ulong)elemBytes);
        var rng = new Random(12345);
        for (int i = 0; i < count; i++)
        {
            float val = (float)(rng.NextDouble() * 0.02 - 0.01);
            if (dtype == "F16")
                bw.Write(BitConverter.HalfToUInt16Bits((Half)val));
            else
                bw.Write(val);
        }
    }
}
