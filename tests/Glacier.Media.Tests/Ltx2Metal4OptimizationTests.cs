namespace Glacier.Media.Tests;

using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Media.Image;
using Glacier.Media.Video;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class Ltx2Metal4OptimizationTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2Metal4OptimizationTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void Metal4_ZeroCopyNoCopyBuffer_And_MmapDiT_Parity()
    {
        if (!OperatingSystem.IsMacOS() || !MetalContext.IsSupported)
        {
            _output.WriteLine("Skipping Metal4 zero-copy test (not macOS/Metal).");
            return;
        }

        // 1. Direct CreateBufferNoCopy verification + alignment rejection
        using (var ctx = new MetalContext(0))
        {
            _output.WriteLine($"[Metal4 Device] {ctx.DeviceName} | {ctx.ArchString} | Metal4={ctx.SupportsMetal4} | MaxBuf={ctx.MaxBufferLength / (1024.0 * 1024 * 1024):F2} GiB | PageSize={MetalDriver.GetPageSize()} B");

            nuint pageSize = MetalDriver.GetPageSize();
            nuint len = pageSize * 2;
            void* aligned = NativeMemory.AlignedAlloc(len, pageSize);
            try
            {
                var span = new Span<float>(aligned, (int)(len / sizeof(float)));
                for (int i = 0; i < span.Length; i++) span[i] = i * 0.25f;

                Assert.False(ctx.TryCreateBufferNoCopy((IntPtr)((nuint)aligned + 16), len, out _));
                Assert.False(ctx.TryCreateBufferNoCopy((IntPtr)aligned, len - 256, out _));

                var slice = ctx.CreateBufferNoCopy((IntPtr)aligned, len);
                Assert.False(slice.IsEmpty);
                Assert.Equal((IntPtr)aligned, slice.ContentsPtr);
                Assert.True(ctx.TryResolveBuffer((IntPtr)((nuint)aligned + 256), out IntPtr resolved, out nuint off));
                Assert.Equal(slice.MtlBuffer, resolved);
                Assert.Equal((nuint)256, off);
                ctx.FreeDevice(slice.ContentsPtr);
                // Backing memory must still be readable/valid after freeing the Metal wrapper (deallocator: nil)
                Assert.Equal(1.0f, span[4]);
            }
            finally
            {
                NativeMemory.AlignedFree(aligned);
            }
        }

        // 2. End-to-end zero-copy mmap Ltx2DiT parity & speedup vs in-memory slab-copy fallback
        var cfg = Ltx2ModelConfig.CreateTinyForTest(
            numLayers: 4, videoHeads: 8, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16).Transformer;
        int vF = 2, vH = 4, vW = 4, aF = 32, txtT = 16;
        var vLat = MakeRamp(vF * vH * vW * cfg.InChannels, 0.1f);
        var aLat = MakeRamp(aF * cfg.AudioInChannels, -0.12f);
        var vCtx = MakeRamp(txtT * cfg.CaptionChannels, 0.05f);
        var aCtx = MakeRamp(txtT * cfg.CaptionChannels, 0.07f);

        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_m4_mmap_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string cachePath = Path.Combine(tmpDir, "test.ltx2q4k");
            var cpuV = new float[vLat.Length];
            var cpuA = new float[aLat.Length];
            var memV = new float[vLat.Length];
            var memA = new float[aLat.Length];
            var mmapV = new float[vLat.Length];
            var mmapA = new float[aLat.Length];

            using (var cpuDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 89, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Cpu))
            {
                cpuDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.7f, vCtx, txtT, aCtx, txtT, cpuV, cpuA);
                Ltx2SlabCacheFile.Save(cachePath, cpuDit);
            }

            double memMs, mmapMs;
            using (var memDit = Ltx2DiT.CreateSyntheticForTest(cfg, seed: 89, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Metal))
            {
                Assert.False(memDit.IsMetalZeroCopyMmapActive);
                memDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.7f, vCtx, txtT, aCtx, txtT, memV, memA); // warmup
                var sw = Stopwatch.StartNew();
                for (int i = 0; i < 4; i++)
                    memDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.7f, vCtx, txtT, aCtx, txtT, memV, memA);
                memMs = sw.Elapsed.TotalMilliseconds / 4.0;
            }

            using (var mmapDit = Ltx2DiT.LoadFromSlabCache(cfg, cachePath, Ltx2WeightPrecision.Q4_K, MediaDevicePreference.Metal))
            {
                Assert.True(mmapDit.IsMmapBacked);
                Assert.True(mmapDit.IsMetalZeroCopyMmapActive, "Expected zero-copy newBufferWithBytesNoCopy mmap activation on Apple Metal.");
                mmapDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.7f, vCtx, txtT, aCtx, txtT, mmapV, mmapA); // warmup
                var sw = Stopwatch.StartNew();
                for (int i = 0; i < 4; i++)
                    mmapDit.PredictVelocity(vLat, vF, vH, vW, aLat, aF, 0.7f, vCtx, txtT, aCtx, txtT, mmapV, mmapA);
                mmapMs = sw.Elapsed.TotalMilliseconds / 4.0;
            }

            double cosCpuVsMmapV = Cosine(cpuV, mmapV);
            double cosCpuVsMmapA = Cosine(cpuA, mmapA);
            double cosMemVsMmapV = Cosine(memV, mmapV);
            double cosMemVsMmapA = Cosine(memA, mmapA);
            _output.WriteLine($"[ZeroCopy DiT] slabBytes={new FileInfo(cachePath).Length / (1024.0 * 1024):F2} MiB | memCopy={memMs:F2} ms | zeroCopyMmap={mmapMs:F2} ms | cosCpuV={cosCpuVsMmapV:F6} cosCpuA={cosCpuVsMmapA:F6} | cosMemVsMmapV={cosMemVsMmapV:F6} cosMemVsMmapA={cosMemVsMmapA:F6}");

            Assert.True(cosCpuVsMmapV >= 0.9995, $"Zero-copy mmap DiT video cos={cosCpuVsMmapV}");
            Assert.True(cosCpuVsMmapA >= 0.9995, $"Zero-copy mmap DiT audio cos={cosCpuVsMmapA}");
            Assert.True(cosMemVsMmapV >= 0.999999, $"Expected identical results between memCopy and zeroCopyMmap: V={cosMemVsMmapV}");
            Assert.True(cosMemVsMmapA >= 0.999999, $"Expected identical results between memCopy and zeroCopyMmap: A={cosMemVsMmapA}");
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void Metal4_SimdgroupFlashAttention2_ParityAndBenchmark()
    {
        if (!OperatingSystem.IsMacOS() || !MetalContext.IsSupported)
        {
            _output.WriteLine("Skipping Metal4 FlashAttention-2 test (not macOS/Metal).");
            return;
        }

        using var ctx = new MetalContext(0);
        using var ltx = new Ltx2MetalKernels(ctx);

        // Correctness across aligned & unaligned/tail shapes (head_dim <= 64 and <= 128)
        (int Heads, int HeadDim, int QLen, int KvLen)[] parityShapes =
        [
            (4, 32, 16, 16),
            (4, 48, 37, 29),
            (4, 64, 1, 17),
            (4, 64, 50, 50),
            (4, 96, 35, 67),
            (4, 128, 64, 128),
            (2, 128, 13, 33),
        ];

        foreach (var (h, d, ql, kvl) in parityShapes)
        {
            var q = MakeRamp(ql * h * d, 0.35f);
            var k = MakeRamp(kvl * h * d, 0.29f, phase: 1.3f);
            var v = MakeRamp(kvl * h * d, 0.41f, phase: 2.7f);
            float scale = 1f / MathF.Sqrt(d);

            var cpuO = new float[q.Length];
            AttentionCpu(q, k, v, cpuO, h, d, ql, kvl, scale);

            var sQ = AllocCopy(ctx, q);
            var sK = AllocCopy(ctx, k);
            var sV = AllocCopy(ctx, v);
            var sO = ctx.AllocateSlice((nuint)((long)q.Length * sizeof(float)));
            try
            {
                ltx.AttentionFlash(sQ, sK, sV, sO, h, d, ql, kvl, scale);
                var mtlO = new float[q.Length];
                new Span<float>((void*)sO.ContentsPtr, mtlO.Length).CopyTo(mtlO);
                double cos = Cosine(cpuO, mtlO);
                float maxErr = MaxAbsDiff(cpuO, mtlO);
                _output.WriteLine($"[FA2 Parity] h={h} d={d} q={ql} kv={kvl} | cos={cos:F7} maxAbs={maxErr:E3}");
                Assert.True(cos >= 0.9999, $"FA2 cosine parity failed for h={h} d={d} q={ql} kv={kvl}: cos={cos}");
            }
            finally
            {
                ctx.FreeDevice(sQ.ContentsPtr);
                ctx.FreeDevice(sK.ContentsPtr);
                ctx.FreeDevice(sV.ContentsPtr);
                ctx.FreeDevice(sO.ContentsPtr);
            }
        }

        // LTX-2 production shape throughput benchmark on Apple M6
        (string Label, int Heads, int HeadDim, int QLen, int KvLen, int Iters)[] benchShapes =
        [
            ("VideoSelf (1120x1120 h=32 d=128)", 32, 128, 1120, 1120, 5),
            ("VideoCross (1120x128 h=32 d=128)", 32, 128, 1120, 128, 10),
            ("AudioSelf (50x50 h=32 d=64)", 32, 64, 50, 50, 20),
            ("A2V Cross (1120x50 h=32 d=64)", 32, 64, 1120, 50, 10),
        ];

        foreach (var (label, h, d, ql, kvl, iters) in benchShapes)
        {
            var q = MakeRamp(ql * h * d, 0.2f);
            var k = MakeRamp(kvl * h * d, 0.2f, 0.7f);
            var v = MakeRamp(kvl * h * d, 0.2f, 1.9f);
            float scale = 1f / MathF.Sqrt(d);

            var sQ = AllocCopy(ctx, q);
            var sK = AllocCopy(ctx, k);
            var sV = AllocCopy(ctx, v);
            var sO = ctx.AllocateSlice((nuint)((long)q.Length * sizeof(float)));
            try
            {
                ltx.AttentionFlash(sQ, sK, sV, sO, h, d, ql, kvl, scale); // warmup
                var sw = Stopwatch.StartNew();
                for (int i = 0; i < iters; i++)
                    ltx.AttentionFlash(sQ, sK, sV, sO, h, d, ql, kvl, scale);
                double avgMs = sw.Elapsed.TotalMilliseconds / iters;
                double flops = 4.0 * h * ql * kvl * d;
                double tflops = (flops / (avgMs / 1000.0)) / 1e12;
                _output.WriteLine($"[FA2 Bench] {label}: {avgMs:F3} ms ({tflops:F2} TFLOPS)");
            }
            finally
            {
                ctx.FreeDevice(sQ.ContentsPtr);
                ctx.FreeDevice(sK.ContentsPtr);
                ctx.FreeDevice(sV.ContentsPtr);
                ctx.FreeDevice(sO.ContentsPtr);
            }
        }
    }

    [Fact]
    public void Metal4_ImplicitGemmConv3d_ParityAndBenchmark()
    {
        if (!OperatingSystem.IsMacOS() || !MetalContext.IsSupported)
        {
            _output.WriteLine("Skipping Metal4 Implicit-GEMM Conv3D test (not macOS/Metal).");
            return;
        }

        using var ctx = new MetalContext(0);
        using var inf = new MetalInferenceKernels(ctx);
        using var ltx = new Ltx2MetalKernels(ctx);

        // 1. Parity vs exact CPU Conv3D (both F32 and Q8_0, causal+zero and non-causal+reflect, with residual)
        (int InC, int OutC, int T, int H, int W, bool Causal, bool Reflect, bool AddRes, bool UseQ8)[] cases =
        [
            (32, 64, 3, 5, 7, false, true, false, true),
            (32, 64, 3, 5, 7, false, true, true, true),
            (32, 48, 4, 6, 8, true, false, true, true),
            (13, 37, 2, 4, 5, false, true, true, false),
            (16, 17, 3, 3, 4, true, false, false, false),
        ];

        foreach (var (inC, outC, t, h, w, causal, reflect, addRes, useQ8) in cases)
        {
            int kCols = inC * 27;
            int totalN = t * h * w;
            var x = MakeRamp(inC * totalN, 0.25f);
            var wF32 = MakeRamp(outC * kCols, 0.08f, 0.5f);
            var bias = MakeRamp(outC, 0.1f, 1.1f);
            var res = MakeRamp(outC * totalN, 0.2f, 2.3f);

            var wRef = wF32;
            byte[]? wQ8 = null;
            if (useQ8)
            {
                wQ8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(outC, kCols, Ltx2WeightPrecision.Q8_0)];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(wF32, wQ8, outC, kCols);
                wRef = new float[wF32.Length];
                Ltx2WeightQuantizer.DequantizeQ8_0ToFloat(wQ8, wRef, outC, kCols);
            }

            var cpuY = Conv3dCpu(x, wRef, bias, addRes ? res : null, inC, outC, t, h, w, causal, reflect);

            var sX = AllocCopy(ctx, x);
            var sB = AllocCopy(ctx, bias);
            var sR = AllocCopy(ctx, res);
            var sY = ctx.AllocateSlice((nuint)((long)outC * totalN * sizeof(float)));
            MetalBufferSlice sW;
            if (useQ8)
            {
                sW = ctx.AllocateSlice((nuint)wQ8!.Length);
                wQ8.AsSpan().CopyTo(new Span<byte>((void*)sW.ContentsPtr, wQ8.Length));
            }
            else
            {
                sW = AllocCopy(ctx, wF32);
            }

            try
            {
                ltx.Conv3dImplicit(useQ8, sX, sW, sB, sR, sY, inC, outC, t, h, w, 0, t, causal, reflect, hasBias: true, addResidual: addRes);
                var mtlY = new float[outC * totalN];
                new Span<float>((void*)sY.ContentsPtr, mtlY.Length).CopyTo(mtlY);
                double cos = Cosine(cpuY, mtlY);
                float maxErr = MaxAbsDiff(cpuY, mtlY);
                _output.WriteLine($"[Conv3dImp Parity] Q8={useQ8} {inC}->{outC} {t}x{h}x{w} causal={causal} reflect={reflect} res={addRes} | cos={cos:F7} maxAbs={maxErr:E3}");
                Assert.True(cos >= 0.9995, $"Conv3dImplicit parity failed: cos={cos}");
            }
            finally
            {
                ctx.FreeDevice(sX.ContentsPtr);
                ctx.FreeDevice(sW.ContentsPtr);
                ctx.FreeDevice(sB.ContentsPtr);
                ctx.FreeDevice(sR.ContentsPtr);
                ctx.FreeDevice(sY.ContentsPtr);
            }
        }

        // 2. Old im2col + GEMM + scatter vs New fused Conv3dImplicit benchmark on LTX-2 VAE shapes
        (string Label, int InC, int OutC, int T, int H, int W)[] bShapes =
        [
            ("Mid (512->512, 7x10x16)", 512, 512, 7, 10, 16),
            ("Up1 (256->256, 13x20x32)", 256, 256, 13, 20, 32),
        ];

        foreach (var (label, inC, outC, t, h, w) in bShapes)
        {
            int kCols = inC * 27;
            int totalN = t * h * w;
            var x = MakeRamp(inC * totalN, 0.2f);
            var wF32 = MakeRamp(outC * kCols, 0.05f, 0.4f);
            var bias = MakeRamp(outC, 0.05f, 0.9f);
            var wQ8 = new byte[Ltx2WeightQuantizer.GetEncodedByteSize(outC, kCols, Ltx2WeightPrecision.Q8_0)];
            Ltx2WeightQuantizer.QuantizeFloatToQ8_0(wF32, wQ8, outC, kCols);

            var sX = AllocCopy(ctx, x);
            var sW = ctx.AllocateSlice((nuint)wQ8.Length);
            wQ8.AsSpan().CopyTo(new Span<byte>((void*)sW.ContentsPtr, wQ8.Length));
            var sB = AllocCopy(ctx, bias);
            var sYOld = ctx.AllocateSlice((nuint)((long)outC * totalN * sizeof(float)));
            var sYNew = ctx.AllocateSlice((nuint)((long)outC * totalN * sizeof(float)));
            const long maxColFloats = 32L * 1024 * 1024;
            int chunkT = Math.Clamp((int)(maxColFloats / ((long)h * w * kCols)), 1, t);
            int maxN = chunkT * h * w;
            var sCol = ctx.AllocateSlice((nuint)((long)maxN * kCols * sizeof(float)));
            var sYNT = ctx.AllocateSlice((nuint)((long)maxN * outC * sizeof(float)));

            try
            {
                // Old path warmup + time
                ctx.BeginBatch();
                for (int t0 = 0; t0 < t; t0 += chunkT)
                {
                    int tc = Math.Min(chunkT, t - t0), n = tc * h * w;
                    ltx.Conv3dIm2Col(sX, sCol, inC, t, h, w, t0, tc, false, true);
                    inf.LinearGemm(GgufType.Q8_0, sW, sCol, sB, sYNT, (uint)n, (uint)outC, (uint)kCols, hasBias: true, useFp16TensorCore: true);
                    ltx.Conv3dScatter(sYNT, sYOld, outC, totalN, t0 * h * w, n);
                }
                ctx.EndBatchAndWait();

                var sw = Stopwatch.StartNew();
                for (int it = 0; it < 2; it++)
                {
                    ctx.BeginBatch();
                    for (int t0 = 0; t0 < t; t0 += chunkT)
                    {
                        int tc = Math.Min(chunkT, t - t0), n = tc * h * w;
                        ltx.Conv3dIm2Col(sX, sCol, inC, t, h, w, t0, tc, false, true);
                        inf.LinearGemm(GgufType.Q8_0, sW, sCol, sB, sYNT, (uint)n, (uint)outC, (uint)kCols, hasBias: true, useFp16TensorCore: true);
                        ltx.Conv3dScatter(sYNT, sYOld, outC, totalN, t0 * h * w, n);
                    }
                    ctx.EndBatchAndWait();
                }
                double oldMs = sw.Elapsed.TotalMilliseconds / 2.0;

                // New implicit GEMM warmup + time
                ltx.Conv3dImplicit(true, sX, sW, sB, ctx.DummySlice, sYNew, inC, outC, t, h, w, 0, t, false, true, hasBias: true, addResidual: false);
                sw.Restart();
                for (int it = 0; it < 2; it++)
                    ltx.Conv3dImplicit(true, sX, sW, sB, ctx.DummySlice, sYNew, inC, outC, t, h, w, 0, t, false, true, hasBias: true, addResidual: false);
                double newMs = sw.Elapsed.TotalMilliseconds / 2.0;

                var oldArr = new float[outC * totalN];
                var newArr = new float[outC * totalN];
                new Span<float>((void*)sYOld.ContentsPtr, oldArr.Length).CopyTo(oldArr);
                new Span<float>((void*)sYNew.ContentsPtr, newArr.Length).CopyTo(newArr);
                double cos = Cosine(oldArr, newArr);

                _output.WriteLine($"[Conv3d Bench] {label}: im2col+gemm+scatter={oldMs:F2} ms | implicitTC={newMs:F2} ms | speedup={oldMs / Math.Max(0.01, newMs):F2}x | cos={cos:F7}");
                Assert.True(cos >= 0.9999, $"Old vs new Conv3D mismatch: cos={cos}");
            }
            finally
            {
                ctx.FreeDevice(sX.ContentsPtr);
                ctx.FreeDevice(sW.ContentsPtr);
                ctx.FreeDevice(sB.ContentsPtr);
                ctx.FreeDevice(sYOld.ContentsPtr);
                ctx.FreeDevice(sYNew.ContentsPtr);
                ctx.FreeDevice(sCol.ContentsPtr);
                ctx.FreeDevice(sYNT.ContentsPtr);
            }
        }
    }

    [Fact]
    public void RealLtx2_MetalM6_T2V_And_I2V_EndToEnd()
    {
        if (!OperatingSystem.IsMacOS())
            return;
        string? ltx2Dir = Environment.GetEnvironmentVariable("GLACIER_LTX2_DIR");
        string? outDir = Environment.GetEnvironmentVariable("GLACIER_LTX2_M6_OUT_DIR");
        if (string.IsNullOrWhiteSpace(ltx2Dir) || string.IsNullOrWhiteSpace(outDir) || !Directory.Exists(ltx2Dir))
            return;

        Directory.CreateDirectory(outDir);
        string cachePath = Environment.GetEnvironmentVariable("GLACIER_LTX2_CACHE_PATH")
            ?? Path.Combine(ltx2Dir, "ltx2_19b_distilled.ltx2q4k");
        string gemmaCache = Environment.GetEnvironmentVariable("GLACIER_LTX2_GEMMA_CACHE_PATH")
            ?? Path.Combine(ltx2Dir, "gemma3_12b_text.gemma3q4k");
        string? inputPng = Environment.GetEnvironmentVariable("GLACIER_LTX2_I2V_INPUT_PNG");

        var sw = Stopwatch.StartNew();
        using var pipe = Ltx2GenerationPipeline.LoadFromDirectory(
            ltx2Dir,
            Ltx2WeightPrecision.Q4_K,
            devicePreference: MediaDevicePreference.Metal,
            slabCachePath: cachePath,
            loadRealTextAndDecoders: true,
            gemmaCachePath: gemmaCache);
        long loadMs = sw.ElapsedMilliseconds;

        Assert.Equal("Metal", pipe.ActiveBackend);
        Assert.True(pipe.DiT.IsMetalZeroCopyMmapActive, "Expected zero-copy newBufferWithBytesNoCopy mmap active for 19B LTX-2 DiT on M6.");
        Assert.True(pipe.HasTrainedTextEncoder, "Expected real Gemma 3 12B + Connectors loaded.");
        Assert.True(pipe.HasTrainedDecoders, "Expected real Video VAE + Audio VAE + Vocoder loaded.");
        _output.WriteLine($"[M6 Real] Loaded in {loadMs} ms | DiT={pipe.ActiveBackend} ({pipe.DiT.GpuDeviceName}) ZeroCopyMmap={pipe.DiT.IsMetalZeroCopyMmapActive} | Conn={pipe.ConnectorsBackend} | Audio={pipe.AudioVocoderBackend} | VaeGpu={pipe.IsVideoVaeGpuIm2ColActive}");

        // 1. T2V (512x320, 2.0 s, 24 fps, 49 frames, 8-step distilled)
        const string t2vPrompt = "A cinematic close-up of a glowing cyan server rack in a dark modern data center with soft rain tapping against a glass window, gentle camera dolly in, realistic lighting, crisp mechanical fan hum and rain audio";
        var t2vOpts = new Ltx2GenerationOptions
        {
            Width = 512,
            Height = 320,
            DurationSec = 2.0f,
            Fps = 24,
            NumSteps = 8,
            Seed = 42,
            Upscale2x = false,
            UseDistilledSchedule = true,
            PromptTokenCount = 128,
            WeightPrecision = Ltx2WeightPrecision.Q4_K,
            DevicePreference = MediaDevicePreference.Metal
        };

        sw.Restart();
        VideoGenerationResult t2vRes = pipe.Generate(t2vPrompt, t2vOpts);
        long t2vTotalMs = sw.ElapsedMilliseconds;
        t2vRes.SaveMp4(Path.Combine(outDir, "m6_t2v.mp4"));
        t2vRes.SaveWav(Path.Combine(outDir, "m6_t2v.wav"));
        SaveAndLogFrames("T2V", "m6_t2v", t2vRes, outDir);
        LogAudio("T2V", t2vRes);
        _output.WriteLine($"[M6 T2V] LoadMs={loadMs} | GemmaMs={pipe.LastGemmaEncodeMilliseconds:F1} | ConnMs={pipe.LastConnectorsMilliseconds:F1} | EncodeMs={pipe.LastEncodeMilliseconds:F1} | DenoiseMs={pipe.LastDenoiseMilliseconds:F1} | VidDecMs={pipe.LastVideoDecodeMilliseconds:F1} | AudDecMs={pipe.LastAudioDecodeMilliseconds:F1} | DecodeMs={pipe.LastDecodeMilliseconds:F1} | TotalGenMs={t2vTotalMs} | WorkingSet={Environment.WorkingSet / 1048576.0:F1} MB");

        // 2. I2V (when input PNG provided)
        if (!string.IsNullOrWhiteSpace(inputPng) && File.Exists(inputPng))
        {
            var (rgb, inW, inH) = ImageDecoder.Load(inputPng);
            const string i2vPrompt = "Slow cinematic camera zoom into the glowing cyan server rack as LEDs pulse subtly and soft rain streaks down the dark glass window, crisp fan hum and gentle rain audio";
            var i2vOpts = new Ltx2GenerationOptions
            {
                Width = 512,
                Height = 320,
                DurationSec = 2.0f,
                Fps = 24,
                NumSteps = 8,
                Seed = 77,
                Upscale2x = false,
                UseDistilledSchedule = true,
                PromptTokenCount = 128,
                WeightPrecision = Ltx2WeightPrecision.Q4_K,
                DevicePreference = MediaDevicePreference.Metal,
                FirstFrameRgb = rgb,
                FirstFrameWidth = inW,
                FirstFrameHeight = inH,
                ConditioningStrength = 1.0f
            };

            sw.Restart();
            VideoGenerationResult i2vRes = pipe.Generate(i2vPrompt, i2vOpts);
            long i2vTotalMs = sw.ElapsedMilliseconds;
            i2vRes.SaveMp4(Path.Combine(outDir, "m6_i2v.mp4"));
            i2vRes.SaveWav(Path.Combine(outDir, "m6_i2v.wav"));
            SaveAndLogFrames("I2V", "m6_i2v", i2vRes, outDir);
            LogAudio("I2V", i2vRes);
            _output.WriteLine($"[M6 I2V] ImgEncMs={pipe.LastImageEncodeMilliseconds:F1} | GemmaMs={pipe.LastGemmaEncodeMilliseconds:F1} | ConnMs={pipe.LastConnectorsMilliseconds:F1} | EncodeMs={pipe.LastEncodeMilliseconds:F1} | DenoiseMs={pipe.LastDenoiseMilliseconds:F1} | VidDecMs={pipe.LastVideoDecodeMilliseconds:F1} | AudDecMs={pipe.LastAudioDecodeMilliseconds:F1} | DecodeMs={pipe.LastDecodeMilliseconds:F1} | TotalGenMs={i2vTotalMs} | WorkingSet={Environment.WorkingSet / 1048576.0:F1} MB");
        }
    }

    [Fact]
    public void RealVaeEncoder_MetalM6_ColdVsWarm_ZeroWiredLeak()
    {
        if (!OperatingSystem.IsMacOS() || !MetalContext.IsSupported)
        {
            _output.WriteLine("Skipping standalone M6 VAE encoder test (not macOS/Metal).");
            return;
        }
        string? ltxDir = Environment.GetEnvironmentVariable("GLACIER_LTX2_DIR");
        string? inputPng = Environment.GetEnvironmentVariable("GLACIER_LTX2_I2V_INPUT_PNG");
        if (string.IsNullOrWhiteSpace(ltxDir) || !Directory.Exists(Path.Combine(ltxDir, "vae")))
        {
            _output.WriteLine("Skipping standalone M6 VAE encoder test (GLACIER_LTX2_DIR/vae not set).");
            return;
        }

        byte[] rgb;
        int w, h;
        if (!string.IsNullOrWhiteSpace(inputPng) && File.Exists(inputPng))
        {
            (rgb, w, h) = ImageDecoder.Load(inputPng);
        }
        else
        {
            w = 512; h = 320;
            rgb = new byte[w * h * 3];
            for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i * 37) % 256);
        }

        var loadSw = Stopwatch.StartNew();
        using var enc = Ltx2RealVideoVaeEncoder.LoadFromDirectory(
            Path.Combine(ltxDir, "vae"),
            devicePreference: MediaDevicePreference.Metal);
        double loadMs = loadSw.Elapsed.TotalMilliseconds;
        Assert.True(enc.IsMetalAccelerated);
        Assert.Equal(0, enc.ActiveMetalWeightBuffers);

        var sw = Stopwatch.StartNew();
        var r1 = enc.EncodeImage(rgb, w, h);
        double coldMs = sw.Elapsed.TotalMilliseconds;
        Assert.Equal(0, enc.ActiveMetalWeightBuffers);

        sw.Restart();
        var r2 = enc.EncodeImage(rgb, w, h);
        double warmMs = sw.Elapsed.TotalMilliseconds;
        Assert.Equal(0, enc.ActiveMetalWeightBuffers);

        double cos = Cosine(r1.LatentTHWC, r2.LatentTHWC);
        Assert.True(cos >= 0.999999, $"Expected exact repeatable encoder output, got cos={cos}");
        _output.WriteLine($"[M6 RealVaeEnc] {w}x{h} | LoadQ8ParallelMs={loadMs:F1} | ColdMs={coldMs:F1} | WarmMs={warmMs:F1} | HostQ8Layers={enc.HostQuantizedWeightCount} ({enc.HostQuantizedWeightBytes / 1048576.0:F1} MiB) | ActiveWiredMtlBufs={enc.ActiveMetalWeightBuffers} | cos={cos:F8} | WorkingSet={Environment.WorkingSet / 1048576.0:F1} MB");
    }

    private void SaveAndLogFrames(string tag, string prefix, VideoGenerationResult res, string outDir)
    {
        int[] keyIdx = [0, res.Frames.Count / 2, res.Frames.Count - 1];
        foreach (int fi in keyIdx)
        {
            byte[] rgb = res.Frames[fi];
            string path = Path.Combine(outDir, $"{prefix}_frame_{fi:D2}.png");
            PngWriter.SavePng24(path, rgb, res.Width, res.Height);
            byte mn = 255, mx = 0;
            double sum = 0, sumSq = 0;
            for (int i = 0; i < rgb.Length; i++)
            {
                byte v = rgb[i];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += v;
                sumSq += (double)v * v;
            }
            double mean = sum / rgb.Length;
            double std = Math.Sqrt(Math.Max(0.0, sumSq / rgb.Length - mean * mean));
            _output.WriteLine($"[M6 {tag}] {prefix}_frame_{fi:D2}.png: min={mn} max={mx} mean={mean:F2} std={std:F2}");
            Assert.True(std > 2.0, $"[{tag}] Frame {fi} looks flat/degenerate (std={std:F2})");
        }
    }

    private void LogAudio(string tag, VideoGenerationResult res)
    {
        float[] pcm = res.AudioSamples ?? [];
        double sumSq = 0, peak = 0;
        for (int i = 0; i < pcm.Length; i++)
        {
            double a = Math.Abs(pcm[i]);
            if (a > peak) peak = a;
            sumSq += a * a;
        }
        double rms = pcm.Length > 0 ? Math.Sqrt(sumSq / pcm.Length) : 0;
        _output.WriteLine($"[M6 {tag}] Audio: samples={pcm.Length} sr={res.AudioSampleRate} ch={res.AudioChannels} rms={rms:F4} peak={peak:F4}");
        Assert.True(res.HasAudio && pcm.Length > 0 && peak > 1e-4);
    }

    private static MetalBufferSlice AllocCopy(MetalContext ctx, float[] data)
    {
        var s = ctx.AllocateSlice((nuint)((long)data.Length * sizeof(float)));
        data.AsSpan().CopyTo(new Span<float>((void*)s.ContentsPtr, data.Length));
        return s;
    }

    private static float[] MakeRamp(int count, float scale, float phase = 0f)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = MathF.Sin((i + 1) * 0.37f + phase) * scale;
        return arr;
    }

    private static void AttentionCpu(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, Span<float> dst, int heads, int headDim, int qTokens, int kvTokens, float scale)
    {
        int dim = heads * headDim;
        var scores = new float[kvTokens];
        for (int qt = 0; qt < qTokens; qt++)
        {
            for (int h = 0; h < heads; h++)
            {
                int qh = qt * dim + h * headDim;
                float maxScore = float.NegativeInfinity;
                for (int kt = 0; kt < kvTokens; kt++)
                {
                    int kh = kt * dim + h * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qh + d] * k[kh + d];
                    float s = dot * scale;
                    scores[kt] = s;
                    if (s > maxScore) maxScore = s;
                }
                float sumExp = 0f;
                for (int kt = 0; kt < kvTokens; kt++) { float e = MathF.Exp(scores[kt] - maxScore); scores[kt] = e; sumExp += e; }
                float inv = sumExp > 0f ? 1f / sumExp : 0f;
                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0f;
                    for (int kt = 0; kt < kvTokens; kt++) acc += scores[kt] * v[kt * dim + h * headDim + d];
                    dst[qh + d] = acc * inv;
                }
            }
        }
    }

    private static int ReflectIndex(int idx, int size)
    {
        if (size <= 1) return 0;
        if (idx < 0) return Math.Min(size - 1, -idx);
        if (idx >= size) return Math.Max(0, 2 * (size - 1) - idx);
        return idx;
    }

    private static float[] Conv3dCpu(float[] x, float[] w, float[] bias, float[]? residual, int inC, int outC, int t, int h, int ww, bool causal, bool reflect)
    {
        int hw = h * ww, totalN = t * hw, kCols = inC * 27;
        var y = new float[outC * totalN];
        for (int oc = 0; oc < outC; oc++)
        {
            for (int ti = 0; ti < t; ti++)
            {
                for (int yi = 0; yi < h; yi++)
                {
                    for (int xi = 0; xi < ww; xi++)
                    {
                        float sum = bias[oc];
                        int k = 0;
                        for (int ic = 0; ic < inC; ic++)
                        {
                            for (int kt = -1; kt <= 1; kt++)
                            {
                                int it = causal ? Math.Max(0, ti + kt - 1) : Math.Clamp(ti + kt, 0, t - 1);
                                for (int ky = -1; ky <= 1; ky++)
                                {
                                    for (int kx = -1; kx <= 1; kx++)
                                    {
                                        int iy = yi + ky, ix = xi + kx;
                                        float xv;
                                        if (reflect)
                                        {
                                            iy = ReflectIndex(iy, h);
                                            ix = ReflectIndex(ix, ww);
                                            xv = x[(ic * t + it) * hw + iy * ww + ix];
                                        }
                                        else if (iy < 0 || iy >= h || ix < 0 || ix >= ww)
                                            xv = 0f;
                                        else
                                            xv = x[(ic * t + it) * hw + iy * ww + ix];
                                        sum += xv * w[oc * kCols + k++];
                                    }
                                }
                            }
                        }
                        int outIdx = (oc * t + ti) * hw + yi * ww + xi;
                        if (residual != null) sum += residual[outIdx];
                        y[outIdx] = sum;
                    }
                }
            }
        }
        return y;
    }

    private static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / Math.Max(1e-12, Math.Sqrt(na * nb));
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++)
            m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }
}
