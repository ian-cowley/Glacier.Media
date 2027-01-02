namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Inference.Gpu;
using Glacier.Media.Video.Ltx2;
using Glacier.Media.Video.Wan;
using Xunit;
using Xunit.Abstractions;

public unsafe sealed class WanMetalParityTests
{
    private readonly ITestOutputHelper _output;

    public WanMetalParityTests(ITestOutputHelper output) => _output = output;

    private static bool IsMetalHost => OperatingSystem.IsMacOS() && MetalContext.IsSupported;

    private static (double Cosine, float MaxAbsErr) ComputeStats(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, ne = 0, na = 0;
        float maxErr = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(expected[i]) && float.IsFinite(actual[i]), $"Non-finite value at index {i}: exp={expected[i]} act={actual[i]}");
            double e = expected[i], a = actual[i];
            dot += e * a;
            ne += e * e;
            na += a * a;
            float d = MathF.Abs(expected[i] - actual[i]);
            if (d > maxErr) maxErr = d;
        }
        double cos = (ne == 0 && na == 0) ? 1.0 : dot / (Math.Sqrt(ne) * Math.Sqrt(na) + 1e-12);
        return (cos, maxErr);
    }

    private void AssertParity(string name, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, double minCos = 0.9995, float maxErr = 5e-2f)
    {
        var (cos, err) = ComputeStats(expected, actual);
        _output.WriteLine($"[PARITY] {name}: cos={cos:F6}, maxAbsErr={err:E3}");
        Assert.True(cos >= minCos, $"{name} cosine {cos:F6} < {minCos:F6}");
        Assert.True(err <= maxErr, $"{name} maxAbsErr {err:E3} > {maxErr:E3}");
    }

    [Fact]
    public void WanMetalKernels_CoreOps_CpuVsMetal_Parity()
    {
        if (!IsMetalHost)
        {
            _output.WriteLine("Skipping live Metal test (not macOS Metal host).");
            return;
        }

        using var ctx = new MetalContext(0);
        using var wan = new WanMetalKernels(ctx);
        _output.WriteLine($"[MEM] {ctx.GetMemoryTelemetrySummary()}");

        var rng = new Random(123);
        float[] Rand(int n, float s = 0.5f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }

        const int seqLen = 64, refLen = 32, nHeads = 4, headDim = 128, dim = nHeads * headDim;
        float scale = 1.0f / MathF.Sqrt(headDim);

        var q = Rand(seqLen * dim);
        var k = Rand(seqLen * dim);
        var v = Rand(seqLen * dim);
        var masks = new float[3 * refLen];
        for (int r = 0; r < refLen; r++)
        {
            if (r < 12) masks[r] = 1f;
            else if (r >= 20) masks[refLen + r] = 1f;
            else masks[2 * refLen + r] = 1f;
        }
        var invSums = new float[] { 1f / 12f, 1f / 12f, 1f / 8f, 0f };

        // CPU references
        var refMapCpu = WanInfiniteTalkDiT.ComputeRefAttnMapCpu(q, k, masks, seqLen, refLen, nHeads, headDim, 3, scale);
        var posCpu = WanInfiniteTalkDiT.ComputeLRoPEPositionsCpu(refMapCpu, seqLen, 0f, 4f, 20f, 24f, 12f);
        var qRopeCpu = (float[])q.Clone();
        WanInfiniteTalkDiT.Apply1DRoPEInPlace(qRopeCpu, posCpu, seqLen, nHeads, headDim, seqLen, 10000f);

        var attnCpu = new float[seqLen * dim];
        for (int h = 0; h < nHeads; h++)
        {
            for (int qt = 0; qt < seqLen; qt++)
            {
                int qOff = (qt * nHeads + h) * headDim;
                float m = float.NegativeInfinity;
                var sc = new float[seqLen];
                for (int kt = 0; kt < seqLen; kt++)
                {
                    int kOff = (kt * nHeads + h) * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
                    sc[kt] = dot * scale;
                    if (sc[kt] > m) m = sc[kt];
                }
                float sum = 0f;
                for (int kt = 0; kt < seqLen; kt++) { sc[kt] = MathF.Exp(sc[kt] - m); sum += sc[kt]; }
                float inv = 1f / sum;
                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0f;
                    for (int kt = 0; kt < seqLen; kt++) acc += sc[kt] * v[(kt * nHeads + h) * headDim + d];
                    attnCpu[qOff + d] = acc * inv;
                }
            }
        }

        // Upload & run on Metal
        MetalBufferSlice dQ = ctx.AllocateSlice((nuint)(q.Length * sizeof(float)));
        MetalBufferSlice dK = ctx.AllocateSlice((nuint)(k.Length * sizeof(float)));
        MetalBufferSlice dV = ctx.AllocateSlice((nuint)(v.Length * sizeof(float)));
        MetalBufferSlice dQ16 = ctx.AllocateSlice((nuint)(q.Length * sizeof(ushort)));
        MetalBufferSlice dK16 = ctx.AllocateSlice((nuint)(k.Length * sizeof(ushort)));
        MetalBufferSlice dV16 = ctx.AllocateSlice((nuint)(v.Length * sizeof(ushort)));
        MetalBufferSlice dMasks = ctx.AllocateSlice((nuint)(masks.Length * sizeof(float)));
        MetalBufferSlice dInv = ctx.AllocateSlice(4 * sizeof(float));
        MetalBufferSlice dMap = ctx.AllocateSlice((nuint)(refMapCpu.Length * sizeof(float)));
        MetalBufferSlice dPos = ctx.AllocateSlice((nuint)(seqLen * sizeof(float)));
        MetalBufferSlice dOut = ctx.AllocateSlice((nuint)(attnCpu.Length * sizeof(float)));
        MetalBufferSlice dOutCross = ctx.AllocateSlice((nuint)(attnCpu.Length * sizeof(float)));
        MetalBufferSlice dQMeans = ctx.AllocateSlice((nuint)(nHeads * 2 * headDim * sizeof(float)));
        MetalBufferSlice dKMeans = ctx.AllocateSlice((nuint)(nHeads * 2 * headDim * sizeof(float)));
        MetalBufferSlice dSpMask = ctx.AllocateSlice((nuint)(nHeads * 2 * sizeof(uint)));
        MetalBufferSlice dOutSp = ctx.AllocateSlice((nuint)(attnCpu.Length * sizeof(float)));

        try
        {
            q.AsSpan().CopyTo(new Span<float>((void*)dQ.ContentsPtr, q.Length));
            k.AsSpan().CopyTo(new Span<float>((void*)dK.ContentsPtr, k.Length));
            v.AsSpan().CopyTo(new Span<float>((void*)dV.ContentsPtr, v.Length));
            masks.AsSpan().CopyTo(new Span<float>((void*)dMasks.ContentsPtr, masks.Length));
            invSums.AsSpan().CopyTo(new Span<float>((void*)dInv.ContentsPtr, 4));

            ctx.BeginBatch();
            wan.FloatToHalf(dQ, dQ16, q.Length);
            wan.FloatToHalf(dK, dK16, k.Length);
            wan.FloatToHalf(dV, dV16, v.Length);
            wan.Zero(dMap, refMapCpu.Length);
            wan.RefAttnMapF16(dQ16, dK16, dMasks, dInv, dMap, seqLen, refLen, nHeads, headDim, 3, scale);
            wan.LRoPEPosFromMap(dMap, dPos, seqLen, 0f, 4f, 20f, 24f, 12f);
            wan.Rope1DPositions(dQ, dPos, seqLen, nHeads, headDim, seqLen, 10000f);
            wan.AttentionBiFlashF16(dQ16, dK16, dV16, dOut, nHeads, headDim, seqLen, scale);
            wan.AttentionCrossFlashF16(dQ16, dK16, dV16, dOutCross, nHeads, headDim, seqLen, seqLen, 1, scale);
            wan.SpargeBlockMeansF16(dQ16, dQMeans, nHeads, seqLen, headDim, 32);
            wan.SpargeBlockMeansF16(dK16, dKMeans, nHeads, seqLen, headDim, 32);
            wan.SpargeBuildTileMask(dQMeans, dKMeans, dSpMask, nHeads, 2, 2, headDim, scale, 5.0f, 2);
            wan.AttentionBiFlashF16(dQ16, dK16, dV16, dOutSp, nHeads, headDim, seqLen, scale, dSpMask);
            ctx.EndBatchAndWait();

            AssertParity("RefAttnMapF16", refMapCpu, new Span<float>((void*)dMap.ContentsPtr, refMapCpu.Length), 0.9995, 5e-3f);
            AssertParity("LRoPEPosFromMap", posCpu, new Span<float>((void*)dPos.ContentsPtr, seqLen), 0.9995, 2e-2f);
            AssertParity("Rope1DPositions", qRopeCpu, new Span<float>((void*)dQ.ContentsPtr, q.Length), 0.9995, 2e-2f);
            AssertParity("AttnBiFlashF16", attnCpu, new Span<float>((void*)dOut.ContentsPtr, attnCpu.Length), 0.9998, 5e-3f);
            AssertParity("AttnCrossFlashF16", attnCpu, new Span<float>((void*)dOutCross.ContentsPtr, attnCpu.Length), 0.9998, 5e-3f);
            AssertParity("AttnBiFlashF16_Sparge", attnCpu, new Span<float>((void*)dOutSp.ContentsPtr, attnCpu.Length), 0.9998, 5e-3f);
        }
        finally
        {
            ctx.FreeDevice(dOutSp.ContentsPtr); ctx.FreeDevice(dSpMask.ContentsPtr);
            ctx.FreeDevice(dKMeans.ContentsPtr); ctx.FreeDevice(dQMeans.ContentsPtr);
            ctx.FreeDevice(dOutCross.ContentsPtr); ctx.FreeDevice(dOut.ContentsPtr);
            ctx.FreeDevice(dPos.ContentsPtr); ctx.FreeDevice(dMap.ContentsPtr);
            ctx.FreeDevice(dInv.ContentsPtr); ctx.FreeDevice(dMasks.ContentsPtr);
            ctx.FreeDevice(dV16.ContentsPtr); ctx.FreeDevice(dK16.ContentsPtr); ctx.FreeDevice(dQ16.ContentsPtr);
            ctx.FreeDevice(dV.ContentsPtr); ctx.FreeDevice(dK.ContentsPtr); ctx.FreeDevice(dQ.ContentsPtr);
        }
    }

    [Fact]
    public void WanInfiniteTalkDiT_Synthetic_TwoSpeakerLRoPE_And_Lora_CpuVsMetal_Parity()
    {
        if (!IsMetalHost)
        {
            _output.WriteLine("Skipping live Metal test (not macOS Metal host).");
            return;
        }

        var cfg = new WanInfiniteTalkConfig
        {
            Dim = 256,
            FfnDim = 512,
            NumHeads = 2,
            NumLayers = 2,
            InChannels = 36,
            OutChannels = 16,
            TextDim = 64,
            TextLen = 8,
            ClipDim = 64,
            ClipSeqLen = 6,
            FreqDim = 32,
            AudioWindow = 5,
            AudioVaeScale = 4,
            AudioLayers = 2,
            AudioChannels = 16,
            AudioMidDim = 64,
            AudioOutDim = 64,
            AudioContextTokens = 8,
        };

        const int latentT = 2, latentH = 8, latentW = 8;
        const int tokenH = 4, tokenW = 4, spatial = 16;
        var rng = new Random(77);
        float[] Rand(int n, float s = 0.4f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }

        var xNoisy = Rand(latentT * 16 * latentH * latentW);
        var yCond = Rand(latentT * 20 * latentH * latentW);
        var txt = Rand(cfg.TextLen * cfg.TextDim);
        var clip = Rand(cfg.ClipSeqLen * cfg.ClipDim);
        int aFirstLen = cfg.AudioWindow * cfg.AudioLayers * cfg.AudioChannels;
        int aLatterLen = (latentT - 1) * cfg.AudioSeqLenLatter * cfg.AudioLayers * cfg.AudioChannels;
        var a1First = Rand(aFirstLen);
        var a1Latter = Rand(aLatterLen);
        var a2First = Rand(aFirstLen);
        var a2Latter = Rand(aLatterLen);

        var refMasks = new float[3 * spatial];
        for (int th = 0; th < tokenH; th++)
            for (int tw = 0; tw < tokenW; tw++)
                refMasks[(tw < 2 ? 0 : spatial) + th * tokenW + tw] = 1f;

        using var cpu = WanInfiniteTalkDiT.CreateSynthetic(cfg, loraRank: 16, loraScale: 1.0f, seed: 31, MediaDevicePreference.Cpu);
        using var mtl = WanInfiniteTalkDiT.CreateSynthetic(cfg, loraRank: 16, loraScale: 1.0f, seed: 31, MediaDevicePreference.Metal);
        Assert.Equal("Metal", mtl.ActiveBackend);

        var outCpu = cpu.Forward(xNoisy, yCond, 500f, txt, cfg.TextLen, clip, [a1First, a2First], [a1Latter, a2Latter], refMasks, latentT, latentH, latentW);
        var outMtl = mtl.Forward(xNoisy, yCond, 500f, txt, cfg.TextLen, clip, [a1First, a2First], [a1Latter, a2Latter], refMasks, latentT, latentH, latentW);
        AssertParity("WanInfiniteTalkDiT_Metal(lora=1.0)", outCpu, outMtl, minCos: 0.9995, maxErr: 5e-2f);
        mtl.ReleaseGpuBuffers();
    }

    [Fact]
    public void WanAudioDiT_SingleAndMultiSpeaker_CpuVsMetal_Parity()
    {
        if (!IsMetalHost)
        {
            _output.WriteLine("Skipping live Metal test (not macOS Metal host).");
            return;
        }

        const int latentT = 2, latentH = 4, latentW = 4;
        const int txtLen = 8, spatial = 4;
        var rng = new Random(99);
        float[] Rand(int n, float s = 0.35f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }

        var xNoisy = Rand(latentT * 16 * latentH * latentW);
        var yCond = Rand(latentT * 20 * latentH * latentW);
        var txt = Rand(txtLen * WanAudioDiT.TextDim);
        var clip = Rand(WanAudioDiT.ClipSeqLen * WanAudioDiT.ClipDim);
        var aFirst = Rand(WanAudioDiT.AudioSeqLenFirst * WanAudioDiT.AudioLayers * WanAudioDiT.AudioChannels);
        var aLatter = Rand((latentT - 1) * WanAudioDiT.AudioSeqLenLatter * WanAudioDiT.AudioLayers * WanAudioDiT.AudioChannels);
        var a2First = Rand(aFirst.Length);
        var a2Latter = Rand(aLatter.Length);

        using var cpu = WanAudioDiT.CreateSynthetic(dim: 256, ffnDim: 512, numHeads: 2, numLayers: 1, devicePreference: MediaDevicePreference.Cpu);
        using var mtl = WanAudioDiT.CreateSynthetic(dim: 256, ffnDim: 512, numHeads: 2, numLayers: 1, devicePreference: MediaDevicePreference.Metal);
        Assert.Equal("Metal", mtl.ActiveBackend);

        var singleCpu = cpu.Forward(xNoisy, yCond, 500f, txt, txtLen, clip, aFirst, aLatter, latentT, latentH, latentW, audioScale: 1.0f);
        var singleMtl = mtl.Forward(xNoisy, yCond, 500f, txt, txtLen, clip, aFirst, aLatter, latentT, latentH, latentW, audioScale: 1.0f);
        AssertParity("WanAudioDiT_Single_Metal", singleCpu, singleMtl, minCos: 0.9995, maxErr: 5e-2f);

        var mask1 = new float[spatial]; var mask2 = new float[spatial];
        mask1[0] = 1f; mask1[1] = 1f; mask2[2] = 1f; mask2[3] = 1f;
        var spks = new[]
        {
            new SpeakerAudioCondition(aFirst, aLatter, mask1),
            new SpeakerAudioCondition(a2First, a2Latter, mask2)
        };
        var multiCpu = cpu.ForwardMultiSpeaker(xNoisy, yCond, 500f, txt, txtLen, clip, spks, latentT, latentH, latentW, audioScale: 1.0f);
        var multiMtl = mtl.ForwardMultiSpeaker(xNoisy, yCond, 500f, txt, txtLen, clip, spks, latentT, latentH, latentW, audioScale: 1.0f);
        AssertParity("WanAudioDiT_Multi_Metal", multiCpu, multiMtl, minCos: 0.9995, maxErr: 5e-2f);
    }

    [Fact]
    public void Wan3DVae_DecoderAndEncoder_CpuVsMetal_Parity()
    {
        if (!IsMetalHost)
        {
            _output.WriteLine("Skipping live Metal test (not macOS Metal host).");
            return;
        }

        string tmpDec = Path.Combine(Path.GetTempPath(), $"wan_dec_mtl_{Guid.NewGuid():N}.safetensors");
        string tmpEnc = Path.Combine(Path.GetTempPath(), $"wan_enc_mtl_{Guid.NewGuid():N}.safetensors");
        try
        {
            EchoMimicV3Tests.WriteSyntheticWanVaeSafetensors(tmpDec, includeEncoder: false, includeDecoder: true);
            using (var cpu = Wan3DVaeDecoder.Open(tmpDec, MediaDevicePreference.Cpu))
            using (var mtl = Wan3DVaeDecoder.Open(tmpDec, MediaDevicePreference.Metal))
            {
                Assert.Equal("Metal", mtl.ActiveBackend);
                const int tLat = 2, targetFrames = 5, lH = 4, lW = 4;
                var rng = new Random(314);
                var lat = new float[tLat * 16 * lH * lW];
                for (int i = 0; i < lat.Length; i++) lat[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;

                var cFrames = cpu.DecodeVideo(lat, tLat, targetFrames, lH, lW);
                var mFrames = mtl.DecodeVideo(lat, tLat, targetFrames, lH, lW);
                Assert.Equal(targetFrames, mFrames.Count);
                int maxDiff = 0;
                double mae = 0;
                long total = 0;
                for (int f = 0; f < targetFrames; f++)
                {
                    for (int i = 0; i < cFrames[f].Length; i++)
                    {
                        int d = Math.Abs(cFrames[f][i] - mFrames[f][i]);
                        if (d > maxDiff) maxDiff = d;
                        mae += d;
                        total++;
                    }
                }
                mae /= total;
                _output.WriteLine($"[PARITY] Wan3DVaeDecoder_Metal: maxByteDiff={maxDiff}, mae={mae:F4}");
                Assert.True(maxDiff <= 2, $"Wan3DVaeDecoder Metal maxByteDiff={maxDiff}");
            }

            EchoMimicV3Tests.WriteSyntheticWanVaeSafetensors(tmpEnc, includeEncoder: true, includeDecoder: false);
            using (var cpu = Wan3DVaeEncoder.Open(tmpEnc, MediaDevicePreference.Cpu))
            using (var mtl = Wan3DVaeEncoder.Open(tmpEnc, MediaDevicePreference.Metal))
            {
                Assert.Equal("Metal", mtl.ActiveBackend);
                const int w = 32, h = 32, frames = 5;
                var rng = new Random(271);
                var planar = new List<float[]>(frames);
                for (int f = 0; f < frames; f++)
                {
                    var p = new float[3 * w * h];
                    for (int i = 0; i < p.Length; i++) p[i] = (float)(rng.NextDouble() * 2 - 1);
                    planar.Add(p);
                }
                float[] refLat = cpu.EncodePlanarVideo(planar, w, h, out int tRef, out int hRef, out int wRef);
                float[] mtlLat = mtl.EncodePlanarVideo(planar, w, h, out int tMtl, out int hMtl, out int wMtl);
                Assert.Equal((tRef, hRef, wRef), (tMtl, hMtl, wMtl));
                AssertParity("Wan3DVaeEncoder_Metal", refLat, mtlLat, minCos: 0.9995, maxErr: 5e-2f);
            }
        }
        finally
        {
            if (File.Exists(tmpDec)) File.Delete(tmpDec);
            if (File.Exists(tmpEnc)) File.Delete(tmpEnc);
        }
    }

    [Fact]
    public void Ltx2MetalKernels_FlashAttnPvSkip_CpuVsMetal_Parity()
    {
        if (!IsMetalHost)
        {
            _output.WriteLine("Skipping live Metal test (not macOS Metal host).");
            return;
        }

        using var ctx = new MetalContext(0);
        using var ltx = new Ltx2MetalKernels(ctx);
        const int nHeads = 2, headDim = 128, qLen = 64, kvLen = 128;
        float scale = 1.0f / MathF.Sqrt(headDim);
        var rng = new Random(555);
        float[] Rand(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * 1.2f; return a; }
        var q = Rand(qLen * nHeads * headDim);
        var k = Rand(kvLen * nHeads * headDim);
        var v = Rand(kvLen * nHeads * headDim);
        // Inject sharp outlier on token 0 to exercise PV-skip path cleanly
        for (int h = 0; h < nHeads; h++)
        {
            for (int d = 0; d < headDim; d++) { q[h * headDim + d] = 2.0f; k[h * headDim + d] = 2.0f; }
        }

        var cpuO = new float[q.Length];
        for (int h = 0; h < nHeads; h++)
        {
            for (int qt = 0; qt < qLen; qt++)
            {
                int qOff = (qt * nHeads + h) * headDim;
                float m = float.NegativeInfinity;
                var sc = new float[kvLen];
                for (int kt = 0; kt < kvLen; kt++)
                {
                    int kOff = (kt * nHeads + h) * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
                    sc[kt] = dot * scale;
                    if (sc[kt] > m) m = sc[kt];
                }
                float sum = 0f;
                for (int kt = 0; kt < kvLen; kt++) { sc[kt] = MathF.Exp(sc[kt] - m); sum += sc[kt]; }
                float inv = 1f / sum;
                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0f;
                    for (int kt = 0; kt < kvLen; kt++) acc += sc[kt] * v[(kt * nHeads + h) * headDim + d];
                    cpuO[qOff + d] = acc * inv;
                }
            }
        }

        MetalBufferSlice dQ = ctx.AllocateSlice((nuint)(q.Length * sizeof(float)));
        MetalBufferSlice dK = ctx.AllocateSlice((nuint)(k.Length * sizeof(float)));
        MetalBufferSlice dV = ctx.AllocateSlice((nuint)(v.Length * sizeof(float)));
        MetalBufferSlice dO = ctx.AllocateSlice((nuint)(cpuO.Length * sizeof(float)));
        try
        {
            q.AsSpan().CopyTo(new Span<float>((void*)dQ.ContentsPtr, q.Length));
            k.AsSpan().CopyTo(new Span<float>((void*)dK.ContentsPtr, k.Length));
            v.AsSpan().CopyTo(new Span<float>((void*)dV.ContentsPtr, v.Length));
            ctx.BeginBatch();
            ltx.AttentionFlash(dQ, dK, dV, dO, nHeads, headDim, qLen, kvLen, scale);
            ctx.EndBatchAndWait();
            AssertParity("Ltx2_AttnFlash_PvSkip", cpuO, new Span<float>((void*)dO.ContentsPtr, cpuO.Length), minCos: 0.9998, maxErr: 5e-3f);
        }
        finally
        {
            ctx.FreeDevice(dO.ContentsPtr); ctx.FreeDevice(dV.ContentsPtr);
            ctx.FreeDevice(dK.ContentsPtr); ctx.FreeDevice(dQ.ContentsPtr);
        }
    }
}
