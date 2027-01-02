namespace Glacier.Media.Tests;

using System;
using Glacier.Media.Video.Wan;
using Xunit;
using Xunit.Abstractions;

public unsafe sealed class InfiniteTalkTests
{
    private readonly ITestOutputHelper _output;

    public InfiniteTalkTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void InfiniteTalk_RefAttnMapAndLRoPE_CpuVsGpu_Parity()
    {
        using var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda);
        if (gpu == null)
        {
            _output.WriteLine("CUDA unavailable; skipping GPU parity test.");
            return;
        }

        IntPtr fnRefMap = gpu.GetFunction("infinitetalk_ref_attn_map_f16");
        IntPtr fnPos = gpu.GetFunction("infinitetalk_lrope_pos_from_map");
        IntPtr fnRope1D = gpu.GetFunction("rope_1d_positions_f32");

        const int seqLen = 96;
        const int refLen = 32;
        const int nHeads = 4;
        const int headDim = 128;
        const int classNum = 3;
        float scale = 1.0f / MathF.Sqrt(headDim);

        var rng = new Random(42);
        var q = new float[seqLen * nHeads * headDim];
        var k = new float[seqLen * nHeads * headDim];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1) * 0.6f;
        for (int i = 0; i < k.Length; i++) k[i] = (float)(rng.NextDouble() * 2 - 1) * 0.6f;

        var masks = new float[classNum * refLen];
        for (int r = 0; r < refLen; r++)
        {
            if (r < 12) masks[r] = 1f;
            else if (r >= 20) masks[refLen + r] = 1f;
            else masks[2 * refLen + r] = 1f;
        }
        var invSums = new float[4] { 1f / 12f, 1f / 12f, 1f / 8f, 0f };

        // CPU reference
        var refMapCpu = WanInfiniteTalkDiT.ComputeRefAttnMapCpu(q, k, masks, seqLen, refLen, nHeads, headDim, classNum, scale);
        var posCpu = WanInfiniteTalkDiT.ComputeLRoPEPositionsCpu(refMapCpu, seqLen, 0f, 4f, 20f, 24f, 12f);
        var qRopeCpu = (float[])q.Clone();
        WanInfiniteTalkDiT.Apply1DRoPEInPlace(qRopeCpu, posCpu, seqLen, nHeads, headDim, seqLen, 10000f);

        // GPU execution
        IntPtr dQ = gpu.AllocateDevice((nuint)(q.Length * sizeof(float)));
        IntPtr dK = gpu.AllocateDevice((nuint)(k.Length * sizeof(float)));
        IntPtr dQ16 = gpu.AllocateDevice((nuint)(q.Length * sizeof(ushort)));
        IntPtr dK16 = gpu.AllocateDevice((nuint)(k.Length * sizeof(ushort)));
        IntPtr dMasks = gpu.AllocateDevice((nuint)(masks.Length * sizeof(float)));
        IntPtr dInv = gpu.AllocateDevice(4 * sizeof(float));
        IntPtr dOutMap = gpu.AllocateDevice((nuint)(refMapCpu.Length * sizeof(float)));
        IntPtr dOutPos = gpu.AllocateDevice((nuint)(seqLen * sizeof(float)));
        try
        {
            fixed (float* pq = q) gpu.CopyToDevice(dQ, (IntPtr)pq, (nuint)(q.Length * sizeof(float)));
            fixed (float* pk = k) gpu.CopyToDevice(dK, (IntPtr)pk, (nuint)(k.Length * sizeof(float)));
            fixed (float* pm = masks) gpu.CopyToDevice(dMasks, (IntPtr)pm, (nuint)(masks.Length * sizeof(float)));
            fixed (float* pi = invSums) gpu.CopyToDevice(dInv, (IntPtr)pi, 4 * sizeof(float));

            gpu.CastF32ToF16(dQ, dQ16, q.Length);
            gpu.CastF32ToF16(dK, dK16, k.Length);
            gpu.MemsetZero(dOutMap, (nuint)(refMapCpu.Length * sizeof(float)));

            int sl = seqLen, rl = refLen, nh = nHeads, hd = headDim, cn = classNum;
            float sc = scale;
            void** argsMap = stackalloc void*[11];
            argsMap[0] = &dQ16; argsMap[1] = &dK16; argsMap[2] = &dMasks; argsMap[3] = &dInv; argsMap[4] = &dOutMap;
            argsMap[5] = &sl; argsMap[6] = &rl; argsMap[7] = &nh; argsMap[8] = &hd; argsMap[9] = &cn; argsMap[10] = &sc;
            gpu.LaunchKernel(fnRefMap, (uint)nHeads, (uint)((seqLen + 127) / 128), 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsMap, "ref_attn_map");

            float h1Min = 0f, h1Max = 4f, h2Min = 20f, h2Max = 24f, bak = 12f;
            void** argsPos = stackalloc void*[8];
            argsPos[0] = &dOutMap; argsPos[1] = &dOutPos; argsPos[2] = &sl;
            argsPos[3] = &h1Min; argsPos[4] = &h1Max; argsPos[5] = &h2Min; argsPos[6] = &h2Max; argsPos[7] = &bak;
            gpu.LaunchKernel(fnPos, 1, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)argsPos, "lrope_pos");

            int pl = seqLen; float theta = 10000f;
            void** argsRope = stackalloc void*[7];
            argsRope[0] = &dQ; argsRope[1] = &dOutPos; argsRope[2] = &sl; argsRope[3] = &nh; argsRope[4] = &hd; argsRope[5] = &pl; argsRope[6] = &theta;
            gpu.LaunchKernel(fnRope1D, (uint)seqLen, (uint)nHeads, 1, (uint)(headDim / 2), 1, 1, 0, IntPtr.Zero, (IntPtr)argsRope, "rope_1d");
            gpu.Synchronize();

            var mapGpu = new float[refMapCpu.Length];
            var posGpu = new float[seqLen];
            var qRopeGpu = new float[q.Length];
            fixed (float* p = mapGpu) gpu.CopyToHost((IntPtr)p, dOutMap, (nuint)(mapGpu.Length * sizeof(float)));
            fixed (float* p = posGpu) gpu.CopyToHost((IntPtr)p, dOutPos, (nuint)(posGpu.Length * sizeof(float)));
            fixed (float* p = qRopeGpu) gpu.CopyToHost((IntPtr)p, dQ, (nuint)(qRopeGpu.Length * sizeof(float)));

            AssertParity("RefAttnMap", refMapCpu, mapGpu, maxErrLimit: 5e-3f, minCosine: 0.9995);
            AssertParity("LRoPEPos", posCpu, posGpu, maxErrLimit: 1e-2f, minCosine: 0.9995);
            AssertParity("RoPE1D", qRopeCpu, qRopeGpu, maxErrLimit: 5e-3f, minCosine: 0.9995);
        }
        finally
        {
            gpu.FreeDevice(dQ); gpu.FreeDevice(dK); gpu.FreeDevice(dQ16); gpu.FreeDevice(dK16);
            gpu.FreeDevice(dMasks); gpu.FreeDevice(dInv); gpu.FreeDevice(dOutMap); gpu.FreeDevice(dOutPos);
        }
    }

    [Theory]
    [InlineData(1, 64, 48)]
    [InlineData(5, 36, 64)]
    public void InfiniteTalk_FlashCrossAttnF16_Batched_CpuVsGpu_Parity(int numBatches, int numQ, int numKv)
    {
        using var gpu = MediaGpuRuntime.TryAcquire(MediaDevicePreference.Cuda);
        if (gpu == null) return;

        IntPtr fnCross = gpu.GetFunction("attention_cross_flash_f16_batch");
        const int nHeads = 4;
        const int headDim = 128;
        float scale = 1.0f / MathF.Sqrt(headDim);

        var rng = new Random(123 + numBatches);
        var q = new float[numBatches * numQ * nHeads * headDim];
        var k = new float[numBatches * numKv * nHeads * headDim];
        var v = new float[numBatches * numKv * nHeads * headDim];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;
        for (int i = 0; i < k.Length; i++) k[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;
        for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;

        var oCpu = new float[q.Length];
        for (int b = 0; b < numBatches; b++)
        {
            int qB = b * numQ * nHeads * headDim;
            int kvB = b * numKv * nHeads * headDim;
            for (int h = 0; h < nHeads; h++)
            {
                for (int qt = 0; qt < numQ; qt++)
                {
                    var scores = new float[numKv];
                    float maxS = float.NegativeInfinity;
                    int qOff = qB + (qt * nHeads + h) * headDim;
                    for (int kt = 0; kt < numKv; kt++)
                    {
                        int kOff = kvB + (kt * nHeads + h) * headDim;
                        float dot = 0f;
                        for (int d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
                        scores[kt] = dot * scale;
                        if (scores[kt] > maxS) maxS = scores[kt];
                    }
                    float sumE = 0f;
                    for (int kt = 0; kt < numKv; kt++) { scores[kt] = MathF.Exp(scores[kt] - maxS); sumE += scores[kt]; }
                    float inv = 1f / sumE;
                    for (int d = 0; d < headDim; d++)
                    {
                        float acc = 0f;
                        for (int kt = 0; kt < numKv; kt++) acc += scores[kt] * v[kvB + (kt * nHeads + h) * headDim + d];
                        oCpu[qOff + d] = acc * inv;
                    }
                }
            }
        }

        IntPtr dQ = gpu.AllocateDevice((nuint)(q.Length * sizeof(float)));
        IntPtr dK = gpu.AllocateDevice((nuint)(k.Length * sizeof(float)));
        IntPtr dV = gpu.AllocateDevice((nuint)(v.Length * sizeof(float)));
        IntPtr dQ16 = gpu.AllocateDevice((nuint)(q.Length * sizeof(ushort)));
        IntPtr dK16 = gpu.AllocateDevice((nuint)(k.Length * sizeof(ushort)));
        IntPtr dV16 = gpu.AllocateDevice((nuint)(v.Length * sizeof(ushort)));
        IntPtr dO = gpu.AllocateDevice((nuint)(q.Length * sizeof(float)));
        try
        {
            fixed (float* p = q) gpu.CopyToDevice(dQ, (IntPtr)p, (nuint)(q.Length * sizeof(float)));
            fixed (float* p = k) gpu.CopyToDevice(dK, (IntPtr)p, (nuint)(k.Length * sizeof(float)));
            fixed (float* p = v) gpu.CopyToDevice(dV, (IntPtr)p, (nuint)(v.Length * sizeof(float)));
            gpu.CastF32ToF16(dQ, dQ16, q.Length);
            gpu.CastF32ToF16(dK, dK16, k.Length);
            gpu.CastF32ToF16(dV, dV16, v.Length);

            int nh = nHeads, hd = headDim, nq = numQ, nkv = numKv, nb = numBatches; float sc = scale;
            void** args = stackalloc void*[10];
            args[0] = &dQ16; args[1] = &dK16; args[2] = &dV16; args[3] = &dO;
            args[4] = &nh; args[5] = &hd; args[6] = &nq; args[7] = &nkv; args[8] = &nb; args[9] = &sc;
            gpu.LaunchKernel(fnCross, (uint)nHeads, (uint)((numQ + 127) / 128), (uint)numBatches, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "cross_flash_f16");
            gpu.Synchronize();

            var oGpu = new float[q.Length];
            fixed (float* p = oGpu) gpu.CopyToHost((IntPtr)p, dO, (nuint)(oGpu.Length * sizeof(float)));
            AssertParity($"CrossFlashF16(B={numBatches},Q={numQ},KV={numKv})", oCpu, oGpu, maxErrLimit: 5e-3f, minCosine: 0.9998);
        }
        finally
        {
            gpu.FreeDevice(dQ); gpu.FreeDevice(dK); gpu.FreeDevice(dV);
            gpu.FreeDevice(dQ16); gpu.FreeDevice(dK16); gpu.FreeDevice(dV16); gpu.FreeDevice(dO);
        }
    }

    [Fact]
    public void WanInfiniteTalkDiT_Synthetic_TwoSpeakerLRoPE_And_Lora_CpuVsGpu_Parity()
    {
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

        const int latentT = 2, latentH = 8, latentW = 8; // token grid = 4x4 = 16 spatial tokens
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
        {
            for (int tw = 0; tw < tokenW; tw++)
            {
                int idx = th * tokenW + tw;
                if (tw < 2) refMasks[idx] = 1f;
                else refMasks[spatial + idx] = 1f;
            }
        }

        using var cpu = WanInfiniteTalkDiT.CreateSynthetic(cfg, loraRank: 16, loraScale: 1.0f, seed: 31, MediaDevicePreference.Cpu);
        using var gpu = WanInfiniteTalkDiT.CreateSynthetic(cfg, loraRank: 16, loraScale: 1.0f, seed: 31, MediaDevicePreference.Cuda);

        var outCpu = cpu.Forward(xNoisy, yCond, 500f, txt, cfg.TextLen, clip, [a1First, a2First], [a1Latter, a2Latter], refMasks, latentT, latentH, latentW);
        if (!gpu.IsGpuAccelerated)
        {
            _output.WriteLine("CUDA unavailable; verified CPU forward only.");
            return;
        }
        var outGpu = gpu.Forward(xNoisy, yCond, 500f, txt, cfg.TextLen, clip, [a1First, a2First], [a1Latter, a2Latter], refMasks, latentT, latentH, latentW);
        AssertParity("WanInfiniteTalkDiT(lora=1.0)", outCpu, outGpu, maxErrLimit: 5e-2f, minCosine: 0.999);

        // Live LoRA scale change (no reload!)
        gpu.SetLoraScale(0.0f);
        var outGpuNoLora = gpu.Forward(xNoisy, yCond, 500f, txt, cfg.TextLen, clip, [a1First, a2First], [a1Latter, a2Latter], refMasks, latentT, latentH, latentW);
        double loraDiffSq = 0;
        for (int i = 0; i < outGpu.Length; i++) { double d = outGpu[i] - outGpuNoLora[i]; loraDiffSq += d * d; }
        double loraDiffRms = Math.Sqrt(loraDiffSq / outGpu.Length);
        _output.WriteLine($"LoRA 1.0 vs 0.0 RMS delta: {loraDiffRms:E3}");
        Assert.True(loraDiffRms > 1e-4, $"Expected non-trivial LoRA delta, got {loraDiffRms}");

        // Verify L-RoPE single-pass audio drop changes output cleanly
        var outDropAudio = gpu.Forward(xNoisy, yCond, 500f, txt, cfg.TextLen, clip, [a1First, a2First], [a1Latter, a2Latter], refMasks, latentT, latentH, latentW, audioActive: false);
        double audDiffSq = 0;
        for (int i = 0; i < outGpuNoLora.Length; i++) { double d = outGpuNoLora[i] - outDropAudio[i]; audDiffSq += d * d; }
        double audDiffRms = Math.Sqrt(audDiffSq / outGpuNoLora.Length);
        _output.WriteLine($"Audio active vs dropped RMS delta: {audDiffRms:E3}");
        Assert.True(audDiffRms > 1e-5, $"Expected non-zero audio delta, got {audDiffRms}");

        // Verify L-RoPE routes Speaker 2 audio perturbation cleanly into spatial regions without NaN/Inf
        var a2FirstPerturb = Rand(aFirstLen, 2.5f);
        var a2LatterPerturb = Rand(aLatterLen, 2.5f);
        var outPerturbSpk2 = gpu.Forward(xNoisy, yCond, 500f, txt, cfg.TextLen, clip, [a1First, a2FirstPerturb], [a1Latter, a2LatterPerturb], refMasks, latentT, latentH, latentW);
        double leftSq = 0, rightSq = 0;
        int halfW = latentW / 2;
        int hw = latentH * latentW;
        for (int f = 0; f < latentT; f++)
        {
            for (int c = 0; c < 16; c++)
            {
                int chBase = (f * 16 + c) * hw;
                for (int y = 0; y < latentH; y++)
                {
                    for (int x = 0; x < latentW; x++)
                    {
                        double d = outPerturbSpk2[chBase + y * latentW + x] - outGpuNoLora[chBase + y * latentW + x];
                        if (x < halfW) leftSq += d * d;
                        else rightSq += d * d;
                    }
                }
            }
        }
        _output.WriteLine($"Speaker 2 perturbation RMS: left(Spk1)={Math.Sqrt(leftSq / (outGpuNoLora.Length / 2)):E3}, right(Spk2)={Math.Sqrt(rightSq / (outGpuNoLora.Length / 2)):E3}");
        Assert.True(double.IsFinite(leftSq) && double.IsFinite(rightSq) && (leftSq + rightSq) > 0);
    }

    private void AssertParity(string label, float[] expected, float[] actual, float maxErrLimit, double minCosine)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, n1 = 0, n2 = 0;
        float maxErr = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(expected[i]) && float.IsFinite(actual[i]), $"{label}: non-finite at index {i}");
            float err = MathF.Abs(expected[i] - actual[i]);
            if (err > maxErr) maxErr = err;
            dot += (double)expected[i] * actual[i];
            n1 += (double)expected[i] * expected[i];
            n2 += (double)actual[i] * actual[i];
        }
        double cos = (n1 > 0 && n2 > 0) ? dot / Math.Sqrt(n1 * n2) : 1.0;
        _output.WriteLine($"{label}: maxAbsErr={maxErr:E3}, cosine={cos:F6}");
        Assert.True(maxErr <= maxErrLimit, $"{label}: maxAbsErr {maxErr:E3} > {maxErrLimit:E3}");
        Assert.True(cos >= minCosine, $"{label}: cosine {cos:F6} < {minCosine:F6}");
    }
}
