namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Media.Audio.Wav2Vec2;
using Glacier.Media.Image.Flux;
using Glacier.Media.Video.Wan;
using Xunit;
using Xunit.Abstractions;

public sealed class EchoMimicV3Tests
{
    private readonly ITestOutputHelper _output;
    public EchoMimicV3Tests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void FluxT5Encoder_Umt5PerLayerRelBias_DiffersFromSharedAndPreservesT5v11()
    {
        string tmpShared = Path.Combine(Path.GetTempPath(), $"t5_shared_{Guid.NewGuid():N}.gguf");
        string tmpPerLayer = Path.Combine(Path.GetTempPath(), $"t5_perlayer_{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticT5Gguf(tmpShared, perLayerRelBias: false);
            WriteSyntheticT5Gguf(tmpPerLayer, perLayerRelBias: true);

            using var sharedEnc = FluxT5Encoder.Open(tmpShared);
            using var umt5Enc = FluxT5Encoder.Open(tmpPerLayer);

            Assert.False(sharedEnc.HasPerLayerRelativeBias);
            Assert.True(umt5Enc.HasPerLayerRelativeBias);

            float[] a = sharedEnc.Encode("hello world", 8);
            float[] b = umt5Enc.Encode("hello world", 8);

            Assert.Equal(a.Length, b.Length);
            Assert.All(a, v => Assert.True(float.IsFinite(v)));
            Assert.All(b, v => Assert.True(float.IsFinite(v)));

            double maxDiff = 0;
            for (int i = 0; i < a.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b[i]));
            Assert.True(maxDiff > 1e-4, $"Expected per-layer relative bias to alter output, got maxDiff={maxDiff}");
        }
        finally
        {
            if (File.Exists(tmpShared)) File.Delete(tmpShared);
            if (File.Exists(tmpPerLayer)) File.Delete(tmpPerLayer);
        }
    }

    [Fact]
    public void Wav2Vec2Encoder_SyntheticForward_ProducesExpectedShapeAndFiniteValues()
    {
        using var enc = Wav2Vec2Encoder.CreateSynthetic(seed: 17, hiddenLayers: 2);
        var pcm = new float[16000];
        for (int i = 0; i < pcm.Length; i++) pcm[i] = 0.2f * MathF.Sin(2f * MathF.PI * 440f * i / 16000f);

        float[] norm = Wav2Vec2Encoder.LoudnessNormalize(pcm, 16000, -23.0f);
        Assert.Equal(pcm.Length, norm.Length);
        Assert.All(norm, v => Assert.True(float.IsFinite(v)));

        float[] states = enc.EncodeAllLayers(norm, videoLength: 9);
        Assert.Equal(9 * 2 * Wav2Vec2Encoder.HiddenDim, states.Length);
        Assert.All(states, v => Assert.True(float.IsFinite(v)));

        float[] win = Wav2Vec2Encoder.BuildAudioWindows(states, videoLength: 9, numLayers: 2, windowRadius: 2);
        Assert.Equal(9 * 5 * 2 * Wav2Vec2Encoder.HiddenDim, win.Length);
    }

    [Fact]
    public void WanClipVisionEncoder_SyntheticForward_Uses31BlocksAndProduces257x1280()
    {
        Assert.Equal(31, WanClipVisionEncoder.ActiveBlocks);
        using var enc = WanClipVisionEncoder.CreateSynthetic(seed: 5, blockCount: 2);
        var rgb = new byte[64 * 48 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)(i * 37 % 256);

        float[] emb = enc.EncodeImage(rgb, 64, 48);
        Assert.Equal(WanClipVisionEncoder.SeqLen * WanClipVisionEncoder.Dim, emb.Length);
        Assert.All(emb, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void FlowUniPCMultistepScheduler_8StepsShift5_ConvergesOnLinearFlow()
    {
        var sched = new FlowUniPCMultistepScheduler(numTrainTimesteps: 1000, solverOrder: 2, initShift: 1.0f, useBh2: true, lowerOrderFinal: true);
        sched.SetTimesteps(8, shift: 5.0f);

        Assert.Equal(9, sched.Sigmas.Length);
        Assert.Equal(8, sched.Timesteps.Length);
        Assert.Equal(0.0f, sched.Sigmas[^1]);
        for (int i = 0; i < 8; i++) Assert.True(sched.Sigmas[i] > sched.Sigmas[i + 1]);

        // Linear flow field x_t = (1 - t) * x0 + t * eps -> constant velocity v = eps - x0
        float[] x0 = [1.5f, -0.7f, 0.25f, 2.1f];
        float[] eps = [-0.4f, 1.3f, -1.2f, 0.6f];
        float[] v = x0.Zip(eps, (a, e) => e - a).ToArray();
        float[] x = x0.Zip(eps, (a, e) => (1f - sched.Sigmas[0]) * a + sched.Sigmas[0] * e).ToArray();

        for (int s = 0; s < 8; s++)
            x = sched.Step(v, s, x);

        for (int i = 0; i < x0.Length; i++)
            Assert.True(MathF.Abs(x[i] - x0[i]) < 1e-4f, $"idx={i}: got {x[i]} expected {x0[i]}");
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda)]
    [InlineData(MediaDevicePreference.Hip)]
    public void WanAudioDiT_SyntheticForward_CpuVsGpu_Parity(MediaDevicePreference device)
    {
        using var cpu = WanAudioDiT.CreateSynthetic(devicePreference: MediaDevicePreference.Cpu);
        using var gpu = WanAudioDiT.CreateSynthetic(devicePreference: device);
        if (!gpu.IsGpuAccelerated)
        {
            _output.WriteLine($"Skipping {device}: backend unavailable on this machine.");
            return;
        }

        const int latentT = 2, latentH = 8, latentW = 8;
        int hw = latentH * latentW;
        var rng = new Random(123);
        float[] Rand(int n, float s = 0.5f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }

        float[] x = Rand(latentT * 16 * hw);
        float[] y = Rand(latentT * 20 * hw);
        float[] txt = Rand(16 * 128);
        float[] clip = Rand(WanAudioDiT.ClipSeqLen * 128);
        float[] aFirst = Rand(64);
        float[] aLatter = Rand((latentT - 1) * 96);

        float[] refOut = cpu.Forward(x, y, 500f, txt, 16, clip, aFirst, aLatter, latentT, latentH, latentW, audioScale: 0.85f);
        float[] gpuOut = gpu.Forward(x, y, 500f, txt, 16, clip, aFirst, aLatter, latentT, latentH, latentW, audioScale: 0.85f);

        Assert.Equal(refOut.Length, gpuOut.Length);
        double mae = 0, maxErr = 0;
        for (int i = 0; i < refOut.Length; i++)
        {
            Assert.True(float.IsFinite(gpuOut[i]), $"Non-finite GPU output at {i}");
            double e = Math.Abs(refOut[i] - gpuOut[i]);
            mae += e;
            if (e > maxErr) maxErr = e;
        }
        mae /= refOut.Length;
        _output.WriteLine($"[{gpu.ActiveBackend} / {gpu.GpuDeviceName}] MAE={mae:E3}, MaxErr={maxErr:E3}");
        Assert.True(mae < 1e-2, $"CPU vs {gpu.ActiveBackend} MAE too high: {mae:E3}");
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda)]
    [InlineData(MediaDevicePreference.Hip)]
    public void WanAudioDiT_FlashAttnF16_BR128_CpuVsGpu_Parity(MediaDevicePreference device)
    {
        // Exercises attention_bidirectional_flash_f16_batch (BR=128, HeadDim=128, totalTokens=128)
        using var cpu = WanAudioDiT.CreateSynthetic(dim: 256, ffnDim: 512, numHeads: 2, numLayers: 1, devicePreference: MediaDevicePreference.Cpu);
        using var gpu = WanAudioDiT.CreateSynthetic(dim: 256, ffnDim: 512, numHeads: 2, numLayers: 1, devicePreference: device);
        if (!gpu.IsGpuAccelerated)
        {
            _output.WriteLine($"Skipping {device}: backend unavailable on this machine.");
            return;
        }
        Assert.Equal(128, gpu.HeadDim);

        const int latentT = 2, latentH = 16, latentW = 16; // tokenH=8, tokenW=8 => totalTokens = 128
        int hw = latentH * latentW;
        var rng = new Random(909);
        float[] Rand(int n, float s = 0.5f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }

        float[] x = Rand(latentT * 16 * hw);
        float[] y = Rand(latentT * 20 * hw);
        float[] txt = Rand(16 * 128);
        float[] clip = Rand(WanAudioDiT.ClipSeqLen * 128);
        float[] aFirst = Rand(64);
        float[] aLatter = Rand((latentT - 1) * 96);

        float[] refOut = cpu.Forward(x, y, 500f, txt, 16, clip, aFirst, aLatter, latentT, latentH, latentW, audioScale: 1.0f);
        float[] gpuOut = gpu.Forward(x, y, 500f, txt, 16, clip, aFirst, aLatter, latentT, latentH, latentW, audioScale: 1.0f);

        Assert.Equal(refOut.Length, gpuOut.Length);
        double mae = 0, maxErr = 0;
        for (int i = 0; i < refOut.Length; i++)
        {
            Assert.True(float.IsFinite(gpuOut[i]), $"Non-finite GPU output at {i}");
            double e = Math.Abs(refOut[i] - gpuOut[i]);
            mae += e;
            if (e > maxErr) maxErr = e;
        }
        mae /= refOut.Length;
        _output.WriteLine($"[FA2 BR=128 FP16 {gpu.ActiveBackend}] MAE={mae:E3}, MaxErr={maxErr:E3}");
        Assert.True(mae < 1e-2, $"FA2 BR=128 CPU vs {gpu.ActiveBackend} MAE too high: {mae:E3}");
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda)]
    [InlineData(MediaDevicePreference.Hip)]
    public void Wan3DVaeDecoder_Fp16TensorCore_CpuVsGpu_Parity(MediaDevicePreference device)
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"wan_dec_fp16_{device}_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSyntheticWanVaeSafetensors(tmp, includeEncoder: false, includeDecoder: true);
            using var cpu = Wan3DVaeDecoder.Open(tmp, MediaDevicePreference.Cpu);
            using var gpu = Wan3DVaeDecoder.Open(tmp, device);
            if (!gpu.IsGpuAccelerated)
            {
                _output.WriteLine($"Skipping {device}: backend unavailable.");
                return;
            }
            Assert.True(gpu.IsFp16TensorCoreEnabled, $"Expected FP16 Tensor Core enabled on {gpu.ActiveBackend}");

            const int tLat = 2, targetFrames = 5, lH = 4, lW = 4;
            var rng = new Random(314);
            float[] lat = new float[tLat * 16 * lH * lW];
            for (int i = 0; i < lat.Length; i++) lat[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;

            var cpuFrames = cpu.DecodeVideo(lat, tLat, targetFrames, lH, lW);
            var gpuFrames = gpu.DecodeVideo(lat, tLat, targetFrames, lH, lW);
            Assert.Equal(targetFrames, cpuFrames.Count);
            Assert.Equal(targetFrames, gpuFrames.Count);

            int maxByteDiff = 0;
            double mae = 0;
            long total = 0;
            for (int f = 0; f < targetFrames; f++)
            {
                for (int i = 0; i < cpuFrames[f].Length; i++)
                {
                    int d = Math.Abs(cpuFrames[f][i] - gpuFrames[f][i]);
                    if (d > maxByteDiff) maxByteDiff = d;
                    mae += d;
                    total++;
                }
            }
            mae /= total;
            _output.WriteLine($"[Wan3DVaeDecoder FP16 {gpu.ActiveBackend}] 4x4x2 maxByteDiff={maxByteDiff}, mae={mae:F4}");
            Assert.True(maxByteDiff <= 2, $"CPU vs {gpu.ActiveBackend} FP16 decoder maxByteDiff={maxByteDiff}");

            // Regression check for conv2 (inC=16, spatial=256 => spatial*inC = 4096 >= FP16 GEMM threshold):
            // ensures LaunchConv1x1Smart never dispatches non-multiple-of-32 inC to gemm_f16_mma_async!
            const int lH16 = 16, lW16 = 16;
            float[] lat16 = new float[16 * lH16 * lW16];
            for (int i = 0; i < lat16.Length; i++) lat16[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;
            var cpu16 = cpu.DecodeVideo(lat16, 1, 1, lH16, lW16);
            var gpu16 = gpu.DecodeVideo(lat16, 1, 1, lH16, lW16);
            int maxDiff16 = 0;
            for (int i = 0; i < cpu16[0].Length; i++)
            {
                int d = Math.Abs(cpu16[0][i] - gpu16[0][i]);
                if (d > maxDiff16) maxDiff16 = d;
            }
            _output.WriteLine($"[Wan3DVaeDecoder FP16 {gpu.ActiveBackend}] 16x16x1 (conv2 threshold) maxByteDiff={maxDiff16}");
            Assert.True(maxDiff16 <= 2, $"CPU vs {gpu.ActiveBackend} conv2 (inC=16, spatial*inC=4096) maxByteDiff={maxDiff16}");
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda)]
    [InlineData(MediaDevicePreference.Hip)]
    public void Wan3DVaeEncoder_Gpu_CpuVsGpu_Parity(MediaDevicePreference device)
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"wan_enc_gpu_{device}_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSyntheticWanVaeSafetensors(tmp, includeEncoder: true, includeDecoder: false);
            using var cpu = Wan3DVaeEncoder.Open(tmp, MediaDevicePreference.Cpu);
            using var gpu = Wan3DVaeEncoder.Open(tmp, device);
            if (!gpu.IsGpuAccelerated)
            {
                _output.WriteLine($"Skipping {device}: backend unavailable.");
                return;
            }
            Assert.True(gpu.IsFp16TensorCoreEnabled, $"Expected FP16 Tensor Core enabled on {gpu.ActiveBackend}");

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
            float[] gpuLat = gpu.EncodePlanarVideo(planar, w, h, out int tGpu, out int hGpu, out int wGpu);
            Assert.Equal(tRef, tGpu);
            Assert.Equal(hRef, hGpu);
            Assert.Equal(wRef, wGpu);
            Assert.Equal(refLat.Length, gpuLat.Length);

            double mae = 0, maxErr = 0;
            for (int i = 0; i < refLat.Length; i++)
            {
                Assert.True(float.IsFinite(gpuLat[i]), $"Non-finite encoder GPU latent at {i}");
                double d = Math.Abs(refLat[i] - gpuLat[i]);
                mae += d;
                if (d > maxErr) maxErr = d;
            }
            mae /= refLat.Length;
            _output.WriteLine($"[Wan3DVaeEncoder FP16 {gpu.ActiveBackend}] MAE={mae:E3}, MaxErr={maxErr:E3}");
            Assert.True(mae < 1e-2, $"CPU vs {gpu.ActiveBackend} encoder MAE={mae:E3}");
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda)]
    [InlineData(MediaDevicePreference.Hip)]
    public void WanAudioDiT_MultiSpeakerSpatialMask_CpuVsGpu_Parity(MediaDevicePreference device)
    {
        // Use 1 layer so self-attention runs strictly before cross-attention, enabling exact spatial isolation check!
        using var cpu = WanAudioDiT.CreateSynthetic(numLayers: 1, devicePreference: MediaDevicePreference.Cpu);
        using var gpu = WanAudioDiT.CreateSynthetic(numLayers: 1, devicePreference: device);
        if (!gpu.IsGpuAccelerated)
        {
            _output.WriteLine($"Skipping {device}: backend unavailable.");
            return;
        }

        const int latentT = 2, latentH = 8, latentW = 8; // tokenH=4, tokenW=4
        int hw = latentH * latentW;
        int tokenH = latentH / WanAudioDiT.PatchH;
        int tokenW = latentW / WanAudioDiT.PatchW;
        var rng = new Random(321);
        float[] Rand(int n, float s = 0.5f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }

        float[] x = Rand(latentT * 16 * hw);
        float[] y = Rand(latentT * 20 * hw);
        float[] txt = Rand(16 * 128);
        float[] clip = Rand(WanAudioDiT.ClipSeqLen * 128);
        float[] aFirstL = Rand(64), aLatterL = Rand((latentT - 1) * 96);
        float[] aFirstR = Rand(64), aLatterR = Rand((latentT - 1) * 96);
        float[] aFirstR2 = Rand(64, 1.5f), aLatterR2 = Rand((latentT - 1) * 96, 1.5f);

        float[] maskLeft = EchoMimicV3Pipeline.BuildSpatialMask(tokenH, tokenW, 0f, 0f, 0.5f, 1f, feather: 0f);
        float[] maskRight = EchoMimicV3Pipeline.BuildSpatialMask(tokenH, tokenW, 0.5f, 0f, 1f, 1f, feather: 0f);

        var spks1 = new[]
        {
            new SpeakerAudioCondition(aFirstL, aLatterL, maskLeft),
            new SpeakerAudioCondition(aFirstR, aLatterR, maskRight),
        };
        var spks2 = new[]
        {
            new SpeakerAudioCondition(aFirstL, aLatterL, maskLeft),
            new SpeakerAudioCondition(aFirstR2, aLatterR2, maskRight),
        };

        float[] refOut = cpu.ForwardMultiSpeaker(x, y, 500f, txt, 16, clip, spks1, latentT, latentH, latentW, audioScale: 1.0f);
        float[] gpuOut = gpu.ForwardMultiSpeaker(x, y, 500f, txt, 16, clip, spks1, latentT, latentH, latentW, audioScale: 1.0f);

        double mae = 0, maxErr = 0;
        for (int i = 0; i < refOut.Length; i++)
        {
            Assert.True(float.IsFinite(gpuOut[i]));
            double e = Math.Abs(refOut[i] - gpuOut[i]);
            mae += e;
            if (e > maxErr) maxErr = e;
        }
        mae /= refOut.Length;
        _output.WriteLine($"[MultiSpeaker {gpu.ActiveBackend}] MAE={mae:E3}, MaxErr={maxErr:E3}");
        Assert.True(mae < 1e-2, $"MultiSpeaker CPU vs {gpu.ActiveBackend} MAE={mae:E3}");

        // Spatial isolation check: mutating Right-speaker audio MUST alter Right half and leave Left half strictly isolated (0 bleed in 1-layer block)
        float[] gpuOutMut = gpu.ForwardMultiSpeaker(x, y, 500f, txt, 16, clip, spks2, latentT, latentH, latentW, audioScale: 1.0f);
        double leftDiff = 0, rightDiff = 0;
        for (int f = 0; f < latentT; f++)
        {
            for (int c = 0; c < 16; c++)
            {
                for (int py = 0; py < latentH; py++)
                {
                    for (int px = 0; px < latentW; px++)
                    {
                        int idx = (f * 16 + c) * hw + py * latentW + px;
                        double d = Math.Abs(gpuOut[idx] - gpuOutMut[idx]);
                        if (px < latentW / 2) leftDiff = Math.Max(leftDiff, d);
                        else rightDiff = Math.Max(rightDiff, d);
                    }
                }
            }
        }
        _output.WriteLine($"[Spatial Isolation {gpu.ActiveBackend}] leftMaxDiff={leftDiff:E3}, rightMaxDiff={rightDiff:E3}");
        Assert.True(rightDiff > 1e-4, $"Expected Right speaker mutation to change Right latents, got {rightDiff:E3}");
        Assert.True(leftDiff < 1e-5, $"Expected Left half isolated from Right speaker audio, got bleed={leftDiff:E3}");
    }

    [Fact]
    public void WanAudioDiT_TeaCache_SkipsRedundantStepsAfterWarmup()
    {
        using var cpu = WanAudioDiT.CreateSynthetic(numLayers: 1, devicePreference: MediaDevicePreference.Cpu);
        cpu.ConfigureTeaCache(enabled: true, totalSteps: 8, relL1Thresh: 0.12, numSkipStartSteps: 3);

        const int latentT = 1, latentH = 4, latentW = 4;
        int hw = latentH * latentW;
        var rng = new Random(77);
        float[] Rand(int n, float s = 0.2f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }

        float[] x = Rand(latentT * 16 * hw);
        float[] y = Rand(latentT * 20 * hw);
        float[] txt = Rand(8 * 128);
        float[] clip = Rand(WanAudioDiT.ClipSeqLen * 128);
        float[] aFirst = Rand(64), aLatter = Array.Empty<float>();
        float[] zFirst = new float[64], zLatter = Array.Empty<float>();

        float[] timesteps = [999f, 950f, 900f, 899f, 898f, 897f, 896f, 200f];
        for (int s = 0; s < timesteps.Length; s++)
        {
            _ = cpu.Forward(x, y, timesteps[s], txt, 8, clip, aFirst, aLatter, latentT, latentH, latentW, isCondPass: true);
            _ = cpu.Forward(x, y, timesteps[s], txt, 8, clip, zFirst, zLatter, latentT, latentH, latentW, isCondPass: false);
            cpu.AdvanceTeaCacheStep();
        }

        _output.WriteLine($"TeaCache skips across 8 steps (cond+uncond): {cpu.TeaCacheSkipCount}");
        Assert.True(cpu.TeaCacheSkipCount >= 4, $"Expected TeaCache to skip redundant steps after warmup, got {cpu.TeaCacheSkipCount}");
    }

    internal static void WriteSyntheticWanVaeSafetensors(string path, bool includeEncoder, bool includeDecoder)
    {
        var rng = new Random(555);
        float[] Rand(int n, float s = 0.04f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        float[] Ones(int n) { var a = new float[n]; Array.Fill(a, 1f); return a; }
        var entries = new List<(string Name, long[] Shape, float[] Data)>();

        void AddW(string name, params long[] shape)
        {
            long n = 1; foreach (var d in shape) n *= d;
            entries.Add((name, shape, Rand((int)n)));
        }
        void AddB(string name, int n) => entries.Add((name, [n], Rand(n, 0.01f)));
        void AddG(string name, int n) => entries.Add((name, [n], Ones(n)));

        void AddResBlock(string p, int inC, int outC)
        {
            AddG($"{p}.residual.0.gamma", inC);
            AddW($"{p}.residual.2.weight", outC, inC, 3, 3, 3);
            AddB($"{p}.residual.2.bias", outC);
            AddG($"{p}.residual.3.gamma", outC);
            AddW($"{p}.residual.6.weight", outC, outC, 3, 3, 3);
            AddB($"{p}.residual.6.bias", outC);
            if (inC != outC)
            {
                AddW($"{p}.shortcut.weight", outC, inC, 1, 1, 1);
                AddB($"{p}.shortcut.bias", outC);
            }
        }
        void AddAttn(string p, int c)
        {
            AddG($"{p}.norm.gamma", c);
            AddW($"{p}.to_qkv.weight", c * 3, c, 1, 1);
            AddB($"{p}.to_qkv.bias", c * 3);
            AddW($"{p}.proj.weight", c, c, 1, 1);
            AddB($"{p}.proj.bias", c);
        }

        if (includeDecoder)
        {
            AddW("conv2.weight", 16, 16, 1, 1, 1); AddB("conv2.bias", 16);
            AddW("decoder.conv1.weight", 384, 16, 3, 3, 3); AddB("decoder.conv1.bias", 384);
            AddResBlock("decoder.middle.0", 384, 384);
            AddAttn("decoder.middle.1", 384);
            AddResBlock("decoder.middle.2", 384, 384);
            for (int i = 0; i <= 2; i++) AddResBlock($"decoder.upsamples.{i}", 384, 384);
            AddW("decoder.upsamples.3.time_conv.weight", 768, 384, 3, 1, 1); AddB("decoder.upsamples.3.time_conv.bias", 768);
            AddW("decoder.upsamples.3.resample.1.weight", 192, 384, 3, 3); AddB("decoder.upsamples.3.resample.1.bias", 192);
            AddResBlock("decoder.upsamples.4", 192, 384);
            AddResBlock("decoder.upsamples.5", 384, 384);
            AddResBlock("decoder.upsamples.6", 384, 384);
            AddW("decoder.upsamples.7.time_conv.weight", 768, 384, 3, 1, 1); AddB("decoder.upsamples.7.time_conv.bias", 768);
            AddW("decoder.upsamples.7.resample.1.weight", 192, 384, 3, 3); AddB("decoder.upsamples.7.resample.1.bias", 192);
            for (int i = 8; i <= 10; i++) AddResBlock($"decoder.upsamples.{i}", 192, 192);
            AddW("decoder.upsamples.11.resample.1.weight", 96, 192, 3, 3); AddB("decoder.upsamples.11.resample.1.bias", 96);
            for (int i = 12; i <= 14; i++) AddResBlock($"decoder.upsamples.{i}", 96, 96);
            AddG("decoder.head.0.gamma", 96);
            AddW("decoder.head.2.weight", 3, 96, 3, 3, 3); AddB("decoder.head.2.bias", 3);
        }

        if (includeEncoder)
        {
            AddW("encoder.conv1.weight", 96, 3, 3, 3, 3); AddB("encoder.conv1.bias", 96);
            AddResBlock("encoder.downsamples.0", 96, 96);
            AddResBlock("encoder.downsamples.1", 96, 96);
            AddW("encoder.downsamples.2.resample.1.weight", 96, 96, 3, 3); AddB("encoder.downsamples.2.resample.1.bias", 96);
            AddResBlock("encoder.downsamples.3", 96, 192);
            AddResBlock("encoder.downsamples.4", 192, 192);
            AddW("encoder.downsamples.5.resample.1.weight", 192, 192, 3, 3); AddB("encoder.downsamples.5.resample.1.bias", 192);
            AddW("encoder.downsamples.5.time_conv.weight", 192, 192, 3, 1, 1); AddB("encoder.downsamples.5.time_conv.bias", 192);
            AddResBlock("encoder.downsamples.6", 192, 384);
            AddResBlock("encoder.downsamples.7", 384, 384);
            AddW("encoder.downsamples.8.resample.1.weight", 384, 384, 3, 3); AddB("encoder.downsamples.8.resample.1.bias", 384);
            AddW("encoder.downsamples.8.time_conv.weight", 384, 384, 3, 1, 1); AddB("encoder.downsamples.8.time_conv.bias", 384);
            AddResBlock("encoder.downsamples.9", 384, 384);
            AddResBlock("encoder.downsamples.10", 384, 384);
            AddResBlock("encoder.middle.0", 384, 384);
            AddAttn("encoder.middle.1", 384);
            AddResBlock("encoder.middle.2", 384, 384);
            AddG("encoder.head.0.gamma", 384);
            AddW("encoder.head.2.weight", 32, 384, 3, 3, 3); AddB("encoder.head.2.bias", 32);
            AddW("conv1.weight", 32, 32, 1, 1, 1); AddB("conv1.bias", 32);
        }

        // Write standard Safetensors (F16 payload for compact file + fast I/O)
        var headerSb = new StringBuilder("{");
        long offset = 0;
        var rawPayloads = new List<byte[]>(entries.Count);
        for (int i = 0; i < entries.Count; i++)
        {
            if (i > 0) headerSb.Append(',');
            var (name, shape, data) = entries[i];
            long bytesLen = data.Length * 2L;
            byte[] buf = new byte[bytesLen];
            for (int k = 0; k < data.Length; k++)
            {
                ushort bits = BitConverter.HalfToUInt16Bits((Half)data[k]);
                buf[k * 2] = (byte)(bits & 0xFF);
                buf[k * 2 + 1] = (byte)(bits >> 8);
            }
            rawPayloads.Add(buf);
            headerSb.Append($"\"{name}\":{{\"dtype\":\"F16\",\"shape\":[{string.Join(',', shape)}],\"data_offsets\":[{offset},{offset + bytesLen}]}}");
            offset += bytesLen;
        }
        headerSb.Append('}');
        byte[] headerBytes = Encoding.UTF8.GetBytes(headerSb.ToString());

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs);
        bw.Write((ulong)headerBytes.Length);
        bw.Write(headerBytes);
        foreach (var p in rawPayloads) bw.Write(p);
    }

    private static void WriteSyntheticT5Gguf(string path, bool perLayerRelBias)
    {
        const int vocab = 8, dim = 16, inter = 32, heads = 2, buckets = 8, layers = 2;
        var rng = new Random(99);
        float[] Rand(int n, float s = 0.1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        float[] Ones(int n) { var a = new float[n]; Array.Fill(a, 1f); return a; }

        var tensors = new List<(string Name, ulong[] Dims, float[] Data)>();
        void Add(string name, ulong[] dims, float[] data) => tensors.Add((name, dims, data));

        Add("token_embd.weight", [dim, vocab], Rand(vocab * dim));
        Add("enc.output_norm.weight", [dim], Ones(dim));
        for (int l = 0; l < layers; l++)
        {
            string p = $"enc.blk.{l}.";
            if (l == 0 || perLayerRelBias)
                Add(p + "attn_rel_b.weight", [heads, buckets], Rand(buckets * heads, 0.5f));
            Add(p + "attn_norm.weight", [dim], Ones(dim));
            Add(p + "attn_q.weight", [dim, dim], Rand(dim * dim));
            Add(p + "attn_k.weight", [dim, dim], Rand(dim * dim));
            Add(p + "attn_v.weight", [dim, dim], Rand(dim * dim));
            Add(p + "attn_o.weight", [dim, dim], Rand(dim * dim));
            Add(p + "ffn_norm.weight", [dim], Ones(dim));
            Add(p + "ffn_gate.weight", [dim, inter], Rand(inter * dim));
            Add(p + "ffn_up.weight", [dim, inter], Rand(inter * dim));
            Add(p + "ffn_down.weight", [inter, dim], Rand(dim * inter));
        }

        string[] tokens = ["<pad>", "</s>", "<unk>", "\u2581hello", "\u2581world", "a", "b", "c"];
        float[] scores = [0f, 0f, 0f, -1f, -1f, -2f, -2f, -2f];

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);
        void WriteStr(string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }

        bw.Write(0x46554747u); // GGUF
        bw.Write(3u);
        bw.Write((ulong)tensors.Count);
        bw.Write(5UL);

        WriteStr("tokenizer.ggml.tokens"); bw.Write(9u); bw.Write(8u); bw.Write((ulong)tokens.Length);
        foreach (string t in tokens) WriteStr(t);
        WriteStr("tokenizer.ggml.scores"); bw.Write(9u); bw.Write(6u); bw.Write((ulong)scores.Length);
        foreach (float sc in scores) bw.Write(sc);
        WriteStr("tokenizer.ggml.eos_token_id"); bw.Write(4u); bw.Write(1u);
        WriteStr("tokenizer.ggml.unknown_token_id"); bw.Write(4u); bw.Write(2u);
        WriteStr("tokenizer.ggml.padding_token_id"); bw.Write(4u); bw.Write(0u);

        ulong dataOff = 0;
        foreach (var (name, dims, data) in tensors)
        {
            WriteStr(name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write(0u); // F32
            bw.Write(dataOff);
            dataOff += (ulong)(data.Length * 4);
            dataOff = (dataOff + 31UL) & ~31UL;
        }

        long pos = fs.Position;
        long aligned = (pos + 31L) & ~31L;
        while (fs.Position < aligned) bw.Write((byte)0);

        foreach (var (_, _, data) in tensors)
        {
            foreach (float v in data) bw.Write(v);
            long rem = (32 - (data.Length * 4) % 32) % 32;
            for (long r = 0; r < rem; r++) bw.Write((byte)0);
        }
    }
}
