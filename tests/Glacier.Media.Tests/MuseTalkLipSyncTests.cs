namespace Glacier.Media.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Media.Audio.Whisper;
using Glacier.Media.Video.MuseTalk;
using Xunit;
using Xunit.Abstractions;

public sealed class MuseTalkLipSyncTests
{
    private readonly ITestOutputHelper _output;
    public MuseTalkLipSyncTests(ITestOutputHelper output) => _output = output;

    private static float Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        double denom = Math.Sqrt(na) * Math.Sqrt(nb);
        return denom < 1e-12 ? 1f : (float)(dot / denom);
    }

    private static float[] MakeRand(int seed, int n, float scale = 0.25f)
    {
        var rng = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = ((float)rng.NextDouble() * 2f - 1f) * scale;
        return a;
    }

    [Fact]
    public void PyTorchZipCheckpointReader_ReadsSyntheticZipPickle_F32AndF16()
    {
        // Build a minimal valid PyTorch ZIP checkpoint containing 1 F32 tensor [2, 3] and 1 F16 tensor [4]
        float[] f32Vals = [1.5f, -2.25f, 3.0f, 0.125f, -0.5f, 7.75f];
        Half[] f16Vals = [(Half)0.5f, (Half)(-1.25f), (Half)2.0f, (Half)3.5f];

        using var zipMs = new MemoryStream();
        using (var zip = new ZipArchive(zipMs, ZipArchiveMode.Create, leaveOpen: true))
        {
            var e0 = zip.CreateEntry("archive/data/0");
            using (var s = e0.Open())
                s.Write(MemoryMarshal.AsBytes(f32Vals.AsSpan()));

            var e1 = zip.CreateEntry("archive/data/1");
            using (var s = e1.Open())
            {
                var buf = new byte[f16Vals.Length * 2];
                for (int i = 0; i < f16Vals.Length; i++)
                    BinaryPrimitives.WriteHalfLittleEndian(buf.AsSpan(i * 2, 2), f16Vals[i]);
                s.Write(buf);
            }

            // Build Pickle Protocol 2 OrderedDict([('module.w_f32', tensor0), ('b_f16', tensor1)])
            using var pkl = new MemoryStream();
            void B(params byte[] bytes) => pkl.Write(bytes);
            void Str(string str)
            {
                byte[] utf8 = Encoding.UTF8.GetBytes(str);
                B(0x8C, (byte)utf8.Length);
                pkl.Write(utf8);
            }
            void Global(string mod, string name)
            {
                B(0x63);
                pkl.Write(Encoding.ASCII.GetBytes($"{mod}\n{name}\n"));
            }

            B(0x80, 0x02); // PROTO 2
            B(0x7D);       // EMPTY_DICT
            B(0x28);       // MARK

            // Tensor 0: module.w_f32 [2, 3] F32
            Str("module.w_f32");
            Global("torch._utils", "_rebuild_tensor_v2");
            B(0x28); // MARK args
            B(0x28); Str("storage"); Global("torch", "FloatStorage"); Str("0"); Str("cpu"); B(0x4B, 6); B(0x74); B(0x51); // BINPERSID
            B(0x4B, 0); // offset 0
            B(0x4B, 2, 0x4B, 3, 0x86); // size (2, 3)
            B(0x4B, 3, 0x4B, 1, 0x86); // stride (3, 1)
            B(0x89); // requires_grad False
            Global("collections", "OrderedDict"); B(0x29, 0x52); // backward_hooks
            B(0x74); B(0x52); // TUPLE, REDUCE

            // Tensor 1: b_f16 [4] F16
            Str("b_f16");
            Global("torch._utils", "_rebuild_tensor_v2");
            B(0x28);
            B(0x28); Str("storage"); Global("torch", "HalfStorage"); Str("1"); Str("cpu"); B(0x4B, 4); B(0x74); B(0x51);
            B(0x4B, 0);
            B(0x4B, 4, 0x85); // size (4,)
            B(0x4B, 1, 0x85); // stride (1,)
            B(0x89);
            Global("collections", "OrderedDict"); B(0x29, 0x52);
            B(0x74); B(0x52);

            B(0x75); // SETITEMS
            B(0x2E); // STOP

            var pklEntry = zip.CreateEntry("archive/data.pkl");
            using var ps = pklEntry.Open();
            ps.Write(pkl.ToArray());
        }

        zipMs.Position = 0;
        using var reader = PyTorchZipCheckpointReader.Open(zipMs, leaveOpen: true);
        Assert.Equal(2, reader.TensorCount);
        Assert.True(reader.Contains("w_f32")); // "module." stripped
        Assert.True(reader.Contains("b_f16"));

        var info0 = reader.GetTensorInfo("w_f32");
        Assert.Equal("F32", info0.Dtype);
        Assert.Equal([2L, 3L], info0.Shape);
        Assert.Equal(f32Vals, reader.ReadAsFloat32Array("w_f32"));

        var info1 = reader.GetTensorInfo("b_f16");
        Assert.Equal("F16", info1.Dtype);
        Assert.Equal([4L], info1.Shape);
        float[] gotF16 = reader.ReadAsFloat32Array("b_f16");
        for (int i = 0; i < f16Vals.Length; i++)
            Assert.Equal((float)f16Vals[i], gotF16[i], 3);
    }

    [Fact]
    public void WhisperModel_EncodeAllHiddenStates_ReturnsAllLayersMatchingFinalOutput()
    {
        var cfg = new WhisperConfig
        {
            Variant = "whisper-tiny-test",
            NumMelBins = 80,
            MaxSourcePositions = 64,
            MaxTargetPositions = 32,
            DModel = 64,
            EncoderLayers = 4,
            DecoderLayers = 1,
            EncoderAttentionHeads = 4,
            DecoderAttentionHeads = 4,
            EncoderFfnDim = 128,
            DecoderFfnDim = 128,
            VocabSize = 64,
        };
        using var tmpDir = new TempSafetensorsDir(cfg);
        using var model = WhisperModel.OpenSafetensors(tmpDir.FilePath, cfg, WhisperTokenizer.CreateDefault(WhisperConfig.CreateTiny()));

        int melFrames = 64;
        float[] mel = MakeRand(19, cfg.NumMelBins * melFrames, 0.5f);
        var enc = model.Encode(mel, melFrames);
        var (states, encLen) = model.EncodeAllHiddenStates(mel, melFrames);

        Assert.Equal(cfg.EncoderLayers + 1, states.Length);
        Assert.Equal(enc.EncLen, encLen);
        Assert.All(states, s => Assert.Equal(encLen * cfg.DModel, s.Length));
        Assert.All(states, s => Assert.All(s, v => Assert.True(float.IsFinite(v))));
        Assert.Equal(enc.HiddenStates, states[^1]);
        _output.WriteLine($"[WhisperStates] count={states.Length} encLen={encLen} dModel={cfg.DModel}");
    }

    [Theory]
    [InlineData(24)]
    [InlineData(25)]
    public void MuseTalkAudioEncoder_PositionalEncodingAndSlidingWindow_ExactShape(int fps)
    {
        var cfg = new WhisperConfig
        {
            Variant = "whisper-tiny-test",
            NumMelBins = 80,
            MaxSourcePositions = 1500,
            MaxTargetPositions = 32,
            DModel = 384,
            EncoderLayers = 4,
            DecoderLayers = 1,
            EncoderAttentionHeads = 6,
            DecoderAttentionHeads = 6,
            EncoderFfnDim = 512,
            DecoderFfnDim = 512,
            VocabSize = 64,
        };
        using var tmpDir = new TempSafetensorsDir(cfg);
        using var whisper = WhisperModel.OpenSafetensors(tmpDir.FilePath, cfg, WhisperTokenizer.CreateDefault(WhisperConfig.CreateTiny()));
        using var audioEnc = new MuseTalkAudioEncoder(whisper, ownsWhisper: false);

        // 0.5s sine wave at 48 kHz stereo -> resampled cleanly to 16 kHz mono
        int frames = 24000;
        var pcm = new float[frames * 2];
        for (int i = 0; i < frames; i++)
        {
            float s = MathF.Sin(2f * MathF.PI * 220f * i / 48000f) * 0.4f;
            pcm[i * 2] = s; pcm[i * 2 + 1] = s;
        }

        int targetFrames = fps == 24 ? 12 : 13;
        float[][] prompts = audioEnc.ExtractFrameAudioPrompts(pcm, 48000, 2, fps: fps, targetFrameCount: targetFrames);
        Assert.Equal(targetFrames, prompts.Length);
        Assert.All(prompts, p => Assert.Equal(MuseTalkAudioEncoder.DefaultSeqLen * 384, p.Length));
        Assert.All(prompts, p => Assert.All(p, v => Assert.True(float.IsFinite(v))));

        // Positional encoding check: pos=0 has sin(0)=0 at even indices and cos(0)=1 at odd indices
        float[] pe = MuseTalkAudioEncoder.BuildSinusoidalPositionalEncoding(50, 384);
        Assert.Equal(0f, pe[0], 6);
        Assert.Equal(1f, pe[1], 6);

        // At 24 fps, padLeft must be 2*2=4 (exact centering, NOT Ceil(50/24)*2=6):
        // so audio frame 0..3 inside prompts[0] (positions 0..19) equal PE exactly, while positions 20..24 carry Whisper audio.
        if (fps == 24)
        {
            int stateStride = 5 * 384;
            float maxPadDiff = 0f;
            for (int af = 0; af < 4; af++)
                for (int i = 0; i < stateStride; i++)
                    maxPadDiff = MathF.Max(maxPadDiff, MathF.Abs(prompts[0][af * stateStride + i] - pe[af * stateStride + i]));
            float maxAudioDiff = 0f;
            for (int i = 0; i < stateStride; i++)
                maxAudioDiff = MathF.Max(maxAudioDiff, MathF.Abs(prompts[0][4 * stateStride + i] - pe[4 * stateStride + i]));
            Assert.True(maxPadDiff < 1e-5f, $"Expected exact 4-frame left pad at 24 fps, got maxPadDiff={maxPadDiff}");
            Assert.True(maxAudioDiff > 1e-4f, $"Expected Whisper audio at slot 4 (4*5*384) at 24 fps, got maxAudioDiff={maxAudioDiff}");
        }
        _output.WriteLine($"[MuseTalkAudio] fps={fps} prompts={prompts.Length}x{prompts[0].Length}");
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda, false)]
    [InlineData(MediaDevicePreference.Hip, false)]
    [InlineData(MediaDevicePreference.Auto, true)]
    public void SdVaeFtMse_EncodeDecode_CpuVsGpuParity(MediaDevicePreference pref, bool macMetalOnly)
    {
        if (macMetalOnly && !OperatingSystem.IsMacOS()) return;
        if (!macMetalOnly && OperatingSystem.IsMacOS()) return;

        using var cpu = SdVaeFtMse.CreateSyntheticForTest(baseCh: 32, latentCh: 4, seed: 101, MediaDevicePreference.Cpu);
        using var gpu = SdVaeFtMse.CreateSyntheticForTest(baseCh: 32, latentCh: 4, seed: 101, pref);
        if (gpu.ActiveBackend.Contains("Cpu", StringComparison.OrdinalIgnoreCase))
        {
            _output.WriteLine($"[SKIP] Backend {pref} unavailable (got {gpu.ActiveBackend}).");
            return;
        }

        int sz = 64;
        var rng = new Random(7);
        var rgb = new byte[sz * sz * 3];
        rng.NextBytes(rgb);

        float[] latCpu = cpu.EncodePairForUNet(rgb, sz, sz);
        float[] latGpu = gpu.EncodePairForUNet(rgb, sz, sz);
        Assert.Equal(8 * 8 * 8, latCpu.Length);
        float encCos = Cosine(latCpu, latGpu);
        Assert.True(encCos >= 0.9995f, $"SD-VAE encode cosine too low on {gpu.ActiveBackend}: {encCos}");

        // First 4 channels (masked lower half) must differ from last 4 channels (full unmasked ref)
        float maxHalfDiff = 0f;
        for (int i = 0; i < 4 * 8 * 8; i++)
            maxHalfDiff = MathF.Max(maxHalfDiff, MathF.Abs(latCpu[i] - latCpu[i + 4 * 8 * 8]));
        Assert.True(maxHalfDiff > 1e-4f);

        float[] lat4 = latCpu.AsSpan(0, 4 * 8 * 8).ToArray();
        byte[] imgCpu = cpu.Decode(lat4, 8, 8);
        byte[] imgGpu = gpu.Decode(lat4, 8, 8);
        Assert.Equal(rgb.Length, imgGpu.Length);
        int maxByteErr = 0;
        for (int i = 0; i < imgCpu.Length; i++) maxByteErr = Math.Max(maxByteErr, Math.Abs(imgCpu[i] - imgGpu[i]));
        _output.WriteLine($"[SdVae] backend={gpu.ActiveBackend} encCos={encCos:F6} maxDecByteErr={maxByteErr}");
        Assert.True(maxByteErr <= 2, $"SD-VAE decode byte err too high on {gpu.ActiveBackend}: {maxByteErr}");
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda)]
    [InlineData(MediaDevicePreference.Hip)]
    public void SdVaeFtMse_GpuResident512_EncodeDecode_Parity(MediaDevicePreference pref)
    {
        if (OperatingSystem.IsMacOS()) return;

        using var cpu = SdVaeFtMse.CreateSyntheticForTest(baseCh: 128, latentCh: 4, seed: 303, MediaDevicePreference.Cpu);
        using var gpu = SdVaeFtMse.CreateSyntheticForTest(baseCh: 128, latentCh: 4, seed: 303, pref);
        if (gpu.ActiveBackend.Contains("Cpu", StringComparison.OrdinalIgnoreCase))
        {
            _output.WriteLine($"[SKIP] Backend {pref} unavailable (got {gpu.ActiveBackend}).");
            return;
        }

        int sz = 16; // 16->8->4->2 (4 stages, 3 downsamplers) keeps test fast while hitting 512ch MidAttn!
        var rng = new Random(42);
        var rgb = new byte[sz * sz * 3];
        rng.NextBytes(rgb);

        float[] latCpu = cpu.EncodePairForUNet(rgb, sz, sz);
        float[] latGpu = gpu.EncodePairForUNet(rgb, sz, sz);
        float encCos = Cosine(latCpu, latGpu);
        _output.WriteLine($"[SdVae512] backend={gpu.ActiveBackend} encCos={encCos:F6} encMs={gpu.LastEncodeMs:F1}");
        Assert.True(encCos >= 0.9995f, $"SD-VAE 512ch GPU-resident encode cosine too low on {gpu.ActiveBackend}: {encCos}");

        float[] lat4 = latCpu.AsSpan(4 * (sz / 8) * (sz / 8), 4 * (sz / 8) * (sz / 8)).ToArray();
        byte[] imgCpu = cpu.Decode(lat4, sz / 8, sz / 8);
        byte[] imgGpu = gpu.Decode(lat4, sz / 8, sz / 8);
        int maxByteErr = 0;
        for (int i = 0; i < imgCpu.Length; i++) maxByteErr = Math.Max(maxByteErr, Math.Abs(imgCpu[i] - imgGpu[i]));
        _output.WriteLine($"[SdVae512] backend={gpu.ActiveBackend} maxDecByteErr={maxByteErr} decMs={gpu.LastDecodeMs:F1}");
        Assert.True(maxByteErr <= 2, $"SD-VAE 512ch GPU-resident decode byte err too high on {gpu.ActiveBackend}: {maxByteErr}");
    }

    [Theory]
    [InlineData(MediaDevicePreference.Cuda, false)]
    [InlineData(MediaDevicePreference.Hip, false)]
    [InlineData(MediaDevicePreference.Auto, true)]
    public void MuseTalkUNet_Forward_CpuVsGpuParity(MediaDevicePreference pref, bool macMetalOnly)
    {
        if (macMetalOnly && !OperatingSystem.IsMacOS()) return;
        if (!macMetalOnly && OperatingSystem.IsMacOS()) return;

        using var cpu = MuseTalkUNet.CreateSyntheticForTest(baseCh: 32, inCh: 8, outCh: 4, crossDim: 32, seed: 202, MediaDevicePreference.Cpu);
        using var gpu = MuseTalkUNet.CreateSyntheticForTest(baseCh: 32, inCh: 8, outCh: 4, crossDim: 32, seed: 202, pref);
        if (gpu.ActiveBackend.Contains("Cpu", StringComparison.OrdinalIgnoreCase))
        {
            _output.WriteLine($"[SKIP] Backend {pref} unavailable (got {gpu.ActiveBackend}).");
            return;
        }

        int lat = 16;
        float[] x = MakeRand(5, 8 * lat * lat, 0.3f);
        float[] audA = MakeRand(6, 10 * 32, 0.3f);
        float[] audB = MakeRand(7, 10 * 32, 0.3f);

        float[] yCpuA = cpu.Forward(x, lat, lat, audA, 10);
        float[] yCpuB = cpu.Forward(x, lat, lat, audB, 10);
        float[] yGpuA = gpu.Forward(x, lat, lat, audA, 10);

        Assert.Equal(4 * lat * lat, yGpuA.Length);
        Assert.All(yGpuA, v => Assert.True(float.IsFinite(v)));
        float cos = Cosine(yCpuA, yGpuA);
        float audDiff = yCpuA.Zip(yCpuB, (a, b) => MathF.Abs(a - b)).Max();
        _output.WriteLine($"[MuseTalkUNet] backend={gpu.ActiveBackend} cos={cos:F6} audDiff={audDiff:E3}");
        Assert.True(cos >= 0.9995f, $"UNet cosine too low on {gpu.ActiveBackend}: {cos}");
        Assert.True(audDiff > 1e-4f, "Expected distinct audio prompts to shift UNet output via cross-attention.");
    }

    [Fact]
    public void MuseTalkLipSyncPipeline_LowerFaceBlend_PreservesUpperFaceAndListenerPixels()
    {
        int fw = 256, fh = 128;
        var dst = new byte[fw * fh * 3];
        var orig = new byte[fw * fh * 3];
        for (int i = 0; i < dst.Length; i++) { dst[i] = 100; orig[i] = 100; }

        var box = new MuseTalkFaceBox(120, 20, 220, 110); // 100x90 box on right side (listener on left)
        var pred = new byte[box.Width * box.Height * 3];
        for (int i = 0; i < pred.Length; i += 3) { pred[i] = 220; pred[i + 1] = 180; pred[i + 2] = 160; }

        MuseTalkLipSyncPipeline.BlendLowerFace(dst, fw, fh, pred, box, upperBoundaryRatio: 0.48f, horizontalInsetRatio: 0.08f, maxColorShift: 0f);

        // Left half (listener) must be 100% bit-identical
        for (int y = 0; y < fh; y++)
            for (int x = 0; x < 119; x++)
            {
                int o = (y * fw + x) * 3;
                Assert.Equal(orig[o], dst[o]);
                Assert.Equal(orig[o + 1], dst[o + 1]);
                Assert.Equal(orig[o + 2], dst[o + 2]);
            }

        // Upper face (eyes/nose above y=0.48) inside speaker box must be 100% bit-identical
        int ySplit = box.Y1 + (int)MathF.Floor(box.Height * 0.48f);
        for (int y = box.Y1; y < ySplit; y++)
            for (int x = box.X1; x < box.X2; x++)
            {
                int o = (y * fw + x) * 3;
                Assert.Equal(orig[o], dst[o]);
            }

        // Lower-center mouth pixel must have changed smoothly toward predicted face
        int mouthOff = (((ySplit + box.Y2) / 2) * fw + ((box.X1 + box.X2) / 2)) * 3;
        Assert.Equal(220, dst[mouthOff]);
    }

    private sealed class TempSafetensorsDir : IDisposable
    {
        public string DirPath { get; }
        public string FilePath { get; }

        public TempSafetensorsDir(WhisperConfig cfg)
        {
            DirPath = Path.Combine(Path.GetTempPath(), $"glacier_whisper_test_{Guid.NewGuid():N}");
            Directory.CreateDirectory(DirPath);
            FilePath = Path.Combine(DirPath, "model.safetensors");

            var tensors = new List<(string Name, long[] Shape, float[] Data)>();
            int s = 1;
            void Add(string name, params long[] shape)
            {
                long n = 1; foreach (var d in shape) n *= d;
                float scale = name.Contains("layer_norm") ? 0.05f : 0.1f;
                var data = MakeRand(s++, (int)n, scale);
                if (name.Contains("layer_norm.weight")) for (int i = 0; i < data.Length; i++) data[i] += 1.0f;
                tensors.Add((name, shape, data));
            }

            int d = cfg.DModel, f = cfg.EncoderFfnDim;
            Add("model.encoder.conv1.weight", d, cfg.NumMelBins, 3); Add("model.encoder.conv1.bias", d);
            Add("model.encoder.conv2.weight", d, d, 3); Add("model.encoder.conv2.bias", d);
            Add("model.encoder.embed_positions.weight", cfg.MaxSourcePositions, d);
            for (int i = 0; i < cfg.EncoderLayers; i++)
            {
                string p = $"model.encoder.layers.{i}";
                Add($"{p}.self_attn_layer_norm.weight", d); Add($"{p}.self_attn_layer_norm.bias", d);
                Add($"{p}.self_attn.q_proj.weight", d, d); Add($"{p}.self_attn.q_proj.bias", d);
                Add($"{p}.self_attn.k_proj.weight", d, d);
                Add($"{p}.self_attn.v_proj.weight", d, d); Add($"{p}.self_attn.v_proj.bias", d);
                Add($"{p}.self_attn.out_proj.weight", d, d); Add($"{p}.self_attn.out_proj.bias", d);
                Add($"{p}.final_layer_norm.weight", d); Add($"{p}.final_layer_norm.bias", d);
                Add($"{p}.fc1.weight", f, d); Add($"{p}.fc1.bias", f);
                Add($"{p}.fc2.weight", d, f); Add($"{p}.fc2.bias", d);
            }
            Add("model.encoder.layer_norm.weight", d); Add("model.encoder.layer_norm.bias", d);

            Add("model.decoder.embed_tokens.weight", cfg.VocabSize, d);
            Add("model.decoder.embed_positions.weight", cfg.MaxTargetPositions, d);
            for (int i = 0; i < cfg.DecoderLayers; i++)
            {
                string p = $"model.decoder.layers.{i}";
                Add($"{p}.self_attn_layer_norm.weight", d); Add($"{p}.self_attn_layer_norm.bias", d);
                Add($"{p}.self_attn.q_proj.weight", d, d); Add($"{p}.self_attn.k_proj.weight", d, d);
                Add($"{p}.self_attn.v_proj.weight", d, d); Add($"{p}.self_attn.out_proj.weight", d, d);
                Add($"{p}.encoder_attn_layer_norm.weight", d); Add($"{p}.encoder_attn_layer_norm.bias", d);
                Add($"{p}.encoder_attn.q_proj.weight", d, d); Add($"{p}.encoder_attn.k_proj.weight", d, d);
                Add($"{p}.encoder_attn.v_proj.weight", d, d); Add($"{p}.encoder_attn.out_proj.weight", d, d);
                Add($"{p}.final_layer_norm.weight", d); Add($"{p}.final_layer_norm.bias", d);
                Add($"{p}.fc1.weight", cfg.DecoderFfnDim, d); Add($"{p}.fc2.weight", d, cfg.DecoderFfnDim);
            }
            Add("model.decoder.layer_norm.weight", d); Add("model.decoder.layer_norm.bias", d);

            var sb = new StringBuilder();
            sb.Append('{');
            ulong cursor = 0;
            for (int i = 0; i < tensors.Count; i++)
            {
                if (i > 0) sb.Append(',');
                var t = tensors[i];
                ulong bytes = (ulong)t.Data.Length * 4UL;
                sb.Append('"').Append(t.Name).Append("\":{\"dtype\":\"F32\",\"shape\":[");
                sb.Append(string.Join(',', t.Shape));
                sb.Append("],\"data_offsets\":[").Append(cursor).Append(',').Append(cursor + bytes).Append("]}");
                cursor += bytes;
            }
            sb.Append('}');
            byte[] header = Encoding.UTF8.GetBytes(sb.ToString());
            using var fs = new FileStream(FilePath, FileMode.Create, FileAccess.Write);
            Span<byte> lenBytes = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(lenBytes, (ulong)header.Length);
            fs.Write(lenBytes);
            fs.Write(header);
            foreach (var t in tensors) fs.Write(MemoryMarshal.AsBytes(t.Data.AsSpan()));
        }

        public void Dispose()
        {
            try { if (Directory.Exists(DirPath)) Directory.Delete(DirPath, recursive: true); } catch { }
        }
    }
}
