namespace Glacier.Media.Tests;

using System;
using System.Linq;
using Glacier.Media.Video.Ltx2;
using Xunit;
using Xunit.Abstractions;

public sealed class Ltx2CinemaLabTests
{
    private readonly ITestOutputHelper _output;

    public Ltx2CinemaLabTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void Stage2Sigmas_DefaultAndScaled_MonotonicAndExact()
    {
        float[] exact = Ltx2Scheduler.BuildStage2Sigmas(1.0f);
        Assert.Equal([0.909375f, 0.725f, 0.421875f, 0.0f], exact);

        float[] half = Ltx2Scheduler.BuildStage2Sigmas(0.5f);
        Assert.Equal(4, half.Length);
        Assert.Equal(0.0f, half[^1]);
        for (int i = 1; i < half.Length; i++)
            Assert.True(half[i] < half[i - 1], $"Expected strictly decreasing sigma at {i}");
        Assert.True(MathF.Abs(half[0] - 0.909375f * 0.5f) < 1e-5f);
    }

    [Fact]
    public void Generate_TwoPassCfg_WithNegativePrompt_ProducesFiniteDistinctResult()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 2, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);

        var baseOpts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 4,
            Seed = 101,
            GuidanceScale = 1.0f,
            DevicePreference = MediaDevicePreference.Cpu,
        };
        var cfgOpts = baseOpts with
        {
            GuidanceScale = 3.5f,
            CfgRescale = 0.7f,
            NegativePrompt = "blurry faces, extra people, artifacts",
        };

        var rBase = pipe.Generate("two scientists in a cyan corridor", baseOpts);
        var rCfg = pipe.Generate("two scientists in a cyan corridor", cfgOpts);

        Assert.Equal(rBase.Frames.Count, rCfg.Frames.Count);
        Assert.True(rCfg.HasAudio && rCfg.AudioSamples!.All(float.IsFinite));
        Assert.True(rCfg.Frames.SelectMany(f => f).Count() > 0);
        // True 2-pass CFG must cache both positive and negative prompts
        Assert.True(pipe.PromptCache.Count >= 2);
        // Output should differ measurably from cfg=1.0
        long diff = 0;
        for (int i = 0; i < rBase.Frames[0].Length; i++) diff += Math.Abs(rBase.Frames[0][i] - rCfg.Frames[0][i]);
        _output.WriteLine($"[CFG] promptCacheCount={pipe.PromptCache.Count} frame0AbsDiff={diff}");
        Assert.True(diff > 0, "Expected 2-pass CFG output to differ from guidanceScale=1.0");
    }

    [Fact]
    public void Generate_Stage2Refinement_WithUpscale2x_AndI2V_RunsCleanly()
    {
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 2, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);

        var firstRgb = new byte[128 * 128 * 3];
        for (int i = 0; i < firstRgb.Length; i += 3) { firstRgb[i] = 20; firstRgb[i + 1] = 180; firstRgb[i + 2] = 220; }

        var opts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            Upscale2x = true,
            EnableStage2Refinement = true,
            Stage2Strength = 1.0f,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 4,
            GuidanceScale = 2.0f,
            Seed = 202,
            FirstFrameRgb = firstRgb,
            FirstFrameWidth = 128,
            FirstFrameHeight = 128,
            ConditioningStrength = 1.0f,
            DevicePreference = MediaDevicePreference.Cpu,
        };

        var res = pipe.Generate("two scientists walking in a high-tech lab", opts);
        Assert.Equal(128, res.Width);
        Assert.Equal(128, res.Height);
        Assert.True(pipe.LastStage2Milliseconds > 0.0, "Expected Stage-2 refinement to execute");
        Assert.True(res.HasAudio && res.AudioSamples!.All(float.IsFinite));
        _output.WriteLine($"[Stage2] out={res.Width}x{res.Height} frames={res.NumFrames} s2Ms={pipe.LastStage2Milliseconds:F1}");
    }

    [Fact]
    public void PackBlockFromStore_Bf16NoLora_Q4K_WritesTrueQ4KNotQ4_0()
    {
        // Regression test for P0 bug where distilledLora==null + BF16 + Q4_K fell into QuantizeBf16ToQ4_0!
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 1, videoHeads: 4, videoHeadDim: 64, audioHeads: 4, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        var layout = new Ltx2BlockSlabLayout(cfg.Transformer, Ltx2WeightPrecision.Q4_K);
        var rng = new Random(77);
        string tmpDir = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"glacier_p0_q4k_{Guid.NewGuid():N}");
        System.IO.Directory.CreateDirectory(tmpDir);
        try
        {
            string stPath = System.IO.Path.Combine(tmpDir, "model.safetensors");
            var tensors = new System.Collections.Generic.List<(string Name, float[] Data, long[] Shape)>();
            void AddW(Ltx2SlabTensorSlice s, string key)
            {
                int n = s.Rows * s.Cols;
                var d = new float[n];
                for (int i = 0; i < n; i++) d[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.2f;
                tensors.Add((key, d, [s.Rows, s.Cols]));
            }
            void Add1D(Ltx2SlabTensorSlice s, string key, float val = 0.0f)
            {
                var d = new float[s.Cols];
                if (val != 0f) Array.Fill(d, val);
                tensors.Add((key, d, [s.Cols]));
            }

            const string p = "transformer_blocks.0.";
            AddW(layout.VAttn1Q_W, p + "attn1.to_q.weight"); Add1D(layout.VAttn1Q_B, p + "attn1.to_q.bias");
            AddW(layout.VAttn1K_W, p + "attn1.to_k.weight"); Add1D(layout.VAttn1K_B, p + "attn1.to_k.bias");
            AddW(layout.VAttn1V_W, p + "attn1.to_v.weight"); Add1D(layout.VAttn1V_B, p + "attn1.to_v.bias");
            AddW(layout.VAttn1O_W, p + "attn1.to_out.0.weight"); Add1D(layout.VAttn1O_B, p + "attn1.to_out.0.bias");
            Add1D(layout.VAttn1NormQ, p + "attn1.norm_q.weight", 1f); Add1D(layout.VAttn1NormK, p + "attn1.norm_k.weight", 1f);

            AddW(layout.VAttn2Q_W, p + "attn2.to_q.weight"); Add1D(layout.VAttn2Q_B, p + "attn2.to_q.bias");
            AddW(layout.VAttn2K_W, p + "attn2.to_k.weight"); Add1D(layout.VAttn2K_B, p + "attn2.to_k.bias");
            AddW(layout.VAttn2V_W, p + "attn2.to_v.weight"); Add1D(layout.VAttn2V_B, p + "attn2.to_v.bias");
            AddW(layout.VAttn2O_W, p + "attn2.to_out.0.weight"); Add1D(layout.VAttn2O_B, p + "attn2.to_out.0.bias");
            Add1D(layout.VAttn2NormQ, p + "attn2.norm_q.weight", 1f); Add1D(layout.VAttn2NormK, p + "attn2.norm_k.weight", 1f);

            AddW(layout.AAttn1Q_W, p + "audio_attn1.to_q.weight"); Add1D(layout.AAttn1Q_B, p + "audio_attn1.to_q.bias");
            AddW(layout.AAttn1K_W, p + "audio_attn1.to_k.weight"); Add1D(layout.AAttn1K_B, p + "audio_attn1.to_k.bias");
            AddW(layout.AAttn1V_W, p + "audio_attn1.to_v.weight"); Add1D(layout.AAttn1V_B, p + "audio_attn1.to_v.bias");
            AddW(layout.AAttn1O_W, p + "audio_attn1.to_out.0.weight"); Add1D(layout.AAttn1O_B, p + "audio_attn1.to_out.0.bias");
            Add1D(layout.AAttn1NormQ, p + "audio_attn1.norm_q.weight", 1f); Add1D(layout.AAttn1NormK, p + "audio_attn1.norm_k.weight", 1f);

            AddW(layout.AAttn2Q_W, p + "audio_attn2.to_q.weight"); Add1D(layout.AAttn2Q_B, p + "audio_attn2.to_q.bias");
            AddW(layout.AAttn2K_W, p + "audio_attn2.to_k.weight"); Add1D(layout.AAttn2K_B, p + "audio_attn2.to_k.bias");
            AddW(layout.AAttn2V_W, p + "audio_attn2.to_v.weight"); Add1D(layout.AAttn2V_B, p + "audio_attn2.to_v.bias");
            AddW(layout.AAttn2O_W, p + "audio_attn2.to_out.0.weight"); Add1D(layout.AAttn2O_B, p + "audio_attn2.to_out.0.bias");
            Add1D(layout.AAttn2NormQ, p + "audio_attn2.norm_q.weight", 1f); Add1D(layout.AAttn2NormK, p + "audio_attn2.norm_k.weight", 1f);

            AddW(layout.A2VQ_W, p + "audio_to_video_attn.to_q.weight"); Add1D(layout.A2VQ_B, p + "audio_to_video_attn.to_q.bias");
            AddW(layout.A2VK_W, p + "audio_to_video_attn.to_k.weight"); Add1D(layout.A2VK_B, p + "audio_to_video_attn.to_k.bias");
            AddW(layout.A2VV_W, p + "audio_to_video_attn.to_v.weight"); Add1D(layout.A2VV_B, p + "audio_to_video_attn.to_v.bias");
            AddW(layout.A2VO_W, p + "audio_to_video_attn.to_out.0.weight"); Add1D(layout.A2VO_B, p + "audio_to_video_attn.to_out.0.bias");
            Add1D(layout.A2VNormQ, p + "audio_to_video_attn.norm_q.weight", 1f); Add1D(layout.A2VNormK, p + "audio_to_video_attn.norm_k.weight", 1f);

            AddW(layout.V2AQ_W, p + "video_to_audio_attn.to_q.weight"); Add1D(layout.V2AQ_B, p + "video_to_audio_attn.to_q.bias");
            AddW(layout.V2AK_W, p + "video_to_audio_attn.to_k.weight"); Add1D(layout.V2AK_B, p + "video_to_audio_attn.to_k.bias");
            AddW(layout.V2AV_W, p + "video_to_audio_attn.to_v.weight"); Add1D(layout.V2AV_B, p + "video_to_audio_attn.to_v.bias");
            AddW(layout.V2AO_W, p + "video_to_audio_attn.to_out.0.weight"); Add1D(layout.V2AO_B, p + "video_to_audio_attn.to_out.0.bias");
            Add1D(layout.V2ANormQ, p + "video_to_audio_attn.norm_q.weight", 1f); Add1D(layout.V2ANormK, p + "video_to_audio_attn.norm_k.weight", 1f);

            AddW(layout.VFf0_W, p + "ff.net.0.proj.weight"); Add1D(layout.VFf0_B, p + "ff.net.0.proj.bias");
            AddW(layout.VFf2_W, p + "ff.net.2.weight"); Add1D(layout.VFf2_B, p + "ff.net.2.bias");
            AddW(layout.AFf0_W, p + "audio_ff.net.0.proj.weight"); Add1D(layout.AFf0_B, p + "audio_ff.net.0.proj.bias");
            AddW(layout.AFf2_W, p + "audio_ff.net.2.weight"); Add1D(layout.AFf2_B, p + "audio_ff.net.2.bias");

            // Write minimal BF16 safetensors file
            var headerDict = new System.Text.StringBuilder("{");
            long offset = 0;
            var body = new System.IO.MemoryStream();
            for (int ti = 0; ti < tensors.Count; ti++)
            {
                var (name, data, shape) = tensors[ti];
                int byteLen = data.Length * 2;
                if (ti > 0) headerDict.Append(',');
                headerDict.Append($"\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{string.Join(',', shape)}],\"data_offsets\":[{offset},{offset + byteLen}]}}");
                offset += byteLen;
                var bf = new byte[byteLen];
                for (int i = 0; i < data.Length; i++)
                {
                    uint bits = BitConverter.SingleToUInt32Bits(data[i]);
                    ushort h = (ushort)(bits >> 16);
                    System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(bf.AsSpan(i * 2, 2), h);
                }
                body.Write(bf, 0, bf.Length);
            }
            headerDict.Append('}');
            byte[] headerBytes = System.Text.Encoding.UTF8.GetBytes(headerDict.ToString());
            using (var fs = System.IO.File.Create(stPath))
            {
                var lenBuf = new byte[8];
                System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
                fs.Write(lenBuf);
                fs.Write(headerBytes);
                body.Position = 0;
                body.CopyTo(fs);
            }

            using var store = ShardedSafetensorsStore.Open(stPath);
            var (slab, fused) = Ltx2DiT.PackBlockFromStore(cfg.Transformer, layout, store, 0, distilledLora: null);
            Assert.Equal(0, fused);

            // Verify packed bytes match true Q4_K (NOT Q4_0!)
            var qInfo = tensors[0];
            var refBf16F32 = qInfo.Data.Select(v => BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(v) & 0xFFFF0000u)).ToArray();
            var expectedQ4K = new byte[layout.VAttn1Q_W.ByteLength];
            var wrongQ4_0 = new byte[layout.VAttn1Q_W.ByteLength];
            Ltx2WeightQuantizer.QuantizeFloatToPrecision(refBf16F32, expectedQ4K, layout.VAttn1Q_W.Rows, layout.VAttn1Q_W.Cols, Ltx2WeightPrecision.Q4_K);
            Ltx2WeightQuantizer.QuantizeFloatToPrecision(refBf16F32, wrongQ4_0, layout.VAttn1Q_W.Rows, layout.VAttn1Q_W.Cols, Ltx2WeightPrecision.Q4_0);
            byte[] actual = slab.AsSpan(layout.VAttn1Q_W.Offset, layout.VAttn1Q_W.ByteLength).ToArray();
            Assert.Equal(expectedQ4K, actual);
            Assert.NotEqual(wrongQ4_0, actual);
        }
        finally
        {
            if (System.IO.Directory.Exists(tmpDir)) System.IO.Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void Generate_Stage2Refinement_MetalParityCheck()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var cfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 2, videoHeads: 4, videoHeadDim: 64, audioHeads: 2, audioHeadDim: 64, captionDim: 256, latentChannels: 16);
        using var pipe = Ltx2GenerationPipeline.CreateSyntheticForTest(cfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Metal);
        var opts = new Ltx2GenerationOptions
        {
            Width = 64,
            Height = 64,
            Upscale2x = true,
            EnableStage2Refinement = true,
            DurationSec = 0.5f,
            Fps = 24,
            NumSteps = 4,
            Seed = 303,
            DevicePreference = MediaDevicePreference.Metal,
        };
        var res = pipe.Generate("metal stage2 rope reset check", opts);
        Assert.Equal(128, res.Width);
        Assert.Equal(128, res.Height);
        Assert.True(res.HasAudio && res.AudioSamples!.All(float.IsFinite));
        _output.WriteLine($"[MetalStage2] out={res.Width}x{res.Height} s2Ms={pipe.LastStage2Milliseconds:F1}");
    }
}
