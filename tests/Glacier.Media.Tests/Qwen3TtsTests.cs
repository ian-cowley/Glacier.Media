namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using Glacier.Media.Audio.Qwen3Tts;
using Xunit;

public sealed unsafe class Qwen3TtsTests
{
    [Fact]
    public void Config_ParsesRealVoiceDesignSchema()
    {
        const string mainCfg = """
        {
          "architectures": ["Qwen3TTSForConditionalGeneration"],
          "model_type": "qwen3_tts",
          "tts_model_type": "voice_design",
          "tts_model_size": "1b7",
          "im_start_token_id": 151644,
          "im_end_token_id": 151645,
          "assistant_token_id": 77091,
          "tts_bos_token_id": 151672,
          "tts_eos_token_id": 151673,
          "tts_pad_token_id": 151671,
          "talker_config": {
            "hidden_size": 2048,
            "text_hidden_size": 2048,
            "text_vocab_size": 151936,
            "vocab_size": 3072,
            "intermediate_size": 6144,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_code_groups": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "codec_pad_id": 2148,
            "codec_bos_id": 2149,
            "codec_eos_token_id": 2150,
            "codec_think_id": 2154,
            "codec_nothink_id": 2155,
            "codec_think_bos_id": 2156,
            "codec_think_eos_id": 2157,
            "codec_language_id": { "english": 2050, "chinese": 2055 },
            "code_predictor_config": {
              "hidden_size": 1024,
              "intermediate_size": 3072,
              "num_hidden_layers": 5,
              "num_attention_heads": 16,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "vocab_size": 2048,
              "num_code_groups": 16
            }
          }
        }
        """;

        const string speechCfg = """
        {
          "model_type": "qwen3_tts_tokenizer_12hz",
          "output_sample_rate": 24000,
          "decode_upsample_rate": 1920,
          "decoder_config": {
            "latent_dim": 1024,
            "codebook_dim": 512,
            "codebook_size": 2048,
            "decoder_dim": 1536,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 64,
            "num_quantizers": 16,
            "num_semantic_quantizers": 1,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000,
            "sliding_window": 72,
            "upsample_rates": [8, 5, 4, 3],
            "upsampling_ratios": [2, 2]
          }
        }
        """;

        var cfg = Qwen3TtsConfig.Parse(mainCfg, speechCfg);
        Assert.Equal("qwen3-tts-1.7b", cfg.ModelId);
        Assert.Equal("voice_design", cfg.TtsModelType);
        Assert.Equal(2050, cfg.Talker.CodecLanguageId["english"]);
        Assert.Equal(28, cfg.Talker.NumHiddenLayers);
        Assert.Equal(1024, cfg.Talker.CodePredictor.HiddenSize);
        Assert.Equal(128, cfg.Talker.CodePredictor.HeadDim);
        Assert.Equal(72, cfg.SpeechDecoder.SlidingWindow);
        Assert.Equal(1920, cfg.SpeechDecoder.DecodeUpsampleRate);
    }

    [Fact]
    public void Tokenizer_PreservesExactChatTemplateFramingIds()
    {
        const string vocabJson = """
        {
          "H": 0, "e": 1, "l": 2, "o": 3,
          "assistant": 77091, "user": 872, "Ċ": 198
        }
        """;
        const string tokCfgJson = """
        {
          "added_tokens_decoder": {
            "151643": { "content": "<|endoftext|>", "special": true },
            "151644": { "content": "<|im_start|>", "special": true },
            "151645": { "content": "<|im_end|>", "special": true }
          }
        }
        """;

        var tok = Qwen3TtsTokenizer.Create(vocabJson, [], tokCfgJson);
        int[] ids = tok.TokenizeAssistantText("Hello");

        Assert.True(ids.Length >= 9);
        Assert.Equal(151644, ids[0]);
        Assert.Equal(77091, ids[1]);
        Assert.Equal(198, ids[2]);
        Assert.Equal(151645, ids[^5]);
        Assert.Equal(198, ids[^4]);
        Assert.Equal(151644, ids[^3]);
        Assert.Equal(77091, ids[^2]);
        Assert.Equal(198, ids[^1]);

        int[] instIds = tok.TokenizeInstructText("Hello");
        Assert.Equal(151644, instIds[0]);
        Assert.Equal(872, instIds[1]);
        Assert.Equal(198, instIds[2]);
        Assert.Equal(151645, instIds[^2]);
        Assert.Equal(198, instIds[^1]);
    }

    [Fact]
    public void Ops_RmsNorm_RoPE_SnakeBeta_AreExact()
    {
        float[] x = [1.0f, -2.0f, 3.0f, -4.0f];
        float[] w = [1.0f, 1.0f, 1.0f, 1.0f];
        var y = new float[4];
        Qwen3TtsOps.RmsNormSpan(x, w, y, 1e-6f);
        float expectedRms = MathF.Sqrt((1 + 4 + 9 + 16) / 4.0f + 1e-6f);
        Assert.Equal(x[2] / expectedRms, y[2], precision: 5);

        // RoPE must preserve L2 norm exactly
        var (cos, sin) = Qwen3TtsOps.BuildRopeTable(16, 8, 10_000f);
        float[] q = [0.5f, -1.2f, 0.7f, 0.3f, -0.4f, 0.9f, 1.1f, -0.2f];
        float normBefore = 0f;
        foreach (float v in q) normBefore += v * v;
        fixed (float* pQ = q)
            Qwen3TtsOps.ApplyRoPEInPlace(pQ, 1, 8, position: 5, cos, sin);
        float normAfter = 0f;
        foreach (float v in q) normAfter += v * v;
        Assert.Equal(normBefore, normAfter, precision: 4);

        // SnakeBeta: alpha=0, beta=0 => x + sin(x)^2
        float[] sb = [0.5f, 1.0f];
        Qwen3TtsOps.PrecomputeSnakeParams([0f], [0f], out float[] ea, out float[] ib);
        Qwen3TtsOps.SnakeBetaInPlace(sb, 1, 2, ea, ib);
        Assert.Equal(0.5f + MathF.Pow(MathF.Sin(0.5f), 2), sb[0], precision: 5);
        Assert.Equal(1.0f + MathF.Pow(MathF.Sin(1.0f), 2), sb[1], precision: 5);
    }

    [Fact]
    public void Ops_CausalConv_IsStrictlyCausal_AndTransConvMatchesExactStrideLength()
    {
        float[] weight = [0.2f, -0.3f, 0.5f];
        float[] inputA = [1f, 2f, 3f, 4f, 5f, 6f];
        float[] inputB = [1f, 2f, 3f, 99f, -50f, 100f];

        float[] outA = Qwen3TtsOps.CausalConv1D(inputA, weight, null, 1, 1, 6, kernelSize: 3);
        float[] outB = Qwen3TtsOps.CausalConv1D(inputB, weight, null, 1, 1, 6, kernelSize: 3);

        Assert.Equal(6, outA.Length);
        // Changing future frames t=3..5 MUST NOT affect causal outputs at t=0..2.
        for (int t = 0; t < 3; t++)
            Assert.Equal(outA[t], outB[t], precision: 6);

        float[] tWeight = [0.5f, 0.25f, -0.1f, 0.4f];
        float[] tOut = Qwen3TtsOps.CausalConvTranspose1D(inputA, tWeight, null, 1, 1, 6, kernelSize: 4, stride: 2);
        Assert.Equal(12, tOut.Length);
    }

    [Fact]
    public void SyntheticModels_EndToEnd_TalkerAndSpeechDecoder_ProduceFiniteAudio()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), $"qwen3_tts_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var cfg = new Qwen3TtsConfig
            {
                TtsBosTokenId = 2,
                TtsEosTokenId = 3,
                TtsPadTokenId = 1,
                Talker = new Qwen3TalkerConfig
                {
                    HiddenSize = 16,
                    TextHiddenSize = 16,
                    TextVocabSize = 32,
                    VocabSize = 16,
                    IntermediateSize = 32,
                    NumHiddenLayers = 1,
                    NumAttentionHeads = 2,
                    NumKeyValueHeads = 1,
                    HeadDim = 8,
                    NumCodeGroups = 4,
                    CodecPadId = 4,
                    CodecBosId = 5,
                    CodecEosTokenId = 6,
                    CodecThinkId = 7,
                    CodecNothinkId = 8,
                    CodecThinkBosId = 9,
                    CodecThinkEosId = 10,
                    CodecLanguageId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase) { ["english"] = 11 },
                    CodePredictor = new Qwen3CodePredictorConfig
                    {
                        HiddenSize = 8,
                        IntermediateSize = 16,
                        NumHiddenLayers = 1,
                        NumAttentionHeads = 2,
                        NumKeyValueHeads = 1,
                        HeadDim = 4,
                        VocabSize = 8,
                        NumCodeGroups = 4
                    }
                },
                SpeechDecoder = new Qwen3SpeechDecoderConfig
                {
                    LatentDim = 8,
                    CodebookDim = 8,
                    CodebookSize = 8,
                    DecoderDim = 16,
                    HiddenSize = 8,
                    IntermediateSize = 16,
                    NumHiddenLayers = 1,
                    NumAttentionHeads = 2,
                    NumKeyValueHeads = 2,
                    HeadDim = 4,
                    NumQuantizers = 4,
                    NumSemanticQuantizers = 1,
                    SlidingWindow = 8,
                    UpsampleRates = [2],
                    UpsamplingRatios = [2],
                    OutputSampleRate = 24000,
                    DecodeUpsampleRate = 4,
                    VectorQuantizationDim = 4
                },
                Generation = new Qwen3GenerationDefaults
                {
                    DoSample = false,
                    SubtalkerDoSample = false,
                    MaxNewTokens = 6
                }
            };

            string talkerPath = Path.Combine(tmpDir, "model.safetensors");
            string speechPath = Path.Combine(tmpDir, "speech.safetensors");
            WriteSyntheticTalkerSafetensors(talkerPath, cfg.Talker);
            WriteSyntheticDecoderSafetensors(speechPath, cfg.SpeechDecoder);

            using var talker = new Qwen3TalkerModel(talkerPath, cfg, MediaDevicePreference.Cpu, enableGpu: false);
            int[] assistantIds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            int[,] codes = talker.GenerateCodes(assistantIds, [1, 2, 3], language: "english", maxNewTokens: 5, doSample: false, rng: new Random(42));
            Assert.Equal(4, codes.GetLength(0));
            Assert.InRange(codes.GetLength(1), 2, 5);

            using var decoder = new Qwen3SpeechDecoder(speechPath, cfg.SpeechDecoder);
            float[] wav = decoder.DecodeChunked(codes, chunkSize: 3, leftContextSize: 1);
            Assert.Equal(codes.GetLength(1) * 4, wav.Length);
            foreach (float s in wav)
            {
                Assert.True(float.IsFinite(s));
                Assert.InRange(s, -1.0f, 1.0f);
            }
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    private static void WriteSyntheticTalkerSafetensors(string path, Qwen3TalkerConfig tc)
    {
        var tensors = new List<(string Name, string Dtype, long[] Shape, float[] Data)>();
        var rng = new Random(123);
        void Add(string name, params long[] shape)
        {
            long n = 1;
            foreach (long d in shape) n *= d;
            var arr = new float[n];
            for (int i = 0; i < arr.Length; i++)
                arr[i] = name.Contains("norm") ? 1.0f : (float)(rng.NextDouble() * 0.1 - 0.05);
            tensors.Add((name, "F32", shape, arr));
        }

        int d = tc.HiddenSize;
        int qd = tc.NumAttentionHeads * tc.HeadDim;
        int kvd = tc.NumKeyValueHeads * tc.HeadDim;
        Add("talker.model.text_embedding.weight", tc.TextVocabSize, tc.TextHiddenSize);
        Add("talker.model.codec_embedding.weight", tc.VocabSize, d);
        Add("talker.text_projection.linear_fc1.weight", tc.TextHiddenSize, tc.TextHiddenSize);
        Add("talker.text_projection.linear_fc1.bias", tc.TextHiddenSize);
        Add("talker.text_projection.linear_fc2.weight", d, tc.TextHiddenSize);
        Add("talker.text_projection.linear_fc2.bias", d);
        Add("talker.model.norm.weight", d);
        Add("talker.codec_head.weight", tc.VocabSize, d);

        for (int i = 0; i < tc.NumHiddenLayers; i++)
        {
            string p = $"talker.model.layers.{i}";
            Add($"{p}.input_layernorm.weight", d);
            Add($"{p}.self_attn.q_proj.weight", qd, d);
            Add($"{p}.self_attn.k_proj.weight", kvd, d);
            Add($"{p}.self_attn.v_proj.weight", kvd, d);
            Add($"{p}.self_attn.q_norm.weight", tc.HeadDim);
            Add($"{p}.self_attn.k_norm.weight", tc.HeadDim);
            Add($"{p}.self_attn.o_proj.weight", d, qd);
            Add($"{p}.post_attention_layernorm.weight", d);
            Add($"{p}.mlp.gate_proj.weight", tc.IntermediateSize, d);
            Add($"{p}.mlp.up_proj.weight", tc.IntermediateSize, d);
            Add($"{p}.mlp.down_proj.weight", d, tc.IntermediateSize);
        }

        var cp = tc.CodePredictor;
        int cd = cp.HiddenSize;
        int cqd = cp.NumAttentionHeads * cp.HeadDim;
        int ckvd = cp.NumKeyValueHeads * cp.HeadDim;
        Add("talker.code_predictor.small_to_mtp_projection.weight", cd, d);
        Add("talker.code_predictor.small_to_mtp_projection.bias", cd);
        Add("talker.code_predictor.model.norm.weight", cd);
        for (int i = 0; i < cp.NumHiddenLayers; i++)
        {
            string p = $"talker.code_predictor.model.layers.{i}";
            Add($"{p}.input_layernorm.weight", cd);
            Add($"{p}.self_attn.q_proj.weight", cqd, cd);
            Add($"{p}.self_attn.k_proj.weight", ckvd, cd);
            Add($"{p}.self_attn.v_proj.weight", ckvd, cd);
            Add($"{p}.self_attn.q_norm.weight", cp.HeadDim);
            Add($"{p}.self_attn.k_norm.weight", cp.HeadDim);
            Add($"{p}.self_attn.o_proj.weight", cd, cqd);
            Add($"{p}.post_attention_layernorm.weight", cd);
            Add($"{p}.mlp.gate_proj.weight", cp.IntermediateSize, cd);
            Add($"{p}.mlp.up_proj.weight", cp.IntermediateSize, cd);
            Add($"{p}.mlp.down_proj.weight", cd, cp.IntermediateSize);
        }
        for (int i = 0; i < cp.NumCodeGroups - 1; i++)
        {
            Add($"talker.code_predictor.model.codec_embedding.{i}.weight", cp.VocabSize, d);
            Add($"talker.code_predictor.lm_head.{i}.weight", cp.VocabSize, cd);
        }

        WriteSafetensorsFile(path, tensors);
    }

    private static void WriteSyntheticDecoderSafetensors(string path, Qwen3SpeechDecoderConfig dc)
    {
        var tensors = new List<(string Name, string Dtype, long[] Shape, float[] Data)>();
        var rng = new Random(456);
        void Add(string name, params long[] shape)
        {
            long n = 1;
            foreach (long d in shape) n *= d;
            var arr = new float[n];
            for (int i = 0; i < arr.Length; i++)
            {
                arr[i] = name.Contains("cluster_usage") ? 1.0f
                    : name.Contains("norm") || name.Contains("scale") || name.Contains("gamma") ? 1.0f
                    : name.Contains("alpha") || name.Contains("beta") ? 0.0f
                    : (float)(rng.NextDouble() * 0.1 - 0.05);
            }
            tensors.Add((name, "F32", shape, arr));
        }

        Add("decoder.quantizer.rvq_first.output_proj.weight", dc.CodebookDim, dc.VectorQuantizationDim, 1);
        Add("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", dc.CodebookSize);
        Add("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", dc.CodebookSize, dc.VectorQuantizationDim);
        Add("decoder.quantizer.rvq_rest.output_proj.weight", dc.CodebookDim, dc.VectorQuantizationDim, 1);
        for (int i = 0; i < dc.NumQuantizers - dc.NumSemanticQuantizers; i++)
        {
            Add($"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage", dc.CodebookSize);
            Add($"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum", dc.CodebookSize, dc.VectorQuantizationDim);
        }

        Add("decoder.pre_conv.conv.weight", dc.LatentDim, dc.CodebookDim, 3);
        Add("decoder.pre_conv.conv.bias", dc.LatentDim);
        Add("decoder.pre_transformer.input_proj.weight", dc.HiddenSize, dc.LatentDim);
        Add("decoder.pre_transformer.input_proj.bias", dc.HiddenSize);
        Add("decoder.pre_transformer.output_proj.weight", dc.LatentDim, dc.HiddenSize);
        Add("decoder.pre_transformer.output_proj.bias", dc.LatentDim);
        Add("decoder.pre_transformer.norm.weight", dc.HiddenSize);

        int ptQ = dc.NumAttentionHeads * dc.HeadDim;
        for (int i = 0; i < dc.NumHiddenLayers; i++)
        {
            string p = $"decoder.pre_transformer.layers.{i}";
            Add($"{p}.input_layernorm.weight", dc.HiddenSize);
            Add($"{p}.self_attn.q_proj.weight", ptQ, dc.HiddenSize);
            Add($"{p}.self_attn.k_proj.weight", ptQ, dc.HiddenSize);
            Add($"{p}.self_attn.v_proj.weight", ptQ, dc.HiddenSize);
            Add($"{p}.self_attn.o_proj.weight", dc.HiddenSize, ptQ);
            Add($"{p}.self_attn_layer_scale.scale", dc.HiddenSize);
            Add($"{p}.post_attention_layernorm.weight", dc.HiddenSize);
            Add($"{p}.mlp.gate_proj.weight", dc.IntermediateSize, dc.HiddenSize);
            Add($"{p}.mlp.up_proj.weight", dc.IntermediateSize, dc.HiddenSize);
            Add($"{p}.mlp.down_proj.weight", dc.HiddenSize, dc.IntermediateSize);
            Add($"{p}.mlp_layer_scale.scale", dc.HiddenSize);
        }

        for (int u = 0; u < dc.UpsamplingRatios.Length; u++)
        {
            int r = dc.UpsamplingRatios[u];
            string p = $"decoder.upsample.{u}";
            Add($"{p}.0.conv.weight", dc.LatentDim, dc.LatentDim, r);
            Add($"{p}.0.conv.bias", dc.LatentDim);
            Add($"{p}.1.dwconv.conv.weight", dc.LatentDim, 1, 7);
            Add($"{p}.1.dwconv.conv.bias", dc.LatentDim);
            Add($"{p}.1.norm.weight", dc.LatentDim);
            Add($"{p}.1.norm.bias", dc.LatentDim);
            Add($"{p}.1.pwconv1.weight", dc.LatentDim * 4, dc.LatentDim);
            Add($"{p}.1.pwconv1.bias", dc.LatentDim * 4);
            Add($"{p}.1.pwconv2.weight", dc.LatentDim, dc.LatentDim * 4);
            Add($"{p}.1.pwconv2.bias", dc.LatentDim);
            Add($"{p}.1.gamma", dc.LatentDim);
        }

        Add("decoder.decoder.0.conv.weight", dc.DecoderDim, dc.LatentDim, 7);
        Add("decoder.decoder.0.conv.bias", dc.DecoderDim);
        for (int b = 0; b < dc.UpsampleRates.Length; b++)
        {
            int inD = dc.DecoderDim >> b;
            int outD = dc.DecoderDim >> (b + 1);
            int rate = dc.UpsampleRates[b];
            string p = $"decoder.decoder.{b + 1}.block";
            Add($"{p}.0.alpha", inD);
            Add($"{p}.0.beta", inD);
            Add($"{p}.1.conv.weight", inD, outD, 2 * rate);
            Add($"{p}.1.conv.bias", outD);
            for (int r = 0; r < 3; r++)
            {
                string rp = $"{p}.{r + 2}";
                Add($"{rp}.act1.alpha", outD);
                Add($"{rp}.act1.beta", outD);
                Add($"{rp}.conv1.conv.weight", outD, outD, 7);
                Add($"{rp}.conv1.conv.bias", outD);
                Add($"{rp}.act2.alpha", outD);
                Add($"{rp}.act2.beta", outD);
                Add($"{rp}.conv2.conv.weight", outD, outD, 1);
                Add($"{rp}.conv2.conv.bias", outD);
            }
        }
        int finD = dc.DecoderDim >> dc.UpsampleRates.Length;
        Add("decoder.decoder.5.alpha", finD);
        Add("decoder.decoder.5.beta", finD);
        Add("decoder.decoder.6.conv.weight", 1, finD, 7);
        Add("decoder.decoder.6.conv.bias", 1);

        WriteSafetensorsFile(path, tensors);
    }

    private static void WriteSafetensorsFile(string path, List<(string Name, string Dtype, long[] Shape, float[] Data)> tensors)
    {
        using var ms = new MemoryStream();
        using var writer = new Utf8JsonWriter(ms);
        writer.WriteStartObject();
        ulong offset = 0;
        foreach (var t in tensors)
        {
            ulong bytes = (ulong)(t.Data.Length * sizeof(float));
            writer.WriteStartObject(t.Name);
            writer.WriteString("dtype", t.Dtype);
            writer.WriteStartArray("shape");
            foreach (long d in t.Shape) writer.WriteNumberValue(d);
            writer.WriteEndArray();
            writer.WriteStartArray("data_offsets");
            writer.WriteNumberValue(offset);
            writer.WriteNumberValue(offset + bytes);
            writer.WriteEndArray();
            writer.WriteEndObject();
            offset += bytes;
        }
        writer.WriteEndObject();
        writer.Flush();

        byte[] header = ms.ToArray();
        using var fs = File.Create(path);
        fs.Write(BitConverter.GetBytes((ulong)header.Length));
        fs.Write(header);
        foreach (var t in tensors)
        {
            var buf = new byte[t.Data.Length * sizeof(float)];
            Buffer.BlockCopy(t.Data, 0, buf, 0, buf.Length);
            fs.Write(buf);
        }
    }

    [Fact]
    public void Q8_0Quantizer_RoundTripsBF16WithinTolerance()
    {
        const int Rows = 4;
        const int Cols = 64;
        var src = new ushort[Rows * Cols];
        var expected = new float[Rows * Cols];
        var rng = new Random(99);
        for (int i = 0; i < src.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0);
            uint bits = BitConverter.SingleToUInt32Bits(v) & 0xFFFF0000u;
            src[i] = (ushort)(bits >> 16);
            expected[i] = BitConverter.UInt32BitsToSingle(bits);
        }

        byte[] q8;
        fixed (ushort* pSrc = src)
            q8 = Qwen3WeightContext.QuantizeRowMajorToQ8_0((byte*)pSrc, Glacier.Inference.Gguf.GgufType.BF16, Rows, Cols);

        Assert.Equal(Rows * (Cols / 32) * 34, q8.Length);
        fixed (byte* pQ8 = q8)
        {
            var blk = (Glacier.Inference.Quant.BlockQ8_0*)pQ8;
            float maxErr = 0f;
            for (int r = 0; r < Rows; r++)
            {
                for (int b = 0; b < Cols / 32; b++)
                {
                    var cur = blk[r * (Cols / 32) + b];
                    float d = (float)cur.Delta;
                    for (int k = 0; k < 32; k++)
                    {
                        float deq = cur.Qs[k] * d;
                        float err = MathF.Abs(deq - expected[r * Cols + b * 32 + k]);
                        if (err > maxErr) maxErr = err;
                    }
                }
            }
            Assert.True(maxErr < 0.015f, $"Max Q8_0 round-trip error too large: {maxErr}");
        }
    }

    [Fact]
    public void WavLoader_DecodesStereo48kPcm16AndResamplesTo24kMono()
    {
        const int SrcRate = 48000;
        const int SrcFrames = 4800; // 100 ms
        const short Channels = 2;
        int dataBytes = SrcFrames * Channels * 2;
        var wav = new byte[44 + dataBytes];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(wav, 0);
        BitConverter.GetBytes(36 + dataBytes).CopyTo(wav, 4);
        Encoding.ASCII.GetBytes("WAVE").CopyTo(wav, 8);
        Encoding.ASCII.GetBytes("fmt ").CopyTo(wav, 12);
        BitConverter.GetBytes(16).CopyTo(wav, 16);
        BitConverter.GetBytes((short)1).CopyTo(wav, 20);
        BitConverter.GetBytes(Channels).CopyTo(wav, 22);
        BitConverter.GetBytes(SrcRate).CopyTo(wav, 24);
        BitConverter.GetBytes(SrcRate * Channels * 2).CopyTo(wav, 28);
        BitConverter.GetBytes((short)(Channels * 2)).CopyTo(wav, 32);
        BitConverter.GetBytes((short)16).CopyTo(wav, 34);
        Encoding.ASCII.GetBytes("data").CopyTo(wav, 36);
        BitConverter.GetBytes(dataBytes).CopyTo(wav, 40);

        for (int i = 0; i < SrcFrames; i++)
        {
            short s = (short)(MathF.Sin(2f * MathF.PI * 440f * i / SrcRate) * 16000f);
            BitConverter.GetBytes(s).CopyTo(wav, 44 + i * 4);
            BitConverter.GetBytes(s).CopyTo(wav, 44 + i * 4 + 2);
        }

        float[] mono24k = Qwen3SpeakerEncoder.LoadWavTo24kMono(wav);
        Assert.Equal(2400, mono24k.Length);
        foreach (float x in mono24k)
        {
            Assert.True(float.IsFinite(x));
            Assert.InRange(x, -1.0f, 1.0f);
        }
    }

    [Fact]
    public void SpeakerEncoder_SyntheticEcapaTdnn_ProducesFiniteEmbeddingAndMelShape()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"qwen3_spk_{Guid.NewGuid():N}.safetensors");
        try
        {
            var tensors = new List<(string Name, string Dtype, long[] Shape, float[] Data)>();
            var rng = new Random(77);
            void Add(string name, params long[] shape)
            {
                long n = 1;
                foreach (long dim in shape) n *= dim;
                var arr = new float[n];
                for (int i = 0; i < arr.Length; i++)
                    arr[i] = (float)(rng.NextDouble() * 0.04 - 0.02);
                tensors.Add((name, "F32", shape, arr));
            }

            const int H = 16;
            const int Mfa = H * 3;
            const int Part = H / 8;
            const int Se = 8;
            const int AspAttn = 8;
            const int Enc = 32;

            Add("speaker_encoder.blocks.0.conv.weight", H, 128, 5);
            Add("speaker_encoder.blocks.0.conv.bias", H);
            for (int b = 1; b <= 3; b++)
            {
                string p = $"speaker_encoder.blocks.{b}";
                Add($"{p}.tdnn1.conv.weight", H, H, 1);
                Add($"{p}.tdnn1.conv.bias", H);
                for (int r = 0; r < 7; r++)
                {
                    Add($"{p}.res2net_block.blocks.{r}.conv.weight", Part, Part, 3);
                    Add($"{p}.res2net_block.blocks.{r}.conv.bias", Part);
                }
                Add($"{p}.tdnn2.conv.weight", H, H, 1);
                Add($"{p}.tdnn2.conv.bias", H);
                Add($"{p}.se_block.conv1.weight", Se, H, 1);
                Add($"{p}.se_block.conv1.bias", Se);
                Add($"{p}.se_block.conv2.weight", H, Se, 1);
                Add($"{p}.se_block.conv2.bias", H);
            }
            Add("speaker_encoder.mfa.conv.weight", Mfa, Mfa, 1);
            Add("speaker_encoder.mfa.conv.bias", Mfa);
            Add("speaker_encoder.asp.tdnn.conv.weight", AspAttn, Mfa * 3, 1);
            Add("speaker_encoder.asp.tdnn.conv.bias", AspAttn);
            Add("speaker_encoder.asp.conv.weight", Mfa, AspAttn, 1);
            Add("speaker_encoder.asp.conv.bias", Mfa);
            Add("speaker_encoder.fc.weight", Enc, Mfa * 2, 1);
            Add("speaker_encoder.fc.bias", Enc);

            WriteSafetensorsFile(tmp, tensors);
            using var st = Glacier.Inference.Format.SafetensorsFile.Open(tmp);
            Assert.True(Qwen3SpeakerEncoder.HasSpeakerEncoder(st));
            using var ctx = new Qwen3WeightContext(st, MediaDevicePreference.Cpu, enableGpu: false);
            var enc = new Qwen3SpeakerEncoder(ctx, expectedEncDim: Enc);

            var pcm = new float[2400];
            for (int i = 0; i < pcm.Length; i++)
                pcm[i] = 0.25f * MathF.Sin(2f * MathF.PI * 220f * i / 24000f);

            float[] mel = enc.ComputeMelSpectrogram(pcm, out int frames);
            Assert.True(frames > 0);
            Assert.Equal(Qwen3SpeakerEncoder.NumMels * frames, mel.Length);
            foreach (float m in mel)
                Assert.True(float.IsFinite(m));

            float[] emb = enc.ForwardFromMel(mel, frames);
            Assert.Equal(Enc, emb.Length);
            foreach (float e in emb)
                Assert.True(float.IsFinite(e));
        }
        finally
        {
            if (File.Exists(tmp))
                File.Delete(tmp);
        }
    }

    [Fact]
    public void SimdSnakeBeta_MatchesScalarReferenceWithinTolerance()
    {
        const int Channels = 6;
        const int Length = 73; // intentionally not a multiple of 16, 8, or 4 to cover all SIMD tails
        var rng = new Random(2026);
        var actual = new float[Channels * Length];
        var expected = new float[Channels * Length];
        var rawAlpha = new float[Channels];
        var rawBeta = new float[Channels];

        for (int c = 0; c < Channels; c++)
        {
            rawAlpha[c] = (float)(rng.NextDouble() * 3.0 - 1.5);
            rawBeta[c] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }
        for (int i = 0; i < actual.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 12.0 - 6.0);
            actual[i] = v;
            expected[i] = v;
        }

        Qwen3TtsOps.PrecomputeSnakeParams(rawAlpha, rawBeta, out float[] expA, out float[] invB);
        Qwen3TtsOps.SnakeBetaInPlace(actual, Channels, Length, expA, invB);

        float maxErr = 0f;
        for (int c = 0; c < Channels; c++)
        {
            float a = expA[c];
            float ib = invB[c];
            for (int t = 0; t < Length; t++)
            {
                int idx = c * Length + t;
                float x = expected[idx];
                float s = MathF.Sin(x * a);
                float refVal = x + ib * s * s;
                float err = MathF.Abs(actual[idx] - refVal);
                if (err > maxErr) maxErr = err;
            }
        }
        Assert.True(maxErr < 1e-5f, $"SIMD SnakeBeta max error {maxErr} exceeded 1e-5f.");
    }

    [Fact]
    public void PrepackedCausalConvTranspose1D_MatchesReferenceWithinTolerance()
    {
        const int InCh = 24;
        const int OutCh = 16;
        const int Len = 19;
        const int Kernel = 8;
        const int Stride = 4;
        var rng = new Random(31415);

        var input = new float[InCh * Len];
        var weight = new float[InCh * OutCh * Kernel];
        var bias = new float[OutCh];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < weight.Length; i++) weight[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

        float[] refOut = Qwen3TtsOps.CausalConvTranspose1D(input, weight, bias, InCh, OutCh, Len, Kernel, Stride);
        float[] packed = Qwen3TtsOps.PrepackConvTransposeWeight(weight, InCh, OutCh, Kernel);
        float[] fastOut = Qwen3TtsOps.CausalConvTranspose1DPrepacked(input, packed, bias, InCh, OutCh, Len, Kernel, Stride);

        Assert.Equal(refOut.Length, fastOut.Length);
        float maxErr = 0f;
        for (int i = 0; i < refOut.Length; i++)
        {
            float err = MathF.Abs(refOut[i] - fastOut[i]);
            if (err > maxErr) maxErr = err;
        }
        Assert.True(maxErr < 1e-4f, $"Prepacked CausalConvTranspose1D max error {maxErr} exceeded 1e-4f.");
    }

    [Fact]
    public void StreamingCodeGeneration_MatchesBatchChunkStitching()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), $"qwen3_stream_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var cfg = new Qwen3TtsConfig
            {
                TtsBosTokenId = 2,
                TtsEosTokenId = 3,
                TtsPadTokenId = 1,
                Talker = new Qwen3TalkerConfig
                {
                    HiddenSize = 16,
                    TextHiddenSize = 16,
                    TextVocabSize = 32,
                    VocabSize = 16,
                    IntermediateSize = 32,
                    NumHiddenLayers = 1,
                    NumAttentionHeads = 2,
                    NumKeyValueHeads = 1,
                    HeadDim = 8,
                    NumCodeGroups = 4,
                    CodecPadId = 4,
                    CodecBosId = 5,
                    CodecEosTokenId = 6,
                    CodecThinkId = 7,
                    CodecNothinkId = 8,
                    CodecThinkBosId = 9,
                    CodecThinkEosId = 10,
                    CodecLanguageId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase) { ["english"] = 11 },
                    CodePredictor = new Qwen3CodePredictorConfig
                    {
                        HiddenSize = 8,
                        IntermediateSize = 16,
                        NumHiddenLayers = 1,
                        NumAttentionHeads = 2,
                        NumKeyValueHeads = 1,
                        HeadDim = 4,
                        VocabSize = 8,
                        NumCodeGroups = 4
                    }
                },
                SpeechDecoder = new Qwen3SpeechDecoderConfig
                {
                    LatentDim = 8,
                    CodebookDim = 8,
                    CodebookSize = 8,
                    DecoderDim = 16,
                    HiddenSize = 8,
                    IntermediateSize = 16,
                    NumHiddenLayers = 1,
                    NumAttentionHeads = 2,
                    NumKeyValueHeads = 2,
                    HeadDim = 4,
                    NumQuantizers = 4,
                    NumSemanticQuantizers = 1,
                    SlidingWindow = 8,
                    UpsampleRates = [2],
                    UpsamplingRatios = [2],
                    OutputSampleRate = 24000,
                    DecodeUpsampleRate = 4,
                    VectorQuantizationDim = 4
                },
                Generation = new Qwen3GenerationDefaults { DoSample = false, SubtalkerDoSample = false, MaxNewTokens = 10 }
            };

            string talkerPath = Path.Combine(tmpDir, "model.safetensors");
            string speechPath = Path.Combine(tmpDir, "speech.safetensors");
            WriteSyntheticTalkerSafetensors(talkerPath, cfg.Talker);
            WriteSyntheticDecoderSafetensors(speechPath, cfg.SpeechDecoder);

            using var talker = new Qwen3TalkerModel(talkerPath, cfg, MediaDevicePreference.Cpu, enableGpu: false);
            int[] assistantIds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            int[,] batchCodes = talker.GenerateCodes(assistantIds, [1, 2, 3], language: "english", maxNewTokens: 9, doSample: false, rng: new Random(7));

            var emitted = new List<(int[,] Sub, int Trim)>();
            int[,] streamCodes = talker.GenerateCodesStreaming(
                assistantIds,
                [1, 2, 3],
                onChunk: (sub, trim) => emitted.Add((sub, trim)),
                chunkFrames: 3,
                leftContextFrames: 2,
                language: "english",
                maxNewTokens: 9,
                doSample: false,
                rng: new Random(7));

            int numQ = batchCodes.GetLength(0);
            int totalFrames = batchCodes.GetLength(1);
            Assert.Equal(numQ, streamCodes.GetLength(0));
            Assert.Equal(totalFrames, streamCodes.GetLength(1));
            Assert.True(emitted.Count >= 1);

            // Stitch streamed chunks after trimming left context and assert exact identity with batch codes.
            var stitched = new List<int[]>();
            foreach (var (sub, trim) in emitted)
            {
                for (int t = trim; t < sub.GetLength(1); t++)
                {
                    var frame = new int[numQ];
                    for (int q = 0; q < numQ; q++)
                        frame[q] = sub[q, t];
                    stitched.Add(frame);
                }
            }

            Assert.Equal(totalFrames, stitched.Count);
            for (int t = 0; t < totalFrames; t++)
            {
                for (int q = 0; q < numQ; q++)
                {
                    Assert.Equal(batchCodes[q, t], streamCodes[q, t]);
                    Assert.Equal(batchCodes[q, t], stitched[t][q]);
                }
            }
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void StatefulStreamingDecoder_MatchesFullBatchDecodeWithinTolerance()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), $"qwen3_stateful_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var dc = new Qwen3SpeechDecoderConfig
            {
                LatentDim = 8,
                CodebookDim = 8,
                CodebookSize = 8,
                DecoderDim = 16,
                HiddenSize = 8,
                IntermediateSize = 16,
                NumHiddenLayers = 2,
                NumAttentionHeads = 2,
                NumKeyValueHeads = 2,
                HeadDim = 4,
                NumQuantizers = 4,
                NumSemanticQuantizers = 1,
                SlidingWindow = 4,
                UpsampleRates = [2, 2],
                UpsamplingRatios = [2, 2],
                OutputSampleRate = 24000,
                DecodeUpsampleRate = 16,
                VectorQuantizationDim = 4
            };
            string speechPath = Path.Combine(tmpDir, "speech.safetensors");
            WriteSyntheticDecoderSafetensors(speechPath, dc);

            var rng = new Random(1337);
            const int TotalFrames = 9;
            var codes = new int[dc.NumQuantizers, TotalFrames];
            for (int q = 0; q < dc.NumQuantizers; q++)
                for (int t = 0; t < TotalFrames; t++)
                    codes[q, t] = rng.Next(0, dc.CodebookSize);

            using var decoder = new Qwen3SpeechDecoder(speechPath, dc, MediaDevicePreference.Cpu, enableGpu: false);
            float[] fullWav = decoder.Decode(codes);
            Assert.Equal(TotalFrames * dc.DecodeUpsampleRate, fullWav.Length);

            using var session = decoder.CreateStreamSession();
            int[] splits = [3, 4, 2];
            var streamed = new float[fullWav.Length];
            int pos = 0;
            int outOff = 0;
            foreach (int len in splits)
            {
                var sub = new int[dc.NumQuantizers, len];
                for (int q = 0; q < dc.NumQuantizers; q++)
                    for (int t = 0; t < len; t++)
                        sub[q, t] = codes[q, pos + t];
                float[] chunk = session.DecodeNextChunk(sub);
                Assert.Equal(len * dc.DecodeUpsampleRate, chunk.Length);
                Array.Copy(chunk, 0, streamed, outOff, chunk.Length);
                pos += len;
                outOff += chunk.Length;
            }

            float maxErr = 0f;
            for (int i = 0; i < fullWav.Length; i++)
            {
                Assert.True(float.IsFinite(streamed[i]));
                float err = MathF.Abs(fullWav[i] - streamed[i]);
                if (err > maxErr) maxErr = err;
            }
            Assert.True(maxErr < 1e-4f, $"Stateful streaming decoder maxAbsErr={maxErr} exceeded 1e-4f.");
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void GpuSpeechDecoder_MatchesCpuReferenceWithinFp16Tolerance()
    {
        if (!MediaGpuRuntime.IsAnyGpuAvailable &&
            !(OperatingSystem.IsMacOS() && Glacier.Inference.Gpu.MetalContext.IsSupported))
            return;

        string tmpDir = Path.Combine(Path.GetTempPath(), $"qwen3_gpudec_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            // All channel dims multiples of 32 so GPU FP16 Tensor-Core/WMMA path activates.
            var dc = new Qwen3SpeechDecoderConfig
            {
                LatentDim = 32,
                CodebookDim = 32,
                CodebookSize = 16,
                DecoderDim = 64,
                HiddenSize = 32,
                IntermediateSize = 64,
                NumHiddenLayers = 1,
                NumAttentionHeads = 2,
                NumKeyValueHeads = 2,
                HeadDim = 16,
                NumQuantizers = 4,
                NumSemanticQuantizers = 1,
                SlidingWindow = 8,
                UpsampleRates = [2],
                UpsamplingRatios = [2],
                OutputSampleRate = 24000,
                DecodeUpsampleRate = 4,
                VectorQuantizationDim = 16
            };
            string speechPath = Path.Combine(tmpDir, "speech.safetensors");
            WriteSyntheticDecoderSafetensors(speechPath, dc);

            var rng = new Random(9001);
            const int TotalFrames = 12;
            var codes = new int[dc.NumQuantizers, TotalFrames];
            for (int q = 0; q < dc.NumQuantizers; q++)
                for (int t = 0; t < TotalFrames; t++)
                    codes[q, t] = rng.Next(0, dc.CodebookSize);

            using var cpuDec = new Qwen3SpeechDecoder(speechPath, dc, MediaDevicePreference.Cpu, enableGpu: false);
            float[] cpuWav = cpuDec.Decode(codes);

            using var gpuDec = new Qwen3SpeechDecoder(speechPath, dc, MediaDevicePreference.Auto, enableGpu: true);
            Assert.True(gpuDec.IsGpuActive, $"Expected GPU decoder active, got {gpuDec.ActiveBackend}");

            float[] gpuWav = gpuDec.Decode(codes);
            Assert.Equal(cpuWav.Length, gpuWav.Length);
            AssertParity(cpuWav, gpuWav, minCosSim: 0.9995, label: $"{gpuDec.ActiveBackend} batch");

            // Stateful zero-redundancy GPU streaming parity
            using var session = gpuDec.CreateStreamSession();
            int[] splits = [5, 4, 3];
            var streamed = new float[gpuWav.Length];
            int pos = 0, outOff = 0;
            foreach (int len in splits)
            {
                var sub = new int[dc.NumQuantizers, len];
                for (int q = 0; q < dc.NumQuantizers; q++)
                    for (int t = 0; t < len; t++)
                        sub[q, t] = codes[q, pos + t];
                float[] chunk = session.DecodeNextChunk(sub);
                Array.Copy(chunk, 0, streamed, outOff, chunk.Length);
                pos += len;
                outOff += chunk.Length;
            }
            AssertParity(gpuWav, streamed, minCosSim: 0.9995, label: $"{gpuDec.ActiveBackend} stream");
        }
        finally
        {
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    private static void AssertParity(float[] expected, float[] actual, double minCosSim, string label)
    {
        double dot = 0, na = 0, nb = 0;
        float maxAbs = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{label}: non-finite at {i}");
            float diff = MathF.Abs(expected[i] - actual[i]);
            if (diff > maxAbs) maxAbs = diff;
            dot += (double)expected[i] * actual[i];
            na += (double)expected[i] * expected[i];
            nb += (double)actual[i] * actual[i];
        }
        double cos = (na > 0 && nb > 0) ? dot / (Math.Sqrt(na) * Math.Sqrt(nb)) : 1.0;
        Assert.True(cos >= minCosSim || maxAbs < 1e-4f, $"{label}: cosSim={cos:F6}, maxAbsErr={maxAbs:F6}");
    }
}
