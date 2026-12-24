namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

/// <summary>
/// Talker (primary 12.5 Hz autoregressive speech-LLM) configuration parsed from Hugging Face <c>config.json</c>.
/// </summary>
public sealed class Qwen3TalkerConfig
{
    public int HiddenSize { get; init; } = 2048;
    public int TextHiddenSize { get; init; } = 2048;
    public int TextVocabSize { get; init; } = 151936;
    public int VocabSize { get; init; } = 3072;
    public int IntermediateSize { get; init; } = 6144;
    public int NumHiddenLayers { get; init; } = 28;
    public int NumAttentionHeads { get; init; } = 16;
    public int NumKeyValueHeads { get; init; } = 8;
    public int HeadDim { get; init; } = 128;
    public int NumCodeGroups { get; init; } = 16;
    public float RmsNormEps { get; init; } = 1e-6f;
    public float RopeTheta { get; init; } = 1_000_000f;
    public int CodecPadId { get; init; } = 2148;
    public int CodecBosId { get; init; } = 2149;
    public int CodecEosTokenId { get; init; } = 2150;
    public int CodecThinkId { get; init; } = 2154;
    public int CodecNothinkId { get; init; } = 2155;
    public int CodecThinkBosId { get; init; } = 2156;
    public int CodecThinkEosId { get; init; } = 2157;
    public Dictionary<string, int> CodecLanguageId { get; init; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, int> SpkId { get; init; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, string?> SpkIsDialect { get; init; } = new(StringComparer.OrdinalIgnoreCase);
    public Qwen3CodePredictorConfig CodePredictor { get; init; } = new();
}

/// <summary>
/// 5-layer GQA sub-talker predicting residual codebooks <c>1..15</c> from each Talker frame hidden state.
/// </summary>
public sealed class Qwen3CodePredictorConfig
{
    public int HiddenSize { get; init; } = 1024;
    public int IntermediateSize { get; init; } = 3072;
    public int NumHiddenLayers { get; init; } = 5;
    public int NumAttentionHeads { get; init; } = 16;
    public int NumKeyValueHeads { get; init; } = 8;
    public int HeadDim { get; init; } = 128;
    public int VocabSize { get; init; } = 2048;
    public int NumCodeGroups { get; init; } = 16;
    public float RmsNormEps { get; init; } = 1e-6f;
    public float RopeTheta { get; init; } = 1_000_000f;
}

/// <summary>
/// 12Hz speech tokenizer decoder configuration parsed from <c>speech_tokenizer/config.json</c>.
/// </summary>
public sealed class Qwen3SpeechDecoderConfig
{
    public int LatentDim { get; init; } = 1024;
    public int CodebookDim { get; init; } = 512;
    public int CodebookSize { get; init; } = 2048;
    public int DecoderDim { get; init; } = 1536;
    public int HiddenSize { get; init; } = 512;
    public int IntermediateSize { get; init; } = 1024;
    public int NumHiddenLayers { get; init; } = 8;
    public int NumAttentionHeads { get; init; } = 16;
    public int NumKeyValueHeads { get; init; } = 16;
    public int HeadDim { get; init; } = 64;
    public int NumQuantizers { get; init; } = 16;
    public int NumSemanticQuantizers { get; init; } = 1;
    public float RmsNormEps { get; init; } = 1e-5f;
    public float RopeTheta { get; init; } = 10_000f;
    public int SlidingWindow { get; init; } = 72;
    public int[] UpsampleRates { get; init; } = [8, 5, 4, 3];
    public int[] UpsamplingRatios { get; init; } = [2, 2];
    public int OutputSampleRate { get; init; } = 24000;
    public int DecodeUpsampleRate { get; init; } = 1920;
    public int VectorQuantizationDim { get; init; } = 256;
}

/// <summary>
/// Sampling defaults parsed from optional <c>generation_config.json</c>.
/// </summary>
public sealed class Qwen3GenerationDefaults
{
    public bool DoSample { get; init; } = true;
    public int TopK { get; init; } = 50;
    public float TopP { get; init; } = 1.0f;
    public float Temperature { get; init; } = 0.9f;
    public float RepetitionPenalty { get; init; } = 1.05f;
    public bool SubtalkerDoSample { get; init; } = true;
    public int SubtalkerTopK { get; init; } = 50;
    public float SubtalkerTopP { get; init; } = 1.0f;
    public float SubtalkerTemperature { get; init; } = 0.9f;
    public int MaxNewTokens { get; init; } = 2048;
}

/// <summary>
/// Complete AOT-safe configuration for <c>Qwen3-TTS-12Hz</c> loaded via <see cref="JsonDocument"/>.
/// </summary>
public sealed class Qwen3TtsConfig
{
    public string ModelType { get; init; } = "qwen3_tts";
    public string TtsModelType { get; init; } = "voice_design";
    public string TtsModelSize { get; init; } = "1b7";
    public string TokenizerType { get; init; } = "qwen3_tts_tokenizer_12hz";
    public int ImStartTokenId { get; init; } = 151644;
    public int ImEndTokenId { get; init; } = 151645;
    public int AssistantTokenId { get; init; } = 77091;
    public int TtsBosTokenId { get; init; } = 151672;
    public int TtsEosTokenId { get; init; } = 151673;
    public int TtsPadTokenId { get; init; } = 151671;
    public Qwen3TalkerConfig Talker { get; init; } = new();
    public Qwen3SpeechDecoderConfig SpeechDecoder { get; init; } = new();
    public Qwen3GenerationDefaults Generation { get; init; } = new();
    public int SpeakerEncoderDim { get; init; } = 2048;
    public int SpeakerEncoderSampleRate { get; init; } = 24000;

    public string ModelId => TtsModelSize switch
    {
        "0b6" or "0.6b" => "qwen3-tts-0.6b",
        _ => "qwen3-tts-1.7b"
    };

    public static bool IsQwen3TtsDirectory(string directory)
    {
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
            return false;

        string cfgPath = Path.Combine(directory, "config.json");
        string modelPath = Path.Combine(directory, "model.safetensors");
        string tokPath = Path.Combine(directory, "speech_tokenizer", "model.safetensors");
        if (!File.Exists(cfgPath) || !File.Exists(modelPath) || !File.Exists(tokPath))
            return false;

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(cfgPath));
            return doc.RootElement.TryGetProperty("model_type", out var mt) &&
                   string.Equals(mt.GetString(), "qwen3_tts", StringComparison.OrdinalIgnoreCase);
        }
        catch
        {
            return false;
        }
    }

    public static Qwen3TtsConfig LoadFromDirectory(string modelDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        string cfgPath = Path.Combine(modelDirectory, "config.json");
        string speechCfgPath = Path.Combine(modelDirectory, "speech_tokenizer", "config.json");
        string genCfgPath = Path.Combine(modelDirectory, "generation_config.json");

        if (!File.Exists(cfgPath))
            throw new FileNotFoundException($"Qwen3-TTS config.json not found at '{cfgPath}'.", cfgPath);
        if (!File.Exists(speechCfgPath))
            throw new FileNotFoundException($"Qwen3-TTS speech_tokenizer/config.json not found at '{speechCfgPath}'.", speechCfgPath);

        string mainJson = File.ReadAllText(cfgPath);
        string speechJson = File.ReadAllText(speechCfgPath);
        string? genJson = File.Exists(genCfgPath) ? File.ReadAllText(genCfgPath) : null;
        return Parse(mainJson, speechJson, genJson);
    }

    public static Qwen3TtsConfig Parse(string configJson, string speechTokenizerConfigJson, string? generationConfigJson = null)
    {
        using var mainDoc = JsonDocument.Parse(configJson);
        JsonElement root = mainDoc.RootElement;

        string modelType = GetString(root, "model_type", "qwen3_tts");
        if (!string.Equals(modelType, "qwen3_tts", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Expected model_type 'qwen3_tts', found '{modelType}'.");

        Qwen3TalkerConfig talker = root.TryGetProperty("talker_config", out var tc)
            ? ParseTalkerConfig(tc)
            : new Qwen3TalkerConfig();

        Qwen3SpeechDecoderConfig decoder;
        using (var spDoc = JsonDocument.Parse(speechTokenizerConfigJson))
        {
            decoder = ParseSpeechDecoderConfig(spDoc.RootElement);
        }

        Qwen3GenerationDefaults gen = !string.IsNullOrWhiteSpace(generationConfigJson)
            ? ParseGenerationDefaults(generationConfigJson)
            : new Qwen3GenerationDefaults();

        int spkEncDim = 2048;
        int spkEncSr = 24000;
        if (root.TryGetProperty("speaker_encoder_config", out var sec) && sec.ValueKind == JsonValueKind.Object)
        {
            spkEncDim = GetInt(sec, "enc_dim", 2048);
            spkEncSr = GetInt(sec, "sample_rate", 24000);
        }

        return new Qwen3TtsConfig
        {
            ModelType = modelType,
            TtsModelType = GetString(root, "tts_model_type", "voice_design"),
            TtsModelSize = GetString(root, "tts_model_size", "1b7"),
            TokenizerType = GetString(root, "tokenizer_type", "qwen3_tts_tokenizer_12hz"),
            ImStartTokenId = GetInt(root, "im_start_token_id", 151644),
            ImEndTokenId = GetInt(root, "im_end_token_id", 151645),
            AssistantTokenId = GetInt(root, "assistant_token_id", 77091),
            TtsBosTokenId = GetInt(root, "tts_bos_token_id", 151672),
            TtsEosTokenId = GetInt(root, "tts_eos_token_id", 151673),
            TtsPadTokenId = GetInt(root, "tts_pad_token_id", 151671),
            Talker = talker,
            SpeechDecoder = decoder,
            Generation = gen,
            SpeakerEncoderDim = spkEncDim,
            SpeakerEncoderSampleRate = spkEncSr
        };
    }

    private static Qwen3TalkerConfig ParseTalkerConfig(JsonElement tc)
    {
        int hiddenSize = GetInt(tc, "hidden_size", 2048);
        int numHeads = GetInt(tc, "num_attention_heads", 16);
        int headDim = GetInt(tc, "head_dim", hiddenSize / Math.Max(1, numHeads));

        var langMap = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        if (tc.TryGetProperty("codec_language_id", out var langEl) && langEl.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in langEl.EnumerateObject())
            {
                if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out int id))
                    langMap[prop.Name] = id;
            }
        }

        var spkMap = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        if (tc.TryGetProperty("spk_id", out var spkEl) && spkEl.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in spkEl.EnumerateObject())
            {
                if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out int id))
                    spkMap[prop.Name] = id;
            }
        }

        var dialectMap = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);
        if (tc.TryGetProperty("spk_is_dialect", out var dEl) && dEl.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in dEl.EnumerateObject())
            {
                dialectMap[prop.Name] = prop.Value.ValueKind == JsonValueKind.String ? prop.Value.GetString() : null;
            }
        }

        Qwen3CodePredictorConfig cp = tc.TryGetProperty("code_predictor_config", out var cpEl)
            ? ParseCodePredictorConfig(cpEl)
            : new Qwen3CodePredictorConfig();

        return new Qwen3TalkerConfig
        {
            HiddenSize = hiddenSize,
            TextHiddenSize = GetInt(tc, "text_hidden_size", hiddenSize),
            TextVocabSize = GetInt(tc, "text_vocab_size", 151936),
            VocabSize = GetInt(tc, "vocab_size", 3072),
            IntermediateSize = GetInt(tc, "intermediate_size", 6144),
            NumHiddenLayers = GetInt(tc, "num_hidden_layers", 28),
            NumAttentionHeads = numHeads,
            NumKeyValueHeads = GetInt(tc, "num_key_value_heads", 8),
            HeadDim = headDim,
            NumCodeGroups = GetInt(tc, "num_code_groups", 16),
            RmsNormEps = GetFloat(tc, "rms_norm_eps", 1e-6f),
            RopeTheta = GetFloat(tc, "rope_theta", 1_000_000f),
            CodecPadId = GetInt(tc, "codec_pad_id", 2148),
            CodecBosId = GetInt(tc, "codec_bos_id", 2149),
            CodecEosTokenId = GetInt(tc, "codec_eos_token_id", 2150),
            CodecThinkId = GetInt(tc, "codec_think_id", 2154),
            CodecNothinkId = GetInt(tc, "codec_nothink_id", 2155),
            CodecThinkBosId = GetInt(tc, "codec_think_bos_id", 2156),
            CodecThinkEosId = GetInt(tc, "codec_think_eos_id", 2157),
            CodecLanguageId = langMap,
            SpkId = spkMap,
            SpkIsDialect = dialectMap,
            CodePredictor = cp
        };
    }

    private static Qwen3CodePredictorConfig ParseCodePredictorConfig(JsonElement cp)
    {
        int hiddenSize = GetInt(cp, "hidden_size", 1024);
        int numHeads = GetInt(cp, "num_attention_heads", 16);
        return new Qwen3CodePredictorConfig
        {
            HiddenSize = hiddenSize,
            IntermediateSize = GetInt(cp, "intermediate_size", 3072),
            NumHiddenLayers = GetInt(cp, "num_hidden_layers", 5),
            NumAttentionHeads = numHeads,
            NumKeyValueHeads = GetInt(cp, "num_key_value_heads", 8),
            HeadDim = GetInt(cp, "head_dim", 128),
            VocabSize = GetInt(cp, "vocab_size", 2048),
            NumCodeGroups = GetInt(cp, "num_code_groups", 16),
            RmsNormEps = GetFloat(cp, "rms_norm_eps", 1e-6f),
            RopeTheta = GetFloat(cp, "rope_theta", 1_000_000f)
        };
    }

    private static Qwen3SpeechDecoderConfig ParseSpeechDecoderConfig(JsonElement spRoot)
    {
        int outputSr = GetInt(spRoot, "output_sample_rate", 24000);
        int decodeUpsample = GetInt(spRoot, "decode_upsample_rate", 1920);
        JsonElement dc = spRoot.TryGetProperty("decoder_config", out var decEl) ? decEl : spRoot;

        int hidden = GetInt(dc, "hidden_size", 512);
        int numHeads = GetInt(dc, "num_attention_heads", 16);
        int[] upsampleRates = GetIntArray(dc, "upsample_rates") ?? [8, 5, 4, 3];
        int[] upsamplingRatios = GetIntArray(dc, "upsampling_ratios") ?? [2, 2];

        return new Qwen3SpeechDecoderConfig
        {
            LatentDim = GetInt(dc, "latent_dim", 1024),
            CodebookDim = GetInt(dc, "codebook_dim", 512),
            CodebookSize = GetInt(dc, "codebook_size", 2048),
            DecoderDim = GetInt(dc, "decoder_dim", 1536),
            HiddenSize = hidden,
            IntermediateSize = GetInt(dc, "intermediate_size", 1024),
            NumHiddenLayers = GetInt(dc, "num_hidden_layers", 8),
            NumAttentionHeads = numHeads,
            NumKeyValueHeads = GetInt(dc, "num_key_value_heads", numHeads),
            HeadDim = GetInt(dc, "head_dim", 64),
            NumQuantizers = GetInt(dc, "num_quantizers", 16),
            NumSemanticQuantizers = GetInt(dc, "num_semantic_quantizers", 1),
            RmsNormEps = GetFloat(dc, "rms_norm_eps", 1e-5f),
            RopeTheta = GetFloat(dc, "rope_theta", 10_000f),
            SlidingWindow = GetInt(dc, "sliding_window", 72),
            UpsampleRates = upsampleRates,
            UpsamplingRatios = upsamplingRatios,
            OutputSampleRate = outputSr,
            DecodeUpsampleRate = decodeUpsample,
            VectorQuantizationDim = 256
        };
    }

    private static Qwen3GenerationDefaults ParseGenerationDefaults(string genJson)
    {
        using var doc = JsonDocument.Parse(genJson);
        JsonElement r = doc.RootElement;
        return new Qwen3GenerationDefaults
        {
            DoSample = GetBool(r, "do_sample", true),
            TopK = GetInt(r, "top_k", 50),
            TopP = GetFloat(r, "top_p", 1.0f),
            Temperature = GetFloat(r, "temperature", 0.9f),
            RepetitionPenalty = GetFloat(r, "repetition_penalty", 1.05f),
            SubtalkerDoSample = GetBool(r, "subtalker_dosample", true),
            SubtalkerTopK = GetInt(r, "subtalker_top_k", 50),
            SubtalkerTopP = GetFloat(r, "subtalker_top_p", 1.0f),
            SubtalkerTemperature = GetFloat(r, "subtalker_temperature", 0.9f),
            MaxNewTokens = GetInt(r, "max_new_tokens", 2048)
        };
    }

    private static string GetString(JsonElement el, string name, string fallback)
        => el.TryGetProperty(name, out var p) && p.ValueKind == JsonValueKind.String ? (p.GetString() ?? fallback) : fallback;

    private static int GetInt(JsonElement el, string name, int fallback)
        => el.TryGetProperty(name, out var p) && p.ValueKind == JsonValueKind.Number && p.TryGetInt32(out int v) ? v : fallback;

    private static float GetFloat(JsonElement el, string name, float fallback)
        => el.TryGetProperty(name, out var p) && p.ValueKind == JsonValueKind.Number && p.TryGetSingle(out float v) ? v : fallback;

    private static bool GetBool(JsonElement el, string name, bool fallback)
        => el.TryGetProperty(name, out var p) && p.ValueKind is JsonValueKind.True or JsonValueKind.False ? p.GetBoolean() : fallback;

    private static int[]? GetIntArray(JsonElement el, string name)
    {
        if (!el.TryGetProperty(name, out var p) || p.ValueKind != JsonValueKind.Array)
            return null;
        var list = new List<int>();
        foreach (var item in p.EnumerateArray())
        {
            if (item.ValueKind == JsonValueKind.Number && item.TryGetInt32(out int v))
                list.Add(v);
        }
        return list.Count > 0 ? list.ToArray() : null;
    }
}
