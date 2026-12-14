namespace Glacier.Media.Audio.Whisper;

using System;
using System.IO;
using System.Text.Json;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;

/// <summary>
/// Canonical OpenAI Whisper model architecture presets.
/// </summary>
public enum WhisperModelPreset
{
    Tiny,
    Base,
    Small,
    Medium,
    LargeV3,
    LargeV3Turbo
}

/// <summary>
/// Architecture and special-token configuration for pure-C# <see cref="WhisperModel"/> inference.
/// Supports all official presets (Tiny through Large-v3-Turbo 32E/4D 128-mel), HF <c>config.json</c>,
/// GGUF metadata, and shape-driven inference from SafeTensors / GGUF checkpoints.
/// </summary>
public sealed class WhisperConfig
{
    public string Variant { get; set; } = "whisper-base";
    public int NumMelBins { get; set; } = 80;
    public int MaxSourcePositions { get; set; } = 1500;
    public int MaxTargetPositions { get; set; } = 448;
    public int DModel { get; set; } = 512;
    public int EncoderLayers { get; set; } = 6;
    public int DecoderLayers { get; set; } = 6;
    public int EncoderAttentionHeads { get; set; } = 8;
    public int DecoderAttentionHeads { get; set; } = 8;
    public int EncoderFfnDim { get; set; } = 2048;
    public int DecoderFfnDim { get; set; } = 2048;
    public int VocabSize { get; set; } = 51865;

    public int SampleRate { get; set; } = 16000;
    public int NFft { get; set; } = 400;
    public int HopLength { get; set; } = 160;
    public int ChunkSeconds { get; set; } = 30;
    public float LayerNormEps { get; set; } = 1e-5f;

    public int EotTokenId { get; set; } = 50257;
    public int SotTokenId { get; set; } = 50258;
    public int NumLanguages { get; set; } = 99;
    public int TranslateTokenId { get; set; } = 50358;
    public int TranscribeTokenId { get; set; } = 50359;
    public int StartOfLmTokenId { get; set; } = 50360;
    public int StartOfPrevTokenId { get; set; } = 50361;
    public int NoSpeechTokenId { get; set; } = 50362;
    public int NoTimestampsTokenId { get; set; } = 50363;
    public int TimestampBeginTokenId { get; set; } = 50364;

    public int EncoderHeadDim => DModel / Math.Max(1, EncoderAttentionHeads);
    public int DecoderHeadDim => DModel / Math.Max(1, DecoderAttentionHeads);

    public static WhisperConfig Create(WhisperModelPreset preset) => preset switch
    {
        WhisperModelPreset.Tiny => CreateTiny(),
        WhisperModelPreset.Base => CreateBase(),
        WhisperModelPreset.Small => CreateSmall(),
        WhisperModelPreset.Medium => CreateMedium(),
        WhisperModelPreset.LargeV3 => CreateLargeV3(),
        WhisperModelPreset.LargeV3Turbo => CreateLargeV3Turbo(),
        _ => throw new ArgumentOutOfRangeException(nameof(preset), preset, "Unsupported Whisper model preset.")
    };

    public static WhisperConfig CreateTiny() => new()
    {
        Variant = "whisper-tiny",
        NumMelBins = 80,
        DModel = 384,
        EncoderLayers = 4,
        DecoderLayers = 4,
        EncoderAttentionHeads = 6,
        DecoderAttentionHeads = 6,
        EncoderFfnDim = 1536,
        DecoderFfnDim = 1536,
        VocabSize = 51865
    };

    public static WhisperConfig CreateBase() => new()
    {
        Variant = "whisper-base",
        NumMelBins = 80,
        DModel = 512,
        EncoderLayers = 6,
        DecoderLayers = 6,
        EncoderAttentionHeads = 8,
        DecoderAttentionHeads = 8,
        EncoderFfnDim = 2048,
        DecoderFfnDim = 2048,
        VocabSize = 51865
    };

    public static WhisperConfig CreateSmall() => new()
    {
        Variant = "whisper-small",
        NumMelBins = 80,
        DModel = 768,
        EncoderLayers = 12,
        DecoderLayers = 12,
        EncoderAttentionHeads = 12,
        DecoderAttentionHeads = 12,
        EncoderFfnDim = 3072,
        DecoderFfnDim = 3072,
        VocabSize = 51865
    };

    public static WhisperConfig CreateMedium() => new()
    {
        Variant = "whisper-medium",
        NumMelBins = 80,
        DModel = 1024,
        EncoderLayers = 24,
        DecoderLayers = 24,
        EncoderAttentionHeads = 16,
        DecoderAttentionHeads = 16,
        EncoderFfnDim = 4096,
        DecoderFfnDim = 4096,
        VocabSize = 51865
    };

    public static WhisperConfig CreateLargeV3() => ApplyV3SpecialTokens(new WhisperConfig
    {
        Variant = "whisper-large-v3",
        NumMelBins = 128,
        DModel = 1280,
        EncoderLayers = 32,
        DecoderLayers = 32,
        EncoderAttentionHeads = 20,
        DecoderAttentionHeads = 20,
        EncoderFfnDim = 5120,
        DecoderFfnDim = 5120,
        VocabSize = 51866
    });

    /// <summary>
    /// Whisper Large-v3-Turbo: 32 encoder layers, 4 distilled decoder layers, 128 mel bins, 1280 d_model.
    /// </summary>
    public static WhisperConfig CreateLargeV3Turbo() => ApplyV3SpecialTokens(new WhisperConfig
    {
        Variant = "whisper-large-v3-turbo",
        NumMelBins = 128,
        DModel = 1280,
        EncoderLayers = 32,
        DecoderLayers = 4,
        EncoderAttentionHeads = 20,
        DecoderAttentionHeads = 20,
        EncoderFfnDim = 5120,
        DecoderFfnDim = 5120,
        VocabSize = 51866
    });

    /// <summary>
    /// Loads a HuggingFace Whisper <c>config.json</c> file using reflection-free Native AOT <see cref="JsonDocument"/>.
    /// </summary>
    public static WhisperConfig Load(string jsonPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(jsonPath);
        if (!File.Exists(jsonPath))
            throw new FileNotFoundException($"Whisper config.json not found: {jsonPath}", jsonPath);

        string json = File.ReadAllText(jsonPath);
        return ParseJson(json);
    }

    /// <summary>
    /// Parses Whisper architecture parameters from a JSON string.
    /// </summary>
    public static WhisperConfig ParseJson(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;

        var cfg = new WhisperConfig();
        if (root.TryGetProperty("_name_or_path", out var nameProp) && nameProp.ValueKind == JsonValueKind.String)
            cfg.Variant = nameProp.GetString() ?? cfg.Variant;
        else if (root.TryGetProperty("variant", out var varProp) && varProp.ValueKind == JsonValueKind.String)
            cfg.Variant = varProp.GetString() ?? cfg.Variant;

        if (TryGetInt(root, "num_mel_bins", out int nMels) || TryGetInt(root, "n_mels", out nMels))
            cfg.NumMelBins = nMels;
        if (TryGetInt(root, "max_source_positions", out int maxSrc) || TryGetInt(root, "n_audio_ctx", out maxSrc))
            cfg.MaxSourcePositions = maxSrc;
        if (TryGetInt(root, "max_target_positions", out int maxTgt) || TryGetInt(root, "n_text_ctx", out maxTgt))
            cfg.MaxTargetPositions = maxTgt;
        if (TryGetInt(root, "d_model", out int dModel) || TryGetInt(root, "n_audio_state", out dModel))
            cfg.DModel = dModel;
        if (TryGetInt(root, "encoder_layers", out int encL) || TryGetInt(root, "n_audio_layer", out encL))
            cfg.EncoderLayers = encL;
        if (TryGetInt(root, "decoder_layers", out int decL) || TryGetInt(root, "n_text_layer", out decL))
            cfg.DecoderLayers = decL;
        if (TryGetInt(root, "encoder_attention_heads", out int encH) || TryGetInt(root, "n_audio_head", out encH))
            cfg.EncoderAttentionHeads = encH;
        if (TryGetInt(root, "decoder_attention_heads", out int decH) || TryGetInt(root, "n_text_head", out decH))
            cfg.DecoderAttentionHeads = decH;

        cfg.EncoderFfnDim = TryGetInt(root, "encoder_ffn_dim", out int encFfn) ? encFfn : cfg.DModel * 4;
        cfg.DecoderFfnDim = TryGetInt(root, "decoder_ffn_dim", out int decFfn) ? decFfn : cfg.DModel * 4;

        if (TryGetInt(root, "vocab_size", out int vocab) || TryGetInt(root, "n_vocab", out vocab))
            cfg.VocabSize = vocab;

        if (cfg.VocabSize >= 51866 || cfg.NumMelBins >= 128)
            ApplyV3SpecialTokens(cfg);

        if (TryGetInt(root, "eos_token_id", out int eot)) cfg.EotTokenId = eot;
        if (TryGetInt(root, "decoder_start_token_id", out int sot)) cfg.SotTokenId = sot;
        if (TryGetInt(root, "num_languages", out int nLang)) cfg.NumLanguages = nLang;
        if (TryGetInt(root, "translate_token_id", out int trans)) cfg.TranslateTokenId = trans;
        if (TryGetInt(root, "transcribe_token_id", out int trsc)) cfg.TranscribeTokenId = trsc;
        if (TryGetInt(root, "no_speech_token_id", out int noSp)) cfg.NoSpeechTokenId = noSp;
        if (TryGetInt(root, "no_timestamps_token_id", out int noTs)) cfg.NoTimestampsTokenId = noTs;
        if (TryGetInt(root, "timestamp_begin_token_id", out int tsBeg)) cfg.TimestampBeginTokenId = tsBeg;

        cfg.InferVariantNameIfGeneric();
        cfg.Validate();
        return cfg;
    }

    /// <summary>
    /// Infers <see cref="WhisperConfig"/> from a GGUF file's metadata and tensor shapes.
    /// </summary>
    public static WhisperConfig FromGguf(GgufFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var cfg = new WhisperConfig();

        string arch = file.Architecture;
        if (file.Metadata.TryGetValue("general.name", out var nameObj) && nameObj is string nameStr && !string.IsNullOrWhiteSpace(nameStr))
            cfg.Variant = nameStr;

        // Infer dimensions directly from tensor shapes first (ground truth)
        if (TryGetGgufTensor(file, out var conv1, "model.encoder.conv1.weight", "encoder.conv1.weight"))
        {
            // GGUF shape order: [kernelSize, nMels, dModel]
            if (conv1!.Dimensions.Length >= 3)
            {
                cfg.NumMelBins = checked((int)conv1.Dimensions[1]);
                cfg.DModel = checked((int)conv1.Dimensions[2]);
            }
        }

        if (TryGetGgufTensor(file, out var encPos, "model.encoder.embed_positions.weight", "encoder.positional_embedding"))
        {
            if (encPos!.Dimensions.Length >= 2)
            {
                cfg.DModel = checked((int)encPos.Dimensions[0]);
                cfg.MaxSourcePositions = checked((int)encPos.Dimensions[1]);
            }
        }

        if (TryGetGgufTensor(file, out var tokEmb, "model.decoder.embed_tokens.weight", "decoder.token_embedding", "token_embd.weight"))
        {
            if (tokEmb!.Dimensions.Length >= 2)
            {
                cfg.DModel = checked((int)tokEmb.Dimensions[0]);
                cfg.VocabSize = checked((int)tokEmb.Dimensions[1]);
            }
        }

        if (TryGetGgufTensor(file, out var decPos, "model.decoder.embed_positions.weight", "decoder.positional_embedding"))
        {
            if (decPos!.Dimensions.Length >= 2)
                cfg.MaxTargetPositions = checked((int)decPos.Dimensions[1]);
        }

        if (TryGetGgufTensor(file, out var encFc1, "model.encoder.layers.0.fc1.weight", "encoder.blocks.0.mlp.0.weight", "enc.blk.0.ffn_up.weight"))
        {
            if (encFc1!.Dimensions.Length >= 2)
                cfg.EncoderFfnDim = checked((int)encFc1.Dimensions[1]);
        }
        else
        {
            cfg.EncoderFfnDim = cfg.DModel * 4;
        }

        if (TryGetGgufTensor(file, out var decFc1, "model.decoder.layers.0.fc1.weight", "decoder.blocks.0.mlp.0.weight", "dec.blk.0.ffn_up.weight"))
        {
            if (decFc1!.Dimensions.Length >= 2)
                cfg.DecoderFfnDim = checked((int)decFc1.Dimensions[1]);
        }
        else
        {
            cfg.DecoderFfnDim = cfg.DModel * 4;
        }

        // Count encoder and decoder layers directly from tensor dictionary
        int encCount = CountLayersGguf(file, "model.encoder.layers.", "encoder.blocks.", "enc.blk.");
        int decCount = CountLayersGguf(file, "model.decoder.layers.", "decoder.blocks.", "dec.blk.");
        if (encCount > 0) cfg.EncoderLayers = encCount;
        if (decCount > 0) cfg.DecoderLayers = decCount;

        // Read metadata overrides (head counts, special tokens, etc.)
        if (TryGetGgufInt(file, out int metaMels, "whisper.n_mels", $"{arch}.audio.num_mel_bins", "whisper.num_mel_bins"))
            cfg.NumMelBins = metaMels;
        if (TryGetGgufInt(file, out int metaEncHeads, "whisper.encoder.attention.head_count", $"{arch}.encoder.attention.head_count", $"{arch}.attention.head_count"))
            cfg.EncoderAttentionHeads = metaEncHeads;
        else
            cfg.EncoderAttentionHeads = DefaultHeadCountForDim(cfg.DModel);

        if (TryGetGgufInt(file, out int metaDecHeads, "whisper.decoder.attention.head_count", $"{arch}.decoder.attention.head_count", $"{arch}.attention.head_count"))
            cfg.DecoderAttentionHeads = metaDecHeads;
        else
            cfg.DecoderAttentionHeads = cfg.EncoderAttentionHeads;

        if (cfg.VocabSize >= 51866)
            ApplyV3SpecialTokens(cfg);
        else if (cfg.VocabSize < 50365)
            ApplySmallSyntheticSpecialTokens(cfg);

        if (TryGetGgufInt(file, out int eot, "whisper.eot_token_id", "tokenizer.ggml.eos_token_id")) cfg.EotTokenId = eot;
        if (TryGetGgufInt(file, out int sot, "whisper.sot_token_id", "tokenizer.ggml.bos_token_id")) cfg.SotTokenId = sot;
        if (TryGetGgufInt(file, out int trsc, "whisper.transcribe_token_id")) cfg.TranscribeTokenId = trsc;
        if (TryGetGgufInt(file, out int trns, "whisper.translate_token_id")) cfg.TranslateTokenId = trns;
        if (TryGetGgufInt(file, out int noSp, "whisper.no_speech_token_id")) cfg.NoSpeechTokenId = noSp;
        if (TryGetGgufInt(file, out int noTs, "whisper.no_timestamps_token_id")) cfg.NoTimestampsTokenId = noTs;
        if (TryGetGgufInt(file, out int tsBeg, "whisper.timestamp_begin_token_id")) cfg.TimestampBeginTokenId = tsBeg;
        if (TryGetGgufInt(file, out int nLang, "whisper.num_languages")) cfg.NumLanguages = nLang;

        cfg.InferVariantNameIfGeneric();
        cfg.Validate();
        return cfg;
    }

    /// <summary>
    /// Infers <see cref="WhisperConfig"/> from a SafeTensors checkpoint's tensor shapes.
    /// </summary>
    public static WhisperConfig FromSafetensors(SafetensorsFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var cfg = new WhisperConfig();

        if (TryGetStTensor(file, out var conv1, "model.encoder.conv1.weight", "encoder.conv1.weight"))
        {
            // PyTorch shape: [dModel, nMels, kernelSize]
            if (conv1!.Shape.Length >= 3)
            {
                cfg.DModel = checked((int)conv1.Shape[0]);
                cfg.NumMelBins = checked((int)conv1.Shape[1]);
            }
        }

        if (TryGetStTensor(file, out var encPos, "model.encoder.embed_positions.weight", "encoder.positional_embedding"))
        {
            if (encPos!.Shape.Length >= 2)
            {
                cfg.MaxSourcePositions = checked((int)encPos.Shape[0]);
                cfg.DModel = checked((int)encPos.Shape[1]);
            }
        }

        if (TryGetStTensor(file, out var tokEmb, "model.decoder.embed_tokens.weight", "decoder.token_embedding"))
        {
            if (tokEmb!.Shape.Length >= 2)
            {
                cfg.VocabSize = checked((int)tokEmb.Shape[0]);
                cfg.DModel = checked((int)tokEmb.Shape[1]);
            }
        }

        if (TryGetStTensor(file, out var decPos, "model.decoder.embed_positions.weight", "decoder.positional_embedding"))
        {
            if (decPos!.Shape.Length >= 2)
                cfg.MaxTargetPositions = checked((int)decPos.Shape[0]);
        }

        if (TryGetStTensor(file, out var encFc1, "model.encoder.layers.0.fc1.weight", "encoder.blocks.0.mlp.0.weight"))
            cfg.EncoderFfnDim = checked((int)encFc1!.Shape[0]);
        else
            cfg.EncoderFfnDim = cfg.DModel * 4;

        if (TryGetStTensor(file, out var decFc1, "model.decoder.layers.0.fc1.weight", "decoder.blocks.0.mlp.0.weight"))
            cfg.DecoderFfnDim = checked((int)decFc1!.Shape[0]);
        else
            cfg.DecoderFfnDim = cfg.DModel * 4;

        int encCount = CountLayersSt(file, "model.encoder.layers.", "encoder.blocks.");
        int decCount = CountLayersSt(file, "model.decoder.layers.", "decoder.blocks.");
        if (encCount > 0) cfg.EncoderLayers = encCount;
        if (decCount > 0) cfg.DecoderLayers = decCount;

        cfg.EncoderAttentionHeads = DefaultHeadCountForDim(cfg.DModel);
        cfg.DecoderAttentionHeads = cfg.EncoderAttentionHeads;

        if (cfg.VocabSize >= 51866)
            ApplyV3SpecialTokens(cfg);
        else if (cfg.VocabSize < 50365)
            ApplySmallSyntheticSpecialTokens(cfg);

        cfg.InferVariantNameIfGeneric();
        cfg.Validate();
        return cfg;
    }

    public void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(NumMelBins);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaxSourcePositions);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaxTargetPositions);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(DModel);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(EncoderLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(DecoderLayers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(EncoderAttentionHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(DecoderAttentionHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(VocabSize);

        if (DModel % EncoderAttentionHeads != 0)
            throw new InvalidDataException($"Whisper DModel ({DModel}) must be divisible by EncoderAttentionHeads ({EncoderAttentionHeads}).");
        if (DModel % DecoderAttentionHeads != 0)
            throw new InvalidDataException($"Whisper DModel ({DModel}) must be divisible by DecoderAttentionHeads ({DecoderAttentionHeads}).");
    }

    private static WhisperConfig ApplyV3SpecialTokens(WhisperConfig cfg)
    {
        // Whisper Large-v3 & Large-v3-Turbo add 1 language token (Cantonese <|yue|>), shifting post-language tokens by +1.
        cfg.NumLanguages = 100;
        cfg.EotTokenId = 50257;
        cfg.SotTokenId = 50258;
        cfg.TranslateTokenId = 50359;
        cfg.TranscribeTokenId = 50360;
        cfg.StartOfLmTokenId = 50361;
        cfg.StartOfPrevTokenId = 50362;
        cfg.NoSpeechTokenId = 50363;
        cfg.NoTimestampsTokenId = 50364;
        cfg.TimestampBeginTokenId = 50365;
        return cfg;
    }

    private static void ApplySmallSyntheticSpecialTokens(WhisperConfig cfg)
    {
        // Deterministic compact special-token layout for tiny synthetic vocabularies (< 50365)
        int v = cfg.VocabSize;
        int tsCount = Math.Min(16, Math.Max(4, v / 4));
        int tsBegin = Math.Max(10, v - tsCount);
        cfg.TimestampBeginTokenId = tsBegin;
        cfg.NoTimestampsTokenId = Math.Max(0, tsBegin - 1);
        cfg.NoSpeechTokenId = Math.Max(0, tsBegin - 2);
        cfg.StartOfPrevTokenId = Math.Max(0, tsBegin - 3);
        cfg.StartOfLmTokenId = Math.Max(0, tsBegin - 4);
        cfg.TranscribeTokenId = Math.Max(0, tsBegin - 5);
        cfg.TranslateTokenId = Math.Max(0, tsBegin - 6);
        cfg.NumLanguages = 1;
        cfg.SotTokenId = Math.Max(0, tsBegin - 8);
        cfg.EotTokenId = Math.Max(0, tsBegin - 9);
    }

    private void InferVariantNameIfGeneric()
    {
        if (!string.Equals(Variant, "whisper-base", StringComparison.Ordinal))
            return;

        if (DModel == 1280 && EncoderLayers == 32 && DecoderLayers == 4) Variant = "whisper-large-v3-turbo";
        else if (DModel == 1280 && EncoderLayers == 32) Variant = "whisper-large-v3";
        else if (DModel == 1024 && EncoderLayers == 24) Variant = "whisper-medium";
        else if (DModel == 768 && EncoderLayers == 12) Variant = "whisper-small";
        else if (DModel == 384 && EncoderLayers == 4) Variant = "whisper-tiny";
    }

    private static int DefaultHeadCountForDim(int dModel)
    {
        if (dModel % 64 == 0 && dModel >= 64) return dModel / 64;
        if (dModel % 16 == 0 && dModel >= 32) return Math.Min(4, dModel / 16);
        if (dModel % 8 == 0 && dModel >= 16) return 2;
        return 1;
    }

    private static bool TryGetInt(JsonElement root, string name, out int value)
    {
        if (root.TryGetProperty(name, out var prop) && prop.TryGetInt32(out value))
            return true;
        value = 0;
        return false;
    }

    private static bool TryGetGgufTensor(GgufFile file, out GgufTensorInfo? info, params string[] names)
    {
        foreach (string n in names)
        {
            if (file.Tensors.TryGetValue(n, out info))
                return true;
        }
        info = null;
        return false;
    }

    private static bool TryGetStTensor(SafetensorsFile file, out SafetensorsTensorInfo? info, params string[] names)
    {
        foreach (string n in names)
        {
            if (file.Tensors.TryGetValue(n, out info))
                return true;
        }
        info = null;
        return false;
    }

    private static bool TryGetGgufInt(GgufFile file, out int value, params string[] keys)
    {
        foreach (string k in keys)
        {
            if (file.Metadata.TryGetValue(k, out object? obj))
            {
                switch (obj)
                {
                    case int iv: value = iv; return true;
                    case uint uv: value = checked((int)uv); return true;
                    case long lv: value = checked((int)lv); return true;
                    case ulong ulv: value = checked((int)ulv); return true;
                }
            }
        }
        value = 0;
        return false;
    }

    private static int CountLayersGguf(GgufFile file, params string[] prefixes)
    {
        int maxLayer = -1;
        foreach (string key in file.Tensors.Keys)
        {
            foreach (string p in prefixes)
            {
                if (key.StartsWith(p, StringComparison.Ordinal))
                {
                    int dot = key.IndexOf('.', p.Length);
                    if (dot > p.Length && int.TryParse(key.AsSpan(p.Length, dot - p.Length), out int idx))
                        if (idx > maxLayer) maxLayer = idx;
                }
            }
        }
        return maxLayer + 1;
    }

    private static int CountLayersSt(SafetensorsFile file, params string[] prefixes)
    {
        int maxLayer = -1;
        foreach (string key in file.Tensors.Keys)
        {
            foreach (string p in prefixes)
            {
                if (key.StartsWith(p, StringComparison.Ordinal))
                {
                    int dot = key.IndexOf('.', p.Length);
                    if (dot > p.Length && int.TryParse(key.AsSpan(p.Length, dot - p.Length), out int idx))
                        if (idx > maxLayer) maxLayer = idx;
                }
            }
        }
        return maxLayer + 1;
    }

    internal static void LogLoadWarning(string message, Exception? ex = null)
        => GlacierDiagnostics.LogWarning(message, ex);
}
