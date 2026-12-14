namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Glacier.Inference.Diagnostics;

/// <summary>
/// LSTM gate memory layout stored in Safetensors weights.
/// </summary>
public enum KittenLstmGateOrder
{
    /// <summary>
    /// ONNX / Candle-exported KittenTTS layout: <c>[i, o, f, c]</c> in <c>W/R/B</c> tensors.
    /// </summary>
    OnnxIofc,

    /// <summary>
    /// PyTorch <c>torch.nn.LSTM</c> layout: <c>[i, f, c, o]</c> in <c>weight_ih_l0 / weight_hh_l0 / bias_*</c> tensors.
    /// </summary>
    PyTorchIfgo
}

/// <summary>
/// Unified configuration parameters for StyleTTS 2 / KittenTTS Nano / Kokoro-82M v1.0 neural text-to-speech architectures.
/// </summary>
public sealed class KittenConfig
{
    public string Variant { get; set; } = "kitten-nano";
    public int NToken { get; set; } = 179;
    public int BertEmbedDim { get; set; } = 128;
    public int BertHiddenDim { get; set; } = 768;
    public int BertFfnDim { get; set; } = 2048;
    public int BertNHeads { get; set; } = 12;
    public int BertNumLayers { get; set; } = 12;
    public int BertMaxPos { get; set; } = 512;

    public int HiddenDim { get; set; } = 128;
    public int StyleDim { get; set; } = 256;
    public int StyleHalfDim => StyleDim / 2;
    public int LstmHidden { get; set; } = 64;
    public int TextEncoderCnnLayers { get; set; } = 2;
    public int PredictorLstmChainBlocks { get; set; } = 2;
    public int PredictorConvDim { get; set; } = 128;
    public int AsrResChannels { get; set; } = 64;
    public int DecoderDim { get; set; } = 256;
    public int DecodeBlockCount { get; set; } = 4;

    public int[] GeneratorChannels { get; set; } = [256, 128, 64];
    public int[] GeneratorUpsampleRates { get; set; } = [10, 6];
    public int[] GeneratorUpsampleKernels { get; set; } = [20, 12];
    public int[] ResBlockKernels { get; set; } = [3, 3];
    public int[][] ResBlockDilations { get; set; } = [[1, 3, 5], [1, 3, 5]];
    public int[] NoiseResKernels { get; set; } = [7, 11];
    public int IstftNFft { get; set; } = 20;
    public int IstftHopSize { get; set; } = 5;
    public int NHarmonics { get; set; } = 11;
    public int HarmonicCount { get; set; } = 9;
    public int PostConvChannels { get; set; } = 22;
    public int SampleRate { get; set; } = 24000;
    public int MaxDuration { get; set; } = 50;

    /// <summary>
    /// Allows loading F16 and BF16 Safetensors weights (converted to F32 on load).
    /// Defaults to <see langword="false"/> for KittenNano strict-F32 compatibility and <see langword="true"/> for Kokoro-82M.
    /// </summary>
    public bool AllowHalfPrecisionWeights { get; set; }

    /// <summary>
    /// When <see langword="true"/> (default), voice style matrices are indexed by phoneme token length rather than raw character count.
    /// </summary>
    public bool IndexVoiceByPhonemeLength { get; set; } = true;

    public KittenLstmGateOrder DefaultLstmGateOrder { get; set; } = KittenLstmGateOrder.OnnxIofc;

    public static KittenConfig Default => CreateNano();

    public static KittenConfig CreateNano() => new();

    /// <summary>
    /// Creates the official <c>hexgrad/Kokoro-82M</c> v1.0 StyleTTS2 + PL-BERT + iSTFTNet architecture configuration.
    /// </summary>
    public static KittenConfig CreateKokoro82M()
    {
        return new KittenConfig
        {
            Variant = "kokoro-82m",
            NToken = 178,
            BertEmbedDim = 128,
            BertHiddenDim = 768,
            BertFfnDim = 2048,
            BertNHeads = 12,
            BertNumLayers = 12,
            BertMaxPos = 512,
            HiddenDim = 512,
            StyleDim = 256,
            LstmHidden = 256,
            TextEncoderCnnLayers = 3,
            PredictorLstmChainBlocks = 3,
            PredictorConvDim = 512,
            AsrResChannels = 64,
            DecoderDim = 512,
            DecodeBlockCount = 4,
            GeneratorChannels = [512, 256, 128],
            GeneratorUpsampleRates = [10, 6],
            GeneratorUpsampleKernels = [20, 12],
            ResBlockKernels = [3, 7, 11],
            ResBlockDilations = [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            NoiseResKernels = [7, 11],
            IstftNFft = 20,
            IstftHopSize = 5,
            NHarmonics = 11,
            HarmonicCount = 9,
            PostConvChannels = 22,
            SampleRate = 24000,
            MaxDuration = 50,
            AllowHalfPrecisionWeights = true,
            IndexVoiceByPhonemeLength = true,
            DefaultLstmGateOrder = KittenLstmGateOrder.PyTorchIfgo,
            SpeedPriors = new Dictionary<string, float>(StringComparer.OrdinalIgnoreCase)
        };
    }

    public static KittenConfig Load(string jsonPath)
    {
        if (!File.Exists(jsonPath))
            return CreateNano();

        try
        {
            string json = File.ReadAllText(jsonPath);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            // Auto-detect official Kokoro-82M config.json (has "istftnet" or "plbert" object sections)
            bool isKokoroSchema = root.TryGetProperty("istftnet", out _) || root.TryGetProperty("plbert", out _);
            var cfg = isKokoroSchema ? CreateKokoro82M() : CreateNano();

            if (root.TryGetProperty("variant", out var vProp) && vProp.ValueKind == JsonValueKind.String)
                cfg.Variant = vProp.GetString() ?? cfg.Variant;
            if (root.TryGetProperty("sample_rate", out var sr)) cfg.SampleRate = sr.GetInt32();
            if (root.TryGetProperty("n_token", out var nt)) cfg.NToken = nt.GetInt32();
            if (root.TryGetProperty("hidden_dim", out var hd))
            {
                cfg.HiddenDim = hd.GetInt32();
                cfg.PredictorConvDim = cfg.HiddenDim;
                if (isKokoroSchema) cfg.LstmHidden = cfg.HiddenDim / 2;
            }
            if (root.TryGetProperty("style_dim", out var sd))
            {
                int rawStyle = sd.GetInt32();
                // Kokoro config.json specifies style_dim=128 (per half); Kitten specifies 256 (total)
                cfg.StyleDim = (isKokoroSchema && rawStyle == 128) ? 256 : rawStyle;
            }
            if (root.TryGetProperty("decoder_dim", out var dd)) cfg.DecoderDim = dd.GetInt32();
            if (root.TryGetProperty("lstm_hidden", out var lh)) cfg.LstmHidden = lh.GetInt32();
            if (root.TryGetProperty("n_layer", out var nl))
            {
                int nLayer = nl.GetInt32();
                cfg.TextEncoderCnnLayers = nLayer;
                cfg.PredictorLstmChainBlocks = nLayer;
            }
            if (root.TryGetProperty("n_harmonics", out var nh)) cfg.NHarmonics = nh.GetInt32();
            if (root.TryGetProperty("bert_embed_dim", out var bed)) cfg.BertEmbedDim = bed.GetInt32();
            if (root.TryGetProperty("bert_hidden", out var bh)) cfg.BertHiddenDim = bh.GetInt32();
            if (root.TryGetProperty("bert_ffn_dim", out var bfd)) cfg.BertFfnDim = bfd.GetInt32();
            if (root.TryGetProperty("bert_heads", out var bheads)) cfg.BertNHeads = bheads.GetInt32();
            if (root.TryGetProperty("bert_layers", out var blayers)) cfg.BertNumLayers = blayers.GetInt32();
            if (root.TryGetProperty("bert_max_pos", out var bpos)) cfg.BertMaxPos = bpos.GetInt32();
            if (root.TryGetProperty("max_duration", out var md)) cfg.MaxDuration = md.GetInt32();
            if (root.TryGetProperty("allow_half_precision", out var ahp) && ahp.ValueKind is JsonValueKind.True or JsonValueKind.False)
                cfg.AllowHalfPrecisionWeights = ahp.GetBoolean();

            if (root.TryGetProperty("plbert", out var plbert) && plbert.ValueKind == JsonValueKind.Object)
            {
                if (plbert.TryGetProperty("hidden_size", out var ph)) cfg.BertHiddenDim = ph.GetInt32();
                if (plbert.TryGetProperty("num_attention_heads", out var pa)) cfg.BertNHeads = pa.GetInt32();
                if (plbert.TryGetProperty("intermediate_size", out var pi)) cfg.BertFfnDim = pi.GetInt32();
                if (plbert.TryGetProperty("num_hidden_layers", out var pl)) cfg.BertNumLayers = pl.GetInt32();
                if (plbert.TryGetProperty("max_position_embeddings", out var pm)) cfg.BertMaxPos = pm.GetInt32();
                if (plbert.TryGetProperty("embedding_size", out var pe)) cfg.BertEmbedDim = pe.GetInt32();
            }

            if (root.TryGetProperty("istftnet", out var istft) && istft.ValueKind == JsonValueKind.Object)
            {
                if (istft.TryGetProperty("upsample_rates", out var ur)) cfg.GeneratorUpsampleRates = ReadIntArray(ur, cfg.GeneratorUpsampleRates);
                if (istft.TryGetProperty("upsample_kernel_sizes", out var uk)) cfg.GeneratorUpsampleKernels = ReadIntArray(uk, cfg.GeneratorUpsampleKernels);
                if (istft.TryGetProperty("resblock_kernel_sizes", out var rk)) cfg.ResBlockKernels = ReadIntArray(rk, cfg.ResBlockKernels);
                if (istft.TryGetProperty("gen_istft_n_fft", out var nfft))
                {
                    cfg.IstftNFft = nfft.GetInt32();
                    cfg.NHarmonics = cfg.IstftNFft / 2 + 1;
                    cfg.PostConvChannels = cfg.NHarmonics * 2;
                }
                if (istft.TryGetProperty("gen_istft_hop_size", out var hop)) cfg.IstftHopSize = hop.GetInt32();
                if (istft.TryGetProperty("upsample_initial_channel", out var initCh))
                {
                    int c0 = initCh.GetInt32();
                    cfg.DecoderDim = c0;
                    var chs = new int[cfg.GeneratorUpsampleRates.Length + 1];
                    for (int i = 0; i < chs.Length; i++) chs[i] = c0 >> i;
                    cfg.GeneratorChannels = chs;
                }
                if (istft.TryGetProperty("resblock_dilation_sizes", out var rds) && rds.ValueKind == JsonValueKind.Array)
                {
                    var dilList = new List<int[]>();
                    foreach (var elem in rds.EnumerateArray())
                        dilList.Add(ReadIntArray(elem, [1, 3, 5]));
                    if (dilList.Count > 0) cfg.ResBlockDilations = dilList.ToArray();
                }
            }

            if (root.TryGetProperty("speed_priors", out var spElem) && spElem.ValueKind == JsonValueKind.Object)
            {
                foreach (var prop in spElem.EnumerateObject())
                {
                    if (prop.Value.TryGetSingle(out float val))
                        cfg.SpeedPriors[prop.Name] = val;
                }
            }

            return cfg;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or FormatException or InvalidOperationException)
        {
            GlacierDiagnostics.LogWarning($"Failed to parse KittenTTS config '{jsonPath}', falling back to default nano config: {ex.Message}", ex);
            return CreateNano();
        }
    }

    public Dictionary<string, float> SpeedPriors { get; set; } = new(StringComparer.OrdinalIgnoreCase)
    {
        ["bella"] = 0.8f,
        ["jasper"] = 0.8f,
        ["luna"] = 0.8f,
        ["bruno"] = 0.8f,
        ["rosie"] = 0.8f,
        ["hugo"] = 0.9f,
        ["kiki"] = 0.8f,
        ["leo"] = 0.8f
    };

    public float GetSpeedPrior(string voice)
    {
        if (SpeedPriors.TryGetValue(voice, out float prior))
            return prior;
        return string.Equals(Variant, "kokoro-82m", StringComparison.OrdinalIgnoreCase) ? 1.0f : 0.8f;
    }

    private static int[] ReadIntArray(JsonElement elem, int[] fallback)
    {
        if (elem.ValueKind != JsonValueKind.Array) return fallback;
        var list = new List<int>();
        foreach (var item in elem.EnumerateArray())
            list.Add(item.GetInt32());
        return list.Count > 0 ? list.ToArray() : fallback;
    }
}
