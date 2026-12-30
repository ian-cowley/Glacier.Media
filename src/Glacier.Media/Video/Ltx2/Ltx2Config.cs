namespace Glacier.Media.Video.Ltx2;

using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

/// <summary>
/// Configuration matching Lightricks <c>LTX2VideoTransformer3DModel</c> (<c>transformer/config.json</c>).
/// </summary>
public sealed record Ltx2TransformerConfig
{
    [JsonPropertyName("activation_fn")]
    public string ActivationFn { get; init; } = "gelu-approximate";

    [JsonPropertyName("attention_bias")]
    public bool AttentionBias { get; init; } = true;

    [JsonPropertyName("attention_head_dim")]
    public int AttentionHeadDim { get; init; } = 128;

    [JsonPropertyName("attention_out_bias")]
    public bool AttentionOutBias { get; init; } = true;

    [JsonPropertyName("num_attention_heads")]
    public int NumAttentionHeads { get; init; } = 32;

    [JsonPropertyName("num_layers")]
    public int NumLayers { get; init; } = 48;

    [JsonPropertyName("in_channels")]
    public int InChannels { get; init; } = 128;

    [JsonPropertyName("out_channels")]
    public int OutChannels { get; init; } = 128;

    [JsonPropertyName("patch_size")]
    public int PatchSize { get; init; } = 1;

    [JsonPropertyName("patch_size_t")]
    public int PatchSizeT { get; init; } = 1;

    [JsonPropertyName("caption_channels")]
    public int CaptionChannels { get; init; } = 3840;

    [JsonPropertyName("cross_attention_dim")]
    public int CrossAttentionDim { get; init; } = 4096;

    [JsonPropertyName("audio_attention_head_dim")]
    public int AudioAttentionHeadDim { get; init; } = 64;

    [JsonPropertyName("audio_num_attention_heads")]
    public int AudioNumAttentionHeads { get; init; } = 32;

    [JsonPropertyName("audio_cross_attention_dim")]
    public int AudioCrossAttentionDim { get; init; } = 2048;

    [JsonPropertyName("audio_in_channels")]
    public int AudioInChannels { get; init; } = 128;

    [JsonPropertyName("audio_out_channels")]
    public int AudioOutChannels { get; init; } = 128;

    [JsonPropertyName("audio_patch_size")]
    public int AudioPatchSize { get; init; } = 1;

    [JsonPropertyName("audio_patch_size_t")]
    public int AudioPatchSizeT { get; init; } = 1;

    [JsonPropertyName("audio_hop_length")]
    public int AudioHopLength { get; init; } = 160;

    [JsonPropertyName("audio_sampling_rate")]
    public int AudioSamplingRate { get; init; } = 16000;

    [JsonPropertyName("audio_scale_factor")]
    public int AudioScaleFactor { get; init; } = 4;

    [JsonPropertyName("audio_pos_embed_max_pos")]
    public int AudioPosEmbedMaxPos { get; init; } = 20;

    [JsonPropertyName("pos_embed_max_pos")]
    public int PosEmbedMaxPos { get; init; } = 20;

    [JsonPropertyName("base_height")]
    public int BaseHeight { get; init; } = 2048;

    [JsonPropertyName("base_width")]
    public int BaseWidth { get; init; } = 2048;

    [JsonPropertyName("causal_offset")]
    public int CausalOffset { get; init; } = 1;

    [JsonPropertyName("norm_elementwise_affine")]
    public bool NormElementwiseAffine { get; init; } = false;

    [JsonPropertyName("norm_eps")]
    public float NormEps { get; init; } = 1e-6f;

    [JsonPropertyName("qk_norm")]
    public string QkNorm { get; init; } = "rms_norm_across_heads";

    [JsonPropertyName("rope_double_precision")]
    public bool RopeDoublePrecision { get; init; } = true;

    [JsonPropertyName("rope_theta")]
    public double RopeTheta { get; init; } = 10000.0;

    [JsonPropertyName("rope_type")]
    public string RopeType { get; init; } = "split";

    [JsonPropertyName("timestep_scale_multiplier")]
    public float TimestepScaleMultiplier { get; init; } = 1000f;

    [JsonPropertyName("cross_attn_timestep_scale_multiplier")]
    public float CrossAttnTimestepScaleMultiplier { get; init; } = 1000f;

    [JsonPropertyName("vae_scale_factors")]
    public int[] VaeScaleFactors { get; init; } = [8, 32, 32];

    [JsonIgnore]
    public int VideoDim => NumAttentionHeads * AttentionHeadDim;

    [JsonIgnore]
    public int AudioDim => AudioNumAttentionHeads * AudioAttentionHeadDim;

    [JsonIgnore]
    public int VideoFfnDim => VideoDim * 4;

    [JsonIgnore]
    public int AudioFfnDim => AudioDim * 4;

    [JsonIgnore]
    public int TemporalCompression => VaeScaleFactors.Length >= 1 && VaeScaleFactors[0] > 0 ? VaeScaleFactors[0] : 8;

    [JsonIgnore]
    public int SpatialCompression => VaeScaleFactors.Length >= 2 && VaeScaleFactors[1] > 0 ? VaeScaleFactors[1] : 32;
}

/// <summary>
/// Configuration matching Lightricks <c>AutoencoderKLLTX2Video</c> (<c>vae/config.json</c>).
/// </summary>
public sealed record Ltx2VideoVaeConfig
{
    [JsonPropertyName("in_channels")]
    public int InChannels { get; init; } = 3;

    [JsonPropertyName("out_channels")]
    public int OutChannels { get; init; } = 3;

    [JsonPropertyName("latent_channels")]
    public int LatentChannels { get; init; } = 128;

    [JsonPropertyName("patch_size")]
    public int PatchSize { get; init; } = 4;

    [JsonPropertyName("patch_size_t")]
    public int PatchSizeT { get; init; } = 1;

    [JsonPropertyName("scaling_factor")]
    public float ScalingFactor { get; init; } = 1.0f;

    [JsonPropertyName("spatial_compression_ratio")]
    public int SpatialCompressionRatio { get; init; } = 32;

    [JsonPropertyName("temporal_compression_ratio")]
    public int TemporalCompressionRatio { get; init; } = 8;

    [JsonPropertyName("resnet_norm_eps")]
    public float ResnetNormEps { get; init; } = 1e-6f;
}

/// <summary>
/// Configuration matching Lightricks <c>AutoencoderKLLTX2Audio</c> (<c>audio_vae/config.json</c>).
/// </summary>
public sealed record Ltx2AudioVaeConfig
{
    [JsonPropertyName("in_channels")]
    public int InChannels { get; init; } = 2;

    [JsonPropertyName("output_channels")]
    public int OutputChannels { get; init; } = 2;

    [JsonPropertyName("latent_channels")]
    public int LatentChannels { get; init; } = 8;

    [JsonPropertyName("mel_bins")]
    public int MelBins { get; init; } = 64;

    [JsonPropertyName("mel_hop_length")]
    public int MelHopLength { get; init; } = 160;

    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; init; } = 16000;

    [JsonPropertyName("base_channels")]
    public int BaseChannels { get; init; } = 128;
}

/// <summary>
/// Configuration matching Lightricks <c>LTX2Vocoder</c> (<c>vocoder/config.json</c>).
/// </summary>
public sealed record Ltx2VocoderConfig
{
    [JsonPropertyName("in_channels")]
    public int InChannels { get; init; } = 128;

    [JsonPropertyName("hidden_channels")]
    public int HiddenChannels { get; init; } = 1024;

    [JsonPropertyName("out_channels")]
    public int OutChannels { get; init; } = 2;

    [JsonPropertyName("output_sampling_rate")]
    public int OutputSamplingRate { get; init; } = 24000;

    [JsonPropertyName("leaky_relu_negative_slope")]
    public float LeakyReluNegativeSlope { get; init; } = 0.1f;

    [JsonPropertyName("upsample_factors")]
    public int[] UpsampleFactors { get; init; } = [6, 5, 2, 2, 2];
}

/// <summary>
/// Configuration matching Lightricks <c>LTX2TextConnectors</c> (<c>connectors/config.json</c>).
/// </summary>
public sealed record Ltx2ConnectorsConfig
{
    [JsonPropertyName("caption_channels")]
    public int CaptionChannels { get; init; } = 3840;

    [JsonPropertyName("video_connector_num_attention_heads")]
    public int VideoConnectorNumAttentionHeads { get; init; } = 30;

    [JsonPropertyName("video_connector_attention_head_dim")]
    public int VideoConnectorAttentionHeadDim { get; init; } = 128;

    [JsonPropertyName("video_connector_num_layers")]
    public int VideoConnectorNumLayers { get; init; } = 2;

    [JsonPropertyName("video_connector_num_learnable_registers")]
    public int VideoConnectorNumLearnableRegisters { get; init; } = 128;

    [JsonPropertyName("audio_connector_num_attention_heads")]
    public int AudioConnectorNumAttentionHeads { get; init; } = 30;

    [JsonPropertyName("audio_connector_attention_head_dim")]
    public int AudioConnectorAttentionHeadDim { get; init; } = 128;

    [JsonPropertyName("audio_connector_num_layers")]
    public int AudioConnectorNumLayers { get; init; } = 2;

    [JsonPropertyName("audio_connector_num_learnable_registers")]
    public int AudioConnectorNumLearnableRegisters { get; init; } = 128;

    [JsonPropertyName("rope_theta")]
    public double RopeTheta { get; init; } = 10000.0;

    [JsonPropertyName("rope_double_precision")]
    public bool RopeDoublePrecision { get; init; } = true;

    [JsonPropertyName("rope_type")]
    public string RopeType { get; init; } = "split";

    [JsonPropertyName("text_proj_in_factor")]
    public int TextProjInFactor { get; init; } = 49;
}

/// <summary>
/// Configuration matching <c>FlowMatchEulerDiscreteScheduler</c> (<c>scheduler/scheduler_config.json</c>).
/// </summary>
public sealed record Ltx2SchedulerConfig
{
    [JsonPropertyName("base_image_seq_len")]
    public int BaseImageSeqLen { get; init; } = 1024;

    [JsonPropertyName("max_image_seq_len")]
    public int MaxImageSeqLen { get; init; } = 4096;

    [JsonPropertyName("base_shift")]
    public double BaseShift { get; init; } = 0.95;

    [JsonPropertyName("max_shift")]
    public double MaxShift { get; init; } = 2.05;

    [JsonPropertyName("num_train_timesteps")]
    public int NumTrainTimesteps { get; init; } = 1000;

    [JsonPropertyName("shift")]
    public double Shift { get; init; } = 1.0;

    [JsonPropertyName("shift_terminal")]
    public double ShiftTerminal { get; init; } = 0.1;

    [JsonPropertyName("use_dynamic_shifting")]
    public bool UseDynamicShifting { get; init; } = true;

    [JsonPropertyName("invert_sigmas")]
    public bool InvertSigmas { get; init; } = false;

    [JsonPropertyName("time_shift_type")]
    public string TimeShiftType { get; init; } = "exponential";
}

/// <summary>
/// Source-generated Native AOT JSON serialization context for all LTX-2 component configurations.
/// </summary>
[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true, ReadCommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true)]
[JsonSerializable(typeof(Ltx2TransformerConfig))]
[JsonSerializable(typeof(Ltx2VideoVaeConfig))]
[JsonSerializable(typeof(Ltx2AudioVaeConfig))]
[JsonSerializable(typeof(Ltx2VocoderConfig))]
[JsonSerializable(typeof(Ltx2ConnectorsConfig))]
[JsonSerializable(typeof(Ltx2SchedulerConfig))]
public sealed partial class Ltx2JsonContext : JsonSerializerContext
{
}

/// <summary>
/// Unified configuration bundle for a Lightricks LTX-2 checkpoint directory.
/// </summary>
public sealed record Ltx2ModelConfig
{
    public Ltx2TransformerConfig Transformer { get; init; } = new();
    public Ltx2VideoVaeConfig VideoVae { get; init; } = new();
    public Ltx2AudioVaeConfig AudioVae { get; init; } = new();
    public Ltx2VocoderConfig Vocoder { get; init; } = new();
    public Ltx2ConnectorsConfig Connectors { get; init; } = new();
    public Ltx2SchedulerConfig Scheduler { get; init; } = new();

    /// <summary>Canonical Lightricks/LTX-2 19B dual-stream audio+video configuration.</summary>
    public static Ltx2ModelConfig Default19B { get; } = new();

    /// <summary>
    /// Creates a deterministic tiny dual-stream configuration suitable for CPU/GPU unit and parity tests.
    /// </summary>
    public static Ltx2ModelConfig CreateTinyForTest(
        int numLayers = 2,
        int videoHeads = 4,
        int videoHeadDim = 32,
        int audioHeads = 4,
        int audioHeadDim = 16,
        int captionDim = 64,
        int latentChannels = 16)
    {
        return new Ltx2ModelConfig
        {
            Transformer = new Ltx2TransformerConfig
            {
                NumLayers = numLayers,
                NumAttentionHeads = videoHeads,
                AttentionHeadDim = videoHeadDim,
                AudioNumAttentionHeads = audioHeads,
                AudioAttentionHeadDim = audioHeadDim,
                InChannels = latentChannels,
                OutChannels = latentChannels,
                AudioInChannels = latentChannels,
                AudioOutChannels = latentChannels,
                CaptionChannels = captionDim,
                CrossAttentionDim = videoHeads * videoHeadDim,
                AudioCrossAttentionDim = audioHeads * audioHeadDim
            },
            VideoVae = new Ltx2VideoVaeConfig
            {
                LatentChannels = latentChannels,
                SpatialCompressionRatio = 8,
                TemporalCompressionRatio = 4
            },
            AudioVae = new Ltx2AudioVaeConfig
            {
                LatentChannels = latentChannels
            },
            Vocoder = new Ltx2VocoderConfig
            {
                InChannels = latentChannels,
                OutChannels = 2,
                OutputSamplingRate = 24000
            }
        };
    }

    /// <summary>
    /// Loads all available component config files from a Hugging Face <c>Lightricks/LTX-2</c> snapshot directory.
    /// Missing sub-configs fall back gracefully to <see cref="Default19B"/> values.
    /// </summary>
    public static Ltx2ModelConfig LoadFromDirectory(string modelDir)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        if (!Directory.Exists(modelDir))
            throw new DirectoryNotFoundException($"LTX-2 model directory not found: '{modelDir}'.");

        return new Ltx2ModelConfig
        {
            Transformer = ReadConfigOrDefault(Path.Combine(modelDir, "transformer", "config.json"), Ltx2JsonContext.Default.Ltx2TransformerConfig) ?? new(),
            VideoVae = ReadConfigOrDefault(Path.Combine(modelDir, "vae", "config.json"), Ltx2JsonContext.Default.Ltx2VideoVaeConfig) ?? new(),
            AudioVae = ReadConfigOrDefault(Path.Combine(modelDir, "audio_vae", "config.json"), Ltx2JsonContext.Default.Ltx2AudioVaeConfig) ?? new(),
            Vocoder = ReadConfigOrDefault(Path.Combine(modelDir, "vocoder", "config.json"), Ltx2JsonContext.Default.Ltx2VocoderConfig) ?? new(),
            Connectors = ReadConfigOrDefault(Path.Combine(modelDir, "connectors", "config.json"), Ltx2JsonContext.Default.Ltx2ConnectorsConfig) ?? new(),
            Scheduler = ReadConfigOrDefault(Path.Combine(modelDir, "scheduler", "scheduler_config.json"), Ltx2JsonContext.Default.Ltx2SchedulerConfig) ?? new()
        };
    }

    private static T? ReadConfigOrDefault<T>(string path, System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo)
        where T : class
    {
        if (!File.Exists(path))
            return null;
        byte[] utf8 = File.ReadAllBytes(path);
        return JsonSerializer.Deserialize(utf8, typeInfo);
    }
}

/// <summary>
/// Configuration for Dual-Stream First-Block Cache (FBCache) on <see cref="Ltx2DiT"/>.
/// Strictly disabled by default on 8-step distilled schedules (<c>NumSteps &lt; 16</c>).
/// </summary>
public sealed record Ltx2FirstBlockCacheConfig
{
    public bool Enabled { get; init; } = false;
    public float ResidualDiffThreshold { get; init; } = 0.05f;
    public int MaxConsecutiveSkips { get; init; } = 2;
    public int ProtectedInitialSteps { get; init; } = 1;
    public int ProtectedFinalSteps { get; init; } = 2;
    public int MinStepsForDefault { get; init; } = 16;

    public static Ltx2FirstBlockCacheConfig Disabled { get; } = new();
}
