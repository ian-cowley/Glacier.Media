namespace Glacier.Media.Audio.Whisper;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Decoding hyperparameters for local <see cref="WhisperModel"/> speech recognition.
/// </summary>
public sealed class WhisperDecodeOptions
{
    public string? Language { get; init; } = "en";
    public bool Translate { get; init; }
    public bool IncludeTimestamps { get; init; } = true;
    public int BeamSize { get; init; } = 1;
    public float LengthPenalty { get; init; } = 1.0f;
    public int MaxNewTokens { get; init; } = 224;
    public int RepetitionNgramSize { get; init; } = 3;
    public int MaxRepetitionCount { get; init; } = 3;
    public float NoSpeechThreshold { get; init; } = 0.6f;
    public bool PadToWindowLength { get; init; }
    public bool CaptureCrossAttention { get; init; }
    public int AlignAttLayer { get; init; } = -1;
}

/// <summary>
/// Precomputed Whisper audio encoder hidden states and cached decoder cross-attention K/V projections.
/// </summary>
public sealed class WhisperEncoderOutput
{
    public float[] HiddenStates { get; }
    public int EncLen { get; }
    internal float[][] CrossK { get; }
    internal float[][] CrossV { get; }

    internal WhisperEncoderOutput(float[] hiddenStates, int encLen, float[][] crossK, float[][] crossV)
    {
        HiddenStates = hiddenStates;
        EncLen = encLen;
        CrossK = crossK;
        CrossV = crossV;
    }
}

/// <summary>
/// Incremental per-layer causal self-attention KV cache for autoregressive Whisper decoding.
/// Clonable for beam search without recomputing previous decoder steps.
/// </summary>
public sealed class WhisperDecoderKvCache
{
    public int Layers { get; }
    public int DModel { get; }
    public int MaxLength { get; }
    public int Length { get; internal set; }

    internal float[][] SelfK { get; }
    internal float[][] SelfV { get; }

    public WhisperDecoderKvCache(int layers, int dModel, int maxLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dModel);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxLength);

        Layers = layers;
        DModel = dModel;
        MaxLength = maxLength;
        SelfK = new float[layers][];
        SelfV = new float[layers][];
        int layerElems = checked(maxLength * dModel);
        for (int l = 0; l < layers; l++)
        {
            SelfK[l] = new float[layerElems];
            SelfV[l] = new float[layerElems];
        }
    }

    public void Reset() => Length = 0;

    public WhisperDecoderKvCache Clone()
    {
        var copy = new WhisperDecoderKvCache(Layers, DModel, MaxLength) { Length = Length };
        int activeElems = Length * DModel;
        if (activeElems > 0)
        {
            for (int l = 0; l < Layers; l++)
            {
                Array.Copy(SelfK[l], copy.SelfK[l], activeElems);
                Array.Copy(SelfV[l], copy.SelfV[l], activeElems);
            }
        }
        return copy;
    }
}

/// <summary>
/// Detailed output of a single Whisper decoding pass, including AlignAtt cross-attention frame targets.
/// </summary>
public sealed record WhisperDecodeTrace(
    int[] GeneratedTokens,
    float[] CrossAttentionFrames,
    float NoSpeechProbability,
    int EncoderFrames,
    TranscriptionResult Result);

/// <summary>
/// Pure-C# .NET 10 Native AOT Whisper Encoder-Decoder speech recognition engine.
/// Loads both HuggingFace <c>.safetensors</c> (<c>F32</c>/<c>F16</c>/<c>BF16</c>) and <c>whisper.cpp</c> <c>.gguf</c>
/// (<c>Q4_K</c>/<c>Q5_K</c>/<c>Q6_K</c>/<c>Q8_0</c>/<c>F16</c>/<c>F32</c>) checkpoints using
/// <see cref="QuantKernels.MatMulBatch"/> and <see cref="QuantKernels.SgemmNT"/> with zero external native runtimes.
/// </summary>
public sealed unsafe class WhisperModel : IDisposable
{
    private sealed class LinearWeight
    {
        public float[]? DenseWeight; // [OutFeatures, InFeatures] (SafeTensors F32/F16/BF16)
        public GgufType QuantType;
        public byte* QuantPtr;       // Direct GGUF mmap pointer (zero F32 expansion!)
        public float[]? Bias;        // [OutFeatures]
        public int InFeatures;
        public int OutFeatures;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Forward(ReadOnlySpan<float> input, Span<float> output, int batchSize)
        {
            if (batchSize <= 0) return;

            if (DenseWeight != null)
            {
                KittenTensorOps.BatchLinear(
                    input,
                    DenseWeight,
                    Bias != null ? Bias : ReadOnlySpan<float>.Empty,
                    output,
                    batchSize,
                    InFeatures,
                    OutFeatures);
                return;
            }

            fixed (float* pIn = input, pOut = output)
            {
                QuantKernels.MatMulBatch(QuantType, QuantPtr, pIn, pOut, InFeatures, OutFeatures, batchSize);
                if (Bias != null)
                {
                    fixed (float* pB = Bias)
                    {
                        for (int b = 0; b < batchSize; b++)
                            AddBiasRow(pOut + (nint)b * OutFeatures, pB, OutFeatures);
                    }
                }
            }
        }
    }

    private sealed class EncoderLayer
    {
        public required float[] AttnLnW;
        public required float[] AttnLnB;
        public required LinearWeight QProj;
        public required LinearWeight KProj;
        public required LinearWeight VProj;
        public required LinearWeight OutProj;
        public required float[] MlpLnW;
        public required float[] MlpLnB;
        public required LinearWeight Fc1;
        public required LinearWeight Fc2;
    }

    private sealed class DecoderLayer
    {
        public required float[] SelfLnW;
        public required float[] SelfLnB;
        public required LinearWeight SelfQ;
        public required LinearWeight SelfK;
        public required LinearWeight SelfV;
        public required LinearWeight SelfOut;

        public required float[] CrossLnW;
        public required float[] CrossLnB;
        public required LinearWeight CrossQ;
        public required LinearWeight CrossK;
        public required LinearWeight CrossV;
        public required LinearWeight CrossOut;

        public required float[] MlpLnW;
        public required float[] MlpLnB;
        public required LinearWeight Fc1;
        public required LinearWeight Fc2;
    }

    private readonly GgufFile? _ggufFile; // Kept alive for zero-copy quantized GGUF tensor pointers
    private readonly MelSpectrogram _mel;

    // Encoder stem & blocks
    private readonly float[] _conv1W;   // [DModel, NumMelBins, 3]
    private readonly float[] _conv1B;   // [DModel]
    private readonly float[] _conv2W;   // [DModel, DModel, 3]
    private readonly float[] _conv2B;   // [DModel]
    private readonly float[] _encPosEmb;// [MaxSourcePositions, DModel]
    private readonly EncoderLayer[] _encLayers;
    private readonly float[] _encLnW;
    private readonly float[] _encLnB;

    // Decoder embeddings, blocks & head
    private readonly float[]? _tokEmbDense; // [VocabSize, DModel] for SafeTensors
    private readonly GgufType _tokEmbType;
    private readonly byte* _tokEmbPtr;      // GGUF quantized/dense token embedding pointer
    private readonly float[] _decPosEmb;    // [MaxTargetPositions, DModel]
    private readonly DecoderLayer[] _decLayers;
    private readonly float[] _decLnW;
    private readonly float[] _decLnB;
    private readonly LinearWeight _lmHead;  // Explicit proj_out or tied token_embedding

    private bool _disposed;

    public WhisperConfig Config { get; }
    public WhisperTokenizer Tokenizer { get; }
    public string ActiveBackend { get; }

    private WhisperModel(
        WhisperConfig config,
        WhisperTokenizer tokenizer,
        string activeBackend,
        GgufFile? ggufFile,
        float[] conv1W, float[] conv1B,
        float[] conv2W, float[] conv2B,
        float[] encPosEmb, EncoderLayer[] encLayers, float[] encLnW, float[] encLnB,
        float[]? tokEmbDense, GgufType tokEmbType, byte* tokEmbPtr,
        float[] decPosEmb, DecoderLayer[] decLayers, float[] decLnW, float[] decLnB,
        LinearWeight lmHead)
    {
        Config = config;
        Tokenizer = tokenizer;
        ActiveBackend = activeBackend;
        _ggufFile = ggufFile;
        _conv1W = conv1W;
        _conv1B = conv1B;
        _conv2W = conv2W;
        _conv2B = conv2B;
        _encPosEmb = encPosEmb;
        _encLayers = encLayers;
        _encLnW = encLnW;
        _encLnB = encLnB;
        _tokEmbDense = tokEmbDense;
        _tokEmbType = tokEmbType;
        _tokEmbPtr = tokEmbPtr;
        _decPosEmb = decPosEmb;
        _decLayers = decLayers;
        _decLnW = decLnW;
        _decLnB = decLnB;
        _lmHead = lmHead;
        _mel = MelSpectrogram.CreateWhisper(config.NumMelBins);
    }

    /// <summary>
    /// Opens a local Whisper <c>.safetensors</c> or <c>.gguf</c> model checkpoint.
    /// </summary>
    public static WhisperModel Open(
        string modelPath,
        WhisperConfig? config = null,
        WhisperTokenizer? tokenizer = null,
        string? tokenizerPath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Whisper model file not found: {modelPath}", modelPath);

        bool isGguf = modelPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || HasGgufMagic(modelPath);
        return isGguf
            ? OpenGguf(modelPath, config, tokenizer, tokenizerPath)
            : OpenSafetensors(modelPath, config, tokenizer, tokenizerPath);
    }

    public static WhisperModel OpenSafetensors(
        string safetensorsPath,
        WhisperConfig? config = null,
        WhisperTokenizer? tokenizer = null,
        string? tokenizerPath = null)
    {
        using var sf = SafetensorsFile.Open(safetensorsPath);
        WhisperConfig cfg = config ?? TryLoadSidecarConfig(safetensorsPath) ?? WhisperConfig.FromSafetensors(sf);
        cfg.Validate();
        WhisperTokenizer tok = tokenizer ?? TryLoadSidecarTokenizer(safetensorsPath, tokenizerPath, cfg) ?? WhisperTokenizer.CreateDefault(cfg);

        int d = cfg.DModel;
        int encFfn = cfg.EncoderFfnDim;
        int decFfn = cfg.DecoderFfnDim;

        float[] conv1W = LoadStRequired(sf, "model.encoder.conv1.weight", "encoder.conv1.weight");
        float[] conv1B = LoadStOptional(sf, d, "model.encoder.conv1.bias", "encoder.conv1.bias");
        float[] conv2W = LoadStRequired(sf, "model.encoder.conv2.weight", "encoder.conv2.weight");
        float[] conv2B = LoadStOptional(sf, d, "model.encoder.conv2.bias", "encoder.conv2.bias");
        float[] encPos = LoadStRequired(sf, "model.encoder.embed_positions.weight", "encoder.positional_embedding");

        var encLayers = new EncoderLayer[cfg.EncoderLayers];
        for (int i = 0; i < cfg.EncoderLayers; i++)
        {
            string hf = $"model.encoder.layers.{i}";
            string oai = $"encoder.blocks.{i}";
            encLayers[i] = new EncoderLayer
            {
                AttnLnW = LoadStRequired(sf, $"{hf}.self_attn_layer_norm.weight", $"{oai}.attn_ln.weight"),
                AttnLnB = LoadStOptional(sf, d, $"{hf}.self_attn_layer_norm.bias", $"{oai}.attn_ln.bias"),
                QProj = LoadStLinear(sf, d, d, $"{hf}.self_attn.q_proj", $"{oai}.attn.query"),
                KProj = LoadStLinear(sf, d, d, $"{hf}.self_attn.k_proj", $"{oai}.attn.key"),
                VProj = LoadStLinear(sf, d, d, $"{hf}.self_attn.v_proj", $"{oai}.attn.value"),
                OutProj = LoadStLinear(sf, d, d, $"{hf}.self_attn.out_proj", $"{oai}.attn.out"),
                MlpLnW = LoadStRequired(sf, $"{hf}.final_layer_norm.weight", $"{oai}.mlp_ln.weight"),
                MlpLnB = LoadStOptional(sf, d, $"{hf}.final_layer_norm.bias", $"{oai}.mlp_ln.bias"),
                Fc1 = LoadStLinear(sf, d, encFfn, $"{hf}.fc1", $"{oai}.mlp.0"),
                Fc2 = LoadStLinear(sf, encFfn, d, $"{hf}.fc2", $"{oai}.mlp.2")
            };
        }

        float[] encLnW = LoadStRequired(sf, "model.encoder.layer_norm.weight", "encoder.ln_post.weight");
        float[] encLnB = LoadStOptional(sf, d, "model.encoder.layer_norm.bias", "encoder.ln_post.bias");

        float[] tokEmb = LoadStRequired(sf, "model.decoder.embed_tokens.weight", "decoder.token_embedding");
        float[] decPos = LoadStRequired(sf, "model.decoder.embed_positions.weight", "decoder.positional_embedding");

        var decLayers = new DecoderLayer[cfg.DecoderLayers];
        for (int i = 0; i < cfg.DecoderLayers; i++)
        {
            string hf = $"model.decoder.layers.{i}";
            string oai = $"decoder.blocks.{i}";
            decLayers[i] = new DecoderLayer
            {
                SelfLnW = LoadStRequired(sf, $"{hf}.self_attn_layer_norm.weight", $"{oai}.attn_ln.weight"),
                SelfLnB = LoadStOptional(sf, d, $"{hf}.self_attn_layer_norm.bias", $"{oai}.attn_ln.bias"),
                SelfQ = LoadStLinear(sf, d, d, $"{hf}.self_attn.q_proj", $"{oai}.attn.query"),
                SelfK = LoadStLinear(sf, d, d, $"{hf}.self_attn.k_proj", $"{oai}.attn.key"),
                SelfV = LoadStLinear(sf, d, d, $"{hf}.self_attn.v_proj", $"{oai}.attn.value"),
                SelfOut = LoadStLinear(sf, d, d, $"{hf}.self_attn.out_proj", $"{oai}.attn.out"),

                CrossLnW = LoadStRequired(sf, $"{hf}.encoder_attn_layer_norm.weight", $"{oai}.cross_attn_ln.weight"),
                CrossLnB = LoadStOptional(sf, d, $"{hf}.encoder_attn_layer_norm.bias", $"{oai}.cross_attn_ln.bias"),
                CrossQ = LoadStLinear(sf, d, d, $"{hf}.encoder_attn.q_proj", $"{oai}.cross_attn.query"),
                CrossK = LoadStLinear(sf, d, d, $"{hf}.encoder_attn.k_proj", $"{oai}.cross_attn.key"),
                CrossV = LoadStLinear(sf, d, d, $"{hf}.encoder_attn.v_proj", $"{oai}.cross_attn.value"),
                CrossOut = LoadStLinear(sf, d, d, $"{hf}.encoder_attn.out_proj", $"{oai}.cross_attn.out"),

                MlpLnW = LoadStRequired(sf, $"{hf}.final_layer_norm.weight", $"{oai}.mlp_ln.weight"),
                MlpLnB = LoadStOptional(sf, d, $"{hf}.final_layer_norm.bias", $"{oai}.mlp_ln.bias"),
                Fc1 = LoadStLinear(sf, d, decFfn, $"{hf}.fc1", $"{oai}.mlp.0"),
                Fc2 = LoadStLinear(sf, decFfn, d, $"{hf}.fc2", $"{oai}.mlp.2")
            };
        }

        float[] decLnW = LoadStRequired(sf, "model.decoder.layer_norm.weight", "decoder.ln.weight");
        float[] decLnB = LoadStOptional(sf, d, "model.decoder.layer_norm.bias", "decoder.ln.bias");

        LinearWeight lmHead = sf.ContainsTensor("proj_out.weight")
            ? LoadStLinear(sf, d, cfg.VocabSize, "proj_out")
            : new LinearWeight { DenseWeight = tokEmb, InFeatures = d, OutFeatures = cfg.VocabSize };

        return new WhisperModel(
            cfg, tok, "LocalWhisperCpuSimd(SafeTensors)", ggufFile: null,
            conv1W, conv1B, conv2W, conv2B, encPos, encLayers, encLnW, encLnB,
            tokEmb, GgufType.F32, null, decPos, decLayers, decLnW, decLnB, lmHead);
    }

    public static WhisperModel OpenGguf(
        string ggufPath,
        WhisperConfig? config = null,
        WhisperTokenizer? tokenizer = null,
        string? tokenizerPath = null)
    {
        GgufFile gguf = GgufFile.Open(ggufPath);
        try
        {
            WhisperConfig cfg = config ?? WhisperConfig.FromGguf(gguf);
            cfg.Validate();
            WhisperTokenizer tok = tokenizer
                ?? TryLoadSidecarTokenizer(ggufPath, tokenizerPath, cfg)
                ?? WhisperTokenizer.FromGguf(gguf, cfg);

            int d = cfg.DModel;
            int encFfn = cfg.EncoderFfnDim;
            int decFfn = cfg.DecoderFfnDim;

            float[] conv1W = LoadGgufFloatArray(gguf, "model.encoder.conv1.weight", "encoder.conv1.weight");
            float[] conv1B = LoadGgufOptionalFloatArray(gguf, d, "model.encoder.conv1.bias", "encoder.conv1.bias");
            float[] conv2W = LoadGgufFloatArray(gguf, "model.encoder.conv2.weight", "encoder.conv2.weight");
            float[] conv2B = LoadGgufOptionalFloatArray(gguf, d, "model.encoder.conv2.bias", "encoder.conv2.bias");
            float[] encPos = LoadGgufFloatArray(gguf, "model.encoder.embed_positions.weight", "encoder.positional_embedding");

            var encLayers = new EncoderLayer[cfg.EncoderLayers];
            for (int i = 0; i < cfg.EncoderLayers; i++)
            {
                string hf = $"model.encoder.layers.{i}";
                string oai = $"encoder.blocks.{i}";
                encLayers[i] = new EncoderLayer
                {
                    AttnLnW = LoadGgufFloatArray(gguf, $"{hf}.self_attn_layer_norm.weight", $"{oai}.attn_ln.weight"),
                    AttnLnB = LoadGgufOptionalFloatArray(gguf, d, $"{hf}.self_attn_layer_norm.bias", $"{oai}.attn_ln.bias"),
                    QProj = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.q_proj", $"{oai}.attn.query"),
                    KProj = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.k_proj", $"{oai}.attn.key"),
                    VProj = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.v_proj", $"{oai}.attn.value"),
                    OutProj = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.out_proj", $"{oai}.attn.out"),
                    MlpLnW = LoadGgufFloatArray(gguf, $"{hf}.final_layer_norm.weight", $"{oai}.mlp_ln.weight"),
                    MlpLnB = LoadGgufOptionalFloatArray(gguf, d, $"{hf}.final_layer_norm.bias", $"{oai}.mlp_ln.bias"),
                    Fc1 = LoadGgufLinear(gguf, d, encFfn, $"{hf}.fc1", $"{oai}.mlp.0"),
                    Fc2 = LoadGgufLinear(gguf, encFfn, d, $"{hf}.fc2", $"{oai}.mlp.2")
                };
            }

            float[] encLnW = LoadGgufFloatArray(gguf, "model.encoder.layer_norm.weight", "encoder.ln_post.weight");
            float[] encLnB = LoadGgufOptionalFloatArray(gguf, d, "model.encoder.layer_norm.bias", "encoder.ln_post.bias");

            GgufTensorInfo tokInfo = RequireGgufTensor(gguf, "model.decoder.embed_tokens.weight", "decoder.token_embedding", "token_embd.weight");
            byte* tokPtr = gguf.GetTensorPointer(tokInfo);
            float[] decPos = LoadGgufFloatArray(gguf, "model.decoder.embed_positions.weight", "decoder.positional_embedding");

            var decLayers = new DecoderLayer[cfg.DecoderLayers];
            for (int i = 0; i < cfg.DecoderLayers; i++)
            {
                string hf = $"model.decoder.layers.{i}";
                string oai = $"decoder.blocks.{i}";
                decLayers[i] = new DecoderLayer
                {
                    SelfLnW = LoadGgufFloatArray(gguf, $"{hf}.self_attn_layer_norm.weight", $"{oai}.attn_ln.weight"),
                    SelfLnB = LoadGgufOptionalFloatArray(gguf, d, $"{hf}.self_attn_layer_norm.bias", $"{oai}.attn_ln.bias"),
                    SelfQ = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.q_proj", $"{oai}.attn.query"),
                    SelfK = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.k_proj", $"{oai}.attn.key"),
                    SelfV = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.v_proj", $"{oai}.attn.value"),
                    SelfOut = LoadGgufLinear(gguf, d, d, $"{hf}.self_attn.out_proj", $"{oai}.attn.out"),

                    CrossLnW = LoadGgufFloatArray(gguf, $"{hf}.encoder_attn_layer_norm.weight", $"{oai}.cross_attn_ln.weight"),
                    CrossLnB = LoadGgufOptionalFloatArray(gguf, d, $"{hf}.encoder_attn_layer_norm.bias", $"{oai}.cross_attn_ln.bias"),
                    CrossQ = LoadGgufLinear(gguf, d, d, $"{hf}.encoder_attn.q_proj", $"{oai}.cross_attn.query"),
                    CrossK = LoadGgufLinear(gguf, d, d, $"{hf}.encoder_attn.k_proj", $"{oai}.cross_attn.key"),
                    CrossV = LoadGgufLinear(gguf, d, d, $"{hf}.encoder_attn.v_proj", $"{oai}.cross_attn.value"),
                    CrossOut = LoadGgufLinear(gguf, d, d, $"{hf}.encoder_attn.out_proj", $"{oai}.cross_attn.out"),

                    MlpLnW = LoadGgufFloatArray(gguf, $"{hf}.final_layer_norm.weight", $"{oai}.mlp_ln.weight"),
                    MlpLnB = LoadGgufOptionalFloatArray(gguf, d, $"{hf}.final_layer_norm.bias", $"{oai}.mlp_ln.bias"),
                    Fc1 = LoadGgufLinear(gguf, d, decFfn, $"{hf}.fc1", $"{oai}.mlp.0"),
                    Fc2 = LoadGgufLinear(gguf, decFfn, d, $"{hf}.fc2", $"{oai}.mlp.2")
                };
            }

            float[] decLnW = LoadGgufFloatArray(gguf, "model.decoder.layer_norm.weight", "decoder.ln.weight");
            float[] decLnB = LoadGgufOptionalFloatArray(gguf, d, "model.decoder.layer_norm.bias", "decoder.ln.bias");

            LinearWeight lmHead = gguf.Tensors.ContainsKey("proj_out.weight") || gguf.Tensors.ContainsKey("output.weight")
                ? LoadGgufLinear(gguf, d, cfg.VocabSize, "proj_out", "output")
                : new LinearWeight { QuantType = tokInfo.Type, QuantPtr = tokPtr, InFeatures = d, OutFeatures = cfg.VocabSize };

            return new WhisperModel(
                cfg, tok, $"LocalWhisperCpuQuant({tokInfo.Type})", ggufFile: gguf,
                conv1W, conv1B, conv2W, conv2B, encPos, encLayers, encLnW, encLnB,
                null, tokInfo.Type, tokPtr, decPos, decLayers, decLnW, decLnB, lmHead);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    public WhisperDecoderKvCache CreateKvCache()
        => new(Config.DecoderLayers, Config.DModel, Config.MaxTargetPositions);

    /// <summary>
    /// Computes normalized Whisper log-mel spectrogram <c>[NumMelBins, nFrames]</c> from PCM audio,
    /// resampling automatically to 16 kHz when needed.
    /// </summary>
    public (float[] Mel, int Frames) ExtractMel(ReadOnlySpan<float> audio, int sampleRate = 16000, bool padToWindow = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);

        int maxMelFrames = Config.MaxSourcePositions * 2;
        if (audio.IsEmpty)
        {
            int emptyFrames = padToWindow ? maxMelFrames : 2;
            return (new float[Config.NumMelBins * emptyFrames], emptyFrames);
        }

        float[]? resampled = sampleRate != Config.SampleRate
            ? AudioResampler.Resample(audio, sampleRate, Config.SampleRate)
            : null;
        ReadOnlySpan<float> pcm16k = resampled != null ? resampled : audio;

        int targetSamples = padToWindow ? Config.ChunkSeconds * Config.SampleRate : pcm16k.Length;
        float[]? paddedAudio = null;
        if (padToWindow && pcm16k.Length != targetSamples)
        {
            paddedAudio = new float[targetSamples];
            pcm16k.Slice(0, Math.Min(pcm16k.Length, targetSamples)).CopyTo(paddedAudio);
            pcm16k = paddedAudio;
        }

        int rawFrames = _mel.GetFrameCount(pcm16k.Length);
        if (rawFrames <= 0)
        {
            int minFrames = 2;
            return (new float[Config.NumMelBins * minFrames], minFrames);
        }

        int usedFrames = Math.Min(rawFrames, maxMelFrames);
        float[] rawMel = new float[Config.NumMelBins * rawFrames];
        _mel.Process(pcm16k, rawMel);

        if (usedFrames == rawFrames)
            return (rawMel, rawFrames);

        float[] trimmed = new float[Config.NumMelBins * usedFrames];
        for (int m = 0; m < Config.NumMelBins; m++)
            rawMel.AsSpan(m * rawFrames, usedFrames).CopyTo(trimmed.AsSpan(m * usedFrames, usedFrames));
        return (trimmed, usedFrames);
    }

    /// <summary>
    /// Runs the Whisper audio encoder (2x Conv1d + GELU stem, positional embeddings, Transformer blocks, final LayerNorm)
    /// and precomputes all decoder layers' cross-attention K/V projections once for the window.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public WhisperEncoderOutput Encode(ReadOnlySpan<float> melChannelFirst, int melFrames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (melFrames <= 0)
            throw new ArgumentOutOfRangeException(nameof(melFrames), "Mel frame count must be positive.");

        int d = Config.DModel;
        int nMels = Config.NumMelBins;
        int encFfn = Config.EncoderFfnDim;
        int heads = Config.EncoderAttentionHeads;
        int headDim = Config.EncoderHeadDim;
        float eps = Config.LayerNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);

        // 1. Conv1d stem: [nMels, melFrames] -> [d, melFrames] -> stride-2 -> [d, encLen]
        using var c1Buf = AudioScratchPool.Rent(d * melFrames);
        KittenTensorOps.Conv1D(melChannelFirst, _conv1W, _conv1B, c1Buf.Span, nMels, d, melFrames, kernelSize: 3, padding: 1, stride: 1);
        SimdAudioMath.GeluInPlace(c1Buf.Span);

        int rawEncLen = (melFrames + 2 - 3) / 2 + 1;
        if (rawEncLen <= 0) rawEncLen = 1;
        using var c2Buf = AudioScratchPool.Rent(d * rawEncLen);
        KittenTensorOps.Conv1D(c1Buf.ReadOnlySpan, _conv2W, _conv2B, c2Buf.Span, d, d, melFrames, kernelSize: 3, padding: 1, stride: 2);
        SimdAudioMath.GeluInPlace(c2Buf.Span);

        int encLen = Math.Min(rawEncLen, Config.MaxSourcePositions);
        float[] x = new float[encLen * d];
        Span<float> c2Span = c2Buf.Span;

        // Transpose [d, encLen] -> [encLen, d] + add positional embeddings
        for (int t = 0; t < encLen; t++)
        {
            int rowBase = t * d;
            for (int c = 0; c < d; c++)
                x[rowBase + c] = c2Span[c * rawEncLen + t] + _encPosEmb[rowBase + c];
        }

        // 2. Encoder Transformer layers
        using var normBuf = AudioScratchPool.Rent(encLen * d);
        using var qBuf = AudioScratchPool.Rent(encLen * d);
        using var kBuf = AudioScratchPool.Rent(encLen * d);
        using var vBuf = AudioScratchPool.Rent(encLen * d);
        using var ctxBuf = AudioScratchPool.Rent(encLen * d);
        using var outBuf = AudioScratchPool.Rent(encLen * d);
        using var ffnBuf = AudioScratchPool.Rent(encLen * encFfn);

        for (int l = 0; l < _encLayers.Length; l++)
        {
            var blk = _encLayers[l];
            KittenTensorOps.LayerNorm(x, blk.AttnLnW, blk.AttnLnB, normBuf.Span, encLen, d, eps);

            blk.QProj.Forward(normBuf.ReadOnlySpan, qBuf.Span, encLen);
            blk.KProj.Forward(normBuf.ReadOnlySpan, kBuf.Span, encLen);
            blk.VProj.Forward(normBuf.ReadOnlySpan, vBuf.Span, encLen);

            MultiHeadAttentionBatch(
                qBuf.ReadOnlySpan, kBuf.ReadOnlySpan, vBuf.ReadOnlySpan, ctxBuf.Span,
                qLen: encLen, kvLen: encLen, dModel: d, numHeads: heads, scale: scale, causal: false);

            blk.OutProj.Forward(ctxBuf.ReadOnlySpan, outBuf.Span, encLen);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);

            KittenTensorOps.LayerNorm(x, blk.MlpLnW, blk.MlpLnB, normBuf.Span, encLen, d, eps);
            blk.Fc1.Forward(normBuf.ReadOnlySpan, ffnBuf.Span, encLen);
            SimdAudioMath.GeluInPlace(ffnBuf.Span);
            blk.Fc2.Forward(ffnBuf.ReadOnlySpan, outBuf.Span, encLen);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);
        }

        // 3. Final Encoder LayerNorm
        KittenTensorOps.LayerNorm(x, _encLnW, _encLnB, x, encLen, d, eps);

        // 4. Precompute Decoder Cross-Attention K/V projections once for the entire audio window
        int nDec = _decLayers.Length;
        var crossK = new float[nDec][];
        var crossV = new float[nDec][];
        for (int l = 0; l < nDec; l++)
        {
            crossK[l] = new float[encLen * d];
            crossV[l] = new float[encLen * d];
            _decLayers[l].CrossK.Forward(x, crossK[l], encLen);
            _decLayers[l].CrossV.Forward(x, crossV[l], encLen);
        }

        return new WhisperEncoderOutput(x, encLen, crossK, crossV);
    }

    /// <summary>
    /// Runs the Whisper audio encoder and returns every layer's hidden state matching Hugging Face
    /// <c>WhisperEncoder(output_hidden_states=True).hidden_states</c>: index <c>0</c> is the post-positional-embedding
    /// input, indices <c>1..EncoderLayers-1</c> follow each encoder block, and index <c>EncoderLayers</c> is the
    /// final LayerNorm output (identical to <see cref="Encode"/>'s <see cref="WhisperEncoderOutput.HiddenStates"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public (float[][] HiddenStates, int EncLen) EncodeAllHiddenStates(ReadOnlySpan<float> melChannelFirst, int melFrames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (melFrames <= 0)
            throw new ArgumentOutOfRangeException(nameof(melFrames), "Mel frame count must be positive.");

        int d = Config.DModel;
        int nMels = Config.NumMelBins;
        int encFfn = Config.EncoderFfnDim;
        int heads = Config.EncoderAttentionHeads;
        int headDim = Config.EncoderHeadDim;
        float eps = Config.LayerNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);

        // 1. Conv1d stem: [nMels, melFrames] -> [d, melFrames] -> stride-2 -> [d, encLen]
        using var c1Buf = AudioScratchPool.Rent(d * melFrames);
        KittenTensorOps.Conv1D(melChannelFirst, _conv1W, _conv1B, c1Buf.Span, nMels, d, melFrames, kernelSize: 3, padding: 1, stride: 1);
        SimdAudioMath.GeluInPlace(c1Buf.Span);

        int rawEncLen = (melFrames + 2 - 3) / 2 + 1;
        if (rawEncLen <= 0) rawEncLen = 1;
        using var c2Buf = AudioScratchPool.Rent(d * rawEncLen);
        KittenTensorOps.Conv1D(c1Buf.ReadOnlySpan, _conv2W, _conv2B, c2Buf.Span, d, d, melFrames, kernelSize: 3, padding: 1, stride: 2);
        SimdAudioMath.GeluInPlace(c2Buf.Span);

        int encLen = Math.Min(rawEncLen, Config.MaxSourcePositions);
        float[] x = new float[encLen * d];
        Span<float> c2Span = c2Buf.Span;

        for (int t = 0; t < encLen; t++)
        {
            int rowBase = t * d;
            for (int c = 0; c < d; c++)
                x[rowBase + c] = c2Span[c * rawEncLen + t] + _encPosEmb[rowBase + c];
        }

        int numStates = _encLayers.Length + 1;
        var states = new float[numStates][];
        states[0] = (float[])x.Clone();

        // 2. Encoder Transformer layers
        using var normBuf = AudioScratchPool.Rent(encLen * d);
        using var qBuf = AudioScratchPool.Rent(encLen * d);
        using var kBuf = AudioScratchPool.Rent(encLen * d);
        using var vBuf = AudioScratchPool.Rent(encLen * d);
        using var ctxBuf = AudioScratchPool.Rent(encLen * d);
        using var outBuf = AudioScratchPool.Rent(encLen * d);
        using var ffnBuf = AudioScratchPool.Rent(encLen * encFfn);

        for (int l = 0; l < _encLayers.Length; l++)
        {
            var blk = _encLayers[l];
            KittenTensorOps.LayerNorm(x, blk.AttnLnW, blk.AttnLnB, normBuf.Span, encLen, d, eps);

            blk.QProj.Forward(normBuf.ReadOnlySpan, qBuf.Span, encLen);
            blk.KProj.Forward(normBuf.ReadOnlySpan, kBuf.Span, encLen);
            blk.VProj.Forward(normBuf.ReadOnlySpan, vBuf.Span, encLen);

            MultiHeadAttentionBatch(
                qBuf.ReadOnlySpan, kBuf.ReadOnlySpan, vBuf.ReadOnlySpan, ctxBuf.Span,
                qLen: encLen, kvLen: encLen, dModel: d, numHeads: heads, scale: scale, causal: false);

            blk.OutProj.Forward(ctxBuf.ReadOnlySpan, outBuf.Span, encLen);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);

            KittenTensorOps.LayerNorm(x, blk.MlpLnW, blk.MlpLnB, normBuf.Span, encLen, d, eps);
            blk.Fc1.Forward(normBuf.ReadOnlySpan, ffnBuf.Span, encLen);
            SimdAudioMath.GeluInPlace(ffnBuf.Span);
            blk.Fc2.Forward(ffnBuf.ReadOnlySpan, outBuf.Span, encLen);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);

            if (l < _encLayers.Length - 1)
                states[l + 1] = (float[])x.Clone();
        }

        // 3. Final Encoder LayerNorm -> final hidden state matches Encode() output bit-for-bit
        KittenTensorOps.LayerNorm(x, _encLnW, _encLnB, x, encLen, d, eps);
        states[_encLayers.Length] = x;

        return (states, encLen);
    }

    /// <summary>
    /// Executes one incremental cached decoder step for <paramref name="tokenId"/>, updating <paramref name="cache"/>
    /// in place and writing next-token logits <c>[VocabSize]</c> into <paramref name="outLogits"/>.
    /// Optionally records head-averaged cross-attention probabilities over encoder frames for AlignAtt streaming.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void DecodeStepCached(
        int tokenId,
        WhisperEncoderOutput encoderOutput,
        WhisperDecoderKvCache cache,
        Span<float> outLogits,
        Span<float> outCrossAttnMean = default,
        int alignAttLayer = -1)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(encoderOutput);
        ArgumentNullException.ThrowIfNull(cache);

        int pos = cache.Length;
        if (pos >= cache.MaxLength)
            throw new InvalidOperationException($"Decoder KV cache reached max length ({cache.MaxLength}).");

        int d = Config.DModel;
        int decFfn = Config.DecoderFfnDim;
        int heads = Config.DecoderAttentionHeads;
        int headDim = Config.DecoderHeadDim;
        float eps = Config.LayerNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);
        int encLen = encoderOutput.EncLen;
        int targetAlignLayer = alignAttLayer >= 0
            ? Math.Clamp(alignAttLayer, 0, _decLayers.Length - 1)
            : _decLayers.Length - 1;

        using var xBuf = AudioScratchPool.Rent(d);
        using var normBuf = AudioScratchPool.Rent(d);
        using var qBuf = AudioScratchPool.Rent(d);
        using var ctxBuf = AudioScratchPool.Rent(d);
        using var outBuf = AudioScratchPool.Rent(d);
        using var ffnBuf = AudioScratchPool.Rent(decFfn);

        Span<float> x = xBuf.Span;
        ExtractTokenEmbedding(tokenId, x);
        ReadOnlySpan<float> posRow = _decPosEmb.AsSpan(pos * d, d);
        SimdAudioMath.AddInPlace(x, posRow);

        int kvLen = pos + 1;
        for (int l = 0; l < _decLayers.Length; l++)
        {
            var blk = _decLayers[l];

            // 1. Causal Self-Attention with incremental KV cache
            KittenTensorOps.LayerNorm(x, blk.SelfLnW, blk.SelfLnB, normBuf.Span, 1, d, eps);
            blk.SelfQ.Forward(normBuf.ReadOnlySpan, qBuf.Span, 1);
            blk.SelfK.Forward(normBuf.ReadOnlySpan, cache.SelfK[l].AsSpan(pos * d, d), 1);
            blk.SelfV.Forward(normBuf.ReadOnlySpan, cache.SelfV[l].AsSpan(pos * d, d), 1);

            SingleQueryMultiHeadAttention(
                qBuf.ReadOnlySpan,
                cache.SelfK[l].AsSpan(0, kvLen * d),
                cache.SelfV[l].AsSpan(0, kvLen * d),
                ctxBuf.Span,
                kvLen, d, heads, scale,
                outMeanWeights: Span<float>.Empty);

            blk.SelfOut.Forward(ctxBuf.ReadOnlySpan, outBuf.Span, 1);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);

            // 2. Cross-Attention over precomputed Encoder K/V (with optional AlignAtt weight capture)
            KittenTensorOps.LayerNorm(x, blk.CrossLnW, blk.CrossLnB, normBuf.Span, 1, d, eps);
            blk.CrossQ.Forward(normBuf.ReadOnlySpan, qBuf.Span, 1);

            Span<float> alignOut = (!outCrossAttnMean.IsEmpty && l == targetAlignLayer)
                ? outCrossAttnMean.Slice(0, Math.Min(outCrossAttnMean.Length, encLen))
                : Span<float>.Empty;

            SingleQueryMultiHeadAttention(
                qBuf.ReadOnlySpan,
                encoderOutput.CrossK[l],
                encoderOutput.CrossV[l],
                ctxBuf.Span,
                encLen, d, heads, scale,
                outMeanWeights: alignOut);

            blk.CrossOut.Forward(ctxBuf.ReadOnlySpan, outBuf.Span, 1);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);

            // 3. Pre-norm FFN
            KittenTensorOps.LayerNorm(x, blk.MlpLnW, blk.MlpLnB, normBuf.Span, 1, d, eps);
            blk.Fc1.Forward(normBuf.ReadOnlySpan, ffnBuf.Span, 1);
            SimdAudioMath.GeluInPlace(ffnBuf.Span);
            blk.Fc2.Forward(ffnBuf.ReadOnlySpan, outBuf.Span, 1);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);
        }

        KittenTensorOps.LayerNorm(x, _decLnW, _decLnB, x, 1, d, eps);
        _lmHead.Forward(x, outLogits, 1);
        cache.Length = pos + 1;
    }

    /// <summary>
    /// Executes an uncached full-prefix decoder forward pass over <paramref name="tokenIds"/> and writes the final
    /// token's logits <c>[VocabSize]</c> into <paramref name="outLastLogits"/> (exact mathematical reference for KV-cache parity).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void DecodePrefixUncached(
        ReadOnlySpan<int> tokenIds,
        WhisperEncoderOutput encoderOutput,
        Span<float> outLastLogits)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(encoderOutput);
        if (tokenIds.IsEmpty)
            throw new ArgumentException("Token prefix cannot be empty.", nameof(tokenIds));
        if (tokenIds.Length > Config.MaxTargetPositions)
            throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Prefix length {tokenIds.Length} exceeds MaxTargetPositions ({Config.MaxTargetPositions}).");

        int seqLen = tokenIds.Length;
        int d = Config.DModel;
        int decFfn = Config.DecoderFfnDim;
        int heads = Config.DecoderAttentionHeads;
        int headDim = Config.DecoderHeadDim;
        float eps = Config.LayerNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);
        int encLen = encoderOutput.EncLen;

        using var xBuf = AudioScratchPool.Rent(seqLen * d);
        using var normBuf = AudioScratchPool.Rent(seqLen * d);
        using var qBuf = AudioScratchPool.Rent(seqLen * d);
        using var kBuf = AudioScratchPool.Rent(seqLen * d);
        using var vBuf = AudioScratchPool.Rent(seqLen * d);
        using var ctxBuf = AudioScratchPool.Rent(seqLen * d);
        using var outBuf = AudioScratchPool.Rent(seqLen * d);
        using var ffnBuf = AudioScratchPool.Rent(seqLen * decFfn);

        Span<float> x = xBuf.Span;
        for (int pos = 0; pos < seqLen; pos++)
        {
            Span<float> row = x.Slice(pos * d, d);
            ExtractTokenEmbedding(tokenIds[pos], row);
            SimdAudioMath.AddInPlace(row, _decPosEmb.AsSpan(pos * d, d));
        }

        for (int l = 0; l < _decLayers.Length; l++)
        {
            var blk = _decLayers[l];

            KittenTensorOps.LayerNorm(x, blk.SelfLnW, blk.SelfLnB, normBuf.Span, seqLen, d, eps);
            blk.SelfQ.Forward(normBuf.ReadOnlySpan, qBuf.Span, seqLen);
            blk.SelfK.Forward(normBuf.ReadOnlySpan, kBuf.Span, seqLen);
            blk.SelfV.Forward(normBuf.ReadOnlySpan, vBuf.Span, seqLen);

            MultiHeadAttentionBatch(
                qBuf.ReadOnlySpan, kBuf.ReadOnlySpan, vBuf.ReadOnlySpan, ctxBuf.Span,
                qLen: seqLen, kvLen: seqLen, dModel: d, numHeads: heads, scale: scale, causal: true);

            blk.SelfOut.Forward(ctxBuf.ReadOnlySpan, outBuf.Span, seqLen);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);

            KittenTensorOps.LayerNorm(x, blk.CrossLnW, blk.CrossLnB, normBuf.Span, seqLen, d, eps);
            blk.CrossQ.Forward(normBuf.ReadOnlySpan, qBuf.Span, seqLen);

            MultiHeadAttentionBatch(
                qBuf.ReadOnlySpan, encoderOutput.CrossK[l], encoderOutput.CrossV[l], ctxBuf.Span,
                qLen: seqLen, kvLen: encLen, dModel: d, numHeads: heads, scale: scale, causal: false);

            blk.CrossOut.Forward(ctxBuf.ReadOnlySpan, outBuf.Span, seqLen);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);

            KittenTensorOps.LayerNorm(x, blk.MlpLnW, blk.MlpLnB, normBuf.Span, seqLen, d, eps);
            blk.Fc1.Forward(normBuf.ReadOnlySpan, ffnBuf.Span, seqLen);
            SimdAudioMath.GeluInPlace(ffnBuf.Span);
            blk.Fc2.Forward(ffnBuf.ReadOnlySpan, outBuf.Span, seqLen);
            SimdAudioMath.AddInPlace(x, outBuf.ReadOnlySpan);
        }

        Span<float> lastHidden = x.Slice((seqLen - 1) * d, d);
        KittenTensorOps.LayerNorm(lastHidden, _decLnW, _decLnB, lastHidden, 1, d, eps);
        _lmHead.Forward(lastHidden, outLastLogits, 1);
    }

    /// <summary>
    /// Decodes a single encoded audio window using greedy or beam search with repetition guarding
    /// and optional AlignAtt cross-attention frame tracking.
    /// </summary>
    public WhisperDecodeTrace DecodeWindow(
        WhisperEncoderOutput encoderOutput,
        WhisperDecodeOptions? options = null,
        double timeOffsetSeconds = 0.0,
        double? windowDurationSeconds = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(encoderOutput);

        var opts = options ?? new WhisperDecodeOptions();
        int[] prompt = Tokenizer.BuildInitialPromptTokens(opts.Language, opts.Translate, opts.IncludeTimestamps);
        int maxSteps = Math.Min(Math.Max(1, opts.MaxNewTokens), Math.Max(1, Config.MaxTargetPositions - prompt.Length));

        return opts.BeamSize > 1
            ? DecodeBeamSearch(encoderOutput, prompt, maxSteps, opts, timeOffsetSeconds, windowDurationSeconds)
            : DecodeGreedy(encoderOutput, prompt, maxSteps, opts, timeOffsetSeconds, windowDurationSeconds);
    }

    /// <summary>
    /// Transcribes mono PCM audio of arbitrary duration (chunking into 30 s windows automatically)
    /// and returns a structured <see cref="TranscriptionResult"/>.
    /// </summary>
    public TranscriptionResult Transcribe(
        ReadOnlySpan<float> audio,
        int sampleRate = 16000,
        WhisperDecodeOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);

        var opts = options ?? new WhisperDecodeOptions();
        if (audio.IsEmpty)
            return new TranscriptionResult(string.Empty, opts.Language, 0.0, Array.Empty<TranscriptionSegment>());

        float[]? resampled = sampleRate != Config.SampleRate
            ? AudioResampler.Resample(audio, sampleRate, Config.SampleRate)
            : null;
        ReadOnlySpan<float> pcm16k = resampled != null ? resampled : audio;
        double totalDurationSec = (double)pcm16k.Length / Config.SampleRate;

        int chunkSamples = Math.Min(Config.ChunkSeconds * Config.SampleRate, Config.MaxSourcePositions * 2 * Config.HopLength);
        if (chunkSamples <= 0) chunkSamples = Config.SampleRate;

        var allSegments = new List<TranscriptionSegment>();
        var textParts = new List<string>();
        int nextSegId = 0;

        for (int offset = 0; offset < pcm16k.Length; offset += chunkSamples)
        {
            int len = Math.Min(chunkSamples, pcm16k.Length - offset);
            double timeOffset = (double)offset / Config.SampleRate;
            double winDur = (double)len / Config.SampleRate;

            var (mel, melFrames) = ExtractMel(pcm16k.Slice(offset, len), Config.SampleRate, opts.PadToWindowLength);
            WhisperEncoderOutput enc = Encode(mel, melFrames);
            WhisperDecodeTrace trace = DecodeWindow(enc, opts, timeOffset, winDur);

            if (!string.IsNullOrWhiteSpace(trace.Result.Text))
                textParts.Add(trace.Result.Text);

            if (trace.Result.Segments != null)
            {
                foreach (var seg in trace.Result.Segments)
                {
                    allSegments.Add(seg with { Id = nextSegId++ });
                }
            }
        }

        string fullText = string.Join(' ', textParts).Trim();
        return new TranscriptionResult(fullText, opts.Language, totalDurationSec, allSegments);
    }

    private WhisperDecodeTrace DecodeGreedy(
        WhisperEncoderOutput enc,
        int[] prompt,
        int maxSteps,
        WhisperDecodeOptions opts,
        double timeOffsetSeconds,
        double? windowDurationSeconds)
    {
        var cache = CreateKvCache();
        int vocab = Config.VocabSize;
        using var logitsBuf = AudioScratchPool.Rent(vocab);
        using var attnBuf = AudioScratchPool.Rent(opts.CaptureCrossAttention ? enc.EncLen : 0);
        Span<float> logits = logitsBuf.Span;
        Span<float> attnSpan = opts.CaptureCrossAttention ? attnBuf.Span : Span<float>.Empty;

        // Prefill prompt tokens into KV cache; capture cross-attention on the final prompt token
        // because that attention distribution aligns the first generated token to audio frames (AlignAtt).
        float noSpeechProb = 0.0f;
        float pendingAttnFrame = 0.0f;
        for (int i = 0; i < prompt.Length; i++)
        {
            Span<float> stepAttn = (opts.CaptureCrossAttention && i == prompt.Length - 1) ? attnSpan : Span<float>.Empty;
            DecodeStepCached(prompt[i], enc, cache, logits, stepAttn, opts.AlignAttLayer);
            if (i == 0 && (uint)Config.NoSpeechTokenId < (uint)vocab)
                noSpeechProb = ComputeSingleTokenProbability(logits, Config.NoSpeechTokenId);
            if (!stepAttn.IsEmpty)
                pendingAttnFrame = ComputeAttendedFrame(stepAttn);
        }

        var generated = new List<int>(Math.Min(maxSteps, 64));
        var attnFrames = new List<float>(Math.Min(maxSteps, 64));

        for (int step = 0; step < maxSteps; step++)
        {
            int nextToken = PickBestTokenWithRepetitionGuard(logits, generated, opts);
            if (nextToken == Config.EotTokenId)
                break;

            generated.Add(nextToken);
            if (opts.CaptureCrossAttention)
                attnFrames.Add(pendingAttnFrame);

            if (cache.Length >= cache.MaxLength || HasRunawayRepetition(generated, opts.RepetitionNgramSize, opts.MaxRepetitionCount))
                break;

            DecodeStepCached(nextToken, enc, cache, logits, attnSpan, opts.AlignAttLayer);
            if (opts.CaptureCrossAttention)
                pendingAttnFrame = ComputeAttendedFrame(attnSpan);
        }

        int[] genArr = generated.ToArray();
        var (text, segments) = Tokenizer.ParseSegments(genArr, timeOffsetSeconds, windowDurationSeconds);
        var result = new TranscriptionResult(text, opts.Language, windowDurationSeconds, segments);
        return new WhisperDecodeTrace(genArr, attnFrames.ToArray(), noSpeechProb, enc.EncLen, result);
    }

    private sealed class BeamState
    {
        public required List<int> Tokens;
        public required List<float> AttnFrames;
        public required WhisperDecoderKvCache Cache;
        public required float[] LastLogits;
        public float PendingAttnFrame;
        public double SumLogProb;
        public bool Finished;
    }

    private WhisperDecodeTrace DecodeBeamSearch(
        WhisperEncoderOutput enc,
        int[] prompt,
        int maxSteps,
        WhisperDecodeOptions opts,
        double timeOffsetSeconds,
        double? windowDurationSeconds)
    {
        int beamSize = Math.Clamp(opts.BeamSize, 2, 16);
        int vocab = Config.VocabSize;

        using var logProbsBuf = AudioScratchPool.Rent(vocab);
        using var attnBuf = AudioScratchPool.Rent(opts.CaptureCrossAttention ? enc.EncLen : 0);
        Span<float> attnSpan = opts.CaptureCrossAttention ? attnBuf.Span : Span<float>.Empty;

        var rootCache = CreateKvCache();
        float[] rootLogits = new float[vocab];
        float noSpeechProb = 0.0f;
        float rootAttnFrame = 0.0f;
        for (int i = 0; i < prompt.Length; i++)
        {
            Span<float> stepAttn = (opts.CaptureCrossAttention && i == prompt.Length - 1) ? attnSpan : Span<float>.Empty;
            DecodeStepCached(prompt[i], enc, rootCache, rootLogits, stepAttn, opts.AlignAttLayer);
            if (i == 0 && (uint)Config.NoSpeechTokenId < (uint)vocab)
                noSpeechProb = ComputeSingleTokenProbability(rootLogits, Config.NoSpeechTokenId);
            if (!stepAttn.IsEmpty)
                rootAttnFrame = ComputeAttendedFrame(stepAttn);
        }

        var beams = new List<BeamState>(beamSize)
        {
            new()
            {
                Tokens = new List<int>(32),
                AttnFrames = new List<float>(32),
                Cache = rootCache,
                LastLogits = rootLogits,
                PendingAttnFrame = rootAttnFrame,
                SumLogProb = 0.0,
                Finished = false
            }
        };

        int kBest = Math.Min(beamSize, vocab);
        Span<int> topIds = stackalloc int[kBest];
        Span<float> topVals = stackalloc float[kBest];

        for (int step = 0; step < maxSteps; step++)
        {
            bool anyActive = false;
            var candidates = new List<(BeamState Parent, int Token, double NewScore, double NormScore)>(beamSize * beamSize);

            foreach (var beam in beams)
            {
                if (beam.Finished || beam.Cache.Length >= beam.Cache.MaxLength)
                {
                    double norm = beam.SumLogProb / Math.Pow(Math.Max(1, beam.Tokens.Count), opts.LengthPenalty);
                    candidates.Add((beam, -1, beam.SumLogProb, norm));
                    continue;
                }

                anyActive = true;
                ComputeLogSoftmax(beam.LastLogits, logProbsBuf.Span);
                SuppressRepeatedNextToken(logProbsBuf.Span, beam.Tokens, opts);

                // Extract top-beamSize token candidates for this beam
                SelectTopK(logProbsBuf.ReadOnlySpan, topIds, topVals);

                for (int k = 0; k < kBest; k++)
                {
                    int tok = topIds[k];
                    if (tok < 0) continue;
                    double sumLp = beam.SumLogProb + topVals[k];
                    int nextLen = tok == Config.EotTokenId ? Math.Max(1, beam.Tokens.Count) : beam.Tokens.Count + 1;
                    double norm = sumLp / Math.Pow(nextLen, opts.LengthPenalty);
                    candidates.Add((beam, tok, sumLp, norm));
                }
            }

            if (!anyActive || candidates.Count == 0) break;

            candidates.Sort((a, b) => b.NormScore.CompareTo(a.NormScore));
            int keep = Math.Min(beamSize, candidates.Count);
            var nextBeams = new List<BeamState>(keep);

            for (int i = 0; i < keep; i++)
            {
                var cand = candidates[i];
                if (cand.Token < 0)
                {
                    nextBeams.Add(cand.Parent);
                    continue;
                }

                var newTokens = new List<int>(cand.Parent.Tokens);
                var newAttn = new List<float>(cand.Parent.AttnFrames);

                if (cand.Token == Config.EotTokenId)
                {
                    nextBeams.Add(new BeamState
                    {
                        Tokens = newTokens,
                        AttnFrames = newAttn,
                        Cache = cand.Parent.Cache,
                        LastLogits = cand.Parent.LastLogits,
                        PendingAttnFrame = cand.Parent.PendingAttnFrame,
                        SumLogProb = cand.NewScore,
                        Finished = true
                    });
                    continue;
                }

                newTokens.Add(cand.Token);
                if (opts.CaptureCrossAttention)
                    newAttn.Add(cand.Parent.PendingAttnFrame);

                var clonedCache = cand.Parent.Cache.Clone();
                float[] nextLogits = new float[vocab];
                bool finished = clonedCache.Length >= clonedCache.MaxLength
                    || HasRunawayRepetition(newTokens, opts.RepetitionNgramSize, opts.MaxRepetitionCount);
                float nextPendingAttn = cand.Parent.PendingAttnFrame;

                if (!finished)
                {
                    DecodeStepCached(cand.Token, enc, clonedCache, nextLogits, attnSpan, opts.AlignAttLayer);
                    if (opts.CaptureCrossAttention)
                        nextPendingAttn = ComputeAttendedFrame(attnSpan);
                }

                nextBeams.Add(new BeamState
                {
                    Tokens = newTokens,
                    AttnFrames = newAttn,
                    Cache = clonedCache,
                    LastLogits = nextLogits,
                    PendingAttnFrame = nextPendingAttn,
                    SumLogProb = cand.NewScore,
                    Finished = finished
                });
            }

            beams = nextBeams;
            if (beams.TrueForAll(b => b.Finished)) break;
        }

        BeamState best = beams[0];
        double bestScore = double.NegativeInfinity;
        foreach (var b in beams)
        {
            double s = b.SumLogProb / Math.Pow(Math.Max(1, b.Tokens.Count), opts.LengthPenalty);
            if (s > bestScore)
            {
                bestScore = s;
                best = b;
            }
        }

        int[] genArr = best.Tokens.ToArray();
        var (text, segments) = Tokenizer.ParseSegments(genArr, timeOffsetSeconds, windowDurationSeconds);
        var result = new TranscriptionResult(text, opts.Language, windowDurationSeconds, segments);
        return new WhisperDecodeTrace(genArr, best.AttnFrames.ToArray(), noSpeechProb, enc.EncLen, result);
    }

    private void ExtractTokenEmbedding(int tokenId, Span<float> dst)
    {
        int clampedId = Math.Clamp(tokenId, 0, Config.VocabSize - 1);
        int d = Config.DModel;
        if (_tokEmbDense != null)
        {
            _tokEmbDense.AsSpan(clampedId * d, d).CopyTo(dst);
            return;
        }

        fixed (float* pDst = dst)
        {
            QuantKernels.ExtractEmbedding(_tokEmbType, _tokEmbPtr, clampedId, pDst, d);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SingleQueryMultiHeadAttention(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> output,
        int kvLen,
        int dModel,
        int numHeads,
        float scale,
        Span<float> outMeanWeights)
    {
        int headDim = dModel / numHeads;
        bool recordMean = !outMeanWeights.IsEmpty;
        if (recordMean) outMeanWeights.Clear();

        using var scoresBuf = AudioScratchPool.Rent(kvLen);
        Span<float> scores = scoresBuf.Span;

        fixed (float* pQ = q, pK = k, pV = v, pOut = output, pScores = scores)
        {
            for (int h = 0; h < numHeads; h++)
            {
                int hOff = h * headDim;
                float* qHead = pQ + hOff;

                for (int ki = 0; ki < kvLen; ki++)
                {
                    float* kHead = pK + (nint)ki * dModel + hOff;
                    pScores[ki] = KittenTensorOps.DotPtr(qHead, kHead, headDim) * scale;
                }

                SimdAudioMath.SoftmaxInPlace(scores);

                if (recordMean)
                {
                    int lim = Math.Min(kvLen, outMeanWeights.Length);
                    for (int ki = 0; ki < lim; ki++)
                        outMeanWeights[ki] += pScores[ki];
                }

                float* outHead = pOut + hOff;
                new Span<float>(outHead, headDim).Clear();

                for (int ki = 0; ki < kvLen; ki++)
                {
                    float w = pScores[ki];
                    if (w == 0.0f) continue;
                    AccumulateScaledRow(pV + (nint)ki * dModel + hOff, outHead, w, headDim);
                }
            }
        }

        if (recordMean && numHeads > 0)
        {
            float invH = 1.0f / numHeads;
            for (int ki = 0; ki < outMeanWeights.Length; ki++)
                outMeanWeights[ki] *= invH;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiHeadAttentionBatch(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> output,
        int qLen,
        int kvLen,
        int dModel,
        int numHeads,
        float scale,
        bool causal)
    {
        int headDim = dModel / numHeads;
        fixed (float* pQ = q, pK = k, pV = v, pOut = output)
        {
            float* qPtr = pQ, kPtr = pK, vPtr = pV, outPtr = pOut;
            if (numHeads >= 2 && qLen >= 8)
            {
                Parallel.For(0, numHeads, h =>
                {
                    RunAttentionHeadBatch(qPtr, kPtr, vPtr, outPtr, h, qLen, kvLen, dModel, headDim, scale, causal);
                });
            }
            else
            {
                for (int h = 0; h < numHeads; h++)
                {
                    RunAttentionHeadBatch(qPtr, kPtr, vPtr, outPtr, h, qLen, kvLen, dModel, headDim, scale, causal);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunAttentionHeadBatch(
        float* qPtr, float* kPtr, float* vPtr, float* outPtr,
        int head, int qLen, int kvLen, int dModel, int headDim, float scale, bool causal)
    {
        int hOff = head * headDim;
        using var scoresBuf = AudioScratchPool.Rent(kvLen);
        Span<float> scores = scoresBuf.Span;

        for (int qi = 0; qi < qLen; qi++)
        {
            int activeKv = causal ? Math.Min(kvLen, qi + 1) : kvLen;
            Span<float> activeScores = scores.Slice(0, activeKv);
            float* qHead = qPtr + (nint)qi * dModel + hOff;

            for (int ki = 0; ki < activeKv; ki++)
            {
                float* kHead = kPtr + (nint)ki * dModel + hOff;
                activeScores[ki] = KittenTensorOps.DotPtr(qHead, kHead, headDim) * scale;
            }

            SimdAudioMath.SoftmaxInPlace(activeScores);

            float* outHead = outPtr + (nint)qi * dModel + hOff;
            new Span<float>(outHead, headDim).Clear();

            for (int ki = 0; ki < activeKv; ki++)
            {
                float w = activeScores[ki];
                if (w == 0.0f) continue;
                AccumulateScaledRow(vPtr + (nint)ki * dModel + hOff, outHead, w, headDim);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateScaledRow(float* src, float* dst, float weight, int length)
    {
        int d = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vW = Vector512.Create(weight);
            for (; d <= length - 16; d += 16)
                Vector512.FusedMultiplyAdd(Vector512.Load(src + d), vW, Vector512.Load(dst + d)).Store(dst + d);
        }
        if (Vector256.IsHardwareAccelerated && d <= length - 8)
        {
            var vW = Vector256.Create(weight);
            for (; d <= length - 8; d += 8)
                Vector256.FusedMultiplyAdd(Vector256.Load(src + d), vW, Vector256.Load(dst + d)).Store(dst + d);
        }
        for (; d < length; d++)
            dst[d] += weight * src[d];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddBiasRow(float* row, float* bias, int length)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            for (; i <= length - 16; i += 16)
                (Vector512.Load(row + i) + Vector512.Load(bias + i)).Store(row + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            for (; i <= length - 8; i += 8)
                (Vector256.Load(row + i) + Vector256.Load(bias + i)).Store(row + i);
        }
        for (; i < length; i++)
            row[i] += bias[i];
    }

    private int PickBestTokenWithRepetitionGuard(Span<float> logits, List<int> history, WhisperDecodeOptions opts)
    {
        SuppressRepeatedNextToken(logits, history, opts);
        int bestId = Config.EotTokenId;
        float bestVal = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                bestId = i;
            }
        }
        return bestId;
    }

    private void SuppressRepeatedNextToken(Span<float> scores, List<int> history, WhisperDecodeOptions opts)
    {
        if (history.Count == 0 || opts.RepetitionNgramSize <= 0 || opts.MaxRepetitionCount <= 1)
            return;

        int repeats = opts.MaxRepetitionCount;
        int maxN = Math.Min(opts.RepetitionNgramSize, history.Count);
        for (int n = 1; n <= maxN; n++)
        {
            int neededHistory = repeats * n - 1;
            if (history.Count < neededHistory) continue;

            // Candidate token that would complete the `repeats`-th consecutive n-gram copy
            int candidate = history[history.Count - n];
            if (candidate == Config.EotTokenId || (uint)candidate >= (uint)scores.Length) continue;

            int patternStart = history.Count - (2 * n - 1);
            bool matches = true;

            // Verify trailing (n - 1) tokens match pattern[0 .. n - 2]
            int tailStart = history.Count - (n - 1);
            for (int j = 0; j < n - 1; j++)
            {
                if (history[tailStart + j] != history[patternStart + j])
                {
                    matches = false;
                    break;
                }
            }

            // Verify all preceding (repeats - 2) full n-grams match pattern[0 .. n - 1]
            for (int r = 1; r < repeats - 1 && matches; r++)
            {
                int prevStart = patternStart - r * n;
                for (int j = 0; j < n; j++)
                {
                    if (history[prevStart + j] != history[patternStart + j])
                    {
                        matches = false;
                        break;
                    }
                }
            }

            if (matches)
                scores[candidate] = float.NegativeInfinity;
        }
    }

    internal static bool HasRunawayRepetition(List<int> history, int maxNgram, int maxRepeats)
    {
        if (maxNgram <= 0 || maxRepeats <= 1) return false;
        for (int n = 1; n <= maxNgram; n++)
        {
            int span = n * maxRepeats;
            if (history.Count < span) continue;
            bool match = true;
            int tailStart = history.Count - n;
            for (int r = 1; r < maxRepeats && match; r++)
            {
                int prevStart = history.Count - (r + 1) * n;
                for (int j = 0; j < n; j++)
                {
                    if (history[tailStart + j] != history[prevStart + j])
                    {
                        match = false;
                        break;
                    }
                }
            }
            if (match) return true;
        }
        return false;
    }

    private static float ComputeAttendedFrame(ReadOnlySpan<float> meanCrossAttn)
    {
        if (meanCrossAttn.IsEmpty) return 0f;
        // AlignAtt (Papi et al., Interspeech 2023): argmax attended audio frame over head-averaged cross-attention
        int bestFrame = 0;
        float bestWeight = meanCrossAttn[0];
        for (int f = 1; f < meanCrossAttn.Length; f++)
        {
            if (meanCrossAttn[f] > bestWeight)
            {
                bestWeight = meanCrossAttn[f];
                bestFrame = f;
            }
        }
        return bestFrame;
    }

    private static float ComputeSingleTokenProbability(ReadOnlySpan<float> logits, int tokenId)
    {
        float max = KittenTensorOps.Max(logits);
        double sumExp = 0.0;
        for (int i = 0; i < logits.Length; i++)
            sumExp += Math.Exp(logits[i] - max);
        return (float)(Math.Exp(logits[tokenId] - max) / Math.Max(sumExp, 1e-12));
    }

    private static void ComputeLogSoftmax(ReadOnlySpan<float> logits, Span<float> logProbs)
    {
        float max = KittenTensorOps.Max(logits);
        double sumExp = 0.0;
        for (int i = 0; i < logits.Length; i++)
            sumExp += Math.Exp(logits[i] - max);
        float logZ = max + (float)Math.Log(Math.Max(sumExp, 1e-12));
        for (int i = 0; i < logits.Length; i++)
            logProbs[i] = logits[i] - logZ;
    }

    private static void SelectTopK(ReadOnlySpan<float> values, Span<int> outIds, Span<float> outVals)
    {
        int k = outIds.Length;
        for (int i = 0; i < k; i++)
        {
            outIds[i] = -1;
            outVals[i] = float.NegativeInfinity;
        }

        for (int i = 0; i < values.Length; i++)
        {
            float v = values[i];
            if (v <= outVals[k - 1]) continue;

            int pos = k - 1;
            while (pos > 0 && v > outVals[pos - 1])
            {
                outVals[pos] = outVals[pos - 1];
                outIds[pos] = outIds[pos - 1];
                pos--;
            }
            outVals[pos] = v;
            outIds[pos] = i;
        }
    }

    // ── Weight Loading Helpers (SafeTensors F32/F16/BF16 & GGUF Q4_K/Q5_K/Q6_K/Q8_0/F16/F32) ──

    private static float[] LoadStRequired(SafetensorsFile sf, params string[] names)
    {
        foreach (string n in names)
        {
            if (sf.ContainsTensor(n))
                return KittenSafetensorsLoader.LoadFloatArray(sf, n, allowHalfPrecision: true);
        }
        throw new KeyNotFoundException($"Required Whisper SafeTensors tensor not found (checked: {string.Join(", ", names)}).");
    }

    private static float[] LoadStOptional(SafetensorsFile sf, int expectedLen, params string[] names)
    {
        foreach (string n in names)
        {
            if (sf.ContainsTensor(n))
                return KittenSafetensorsLoader.LoadFloatArray(sf, n, expectedElementCount: expectedLen, allowHalfPrecision: true);
        }
        return new float[expectedLen];
    }

    private static LinearWeight LoadStLinear(SafetensorsFile sf, int inFeat, int outFeat, params string[] prefixes)
    {
        foreach (string p in prefixes)
        {
            string wName = $"{p}.weight";
            if (sf.ContainsTensor(wName))
            {
                float[] w = KittenSafetensorsLoader.LoadFloatArray(sf, wName, expectedElementCount: outFeat * inFeat, allowHalfPrecision: true);
                string bName = $"{p}.bias";
                float[]? b = sf.ContainsTensor(bName)
                    ? KittenSafetensorsLoader.LoadFloatArray(sf, bName, expectedElementCount: outFeat, allowHalfPrecision: true)
                    : null;
                return new LinearWeight { DenseWeight = w, Bias = b, InFeatures = inFeat, OutFeatures = outFeat };
            }
        }
        throw new KeyNotFoundException($"Required Whisper linear weight not found (checked: {string.Join(", ", prefixes)}).");
    }

    private static GgufTensorInfo RequireGgufTensor(GgufFile file, params string[] names)
    {
        foreach (string n in names)
        {
            if (file.Tensors.TryGetValue(n, out var info))
                return info;
        }
        throw new KeyNotFoundException($"Required Whisper GGUF tensor not found (checked: {string.Join(", ", names)}).");
    }

    private static LinearWeight LoadGgufLinear(GgufFile file, int inFeat, int outFeat, params string[] prefixes)
    {
        foreach (string p in prefixes)
        {
            string wName = $"{p}.weight";
            if (file.Tensors.TryGetValue(wName, out var info))
            {
                byte* ptr = file.GetTensorPointer(info);
                string bName = $"{p}.bias";
                float[]? bias = file.Tensors.ContainsKey(bName) ? LoadGgufFloatArray(file, bName) : null;
                return new LinearWeight
                {
                    QuantType = info.Type,
                    QuantPtr = ptr,
                    Bias = bias,
                    InFeatures = inFeat,
                    OutFeatures = outFeat
                };
            }
        }
        throw new KeyNotFoundException($"Required Whisper GGUF linear weight not found (checked: {string.Join(", ", prefixes)}).");
    }

    private static float[] LoadGgufFloatArray(GgufFile file, params string[] names)
    {
        var info = RequireGgufTensor(file, names);
        ulong totalElems = 1;
        foreach (ulong dim in info.Dimensions) totalElems = checked(totalElems * dim);
        int count = checked((int)totalElems);
        float[] dst = new float[count];
        byte* src = file.GetTensorPointer(info);

        if (info.Type == GgufType.F32)
        {
            fixed (float* pDst = dst)
                Buffer.MemoryCopy(src, pDst, (long)count * sizeof(float), (long)count * sizeof(float));
            return dst;
        }

        if (info.Type == GgufType.F16)
        {
            fixed (float* pDst = dst)
                QuantKernels.DequantizeF16((Half*)src, pDst, count);
            return dst;
        }

        if (info.Type == GgufType.BF16)
        {
            fixed (float* pDst = dst)
                QuantKernels.DequantizeBF16((ushort*)src, pDst, count);
            return dst;
        }

        // Quantized row-wise extraction for small 1D/conv/pos tensors stored quantized in GGUF
        int rowLen = checked((int)info.Dimensions[0]);
        int rows = count / Math.Max(1, rowLen);
        fixed (float* pDst = dst)
        {
            for (int r = 0; r < rows; r++)
                QuantKernels.ExtractEmbedding(info.Type, src, r, pDst + (nint)r * rowLen, rowLen);
        }
        return dst;
    }

    private static float[] LoadGgufOptionalFloatArray(GgufFile file, int expectedLen, params string[] names)
    {
        foreach (string n in names)
        {
            if (file.Tensors.ContainsKey(n))
                return LoadGgufFloatArray(file, n);
        }
        return new float[expectedLen];
    }

    private static bool HasGgufMagic(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> magic = stackalloc byte[4];
        return fs.Read(magic) == 4 && magic[0] == (byte)'G' && magic[1] == (byte)'G' && magic[2] == (byte)'U' && magic[3] == (byte)'F';
    }

    private static WhisperConfig? TryLoadSidecarConfig(string modelPath)
    {
        string? dir = Path.GetDirectoryName(modelPath);
        if (string.IsNullOrEmpty(dir)) return null;
        string cfgPath = Path.Combine(dir, "config.json");
        if (!File.Exists(cfgPath)) return null;
        try { return WhisperConfig.Load(cfgPath); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or InvalidDataException)
        {
            WhisperConfig.LogLoadWarning($"Skipped Whisper sidecar config '{cfgPath}': {ex.Message}", ex);
            return null;
        }
    }

    private static WhisperTokenizer? TryLoadSidecarTokenizer(string modelPath, string? explicitTokenizerPath, WhisperConfig cfg)
    {
        if (!string.IsNullOrWhiteSpace(explicitTokenizerPath) && File.Exists(explicitTokenizerPath))
            return WhisperTokenizer.FromJsonFile(explicitTokenizerPath, cfg);

        string? dir = Path.GetDirectoryName(modelPath);
        if (string.IsNullOrEmpty(dir)) return null;

        string tokJson = Path.Combine(dir, "tokenizer.json");
        if (File.Exists(tokJson)) return WhisperTokenizer.FromJsonFile(tokJson, cfg);

        string vocabJson = Path.Combine(dir, "vocab.json");
        if (File.Exists(vocabJson)) return WhisperTokenizer.FromJsonFile(vocabJson, cfg);

        return null;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _mel.Dispose();
            _ggufFile?.Dispose();
        }
    }
}
