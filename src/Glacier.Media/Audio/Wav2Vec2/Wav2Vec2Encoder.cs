namespace Glacier.Media.Audio.Wav2Vec2;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Quant;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Video.MuseTalk;

/// <summary>
/// Pure .NET 10 Native AOT implementation of the Wav2Vec 2.0 Base audio encoder
/// (<c>TencentGameMate/chinese-wav2vec2-base</c> / <c>facebook/wav2vec2-base-960h</c>) used by
/// EchoMimicV3, MultiTalk, and InfiniteTalk. Loads directly from PyTorch ZIP (<c>.bin</c>/<c>.pt</c>)
/// or <c>.safetensors</c> checkpoints with ZERO Python dependencies.
/// </summary>
public sealed unsafe class Wav2Vec2Encoder : IDisposable
{
    public const int SampleRate = 16000;
    public const int HiddenDim = 768;
    public const int IntermediateDim = 3072;
    public const int NumHeads = 12;
    public const int HeadDim = 64;
    public const int NumLayers = 12;
    public const int ConvDim = 512;
    public const int PosConvKernel = 128;
    public const int PosConvGroups = 16;
    private const float LayerNormEps = 1e-5f;

    private static readonly int[] ConvKernels = [10, 3, 3, 3, 3, 2, 2];
    private static readonly int[] ConvStrides = [5, 2, 2, 2, 2, 2, 2];

    private sealed class ConvLayerWeights
    {
        public float[] Weight = Array.Empty<float>(); // [outC, inC, K]
        public int OutC, InC, K, Stride;
        public float[]? GroupNormW; // Layer 0 only: [512]
        public float[]? GroupNormB; // Layer 0 only: [512]
    }

    private sealed class LinearWeights
    {
        public float[] W = Array.Empty<float>(); // [outC, inC]
        public float[] B = Array.Empty<float>(); // [outC]
        public int OutC, InC;
    }

    private sealed class NormWeights
    {
        public float[] W = Array.Empty<float>();
        public float[] B = Array.Empty<float>();
    }

    private sealed class EncoderLayerWeights
    {
        public LinearWeights Q = null!, K = null!, V = null!, Out = null!;
        public NormWeights AttnNorm = null!;
        public LinearWeights FfnIn = null!, FfnOut = null!;
        public NormWeights FinalNorm = null!;
    }

    private readonly ConvLayerWeights[] _convLayers = new ConvLayerWeights[7];
    private readonly NormWeights _featProjNorm;
    private readonly LinearWeights _featProj;
    private readonly float[] _posConvW; // [768, 48, 128]
    private readonly float[] _posConvB; // [768]
    private readonly NormWeights _encNorm;
    private readonly EncoderLayerWeights[] _layers = new EncoderLayerWeights[NumLayers];
    private bool _disposed;

    private Wav2Vec2Encoder(
        ConvLayerWeights[] convLayers,
        NormWeights featProjNorm,
        LinearWeights featProj,
        float[] posConvW,
        float[] posConvB,
        NormWeights encNorm,
        EncoderLayerWeights[] layers)
    {
        _convLayers = convLayers;
        _featProjNorm = featProjNorm;
        _featProj = featProj;
        _posConvW = posConvW;
        _posConvB = posConvB;
        _encNorm = encNorm;
        _layers = layers;
    }

    /// <summary>
    /// Opens a Wav2Vec 2.0 Base checkpoint from a <c>.safetensors</c> file, shard directory,
    /// or PyTorch ZIP archive (<c>pytorch_model.bin</c> / <c>.pt</c>).
    /// </summary>
    public static Wav2Vec2Encoder Open(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        using IMuseTalkWeightStore store =
            path.EndsWith(".bin", StringComparison.OrdinalIgnoreCase) ||
            path.EndsWith(".pt", StringComparison.OrdinalIgnoreCase) ||
            path.EndsWith(".pth", StringComparison.OrdinalIgnoreCase)
                ? new PyTorchZipWeightStore(path)
                : new SafetensorsWeightStore(path);

        return FromWeightStore(store);
    }

    internal static Wav2Vec2Encoder FromWeightStore(IMuseTalkWeightStore store)
    {
        string prefix = store.Contains("wav2vec2.feature_extractor.conv_layers.0.conv.weight")
            ? "wav2vec2."
            : string.Empty;

        var convs = new ConvLayerWeights[7];
        for (int i = 0; i < 7; i++)
        {
            string cp = $"{prefix}feature_extractor.conv_layers.{i}.";
            float[] w = store.ReadAsFloat32Array(cp + "conv.weight");
            int inC = i == 0 ? 1 : ConvDim;
            convs[i] = new ConvLayerWeights
            {
                Weight = w,
                OutC = ConvDim,
                InC = inC,
                K = ConvKernels[i],
                Stride = ConvStrides[i],
                GroupNormW = store.Contains(cp + "layer_norm.weight") ? store.ReadAsFloat32Array(cp + "layer_norm.weight") : null,
                GroupNormB = store.Contains(cp + "layer_norm.bias") ? store.ReadAsFloat32Array(cp + "layer_norm.bias") : null,
            };
        }

        var featProjNorm = new NormWeights
        {
            W = store.ReadAsFloat32Array(prefix + "feature_projection.layer_norm.weight"),
            B = store.ReadAsFloat32Array(prefix + "feature_projection.layer_norm.bias"),
        };
        var featProj = new LinearWeights
        {
            W = store.ReadAsFloat32Array(prefix + "feature_projection.projection.weight"),
            B = store.ReadAsFloat32Array(prefix + "feature_projection.projection.bias"),
            OutC = HiddenDim,
            InC = ConvDim,
        };

        string posPrefix = prefix + "encoder.pos_conv_embed.conv.";
        float[] posConvB = store.ReadAsFloat32Array(posPrefix + "bias");
        float[] posConvW = LoadWeightNormConv1d(store, posPrefix);

        var encNorm = new NormWeights
        {
            W = store.ReadAsFloat32Array(prefix + "encoder.layer_norm.weight"),
            B = store.ReadAsFloat32Array(prefix + "encoder.layer_norm.bias"),
        };

        var layers = new EncoderLayerWeights[NumLayers];
        for (int l = 0; l < NumLayers; l++)
        {
            string lp = $"{prefix}encoder.layers.{l}.";
            layers[l] = new EncoderLayerWeights
            {
                Q = ReadLinear(store, lp + "attention.q_proj", HiddenDim, HiddenDim),
                K = ReadLinear(store, lp + "attention.k_proj", HiddenDim, HiddenDim),
                V = ReadLinear(store, lp + "attention.v_proj", HiddenDim, HiddenDim),
                Out = ReadLinear(store, lp + "attention.out_proj", HiddenDim, HiddenDim),
                AttnNorm = new NormWeights
                {
                    W = store.ReadAsFloat32Array(lp + "layer_norm.weight"),
                    B = store.ReadAsFloat32Array(lp + "layer_norm.bias"),
                },
                FfnIn = ReadLinear(store, lp + "feed_forward.intermediate_dense", IntermediateDim, HiddenDim),
                FfnOut = ReadLinear(store, lp + "feed_forward.output_dense", HiddenDim, IntermediateDim),
                FinalNorm = new NormWeights
                {
                    W = store.ReadAsFloat32Array(lp + "final_layer_norm.weight"),
                    B = store.ReadAsFloat32Array(lp + "final_layer_norm.bias"),
                },
            };
        }

        return new Wav2Vec2Encoder(convs, featProjNorm, featProj, posConvW, posConvB, encNorm, layers);
    }

    private static float[] LoadWeightNormConv1d(IMuseTalkWeightStore store, string posPrefix)
    {
        if (store.Contains(posPrefix + "weight"))
            return store.ReadAsFloat32Array(posPrefix + "weight");

        string gKey = store.Contains(posPrefix + "weight_g")
            ? posPrefix + "weight_g"
            : posPrefix + "parametrizations.weight.original0";
        string vKey = store.Contains(posPrefix + "weight_v")
            ? posPrefix + "weight_v"
            : posPrefix + "parametrizations.weight.original1";

        float[] g = store.ReadAsFloat32Array(gKey); // [1, 1, K] -> length K
        float[] v = store.ReadAsFloat32Array(vKey); // [outC, inCPerGroup, K]
        int kLen = g.Length;
        int ocIc = v.Length / kLen;
        var w = new float[v.Length];

        // PyTorch weight_norm(..., dim=2) normalizes across (outC, inCPerGroup) for each kernel tap k.
        for (int k = 0; k < kLen; k++)
        {
            double sumSq = 0.0;
            for (int row = 0; row < ocIc; row++)
            {
                float val = v[row * kLen + k];
                sumSq += (double)val * val;
            }
            float scale = g[k] / MathF.Sqrt((float)sumSq + 1e-12f);
            for (int row = 0; row < ocIc; row++)
            {
                int idx = row * kLen + k;
                w[idx] = v[idx] * scale;
            }
        }
        return w;
    }

    private static LinearWeights ReadLinear(IMuseTalkWeightStore store, string prefix, int outC, int inC) => new()
    {
        W = store.ReadAsFloat32Array(prefix + ".weight"),
        B = store.ReadAsFloat32Array(prefix + ".bias"),
        OutC = outC,
        InC = inC,
    };

    /// <summary>
    /// Creates a synthetic Wav2Vec2Encoder for unit testing without external weights.
    /// </summary>
    internal static Wav2Vec2Encoder CreateSynthetic(int seed = 42, int hiddenLayers = NumLayers)
    {
        var rng = new Random(seed);
        float[] Rand(int n, float s = 0.02f)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s;
            return a;
        }
        float[] Ones(int n) { var a = new float[n]; Array.Fill(a, 1f); return a; }

        var convs = new ConvLayerWeights[7];
        for (int i = 0; i < 7; i++)
        {
            int inC = i == 0 ? 1 : ConvDim;
            convs[i] = new ConvLayerWeights
            {
                Weight = Rand(ConvDim * inC * ConvKernels[i], 0.05f),
                OutC = ConvDim,
                InC = inC,
                K = ConvKernels[i],
                Stride = ConvStrides[i],
                GroupNormW = i == 0 ? Ones(ConvDim) : null,
                GroupNormB = i == 0 ? new float[ConvDim] : null,
            };
        }

        var layers = new EncoderLayerWeights[hiddenLayers];
        for (int l = 0; l < hiddenLayers; l++)
        {
            layers[l] = new EncoderLayerWeights
            {
                Q = new LinearWeights { W = Rand(HiddenDim * HiddenDim), B = new float[HiddenDim], OutC = HiddenDim, InC = HiddenDim },
                K = new LinearWeights { W = Rand(HiddenDim * HiddenDim), B = new float[HiddenDim], OutC = HiddenDim, InC = HiddenDim },
                V = new LinearWeights { W = Rand(HiddenDim * HiddenDim), B = new float[HiddenDim], OutC = HiddenDim, InC = HiddenDim },
                Out = new LinearWeights { W = Rand(HiddenDim * HiddenDim), B = new float[HiddenDim], OutC = HiddenDim, InC = HiddenDim },
                AttnNorm = new NormWeights { W = Ones(HiddenDim), B = new float[HiddenDim] },
                FfnIn = new LinearWeights { W = Rand(IntermediateDim * HiddenDim), B = new float[IntermediateDim], OutC = IntermediateDim, InC = HiddenDim },
                FfnOut = new LinearWeights { W = Rand(HiddenDim * IntermediateDim), B = new float[HiddenDim], OutC = HiddenDim, InC = IntermediateDim },
                FinalNorm = new NormWeights { W = Ones(HiddenDim), B = new float[HiddenDim] },
            };
        }

        return new Wav2Vec2Encoder(
            convs,
            new NormWeights { W = Ones(ConvDim), B = new float[ConvDim] },
            new LinearWeights { W = Rand(HiddenDim * ConvDim), B = new float[HiddenDim], OutC = HiddenDim, InC = ConvDim },
            Rand(HiddenDim * (HiddenDim / PosConvGroups) * PosConvKernel, 0.01f),
            new float[HiddenDim],
            new NormWeights { W = Ones(HiddenDim), B = new float[HiddenDim] },
            layers);
    }

    /// <summary>
    /// Reads a PCM16/PCM32/Float32 WAV file, mixes to mono, and resamples to 16 kHz.
    /// </summary>
    public static float[] LoadWav16kMono(string wavPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(wavPath);
        byte[] bytes = File.ReadAllBytes(wavPath);
        if (bytes.Length < 44 ||
            bytes[0] != 'R' || bytes[1] != 'I' || bytes[2] != 'F' || bytes[3] != 'F' ||
            bytes[8] != 'W' || bytes[9] != 'A' || bytes[10] != 'V' || bytes[11] != 'E')
        {
            throw new InvalidDataException($"Invalid WAV header: '{wavPath}'.");
        }

        int pos = 12;
        int audioFormat = 0, channels = 0, sampleRate = 0, bitsPerSample = 0;
        int dataOffset = -1, dataLen = 0;

        while (pos + 8 <= bytes.Length)
        {
            uint chunkId = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(pos, 4));
            int chunkSize = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(pos + 4, 4));
            pos += 8;
            if (chunkSize < 0 || pos + chunkSize > bytes.Length) break;

            if (chunkId == 0x20746D66) // "fmt "
            {
                audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(pos, 2));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(pos + 2, 2));
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(pos + 4, 4));
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(pos + 14, 2));
            }
            else if (chunkId == 0x61746164) // "data"
            {
                dataOffset = pos;
                dataLen = chunkSize;
            }
            pos += chunkSize + (chunkSize & 1);
        }

        if (dataOffset < 0 || channels <= 0 || sampleRate <= 0)
            throw new InvalidDataException($"Missing fmt/data chunk in WAV: '{wavPath}'.");

        int bytesPerSample = bitsPerSample / 8;
        int frameCount = dataLen / (channels * bytesPerSample);
        var mono = new float[frameCount];
        float invCh = 1.0f / channels;

        for (int f = 0; f < frameCount; f++)
        {
            float sum = 0f;
            int baseOff = dataOffset + f * channels * bytesPerSample;
            for (int c = 0; c < channels; c++)
            {
                int off = baseOff + c * bytesPerSample;
                float s = (audioFormat, bitsPerSample) switch
                {
                    (1, 16) => BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(off, 2)) / 32768f,
                    (1, 24) => ((bytes[off] | (bytes[off + 1] << 8) | ((sbyte)bytes[off + 2] << 16))) / 8388608f,
                    (1, 32) => BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(off, 4)) / 2147483648f,
                    (3, 32) => BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(off, 4)),
                    _ => throw new NotSupportedException($"Unsupported WAV format={audioFormat}, bits={bitsPerSample}.")
                };
                sum += s;
            }
            mono[f] = sum * invCh;
        }

        if (sampleRate == SampleRate) return mono;
        return AudioResampler.Resample(mono, sampleRate, SampleRate);
    }

    /// <summary>
    /// Applies ITU-R BS.1770 K-weighted integrated loudness normalization to <paramref name="targetLufs"/>
    /// (default <c>-23.0 LUFS</c>, matching EchoMimicV3 <c>pyloudnorm</c>).
    /// </summary>
    public static float[] LoudnessNormalize(ReadOnlySpan<float> samples, int sampleRate = SampleRate, float targetLufs = -23.0f)
    {
        var outArr = samples.ToArray();
        if (outArr.Length < sampleRate / 10) return outArr;

        // K-weighting stage 1 (high shelf) + stage 2 (high pass) coefficients scaled for sample rate
        double k = Math.Tan(Math.PI * 1681.974450955533 / sampleRate);
        double vh = Math.Pow(10.0, 3.999843853973347 / 20.0);
        double vb = Math.Pow(vh, 0.4996667741545416);
        double a0s = 1.0 + k / 0.7071752369554196 + k * k;
        double b0s = (vh + vb * k / 0.7071752369554196 + k * k) / a0s;
        double b1s = 2.0 * (k * k - vh) / a0s;
        double b2s = (vh - vb * k / 0.7071752369554196 + k * k) / a0s;
        double a1s = 2.0 * (k * k - 1.0) / a0s;
        double a2s = (1.0 - k / 0.7071752369554196 + k * k) / a0s;

        double kh = Math.Tan(Math.PI * 38.13547087602444 / sampleRate);
        double a0h = 1.0 + kh / 0.5003270373238773 + kh * kh;
        double b0h = 1.0 / a0h;
        double b1h = -2.0 / a0h;
        double b2h = 1.0 / a0h;
        double a1h = 2.0 * (kh * kh - 1.0) / a0h;
        double a2h = (1.0 - kh / 0.5003270373238773 + kh * kh) / a0h;

        double s1x1 = 0, s1x2 = 0, s1y1 = 0, s1y2 = 0;
        double s2x1 = 0, s2x2 = 0, s2y1 = 0, s2y2 = 0;
        var filtered = new double[outArr.Length];
        for (int i = 0; i < outArr.Length; i++)
        {
            double x = outArr[i];
            double y1 = b0s * x + b1s * s1x1 + b2s * s1x2 - a1s * s1y1 - a2s * s1y2;
            s1x2 = s1x1; s1x1 = x; s1y2 = s1y1; s1y1 = y1;
            double y2 = b0h * y1 + b1h * s2x1 + b2h * s2x2 - a1h * s2y1 - a2h * s2y2;
            s2x2 = s2x1; s2x1 = y1; s2y2 = s2y1; s2y1 = y2;
            filtered[i] = y2 * y2;
        }

        // Gated loudness (400 ms blocks, 75% overlap)
        int blockLen = Math.Max(1, (int)(0.4 * sampleRate));
        int step = Math.Max(1, blockLen / 4);
        var blockEnergies = new List<double>();
        for (int start = 0; start + blockLen <= filtered.Length; start += step)
        {
            double sum = 0;
            for (int i = start; i < start + blockLen; i++) sum += filtered[i];
            double e = sum / blockLen;
            if (e > 0)
            {
                double lk = -0.691 + 10.0 * Math.Log10(e);
                if (lk > -70.0) blockEnergies.Add(e);
            }
        }
        if (blockEnergies.Count == 0) return outArr;

        double meanAbs = 0;
        foreach (double e in blockEnergies) meanAbs += e;
        meanAbs /= blockEnergies.Count;
        double relThresh = -0.691 + 10.0 * Math.Log10(meanAbs) - 10.0;

        double sumRel = 0;
        int cntRel = 0;
        foreach (double e in blockEnergies)
        {
            if (-0.691 + 10.0 * Math.Log10(e) > relThresh) { sumRel += e; cntRel++; }
        }
        if (cntRel == 0) return outArr;

        double lufs = -0.691 + 10.0 * Math.Log10(sumRel / cntRel);
        if (Math.Abs(lufs) > 100.0) return outArr;

        float gain = (float)Math.Pow(10.0, (targetLufs - lufs) / 20.0);
        for (int i = 0; i < outArr.Length; i++)
            outArr[i] = Math.Clamp(outArr[i] * gain, -1.0f, 1.0f);
        return outArr;
    }

    /// <summary>
    /// Encodes 16 kHz mono audio into hidden states from all transformer layers <c>1..L</c>,
    /// shaped <c>[videoLength, numLayers, 768]</c> (row-major).
    /// Note: <c>chinese-wav2vec2-base</c> uses <c>do_normalize = false</c> (no z-score norm).
    /// </summary>
    public float[] EncodeAllLayers(ReadOnlySpan<float> pcm16k, int videoLength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (videoLength < 1) throw new ArgumentOutOfRangeException(nameof(videoLength));

        // 1. 7-layer CNN feature extractor (input: [1, T_audio] -> output: [T_cnn, 512])
        float[] cur = pcm16k.ToArray(); // [inC=1, T]
        int curT = cur.Length;
        for (int i = 0; i < _convLayers.Length; i++)
        {
            var c = _convLayers[i];
            int outT = (curT - c.K) / c.Stride + 1;
            if (outT < 1)
                throw new ArgumentException($"Audio too short ({pcm16k.Length} samples) for Wav2Vec2 CNN layer {i}.");

            cur = Conv1dForward(cur, curT, c, outT);
            curT = outT;

            if (c.GroupNormW != null && c.GroupNormB != null)
                ApplyChannelLayerNorm(cur, c.OutC, curT, c.GroupNormW, c.GroupNormB);

            ApplyExactGelu(cur);
        }

        // Transpose [512, T_cnn] -> [T_cnn, 512]
        var featTc = new float[curT * ConvDim];
        for (int ch = 0; ch < ConvDim; ch++)
        {
            int srcOff = ch * curT;
            for (int t = 0; t < curT; t++)
                featTc[t * ConvDim + ch] = cur[srcOff + t];
        }

        // 2. Linear interpolate temporally to target videoLength (align_corners = true)
        float[] interp = LinearInterpolateAlignCorners(featTc, curT, videoLength, ConvDim);

        // 3. Feature projection: LayerNorm(512) -> Linear(512 -> 768)
        ApplyTokenLayerNormInPlace(interp, videoLength, ConvDim, _featProjNorm);
        var hidden = new float[videoLength * HiddenDim];
        LinearBatch(interp, hidden, videoLength, _featProj);

        // 4. Positional grouped Conv1d (k=128, pad=64, groups=16, SamePad drop last) + GELU + residual
        float[] posEmb = GroupedConv1dSamePad(hidden, videoLength, _posConvW, _posConvB);
        for (int i = 0; i < hidden.Length; i++)
            hidden[i] += ExactGelu(posEmb[i]);

        // 5. Encoder input LayerNorm (do_stable_layer_norm = false)
        ApplyTokenLayerNormInPlace(hidden, videoLength, HiddenDim, _encNorm);

        // 6. 12 Post-LN Transformer encoder layers, saving each hidden state [1..numLayers]
        int numLayers = _layers.Length;
        var allStates = new float[videoLength * numLayers * HiddenDim];
        var q = new float[videoLength * HiddenDim];
        var k = new float[videoLength * HiddenDim];
        var v = new float[videoLength * HiddenDim];
        var attnOut = new float[videoLength * HiddenDim];
        var projOut = new float[videoLength * HiddenDim];
        var ffnMid = new float[videoLength * IntermediateDim];

        for (int l = 0; l < numLayers; l++)
        {
            var layer = _layers[l];
            LinearBatch(hidden, q, videoLength, layer.Q);
            LinearBatch(hidden, k, videoLength, layer.K);
            LinearBatch(hidden, v, videoLength, layer.V);

            MultiHeadSelfAttention(q, k, v, attnOut, videoLength);
            LinearBatch(attnOut, projOut, videoLength, layer.Out);

            for (int i = 0; i < hidden.Length; i++) hidden[i] += projOut[i];
            ApplyTokenLayerNormInPlace(hidden, videoLength, HiddenDim, layer.AttnNorm);

            LinearBatch(hidden, ffnMid, videoLength, layer.FfnIn);
            ApplyExactGelu(ffnMid);
            LinearBatch(ffnMid, projOut, videoLength, layer.FfnOut);

            for (int i = 0; i < hidden.Length; i++) hidden[i] += projOut[i];
            ApplyTokenLayerNormInPlace(hidden, videoLength, HiddenDim, layer.FinalNorm);

            // Store at [videoLength, numLayers, HiddenDim]
            for (int t = 0; t < videoLength; t++)
            {
                Array.Copy(
                    hidden, t * HiddenDim,
                    allStates, (t * numLayers + l) * HiddenDim,
                    HiddenDim);
            }
        }

        return allStates;
    }

    /// <summary>
    /// Builds edge-clamped temporal audio windows shaped <c>[videoLength, 2*radius+1, numLayers, 768]</c>
    /// matching EchoMimicV3 (<c>radius = 2</c> -> window size <c>5</c>).
    /// </summary>
    public static float[] BuildAudioWindows(
        float[] allLayerStates,
        int videoLength,
        int numLayers = NumLayers,
        int windowRadius = 2)
    {
        int windowSize = 2 * windowRadius + 1;
        int frameStride = numLayers * HiddenDim;
        var windows = new float[checked(videoLength * windowSize * frameStride)];
        for (int f = 0; f < videoLength; f++)
        {
            for (int w = 0; w < windowSize; w++)
            {
                int srcFrame = Math.Clamp(f + (w - windowRadius), 0, videoLength - 1);
                Array.Copy(
                    allLayerStates, srcFrame * frameStride,
                    windows, (f * windowSize + w) * frameStride,
                    frameStride);
            }
        }
        return windows;
    }

    private static float[] Conv1dForward(float[] input, int inT, ConvLayerWeights c, int outT)
    {
        int outC = c.OutC, inC = c.InC, k = c.K, stride = c.Stride;
        int kCols = inC * k;
        // im2col: [outT, inC * k]
        var col = new float[outT * kCols];
        Parallel.For(0, outT, t =>
        {
            int t0 = t * stride;
            int rowBase = t * kCols;
            int idx = 0;
            for (int ic = 0; ic < inC; ic++)
            {
                int inOff = ic * inT + t0;
                for (int ki = 0; ki < k; ki++)
                    col[rowBase + idx++] = input[inOff + ki];
            }
        });

        var yNT = new float[outT * outC];
        fixed (float* pCol = col) fixed (float* pW = c.Weight) fixed (float* pY = yNT)
            QuantKernels.SgemmNT(pCol, pW, pY, outT, outC, kCols);

        // Transpose [outT, outC] -> [outC, outT]
        var y = new float[outC * outT];
        Parallel.For(0, outC, oc =>
        {
            int dstOff = oc * outT;
            for (int t = 0; t < outT; t++)
                y[dstOff + t] = yNT[t * outC + oc];
        });
        return y;
    }

    private static float[] GroupedConv1dSamePad(float[] inputTc, int seqLen, float[] weight, float[] bias)
    {
        const int pad = PosConvKernel / 2; // 64
        const int inPerGroup = HiddenDim / PosConvGroups; // 48
        const int outPerGroup = HiddenDim / PosConvGroups; // 48
        var output = new float[seqLen * HiddenDim];

        Parallel.For(0, PosConvGroups, g =>
        {
            int c0 = g * inPerGroup;
            int wGroupBase = g * outPerGroup * inPerGroup * PosConvKernel;
            for (int t = 0; t < seqLen; t++)
            {
                // SamePadLayer drops the last sample of pad=64 output, keeping indices [0..seqLen-1].
                int tStart = t - pad;
                for (int lo = 0; lo < outPerGroup; lo++)
                {
                    int oc = c0 + lo;
                    float sum = bias[oc];
                    int wRowBase = wGroupBase + lo * inPerGroup * PosConvKernel;
                    for (int li = 0; li < inPerGroup; li++)
                    {
                        int ic = c0 + li;
                        int wTapBase = wRowBase + li * PosConvKernel;
                        for (int k = 0; k < PosConvKernel; k++)
                        {
                            int srcT = tStart + k;
                            if ((uint)srcT < (uint)seqLen)
                                sum += inputTc[srcT * HiddenDim + ic] * weight[wTapBase + k];
                        }
                    }
                    output[t * HiddenDim + oc] = sum;
                }
            }
        });
        return output;
    }

    private static float[] LinearInterpolateAlignCorners(float[] src, int srcT, int dstT, int dim)
    {
        if (srcT == dstT) return (float[])src.Clone();
        var dst = new float[dstT * dim];
        if (dstT == 1)
        {
            Array.Copy(src, 0, dst, 0, dim);
            return dst;
        }
        float scale = (float)(srcT - 1) / (dstT - 1);
        for (int t = 0; t < dstT; t++)
        {
            float sPos = t * scale;
            int i0 = Math.Clamp((int)MathF.Floor(sPos), 0, srcT - 1);
            int i1 = Math.Min(i0 + 1, srcT - 1);
            float frac = sPos - i0;
            float inv = 1.0f - frac;
            int s0 = i0 * dim, s1 = i1 * dim, dOff = t * dim;
            for (int c = 0; c < dim; c++)
                dst[dOff + c] = src[s0 + c] * inv + src[s1 + c] * frac;
        }
        return dst;
    }

    private static void ApplyChannelLayerNorm(float[] buf, int c, int t, float[] w, float[] b)
    {
        // Wav2Vec2GroupNorm with num_groups = num_channels normalizes each channel across T.
        for (int ch = 0; ch < c; ch++)
        {
            int off = ch * t;
            double sum = 0.0, sumSq = 0.0;
            for (int i = 0; i < t; i++) { float x = buf[off + i]; sum += x; sumSq += (double)x * x; }
            double mean = sum / t;
            double var = Math.Max(0.0, sumSq / t - mean * mean);
            float invStd = 1.0f / MathF.Sqrt((float)var + LayerNormEps);
            float wc = w[ch], bc = b[ch];
            for (int i = 0; i < t; i++)
                buf[off + i] = (buf[off + i] - (float)mean) * invStd * wc + bc;
        }
    }

    private static void ApplyTokenLayerNormInPlace(float[] buf, int seqLen, int dim, NormWeights norm)
    {
        Parallel.For(0, seqLen, t =>
        {
            int off = t * dim;
            double sum = 0.0, sumSq = 0.0;
            for (int i = 0; i < dim; i++) { float x = buf[off + i]; sum += x; sumSq += (double)x * x; }
            double mean = sum / dim;
            double var = Math.Max(0.0, sumSq / dim - mean * mean);
            float invStd = 1.0f / MathF.Sqrt((float)var + LayerNormEps);
            for (int i = 0; i < dim; i++)
                buf[off + i] = (buf[off + i] - (float)mean) * invStd * norm.W[i] + norm.B[i];
        });
    }

    private static void LinearBatch(float[] x, float[] y, int seqLen, LinearWeights lin)
    {
        fixed (float* px = x) fixed (float* pw = lin.W) fixed (float* py = y)
            QuantKernels.SgemmNT(px, pw, py, seqLen, lin.OutC, lin.InC);
        for (int t = 0; t < seqLen; t++)
        {
            int off = t * lin.OutC;
            for (int o = 0; o < lin.OutC; o++)
                y[off + o] += lin.B[o];
        }
    }

    private static void MultiHeadSelfAttention(float[] q, float[] k, float[] v, float[] outBuf, int seqLen)
    {
        const float scale = 0.125f; // 1 / sqrt(64)
        Parallel.For(0, NumHeads, h =>
        {
            int hOff = h * HeadDim;
            var scores = new float[seqLen];
            for (int i = 0; i < seqLen; i++)
            {
                int qOff = i * HiddenDim + hOff;
                float maxS = float.NegativeInfinity;
                for (int j = 0; j < seqLen; j++)
                {
                    int kOff = j * HiddenDim + hOff;
                    float dot = 0f;
                    for (int d = 0; d < HeadDim; d++) dot += q[qOff + d] * k[kOff + d];
                    float s = dot * scale;
                    scores[j] = s;
                    if (s > maxS) maxS = s;
                }
                float sumExp = 0f;
                for (int j = 0; j < seqLen; j++) { float e = MathF.Exp(scores[j] - maxS); scores[j] = e; sumExp += e; }
                float inv = 1.0f / MathF.Max(sumExp, 1e-12f);

                int oOff = i * HiddenDim + hOff;
                Array.Clear(outBuf, oOff, HeadDim);
                for (int j = 0; j < seqLen; j++)
                {
                    float w = scores[j] * inv;
                    int vOff = j * HiddenDim + hOff;
                    for (int d = 0; d < HeadDim; d++)
                        outBuf[oOff + d] += w * v[vOff + d];
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ExactGelu(float x)
    {
        // Abramowitz-Stegun erf approximation (max abs error < 1.5e-7) matching PyTorch exact GELU.
        float z = x * 0.70710678f;
        float ax = MathF.Abs(z);
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float erf = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * MathF.Exp(-ax * ax);
        if (z < 0f) erf = -erf;
        return 0.5f * x * (1.0f + erf);
    }

    private static void ApplyExactGelu(float[] buf)
    {
        for (int i = 0; i < buf.Length; i++) buf[i] = ExactGelu(buf[i]);
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
