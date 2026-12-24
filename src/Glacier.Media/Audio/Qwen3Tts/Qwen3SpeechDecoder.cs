namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Inference.Gpu;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Pure-C# <c>Qwen3-TTS-Tokenizer-12Hz</c> decoder converting <c>[16, T]</c> discrete audio codes
/// into <c>24 kHz</c> mono PCM waveforms (<c>1920</c> samples per 12.5 Hz frame).
/// </summary>
public sealed unsafe class Qwen3SpeechDecoder : IDisposable
{
    private readonly Qwen3SpeechDecoderConfig _cfg;
    private readonly SafetensorsFile _file;
    private readonly Qwen3WeightContext _weights;

    // RVQ codebooks (pre-normalized: embedding_sum / max(cluster_usage, 1e-5))
    private readonly float[] _rvqFirstCodebook;
    private readonly float[] _rvqFirstOutProj; // [512, 256]
    private readonly float[][] _rvqRestCodebooks;
    private readonly float[] _rvqRestOutProj; // [512, 256]
    private readonly int _vqDim;
    private readonly int _vqOutDim;
    private readonly int _codebookSize;

    // pre_conv: CausalConv1d(512 -> 1024, k=3)
    private readonly float[] _preConvW;
    private readonly float[] _preConvB;

    // pre_transformer (8 layers, hidden=512, 16Q/16KV, head_dim=64, sliding_window=72, LayerScale)
    private readonly float[] _ptInputProjW;
    private readonly float[] _ptInputProjB;
    private readonly float[] _ptOutputProjW;
    private readonly float[] _ptOutputProjB;
    private readonly float[] _ptNormW;
    private readonly PreTransformerLayer[] _ptLayers;
    private readonly float[] _ptRopeCos;
    private readonly float[] _ptRopeSin;

    // upsample (2 stages: CausalTransConv(k=2,s=2) + ConvNeXtBlock)
    private readonly UpsampleStage[] _upsampleStages;

    // decoder (0: CausalConv k=7; 1..4: DecoderBlock; 5: SnakeBeta; 6: CausalConv k=7)
    private readonly float[] _decInConvW;
    private readonly float[] _decInConvB;
    private readonly DecoderBlock[] _decBlocks;
    private readonly SnakeParams _decOutSnake;
    private readonly float[] _decOutConvW;
    private readonly float[] _decOutConvB;

    private readonly Qwen3GpuSpeechDecoder? _gpuDecoder;
    private readonly Qwen3MetalSpeechDecoder? _metalDecoder;
    private bool _disposed;

    public int SampleRate => _cfg.OutputSampleRate;
    public int UpsampleRate => _cfg.DecodeUpsampleRate;
    public int NumQuantizers => _cfg.NumQuantizers;
    public bool IsGpuActive => _gpuDecoder != null || _metalDecoder != null;
    public string ActiveBackend => _gpuDecoder != null
        ? _gpuDecoder.ActiveBackend
        : (_metalDecoder != null ? _metalDecoder.ActiveBackend : "Qwen3DecoderCpuSimd");

    private sealed class PreTransformerLayer
    {
        public required float[] InputNorm;
        public required float[] QProj;
        public required float[] KProj;
        public required float[] VProj;
        public required float[] OProj;
        public required float[] AttnScale;
        public required float[] PostAttnNorm;
        public required float[] GateProj;
        public required float[] UpProj;
        public required float[] DownProj;
        public required float[] MlpScale;
    }

    private sealed class UpsampleStage
    {
        public required float[] TransConvWPacked;
        public required float[] TransConvB;
        public required float[] DwConvW;
        public required float[] DwConvB;
        public required float[] NormW;
        public required float[] NormB;
        public required float[] PwConv1W;
        public required float[] PwConv1B;
        public required float[] PwConv2W;
        public required float[] PwConv2B;
        public required float[] Gamma;
    }

    private sealed class SnakeParams
    {
        public required float[] ExpAlpha;
        public required float[] InvExpBeta;
    }

    private sealed class ResidualUnit
    {
        public required SnakeParams Act1;
        public required float[] Conv1W;
        public required float[] Conv1B;
        public required SnakeParams Act2;
        public required float[] Conv2W;
        public required float[] Conv2B;
        public required int Dilation;
    }

    private sealed class DecoderBlock
    {
        public required SnakeParams Snake;
        public required float[] TransConvWPacked;
        public required float[] TransConvB;
        public required int InDim;
        public required int OutDim;
        public required int UpsampleRate;
        public required ResidualUnit[] ResUnits;
    }

    public Qwen3SpeechDecoder(string speechTokenizerSafetensorsPath, Qwen3SpeechDecoderConfig config)
        : this(speechTokenizerSafetensorsPath, config, MediaDevicePreference.Auto, enableGpu: true, sharedMetalCtx: null, sharedMetalKernels: null)
    {
    }

    public Qwen3SpeechDecoder(
        string speechTokenizerSafetensorsPath,
        Qwen3SpeechDecoderConfig config,
        MediaDevicePreference devicePreference,
        bool enableGpu = true,
        MetalContext? sharedMetalCtx = null,
        MetalInferenceKernels? sharedMetalKernels = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        _cfg = config;
        _file = SafetensorsFile.Open(speechTokenizerSafetensorsPath);
        _weights = new Qwen3WeightContext(_file, MediaDevicePreference.Cpu, enableGpu: false);

        try
        {
            // Determine VQ dimensions directly from SafeTensors shapes for safety across checkpoints.
            var firstCbInfo = _file.Tensors["decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"];
            _codebookSize = checked((int)firstCbInfo.Shape[0]);
            _vqDim = checked((int)firstCbInfo.Shape[1]);
            var firstProjInfo = _file.Tensors["decoder.quantizer.rvq_first.output_proj.weight"];
            _vqOutDim = checked((int)firstProjInfo.Shape[0]);

            _rvqFirstCodebook = LoadNormalizedCodebook("decoder.quantizer.rvq_first.vq.layers.0._codebook");
            _rvqFirstOutProj = _weights.ReadFloatArray("decoder.quantizer.rvq_first.output_proj.weight");

            int restCount = _cfg.NumQuantizers - _cfg.NumSemanticQuantizers;
            _rvqRestCodebooks = new float[restCount][];
            for (int i = 0; i < restCount; i++)
                _rvqRestCodebooks[i] = LoadNormalizedCodebook($"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook");
            _rvqRestOutProj = _weights.ReadFloatArray("decoder.quantizer.rvq_rest.output_proj.weight");

            _preConvW = _weights.ReadFloatArray("decoder.pre_conv.conv.weight");
            _preConvB = _weights.ReadFloatArray("decoder.pre_conv.conv.bias");

            _ptInputProjW = _weights.ReadFloatArray("decoder.pre_transformer.input_proj.weight");
            _ptInputProjB = _weights.ReadFloatArray("decoder.pre_transformer.input_proj.bias");
            _ptOutputProjW = _weights.ReadFloatArray("decoder.pre_transformer.output_proj.weight");
            _ptOutputProjB = _weights.ReadFloatArray("decoder.pre_transformer.output_proj.bias");
            _ptNormW = _weights.ReadFloatArray("decoder.pre_transformer.norm.weight");

            _ptLayers = new PreTransformerLayer[_cfg.NumHiddenLayers];
            for (int i = 0; i < _cfg.NumHiddenLayers; i++)
            {
                string p = $"decoder.pre_transformer.layers.{i}";
                _ptLayers[i] = new PreTransformerLayer
                {
                    InputNorm = _weights.ReadFloatArray($"{p}.input_layernorm.weight"),
                    QProj = _weights.ReadFloatArray($"{p}.self_attn.q_proj.weight"),
                    KProj = _weights.ReadFloatArray($"{p}.self_attn.k_proj.weight"),
                    VProj = _weights.ReadFloatArray($"{p}.self_attn.v_proj.weight"),
                    OProj = _weights.ReadFloatArray($"{p}.self_attn.o_proj.weight"),
                    AttnScale = _weights.ReadFloatArray($"{p}.self_attn_layer_scale.scale"),
                    PostAttnNorm = _weights.ReadFloatArray($"{p}.post_attention_layernorm.weight"),
                    GateProj = _weights.ReadFloatArray($"{p}.mlp.gate_proj.weight"),
                    UpProj = _weights.ReadFloatArray($"{p}.mlp.up_proj.weight"),
                    DownProj = _weights.ReadFloatArray($"{p}.mlp.down_proj.weight"),
                    MlpScale = _weights.ReadFloatArray($"{p}.mlp_layer_scale.scale")
                };
            }

            (_ptRopeCos, _ptRopeSin) = Qwen3TtsOps.BuildRopeTable(4096, _cfg.HeadDim, _cfg.RopeTheta);

            _upsampleStages = new UpsampleStage[_cfg.UpsamplingRatios.Length];
            for (int u = 0; u < _upsampleStages.Length; u++)
            {
                string p = $"decoder.upsample.{u}";
                int ratio = _cfg.UpsamplingRatios[u];
                float[] rawTransW = _weights.ReadFloatArray($"{p}.0.conv.weight");
                _upsampleStages[u] = new UpsampleStage
                {
                    TransConvWPacked = Qwen3TtsOps.PrepackConvTransposeWeight(rawTransW, _cfg.LatentDim, _cfg.LatentDim, ratio),
                    TransConvB = _weights.ReadFloatArray($"{p}.0.conv.bias"),
                    DwConvW = _weights.ReadFloatArray($"{p}.1.dwconv.conv.weight"),
                    DwConvB = _weights.ReadFloatArray($"{p}.1.dwconv.conv.bias"),
                    NormW = _weights.ReadFloatArray($"{p}.1.norm.weight"),
                    NormB = _weights.ReadFloatArray($"{p}.1.norm.bias"),
                    PwConv1W = _weights.ReadFloatArray($"{p}.1.pwconv1.weight"),
                    PwConv1B = _weights.ReadFloatArray($"{p}.1.pwconv1.bias"),
                    PwConv2W = _weights.ReadFloatArray($"{p}.1.pwconv2.weight"),
                    PwConv2B = _weights.ReadFloatArray($"{p}.1.pwconv2.bias"),
                    Gamma = _weights.ReadFloatArray($"{p}.1.gamma")
                };
            }

            _decInConvW = _weights.ReadFloatArray("decoder.decoder.0.conv.weight");
            _decInConvB = _weights.ReadFloatArray("decoder.decoder.0.conv.bias");

            int[] dilations = [1, 3, 9];
            _decBlocks = new DecoderBlock[_cfg.UpsampleRates.Length];
            for (int b = 0; b < _decBlocks.Length; b++)
            {
                int inDim = _cfg.DecoderDim >> b;
                int outDim = _cfg.DecoderDim >> (b + 1);
                int rate = _cfg.UpsampleRates[b];
                string p = $"decoder.decoder.{b + 1}.block";

                var units = new ResidualUnit[dilations.Length];
                for (int r = 0; r < dilations.Length; r++)
                {
                    string rp = $"{p}.{r + 2}";
                    units[r] = new ResidualUnit
                    {
                        Act1 = LoadSnake($"{rp}.act1"),
                        Conv1W = _weights.ReadFloatArray($"{rp}.conv1.conv.weight"),
                        Conv1B = _weights.ReadFloatArray($"{rp}.conv1.conv.bias"),
                        Act2 = LoadSnake($"{rp}.act2"),
                        Conv2W = _weights.ReadFloatArray($"{rp}.conv2.conv.weight"),
                        Conv2B = _weights.ReadFloatArray($"{rp}.conv2.conv.bias"),
                        Dilation = dilations[r]
                    };
                }

                float[] rawBlockTransW = _weights.ReadFloatArray($"{p}.1.conv.weight");
                _decBlocks[b] = new DecoderBlock
                {
                    Snake = LoadSnake($"{p}.0"),
                    TransConvWPacked = Qwen3TtsOps.PrepackConvTransposeWeight(rawBlockTransW, inDim, outDim, 2 * rate),
                    TransConvB = _weights.ReadFloatArray($"{p}.1.conv.bias"),
                    InDim = inDim,
                    OutDim = outDim,
                    UpsampleRate = rate,
                    ResUnits = units
                };
            }

            _decOutSnake = LoadSnake("decoder.decoder.5");
            _decOutConvW = _weights.ReadFloatArray("decoder.decoder.6.conv.weight");
            _decOutConvB = _weights.ReadFloatArray("decoder.decoder.6.conv.bias");

            if (enableGpu && devicePreference != MediaDevicePreference.Cpu)
            {
                var gpuBlocks = new (float[], float[], float[], float[], int, int, int, int,
                    (float[], float[], float[], float[], int, float[], float[], float[], float[])[])[_decBlocks.Length];
                for (int b = 0; b < _decBlocks.Length; b++)
                {
                    var blk = _decBlocks[b];
                    var rus = new (float[], float[], float[], float[], int, float[], float[], float[], float[])[blk.ResUnits.Length];
                    for (int r = 0; r < blk.ResUnits.Length; r++)
                    {
                        var ru = blk.ResUnits[r];
                        rus[r] = (ru.Act1.ExpAlpha, ru.Act1.InvExpBeta, ru.Conv1W, ru.Conv1B, ru.Dilation,
                            ru.Act2.ExpAlpha, ru.Act2.InvExpBeta, ru.Conv2W, ru.Conv2B);
                    }
                    gpuBlocks[b] = (blk.Snake.ExpAlpha, blk.Snake.InvExpBeta, blk.TransConvWPacked, blk.TransConvB,
                        blk.InDim, blk.OutDim, 2 * blk.UpsampleRate, blk.UpsampleRate, rus);
                }
                int finalDim = _decBlocks.Length > 0 ? _decBlocks[^1].OutDim : _cfg.DecoderDim;
                var decInDesc = (_decInConvW, _decInConvB, _cfg.LatentDim, _cfg.DecoderDim, 7, 1);
                var outSnakeDesc = (_decOutSnake.ExpAlpha, _decOutSnake.InvExpBeta);
                var decOutDesc = (_decOutConvW, _decOutConvB, finalDim, 1, 7, 1);

                _gpuDecoder = Qwen3GpuSpeechDecoder.TryCreate(devicePreference, enableGpu, decInDesc, gpuBlocks, outSnakeDesc, decOutDesc);
                if (_gpuDecoder == null && OperatingSystem.IsMacOS())
                {
                    _metalDecoder = Qwen3MetalSpeechDecoder.TryCreate(
                        devicePreference, enableGpu, sharedMetalCtx, sharedMetalKernels,
                        decInDesc, gpuBlocks, outSnakeDesc, decOutDesc);
                }
            }
        }
        catch
        {
            _gpuDecoder?.Dispose();
            _metalDecoder?.Dispose();
            _weights.Dispose();
            throw;
        }
    }

    private float[] LoadNormalizedCodebook(string prefix)
    {
        float[] embSum = _weights.ReadFloatArray($"{prefix}.embedding_sum");
        float[] usage = _weights.ReadFloatArray($"{prefix}.cluster_usage");
        int cbSize = usage.Length;
        int dim = embSum.Length / Math.Max(1, cbSize);
        const float Eps = 1e-5f;

        for (int i = 0; i < cbSize; i++)
        {
            float inv = 1.0f / Math.Max(usage[i], Eps);
            int row = i * dim;
            for (int d = 0; d < dim; d++)
                embSum[row + d] *= inv;
        }
        return embSum;
    }

    private SnakeParams LoadSnake(string prefix)
    {
        float[] alpha = _weights.ReadFloatArray($"{prefix}.alpha");
        float[] beta = _weights.ReadFloatArray($"{prefix}.beta");
        Qwen3TtsOps.PrecomputeSnakeParams(alpha, beta, out float[] expA, out float[] invB);
        return new SnakeParams { ExpAlpha = expA, InvExpBeta = invB };
    }

    /// <summary>
    /// Decodes a chunked stream of frames matching upstream <c>chunked_decode(chunk_size=300, left_context_size=25)</c>.
    /// Input layout: <c>codes[q, t]</c> where <c>q in [0..numQuantizers)</c> and <c>t in [0..numFrames)</c>.
    /// </summary>
    public float[] DecodeChunked(int[,] codes, int chunkSize = 300, int leftContextSize = 25)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int numQ = codes.GetLength(0);
        int numFrames = codes.GetLength(1);
        if (numFrames <= 0)
            return [];

        if (numFrames <= chunkSize)
            return Decode(codes);

        var chunks = new List<float[]>();
        int totalSamples = 0;
        int start = 0;
        while (start < numFrames)
        {
            int end = Math.Min(start + chunkSize, numFrames);
            int ctx = start - leftContextSize > 0 ? leftContextSize : start;
            int subLen = end - (start - ctx);
            var sub = new int[numQ, subLen];
            for (int q = 0; q < numQ; q++)
            {
                for (int t = 0; t < subLen; t++)
                    sub[q, t] = codes[q, start - ctx + t];
            }

            float[] wavChunk = Decode(sub);
            int trim = ctx * _cfg.DecodeUpsampleRate;
            int keep = wavChunk.Length - trim;
            var slice = new float[keep];
            Array.Copy(wavChunk, trim, slice, 0, keep);
            chunks.Add(slice);
            totalSamples += keep;
            start = end;
        }

        var result = new float[totalSamples];
        int offset = 0;
        for (int i = 0; i < chunks.Count; i++)
        {
            Array.Copy(chunks[i], 0, result, offset, chunks[i].Length);
            offset += chunks[i].Length;
        }
        return result;
    }

    /// <summary>
    /// Decodes discrete codec indices <c>codes[numQuantizers, numFrames]</c> directly to clamped <c>[-1, 1]</c> PCM.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] Decode(int[,] codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int numQ = codes.GetLength(0);
        int T = codes.GetLength(1);
        if (T <= 0)
            return [];
        if (numQ < _cfg.NumQuantizers)
            throw new ArgumentException($"Expected {_cfg.NumQuantizers} quantizer rows, got {numQ}.", nameof(codes));

        // 1. Split Residual Vector Quantizer decode -> [vqOutDim (512), T]
        float[] hidden = DecodeRvq(codes, T);

        // 2. pre_conv: [512, T] -> [1024, T]
        hidden = Qwen3TtsOps.CausalConv1D(hidden, _preConvW, _preConvB, _vqOutDim, _cfg.LatentDim, T, kernelSize: 3);

        // 3. pre_transformer: [1024, T] -> [1024, T]
        hidden = RunPreTransformer(hidden, T);

        // 4. upsample stages: 2x CausalTransConv(k=2,s=2) + ConvNeXtBlock -> [1024, 4T]
        int curLen = T;
        for (int u = 0; u < _upsampleStages.Length; u++)
        {
            int ratio = _cfg.UpsamplingRatios[u];
            UpsampleStage st = _upsampleStages[u];
            hidden = Qwen3TtsOps.CausalConvTranspose1DPrepacked(
                hidden, st.TransConvWPacked, st.TransConvB,
                _cfg.LatentDim, _cfg.LatentDim, curLen,
                kernelSize: ratio, stride: ratio);
            curLen *= ratio;
            hidden = RunConvNeXtBlock(hidden, st, _cfg.LatentDim, curLen);
        }

        // Fast GPU FP16 path for decoder.0..6 when available (CUDA / ROCm HIP / Apple Metal)
        if (_gpuDecoder != null)
            return _gpuDecoder.DecodeDecoderStages(hidden, curLen, state: null);
        if (_metalDecoder != null)
            return _metalDecoder.DecodeDecoderStages(hidden, curLen, state: null);

        // 5. decoder.0: CausalConv1d(1024 -> 1536, k=7)
        hidden = Qwen3TtsOps.CausalConv1D(hidden, _decInConvW, _decInConvB, _cfg.LatentDim, _cfg.DecoderDim, curLen, kernelSize: 7);

        // 6. decoder.1..4: SnakeBeta -> CausalTransConv -> 3x ResidualUnit(dilation=1,3,9)
        for (int b = 0; b < _decBlocks.Length; b++)
        {
            DecoderBlock blk = _decBlocks[b];
            Qwen3TtsOps.SnakeBetaInPlace(hidden, blk.InDim, curLen, blk.Snake.ExpAlpha, blk.Snake.InvExpBeta);
            hidden = Qwen3TtsOps.CausalConvTranspose1DPrepacked(
                hidden, blk.TransConvWPacked, blk.TransConvB,
                blk.InDim, blk.OutDim, curLen,
                kernelSize: 2 * blk.UpsampleRate, stride: blk.UpsampleRate);
            curLen *= blk.UpsampleRate;

            using var hBuf = AudioScratchPool.Rent(hidden.Length);
            Span<float> hSpan = hBuf.Span;
            for (int r = 0; r < blk.ResUnits.Length; r++)
            {
                ResidualUnit ru = blk.ResUnits[r];
                hidden.AsSpan().CopyTo(hSpan);
                Qwen3TtsOps.SnakeBetaInPlace(hSpan, blk.OutDim, curLen, ru.Act1.ExpAlpha, ru.Act1.InvExpBeta);
                float[] h = Qwen3TtsOps.CausalConv1D(hSpan, ru.Conv1W, ru.Conv1B, blk.OutDim, blk.OutDim, curLen, kernelSize: 7, dilation: ru.Dilation);
                Qwen3TtsOps.SnakeBetaInPlace(h, blk.OutDim, curLen, ru.Act2.ExpAlpha, ru.Act2.InvExpBeta);
                h = Qwen3TtsOps.CausalConv1D(h, ru.Conv2W, ru.Conv2B, blk.OutDim, blk.OutDim, curLen, kernelSize: 1);
                fixed (float* pDst = hidden, pSrc = h)
                    Qwen3TtsOps.AddInPlace(pDst, pSrc, hidden.Length);
            }
        }

        // 7. decoder.5: SnakeBeta(96) -> decoder.6: CausalConv1d(96 -> 1, k=7) -> clamp[-1, 1]
        int finalDim = _decBlocks.Length > 0 ? _decBlocks[^1].OutDim : _cfg.DecoderDim;
        Qwen3TtsOps.SnakeBetaInPlace(hidden, finalDim, curLen, _decOutSnake.ExpAlpha, _decOutSnake.InvExpBeta);
        float[] wav = Qwen3TtsOps.CausalConv1D(hidden, _decOutConvW, _decOutConvB, finalDim, 1, curLen, kernelSize: 7);

        for (int i = 0; i < wav.Length; i++)
        {
            float v = wav[i];
            if (v > 1.0f) wav[i] = 1.0f;
            else if (v < -1.0f) wav[i] = -1.0f;
        }
        return wav;
    }

    private float[] DecodeRvq(int[,] codes, int T)
    {
        // Semantic branch (q = 0)
        var semTc = new float[T * _vqDim];
        for (int t = 0; t < T; t++)
        {
            int idx = Math.Clamp(codes[0, t], 0, _codebookSize - 1);
            Array.Copy(_rvqFirstCodebook, idx * _vqDim, semTc, t * _vqDim, _vqDim);
        }
        var semOutTc = new float[T * _vqOutDim];
        KittenTensorOps.BatchLinear(semTc, _rvqFirstOutProj, ReadOnlySpan<float>.Empty, semOutTc, T, _vqDim, _vqOutDim);

        // Acoustic branch (q = 1..15)
        var accTc = new float[T * _vqDim];
        for (int q = 0; q < _rvqRestCodebooks.Length; q++)
        {
            float[] cb = _rvqRestCodebooks[q];
            for (int t = 0; t < T; t++)
            {
                int idx = Math.Clamp(codes[q + _cfg.NumSemanticQuantizers, t], 0, _codebookSize - 1);
                int cbOff = idx * _vqDim;
                int dstOff = t * _vqDim;
                for (int d = 0; d < _vqDim; d++)
                    accTc[dstOff + d] += cb[cbOff + d];
            }
        }
        var accOutTc = new float[T * _vqOutDim];
        KittenTensorOps.BatchLinear(accTc, _rvqRestOutProj, ReadOnlySpan<float>.Empty, accOutTc, T, _vqDim, _vqOutDim);

        // Sum and transpose [T, vqOutDim] -> [vqOutDim, T]
        for (int i = 0; i < semOutTc.Length; i++)
            semOutTc[i] += accOutTc[i];

        var outCt = new float[T * _vqOutDim];
        Qwen3TtsOps.TransposeTtoC(semOutTc, outCt, _vqOutDim, T);
        return outCt;
    }

    private float[] RunPreTransformer(float[] hiddenCt, int T)
    {
        int latDim = _cfg.LatentDim;
        int dim = _cfg.HiddenSize;
        int ffnDim = _cfg.IntermediateSize;
        int nHeads = _cfg.NumAttentionHeads;
        int headDim = _cfg.HeadDim;
        int qDim = nHeads * headDim;
        int window = _cfg.SlidingWindow;
        float eps = _cfg.RmsNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);

        var inTc = new float[T * latDim];
        Qwen3TtsOps.TransposeCtoT(hiddenCt, inTc, latDim, T);

        var x = new float[T * dim];
        KittenTensorOps.BatchLinear(inTc, _ptInputProjW, _ptInputProjB, x, T, latDim, dim);

        var normed = new float[T * dim];
        var q = new float[T * qDim];
        var k = new float[T * qDim];
        var v = new float[T * qDim];
        var attnCtx = new float[T * qDim];
        var projOut = new float[T * dim];
        var gate = new float[T * ffnDim];
        var up = new float[T * ffnDim];

        fixed (float* pX = x, pN = normed, pQ = q, pK = k, pV = v, pAC = attnCtx, pPO = projOut, pG = gate, pU = up)
        {
            for (int l = 0; l < _ptLayers.Length; l++)
            {
                PreTransformerLayer layer = _ptLayers[l];
                Qwen3TtsOps.RmsNormBatch(pX, layer.InputNorm, pN, T, dim, eps);

                KittenTensorOps.BatchLinear(normed, layer.QProj, ReadOnlySpan<float>.Empty, q, T, dim, qDim);
                KittenTensorOps.BatchLinear(normed, layer.KProj, ReadOnlySpan<float>.Empty, k, T, dim, qDim);
                KittenTensorOps.BatchLinear(normed, layer.VProj, ReadOnlySpan<float>.Empty, v, T, dim, qDim);

                // Apply RoPE (no q_norm / k_norm in decoder.pre_transformer!)
                for (int t = 0; t < T; t++)
                {
                    if (t * (headDim / 2) + (headDim / 2) <= _ptRopeCos.Length)
                    {
                        Qwen3TtsOps.ApplyRoPEInPlace(pQ + t * qDim, nHeads, headDim, t, _ptRopeCos, _ptRopeSin);
                        Qwen3TtsOps.ApplyRoPEInPlace(pK + t * qDim, nHeads, headDim, t, _ptRopeCos, _ptRopeSin);
                    }
                    else
                    {
                        Qwen3TtsOps.ApplyRoPEOnDemand(pQ + t * qDim, nHeads, headDim, t, _cfg.RopeTheta);
                        Qwen3TtsOps.ApplyRoPEOnDemand(pK + t * qDim, nHeads, headDim, t, _cfg.RopeTheta);
                    }
                }

                // Causal sliding-window self-attention (parallel across query tokens)
                float* qPtr = pQ;
                float* kPtr = pK;
                float* vPtr = pV;
                float* acPtr = pAC;
                Parallel.For(0, T, t =>
                {
                    int startJ = window > 0 ? Math.Max(0, t - window + 1) : 0;
                    int spanLen = t - startJ + 1;
                    Span<float> scores = spanLen <= 256 ? stackalloc float[spanLen] : new float[spanLen];

                    for (int h = 0; h < nHeads; h++)
                    {
                        int hOff = h * headDim;
                        float* qh = qPtr + t * qDim + hOff;
                        float maxS = float.NegativeInfinity;
                        for (int idx = 0; idx < spanLen; idx++)
                        {
                            int j = startJ + idx;
                            float s = KittenTensorOps.DotPtr(qh, kPtr + j * qDim + hOff, headDim) * scale;
                            scores[idx] = s;
                            if (s > maxS) maxS = s;
                        }

                        double sumE = 0.0;
                        for (int idx = 0; idx < spanLen; idx++)
                        {
                            float e = MathF.Exp(scores[idx] - maxS);
                            scores[idx] = e;
                            sumE += e;
                        }
                        float invSum = (float)(1.0 / Math.Max(sumE, 1e-12));

                        float* outH = acPtr + t * qDim + hOff;
                        for (int d = 0; d < headDim; d++)
                            outH[d] = 0f;
                        for (int idx = 0; idx < spanLen; idx++)
                        {
                            float w = scores[idx] * invSum;
                            float* vh = vPtr + (startJ + idx) * qDim + hOff;
                            for (int d = 0; d < headDim; d++)
                                outH[d] += w * vh[d];
                        }
                    }
                });

                KittenTensorOps.BatchLinear(attnCtx, layer.OProj, ReadOnlySpan<float>.Empty, projOut, T, qDim, dim);
                for (int t = 0; t < T; t++)
                    Qwen3TtsOps.ScaleAddInPlace(pX + t * dim, pPO + t * dim, layer.AttnScale, dim);

                // SwiGLU MLP + LayerScale
                Qwen3TtsOps.RmsNormBatch(pX, layer.PostAttnNorm, pN, T, dim, eps);
                KittenTensorOps.BatchLinear(normed, layer.GateProj, ReadOnlySpan<float>.Empty, gate, T, dim, ffnDim);
                KittenTensorOps.BatchLinear(normed, layer.UpProj, ReadOnlySpan<float>.Empty, up, T, dim, ffnDim);
                int totalFfn = T * ffnDim;
                for (int i = 0; i < totalFfn; i++)
                    pG[i] = Qwen3TtsOps.SiLU(pG[i]) * pU[i];

                KittenTensorOps.BatchLinear(gate, layer.DownProj, ReadOnlySpan<float>.Empty, projOut, T, ffnDim, dim);
                for (int t = 0; t < T; t++)
                    Qwen3TtsOps.ScaleAddInPlace(pX + t * dim, pPO + t * dim, layer.MlpScale, dim);
            }

            Qwen3TtsOps.RmsNormBatch(pX, _ptNormW, pN, T, dim, eps);
        }

        var outTc = new float[T * latDim];
        KittenTensorOps.BatchLinear(normed, _ptOutputProjW, _ptOutputProjB, outTc, T, dim, latDim);
        var outCt = new float[T * latDim];
        Qwen3TtsOps.TransposeTtoC(outTc, outCt, latDim, T);
        return outCt;
    }

    private static float[] RunConvNeXtBlock(float[] inputCt, UpsampleStage st, int dim, int length)
    {
        float[] dw = Qwen3TtsOps.CausalConv1D(
            inputCt, st.DwConvW, st.DwConvB, dim, dim, length,
            kernelSize: 7, stride: 1, dilation: 1, groups: dim);

        var tc = new float[length * dim];
        Qwen3TtsOps.TransposeCtoT(dw, tc, dim, length);

        fixed (float* pTc = tc, pNW = st.NormW, pNB = st.NormB)
        {
            for (int t = 0; t < length; t++)
            {
                float* row = pTc + (nint)t * dim;
                Qwen3TtsOps.LayerNorm(row, pNW, pNB, row, dim, 1e-6f);
            }
        }

        int midDim = st.PwConv1B.Length;
        var mid = new float[length * midDim];
        KittenTensorOps.BatchLinear(tc, st.PwConv1W, st.PwConv1B, mid, length, dim, midDim);
        for (int i = 0; i < mid.Length; i++)
            mid[i] = Qwen3TtsOps.GeluExact(mid[i]);

        KittenTensorOps.BatchLinear(mid, st.PwConv2W, st.PwConv2B, tc, length, midDim, dim);
        for (int t = 0; t < length; t++)
        {
            int off = t * dim;
            for (int c = 0; c < dim; c++)
                tc[off + c] *= st.Gamma[c];
        }

        var outCt = new float[inputCt.Length];
        Qwen3TtsOps.TransposeTtoC(tc, outCt, dim, length);
        for (int i = 0; i < outCt.Length; i++)
            outCt[i] += inputCt[i];
        return outCt;
    }

    /// <summary>
    /// Creates a zero-redundancy stateful causal streaming session for <see cref="DecodeChunked"/>-free
    /// chunk-by-chunk decoding (<c>leftContextFrames = 0</c>).
    /// </summary>
    public Qwen3SpeechDecoderSession CreateStreamSession()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new Qwen3SpeechDecoderSession(this);
    }

    /// <summary>
    /// Stateful causal streaming decoder preserving exact convolution histories, ConvTranspose tails,
    /// and pre-transformer sliding-window KV caches across non-overlapping frame chunks.
    /// </summary>
    public sealed class Qwen3SpeechDecoderSession : IDisposable
    {
        private readonly Qwen3SpeechDecoder _owner;
        private readonly float[] _preConvHist;
        private readonly float[][] _ptKCache;
        private readonly float[][] _ptVCache;
        private int _ptCap;
        private int _ptPosOffset;
        private readonly float[][] _upsampleDwHist;
        private readonly Qwen3GpuSpeechDecoder.GpuStreamState? _gpuState;
        private readonly Qwen3MetalSpeechDecoder.MetalStreamState? _metalState;
        private readonly float[]? _cpuDecInHist;
        private readonly float[,][]? _cpuResConv1Hist;
        private readonly float[][]? _cpuTransTails;
        private readonly float[]? _cpuDecOutHist;
        private bool _disposed;

        internal Qwen3SpeechDecoderSession(Qwen3SpeechDecoder owner)
        {
            _owner = owner;
            _preConvHist = new float[owner._vqOutDim * 2];

            int nLayers = owner._ptLayers.Length;
            int qDim = owner._cfg.NumAttentionHeads * owner._cfg.HeadDim;
            _ptCap = 256;
            _ptKCache = new float[nLayers][];
            _ptVCache = new float[nLayers][];
            for (int l = 0; l < nLayers; l++)
            {
                _ptKCache[l] = new float[_ptCap * qDim];
                _ptVCache[l] = new float[_ptCap * qDim];
            }

            _upsampleDwHist = new float[owner._upsampleStages.Length][];
            for (int u = 0; u < owner._upsampleStages.Length; u++)
                _upsampleDwHist[u] = new float[owner._cfg.LatentDim * 6];

            if (owner._gpuDecoder != null)
            {
                _gpuState = owner._gpuDecoder.CreateStreamState();
            }
            else if (owner._metalDecoder != null)
            {
                _metalState = owner._metalDecoder.CreateStreamState();
            }
            else
            {
                _cpuDecInHist = new float[owner._cfg.LatentDim * 6];
                _cpuTransTails = new float[owner._decBlocks.Length][];
                int maxRes = 0;
                for (int b = 0; b < owner._decBlocks.Length; b++)
                    if (owner._decBlocks[b].ResUnits.Length > maxRes) maxRes = owner._decBlocks[b].ResUnits.Length;
                _cpuResConv1Hist = new float[owner._decBlocks.Length, maxRes][];
                for (int b = 0; b < owner._decBlocks.Length; b++)
                {
                    var blk = owner._decBlocks[b];
                    int k = 2 * blk.UpsampleRate;
                    _cpuTransTails[b] = new float[blk.OutDim * Math.Max(0, k - blk.UpsampleRate)];
                    for (int r = 0; r < blk.ResUnits.Length; r++)
                        _cpuResConv1Hist[b, r] = new float[blk.OutDim * 6 * blk.ResUnits[r].Dilation];
                }
                int finalDim = owner._decBlocks.Length > 0 ? owner._decBlocks[^1].OutDim : owner._cfg.DecoderDim;
                _cpuDecOutHist = new float[finalDim * 6];
            }
        }

        public float[] DecodeNextChunk(int[,] chunkCodes)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ObjectDisposedException.ThrowIf(_owner._disposed, _owner);
            int numQ = chunkCodes.GetLength(0);
            int T = chunkCodes.GetLength(1);
            if (T <= 0)
                return [];
            if (numQ < _owner._cfg.NumQuantizers)
                throw new ArgumentException($"Expected {_owner._cfg.NumQuantizers} quantizer rows, got {numQ}.", nameof(chunkCodes));

            // 1. RVQ
            float[] hidden = _owner.DecodeRvq(chunkCodes, T);

            // 2. Stateful pre_conv (k=3, d=1, padLeft=2)
            hidden = Qwen3TtsOps.CausalConv1DStateful(
                hidden, _preConvHist, _owner._preConvW, _owner._preConvB,
                _owner._vqOutDim, _owner._cfg.LatentDim, T, kernelSize: 3, dilation: 1);

            // 3. Stateful pre_transformer with KV cache
            EnsurePtCapacity(_ptPosOffset + T);
            hidden = _owner.RunPreTransformerStateful(hidden, T, _ptKCache, _ptVCache, _ptPosOffset);
            _ptPosOffset += T;

            // 4. upsample stages (ratio == stride so transconv overhang is 0; dwconv is stateful k=7)
            int curLen = T;
            for (int u = 0; u < _owner._upsampleStages.Length; u++)
            {
                int ratio = _owner._cfg.UpsamplingRatios[u];
                UpsampleStage st = _owner._upsampleStages[u];
                hidden = Qwen3TtsOps.CausalConvTranspose1DPrepacked(
                    hidden, st.TransConvWPacked, st.TransConvB,
                    _owner._cfg.LatentDim, _owner._cfg.LatentDim, curLen,
                    kernelSize: ratio, stride: ratio);
                curLen *= ratio;
                hidden = RunConvNeXtBlockStateful(hidden, st, _owner._cfg.LatentDim, curLen, _upsampleDwHist[u]);
            }

            // 5-7. decoder.0..6 (GPU FP16 or stateful CPU SIMD)
            if (_owner._gpuDecoder != null && _gpuState != null)
                return _owner._gpuDecoder.DecodeDecoderStages(hidden, curLen, _gpuState);
            if (_owner._metalDecoder != null && _metalState != null)
                return _owner._metalDecoder.DecodeDecoderStages(hidden, curLen, _metalState);

            hidden = Qwen3TtsOps.CausalConv1DStateful(
                hidden, _cpuDecInHist!, _owner._decInConvW, _owner._decInConvB,
                _owner._cfg.LatentDim, _owner._cfg.DecoderDim, curLen, kernelSize: 7, dilation: 1);

            for (int b = 0; b < _owner._decBlocks.Length; b++)
            {
                DecoderBlock blk = _owner._decBlocks[b];
                Qwen3TtsOps.SnakeBetaInPlace(hidden, blk.InDim, curLen, blk.Snake.ExpAlpha, blk.Snake.InvExpBeta);
                hidden = Qwen3TtsOps.CausalConvTranspose1DStateful(
                    hidden, _cpuTransTails![b], blk.TransConvWPacked, blk.TransConvB,
                    blk.InDim, blk.OutDim, curLen,
                    kernelSize: 2 * blk.UpsampleRate, stride: blk.UpsampleRate);
                curLen *= blk.UpsampleRate;

                using var hBuf = AudioScratchPool.Rent(hidden.Length);
                Span<float> hSpan = hBuf.Span;
                for (int r = 0; r < blk.ResUnits.Length; r++)
                {
                    ResidualUnit ru = blk.ResUnits[r];
                    hidden.AsSpan().CopyTo(hSpan);
                    Qwen3TtsOps.SnakeBetaInPlace(hSpan, blk.OutDim, curLen, ru.Act1.ExpAlpha, ru.Act1.InvExpBeta);
                    float[] h = Qwen3TtsOps.CausalConv1DStateful(
                        hSpan, _cpuResConv1Hist![b, r], ru.Conv1W, ru.Conv1B,
                        blk.OutDim, blk.OutDim, curLen, kernelSize: 7, dilation: ru.Dilation);
                    Qwen3TtsOps.SnakeBetaInPlace(h, blk.OutDim, curLen, ru.Act2.ExpAlpha, ru.Act2.InvExpBeta);
                    h = Qwen3TtsOps.CausalConv1D(h, ru.Conv2W, ru.Conv2B, blk.OutDim, blk.OutDim, curLen, kernelSize: 1);
                    fixed (float* pDst = hidden, pSrc = h)
                        Qwen3TtsOps.AddInPlace(pDst, pSrc, hidden.Length);
                }
            }

            int finalDim = _owner._decBlocks.Length > 0 ? _owner._decBlocks[^1].OutDim : _owner._cfg.DecoderDim;
            Qwen3TtsOps.SnakeBetaInPlace(hidden, finalDim, curLen, _owner._decOutSnake.ExpAlpha, _owner._decOutSnake.InvExpBeta);
            float[] wav = Qwen3TtsOps.CausalConv1DStateful(
                hidden, _cpuDecOutHist!, _owner._decOutConvW, _owner._decOutConvB,
                finalDim, 1, curLen, kernelSize: 7, dilation: 1);

            for (int i = 0; i < wav.Length; i++)
            {
                float v = wav[i];
                if (v > 1.0f) wav[i] = 1.0f;
                else if (v < -1.0f) wav[i] = -1.0f;
            }
            return wav;
        }

        private void EnsurePtCapacity(int requiredFrames)
        {
            if (requiredFrames <= _ptCap) return;
            int newCap = _ptCap;
            while (newCap < requiredFrames) newCap *= 2;
            int qDim = _owner._cfg.NumAttentionHeads * _owner._cfg.HeadDim;
            for (int l = 0; l < _ptKCache.Length; l++)
            {
                var nk = new float[newCap * qDim];
                var nv = new float[newCap * qDim];
                Array.Copy(_ptKCache[l], 0, nk, 0, _ptPosOffset * qDim);
                Array.Copy(_ptVCache[l], 0, nv, 0, _ptPosOffset * qDim);
                _ptKCache[l] = nk;
                _ptVCache[l] = nv;
            }
            _ptCap = newCap;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _gpuState?.Dispose();
            _metalState?.Dispose();
        }
    }

    private float[] RunPreTransformerStateful(float[] hiddenCt, int T, float[][] kCaches, float[][] vCaches, int posOffset)
    {
        int latDim = _cfg.LatentDim;
        int dim = _cfg.HiddenSize;
        int ffnDim = _cfg.IntermediateSize;
        int nHeads = _cfg.NumAttentionHeads;
        int headDim = _cfg.HeadDim;
        int qDim = nHeads * headDim;
        int window = _cfg.SlidingWindow;
        float eps = _cfg.RmsNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);

        var inTc = new float[T * latDim];
        Qwen3TtsOps.TransposeCtoT(hiddenCt, inTc, latDim, T);

        var x = new float[T * dim];
        KittenTensorOps.BatchLinear(inTc, _ptInputProjW, _ptInputProjB, x, T, latDim, dim);

        var normed = new float[T * dim];
        var q = new float[T * qDim];
        var k = new float[T * qDim];
        var v = new float[T * qDim];
        var attnCtx = new float[T * qDim];
        var projOut = new float[T * dim];
        var gate = new float[T * ffnDim];
        var up = new float[T * ffnDim];

        fixed (float* pX = x, pN = normed, pQ = q, pK = k, pV = v, pAC = attnCtx, pPO = projOut, pG = gate, pU = up)
        {
            for (int l = 0; l < _ptLayers.Length; l++)
            {
                PreTransformerLayer layer = _ptLayers[l];
                Qwen3TtsOps.RmsNormBatch(pX, layer.InputNorm, pN, T, dim, eps);

                KittenTensorOps.BatchLinear(normed, layer.QProj, ReadOnlySpan<float>.Empty, q, T, dim, qDim);
                KittenTensorOps.BatchLinear(normed, layer.KProj, ReadOnlySpan<float>.Empty, k, T, dim, qDim);
                KittenTensorOps.BatchLinear(normed, layer.VProj, ReadOnlySpan<float>.Empty, v, T, dim, qDim);

                fixed (float* pKC = kCaches[l], pVC = vCaches[l])
                {
                    for (int t = 0; t < T; t++)
                    {
                        int gPos = posOffset + t;
                        if (gPos * (headDim / 2) + (headDim / 2) <= _ptRopeCos.Length)
                        {
                            Qwen3TtsOps.ApplyRoPEInPlace(pQ + t * qDim, nHeads, headDim, gPos, _ptRopeCos, _ptRopeSin);
                            Qwen3TtsOps.ApplyRoPEInPlace(pK + t * qDim, nHeads, headDim, gPos, _ptRopeCos, _ptRopeSin);
                        }
                        else
                        {
                            Qwen3TtsOps.ApplyRoPEOnDemand(pQ + t * qDim, nHeads, headDim, gPos, _cfg.RopeTheta);
                            Qwen3TtsOps.ApplyRoPEOnDemand(pK + t * qDim, nHeads, headDim, gPos, _cfg.RopeTheta);
                        }
                        Buffer.MemoryCopy(pK + t * qDim, pKC + (nint)gPos * qDim, qDim * sizeof(float), qDim * sizeof(float));
                        Buffer.MemoryCopy(pV + t * qDim, pVC + (nint)gPos * qDim, qDim * sizeof(float), qDim * sizeof(float));
                    }

                    float* qPtr = pQ, kcPtr = pKC, vcPtr = pVC, acPtr = pAC;
                    Parallel.For(0, T, t =>
                    {
                        int gPos = posOffset + t;
                        int startJ = window > 0 ? Math.Max(0, gPos - window + 1) : 0;
                        int spanLen = gPos - startJ + 1;
                        Span<float> scores = spanLen <= 256 ? stackalloc float[spanLen] : new float[spanLen];

                        for (int h = 0; h < nHeads; h++)
                        {
                            int hOff = h * headDim;
                            float* qh = qPtr + t * qDim + hOff;
                            float maxS = float.NegativeInfinity;
                            for (int idx = 0; idx < spanLen; idx++)
                            {
                                float s = KittenTensorOps.DotPtr(qh, kcPtr + (nint)(startJ + idx) * qDim + hOff, headDim) * scale;
                                scores[idx] = s;
                                if (s > maxS) maxS = s;
                            }

                            double sumE = 0.0;
                            for (int idx = 0; idx < spanLen; idx++)
                            {
                                float e = MathF.Exp(scores[idx] - maxS);
                                scores[idx] = e;
                                sumE += e;
                            }
                            float invSum = (float)(1.0 / Math.Max(sumE, 1e-12));

                            float* outH = acPtr + t * qDim + hOff;
                            for (int d = 0; d < headDim; d++) outH[d] = 0f;
                            for (int idx = 0; idx < spanLen; idx++)
                            {
                                float w = scores[idx] * invSum;
                                float* vh = vcPtr + (nint)(startJ + idx) * qDim + hOff;
                                for (int d = 0; d < headDim; d++) outH[d] += w * vh[d];
                            }
                        }
                    });
                }

                KittenTensorOps.BatchLinear(attnCtx, layer.OProj, ReadOnlySpan<float>.Empty, projOut, T, qDim, dim);
                for (int t = 0; t < T; t++)
                    Qwen3TtsOps.ScaleAddInPlace(pX + t * dim, pPO + t * dim, layer.AttnScale, dim);

                Qwen3TtsOps.RmsNormBatch(pX, layer.PostAttnNorm, pN, T, dim, eps);
                KittenTensorOps.BatchLinear(normed, layer.GateProj, ReadOnlySpan<float>.Empty, gate, T, dim, ffnDim);
                KittenTensorOps.BatchLinear(normed, layer.UpProj, ReadOnlySpan<float>.Empty, up, T, dim, ffnDim);
                int totalFfn = T * ffnDim;
                for (int i = 0; i < totalFfn; i++)
                    pG[i] = Qwen3TtsOps.SiLU(pG[i]) * pU[i];

                KittenTensorOps.BatchLinear(gate, layer.DownProj, ReadOnlySpan<float>.Empty, projOut, T, ffnDim, dim);
                for (int t = 0; t < T; t++)
                    Qwen3TtsOps.ScaleAddInPlace(pX + t * dim, pPO + t * dim, layer.MlpScale, dim);
            }

            Qwen3TtsOps.RmsNormBatch(pX, _ptNormW, pN, T, dim, eps);
        }

        var outTc = new float[T * latDim];
        KittenTensorOps.BatchLinear(normed, _ptOutputProjW, _ptOutputProjB, outTc, T, dim, latDim);
        var outCt = new float[T * latDim];
        Qwen3TtsOps.TransposeTtoC(outTc, outCt, latDim, T);
        return outCt;
    }

    private static float[] RunConvNeXtBlockStateful(float[] inputCt, UpsampleStage st, int dim, int length, float[] dwHist)
    {
        float[] dw = Qwen3TtsOps.CausalConv1DStateful(
            inputCt, dwHist, st.DwConvW, st.DwConvB, dim, dim, length,
            kernelSize: 7, dilation: 1, groups: dim);
        return RunConvNeXtTail(inputCt, dw, st, dim, length);
    }

    private static float[] RunConvNeXtTail(float[] inputCt, float[] dw, UpsampleStage st, int dim, int length)
    {
        var tc = new float[length * dim];
        Qwen3TtsOps.TransposeCtoT(dw, tc, dim, length);

        fixed (float* pTc = tc, pNW = st.NormW, pNB = st.NormB)
        {
            for (int t = 0; t < length; t++)
            {
                float* row = pTc + (nint)t * dim;
                Qwen3TtsOps.LayerNorm(row, pNW, pNB, row, dim, 1e-6f);
            }
        }

        int midDim = st.PwConv1B.Length;
        var mid = new float[length * midDim];
        KittenTensorOps.BatchLinear(tc, st.PwConv1W, st.PwConv1B, mid, length, dim, midDim);
        for (int i = 0; i < mid.Length; i++)
            mid[i] = Qwen3TtsOps.GeluExact(mid[i]);

        KittenTensorOps.BatchLinear(mid, st.PwConv2W, st.PwConv2B, tc, length, midDim, dim);
        for (int t = 0; t < length; t++)
        {
            int off = t * dim;
            for (int c = 0; c < dim; c++)
                tc[off + c] *= st.Gamma[c];
        }

        var outCt = new float[inputCt.Length];
        Qwen3TtsOps.TransposeTtoC(tc, outCt, dim, length);
        for (int i = 0; i < outCt.Length; i++)
            outCt[i] += inputCt[i];
        return outCt;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _gpuDecoder?.Dispose();
            _metalDecoder?.Dispose();
            _weights.Dispose();
        }
    }
}
