namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Runtime.CompilerServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// 5-layer GQA Code Predictor expanding each Talker primary code (<c>code_0</c>) and hidden state
/// into residual acoustic codes <c>code_1..code_15</c> (plus the summed 2048-dim embedding for the next Talker step).
/// </summary>
internal sealed unsafe class Qwen3CodePredictor : IDisposable
{
    private readonly Qwen3CodePredictorConfig _cfg;
    private readonly Qwen3WeightContext _weights;
    private readonly Qwen3GpuTransformerRunner? _gpuRunner;
    private readonly Qwen3MetalTransformerRunner? _metalRunner;
    private readonly Qwen3MetalTransformerRunner.MetalLinear _metalSmallToMtp;
    private readonly Qwen3MetalTransformerRunner.MetalLinear[]? _metalLmHeads;
    private readonly MetalBufferSlice _metalMtpInput0;
    private readonly MetalBufferSlice _metalMtpInput1;
    private readonly IntPtr _dMtpInput;
    private readonly IntPtr[] _stepGraphs;
    private readonly int _talkerHiddenDim;
    private readonly int _numSteps; // num_code_groups - 1 = 15
    private bool _disposed;

    private readonly Qwen3LinearWeight _smallToMtp;
    private readonly LayerWeights[] _layers;
    private readonly float[] _finalNorm;
    private readonly Qwen3RawEmbedding[] _codecEmbeddings;
    private readonly Qwen3LinearWeight[] _lmHeads;

    private readonly float[] _ropeCos;
    private readonly float[] _ropeSin;

    // Tiny per-frame KV cache (max seqLen = 2 + 15 = 17)
    private const int MaxCacheLen = 32;
    private readonly float[][] _kCache;
    private readonly float[][] _vCache;

    // Reusable scratch buffers
    private readonly float[] _projBuf;
    private readonly float[] _normBuf;
    private readonly float[] _qBuf;
    private readonly float[] _kBuf;
    private readonly float[] _vBuf;
    private readonly float[] _attnBuf;
    private readonly float[] _outBuf;
    private readonly float[] _gateBuf;
    private readonly float[] _upBuf;
    private readonly float[] _logitsBuf;
    private readonly float[] _embScratch;

    private sealed class LayerWeights
    {
        public required float[] InputNorm;
        public required Qwen3LinearWeight QProj;
        public required Qwen3LinearWeight KProj;
        public required Qwen3LinearWeight VProj;
        public required float[] QNorm;
        public required float[] KNorm;
        public required Qwen3LinearWeight OProj;
        public required float[] PostAttnNorm;
        public required Qwen3LinearWeight GateProj;
        public required Qwen3LinearWeight UpProj;
        public required Qwen3LinearWeight DownProj;
    }

    public Qwen3CodePredictor(
        Qwen3WeightContext weights,
        Qwen3CodePredictorConfig cfg,
        int talkerHiddenDim,
        MetalContext? metalCtx = null,
        MetalInferenceKernels? metalKernels = null)
    {
        _weights = weights;
        _cfg = cfg;
        _talkerHiddenDim = talkerHiddenDim;
        _numSteps = cfg.NumCodeGroups - 1;

        const string Base = "talker.code_predictor";
        _smallToMtp = weights.LoadLinear($"{Base}.small_to_mtp_projection.weight", $"{Base}.small_to_mtp_projection.bias");
        _finalNorm = weights.ReadFloatArray($"{Base}.model.norm.weight");

        _layers = new LayerWeights[cfg.NumHiddenLayers];
        _kCache = new float[cfg.NumHiddenLayers][];
        _vCache = new float[cfg.NumHiddenLayers][];
        int kvDim = cfg.NumKeyValueHeads * cfg.HeadDim;
        int qDim = cfg.NumAttentionHeads * cfg.HeadDim;

        for (int i = 0; i < cfg.NumHiddenLayers; i++)
        {
            string lp = $"{Base}.model.layers.{i}";
            _layers[i] = new LayerWeights
            {
                InputNorm = weights.ReadFloatArray($"{lp}.input_layernorm.weight"),
                QProj = weights.LoadLinear($"{lp}.self_attn.q_proj.weight"),
                KProj = weights.LoadLinear($"{lp}.self_attn.k_proj.weight"),
                VProj = weights.LoadLinear($"{lp}.self_attn.v_proj.weight"),
                QNorm = weights.ReadFloatArray($"{lp}.self_attn.q_norm.weight"),
                KNorm = weights.ReadFloatArray($"{lp}.self_attn.k_norm.weight"),
                OProj = weights.LoadLinear($"{lp}.self_attn.o_proj.weight"),
                PostAttnNorm = weights.ReadFloatArray($"{lp}.post_attention_layernorm.weight"),
                GateProj = weights.LoadLinear($"{lp}.mlp.gate_proj.weight"),
                UpProj = weights.LoadLinear($"{lp}.mlp.up_proj.weight"),
                DownProj = weights.LoadLinear($"{lp}.mlp.down_proj.weight")
            };
            _kCache[i] = new float[MaxCacheLen * kvDim];
            _vCache[i] = new float[MaxCacheLen * kvDim];
        }

        _codecEmbeddings = new Qwen3RawEmbedding[_numSteps];
        _lmHeads = new Qwen3LinearWeight[_numSteps];
        for (int i = 0; i < _numSteps; i++)
        {
            _codecEmbeddings[i] = weights.GetRawEmbedding($"{Base}.model.codec_embedding.{i}.weight");
            _lmHeads[i] = weights.LoadLinear($"{Base}.lm_head.{i}.weight");
        }

        (_ropeCos, _ropeSin) = Qwen3TtsOps.BuildRopeTable(MaxCacheLen, cfg.HeadDim, cfg.RopeTheta);

        _projBuf = new float[2 * cfg.HiddenSize];
        _normBuf = new float[2 * cfg.HiddenSize];
        _qBuf = new float[2 * qDim];
        _kBuf = new float[2 * kvDim];
        _vBuf = new float[2 * kvDim];
        _attnBuf = new float[2 * qDim];
        _outBuf = new float[2 * cfg.HiddenSize];
        _gateBuf = new float[2 * cfg.IntermediateSize];
        _upBuf = new float[2 * cfg.IntermediateSize];
        _logitsBuf = new float[cfg.VocabSize];
        _embScratch = new float[2 * talkerHiddenDim];
        _stepGraphs = new IntPtr[_numSteps];

        if (weights.Gpu != null && _smallToMtp.GpuWeightPtr != IntPtr.Zero)
        {
            var layerNorms = new (float[], float[], float[], float[])[cfg.NumHiddenLayers];
            for (int i = 0; i < cfg.NumHiddenLayers; i++)
                layerNorms[i] = (_layers[i].InputNorm, _layers[i].QNorm, _layers[i].KNorm, _layers[i].PostAttnNorm);

            var runner = new Qwen3GpuTransformerRunner(
                weights.Gpu,
                cfg.NumHiddenLayers,
                cfg.HiddenSize,
                cfg.NumAttentionHeads,
                cfg.NumKeyValueHeads,
                cfg.HeadDim,
                cfg.IntermediateSize,
                MaxCacheLen,
                cfg.VocabSize,
                cfg.RmsNormEps,
                cfg.RopeTheta,
                _finalNorm,
                layerNorms);

            if (runner.IsAvailable)
            {
                _gpuRunner = runner;
                _dMtpInput = weights.Gpu.AllocateDevice(checked((nuint)(2L * talkerHiddenDim * sizeof(float))));
            }
            else
            {
                runner.Dispose();
            }
        }
        else if (metalCtx != null && metalKernels != null && Qwen3MetalTransformerRunner.CanUploadLinear(_smallToMtp))
        {
            var mLayers = new (float[], float[], float[], float[],
                Qwen3LinearWeight, Qwen3LinearWeight, Qwen3LinearWeight, Qwen3LinearWeight,
                Qwen3LinearWeight, Qwen3LinearWeight, Qwen3LinearWeight)[cfg.NumHiddenLayers];
            bool allOk = true;
            for (int i = 0; i < cfg.NumHiddenLayers; i++)
            {
                var lw = _layers[i];
                if (!Qwen3MetalTransformerRunner.CanUploadLinear(lw.QProj) ||
                    !Qwen3MetalTransformerRunner.CanUploadLinear(lw.KProj) ||
                    !Qwen3MetalTransformerRunner.CanUploadLinear(lw.VProj) ||
                    !Qwen3MetalTransformerRunner.CanUploadLinear(lw.OProj) ||
                    !Qwen3MetalTransformerRunner.CanUploadLinear(lw.GateProj) ||
                    !Qwen3MetalTransformerRunner.CanUploadLinear(lw.UpProj) ||
                    !Qwen3MetalTransformerRunner.CanUploadLinear(lw.DownProj))
                {
                    allOk = false;
                    break;
                }
                mLayers[i] = (lw.InputNorm, lw.QNorm, lw.KNorm, lw.PostAttnNorm,
                    lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj);
            }
            for (int i = 0; i < _numSteps && allOk; i++)
                allOk &= Qwen3MetalTransformerRunner.CanUploadLinear(_lmHeads[i]);

            if (allOk)
            {
                var mRunner = new Qwen3MetalTransformerRunner(
                    metalCtx, metalKernels,
                    cfg.NumHiddenLayers, cfg.HiddenSize,
                    cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.IntermediateSize,
                    MaxCacheLen, cfg.VocabSize, cfg.RmsNormEps, cfg.RopeTheta,
                    _finalNorm, mLayers);
                _metalSmallToMtp = mRunner.UploadLinear(_smallToMtp);
                _metalLmHeads = new Qwen3MetalTransformerRunner.MetalLinear[_numSteps];
                for (int i = 0; i < _numSteps; i++)
                    _metalLmHeads[i] = mRunner.UploadLinear(_lmHeads[i]);
                _metalMtpInput0 = mRunner.AllocateScratchSlice(checked((nuint)(talkerHiddenDim * sizeof(float))));
                _metalMtpInput1 = mRunner.AllocateScratchSlice(checked((nuint)(talkerHiddenDim * sizeof(float))));
                _metalRunner = mRunner;
            }
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        if (_dMtpInput != IntPtr.Zero && _weights.Gpu != null)
            _weights.Gpu.FreeDevice(_dMtpInput);
        _gpuRunner?.Dispose();
        _metalRunner?.Dispose();
    }

    /// <summary>
    /// Predicts residual codes <c>outCodes[1..numSteps]</c> and accumulates all 16 codec embeddings
    /// into <paramref name="sumCodecEmbed"/> (initialized with <c>code_0</c> embedding).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void PredictFrame(
        float* pastHidden,
        float* code0Embed,
        int[] outCodes,
        float* sumCodecEmbed,
        bool doSample,
        int topK,
        float topP,
        float temperature,
        Random rng)
    {
        // Initialize sumCodecEmbed with code_0 embedding (2048-dim Talker space).
        Buffer.MemoryCopy(code0Embed, sumCodecEmbed, _talkerHiddenDim * sizeof(float), _talkerHiddenDim * sizeof(float));

        fixed (float* pEmb = _embScratch, pProj = _projBuf, pLogits = _logitsBuf, pNorm = _finalNorm)
        {
            if (_gpuRunner != null)
            {
                nuint embBytes = checked((nuint)(_talkerHiddenDim * sizeof(float)));
                nuint logitBytes = checked((nuint)(_cfg.VocabSize * sizeof(float)));
                IntPtr dMtp0 = _dMtpInput;
                IntPtr dMtp1 = _dMtpInput + (nint)embBytes;

                // Step 0: [pastHidden (pos=0), code0Embed (pos=1)] -> lm_head[0] (single captured graph replay!)
                if (_gpuRunner.GraphsEnabled)
                {
                    if (_stepGraphs[0] == IntPtr.Zero)
                    {
                        _stepGraphs[0] = _gpuRunner.CaptureGraph(s =>
                        {
                            _gpuRunner.EnqueueProject(_smallToMtp, dMtp0, _gpuRunner.DeviceXPointer, s);
                            for (int l = 0; l < _layers.Length; l++)
                            {
                                LayerWeights lw = _layers[l];
                                _gpuRunner.RunLayer(l, 0, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj, s, useDevicePos: false);
                            }
                            _gpuRunner.EnqueueProject(_smallToMtp, dMtp1, _gpuRunner.DeviceXPointer, s);
                            for (int l = 0; l < _layers.Length; l++)
                            {
                                LayerWeights lw = _layers[l];
                                _gpuRunner.RunLayer(l, 1, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj, s, useDevicePos: false);
                            }
                            _gpuRunner.EnqueueFinalNormAndHead(_lmHeads[0], s);
                        }, "code_pred_step0");
                    }

                    if (_stepGraphs[0] != IntPtr.Zero)
                    {
                        _gpuRunner.AsyncCopyToDevice(dMtp0, pastHidden, embBytes);
                        _gpuRunner.AsyncCopyToDevice(dMtp1, code0Embed, embBytes);
                        _gpuRunner.LaunchGraph(_stepGraphs[0], "code_pred_step0");
                        _gpuRunner.AsyncCopyToHostAndSync(pLogits, _gpuRunner.DeviceLogitsPointer, logitBytes);

                        int ggCode = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
                        outCodes[1] = ggCode;

                        var e0gg = _codecEmbeddings[0];
                        Qwen3WeightContext.LookupEmbeddingRow(e0gg.Ptr, e0gg.Type, ggCode, _talkerHiddenDim, pEmb);
                        Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);

                        for (int g = 1; g < _numSteps; g++)
                        {
                            int stepIdx = g;
                            int pos = g + 1;
                            if (_stepGraphs[stepIdx] == IntPtr.Zero)
                            {
                                _stepGraphs[stepIdx] = _gpuRunner.CaptureGraph(s =>
                                {
                                    _gpuRunner.EnqueueProject(_smallToMtp, dMtp0, _gpuRunner.DeviceXPointer, s);
                                    for (int l = 0; l < _layers.Length; l++)
                                    {
                                        LayerWeights lw = _layers[l];
                                        _gpuRunner.RunLayer(l, pos, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj, s, useDevicePos: false);
                                    }
                                    _gpuRunner.EnqueueFinalNormAndHead(_lmHeads[stepIdx], s);
                                }, $"code_pred_step{stepIdx}");
                            }

                            if (_stepGraphs[stepIdx] != IntPtr.Zero)
                            {
                                _gpuRunner.AsyncCopyToDevice(dMtp0, pEmb, embBytes);
                                _gpuRunner.LaunchGraph(_stepGraphs[stepIdx], $"code_pred_step{stepIdx}");
                                _gpuRunner.AsyncCopyToHostAndSync(pLogits, _gpuRunner.DeviceLogitsPointer, logitBytes);
                            }
                            else
                            {
                                _gpuRunner.ProjectToDevice(_smallToMtp, pEmb, _dMtpInput, _gpuRunner.DeviceXPointer);
                                for (int l = 0; l < _layers.Length; l++)
                                {
                                    LayerWeights lw = _layers[l];
                                    _gpuRunner.RunLayer(l, pos, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj);
                                }
                                _gpuRunner.RunFinalNormAndHead(_lmHeads[stepIdx], pLogits);
                            }

                            ggCode = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
                            outCodes[g + 1] = ggCode;

                            var eg = _codecEmbeddings[g];
                            Qwen3WeightContext.LookupEmbeddingRow(eg.Ptr, eg.Type, ggCode, _talkerHiddenDim, pEmb);
                            Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);
                        }
                        return;
                    }
                }

                // Eager GPU-resident fallback (when graphs are disabled or unavailable)
                _gpuRunner.ProjectToDevice(_smallToMtp, pastHidden, _dMtpInput, _gpuRunner.DeviceXPointer);
                for (int l = 0; l < _layers.Length; l++)
                {
                    LayerWeights lw = _layers[l];
                    _gpuRunner.RunLayer(l, 0, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj);
                }

                _gpuRunner.ProjectToDevice(_smallToMtp, code0Embed, _dMtpInput, _gpuRunner.DeviceXPointer);
                for (int l = 0; l < _layers.Length; l++)
                {
                    LayerWeights lw = _layers[l];
                    _gpuRunner.RunLayer(l, 1, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj);
                }
                _gpuRunner.RunFinalNormAndHead(_lmHeads[0], pLogits);

                int gCode = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
                outCodes[1] = gCode;

                var e0g = _codecEmbeddings[0];
                Qwen3WeightContext.LookupEmbeddingRow(e0g.Ptr, e0g.Type, gCode, _talkerHiddenDim, pEmb);
                Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);

                for (int g = 1; g < _numSteps; g++)
                {
                    _gpuRunner.ProjectToDevice(_smallToMtp, pEmb, _dMtpInput, _gpuRunner.DeviceXPointer);
                    int pos = g + 1;
                    for (int l = 0; l < _layers.Length; l++)
                    {
                        LayerWeights lw = _layers[l];
                        _gpuRunner.RunLayer(l, pos, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj);
                    }
                    _gpuRunner.RunFinalNormAndHead(_lmHeads[g], pLogits);

                    gCode = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
                    outCodes[g + 1] = gCode;

                    var eg = _codecEmbeddings[g];
                    Qwen3WeightContext.LookupEmbeddingRow(eg.Ptr, eg.Type, gCode, _talkerHiddenDim, pEmb);
                    Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);
                }
                return;
            }

            if (_metalRunner != null && _metalLmHeads != null)
            {
                // Single MTLCommandBuffer per step on Apple Silicon zero-copy UMA.
                _metalRunner.WriteSlice(_metalMtpInput0, pastHidden, _talkerHiddenDim);
                _metalRunner.WriteSlice(_metalMtpInput1, code0Embed, _talkerHiddenDim);
                _metalRunner.BeginBatch();
                try
                {
                    _metalRunner.EncodeProject(_metalSmallToMtp, _metalMtpInput0, _metalRunner.DeviceX);
                    _metalRunner.EncodeAllLayers(0);
                    _metalRunner.EncodeProject(_metalSmallToMtp, _metalMtpInput1, _metalRunner.DeviceX);
                    _metalRunner.EncodeAllLayers(1);
                    _metalRunner.EncodeFinalNormAndHead(_metalLmHeads[0]);
                    _metalRunner.EndBatchAndWait();
                }
                catch
                {
                    _metalRunner.CancelBatch();
                    throw;
                }
                _metalRunner.ReadLogitsAndPastHidden(_cfg.VocabSize, pLogits);

                int mCode = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
                outCodes[1] = mCode;
                var me0 = _codecEmbeddings[0];
                Qwen3WeightContext.LookupEmbeddingRow(me0.Ptr, me0.Type, mCode, _talkerHiddenDim, pEmb);
                Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);

                for (int g = 1; g < _numSteps; g++)
                {
                    _metalRunner.WriteSlice(_metalMtpInput0, pEmb, _talkerHiddenDim);
                    _metalRunner.BeginBatch();
                    try
                    {
                        _metalRunner.EncodeProject(_metalSmallToMtp, _metalMtpInput0, _metalRunner.DeviceX);
                        _metalRunner.EncodeAllLayers(g + 1);
                        _metalRunner.EncodeFinalNormAndHead(_metalLmHeads[g]);
                        _metalRunner.EndBatchAndWait();
                    }
                    catch
                    {
                        _metalRunner.CancelBatch();
                        throw;
                    }
                    _metalRunner.ReadLogitsAndPastHidden(_cfg.VocabSize, pLogits);

                    mCode = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
                    outCodes[g + 1] = mCode;
                    var meg = _codecEmbeddings[g];
                    Qwen3WeightContext.LookupEmbeddingRow(meg.Ptr, meg.Type, mCode, _talkerHiddenDim, pEmb);
                    Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);
                }
                return;
            }

            // Step 0 prefill: [pastHidden, code0Embed] -> small_to_mtp_projection -> [2, cpHidden]
            Buffer.MemoryCopy(pastHidden, pEmb, _talkerHiddenDim * sizeof(float), _talkerHiddenDim * sizeof(float));
            Buffer.MemoryCopy(code0Embed, pEmb + _talkerHiddenDim, _talkerHiddenDim * sizeof(float), _talkerHiddenDim * sizeof(float));
            _weights.LinearForward(_smallToMtp, pEmb, pProj, batchSize: 2);

            ForwardLayers(pProj, seqLen: 2, startPos: 0);

            // Last token hidden state (position 1) -> final norm -> lm_head[0]
            float* lastHidden = pProj + _cfg.HiddenSize;
            Qwen3TtsOps.RmsNorm(lastHidden, pNorm, lastHidden, _cfg.HiddenSize, _cfg.RmsNormEps);
            _weights.LinearForward(_lmHeads[0], lastHidden, pLogits, batchSize: 1);

            int code = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
            outCodes[1] = code;

            // Accumulate codec_embedding[0][code_1]
            var e0 = _codecEmbeddings[0];
            Qwen3WeightContext.LookupEmbeddingRow(e0.Ptr, e0.Type, code, _talkerHiddenDim, pEmb);
            Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);

            // Steps g = 1 .. _numSteps - 1 (generating codes[2..15])
            for (int g = 1; g < _numSteps; g++)
            {
                _weights.LinearForward(_smallToMtp, pEmb, pProj, batchSize: 1);
                ForwardLayers(pProj, seqLen: 1, startPos: g + 1);

                Qwen3TtsOps.RmsNorm(pProj, pNorm, pProj, _cfg.HiddenSize, _cfg.RmsNormEps);
                _weights.LinearForward(_lmHeads[g], pProj, pLogits, batchSize: 1);

                code = Qwen3TtsOps.SampleToken(_logitsBuf, doSample, topK, topP, temperature, rng);
                outCodes[g + 1] = code;

                var eg = _codecEmbeddings[g];
                Qwen3WeightContext.LookupEmbeddingRow(eg.Ptr, eg.Type, code, _talkerHiddenDim, pEmb);
                Qwen3TtsOps.AddInPlace(sumCodecEmbed, pEmb, _talkerHiddenDim);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ForwardLayers(float* x, int seqLen, int startPos)
    {
        int dim = _cfg.HiddenSize;
        int nQ = _cfg.NumAttentionHeads;
        int nKv = _cfg.NumKeyValueHeads;
        int headDim = _cfg.HeadDim;
        int qDim = nQ * headDim;
        int kvDim = nKv * headDim;
        int groupSize = nQ / nKv;
        int ffnDim = _cfg.IntermediateSize;
        float eps = _cfg.RmsNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);

        Span<float> scoresBuf = stackalloc float[MaxCacheLen];
        fixed (float* pN = _normBuf, pQ = _qBuf, pK = _kBuf, pV = _vBuf, pA = _attnBuf, pO = _outBuf, pG = _gateBuf, pU = _upBuf)
        {
            for (int l = 0; l < _layers.Length; l++)
            {
                LayerWeights lw = _layers[l];
                Qwen3TtsOps.RmsNormBatch(x, lw.InputNorm, pN, seqLen, dim, eps);
                _weights.LinearForwardTriple(lw.QProj, pQ, lw.KProj, pK, lw.VProj, pV, pN, seqLen);

                fixed (float* pQn = lw.QNorm, pKn = lw.KNorm, pKCache = _kCache[l], pVCache = _vCache[l])
                {
                    for (int s = 0; s < seqLen; s++)
                    {
                        int pos = startPos + s;
                        float* qs = pQ + s * qDim;
                        float* ks = pK + s * kvDim;
                        float* vs = pV + s * kvDim;

                        // Per-head QK RMSNorm BEFORE RoPE (critical for Qwen3!)
                        for (int h = 0; h < nQ; h++)
                            Qwen3TtsOps.RmsNorm(qs + h * headDim, pQn, qs + h * headDim, headDim, eps);
                        for (int h = 0; h < nKv; h++)
                            Qwen3TtsOps.RmsNorm(ks + h * headDim, pKn, ks + h * headDim, headDim, eps);

                        Qwen3TtsOps.ApplyRoPEInPlace(qs, nQ, headDim, pos, _ropeCos, _ropeSin);
                        Qwen3TtsOps.ApplyRoPEInPlace(ks, nKv, headDim, pos, _ropeCos, _ropeSin);

                        Buffer.MemoryCopy(ks, pKCache + pos * kvDim, kvDim * sizeof(float), kvDim * sizeof(float));
                        Buffer.MemoryCopy(vs, pVCache + pos * kvDim, kvDim * sizeof(float), kvDim * sizeof(float));

                        // Causal GQA attention over [0..pos]
                        int totalLen = pos + 1;
                        Span<float> scores = scoresBuf[..totalLen];
                        for (int h = 0; h < nQ; h++)
                        {
                            int kvh = h / groupSize;
                            float* qh = qs + h * headDim;
                            float maxS = float.NegativeInfinity;
                            for (int j = 0; j < totalLen; j++)
                            {
                                float sc = KittenTensorOps.DotPtr(qh, pKCache + j * kvDim + kvh * headDim, headDim) * scale;
                                scores[j] = sc;
                                if (sc > maxS) maxS = sc;
                            }
                            float sumE = 0f;
                            for (int j = 0; j < totalLen; j++)
                            {
                                float e = MathF.Exp(scores[j] - maxS);
                                scores[j] = e;
                                sumE += e;
                            }
                            float inv = 1.0f / Math.Max(sumE, 1e-12f);

                            float* outH = pA + s * qDim + h * headDim;
                            for (int d = 0; d < headDim; d++)
                                outH[d] = 0f;
                            for (int j = 0; j < totalLen; j++)
                            {
                                float w = scores[j] * inv;
                                float* vh = pVCache + j * kvDim + kvh * headDim;
                                for (int d = 0; d < headDim; d++)
                                    outH[d] += w * vh[d];
                            }
                        }
                    }
                }

                _weights.LinearForward(lw.OProj, pA, pO, seqLen);
                Qwen3TtsOps.AddInPlace(x, pO, seqLen * dim);

                // SwiGLU MLP
                Qwen3TtsOps.RmsNormBatch(x, lw.PostAttnNorm, pN, seqLen, dim, eps);
                _weights.LinearForwardPair(lw.GateProj, pG, lw.UpProj, pU, pN, seqLen);
                int ffnTotal = seqLen * ffnDim;
                for (int i = 0; i < ffnTotal; i++)
                    pG[i] = Qwen3TtsOps.SiLU(pG[i]) * pU[i];

                _weights.LinearForward(lw.DownProj, pG, pO, seqLen);
                Qwen3TtsOps.AddInPlace(x, pO, seqLen * dim);
            }
        }
    }
}
