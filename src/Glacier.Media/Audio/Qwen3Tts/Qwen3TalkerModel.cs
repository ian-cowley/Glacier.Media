namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// 28-layer Qwen3 GQA Talker autoregressive speech-LLM producing 12.5 Hz discrete codec frames
/// <c>[16, T]</c> from text tokens, optional VoiceDesign <c>instructions</c>, and optional CustomVoice speaker ID.
/// </summary>
public sealed unsafe class Qwen3TalkerModel : IDisposable
{
    private const int DefaultMaxCacheLen = 2048;

    private readonly Qwen3TtsConfig _cfg;
    private readonly Qwen3TalkerConfig _tc;
    private readonly SafetensorsFile _file;
    private readonly Qwen3WeightContext _weights;
    private readonly Qwen3CodePredictor _codePredictor;
    private readonly Qwen3GpuTransformerRunner? _gpuRunner;
    private readonly MetalContext? _metalCtx;
    private readonly MetalInferenceKernels? _metalKernels;
    private readonly Qwen3MetalTransformerRunner? _metalRunner;
    private readonly Qwen3MetalTransformerRunner.MetalLinear _metalCodecHead;
    private readonly Qwen3SpeakerEncoder? _speakerEncoder;

    // Embeddings (kept on zero-copy CPU mmap)
    private readonly byte* _textEmbPtr;
    private readonly GgufType _textEmbType;
    private readonly byte* _codecEmbPtr;
    private readonly GgufType _codecEmbType;

    // Text projection MLP: linear_fc1 -> SiLU -> linear_fc2
    private readonly Qwen3LinearWeight _textProjFc1;
    private readonly Qwen3LinearWeight _textProjFc2;

    // Talker Transformer layers + head
    private readonly LayerWeights[] _layers;
    private readonly float[] _finalNorm;
    private readonly Qwen3LinearWeight _codecHead;

    // KV Cache [numLayers][maxCacheLen * kvDim]
    private readonly float[][] _kCache;
    private readonly float[][] _vCache;
    private readonly float[] _ropeCos;
    private readonly float[] _ropeSin;

    // Suppress mask: [vocabSize - 1024 .. vocabSize) except codec_eos_token_id
    private readonly int[] _suppressTokens;
    private bool _disposed;

    public string ActiveBackend => _metalRunner != null
        ? (_weights.UseQ8_0 ? "Qwen3TtsMetalQ8_0" : "Qwen3TtsMetal")
        : _weights.ActiveBackend;
    public bool IsGpuActive => _weights.IsGpuActive || _metalRunner != null;
    public bool HasSpeakerEncoder => _speakerEncoder != null;
    public Qwen3SpeakerEncoder? SpeakerEncoder => _speakerEncoder;
    internal MetalContext? SharedMetalContext => _metalCtx;
    internal MetalInferenceKernels? SharedMetalKernels => _metalKernels;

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

    public Qwen3TalkerModel(
        string modelSafetensorsPath,
        Qwen3TtsConfig config,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        bool enableGpu = true)
    {
        ArgumentNullException.ThrowIfNull(config);
        _cfg = config;
        _tc = config.Talker;
        _file = SafetensorsFile.Open(modelSafetensorsPath);
        _weights = new Qwen3WeightContext(_file, devicePreference, enableGpu);

        try
        {
            var textEmb = _weights.GetRawEmbedding("talker.model.text_embedding.weight");
            _textEmbPtr = textEmb.Ptr;
            _textEmbType = textEmb.Type;

            var codecEmb = _weights.GetRawEmbedding("talker.model.codec_embedding.weight");
            _codecEmbPtr = codecEmb.Ptr;
            _codecEmbType = codecEmb.Type;

            _textProjFc1 = _weights.LoadLinear("talker.text_projection.linear_fc1.weight", "talker.text_projection.linear_fc1.bias");
            _textProjFc2 = _weights.LoadLinear("talker.text_projection.linear_fc2.weight", "talker.text_projection.linear_fc2.bias");
            _finalNorm = _weights.ReadFloatArray("talker.model.norm.weight");
            _codecHead = _weights.LoadLinear("talker.codec_head.weight");

            int kvDim = _tc.NumKeyValueHeads * _tc.HeadDim;
            _layers = new LayerWeights[_tc.NumHiddenLayers];
            _kCache = new float[_tc.NumHiddenLayers][];
            _vCache = new float[_tc.NumHiddenLayers][];

            for (int i = 0; i < _tc.NumHiddenLayers; i++)
            {
                string lp = $"talker.model.layers.{i}";
                _layers[i] = new LayerWeights
                {
                    InputNorm = _weights.ReadFloatArray($"{lp}.input_layernorm.weight"),
                    QProj = _weights.LoadLinear($"{lp}.self_attn.q_proj.weight"),
                    KProj = _weights.LoadLinear($"{lp}.self_attn.k_proj.weight"),
                    VProj = _weights.LoadLinear($"{lp}.self_attn.v_proj.weight"),
                    QNorm = _weights.ReadFloatArray($"{lp}.self_attn.q_norm.weight"),
                    KNorm = _weights.ReadFloatArray($"{lp}.self_attn.k_norm.weight"),
                    OProj = _weights.LoadLinear($"{lp}.self_attn.o_proj.weight"),
                    PostAttnNorm = _weights.ReadFloatArray($"{lp}.post_attention_layernorm.weight"),
                    GateProj = _weights.LoadLinear($"{lp}.mlp.gate_proj.weight"),
                    UpProj = _weights.LoadLinear($"{lp}.mlp.up_proj.weight"),
                    DownProj = _weights.LoadLinear($"{lp}.mlp.down_proj.weight")
                };
                _kCache[i] = new float[DefaultMaxCacheLen * kvDim];
                _vCache[i] = new float[DefaultMaxCacheLen * kvDim];
            }

            // On Apple Silicon macOS (no CUDA/HIP), create a shared Metal 3/4 zero-copy UMA context.
            if (_weights.Gpu == null && Qwen3MetalTransformerRunner.CanUploadLinear(_codecHead))
            {
                var sharedMetal = Qwen3MetalTransformerRunner.TryCreateShared(devicePreference);
                if (sharedMetal != null)
                {
                    _metalCtx = sharedMetal.Value.Context;
                    _metalKernels = sharedMetal.Value.Kernels;
                }
            }

            _codePredictor = new Qwen3CodePredictor(_weights, _tc.CodePredictor, _tc.HiddenSize, _metalCtx, _metalKernels);
            (_ropeCos, _ropeSin) = Qwen3TtsOps.BuildRopeTable(DefaultMaxCacheLen, _tc.HeadDim, _tc.RopeTheta);

            if (Qwen3SpeakerEncoder.HasSpeakerEncoder(_file))
                _speakerEncoder = new Qwen3SpeakerEncoder(_weights, _cfg.SpeakerEncoderDim);

            if (_weights.Gpu != null && _codecHead.GpuWeightPtr != IntPtr.Zero)
            {
                var layerNorms = new (float[], float[], float[], float[])[_tc.NumHiddenLayers];
                for (int i = 0; i < _tc.NumHiddenLayers; i++)
                    layerNorms[i] = (_layers[i].InputNorm, _layers[i].QNorm, _layers[i].KNorm, _layers[i].PostAttnNorm);

                var runner = new Qwen3GpuTransformerRunner(
                    _weights.Gpu,
                    _tc.NumHiddenLayers,
                    _tc.HiddenSize,
                    _tc.NumAttentionHeads,
                    _tc.NumKeyValueHeads,
                    _tc.HeadDim,
                    _tc.IntermediateSize,
                    Math.Min(DefaultMaxCacheLen, 1024),
                    _tc.VocabSize,
                    _tc.RmsNormEps,
                    _tc.RopeTheta,
                    _finalNorm,
                    layerNorms);

                if (runner.IsAvailable)
                    _gpuRunner = runner;
                else
                    runner.Dispose();
            }
            else if (_metalCtx != null && _metalKernels != null)
            {
                var mLayers = new (float[], float[], float[], float[],
                    Qwen3LinearWeight, Qwen3LinearWeight, Qwen3LinearWeight, Qwen3LinearWeight,
                    Qwen3LinearWeight, Qwen3LinearWeight, Qwen3LinearWeight)[_tc.NumHiddenLayers];
                bool allOk = true;
                for (int i = 0; i < _tc.NumHiddenLayers; i++)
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
                if (allOk)
                {
                    var mRunner = new Qwen3MetalTransformerRunner(
                        _metalCtx, _metalKernels,
                        _tc.NumHiddenLayers, _tc.HiddenSize,
                        _tc.NumAttentionHeads, _tc.NumKeyValueHeads, _tc.HeadDim, _tc.IntermediateSize,
                        Math.Min(DefaultMaxCacheLen, 1024), _tc.VocabSize, _tc.RmsNormEps, _tc.RopeTheta,
                        _finalNorm, mLayers);
                    _metalCodecHead = mRunner.UploadLinear(_codecHead);
                    _metalRunner = mRunner;
                }
            }

            int suppressStart = Math.Max(0, _tc.VocabSize - 1024);
            var supList = new List<int>(1024);
            for (int id = suppressStart; id < _tc.VocabSize; id++)
            {
                if (id != _tc.CodecEosTokenId)
                    supList.Add(id);
            }
            _suppressTokens = supList.ToArray();
        }
        catch
        {
            _codePredictor?.Dispose();
            _gpuRunner?.Dispose();
            _metalRunner?.Dispose();
            _metalKernels?.Dispose();
            _metalCtx?.Dispose();
            _weights.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Runs prompt prefill + autoregressive 12.5 Hz frame generation returning <c>codes[numCodeGroups, numFrames]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int[,] GenerateCodes(
        int[] assistantInputIds,
        int[]? instructIds,
        string? language = "english",
        string? speaker = null,
        float[]? speakerEmbed = null,
        int maxNewTokens = 512,
        bool? doSample = null,
        float? temperature = null,
        int? topK = null,
        float? topP = null,
        float? repetitionPenalty = null,
        Random? rng = null,
        CancellationToken cancellationToken = default)
        => GenerateCodesCore(
            assistantInputIds, instructIds, language, speaker, speakerEmbed,
            maxNewTokens, doSample, temperature, topK, topP, repetitionPenalty, rng,
            chunkFrames: 0, leftContextFrames: 0, onChunk: null,
            firstChunkFrames: 0,
            cancellationToken: cancellationToken);

    /// <summary>
    /// Runs prompt prefill + autoregressive 12.5 Hz frame generation while emitting overlapping chunks
    /// <c>(codesChunk, trimLeftFrames)</c> every <paramref name="chunkFrames"/> newly generated frames
    /// (with an optional smaller <paramref name="firstChunkFrames"/> for low-TTFA streaming)
    /// so <see cref="Qwen3SpeechDecoder"/> can decode on CPU in parallel with GPU Talker generation.
    /// </summary>
    public int[,] GenerateCodesStreaming(
        int[] assistantInputIds,
        int[]? instructIds,
        Action<int[,], int> onChunk,
        int chunkFrames = 32,
        int leftContextFrames = 8,
        string? language = "english",
        string? speaker = null,
        float[]? speakerEmbed = null,
        int maxNewTokens = 512,
        bool? doSample = null,
        float? temperature = null,
        int? topK = null,
        float? topP = null,
        float? repetitionPenalty = null,
        Random? rng = null,
        int firstChunkFrames = 0,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onChunk);
        return GenerateCodesCore(
            assistantInputIds, instructIds, language, speaker, speakerEmbed,
            maxNewTokens, doSample, temperature, topK, topP, repetitionPenalty, rng,
            chunkFrames: Math.Max(1, chunkFrames),
            leftContextFrames: Math.Max(0, leftContextFrames),
            onChunk: onChunk,
            firstChunkFrames: firstChunkFrames > 0 ? Math.Max(1, firstChunkFrames) : 0,
            cancellationToken: cancellationToken);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int[,] GenerateCodesCore(
        int[] assistantInputIds,
        int[]? instructIds,
        string? language,
        string? speaker,
        float[]? speakerEmbed,
        int maxNewTokens,
        bool? doSample,
        float? temperature,
        int? topK,
        float? topP,
        float? repetitionPenalty,
        Random? rng,
        int chunkFrames,
        int leftContextFrames,
        Action<int[,], int>? onChunk,
        int firstChunkFrames,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (assistantInputIds.Length < 9)
            throw new ArgumentException("assistantInputIds must include full <|im_start|>assistant\\n...<|im_end|>\\n<|im_start|>assistant\\n framing.", nameof(assistantInputIds));

        var gen = _cfg.Generation;
        bool useSample = doSample ?? gen.DoSample;
        float temp = temperature ?? gen.Temperature;
        int k = topK ?? gen.TopK;
        float p = topP ?? gen.TopP;
        float repPen = repetitionPenalty ?? gen.RepetitionPenalty;
        rng ??= new Random();

        int dim = _tc.HiddenSize;
        int numGroups = _tc.NumCodeGroups;

        // Build exact non-streaming prompt embeddings matching modeling_qwen3_tts.py L2076-2228.
        var promptList = BuildPromptEmbeddings(assistantInputIds, instructIds, language, speaker, speakerEmbed, out float[] ttsPadEmbed);
        int promptLen = promptList.Length / dim;
        int maxCacheCap = (_gpuRunner != null || _metalRunner != null) ? 1024 : DefaultMaxCacheLen;
        if (promptLen + 8 >= maxCacheCap)
            throw new InvalidOperationException($"Prompt length ({promptLen}) exceeds Talker KV cache capacity ({maxCacheCap}).");

        int maxFrames = Math.Clamp(maxNewTokens, 4, maxCacheCap - promptLen - 2);

        var pastHidden = new float[dim];
        var logits = new float[_tc.VocabSize];
        var code0Embed = new float[dim];
        var sumCodecEmbed = new float[dim];
        var nextEmbed = new float[dim];
        var frameCodes = new int[numGroups];
        var generatedFrames = new List<int[]>(Math.Min(maxFrames, 256));
        var seenCode0 = new HashSet<int>();
        int emittedFrames = 0;

        void EmitChunkIfReady(bool flush)
        {
            if (onChunk == null || chunkFrames <= 0)
                return;
            int count = generatedFrames.Count;
            int pending = count - emittedFrames;
            int needed = emittedFrames == 0 && firstChunkFrames > 0 ? firstChunkFrames : chunkFrames;
            if (pending <= 0 || (!flush && pending < needed))
                return;

            int ctx = Math.Min(leftContextFrames, emittedFrames);
            int subStart = emittedFrames - ctx;
            int subLen = count - subStart;
            var sub = new int[numGroups, subLen];
            for (int t = 0; t < subLen; t++)
            {
                int[] f = generatedFrames[subStart + t];
                for (int q = 0; q < numGroups; q++)
                    sub[q, t] = f[q];
            }
            emittedFrames = count;
            onChunk(sub, ctx);
        }

        fixed (float* pPast = pastHidden, pLogits = logits, pNorm = _finalNorm, pCode0Emb = code0Embed, pSumEmb = sumCodecEmbed, pNext = nextEmbed, pPad = ttsPadEmbed)
        {
            if (_gpuRunner != null)
            {
                // Fast zero-mid-layer-sync GPU-resident prefill via captured CUDA/HIP graph replay.
                fixed (float* pPrompt = promptList)
                {
                    for (int t = 0; t < promptLen; t++)
                    {
                        int tokPos = t;
                        bool isLast = t == promptLen - 1;
                        _gpuRunner.RunTalkerStepGraph(
                            pPrompt + (nint)t * dim,
                            tokPos,
                            wantHead: isLast,
                            _codecHead,
                            pLogits,
                            pPast,
                            (s, wantHead) =>
                            {
                                bool useDpos = s != IntPtr.Zero && _gpuRunner.GraphsEnabled;
                                for (int l = 0; l < _layers.Length; l++)
                                {
                                    LayerWeights lw = _layers[l];
                                    _gpuRunner.RunLayer(l, tokPos, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj, s, useDevicePos: useDpos);
                                }
                                if (wantHead)
                                    _gpuRunner.EnqueueFinalNormAndHead(_codecHead, s);
                            });
                    }
                }
            }
            else if (_metalRunner != null)
            {
                fixed (float* pPrompt = promptList)
                {
                    for (int t = 0; t < promptLen; t++)
                    {
                        bool isLast = t == promptLen - 1;
                        _metalRunner.RunStep(pPrompt + (nint)t * dim, t, isLast, _metalCodecHead, pLogits, pPast);
                    }
                }
            }
            else
            {
                var hiddenSeq = (float[])promptList.Clone();
                ForwardLayers(hiddenSeq, promptLen, startPos: 0);
                fixed (float* pHid = hiddenSeq)
                {
                    Qwen3TtsOps.RmsNorm(pHid + (nint)(promptLen - 1) * dim, pNorm, pPast, dim, _tc.RmsNormEps);
                }
                _weights.LinearForward(_codecHead, pPast, pLogits, batchSize: 1);
            }

            for (int step = 0; step < maxFrames; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // 1. Repetition penalty on previously emitted primary codes
                if (repPen > 1.0f && seenCode0.Count > 0)
                {
                    foreach (int prevId in seenCode0)
                    {
                        float val = logits[prevId];
                        logits[prevId] = val < 0f ? val * repPen : val / repPen;
                    }
                }

                // 2. Suppress reserved/text-control codec tokens [vocab-1024..vocab) except EOS (2150)
                for (int i = 0; i < _suppressTokens.Length; i++)
                    logits[_suppressTokens[i]] = float.NegativeInfinity;

                // Enforce min_new_tokens = 2
                if (step < 2)
                    logits[_tc.CodecEosTokenId] = float.NegativeInfinity;

                int code0 = Qwen3TtsOps.SampleToken(logits, useSample, k, p, temp, rng);
                if (code0 == _tc.CodecEosTokenId)
                    break;

                seenCode0.Add(code0);
                frameCodes[0] = code0;

                // 3. Predict residual codebooks 1..15 via 5-layer Code Predictor
                float subTemp = temperature.HasValue
                    ? MathF.Min(gen.SubtalkerTemperature, MathF.Max(0.70f, temp + 0.08f))
                    : gen.SubtalkerTemperature;
                float subTopP = topP.HasValue
                    ? MathF.Min(gen.SubtalkerTopP, MathF.Max(0.88f, p))
                    : gen.SubtalkerTopP;
                Qwen3WeightContext.LookupEmbeddingRow(_codecEmbPtr, _codecEmbType, code0, dim, pCode0Emb);
                _codePredictor.PredictFrame(
                    pPast,
                    pCode0Emb,
                    frameCodes,
                    pSumEmb,
                    doSample: gen.SubtalkerDoSample && useSample,
                    topK: gen.SubtalkerTopK,
                    topP: subTopP,
                    temperature: subTemp,
                    rng: rng);

                var stored = new int[numGroups];
                Array.Copy(frameCodes, stored, numGroups);
                generatedFrames.Add(stored);
                EmitChunkIfReady(flush: false);

                // 4. Next Talker input = sum(all 16 codec embeds) + tts_pad_embed (non-streaming mode)
                for (int d = 0; d < dim; d++)
                    pNext[d] = pSumEmb[d] + pPad[d];

                int curPos = promptLen + step;
                if (_gpuRunner != null)
                {
                    _gpuRunner.RunTalkerStepGraph(
                        pNext,
                        curPos,
                        wantHead: true,
                        _codecHead,
                        pLogits,
                        pPast,
                        (s, wantHead) =>
                        {
                            bool useDpos = s != IntPtr.Zero && _gpuRunner.GraphsEnabled;
                            for (int l = 0; l < _layers.Length; l++)
                            {
                                LayerWeights lw = _layers[l];
                                _gpuRunner.RunLayer(l, curPos, lw.QProj, lw.KProj, lw.VProj, lw.OProj, lw.GateProj, lw.UpProj, lw.DownProj, s, useDevicePos: useDpos);
                            }
                            if (wantHead)
                                _gpuRunner.EnqueueFinalNormAndHead(_codecHead, s);
                        });
                }
                else if (_metalRunner != null)
                {
                    _metalRunner.RunStep(pNext, curPos, wantHead: true, _metalCodecHead, pLogits, pPast);
                }
                else
                {
                    ForwardLayers(nextEmbed, seqLen: 1, startPos: curPos);
                    Qwen3TtsOps.RmsNorm(pNext, pNorm, pPast, dim, _tc.RmsNormEps);
                    _weights.LinearForward(_codecHead, pPast, pLogits, batchSize: 1);
                }
            }
        }

        EmitChunkIfReady(flush: true);

        var result = new int[numGroups, generatedFrames.Count];
        for (int t = 0; t < generatedFrames.Count; t++)
        {
            int[] f = generatedFrames[t];
            for (int q = 0; q < numGroups; q++)
                result[q, t] = f[q];
        }
        return result;
    }

    private float[] BuildPromptEmbeddings(
        int[] assistantInputIds,
        int[]? instructIds,
        string? language,
        string? speaker,
        float[]? speakerEmbed,
        out float[] ttsPadEmbed)
    {
        int dim = _tc.HiddenSize;
        int textDim = _tc.TextHiddenSize;

        // Project [tts_bos, tts_eos, tts_pad]
        float[] specialText = ProjectTextIds([_cfg.TtsBosTokenId, _cfg.TtsEosTokenId, _cfg.TtsPadTokenId]);
        var ttsBosEmbed = new float[dim];
        var ttsEosEmbed = new float[dim];
        ttsPadEmbed = new float[dim];
        Array.Copy(specialText, 0, ttsBosEmbed, 0, dim);
        Array.Copy(specialText, dim, ttsEosEmbed, 0, dim);
        Array.Copy(specialText, 2 * dim, ttsPadEmbed, 0, dim);

        var chunks = new List<float[]>(4);
        int totalTokens = 0;

        // 1. Optional VoiceDesign instruct prefix
        if (instructIds != null && instructIds.Length > 0)
        {
            float[] instEmb = ProjectTextIds(instructIds);
            chunks.Add(instEmb);
            totalTokens += instructIds.Length;
        }

        // 2. Role prefix: input_ids[0..3] (<|im_start|>, assistant, \n)
        float[] roleEmb = ProjectTextIds(assistantInputIds.AsSpan(0, 3));
        chunks.Add(roleEmb);
        totalTokens += 3;

        // 3. Codec control prefix + optional CustomVoice speaker embedding
        var codecPrefixIds = new List<int>(8);
        int? langId = null;
        if (!string.IsNullOrWhiteSpace(language) && !string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase))
        {
            if (_tc.CodecLanguageId.TryGetValue(language.Trim(), out int lid))
                langId = lid;
        }

        if (langId.HasValue)
        {
            codecPrefixIds.Add(_tc.CodecThinkId);
            codecPrefixIds.Add(_tc.CodecThinkBosId);
            codecPrefixIds.Add(langId.Value);
            codecPrefixIds.Add(_tc.CodecThinkEosId);
        }
        else
        {
            codecPrefixIds.Add(_tc.CodecNothinkId);
            codecPrefixIds.Add(_tc.CodecThinkBosId);
            codecPrefixIds.Add(_tc.CodecThinkEosId);
        }

        // Match modeling_qwen3_tts.py L2166-2172: [codec_prefix..., optional speaker_embed, codec_pad]
        bool hasSpeakerEmbed = speakerEmbed != null && speakerEmbed.Length == dim;
        if (!hasSpeakerEmbed && !string.IsNullOrWhiteSpace(speaker) && _tc.SpkId.TryGetValue(speaker.Trim(), out int spkTokenId))
            codecPrefixIds.Add(spkTokenId);

        int nPrefix = codecPrefixIds.Count + (hasSpeakerEmbed ? 1 : 0) + 1; // +1 for codec_pad
        var prefixBlock = new float[nPrefix * dim];
        fixed (float* pBlk = prefixBlock, pPad = ttsPadEmbed, pBos = ttsBosEmbed)
        {
            int slot = 0;
            for (int i = 0; i < codecPrefixIds.Count; i++, slot++)
            {
                float* dst = pBlk + slot * dim;
                Qwen3WeightContext.LookupEmbeddingRow(_codecEmbPtr, _codecEmbType, codecPrefixIds[i], dim, dst);
                Qwen3TtsOps.AddInPlace(dst, pPad, dim);
            }
            if (hasSpeakerEmbed)
            {
                float* dst = pBlk + slot * dim;
                fixed (float* pSpk = speakerEmbed!)
                    Buffer.MemoryCopy(pSpk, dst, dim * sizeof(float), dim * sizeof(float));
                Qwen3TtsOps.AddInPlace(dst, pPad, dim);
                slot++;
            }
            // Final prefix token: codec_pad + tts_bos
            float* lastDst = pBlk + slot * dim;
            Qwen3WeightContext.LookupEmbeddingRow(_codecEmbPtr, _codecEmbType, _tc.CodecPadId, dim, lastDst);
            Qwen3TtsOps.AddInPlace(lastDst, pBos, dim);
        }
        chunks.Add(prefixBlock);
        totalTokens += nPrefix;

        // 4. Non-streaming full text block: (text_proj(input_ids[3..^5]) + tts_eos) + codec_pad
        int textLen = assistantInputIds.Length - 8;
        var textBlock = new float[(textLen + 1) * dim];
        if (textLen > 0)
        {
            float[] bodyProj = ProjectTextIds(assistantInputIds.AsSpan(3, textLen));
            Array.Copy(bodyProj, 0, textBlock, 0, textLen * dim);
        }
        Array.Copy(ttsEosEmbed, 0, textBlock, textLen * dim, dim);

        var codecPadRow = new float[dim];
        var codecBosRow = new float[dim];
        fixed (float* pPadRow = codecPadRow, pBosRow = codecBosRow, pTextBlk = textBlock)
        {
            Qwen3WeightContext.LookupEmbeddingRow(_codecEmbPtr, _codecEmbType, _tc.CodecPadId, dim, pPadRow);
            Qwen3WeightContext.LookupEmbeddingRow(_codecEmbPtr, _codecEmbType, _tc.CodecBosId, dim, pBosRow);
            for (int i = 0; i <= textLen; i++)
                Qwen3TtsOps.AddInPlace(pTextBlk + i * dim, pPadRow, dim);
        }
        chunks.Add(textBlock);
        totalTokens += textLen + 1;

        // 5. Final BOS token: tts_pad + codec_bos
        var bosToken = new float[dim];
        for (int d = 0; d < dim; d++)
            bosToken[d] = ttsPadEmbed[d] + codecBosRow[d];
        chunks.Add(bosToken);
        totalTokens += 1;

        _ = textDim;
        var combined = new float[totalTokens * dim];
        int offset = 0;
        for (int i = 0; i < chunks.Count; i++)
        {
            Array.Copy(chunks[i], 0, combined, offset, chunks[i].Length);
            offset += chunks[i].Length;
        }
        return combined;
    }

    private float[] ProjectTextIds(ReadOnlySpan<int> ids)
    {
        int n = ids.Length;
        int tDim = _tc.TextHiddenSize;
        int hDim = _tc.HiddenSize;
        var raw = new float[n * tDim];
        var mid = new float[n * tDim];
        var output = new float[n * hDim];

        fixed (float* pRaw = raw, pMid = mid, pOut = output)
        {
            for (int i = 0; i < n; i++)
            {
                int id = Math.Clamp(ids[i], 0, _tc.TextVocabSize - 1);
                Qwen3WeightContext.LookupEmbeddingRow(_textEmbPtr, _textEmbType, id, tDim, pRaw + (nint)i * tDim);
            }

            _weights.LinearForward(_textProjFc1, pRaw, pMid, n);
            int total = n * tDim;
            for (int i = 0; i < total; i++)
                pMid[i] = Qwen3TtsOps.SiLU(pMid[i]);
            _weights.LinearForward(_textProjFc2, pMid, pOut, n);
        }

        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ForwardLayers(float[] x, int seqLen, int startPos)
    {
        int dim = _tc.HiddenSize;
        int nQ = _tc.NumAttentionHeads;
        int nKv = _tc.NumKeyValueHeads;
        int headDim = _tc.HeadDim;
        int qDim = nQ * headDim;
        int kvDim = nKv * headDim;
        int groupSize = nQ / nKv;
        int ffnDim = _tc.IntermediateSize;
        float eps = _tc.RmsNormEps;
        float scale = 1.0f / MathF.Sqrt(headDim);

        var normed = new float[seqLen * dim];
        var q = new float[seqLen * qDim];
        var k = new float[seqLen * kvDim];
        var v = new float[seqLen * kvDim];
        var attn = new float[seqLen * qDim];
        var projOut = new float[seqLen * dim];
        var gate = new float[seqLen * ffnDim];
        var up = new float[seqLen * ffnDim];

        fixed (float* pX = x, pN = normed, pQ = q, pK = k, pV = v, pA = attn, pO = projOut, pG = gate, pU = up)
        {
            for (int l = 0; l < _layers.Length; l++)
            {
                LayerWeights lw = _layers[l];
                Qwen3TtsOps.RmsNormBatch(pX, lw.InputNorm, pN, seqLen, dim, eps);
                _weights.LinearForwardTriple(lw.QProj, pQ, lw.KProj, pK, lw.VProj, pV, pN, seqLen);

                fixed (float* pQn = lw.QNorm, pKn = lw.KNorm, pKC = _kCache[l], pVC = _vCache[l])
                {
                    for (int s = 0; s < seqLen; s++)
                    {
                        int pos = startPos + s;
                        float* qs = pQ + (nint)s * qDim;
                        float* ks = pK + (nint)s * kvDim;
                        float* vs = pV + (nint)s * kvDim;

                        // Per-head QK RMSNorm BEFORE RoPE (critical for Qwen3!)
                        for (int h = 0; h < nQ; h++)
                            Qwen3TtsOps.RmsNorm(qs + h * headDim, pQn, qs + h * headDim, headDim, eps);
                        for (int h = 0; h < nKv; h++)
                            Qwen3TtsOps.RmsNorm(ks + h * headDim, pKn, ks + h * headDim, headDim, eps);

                        Qwen3TtsOps.ApplyRoPEInPlace(qs, nQ, headDim, pos, _ropeCos, _ropeSin);
                        Qwen3TtsOps.ApplyRoPEInPlace(ks, nKv, headDim, pos, _ropeCos, _ropeSin);

                        Buffer.MemoryCopy(ks, pKC + (nint)pos * kvDim, kvDim * sizeof(float), kvDim * sizeof(float));
                        Buffer.MemoryCopy(vs, pVC + (nint)pos * kvDim, kvDim * sizeof(float), kvDim * sizeof(float));
                    }

                    // Causal GQA attention
                    float* qPtr = pQ;
                    float* aPtr = pA;
                    float* kcPtr = pKC;
                    float* vcPtr = pVC;
                    if (seqLen >= 4)
                    {
                        Parallel.For(0, seqLen, s =>
                        {
                            ComputeGqaRow(qPtr + (nint)s * qDim, kcPtr, vcPtr, aPtr + (nint)s * qDim, startPos + s + 1, nQ, groupSize, headDim, kvDim, scale);
                        });
                    }
                    else
                    {
                        for (int s = 0; s < seqLen; s++)
                            ComputeGqaRow(qPtr + (nint)s * qDim, kcPtr, vcPtr, aPtr + (nint)s * qDim, startPos + s + 1, nQ, groupSize, headDim, kvDim, scale);
                    }
                }

                _weights.LinearForward(lw.OProj, pA, pO, seqLen);
                Qwen3TtsOps.AddInPlace(pX, pO, seqLen * dim);

                // SwiGLU MLP
                Qwen3TtsOps.RmsNormBatch(pX, lw.PostAttnNorm, pN, seqLen, dim, eps);
                _weights.LinearForwardPair(lw.GateProj, pG, lw.UpProj, pU, pN, seqLen);
                int ffnTotal = seqLen * ffnDim;
                for (int i = 0; i < ffnTotal; i++)
                    pG[i] = Qwen3TtsOps.SiLU(pG[i]) * pU[i];

                _weights.LinearForward(lw.DownProj, pG, pO, seqLen);
                Qwen3TtsOps.AddInPlace(pX, pO, seqLen * dim);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeGqaRow(
        float* qRow,
        float* kCache,
        float* vCache,
        float* outRow,
        int totalLen,
        int nQ,
        int groupSize,
        int headDim,
        int kvDim,
        float scale)
    {
        Span<float> scores = totalLen <= 512 ? stackalloc float[totalLen] : new float[totalLen];
        for (int h = 0; h < nQ; h++)
        {
            int kvh = h / groupSize;
            float* qh = qRow + h * headDim;
            float maxS = float.NegativeInfinity;
            for (int j = 0; j < totalLen; j++)
            {
                float sc = KittenTensorOps.DotPtr(qh, kCache + (nint)j * kvDim + kvh * headDim, headDim) * scale;
                scores[j] = sc;
                if (sc > maxS) maxS = sc;
            }
            double sumE = 0.0;
            for (int j = 0; j < totalLen; j++)
            {
                float e = MathF.Exp(scores[j] - maxS);
                scores[j] = e;
                sumE += e;
            }
            float inv = (float)(1.0 / Math.Max(sumE, 1e-12));

            float* oh = outRow + h * headDim;
            for (int d = 0; d < headDim; d++)
                oh[d] = 0f;
            for (int j = 0; j < totalLen; j++)
            {
                float w = scores[j] * inv;
                float* vh = vCache + (nint)j * kvDim + kvh * headDim;
                for (int d = 0; d < headDim; d++)
                    oh[d] += w * vh[d];
            }
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _codePredictor.Dispose();
            _gpuRunner?.Dispose();
            _metalRunner?.Dispose();
            _metalKernels?.Dispose();
            _metalCtx?.Dispose();
            _weights.Dispose();
        }
    }
}
