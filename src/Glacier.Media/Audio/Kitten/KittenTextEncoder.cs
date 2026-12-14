namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Generic;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// StyleTTS 2 / KittenTTS / Kokoro-82M Text Encoder.
/// Config- and shape-driven CNN feature extraction path (for Decoder) and AdaIN BiLSTM chain path (for Predictor),
/// with pooled scratch buffers to eliminate LOH churn.
/// </summary>
public sealed class KittenTextEncoder
{
    private sealed class CnnLayer
    {
        public required float[] Weight; // [HiddenDim, HiddenDim, KernelSize]
        public required float[] Bias;   // [HiddenDim]
        public required float[] Gamma;  // [HiddenDim]
        public required float[] Beta;   // [HiddenDim]
        public required int KernelSize;
    }

    private sealed class LstmAdaInBlock
    {
        public required KittenBiLstm Lstm;
        public required float[] AdaInFcWeight; // [2 * HiddenDim, StyleHalf]
        public required float[] AdaInFcBias;   // [2 * HiddenDim]
    }

    private readonly float[] _embedding; // [VocabSize * HiddenDim]
    private readonly CnnLayer[] _cnnLayers;
    private readonly KittenBiLstm _cnnLstm;
    private readonly LstmAdaInBlock[] _lstmChain;

    public int VocabSize { get; }
    public int HiddenDim { get; }
    public int LstmHidden { get; }
    public int StyleHalf { get; }

    public KittenTextEncoder(SafetensorsFile file)
        : this(file, config: null)
    {
    }

    public KittenTextEncoder(SafetensorsFile file, KittenConfig? config)
    {
        bool allowHalf = config?.AllowHalfPrecisionWeights ?? false;

        _embedding = KittenSafetensorsLoader.LoadFloatArray(file, "text_encoder.embedding.weight", allowHalfPrecision: allowHalf);
        var embShape = file.Tensors["text_encoder.embedding.weight"].Shape;
        VocabSize = checked((int)embShape[0]);
        HiddenDim = checked((int)embShape[1]);
        LstmHidden = HiddenDim / 2;

        // Auto-discover CNN layers: text_encoder.cnn.{i}.0.(weight|weight_v)
        var cnnList = new List<CnnLayer>();
        for (int i = 0; i < 16; i++)
        {
            string convPrefix = $"text_encoder.cnn.{i}.0";
            if (!file.ContainsTensor($"{convPrefix}.weight") && !file.ContainsTensor($"{convPrefix}.weight_v"))
                break;

            var wShape = KittenSafetensorsLoader.GetWeightShape(file, convPrefix);
            int kSize = wShape.Length >= 3 ? checked((int)wShape[2]) : 5;
            cnnList.Add(new CnnLayer
            {
                Weight = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, convPrefix, allowHalf),
                Bias = KittenSafetensorsLoader.LoadFloatArray(file, $"{convPrefix}.bias", allowHalfPrecision: allowHalf),
                Gamma = KittenSafetensorsLoader.LoadFloatArray(file, $"text_encoder.cnn.{i}.1.gamma", allowHalfPrecision: allowHalf),
                Beta = KittenSafetensorsLoader.LoadFloatArray(file, $"text_encoder.cnn.{i}.1.beta", allowHalfPrecision: allowHalf),
                KernelSize = kSize
            });
        }

        if (cnnList.Count == 0)
            throw new KeyNotFoundException("No 'text_encoder.cnn.0.0' weights found in Safetensors file.");
        _cnnLayers = cnnList.ToArray();

        // CNN BiLSTM may be stored under predictor.text_encoder.lstm (Kitten-Nano) or text_encoder.lstm (Kokoro-82M)
        string cnnLstmPrefix = (file.ContainsTensor("text_encoder.lstm.W") || file.ContainsTensor("text_encoder.lstm.weight_ih_l0"))
            ? "text_encoder.lstm"
            : "predictor.text_encoder.lstm";
        _cnnLstm = KittenBiLstm.LoadAuto(file, cnnLstmPrefix, inputSize: HiddenDim, hiddenSize: LstmHidden, allowHalf);

        // Infer StyleHalf from first AdaIN fc weight: [2 * HiddenDim, StyleHalf]
        var fc0Shape = KittenSafetensorsLoader.GetWeightShape(file, "predictor.text_encoder.lstms.1.fc");
        StyleHalf = checked((int)fc0Shape[1]);

        // Auto-discover AdaIN BiLSTM chain blocks: pairs (0,1), (2,3), (4,5), ...
        var chainList = new List<LstmAdaInBlock>();
        for (int pair = 0; pair < 16; pair++)
        {
            string lstmPrefix = $"predictor.text_encoder.lstms.{pair * 2}";
            string adainPrefix = $"predictor.text_encoder.lstms.{pair * 2 + 1}.fc";
            if (!file.ContainsTensor($"{adainPrefix}.weight") && !file.ContainsTensor($"{adainPrefix}.weight_v"))
                break;

            chainList.Add(new LstmAdaInBlock
            {
                Lstm = KittenBiLstm.LoadAuto(file, lstmPrefix, inputSize: HiddenDim + StyleHalf, hiddenSize: LstmHidden, allowHalf),
                AdaInFcWeight = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, adainPrefix, allowHalf),
                AdaInFcBias = KittenSafetensorsLoader.LoadFloatArray(file, $"{adainPrefix}.bias", allowHalfPrecision: allowHalf)
            });
        }

        if (chainList.Count == 0)
            throw new KeyNotFoundException("No 'predictor.text_encoder.lstms.0/1' blocks found in Safetensors file.");
        _lstmChain = chainList.ToArray();
    }

    /// <summary>
    /// Executes Text Encoder forward pass.
    /// Returns:
    /// - lstmFeatures: <c>[seqLen, HiddenDim + StyleHalf]</c> for Predictor
    /// - cnnFeatures:  <c>[HiddenDim, seqLen]</c> for Decoder
    /// </summary>
    public (float[] lstmFeatures, float[] cnnFeatures) Forward(
        ReadOnlySpan<float> bertOutput,
        ReadOnlySpan<int> inputIds,
        ReadOnlySpan<float> style)
    {
        int seqLen = inputIds.Length;
        if (seqLen == 0) return (Array.Empty<float>(), Array.Empty<float>());

        var styleForLstm = style.Slice(StyleHalf, StyleHalf);
        int maxToken = VocabSize - 1;

        // 1. CNN PATH (for Decoder)
        using var cnnBufA = AudioScratchPool.Rent(HiddenDim * seqLen);
        using var cnnBufB = AudioScratchPool.Rent(HiddenDim * seqLen);
        Span<float> curCnn = cnnBufA.Span;
        Span<float> nextCnn = cnnBufB.Span;

        for (int i = 0; i < seqLen; i++)
        {
            int token = Math.Clamp(inputIds[i], 0, maxToken);
            int embBase = token * HiddenDim;
            for (int c = 0; c < HiddenDim; c++)
                curCnn[c * seqLen + i] = _embedding[embBase + c];
        }

        using var cnnTimeFirstBuf = AudioScratchPool.Rent(seqLen * HiddenDim);
        for (int l = 0; l < _cnnLayers.Length; l++)
        {
            var layer = _cnnLayers[l];
            int pad = layer.KernelSize / 2;
            KittenTensorOps.Conv1D(curCnn, layer.Weight, layer.Bias, nextCnn, HiddenDim, HiddenDim, seqLen, layer.KernelSize, padding: pad);

            if (l == _cnnLayers.Length - 1)
            {
                ApplyCnnNormAndActTransposed(nextCnn, layer.Gamma, layer.Beta, cnnTimeFirstBuf.Span, seqLen, HiddenDim);
            }
            else
            {
                ApplyCnnNormAndAct(nextCnn, layer.Gamma, layer.Beta, seqLen, HiddenDim);
                var tmp = curCnn;
                curCnn = nextCnn;
                nextCnn = tmp;
            }
        }

        using var cnnLstmOutBuf = AudioScratchPool.Rent(seqLen * HiddenDim);
        _cnnLstm.Forward(cnnTimeFirstBuf.ReadOnlySpan, cnnLstmOutBuf.Span, seqLen);

        float[] cnnFeatures = new float[HiddenDim * seqLen];
        Span<float> cnnLstmSpan = cnnLstmOutBuf.Span;
        for (int t = 0; t < seqLen; t++)
        {
            int rowBase = t * HiddenDim;
            for (int c = 0; c < HiddenDim; c++)
                cnnFeatures[c * seqLen + t] = cnnLstmSpan[rowBase + c];
        }

        // 2. LSTM CHAIN PATH (for Predictor)
        int featTotal = HiddenDim + StyleHalf;
        using var lstmInBuf = AudioScratchPool.Rent(seqLen * featTotal);
        using var lstmOutBuf = AudioScratchPool.Rent(seqLen * HiddenDim);
        using var adainOutBuf = AudioScratchPool.Rent(seqLen * HiddenDim);

        ReadOnlySpan<float> curFeat = bertOutput;
        for (int b = 0; b < _lstmChain.Length; b++)
        {
            var blk = _lstmChain[b];
            Span<float> lstmIn = lstmInBuf.Span;
            for (int t = 0; t < seqLen; t++)
            {
                var srcSlice = curFeat.Slice(t * HiddenDim, HiddenDim);
                var dstSlice = lstmIn.Slice(t * featTotal, featTotal);
                srcSlice.CopyTo(dstSlice.Slice(0, HiddenDim));
                styleForLstm.CopyTo(dstSlice.Slice(HiddenDim, StyleHalf));
            }

            blk.Lstm.Forward(lstmIn, lstmOutBuf.Span, seqLen);
            ApplyLstmChainAdaIn(lstmOutBuf.ReadOnlySpan, styleForLstm, blk.AdaInFcWeight, blk.AdaInFcBias, adainOutBuf.Span, seqLen, HiddenDim);
            curFeat = adainOutBuf.ReadOnlySpan;
        }

        float[] lstmFeatures = new float[seqLen * featTotal];
        for (int t = 0; t < seqLen; t++)
        {
            var srcSlice = curFeat.Slice(t * HiddenDim, HiddenDim);
            var dstSlice = lstmFeatures.AsSpan(t * featTotal, featTotal);
            srcSlice.CopyTo(dstSlice.Slice(0, HiddenDim));
            styleForLstm.CopyTo(dstSlice.Slice(HiddenDim, StyleHalf));
        }

        return (lstmFeatures, cnnFeatures);
    }

    private static void ApplyCnnNormAndAct(
        Span<float> cnnData,
        ReadOnlySpan<float> gamma,
        ReadOnlySpan<float> beta,
        int length,
        int hiddenDim)
    {
        using var stepBuf = AudioScratchPool.Rent(hiddenDim);
        using var normBuf = AudioScratchPool.Rent(hiddenDim);
        Span<float> stepFeatures = stepBuf.Span;
        Span<float> normedFeatures = normBuf.Span;

        for (int t = 0; t < length; t++)
        {
            for (int c = 0; c < hiddenDim; c++) stepFeatures[c] = cnnData[c * length + t];
            KittenTensorOps.LayerNorm(stepFeatures, gamma, beta, normedFeatures, 1, hiddenDim);
            KittenTensorOps.LeakyRelu(normedFeatures, 0.2f);
            for (int c = 0; c < hiddenDim; c++) cnnData[c * length + t] = normedFeatures[c];
        }
    }

    private static void ApplyCnnNormAndActTransposed(
        ReadOnlySpan<float> cnnData,
        ReadOnlySpan<float> gamma,
        ReadOnlySpan<float> beta,
        Span<float> dstTimeFirst,
        int length,
        int hiddenDim)
    {
        using var stepBuf = AudioScratchPool.Rent(hiddenDim);
        using var normBuf = AudioScratchPool.Rent(hiddenDim);
        Span<float> stepFeatures = stepBuf.Span;
        Span<float> normedFeatures = normBuf.Span;

        for (int t = 0; t < length; t++)
        {
            for (int c = 0; c < hiddenDim; c++) stepFeatures[c] = cnnData[c * length + t];
            KittenTensorOps.LayerNorm(stepFeatures, gamma, beta, normedFeatures, 1, hiddenDim);
            KittenTensorOps.LeakyRelu(normedFeatures, 0.2f);
            normedFeatures.CopyTo(dstTimeFirst.Slice(t * hiddenDim, hiddenDim));
        }
    }

    private static void ApplyLstmChainAdaIn(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> style,
        ReadOnlySpan<float> fcW,
        ReadOnlySpan<float> fcB,
        Span<float> output,
        int seqLen,
        int featDim)
    {
        using var projBuf = AudioScratchPool.Rent(2 * featDim);
        using var normBuf = AudioScratchPool.Rent(featDim);
        Span<float> proj = projBuf.Span;
        KittenTensorOps.Linear(style, fcW, fcB, proj, style.Length, 2 * featDim);

        var scale = proj.Slice(0, featDim);
        var bias = proj.Slice(featDim, featDim);
        Span<float> normed = normBuf.Span;

        for (int t = 0; t < seqLen; t++)
        {
            var xt = x.Slice(t * featDim, featDim);
            var outT = output.Slice(t * featDim, featDim);
            KittenTensorOps.LayerNorm(xt, ReadOnlySpan<float>.Empty, ReadOnlySpan<float>.Empty, normed, 1, featDim);

            for (int i = 0; i < featDim; i++)
                outT[i] = normed[i] * (scale[i] + 1.0f) + bias[i];
        }
    }
}
