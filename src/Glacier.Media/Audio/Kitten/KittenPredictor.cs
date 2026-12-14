namespace Glacier.Media.Audio.Kitten;

using System;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Predictor module for StyleTTS 2 / KittenTTS / Kokoro-82M.
/// Predicts phoneme durations, shared acoustic features, pitch (F0), and voicing energy (N)
/// with shape-driven dimensions, pooled scratch buffers, and single-pass fused SIMD AdaIN.
/// </summary>
public sealed class KittenPredictor
{
    private readonly KittenBiLstm _durLstm;
    private readonly float[] _durationProjWeight; // [MaxDuration, LstmOut]
    private readonly float[] _durationProjBias;   // [MaxDuration]
    private readonly KittenBiLstm _sharedLstm;
    private readonly PredictorBranch _f0Branch;
    private readonly PredictorBranch _nBranch;

    public int MaxDuration { get; }
    public int LstmHidden { get; }
    public int LstmOut { get; }
    public int InputFeatureDim { get; }
    public int StyleHalf { get; }

    public KittenPredictor(SafetensorsFile file)
        : this(file, config: null)
    {
    }

    public KittenPredictor(SafetensorsFile file, KittenConfig? config)
    {
        bool allowHalf = config?.AllowHalfPrecisionWeights ?? false;

        _durationProjWeight = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, "predictor.duration_proj.linear_layer", allowHalf);
        _durationProjBias = KittenSafetensorsLoader.LoadFloatArray(file, "predictor.duration_proj.linear_layer.bias", allowHalfPrecision: allowHalf);

        var durShape = KittenSafetensorsLoader.GetWeightShape(file, "predictor.duration_proj.linear_layer");
        MaxDuration = checked((int)durShape[0]);
        LstmOut = checked((int)durShape[1]);
        LstmHidden = LstmOut / 2;

        var f0NormShape = KittenSafetensorsLoader.GetWeightShape(file, "predictor.F0.0.norm1.fc");
        StyleHalf = checked((int)f0NormShape[1]);
        InputFeatureDim = LstmOut + StyleHalf;

        _durLstm = KittenBiLstm.LoadAuto(file, "predictor.lstm", inputSize: InputFeatureDim, hiddenSize: LstmHidden, allowHalf);

        string sharedPrefix = (file.ContainsTensor("shared.lstm.W") || file.ContainsTensor("shared.lstm.weight_ih_l0"))
            ? "shared.lstm"
            : "predictor.shared";
        _sharedLstm = KittenBiLstm.LoadAuto(file, sharedPrefix, inputSize: InputFeatureDim, hiddenSize: LstmHidden, allowHalf);

        _f0Branch = new PredictorBranch(file, "predictor.F0", "predictor.F0_proj", StyleHalf, allowHalf);
        _nBranch = new PredictorBranch(file, "predictor.N", "predictor.N_proj", StyleHalf, allowHalf);
    }

    /// <summary>
    /// Executes duration prediction, length expansion, shared BiLSTM, and F0/N prediction.
    /// Returns:
    /// - durations: <c>[seqLen]</c>
    /// - sharedLstmOut: <c>[LstmOut, T]</c>
    /// - f0: <c>[1, 2T]</c>
    /// - nAmp: <c>[1, 2T]</c>
    /// </summary>
    public (int[] durations, float[] sharedLstmOut, float[] f0, float[] nAmp) Forward(
        ReadOnlySpan<float> textFeatures,
        ReadOnlySpan<float> style,
        float speed = 1.0f)
    {
        int seqLen = textFeatures.Length / InputFeatureDim;
        if (seqLen == 0) return (Array.Empty<int>(), Array.Empty<float>(), Array.Empty<float>(), Array.Empty<float>());

        var styleHalf = style.Slice(StyleHalf, StyleHalf);

        // 1. Duration prediction
        using var durHiddenBuf = AudioScratchPool.Rent(seqLen * LstmOut);
        _durLstm.Forward(textFeatures, durHiddenBuf.Span, seqLen);

        int[] durations = new int[seqLen];
        using var logitsBuf = AudioScratchPool.Rent(MaxDuration);
        Span<float> logits = logitsBuf.Span;
        int totalFrames = 0;

        for (int s = 0; s < seqLen; s++)
        {
            var hiddenSlice = durHiddenBuf.ReadOnlySpan.Slice(s * LstmOut, LstmOut);
            KittenTensorOps.Linear(hiddenSlice, _durationProjWeight, _durationProjBias, logits, LstmOut, MaxDuration);

            float probSum = 0f;
            for (int k = 0; k < MaxDuration; k++)
                probSum += KittenTensorOps.Sigmoid(logits[k]);

            float durScaled = probSum / MathF.Max(speed, 0.1f);
            int d = Math.Clamp((int)MathF.Round(durScaled), 1, MaxDuration);
            durations[s] = d;
            totalFrames += d;
        }

        if (totalFrames == 0) totalFrames = 1;

        // 2. Length Regulation: repeat textFeatures [seqLen, InputFeatureDim] -> [totalFrames, InputFeatureDim]
        using var expandedBuf = AudioScratchPool.Rent(totalFrames * InputFeatureDim);
        Span<float> expanded = expandedBuf.Span;
        int frameIdx = 0;
        for (int s = 0; s < seqLen; s++)
        {
            var tokenFeat = textFeatures.Slice(s * InputFeatureDim, InputFeatureDim);
            int d = durations[s];
            for (int r = 0; r < d; r++)
                tokenFeat.CopyTo(expanded.Slice((frameIdx++) * InputFeatureDim, InputFeatureDim));
        }

        // 3. Shared BiLSTM over expanded features -> [totalFrames, LstmOut]
        using var sharedTimeFirstBuf = AudioScratchPool.Rent(totalFrames * LstmOut);
        _sharedLstm.Forward(expanded, sharedTimeFirstBuf.Span, totalFrames);

        // Transpose to channel-first [LstmOut, totalFrames]
        float[] sharedLstmOut = new float[LstmOut * totalFrames];
        Span<float> sharedTf = sharedTimeFirstBuf.Span;
        for (int t = 0; t < totalFrames; t++)
        {
            int rowBase = t * LstmOut;
            for (int c = 0; c < LstmOut; c++)
                sharedLstmOut[c * totalFrames + t] = sharedTf[rowBase + c];
        }

        // 4. Predict F0 and N branches (each outputs [1, 2 * totalFrames])
        float[] f0 = _f0Branch.Forward(sharedLstmOut, styleHalf, totalFrames);
        float[] nAmp = _nBranch.Forward(sharedLstmOut, styleHalf, totalFrames);

        return (durations, sharedLstmOut, f0, nAmp);
    }

    private sealed class PredictorBranch
    {
        private readonly int _chHigh;
        private readonly int _chLow;

        // Block 0: chHigh -> chHigh
        private readonly AdaInLayer _b0Norm1;
        private readonly float[] _b0Conv1W;
        private readonly float[] _b0Conv1B;
        private readonly AdaInLayer _b0Norm2;
        private readonly float[] _b0Conv2W;
        private readonly float[] _b0Conv2B;

        // Block 1: chHigh -> chLow (upsamples T -> 2T)
        private readonly float[] _b1Conv1x1W;
        private readonly AdaInLayer _b1Norm1;
        private readonly float[] _b1PoolW;
        private readonly float[] _b1PoolB;
        private readonly float[] _b1Conv1W;
        private readonly float[] _b1Conv1B;
        private readonly AdaInLayer _b1Norm2;
        private readonly float[] _b1Conv2W;
        private readonly float[] _b1Conv2B;

        // Block 2: chLow -> chLow
        private readonly AdaInLayer _b2Norm1;
        private readonly float[] _b2Conv1W;
        private readonly float[] _b2Conv1B;
        private readonly AdaInLayer _b2Norm2;
        private readonly float[] _b2Conv2W;
        private readonly float[] _b2Conv2B;

        // Projection: chLow -> 1
        private readonly float[] _projW;
        private readonly float[] _projB;

        public PredictorBranch(SafetensorsFile file, string prefix, string projName, int styleHalf, bool allowHalf)
        {
            var b0Shape = KittenSafetensorsLoader.GetWeightShape(file, $"{prefix}.0.conv1");
            var b1Shape = KittenSafetensorsLoader.GetWeightShape(file, $"{prefix}.1.conv1");
            _chHigh = checked((int)b0Shape[0]);
            _chLow = checked((int)b1Shape[0]);

            // Block 0
            _b0Norm1 = new AdaInLayer(file, $"{prefix}.0.norm1", styleHalf, _chHigh, allowHalf);
            _b0Conv1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.0.conv1", allowHalf);
            _b0Conv1B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.0.conv1.bias", allowHalfPrecision: allowHalf);
            _b0Norm2 = new AdaInLayer(file, $"{prefix}.0.norm2", styleHalf, _chHigh, allowHalf, _b0Norm1.NormWeight, _b0Norm1.NormBias);
            _b0Conv2W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.0.conv2", allowHalf);
            _b0Conv2B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.0.conv2.bias", allowHalfPrecision: allowHalf);

            // Block 1
            _b1Conv1x1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.1.conv1x1", allowHalf);
            _b1Norm1 = new AdaInLayer(file, $"{prefix}.1.norm1", styleHalf, _chHigh, allowHalf, _b0Norm1.NormWeight, _b0Norm1.NormBias);
            _b1PoolW = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.1.pool", allowHalf);
            _b1PoolB = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.1.pool.bias", allowHalfPrecision: allowHalf);
            _b1Conv1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.1.conv1", allowHalf);
            _b1Conv1B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.1.conv1.bias", allowHalfPrecision: allowHalf);
            _b1Norm2 = new AdaInLayer(file, $"{prefix}.1.norm2", styleHalf, _chLow, allowHalf);
            _b1Conv2W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.1.conv2", allowHalf);
            _b1Conv2B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.1.conv2.bias", allowHalfPrecision: allowHalf);

            // Block 2
            _b2Norm1 = new AdaInLayer(file, $"{prefix}.2.norm1", styleHalf, _chLow, allowHalf);
            _b2Conv1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.2.conv1", allowHalf);
            _b2Conv1B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.2.conv1.bias", allowHalfPrecision: allowHalf);
            _b2Norm2 = new AdaInLayer(file, $"{prefix}.2.norm2", styleHalf, _chLow, allowHalf);
            _b2Conv2W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.2.conv2", allowHalf);
            _b2Conv2B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.2.conv2.bias", allowHalfPrecision: allowHalf);

            // Proj
            _projW = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, projName, allowHalf);
            _projB = KittenSafetensorsLoader.LoadFloatArray(file, $"{projName}.bias", allowHalfPrecision: allowHalf);
        }

        public float[] Forward(ReadOnlySpan<float> input, ReadOnlySpan<float> styleHalf, int t)
        {
            float invSqrt2 = 1.0f / MathF.Sqrt(2.0f);
            int t2 = t * 2;

            using var highA = AudioScratchPool.Rent(_chHigh * t);
            using var highB = AudioScratchPool.Rent(_chHigh * t);
            using var b0OutBuf = AudioScratchPool.Rent(_chHigh * t);

            // Block 0 (chHigh, T)
            _b0Norm1.Forward(input, styleHalf, highA.Span, _chHigh, t);
            KittenTensorOps.LeakyRelu(highA.Span, 0.2f);
            KittenTensorOps.Conv1D(highA.ReadOnlySpan, _b0Conv1W, _b0Conv1B, highB.Span, _chHigh, _chHigh, t, 3, padding: 1);
            _b0Norm2.Forward(highB.ReadOnlySpan, styleHalf, highA.Span, _chHigh, t);
            KittenTensorOps.LeakyRelu(highA.Span, 0.2f);
            KittenTensorOps.Conv1D(highA.ReadOnlySpan, _b0Conv2W, _b0Conv2B, highB.Span, _chHigh, _chHigh, t, 3, padding: 1);
            SimdAudioMath.AddScaled(input, highB.ReadOnlySpan, b0OutBuf.Span, invSqrt2);

            // Block 1 (chHigh -> chLow, T -> 2T)
            using var b0UpBuf = AudioScratchPool.Rent(_chHigh * t2);
            using var b1SkipBuf = AudioScratchPool.Rent(_chLow * t2);
            using var lowA = AudioScratchPool.Rent(_chLow * t2);
            using var lowB = AudioScratchPool.Rent(_chLow * t2);
            using var b1OutBuf = AudioScratchPool.Rent(_chLow * t2);

            NearestUpsample1D(b0OutBuf.ReadOnlySpan, b0UpBuf.Span, _chHigh, t, t2);
            KittenTensorOps.Conv1D(b0UpBuf.ReadOnlySpan, _b1Conv1x1W, ReadOnlySpan<float>.Empty, b1SkipBuf.Span, _chHigh, _chLow, t2, 1, padding: 0);

            _b1Norm1.Forward(b0OutBuf.ReadOnlySpan, styleHalf, highA.Span, _chHigh, t);
            KittenTensorOps.LeakyRelu(highA.Span, 0.2f);
            DepthwiseConvTranspose1D(highA.ReadOnlySpan, _b1PoolW, _b1PoolB, b0UpBuf.Span, _chHigh, t, stride: 2, padding: 1, outputPadding: 1, kernelSize: 3);

            KittenTensorOps.Conv1D(b0UpBuf.ReadOnlySpan, _b1Conv1W, _b1Conv1B, lowA.Span, _chHigh, _chLow, t2, 3, padding: 1);
            _b1Norm2.Forward(lowA.ReadOnlySpan, styleHalf, lowB.Span, _chLow, t2);
            KittenTensorOps.LeakyRelu(lowB.Span, 0.2f);
            KittenTensorOps.Conv1D(lowB.ReadOnlySpan, _b1Conv2W, _b1Conv2B, lowA.Span, _chLow, _chLow, t2, 3, padding: 1);
            SimdAudioMath.AddScaled(b1SkipBuf.ReadOnlySpan, lowA.ReadOnlySpan, b1OutBuf.Span, invSqrt2);

            // Block 2 (chLow, 2T)
            _b2Norm1.Forward(b1OutBuf.ReadOnlySpan, styleHalf, lowA.Span, _chLow, t2);
            KittenTensorOps.LeakyRelu(lowA.Span, 0.2f);
            KittenTensorOps.Conv1D(lowA.ReadOnlySpan, _b2Conv1W, _b2Conv1B, lowB.Span, _chLow, _chLow, t2, 3, padding: 1);
            _b2Norm2.Forward(lowB.ReadOnlySpan, styleHalf, lowA.Span, _chLow, t2);
            KittenTensorOps.LeakyRelu(lowA.Span, 0.2f);
            KittenTensorOps.Conv1D(lowA.ReadOnlySpan, _b2Conv2W, _b2Conv2B, lowB.Span, _chLow, _chLow, t2, 3, padding: 1);
            SimdAudioMath.AddScaled(b1OutBuf.ReadOnlySpan, lowB.ReadOnlySpan, lowA.Span, invSqrt2);

            // Projection: chLow -> 1
            float[] projOut = new float[t2];
            KittenTensorOps.Conv1D(lowA.ReadOnlySpan, _projW, _projB, projOut, _chLow, 1, t2, 1, padding: 0);
            return projOut;
        }
    }

    /// <summary>
    /// Single-pass fused SIMD AdaIN layer with optional instance norm affine parameters (gamma, beta).
    /// </summary>
    internal sealed class AdaInLayer
    {
        private readonly float[] _fcWeight; // [2*channels, styleDim]
        private readonly float[] _fcBias;   // [2*channels]
        public float[]? NormWeight { get; }
        public float[]? NormBias { get; }

        public AdaInLayer(
            SafetensorsFile file,
            string prefix,
            int styleDim,
            int channels,
            bool allowHalf = false,
            float[]? sharedNormW = null,
            float[]? sharedNormB = null)
        {
            _fcWeight = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.fc", allowHalf);
            _fcBias = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.fc.bias", allowHalfPrecision: allowHalf);

            if (sharedNormW != null && sharedNormB != null)
            {
                NormWeight = sharedNormW;
                NormBias = sharedNormB;
            }
            else if (file.ContainsTensor($"{prefix}.norm.weight"))
            {
                NormWeight = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.norm.weight", allowHalfPrecision: allowHalf);
                NormBias = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.norm.bias", allowHalfPrecision: allowHalf);
            }
        }

        public void Forward(ReadOnlySpan<float> input, ReadOnlySpan<float> style, Span<float> output, int channels, int time)
        {
            using var projBuf = AudioScratchPool.Rent(2 * channels);
            KittenTensorOps.Linear(style, _fcWeight, _fcBias, projBuf.Span, style.Length, 2 * channels);

            // Single fused pass over [channels, time] combining InstanceNorm + optional affine + style gamma/beta
            KittenTensorOps.AdaINWithAffine(
                input,
                projBuf.ReadOnlySpan,
                NormWeight != null ? NormWeight : ReadOnlySpan<float>.Empty,
                NormBias != null ? NormBias : ReadOnlySpan<float>.Empty,
                output,
                channels,
                time);
        }
    }

    /// <summary>
    /// Nearest-neighbor 1D temporal upsampling for channel-first tensors <c>[channels, tIn] -> [channels, tOut]</c>.
    /// </summary>
    internal static unsafe void NearestUpsample1D(ReadOnlySpan<float> input, Span<float> output, int channels, int tIn, int tOut)
    {
        if (tIn == 0 || tOut == 0) return;
        float scale = (float)tIn / tOut;

        fixed (float* pIn = input)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* outPtr = pOut;

            if (channels >= 4 && (long)channels * tOut >= 8_192)
            {
                Parallel.For(0, channels, c =>
                {
                    int inOffset = c * tIn;
                    int outOffset = c * tOut;
                    for (int outIdx = 0; outIdx < tOut; outIdx++)
                        outPtr[outOffset + outIdx] = inPtr[inOffset + Math.Min((int)(outIdx * scale), tIn - 1)];
                });
            }
            else
            {
                for (int c = 0; c < channels; c++)
                {
                    int inOffset = c * tIn;
                    int outOffset = c * tOut;
                    for (int outIdx = 0; outIdx < tOut; outIdx++)
                        outPtr[outOffset + outIdx] = inPtr[inOffset + Math.Min((int)(outIdx * scale), tIn - 1)];
                }
            }
        }
    }

    /// <summary>
    /// Depthwise ConvTranspose1D: each channel uses its own kernel <c>[1, kernelSize]</c>.
    /// </summary>
    internal static unsafe void DepthwiseConvTranspose1D(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int channels,
        int tIn,
        int stride,
        int padding,
        int outputPadding,
        int kernelSize)
    {
        int tOut = (tIn - 1) * stride + kernelSize + outputPadding - 2 * padding;
        if (tOut <= 0) return;

        fixed (float* pIn = input)
        fixed (float* pW = weight)
        fixed (float* pB = bias)
        fixed (float* pOut = output)
        {
            float* inPtr = pIn;
            float* wPtr = pW;
            float* bPtr = bias.IsEmpty ? null : pB;
            float* outPtr = pOut;

            Parallel.For(0, channels, c =>
            {
                int inOffset = c * tIn;
                int outOffset = c * tOut;
                int wOffset = c * kernelSize;
                float b = bPtr != null ? bPtr[c] : 0.0f;

                for (int t = 0; t < tOut; t++)
                    outPtr[outOffset + t] = b;

                for (int i = 0; i < tIn; i++)
                {
                    float inVal = inPtr[inOffset + i];
                    if (inVal == 0.0f) continue;
                    int outStart = i * stride;
                    for (int k = 0; k < kernelSize; k++)
                    {
                        int outIdx = outStart + k;
                        if (outIdx >= padding && (outIdx - padding) < tOut)
                            outPtr[outOffset + outIdx - padding] += inVal * wPtr[wOffset + k];
                    }
                }
            });
        }
    }
}
