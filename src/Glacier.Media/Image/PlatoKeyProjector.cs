namespace Glacier.Media.Image;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Glacier.Inference.Format;
using Glacier.Inference.Quant;

/// <summary>
/// Universal linear / multi-layer hidden-state projector implementing Plato's Key cross-encoder alignment.
/// Allows a lightweight LLM text encoder (e.g. Qwen 3.5 2B/4B or Gemma 4) to emit conditioning embeddings
/// aligned to a much larger diffusion/video model's native text encoder space with zero gradient training.
/// </summary>
public sealed unsafe partial class PlatoKeyProjector : IDisposable
{
    private readonly struct LayerProjection
    {
        public readonly float[] WeightRowMajor;
        public readonly float[]? Bias;
        public readonly float[]? InputMean;
        public readonly float Scale;

        public LayerProjection(float[] weightRowMajor, float[]? bias, float[]? inputMean, float scale)
        {
            WeightRowMajor = weightRowMajor;
            Bias = bias;
            InputMean = inputMean;
            Scale = scale;
        }
    }

    private readonly LayerProjection[] _layers;
    private readonly float[]? _outputMean;
    private bool _disposed;

    public int SourceDim { get; }
    public int TargetDim { get; }
    public int LayerCount => _layers.Length;
    public float Scale => _layers[0].Scale;

    [GeneratedRegex(@"^(?:layer|proj|layers)[._](\d+)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex LayerWeightRegex();

    private PlatoKeyProjector(int sourceDim, int targetDim, LayerProjection[] layers, float[]? outputMean)
    {
        SourceDim = sourceDim;
        TargetDim = targetDim;
        _layers = layers;
        _outputMean = outputMean;
    }

    /// <summary>
    /// Creates an in-memory single-layer <see cref="PlatoKeyProjector"/> from row-major weights <c>[targetDim, sourceDim]</c>.
    /// </summary>
    public PlatoKeyProjector(
        int sourceDim,
        int targetDim,
        ReadOnlySpan<float> weightRowMajor,
        ReadOnlySpan<float> bias = default,
        float scale = 1.0f,
        ReadOnlySpan<float> inputMean = default,
        ReadOnlySpan<float> outputMean = default)
    {
        if (sourceDim <= 0) throw new ArgumentOutOfRangeException(nameof(sourceDim));
        if (targetDim <= 0) throw new ArgumentOutOfRangeException(nameof(targetDim));
        if (weightRowMajor.Length != checked(targetDim * sourceDim))
            throw new ArgumentException($"weightRowMajor length ({weightRowMajor.Length}) must equal targetDim * sourceDim ({targetDim * sourceDim}).", nameof(weightRowMajor));
        if (!bias.IsEmpty && bias.Length != targetDim)
            throw new ArgumentException($"bias length ({bias.Length}) must equal targetDim ({targetDim}).", nameof(bias));
        if (!inputMean.IsEmpty && inputMean.Length != sourceDim)
            throw new ArgumentException($"inputMean length ({inputMean.Length}) must equal sourceDim ({sourceDim}).", nameof(inputMean));
        if (!outputMean.IsEmpty && outputMean.Length != targetDim)
            throw new ArgumentException($"outputMean length ({outputMean.Length}) must equal targetDim ({targetDim}).", nameof(outputMean));

        SourceDim = sourceDim;
        TargetDim = targetDim;
        _layers =
        [
            new LayerProjection(
                weightRowMajor.ToArray(),
                bias.IsEmpty ? null : bias.ToArray(),
                inputMean.IsEmpty ? null : inputMean.ToArray(),
                scale)
        ];
        _outputMean = outputMean.IsEmpty ? null : outputMean.ToArray();
    }

    /// <summary>
    /// Loads a <see cref="PlatoKeyProjector"/> from a Hugging Face <c>.safetensors</c> projection key file
    /// supporting <c>F32</c>, <c>F16</c>, and <c>BF16</c> tensors.
    /// </summary>
    public static PlatoKeyProjector Open(string safetensorsPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        using var st = SafetensorsFile.Open(safetensorsPath);

        float globalScale = TryReadScalar(st, "scale") ?? TryReadScalar(st, "alpha") ?? 1.0f;
        float[]? outMean = TryReadVector1D(st, "out_mean", "dst_mean");

        // 1. Check for multi-layer indexed projection weights (layer_0.weight, proj_0.weight, layers.0.weight, ...)
        var indexed = new SortedDictionary<int, (string Key, SafetensorsTensorInfo Info)>();
        foreach (var kvp in st.Tensors)
        {
            var m = LayerWeightRegex().Match(kvp.Key);
            if (m.Success && int.TryParse(m.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int idx))
            {
                indexed[idx] = (kvp.Key, kvp.Value);
            }
        }

        if (indexed.Count > 0)
        {
            var layers = new LayerProjection[indexed.Count];
            int expectedSrc = -1;
            int expectedDst = -1;
            int pos = 0;

            foreach (var (idx, (key, info)) in indexed)
            {
                Validate2DShape(key, info, out int rows, out int cols);
                if (expectedDst < 0)
                {
                    expectedDst = rows;
                    expectedSrc = cols;
                }
                else if (rows != expectedDst || cols != expectedSrc)
                {
                    throw new InvalidDataException($"Layer weight '{key}' shape [{rows}, {cols}] does not match expected [{expectedDst}, {expectedSrc}].");
                }

                float[] w = DecodeToFloatArray(st, info);
                string prefix = key[..^".weight".Length];
                float[]? bias = TryReadVector1D(st, $"{prefix}.bias", $"{prefix}.b");
                if (bias != null && bias.Length != expectedDst)
                    throw new InvalidDataException($"Bias '{prefix}.bias' length {bias.Length} != targetDim {expectedDst}.");

                float[]? inMean = TryReadVector1D(st, $"{prefix}.in_mean", $"{prefix}.src_mean");
                if (inMean != null && inMean.Length != expectedSrc)
                    throw new InvalidDataException($"Input mean '{prefix}.in_mean' length {inMean.Length} != sourceDim {expectedSrc}.");

                float layerScale = TryReadScalar(st, $"{prefix}.scale") ?? globalScale;
                layers[pos++] = new LayerProjection(w, bias, inMean, layerScale);
            }

            if (outMean != null && outMean.Length != expectedDst)
                throw new InvalidDataException($"Output mean length {outMean.Length} != targetDim {expectedDst}.");

            return new PlatoKeyProjector(expectedSrc, expectedDst, layers, outMean);
        }

        // 2. Single-matrix projection weight lookup
        string? weightName = FindFirstTensor(st, "weight", "W", "proj.weight", "rotation", "key.weight");
        if (weightName == null)
        {
            foreach (var kvp in st.Tensors)
            {
                if (kvp.Value.Shape.Length == 2)
                {
                    weightName = kvp.Key;
                    break;
                }
            }
        }

        if (weightName == null)
            throw new InvalidDataException($"No 2D projection weight tensor found in Safetensors file '{safetensorsPath}'.");

        var weightInfo = st.Tensors[weightName];
        Validate2DShape(weightName, weightInfo, out int targetDim, out int sourceDim);
        float[] weightData = DecodeToFloatArray(st, weightInfo);

        float[]? singleBias = TryReadVector1D(st, "bias", "b", "proj.bias", "key.bias");
        if (singleBias != null && singleBias.Length != targetDim)
            throw new InvalidDataException($"Bias length {singleBias.Length} != targetDim {targetDim}.");

        float[]? singleInMean = TryReadVector1D(st, "in_mean", "src_mean");
        if (singleInMean != null && singleInMean.Length != sourceDim)
            throw new InvalidDataException($"Input mean length {singleInMean.Length} != sourceDim {sourceDim}.");

        if (outMean != null && outMean.Length != targetDim)
            throw new InvalidDataException($"Output mean length {outMean.Length} != targetDim {targetDim}.");

        return new PlatoKeyProjector(
            sourceDim,
            targetDim,
            [new LayerProjection(weightData, singleBias, singleInMean, globalScale)],
            outMean);
    }

    /// <summary>
    /// Projects <paramref name="tokenCount"/> source hidden states <c>[tokenCount, SourceDim]</c>
    /// into target diffusion conditioning embeddings <c>[tokenCount, TargetDim]</c> with zero heap allocation.
    /// </summary>
    public void Project(ReadOnlySpan<float> sourceHidden, Span<float> targetConditioning, int tokenCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokenCount < 0)
            throw new ArgumentOutOfRangeException(nameof(tokenCount));
        if (tokenCount == 0)
            return;

        int requiredSrc = checked(tokenCount * SourceDim);
        int requiredDst = checked(tokenCount * TargetDim);
        if (sourceHidden.Length < requiredSrc)
            throw new ArgumentException($"sourceHidden length ({sourceHidden.Length}) < tokenCount * SourceDim ({requiredSrc}).", nameof(sourceHidden));
        if (targetConditioning.Length < requiredDst)
            throw new ArgumentException($"targetConditioning length ({targetConditioning.Length}) < tokenCount * TargetDim ({requiredDst}).", nameof(targetConditioning));

        ref readonly LayerProjection layer = ref _layers[0];
        ProjectSingleLayerCore(in layer, sourceHidden, targetConditioning, tokenCount, accumulate: false);

        if (_outputMean != null)
        {
            AddOutputMean(targetConditioning, _outputMean, tokenCount, TargetDim);
        }
    }

    /// <summary>
    /// Projects multi-layer hidden states into target conditioning embeddings <c>[tokenCount, TargetDim]</c>.
    /// Supports both per-layer indexed projection keys (<c>LayerCount == layerHiddenStates.Length</c>) and
    /// single concatenated projection keys (<c>LayerCount == 1</c> with <c>SourceDim == sum(layerDim)</c>).
    /// </summary>
    public void ProjectMultiLayer(
        ReadOnlySpan<ReadOnlyMemory<float>> layerHiddenStates,
        Span<float> targetConditioning,
        int tokenCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokenCount < 0)
            throw new ArgumentOutOfRangeException(nameof(tokenCount));
        if (layerHiddenStates.IsEmpty)
            throw new ArgumentException("At least one layer hidden state span must be supplied.", nameof(layerHiddenStates));
        if (tokenCount == 0)
            return;

        int requiredDst = checked(tokenCount * TargetDim);
        if (targetConditioning.Length < requiredDst)
            throw new ArgumentException($"targetConditioning length ({targetConditioning.Length}) < tokenCount * TargetDim ({requiredDst}).", nameof(targetConditioning));

        if (_layers.Length > 1)
        {
            if (layerHiddenStates.Length != _layers.Length)
                throw new ArgumentException($"Expected {_layers.Length} layer hidden state tensors, got {layerHiddenStates.Length}.", nameof(layerHiddenStates));

            int requiredSrc = checked(tokenCount * SourceDim);
            for (int l = 0; l < _layers.Length; l++)
            {
                var srcSpan = layerHiddenStates[l].Span;
                if (srcSpan.Length < requiredSrc)
                    throw new ArgumentException($"Layer {l} hidden state length ({srcSpan.Length}) < tokenCount * SourceDim ({requiredSrc}).", nameof(layerHiddenStates));

                ProjectSingleLayerCore(in _layers[l], srcSpan, targetConditioning, tokenCount, accumulate: l > 0);
            }

            if (_outputMean != null)
            {
                AddOutputMean(targetConditioning, _outputMean, tokenCount, TargetDim);
            }
            return;
        }

        // Single concatenated matrix [TargetDim, sum(perLayerDim)]
        int totalPerTokenDim = 0;
        for (int l = 0; l < layerHiddenStates.Length; l++)
        {
            int len = layerHiddenStates[l].Length;
            if (len % tokenCount != 0)
                throw new ArgumentException($"Layer {l} hidden state length ({len}) is not divisible by tokenCount ({tokenCount}).", nameof(layerHiddenStates));
            totalPerTokenDim += len / tokenCount;
        }

        if (totalPerTokenDim != SourceDim)
            throw new ArgumentException($"Concatenated layer hidden dim ({totalPerTokenDim}) does not match SourceDim ({SourceDim}).", nameof(layerHiddenStates));

        float[] rented = ArrayPool<float>.Shared.Rent(checked(tokenCount * SourceDim));
        try
        {
            var concatSpan = rented.AsSpan(0, tokenCount * SourceDim);
            for (int t = 0; t < tokenCount; t++)
            {
                int dstOffset = t * SourceDim;
                for (int l = 0; l < layerHiddenStates.Length; l++)
                {
                    var srcSpan = layerHiddenStates[l].Span;
                    int perLayerDim = srcSpan.Length / tokenCount;
                    srcSpan.Slice(t * perLayerDim, perLayerDim).CopyTo(concatSpan.Slice(dstOffset, perLayerDim));
                    dstOffset += perLayerDim;
                }
            }

            Project(concatSpan, targetConditioning, tokenCount);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    private void ProjectSingleLayerCore(
        in LayerProjection layer,
        ReadOnlySpan<float> sourceHidden,
        Span<float> targetConditioning,
        int tokenCount,
        bool accumulate)
    {
        int srcDim = SourceDim;
        int dstDim = TargetDim;
        float scale = layer.Scale;
        float[]? bias = layer.Bias;
        float[]? inMean = layer.InputMean;

        float[]? rentedCentered = inMean != null && srcDim > 4096 ? ArrayPool<float>.Shared.Rent(srcDim) : null;
        Span<float> stackCentered = inMean != null && srcDim <= 4096 ? stackalloc float[srcDim] : Span<float>.Empty;
        Span<float> centeredRow = rentedCentered != null ? rentedCentered.AsSpan(0, srcDim) : stackCentered;

        try
        {
            fixed (float* pWeights = layer.WeightRowMajor)
            fixed (float* pSrcBase = sourceHidden)
            fixed (float* pDstBase = targetConditioning)
            fixed (float* pCentered = centeredRow)
            {
                for (int t = 0; t < tokenCount; t++)
                {
                    float* xPtr = pSrcBase + (long)t * srcDim;
                    if (inMean != null)
                    {
                        for (int i = 0; i < srcDim; i++)
                        {
                            pCentered[i] = xPtr[i] - inMean[i];
                        }
                        xPtr = pCentered;
                    }

                    float* yPtr = pDstBase + (long)t * dstDim;
                    for (int o = 0; o < dstDim; o++)
                    {
                        float* wRow = pWeights + (long)o * srcDim;
                        float val = QuantKernels.VecDotF32(wRow, xPtr, srcDim) * scale;
                        if (bias != null)
                        {
                            val += bias[o];
                        }
                        if (accumulate)
                        {
                            yPtr[o] += val;
                        }
                        else
                        {
                            yPtr[o] = val;
                        }
                    }
                }
            }
        }
        finally
        {
            if (rentedCentered != null)
            {
                ArrayPool<float>.Shared.Return(rentedCentered);
            }
        }
    }

    private static void AddOutputMean(Span<float> targetConditioning, float[] outputMean, int tokenCount, int targetDim)
    {
        for (int t = 0; t < tokenCount; t++)
        {
            Span<float> row = targetConditioning.Slice(t * targetDim, targetDim);
            for (int o = 0; o < targetDim; o++)
            {
                row[o] += outputMean[o];
            }
        }
    }

    private static string? FindFirstTensor(SafetensorsFile st, params string[] candidates)
    {
        foreach (string c in candidates)
        {
            if (st.ContainsTensor(c))
                return c;
        }
        return null;
    }

    private static void Validate2DShape(string name, SafetensorsTensorInfo info, out int rows, out int cols)
    {
        if (info.Shape.Length != 2 || info.Shape[0] <= 0 || info.Shape[1] <= 0)
            throw new InvalidDataException($"Tensor '{name}' must have a positive 2D shape, found [{string.Join(", ", info.Shape)}].");
        rows = checked((int)info.Shape[0]);
        cols = checked((int)info.Shape[1]);
    }

    private static float? TryReadScalar(SafetensorsFile st, params string[] names)
    {
        string? found = FindFirstTensor(st, names);
        if (found == null) return null;
        var info = st.Tensors[found];
        if (info.ElementCount != 1)
            throw new InvalidDataException($"Scalar tensor '{found}' must have exactly 1 element, found {info.ElementCount}.");
        float[] vals = DecodeToFloatArray(st, info);
        return vals[0];
    }

    private static float[]? TryReadVector1D(SafetensorsFile st, params string[] names)
    {
        string? found = FindFirstTensor(st, names);
        if (found == null) return null;
        var info = st.Tensors[found];
        if (info.Shape.Length != 1)
            throw new InvalidDataException($"Vector tensor '{found}' must be 1D, found rank {info.Shape.Length}.");
        return DecodeToFloatArray(st, info);
    }

    private static float[] DecodeToFloatArray(SafetensorsFile st, SafetensorsTensorInfo info)
    {
        int count = checked((int)info.ElementCount);
        float[] result = new float[count];
        byte* src = st.GetTensorPointer(info.Name);

        switch (info.Dtype)
        {
            case "F32":
                new ReadOnlySpan<float>(src, count).CopyTo(result);
                break;
            case "F16":
            {
                ushort* pHalf = (ushort*)src;
                for (int i = 0; i < count; i++)
                {
                    result[i] = (float)BitConverter.UInt16BitsToHalf(pHalf[i]);
                }
                break;
            }
            case "BF16":
            {
                ushort* pBf16 = (ushort*)src;
                for (int i = 0; i < count; i++)
                {
                    uint f32Bits = (uint)pBf16[i] << 16;
                    result[i] = BitConverter.UInt32BitsToSingle(f32Bits);
                }
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported Safetensors dtype '{info.Dtype}' for PlatoKey tensor '{info.Name}'. Supported: F32, F16, BF16.");
        }

        return result;
    }

    public void Dispose()
    {
        _disposed = true;
    }
}

/// <summary>
/// Pure C# closed-form Ridge regression calibrator for generating Plato's Key cross-encoder projections.
/// Solves <c>(X^T X + lambda * I) W^T = X^T Y</c> via double-precision Cholesky factorization.
/// </summary>
public static class PlatoKeyCalibrator
{
    public static PlatoKeyProjector FitRidge(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim,
        float lambda = 1e-2f,
        bool center = true)
    {
        if (sampleCount <= 0) throw new ArgumentOutOfRangeException(nameof(sampleCount));
        if (sourceDim <= 0) throw new ArgumentOutOfRangeException(nameof(sourceDim));
        if (targetDim <= 0) throw new ArgumentOutOfRangeException(nameof(targetDim));
        if (lambda <= 0f || !float.IsFinite(lambda))
            throw new ArgumentOutOfRangeException(nameof(lambda), "Ridge regularization lambda must be finite and positive.");

        int expectedSrc = checked(sampleCount * sourceDim);
        int expectedDst = checked(sampleCount * targetDim);
        if (sourceMatrix.Length < expectedSrc)
            throw new ArgumentException($"sourceMatrix length ({sourceMatrix.Length}) < sampleCount * sourceDim ({expectedSrc}).", nameof(sourceMatrix));
        if (targetMatrix.Length < expectedDst)
            throw new ArgumentException($"targetMatrix length ({targetMatrix.Length}) < sampleCount * targetDim ({expectedDst}).", nameof(targetMatrix));

        double[] muX = new double[sourceDim];
        double[] muY = new double[targetDim];
        if (center)
        {
            for (int n = 0; n < sampleCount; n++)
            {
                int xOff = n * sourceDim;
                for (int i = 0; i < sourceDim; i++) muX[i] += sourceMatrix[xOff + i];
                int yOff = n * targetDim;
                for (int o = 0; o < targetDim; o++) muY[o] += targetMatrix[yOff + o];
            }
            double invN = 1.0 / sampleCount;
            for (int i = 0; i < sourceDim; i++) muX[i] *= invN;
            for (int o = 0; o < targetDim; o++) muY[o] *= invN;
        }

        // Accumulate symmetric normal matrix A = X^T X + lambda * I [sourceDim, sourceDim]
        // and B = X^T Y [sourceDim, targetDim].
        double[] a = new double[checked(sourceDim * sourceDim)];
        double[] b = new double[checked(sourceDim * targetDim)];

        for (int n = 0; n < sampleCount; n++)
        {
            int xOff = n * sourceDim;
            int yOff = n * targetDim;
            for (int i = 0; i < sourceDim; i++)
            {
                double xi = sourceMatrix[xOff + i] - muX[i];
                int aRow = i * sourceDim;
                for (int j = i; j < sourceDim; j++)
                {
                    double xj = sourceMatrix[xOff + j] - muX[j];
                    a[aRow + j] += xi * xj;
                }
                int bRow = i * targetDim;
                for (int o = 0; o < targetDim; o++)
                {
                    double yo = targetMatrix[yOff + o] - muY[o];
                    b[bRow + o] += xi * yo;
                }
            }
        }

        for (int i = 0; i < sourceDim; i++)
        {
            a[i * sourceDim + i] += lambda;
            for (int j = 0; j < i; j++)
            {
                a[i * sourceDim + j] = a[j * sourceDim + i];
            }
        }

        // Cholesky factorization: A = L * L^T (lower triangular L stored in-place in `a`)
        for (int i = 0; i < sourceDim; i++)
        {
            int iRow = i * sourceDim;
            for (int j = 0; j <= i; j++)
            {
                int jRow = j * sourceDim;
                double sum = a[iRow + j];
                for (int k = 0; k < j; k++)
                {
                    sum -= a[iRow + k] * a[jRow + k];
                }
                if (i == j)
                {
                    if (sum <= 0.0)
                        throw new InvalidOperationException("Normal equations matrix is not positive definite; increase lambda.");
                    a[iRow + j] = Math.Sqrt(sum);
                }
                else
                {
                    a[iRow + j] = sum / a[jRow + j];
                }
            }
        }

        // Solve L * Z = B and L^T * W^T = Z column by column, storing W row-major [targetDim, sourceDim]
        float[] weightRowMajor = new float[checked(targetDim * sourceDim)];
        double[] col = new double[sourceDim];

        for (int o = 0; o < targetDim; o++)
        {
            // Forward substitution: L * z = b[:, o]
            for (int i = 0; i < sourceDim; i++)
            {
                double sum = b[i * targetDim + o];
                int iRow = i * sourceDim;
                for (int k = 0; k < i; k++)
                {
                    sum -= a[iRow + k] * col[k];
                }
                col[i] = sum / a[iRow + i];
            }

            // Backward substitution: L^T * w_o = z
            for (int i = sourceDim - 1; i >= 0; i--)
            {
                double sum = col[i];
                for (int k = i + 1; k < sourceDim; k++)
                {
                    sum -= a[k * sourceDim + i] * col[k];
                }
                col[i] = sum / a[i * sourceDim + i];
            }

            int dstRow = o * sourceDim;
            for (int i = 0; i < sourceDim; i++)
            {
                weightRowMajor[dstRow + i] = (float)col[i];
            }
        }

        if (!center)
        {
            return new PlatoKeyProjector(sourceDim, targetDim, weightRowMajor);
        }

        float[] inMean = new float[sourceDim];
        float[] outMean = new float[targetDim];
        for (int i = 0; i < sourceDim; i++) inMean[i] = (float)muX[i];
        for (int o = 0; o < targetDim; o++) outMean[o] = (float)muY[o];

        return new PlatoKeyProjector(
            sourceDim,
            targetDim,
            weightRowMajor,
            bias: default,
            scale: 1.0f,
            inputMean: inMean,
            outputMean: outMean);
    }
}
