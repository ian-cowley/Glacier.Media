namespace Glacier.Media.Image;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text.Json;
using System.Text.RegularExpressions;
using Glacier.Inference.Format;
using Glacier.Inference.Quant;

/// <summary>
/// Sequence-to-vector token pooling strategies for cross-modal retrieval and conditioning alignment.
/// </summary>
public enum TokenPoolingMode
{
    /// <summary>Uniform average over valid tokens.</summary>
    Mean = 0,
    /// <summary>Selects the last valid (EOS) token.</summary>
    Eos = 1,
    /// <summary>Element-wise maximum over valid tokens.</summary>
    Max = 2,
    /// <summary>L2-norm weighted average emphasizing high-salience semantic tokens.</summary>
    NormWeighted = 3
}

/// <summary>
/// Universal linear / multi-layer hidden-state projector implementing Plato's Key cross-encoder alignment.
/// Allows a lightweight LLM text encoder (e.g. Qwen 3.5 2B/4B or Gemma 4) to emit conditioning embeddings
/// aligned to a much larger diffusion/video model's native text encoder space with zero gradient training.
/// Uses cache-blocked AVX-512/AVX2 <see cref="QuantKernels.SgemmNT"/> for high-throughput batch projection
/// and supports NativeAOT-compatible <c>.safetensors</c> serialization (<c>F32</c>/<c>F16</c>/<c>BF16</c>).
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
    /// Creates an in-memory multi-layer <see cref="PlatoKeyProjector"/> from per-layer row-major weight matrices
    /// (each <c>[targetDim, sourceDim]</c>).
    /// </summary>
    public static PlatoKeyProjector CreateMultiLayer(
        int sourceDim,
        int targetDim,
        IReadOnlyList<float[]> layerWeightsRowMajor,
        IReadOnlyList<float[]?>? layerBiases = null,
        IReadOnlyList<float[]?>? layerInputMeans = null,
        IReadOnlyList<float>? layerScales = null,
        ReadOnlySpan<float> outputMean = default)
    {
        if (sourceDim <= 0) throw new ArgumentOutOfRangeException(nameof(sourceDim));
        if (targetDim <= 0) throw new ArgumentOutOfRangeException(nameof(targetDim));
        ArgumentNullException.ThrowIfNull(layerWeightsRowMajor);
        if (layerWeightsRowMajor.Count == 0)
            throw new ArgumentException("At least one layer weight matrix must be supplied.", nameof(layerWeightsRowMajor));
        if (!outputMean.IsEmpty && outputMean.Length != targetDim)
            throw new ArgumentException($"outputMean length ({outputMean.Length}) must equal targetDim ({targetDim}).", nameof(outputMean));

        int expectedLen = checked(targetDim * sourceDim);
        var layers = new LayerProjection[layerWeightsRowMajor.Count];
        for (int l = 0; l < layers.Length; l++)
        {
            float[] w = layerWeightsRowMajor[l] ?? throw new ArgumentNullException(nameof(layerWeightsRowMajor));
            if (w.Length != expectedLen)
                throw new ArgumentException($"Layer {l} weight length ({w.Length}) != targetDim * sourceDim ({expectedLen}).");

            float[]? b = layerBiases != null && l < layerBiases.Count ? layerBiases[l] : null;
            if (b != null && b.Length != targetDim)
                throw new ArgumentException($"Layer {l} bias length ({b.Length}) != targetDim ({targetDim}).");

            float[]? m = layerInputMeans != null && l < layerInputMeans.Count ? layerInputMeans[l] : null;
            if (m != null && m.Length != sourceDim)
                throw new ArgumentException($"Layer {l} inputMean length ({m.Length}) != sourceDim ({sourceDim}).");

            float s = layerScales != null && l < layerScales.Count ? layerScales[l] : 1.0f;
            layers[l] = new LayerProjection(
                (float[])w.Clone(),
                b != null ? (float[])b.Clone() : null,
                m != null ? (float[])m.Clone() : null,
                s);
        }

        return new PlatoKeyProjector(sourceDim, targetDim, layers, outputMean.IsEmpty ? null : outputMean.ToArray());
    }

    /// <summary>
    /// Returns a read-only view of the row-major weight matrix <c>[TargetDim, SourceDim]</c> for the specified layer.
    /// </summary>
    public ReadOnlySpan<float> GetLayerWeights(int layerIndex = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)layerIndex >= (uint)_layers.Length)
            throw new ArgumentOutOfRangeException(nameof(layerIndex));
        return _layers[layerIndex].WeightRowMajor;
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

            foreach (var (_, (key, info)) in indexed)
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
    /// Serializes this <see cref="PlatoKeyProjector"/> to a NativeAOT-compatible Hugging Face <c>.safetensors</c> file
    /// in <c>F32</c>, <c>F16</c>, or <c>BF16</c> precision (scalars are always persisted as exact <c>F32</c>).
    /// </summary>
    public void Save(string safetensorsPath, string dtype = "F32")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);

        using var fs = new FileStream(safetensorsPath, FileMode.Create, FileAccess.Write, FileShare.None);
        Save(fs, dtype);
    }

    /// <summary>
    /// Serializes this <see cref="PlatoKeyProjector"/> to a <see cref="Stream"/> in Safetensors binary format
    /// using reflection-free <see cref="Utf8JsonWriter"/>.
    /// </summary>
    public void Save(Stream destination, string dtype = "F32")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(destination);

        string normalizedDtype = dtype.ToUpperInvariant();
        if (normalizedDtype is not ("F32" or "F16" or "BF16"))
            throw new NotSupportedException($"Unsupported Safetensors dtype '{dtype}'. Supported: F32, F16, BF16.");

        var entries = new List<(string Name, string Dtype, long[] Shape, byte[] RawBytes)>();

        if (_layers.Length == 1)
        {
            ref readonly LayerProjection l0 = ref _layers[0];
            entries.Add(("weight", normalizedDtype, [TargetDim, SourceDim], EncodeTensorBytes(l0.WeightRowMajor, normalizedDtype)));
            if (l0.Bias != null)
                entries.Add(("bias", normalizedDtype, [TargetDim], EncodeTensorBytes(l0.Bias, normalizedDtype)));
            if (l0.InputMean != null)
                entries.Add(("in_mean", normalizedDtype, [SourceDim], EncodeTensorBytes(l0.InputMean, normalizedDtype)));
            if (MathF.Abs(l0.Scale - 1.0f) >= 1e-7f)
                entries.Add(("scale", "F32", [1], EncodeTensorBytes([l0.Scale], "F32")));
        }
        else
        {
            for (int i = 0; i < _layers.Length; i++)
            {
                ref readonly LayerProjection layer = ref _layers[i];
                string pfx = $"layer_{i}";
                entries.Add(($"{pfx}.weight", normalizedDtype, [TargetDim, SourceDim], EncodeTensorBytes(layer.WeightRowMajor, normalizedDtype)));
                if (layer.Bias != null)
                    entries.Add(($"{pfx}.bias", normalizedDtype, [TargetDim], EncodeTensorBytes(layer.Bias, normalizedDtype)));
                if (layer.InputMean != null)
                    entries.Add(($"{pfx}.in_mean", normalizedDtype, [SourceDim], EncodeTensorBytes(layer.InputMean, normalizedDtype)));
                if (MathF.Abs(layer.Scale - 1.0f) >= 1e-7f)
                    entries.Add(($"{pfx}.scale", "F32", [1], EncodeTensorBytes([layer.Scale], "F32")));
            }
        }

        if (_outputMean != null)
        {
            entries.Add(("out_mean", normalizedDtype, [TargetDim], EncodeTensorBytes(_outputMean, normalizedDtype)));
        }

        // Write JSON header via reflection-free Utf8JsonWriter
        using var headerMs = new MemoryStream(1024);
        using (var writer = new Utf8JsonWriter(headerMs))
        {
            writer.WriteStartObject();
            ulong offset = 0;
            for (int i = 0; i < entries.Count; i++)
            {
                var (name, tensorDtype, shape, raw) = entries[i];
                ulong end = offset + (ulong)raw.Length;

                writer.WriteStartObject(name);
                writer.WriteString("dtype", tensorDtype);
                writer.WriteStartArray("shape");
                for (int d = 0; d < shape.Length; d++)
                    writer.WriteNumberValue(shape[d]);
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(offset);
                writer.WriteNumberValue(end);
                writer.WriteEndArray();
                writer.WriteEndObject();

                offset = end;
            }
            writer.WriteEndObject();
        }

        byte[] headerBytes = headerMs.ToArray();
        Span<byte> lenBuf = stackalloc byte[8];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
        destination.Write(lenBuf);
        destination.Write(headerBytes);

        for (int i = 0; i < entries.Count; i++)
        {
            destination.Write(entries[i].RawBytes);
        }
    }

    /// <summary>
    /// Projects <paramref name="tokenCount"/> source hidden states <c>[tokenCount, SourceDim]</c>
    /// into target diffusion conditioning embeddings <c>[tokenCount, TargetDim]</c> using cache-blocked AVX-512/AVX2 <see cref="QuantKernels.SgemmNT"/>.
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

    /// <summary>
    /// Pools a token sequence <c>[tokenCount, dim]</c> into a single dense vector <c>[dim]</c> for
    /// cross-modal retrieval (<c>Glacier.Vector</c> / <c>Glacier.Rag</c>) with optional L2 normalization.
    /// Zero heap allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PoolTokens(
        ReadOnlySpan<float> sequenceEmbeddings,
        int tokenCount,
        int dim,
        Span<float> pooledOutput,
        TokenPoolingMode mode = TokenPoolingMode.Mean,
        bool l2Normalize = true,
        int validTokenCount = -1)
    {
        if (tokenCount <= 0) throw new ArgumentOutOfRangeException(nameof(tokenCount));
        if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
        if (sequenceEmbeddings.Length < checked(tokenCount * dim))
            throw new ArgumentException("sequenceEmbeddings length < tokenCount * dim.", nameof(sequenceEmbeddings));
        if (pooledOutput.Length < dim)
            throw new ArgumentException("pooledOutput length < dim.", nameof(pooledOutput));

        int valid = validTokenCount > 0 ? Math.Min(validTokenCount, tokenCount) : tokenCount;
        Span<float> dst = pooledOutput.Slice(0, dim);

        switch (mode)
        {
            case TokenPoolingMode.Eos:
                sequenceEmbeddings.Slice((valid - 1) * dim, dim).CopyTo(dst);
                break;

            case TokenPoolingMode.Mean:
            {
                dst.Clear();
                for (int t = 0; t < valid; t++)
                {
                    AddRowInPlace(dst, sequenceEmbeddings.Slice(t * dim, dim));
                }
                ScaleRowInPlace(dst, 1.0f / valid);
                break;
            }

            case TokenPoolingMode.Max:
            {
                sequenceEmbeddings.Slice(0, dim).CopyTo(dst);
                for (int t = 1; t < valid; t++)
                {
                    MaxRowInPlace(dst, sequenceEmbeddings.Slice(t * dim, dim));
                }
                break;
            }

            case TokenPoolingMode.NormWeighted:
            {
                dst.Clear();
                double totalWeight = 0.0;
                for (int t = 0; t < valid; t++)
                {
                    ReadOnlySpan<float> row = sequenceEmbeddings.Slice(t * dim, dim);
                    float w = MathF.Sqrt((float)ComputeNormSqDouble(row));
                    totalWeight += w;
                    if (w > 0f)
                    {
                        FlowMatchingScheduler.AxpyInPlace(dst, row, w);
                    }
                }
                if (totalWeight > 1e-12)
                {
                    ScaleRowInPlace(dst, (float)(1.0 / totalWeight));
                }
                break;
            }

            default:
                throw new ArgumentOutOfRangeException(nameof(mode));
        }

        if (l2Normalize)
        {
            L2NormalizeRows(dst, 1, dim);
        }
    }

    /// <summary>
    /// L2-normalizes each row of <paramref name="vectors"/> (<c>[rowCount, dim]</c>) in place using SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void L2NormalizeRows(Span<float> vectors, int rowCount, int dim, float eps = 1e-12f)
    {
        if (rowCount <= 0 || dim <= 0) return;
        for (int r = 0; r < rowCount; r++)
        {
            Span<float> row = vectors.Slice(r * dim, dim);
            double normSq = ComputeNormSqDouble(row);
            if (normSq > eps)
            {
                ScaleRowInPlace(row, (float)(1.0 / Math.Sqrt(normSq)));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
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
        bool hasScale = MathF.Abs(scale - 1.0f) >= 1e-7f;
        float[]? bias = layer.Bias;
        float[]? inMean = layer.InputMean;

        // If centering is needed OR we must scale while accumulating into existing targetConditioning,
        // prepare [tokenCount, srcDim] in a pooled scratch buffer so SgemmNT executes in a single cache-blocked call.
        bool preScaleInput = hasScale && accumulate;
        bool needsPrep = inMean != null || preScaleInput;
        int srcElems = checked(tokenCount * srcDim);
        float[]? rentedPrep = needsPrep ? ArrayPool<float>.Shared.Rent(srcElems) : null;

        try
        {
            if (needsPrep)
            {
                Span<float> prepSpan = rentedPrep!.AsSpan(0, srcElems);
                PrepareInputRows(sourceHidden.Slice(0, srcElems), inMean, preScaleInput ? scale : 1.0f, tokenCount, srcDim, prepSpan);
            }

            fixed (float* pWeights = layer.WeightRowMajor)
            fixed (float* pSrcRaw = sourceHidden)
            fixed (float* pPrep = rentedPrep)
            fixed (float* pDstBase = targetConditioning)
            fixed (float* pBias = bias)
            {
                float* aPtr = needsPrep ? pPrep : pSrcRaw;

                if (!hasScale || preScaleInput)
                {
                    // Single cache-blocked AVX-512/AVX2 multi-threaded SGEMM:
                    // C[tokenCount, dstDim] = A[tokenCount, srcDim] * W^T[dstDim, srcDim] (+ bias)
                    QuantKernels.SgemmNT(aPtr, pWeights, pDstBase, tokenCount, dstDim, srcDim, pBias, accumulate);
                }
                else
                {
                    // !accumulate && hasScale: GEMM first, then fused SIMD y = y * scale + bias
                    QuantKernels.SgemmNT(aPtr, pWeights, pDstBase, tokenCount, dstDim, srcDim, bias: null, accumulate: false);
                    ApplyScaleAndBias(targetConditioning.Slice(0, checked(tokenCount * dstDim)), scale, bias, tokenCount, dstDim);
                }
            }
        }
        finally
        {
            if (rentedPrep != null)
            {
                ArrayPool<float>.Shared.Return(rentedPrep);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PrepareInputRows(
        ReadOnlySpan<float> src,
        float[]? inMean,
        float scale,
        int tokenCount,
        int srcDim,
        Span<float> dst)
    {
        bool hasScale = MathF.Abs(scale - 1.0f) >= 1e-7f;
        ref float pSrcBase = ref MemoryMarshal.GetReference(src);
        ref float pDstBase = ref MemoryMarshal.GetReference(dst);

        if (inMean != null)
        {
            ref float pMean = ref MemoryMarshal.GetArrayDataReference(inMean);
            for (int t = 0; t < tokenCount; t++)
            {
                nuint rowOff = (nuint)(t * srcDim);
                int i = 0;
                if (Vector512.IsHardwareAccelerated && srcDim >= 16)
                {
                    var vScale = Vector512.Create(scale);
                    for (; i <= srcDim - 16; i += 16)
                    {
                        var vx = Vector512.LoadUnsafe(ref pSrcBase, rowOff + (nuint)i) - Vector512.LoadUnsafe(ref pMean, (nuint)i);
                        if (hasScale) vx *= vScale;
                        vx.StoreUnsafe(ref pDstBase, rowOff + (nuint)i);
                    }
                }
                if (Vector256.IsHardwareAccelerated && i <= srcDim - 8)
                {
                    var vScale = Vector256.Create(scale);
                    for (; i <= srcDim - 8; i += 8)
                    {
                        var vx = Vector256.LoadUnsafe(ref pSrcBase, rowOff + (nuint)i) - Vector256.LoadUnsafe(ref pMean, (nuint)i);
                        if (hasScale) vx *= vScale;
                        vx.StoreUnsafe(ref pDstBase, rowOff + (nuint)i);
                    }
                }
                for (; i < srcDim; i++)
                {
                    float v = Unsafe.Add(ref pSrcBase, (nint)(rowOff + (nuint)i)) - Unsafe.Add(ref pMean, i);
                    Unsafe.Add(ref pDstBase, (nint)(rowOff + (nuint)i)) = hasScale ? v * scale : v;
                }
            }
        }
        else
        {
            int total = tokenCount * srcDim;
            int i = 0;
            if (Vector512.IsHardwareAccelerated && total >= 16)
            {
                var vScale = Vector512.Create(scale);
                for (; i <= total - 16; i += 16)
                    (Vector512.LoadUnsafe(ref pSrcBase, (nuint)i) * vScale).StoreUnsafe(ref pDstBase, (nuint)i);
            }
            if (Vector256.IsHardwareAccelerated && i <= total - 8)
            {
                var vScale = Vector256.Create(scale);
                for (; i <= total - 8; i += 8)
                    (Vector256.LoadUnsafe(ref pSrcBase, (nuint)i) * vScale).StoreUnsafe(ref pDstBase, (nuint)i);
            }
            for (; i < total; i++)
                Unsafe.Add(ref pDstBase, i) = Unsafe.Add(ref pSrcBase, i) * scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyScaleAndBias(Span<float> dst, float scale, float[]? bias, int tokenCount, int dstDim)
    {
        ref float pDst = ref MemoryMarshal.GetReference(dst);
        if (bias != null)
        {
            ref float pBias = ref MemoryMarshal.GetArrayDataReference(bias);
            for (int t = 0; t < tokenCount; t++)
            {
                nuint rowOff = (nuint)(t * dstDim);
                int o = 0;
                if (Vector512.IsHardwareAccelerated && dstDim >= 16)
                {
                    var vScale = Vector512.Create(scale);
                    for (; o <= dstDim - 16; o += 16)
                    {
                        var vy = Vector512.LoadUnsafe(ref pDst, rowOff + (nuint)o);
                        var vb = Vector512.LoadUnsafe(ref pBias, (nuint)o);
                        Vector512.FusedMultiplyAdd(vy, vScale, vb).StoreUnsafe(ref pDst, rowOff + (nuint)o);
                    }
                }
                if (Vector256.IsHardwareAccelerated && o <= dstDim - 8)
                {
                    var vScale = Vector256.Create(scale);
                    for (; o <= dstDim - 8; o += 8)
                    {
                        var vy = Vector256.LoadUnsafe(ref pDst, rowOff + (nuint)o);
                        var vb = Vector256.LoadUnsafe(ref pBias, (nuint)o);
                        Vector256.FusedMultiplyAdd(vy, vScale, vb).StoreUnsafe(ref pDst, rowOff + (nuint)o);
                    }
                }
                for (; o < dstDim; o++)
                {
                    ref float cell = ref Unsafe.Add(ref pDst, (nint)(rowOff + (nuint)o));
                    cell = cell * scale + Unsafe.Add(ref pBias, o);
                }
            }
        }
        else
        {
            ScaleRowInPlace(dst, scale);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddOutputMean(Span<float> targetConditioning, float[] outputMean, int tokenCount, int targetDim)
    {
        for (int t = 0; t < tokenCount; t++)
        {
            AddRowInPlace(targetConditioning.Slice(t * targetDim, targetDim), outputMean);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddRowInPlace(Span<float> dst, ReadOnlySpan<float> src)
    {
        int len = dst.Length;
        ref float pd = ref MemoryMarshal.GetReference(dst);
        ref float ps = ref MemoryMarshal.GetReference(src);
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            for (; i <= len - 16; i += 16)
                (Vector512.LoadUnsafe(ref pd, (nuint)i) + Vector512.LoadUnsafe(ref ps, (nuint)i)).StoreUnsafe(ref pd, (nuint)i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            for (; i <= len - 8; i += 8)
                (Vector256.LoadUnsafe(ref pd, (nuint)i) + Vector256.LoadUnsafe(ref ps, (nuint)i)).StoreUnsafe(ref pd, (nuint)i);
        }
        for (; i < len; i++)
            Unsafe.Add(ref pd, i) += Unsafe.Add(ref ps, i);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MaxRowInPlace(Span<float> dst, ReadOnlySpan<float> src)
    {
        int len = dst.Length;
        ref float pd = ref MemoryMarshal.GetReference(dst);
        ref float ps = ref MemoryMarshal.GetReference(src);
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            for (; i <= len - 16; i += 16)
                Vector512.Max(Vector512.LoadUnsafe(ref pd, (nuint)i), Vector512.LoadUnsafe(ref ps, (nuint)i)).StoreUnsafe(ref pd, (nuint)i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            for (; i <= len - 8; i += 8)
                Vector256.Max(Vector256.LoadUnsafe(ref pd, (nuint)i), Vector256.LoadUnsafe(ref ps, (nuint)i)).StoreUnsafe(ref pd, (nuint)i);
        }
        for (; i < len; i++)
        {
            float s = Unsafe.Add(ref ps, i);
            ref float d = ref Unsafe.Add(ref pd, i);
            if (s > d) d = s;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleRowInPlace(Span<float> data, float scale)
    {
        int len = data.Length;
        ref float pd = ref MemoryMarshal.GetReference(data);
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vs = Vector512.Create(scale);
            for (; i <= len - 16; i += 16)
                (Vector512.LoadUnsafe(ref pd, (nuint)i) * vs).StoreUnsafe(ref pd, (nuint)i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vs = Vector256.Create(scale);
            for (; i <= len - 8; i += 8)
                (Vector256.LoadUnsafe(ref pd, (nuint)i) * vs).StoreUnsafe(ref pd, (nuint)i);
        }
        for (; i < len; i++)
            Unsafe.Add(ref pd, i) *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static double ComputeNormSqDouble(ReadOnlySpan<float> data)
    {
        int len = data.Length;
        ref float pd = ref MemoryMarshal.GetReference(data);
        double acc = 0.0;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var lo = Vector512<double>.Zero;
            var hi = Vector512<double>.Zero;
            for (; i <= len - 16; i += 16)
            {
                var (a, b) = Vector512.Widen(Vector512.LoadUnsafe(ref pd, (nuint)i));
                lo = Vector512.FusedMultiplyAdd(a, a, lo);
                hi = Vector512.FusedMultiplyAdd(b, b, hi);
            }
            acc += Vector512.Sum(lo + hi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var lo = Vector256<double>.Zero;
            var hi = Vector256<double>.Zero;
            for (; i <= len - 8; i += 8)
            {
                var (a, b) = Vector256.Widen(Vector256.LoadUnsafe(ref pd, (nuint)i));
                lo = Vector256.FusedMultiplyAdd(a, a, lo);
                hi = Vector256.FusedMultiplyAdd(b, b, hi);
            }
            acc += Vector256.Sum(lo + hi);
        }
        for (; i < len; i++)
        {
            double v = Unsafe.Add(ref pd, i);
            acc += v * v;
        }
        return acc;
    }

    private static byte[] EncodeTensorBytes(ReadOnlySpan<float> data, string dtype)
    {
        switch (dtype)
        {
            case "F32":
                return MemoryMarshal.AsBytes(data).ToArray();

            case "F16":
            {
                byte[] raw = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++)
                {
                    ushort bits = BitConverter.HalfToUInt16Bits((Half)data[i]);
                    raw[i * 2] = (byte)(bits & 0xFF);
                    raw[i * 2 + 1] = (byte)(bits >> 8);
                }
                return raw;
            }

            case "BF16":
            {
                byte[] raw = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++)
                {
                    float val = data[i];
                    ushort bf16;
                    if (float.IsNaN(val))
                    {
                        bf16 = 0x7FC0;
                    }
                    else
                    {
                        uint bits = BitConverter.SingleToUInt32Bits(val);
                        uint roundingBias = 0x7FFFu + ((bits >> 16) & 1u);
                        bf16 = (ushort)((bits + roundingBias) >> 16);
                    }
                    raw[i * 2] = (byte)(bf16 & 0xFF);
                    raw[i * 2 + 1] = (byte)(bf16 >> 8);
                }
                return raw;
            }

            default:
                throw new NotSupportedException($"Unsupported Safetensors dtype '{dtype}'.");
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
