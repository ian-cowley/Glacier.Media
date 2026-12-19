namespace Glacier.Media.Vision;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Media.Video;

/// <summary>
/// Optional visual token compression mode applied by <see cref="GgufVisionEncoder"/> after projection.
/// </summary>
public enum VisionTokenCompressionMode
{
    /// <summary>Keep all projected visual tokens uncompressed.</summary>
    None = 0,
    /// <summary>CVPR 2025 DivPrune Max-Min Diversity pruning preserving spatial token ordering.</summary>
    DivPrune = 1,
    /// <summary>Iterative Bipartite Soft Matching Token Merging (ToMe) conserving total mass and weighted centroid.</summary>
    ToMe = 2
}

/// <summary>
/// Inference configuration for <see cref="GgufVisionEncoder"/>.
/// </summary>
public sealed record GgufVisionEncodeOptions
{
    /// <summary>Maximum soft visual tokens for dynamic aspect-preserving resizing (Gemma4v default: 280).</summary>
    public int MaxSoftTokens { get; init; } = 280;

    /// <summary>Optional target width override (must be a multiple of <c>PatchSize * SpatialPoolKernel</c>).</summary>
    public int? TargetWidth { get; init; }

    /// <summary>Optional target height override (must be a multiple of <c>PatchSize * SpatialPoolKernel</c>).</summary>
    public int? TargetHeight { get; init; }

    /// <summary>SIMD resampling kernel used by <see cref="VisionPreprocessor"/>.</summary>
    public ResizeKernel ResizeKernel { get; init; } = ResizeKernel.Bicubic;

    /// <summary>Optional training-free visual token compression (<see cref="VisualTokenCompressor"/>).</summary>
    public VisionTokenCompressionMode CompressionMode { get; init; } = VisionTokenCompressionMode.None;

    /// <summary>Target fraction of tokens retained when <see cref="CompressionMode"/> is enabled.</summary>
    public float KeepRatio { get; init; } = 0.5f;

    /// <summary>Optional explicit output token count when <see cref="CompressionMode"/> is enabled.</summary>
    public int? MaxOutputTokens { get; init; }

    public static GgufVisionEncodeOptions Default { get; } = new();
}

/// <summary>
/// Encoded visual token representation emitted by <see cref="GgufVisionEncoder"/>.
/// </summary>
public sealed class GgufVisionResult
{
    public float[] Embeddings { get; }
    public int TokenCount { get; }
    public int OriginalTokenCount { get; }
    public int OutputDim { get; }
    public int GridH { get; }
    public int GridW { get; }
    public int[]? SelectedTokenIndices { get; }
    public float[]? TokenMasses { get; }

    public GgufVisionResult(
        float[] embeddings,
        int tokenCount,
        int originalTokenCount,
        int outputDim,
        int gridH,
        int gridW,
        int[]? selectedTokenIndices = null,
        float[]? tokenMasses = null)
    {
        Embeddings = embeddings;
        TokenCount = tokenCount;
        OriginalTokenCount = originalTokenCount;
        OutputDim = outputDim;
        GridH = gridH;
        GridW = gridW;
        SelectedTokenIndices = selectedTokenIndices;
        TokenMasses = tokenMasses;
    }

    /// <summary>
    /// Computes an L2-normalized mean-pooled embedding vector <c>[OutputDim]</c> across all visual tokens
    /// (weighting by <see cref="TokenMasses"/> when ToMe compression was applied).
    /// </summary>
    public float[] MeanPoolAndL2Normalize()
    {
        var pooled = new float[OutputDim];
        if (TokenCount == 0 || OutputDim == 0) return pooled;

        double totalWeight = 0.0;
        for (int t = 0; t < TokenCount; t++)
        {
            float w = TokenMasses != null ? TokenMasses[t] : 1.0f;
            totalWeight += w;
            int off = t * OutputDim;
            for (int d = 0; d < OutputDim; d++)
            {
                pooled[d] += Embeddings[off + d] * w;
            }
        }

        double normSq = 0.0;
        float invW = totalWeight > 0.0 ? (float)(1.0 / totalWeight) : 0f;
        for (int d = 0; d < OutputDim; d++)
        {
            pooled[d] *= invW;
            normSq += (double)pooled[d] * pooled[d];
        }

        float invNorm = normSq > 1e-12 ? (float)(1.0 / Math.Sqrt(normSq)) : 0f;
        for (int d = 0; d < OutputDim; d++) pooled[d] *= invNorm;
        return pooled;
    }
}

/// <summary>
/// Production pure-C# .NET 10 Native AOT GGUF Vision Transformer (<c>mmproj</c>) encoder.
/// Loads quantized and floating-point multimodal projector GGUF weights (<c>Q4_K</c>, <c>Q5_K</c>, <c>Q6_K</c>,
/// <c>Q8_0</c>, <c>F16</c>, <c>BF16</c>, <c>F32</c>) including EmbeddingGemma 2 (<c>gemma4v</c>) and standard
/// <c>clip.vision.*</c> (CLIP / SigLIP) vision towers. Executes quantized projections via
/// <see cref="QuantKernels.MatMulBatch"/> and FP32 projections via <see cref="QuantKernels.SgemmNT"/>,
/// AVX-512/AVX2 tiled online-softmax FlashAttention (<see cref="RadialBlockSparseAttention.ForwardDense"/>),
/// SIMD <see cref="VisionPreprocessor"/> patchification, and optional <see cref="VisualTokenCompressor"/> pruning/merging.
/// </summary>
public sealed unsafe class GgufVisionEncoder : IDisposable
{
    private readonly GgufFile _gguf;
    private readonly bool _ownsGguf;
    private readonly VisionBlock[] _blocks;
    private readonly float[] _patchWeight;       // [HiddenDim, PatchDim] in (py, px, c) order
    private readonly float[]? _patchBias;        // [HiddenDim]
    private readonly float[]? _classEmbedding;   // [HiddenDim]
    private readonly float[]? _posTable1D;       // [NumPos, HiddenDim] (standard CLIP/SigLIP)
    private readonly float* _posX;               // [PosTableSize, HiddenDim] (Gemma4v factorized X)
    private readonly float* _posY;               // [PosTableSize, HiddenDim] (Gemma4v factorized Y)
    private readonly int _posTableSize;
    private readonly float[]? _postNormWeight;   // [HiddenDim] (v.post_ln.weight)
    private readonly float[]? _postNormBias;     // [HiddenDim] (v.post_ln.bias)
    private readonly LinearTensor? _proj0;       // mm.input_projection.weight or mm.0.weight
    private readonly LinearTensor? _proj1;       // mm.2.weight (2-layer MLP projector)
    private readonly float[] _ropeInvFreq;
    private bool _disposed;

    public string ProjectorType { get; }
    public bool IsGemma4Vision { get; }
    public int NumLayers { get; }
    public int HiddenDim { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int FfnDim { get; }
    public int PatchSize { get; }
    public int ImageSize { get; }
    public int SpatialPoolKernel { get; }
    public int OutputDim { get; }
    public float LayerNormEpsilon { get; }
    public bool UseSigLipNormalization { get; }

    private sealed class LinearTensor
    {
        public required GgufTensorInfo Weight;
        public required byte* WeightPtr;
        public required int InDim;
        public required int OutDim;
        public float[]? Bias;
    }

    private sealed class VisionBlock
    {
        public required LinearTensor Q, K, V, Out;
        public LinearTensor? FfnGate;
        public required LinearTensor FfnUp, FfnDown;
        public required float[] Ln1Weight;
        public float[]? Ln1Bias;
        public float[]? QNormWeight, KNormWeight;
        public float[]? PostAttnNormWeight;
        public required float[] Ln2Weight;
        public float[]? Ln2Bias;
        public float[]? PostFfnNormWeight;
    }

    public GgufVisionEncoder(GgufFile gguf, bool ownsGguf = true)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        _gguf = gguf;
        _ownsGguf = ownsGguf;

        ProjectorType = gguf.GetMetadataString("clip.vision.projector_type", "mlp");
        IsGemma4Vision = string.Equals(ProjectorType, "gemma4v", StringComparison.OrdinalIgnoreCase)
            || (gguf.Tensors.ContainsKey("v.blk.0.attn_post_norm.weight") && gguf.Tensors.ContainsKey("mm.input_projection.weight"));

        NumLayers = (int)gguf.GetMetadataUInt32("clip.vision.block_count", InferBlockCount(gguf));
        if (NumLayers <= 0)
            throw new InvalidDataException("GGUF file does not contain any vision transformer blocks (v.blk.0.*).");

        HiddenDim = (int)gguf.GetMetadataUInt32("clip.vision.embedding_length", InferHiddenDim(gguf));
        NumHeads = (int)gguf.GetMetadataUInt32("clip.vision.attention.head_count", (uint)Math.Max(1, HiddenDim / 64));
        if (HiddenDim <= 0 || NumHeads <= 0 || HiddenDim % NumHeads != 0)
            throw new InvalidDataException($"Invalid vision transformer dimensions: HiddenDim={HiddenDim}, NumHeads={NumHeads}.");
        HeadDim = HiddenDim / NumHeads;
        FfnDim = (int)gguf.GetMetadataUInt32("clip.vision.feed_forward_length", InferFfnDim(gguf, HiddenDim));
        PatchSize = (int)gguf.GetMetadataUInt32("clip.vision.patch_size", InferPatchSize(gguf));
        ImageSize = (int)gguf.GetMetadataUInt32("clip.vision.image_size", 224u);
        if (FfnDim <= 0 || PatchSize <= 0 || ImageSize <= 0)
            throw new InvalidDataException($"Invalid vision model metadata: FfnDim={FfnDim}, PatchSize={PatchSize}, ImageSize={ImageSize}.");
        SpatialPoolKernel = IsGemma4Vision ? 3 : (int)gguf.GetMetadataUInt32("clip.vision.spatial_merge_size", 1u);
        LayerNormEpsilon = gguf.GetMetadataSingle("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        UseSigLipNormalization = IsGemma4Vision ||
            ProjectorType.Contains("siglip", StringComparison.OrdinalIgnoreCase) ||
            gguf.GetMetadataString("general.name", string.Empty).Contains("siglip", StringComparison.OrdinalIgnoreCase);

        // 1. Load & orient v.patch_embd.weight into [HiddenDim, PatchSize * PatchSize * 3] (py, px, c) order
        var peInfo = RequireTensor(gguf, "v.patch_embd.weight");
        _patchWeight = LoadPatchEmbeddingWeight(gguf, peInfo, PatchSize, HiddenDim);
        _patchBias = TryLoadVector(gguf, "v.patch_embd.bias", HiddenDim);
        _classEmbedding = TryLoadVector(gguf, "v.class_embd", HiddenDim);

        // 2. Load positional embedding table (either Gemma4v 3D [Hidden, PosTable, 2] or standard 2D [Hidden, NumPos])
        if (gguf.Tensors.TryGetValue("v.position_embd.weight", out var posInfo))
        {
            if (posInfo.Dimensions.Length == 3 && (int)posInfo.Dimensions[2] == 2)
            {
                if (posInfo.Type != GgufType.F32)
                    throw new NotSupportedException($"Factorized 3D position table requires F32, got {posInfo.Type}.");
                if (posInfo.Dimensions[0] != (ulong)HiddenDim)
                    throw new InvalidDataException($"Factorized 3D position table hidden dim {posInfo.Dimensions[0]} != {HiddenDim}.");
                _posTableSize = checked((int)posInfo.Dimensions[1]);
                ulong requiredBytes = (ulong)_posTableSize * (ulong)HiddenDim * 2UL * sizeof(float);
                if (posInfo.GetByteSize() < requiredBytes)
                    throw new InvalidDataException($"Factorized 3D position table byte size {posInfo.GetByteSize()} < required {requiredBytes}.");
                _posX = (float*)gguf.GetTensorPointer(posInfo);
                _posY = _posX + (long)_posTableSize * HiddenDim;
            }
            else
            {
                if (posInfo.ElementCount > int.MaxValue)
                    throw new InvalidDataException($"Position embedding element count {posInfo.ElementCount} exceeds limit.");
                int totalElems = (int)posInfo.ElementCount;
                _posTable1D = LoadTensorAsFloats(gguf, posInfo, totalElems);
                _posTableSize = totalElems / HiddenDim;
            }
        }

        // 3. Load transformer blocks
        _blocks = new VisionBlock[NumLayers];
        for (int i = 0; i < NumLayers; i++)
        {
            string p = $"v.blk.{i}.";
            _blocks[i] = new VisionBlock
            {
                Q = LoadLinear(gguf, p + "attn_q.weight", p + "attn_q.bias", HiddenDim, HiddenDim),
                K = LoadLinear(gguf, p + "attn_k.weight", p + "attn_k.bias", HiddenDim, HiddenDim),
                V = LoadLinear(gguf, p + "attn_v.weight", p + "attn_v.bias", HiddenDim, HiddenDim),
                Out = LoadLinear(gguf, p + "attn_out.weight", p + "attn_out.bias", HiddenDim, HiddenDim),
                FfnGate = TryLoadLinear(gguf, p + "ffn_gate.weight", p + "ffn_gate.bias", HiddenDim, FfnDim),
                FfnUp = LoadLinear(gguf, p + "ffn_up.weight", p + "ffn_up.bias", HiddenDim, FfnDim),
                FfnDown = LoadLinear(gguf, p + "ffn_down.weight", p + "ffn_down.bias", FfnDim, HiddenDim),
                Ln1Weight = LoadVector(gguf, p + "ln1.weight", HiddenDim),
                Ln1Bias = TryLoadVector(gguf, p + "ln1.bias", HiddenDim),
                QNormWeight = TryLoadVector(gguf, p + "attn_q_norm.weight", HeadDim),
                KNormWeight = TryLoadVector(gguf, p + "attn_k_norm.weight", HeadDim),
                PostAttnNormWeight = TryLoadVector(gguf, p + "attn_post_norm.weight", HiddenDim),
                Ln2Weight = LoadVector(gguf, p + "ln2.weight", HiddenDim),
                Ln2Bias = TryLoadVector(gguf, p + "ln2.bias", HiddenDim),
                PostFfnNormWeight = TryLoadVector(gguf, p + "ffn_post_norm.weight", HiddenDim)
            };
        }

        _postNormWeight = TryLoadVector(gguf, "v.post_ln.weight", HiddenDim);
        _postNormBias = TryLoadVector(gguf, "v.post_ln.bias", HiddenDim);

        // 4. Multimodal projector (mm.input_projection.weight or mm.0 / mm.2 MLP)
        int configuredProjDim = (int)gguf.GetMetadataUInt32("clip.vision.projection_dim", 0u);
        if (gguf.Tensors.TryGetValue("mm.input_projection.weight", out var mmIn))
        {
            int outDim = (int)mmIn.Dimensions[1];
            int inDim = (int)mmIn.Dimensions[0];
            _proj0 = LoadLinear(gguf, "mm.input_projection.weight", "mm.input_projection.bias", inDim, outDim);
            OutputDim = outDim;
        }
        else if (gguf.Tensors.TryGetValue("mm.0.weight", out var mm0))
        {
            int in0 = (int)mm0.Dimensions[0];
            int out0 = (int)mm0.Dimensions[1];
            _proj0 = LoadLinear(gguf, "mm.0.weight", "mm.0.bias", in0, out0);
            if (gguf.Tensors.TryGetValue("mm.2.weight", out var mm2))
            {
                int in2 = (int)mm2.Dimensions[0];
                int out2 = (int)mm2.Dimensions[1];
                _proj1 = LoadLinear(gguf, "mm.2.weight", "mm.2.bias", in2, out2);
                OutputDim = out2;
            }
            else
            {
                OutputDim = out0;
            }
        }
        else
        {
            OutputDim = configuredProjDim > 0 ? configuredProjDim : HiddenDim;
        }

        // Axial 2D RoPE inverse frequencies (Gemma4v base = 100.0 over HeadDim / 4 pairs per axis)
        int quarterHead = Math.Max(1, HeadDim / 4);
        _ropeInvFreq = new float[quarterHead];
        double ropeBase = IsGemma4Vision ? 100.0 : 10000.0;
        for (int i = 0; i < quarterHead; i++)
        {
            _ropeInvFreq[i] = (float)Math.Pow(ropeBase, -(double)i / quarterHead);
        }
    }

    /// <summary>
    /// Opens a GGUF multimodal vision projector (<c>mmproj-*.gguf</c>) from disk.
    /// </summary>
    public static GgufVisionEncoder Open(string ggufPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        var gguf = GgufFile.Open(ggufPath);
        try
        {
            return new GgufVisionEncoder(gguf, ownsGguf: true);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Computes the aspect-preserving target image resolution rounded down to multiples of
    /// <c>PatchSize * SpatialPoolKernel</c> (matching <c>Gemma4ImageProcessor</c> when <see cref="IsGemma4Vision"/> is true).
    /// </summary>
    public (int TargetWidth, int TargetHeight) ComputeTargetResolution(int srcWidth, int srcHeight, GgufVisionEncodeOptions? options = null)
    {
        var opts = options ?? GgufVisionEncodeOptions.Default;
        int sideUnit = checked(PatchSize * Math.Max(1, SpatialPoolKernel));

        if (opts.TargetWidth.HasValue && opts.TargetHeight.HasValue)
        {
            int w = Math.Max(sideUnit, (opts.TargetWidth.Value / sideUnit) * sideUnit);
            int h = Math.Max(sideUnit, (opts.TargetHeight.Value / sideUnit) * sideUnit);
            return (w, h);
        }

        if (IsGemma4Vision)
        {
            int maxSoft = Math.Max(1, opts.MaxSoftTokens);
            int maxPatches = maxSoft * SpatialPoolKernel * SpatialPoolKernel;
            double factor = Math.Sqrt((double)maxPatches * PatchSize * PatchSize / ((double)srcHeight * srcWidth));
            int th = (int)Math.Floor(factor * srcHeight / sideUnit) * sideUnit;
            int tw = (int)Math.Floor(factor * srcWidth / sideUnit) * sideUnit;
            int maxSide = maxSoft * sideUnit;
            if (th == 0 && tw == 0) { th = sideUnit; tw = sideUnit; }
            else if (th == 0) { th = sideUnit; tw = Math.Max(sideUnit, Math.Min((int)Math.Floor((double)srcWidth / srcHeight) * sideUnit, maxSide)); }
            else if (tw == 0) { tw = sideUnit; th = Math.Max(sideUnit, Math.Min((int)Math.Floor((double)srcHeight / srcWidth) * sideUnit, maxSide)); }
            return (tw, th);
        }

        int fixedSide = Math.Max(sideUnit, (ImageSize / sideUnit) * sideUnit);
        return (fixedSide, fixedSide);
    }

    /// <summary>
    /// Preprocesses an RGB24 (or RGBA32) image via SIMD <see cref="VisionPreprocessor"/> and encodes it
    /// through the GGUF Vision Transformer + multimodal projector, with optional <see cref="VisualTokenCompressor"/> pruning/merging.
    /// </summary>
    public GgufVisionResult EncodeImage(
        ReadOnlySpan<byte> pixels,
        int width,
        int height,
        int channels = 3,
        GgufVisionEncodeOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (channels is not (3 or 4)) throw new ArgumentOutOfRangeException(nameof(channels), "channels must be 3 (RGB) or 4 (RGBA).");
        if (pixels.Length < checked(width * height * channels))
            throw new ArgumentException("Pixel buffer smaller than width * height * channels.", nameof(pixels));

        var opts = options ?? GgufVisionEncodeOptions.Default;
        var (targetW, targetH) = ComputeTargetResolution(width, height, opts);
        int gridW = targetW / PatchSize;
        int gridH = targetH / PatchSize;
        int numPatches = gridW * gridH;
        int patchDim = PatchSize * PatchSize * 3;

        float[] patchBuf = ArrayPool<float>.Shared.Rent(checked(numPatches * patchDim));
        try
        {
            VisionPreprocessor.ExtractPatches(
                pixels, width, height, channels,
                targetW, targetH, PatchSize,
                patchBuf.AsSpan(0, numPatches * patchDim),
                useSigLipNorm: UseSigLipNormalization,
                kernel: opts.ResizeKernel);

            return EncodePatches(patchBuf.AsSpan(0, numPatches * patchDim), gridH, gridW, opts);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(patchBuf);
        }
    }

    /// <summary>
    /// Encodes pre-normalized patches <c>[gridH * gridW, PatchSize * PatchSize * 3]</c> (in <c>(py, px, c)</c> order)
    /// through all GGUF Vision Transformer layers, optional spatial pooling &amp; multimodal projection,
    /// and optional <see cref="VisualTokenCompressor"/> compression.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public GgufVisionResult EncodePatches(
        ReadOnlySpan<float> normalizedPatches,
        int gridH,
        int gridW,
        GgufVisionEncodeOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (gridH <= 0 || gridW <= 0) throw new ArgumentOutOfRangeException(nameof(gridH));

        int numPatches = checked(gridH * gridW);
        int patchDim = PatchSize * PatchSize * 3;
        if (normalizedPatches.Length < checked(numPatches * patchDim))
            throw new ArgumentException("normalizedPatches length < gridH * gridW * patchDim.", nameof(normalizedPatches));
        if (IsGemma4Vision && (gridH % SpatialPoolKernel != 0 || gridW % SpatialPoolKernel != 0))
            throw new ArgumentException($"Gemma4v patch grid ({gridH}x{gridW}) must be divisible by SpatialPoolKernel ({SpatialPoolKernel}).");

        var opts = options ?? GgufVisionEncodeOptions.Default;
        bool hasCls = _classEmbedding != null && !IsGemma4Vision;
        int seqLen = numPatches + (hasCls ? 1 : 0);

        // Rent pooled working activations
        int hiddenTotal = checked(seqLen * HiddenDim);
        int ffnTotal = checked(seqLen * FfnDim);

        float[] h = ArrayPool<float>.Shared.Rent(hiddenTotal);
        float[] normed = ArrayPool<float>.Shared.Rent(hiddenTotal);
        float[] tmp = ArrayPool<float>.Shared.Rent(hiddenTotal);
        float[] q = ArrayPool<float>.Shared.Rent(hiddenTotal);
        float[] k = ArrayPool<float>.Shared.Rent(hiddenTotal);
        float[] v = ArrayPool<float>.Shared.Rent(hiddenTotal);
        float[] att = ArrayPool<float>.Shared.Rent(hiddenTotal);
        float[] ffnUp = ArrayPool<float>.Shared.Rent(ffnTotal);
        float[]? ffnGate = _blocks[0].FfnGate != null ? ArrayPool<float>.Shared.Rent(ffnTotal) : null;

        try
        {
            int patchStartTok = hasCls ? 1 : 0;

            // 1. Patch Embedding Projection via AVX-512 QuantKernels.SgemmNT: [numPatches, patchDim] x [HiddenDim, patchDim]^T
            fixed (float* pPatches = normalizedPatches, pPatchW = _patchWeight, pPatchB = _patchBias, pH = h)
            {
                QuantKernels.SgemmNT(
                    pPatches, pPatchW, pH + (nint)patchStartTok * HiddenDim,
                    numPatches, HiddenDim, patchDim,
                    bias: pPatchB, accumulate: false);

                if (hasCls && _classEmbedding != null)
                {
                    _classEmbedding.AsSpan(0, HiddenDim).CopyTo(h.AsSpan(0, HiddenDim));
                }

                // Add positional embeddings
                if (_posX != null && _posY != null)
                {
                    if (gridW > _posTableSize || gridH > _posTableSize)
                        throw new ArgumentException($"Grid ({gridW}x{gridH}) exceeds position table size ({_posTableSize}).");

                    nint hAddr = (nint)pH;
                    nint posXAddr = (nint)_posX;
                    nint posYAddr = (nint)_posY;
                    Parallel.For(0, numPatches, t =>
                    {
                        int col = t % gridW;
                        int row = t / gridW;
                        float* dst = (float*)hAddr + (long)(patchStartTok + t) * HiddenDim;
                        float* ax = (float*)posXAddr + (long)col * HiddenDim;
                        float* ay = (float*)posYAddr + (long)row * HiddenDim;
                        AddTwoVectorsSimd(dst, ax, ay, HiddenDim);
                    });
                }
                else if (_posTable1D != null && _posTableSize > 0)
                {
                    int limit = Math.Min(seqLen, _posTableSize);
                    fixed (float* pPos = _posTable1D)
                    {
                        for (int t = 0; t < limit; t++)
                        {
                            AddInPlaceSimd(pH + (long)t * HiddenDim, pPos + (long)t * HiddenDim, HiddenDim);
                        }
                    }
                }
            }

            // 2. Transformer Encoder Layers
            float attnScale = IsGemma4Vision ? 1.0f : (1.0f / MathF.Sqrt(HeadDim));
            int attnBlockSize = Math.Clamp(seqLen, 16, 64);

            for (int l = 0; l < NumLayers; l++)
            {
                var blk = _blocks[l];

                // Pre-attention norm (RMSNorm for Gemma4v / bias-free, LayerNorm when ln1.bias exists)
                ApplyNormRows(h, blk.Ln1Weight, blk.Ln1Bias, normed, seqLen, HiddenDim, LayerNormEpsilon);

                fixed (float* pNorm = normed, pQ = q, pK = k, pV = v)
                {
                    RunLinearBatch(blk.Q, pNorm, pQ, seqLen);
                    RunLinearBatch(blk.K, pNorm, pK, seqLen);
                    RunLinearBatch(blk.V, pNorm, pV, seqLen);

                    if (IsGemma4Vision || blk.QNormWeight != null || blk.KNormWeight != null)
                    {
                        nint qAddr = (nint)pQ;
                        nint kAddr = (nint)pK;
                        nint vAddr = (nint)pV;
                        bool applyRope = IsGemma4Vision;

                        fixed (float* pQn = blk.QNormWeight, pKn = blk.KNormWeight)
                        {
                            nint qnAddr = (nint)pQn;
                            nint knAddr = (nint)pKn;

                            Parallel.For(0, seqLen, t =>
                            {
                                int pIdx = Math.Max(0, t - patchStartTok);
                                int col = pIdx % gridW;
                                int row = pIdx / gridW;
                                float* qn = (float*)qnAddr;
                                float* kn = (float*)knAddr;

                                for (int hd = 0; hd < NumHeads; hd++)
                                {
                                    long o = (long)t * HiddenDim + hd * HeadDim;
                                    float* qHead = (float*)qAddr + o;
                                    float* kHead = (float*)kAddr + o;
                                    float* vHead = (float*)vAddr + o;

                                    if (qn != null) RmsNormSingleInPlace(qHead, qn, HeadDim, LayerNormEpsilon);
                                    if (kn != null) RmsNormSingleInPlace(kHead, kn, HeadDim, LayerNormEpsilon);
                                    if (IsGemma4Vision) RmsNormSingleInPlace(vHead, null, HeadDim, LayerNormEpsilon);
                                    if (applyRope) ApplyAxialRope2D(qHead, kHead, col, row);
                                }
                            });
                        }
                    }
                }

                // Tiled AVX-512/AVX2 online-softmax FlashAttention-2
                RadialBlockSparseAttention.ForwardDense(
                    q.AsSpan(0, hiddenTotal),
                    k.AsSpan(0, hiddenTotal),
                    v.AsSpan(0, hiddenTotal),
                    att.AsSpan(0, hiddenTotal),
                    seqLen, NumHeads, HeadDim,
                    blockSize: attnBlockSize,
                    scale: attnScale);

                fixed (float* pAtt = att, pTmp = tmp, pH = h)
                {
                    RunLinearBatch(blk.Out, pAtt, pTmp, seqLen);
                    if (blk.PostAttnNormWeight != null)
                    {
                        ApplyNormRows(tmp, blk.PostAttnNormWeight, null, tmp, seqLen, HiddenDim, LayerNormEpsilon);
                    }
                    AddInPlaceSimd(pH, pTmp, hiddenTotal);
                }

                // FFN block
                ApplyNormRows(h, blk.Ln2Weight, blk.Ln2Bias, normed, seqLen, HiddenDim, LayerNormEpsilon);

                fixed (float* pNorm = normed, pUp = ffnUp, pGate = ffnGate, pTmp = tmp, pH = h)
                {
                    if (blk.FfnGate != null && pGate != null)
                    {
                        RunLinearBatch(blk.FfnGate, pNorm, pGate, seqLen);
                        RunLinearBatch(blk.FfnUp, pNorm, pUp, seqLen);
                        ApplyGeluTanhMulInPlace(pGate, pUp, ffnTotal);
                        RunLinearBatch(blk.FfnDown, pGate, pTmp, seqLen);
                    }
                    else
                    {
                        RunLinearBatch(blk.FfnUp, pNorm, pUp, seqLen);
                        ApplyGeluTanhInPlace(pUp, ffnTotal);
                        RunLinearBatch(blk.FfnDown, pUp, pTmp, seqLen);
                    }

                    if (blk.PostFfnNormWeight != null)
                    {
                        ApplyNormRows(tmp, blk.PostFfnNormWeight, null, tmp, seqLen, HiddenDim, LayerNormEpsilon);
                    }
                    AddInPlaceSimd(pH, pTmp, hiddenTotal);
                }
            }

            // Optional post-encoder LayerNorm (standard CLIP / SigLIP)
            if (_postNormWeight != null)
            {
                ApplyNormRows(h, _postNormWeight, _postNormBias, h, seqLen, HiddenDim, LayerNormEpsilon);
            }

            // 3. Spatial pooling + Multimodal projection
            float[] projected;
            int outTokens;
            int outGridH = gridH;
            int outGridW = gridW;

            if (IsGemma4Vision && SpatialPoolKernel > 1)
            {
                outGridH = gridH / SpatialPoolKernel;
                outGridW = gridW / SpatialPoolKernel;
                outTokens = outGridH * outGridW;
                int poolArea = SpatialPoolKernel * SpatialPoolKernel;
                float scale = MathF.Sqrt(HiddenDim) / poolArea;

                float[] pooled = ArrayPool<float>.Shared.Rent(outTokens * HiddenDim);
                try
                {
                    Array.Clear(pooled, 0, outTokens * HiddenDim);
                    for (int oy = 0; oy < outGridH; oy++)
                    {
                        for (int ox = 0; ox < outGridW; ox++)
                        {
                            int dstOff = (oy * outGridW + ox) * HiddenDim;
                            for (int dy = 0; dy < SpatialPoolKernel; dy++)
                            {
                                for (int dx = 0; dx < SpatialPoolKernel; dx++)
                                {
                                    int srcOff = ((oy * SpatialPoolKernel + dy) * gridW + (ox * SpatialPoolKernel + dx)) * HiddenDim;
                                    for (int d = 0; d < HiddenDim; d++) pooled[dstOff + d] += h[srcOff + d];
                                }
                            }
                            for (int d = 0; d < HiddenDim; d++) pooled[dstOff + d] *= scale;
                        }
                    }

                    // Gemma4v embedder: unweighted RMSNorm -> Linear(768 -> 512)
                    ApplyNormRows(pooled, null, null, pooled, outTokens, HiddenDim, LayerNormEpsilon);
                    projected = ProjectTokens(pooled, outTokens);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(pooled);
                }
            }
            else
            {
                outTokens = seqLen;
                projected = ProjectTokens(h, outTokens);
            }

            // 4. Optional training-free visual token compression (DivPrune / ToMe)
            return ApplyOptionalCompression(projected, outTokens, OutputDim, outGridH, outGridW, opts);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(h);
            ArrayPool<float>.Shared.Return(normed);
            ArrayPool<float>.Shared.Return(tmp);
            ArrayPool<float>.Shared.Return(q);
            ArrayPool<float>.Shared.Return(k);
            ArrayPool<float>.Shared.Return(v);
            ArrayPool<float>.Shared.Return(att);
            ArrayPool<float>.Shared.Return(ffnUp);
            if (ffnGate != null) ArrayPool<float>.Shared.Return(ffnGate);
        }
    }

    private float[] ProjectTokens(float[] tokens, int count)
    {
        if (_proj0 == null)
        {
            var copy = new float[count * HiddenDim];
            Array.Copy(tokens, 0, copy, 0, copy.Length);
            return copy;
        }

        if (_proj1 == null)
        {
            var dst = new float[checked(count * _proj0.OutDim)];
            fixed (float* pSrc = tokens, pDst = dst)
            {
                RunLinearBatch(_proj0, pSrc, pDst, count);
            }
            return dst;
        }

        // 2-layer MLP multimodal projector: Linear0 -> GELU -> Linear1
        int midLen = checked(count * _proj0.OutDim);
        float[] mid = ArrayPool<float>.Shared.Rent(midLen);
        try
        {
            var dst = new float[checked(count * _proj1.OutDim)];
            fixed (float* pSrc = tokens, pMid = mid, pDst = dst)
            {
                RunLinearBatch(_proj0, pSrc, pMid, count);
                ApplyGeluTanhInPlace(pMid, midLen);
                RunLinearBatch(_proj1, pMid, pDst, count);
            }
            return dst;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(mid);
        }
    }

    private static GgufVisionResult ApplyOptionalCompression(
        float[] projected,
        int origTokens,
        int dim,
        int gridH,
        int gridW,
        GgufVisionEncodeOptions opts)
    {
        if (opts.CompressionMode == VisionTokenCompressionMode.None || origTokens <= 1)
        {
            return new GgufVisionResult(projected, origTokens, origTokens, dim, gridH, gridW);
        }

        int targetCount = opts.MaxOutputTokens.HasValue
            ? Math.Clamp(opts.MaxOutputTokens.Value, 1, origTokens)
            : Math.Clamp((int)MathF.Round(origTokens * Math.Clamp(opts.KeepRatio, 0.01f, 1.0f)), 1, origTokens);

        if (targetCount >= origTokens)
        {
            return new GgufVisionResult(projected, origTokens, origTokens, dim, gridH, gridW);
        }

        if (opts.CompressionMode == VisionTokenCompressionMode.DivPrune)
        {
            var compressed = new float[checked(targetCount * dim)];
            var indices = new int[targetCount];
            int actual = VisualTokenCompressor.CompressDivPrune(projected, origTokens, dim, targetCount, compressed, indices);
            return new GgufVisionResult(compressed, actual, origTokens, dim, gridH, gridW, selectedTokenIndices: indices);
        }

        // Iterative ToMe until targetCount reached
        float[] curTokens = projected;
        float[]? curMasses = null;
        int curCount = origTokens;
        while (curCount > targetCount)
        {
            int maxMerge = curCount / 2;
            if (maxMerge <= 0) break;
            int mergeNow = Math.Min(curCount - targetCount, maxMerge);
            var res = VisualTokenCompressor.MergeTokensBipartite(
                curTokens, curCount, dim, mergeNow,
                tokenMasses: curMasses != null ? curMasses.AsSpan() : default);
            curTokens = res.MergedTokens;
            curMasses = res.TokenMasses;
            curCount = res.OutputTokenCount;
        }

        return new GgufVisionResult(curTokens, curCount, origTokens, dim, gridH, gridW, tokenMasses: curMasses);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunLinearBatch(LinearTensor lin, float* xBatch, float* yBatch, int batchSize)
    {
        if (lin.Weight.Type == GgufType.F32)
        {
            fixed (float* pBias = lin.Bias)
            {
                QuantKernels.SgemmNT(xBatch, (float*)lin.WeightPtr, yBatch, batchSize, lin.OutDim, lin.InDim, bias: pBias, accumulate: false);
            }
            return;
        }

        QuantKernels.MatMulBatch(lin.Weight.Type, lin.WeightPtr, xBatch, yBatch, lin.InDim, lin.OutDim, batchSize);

        if (lin.Bias != null)
        {
            fixed (float* pBias = lin.Bias)
            {
                nint yAddr = (nint)yBatch;
                nint bAddr = (nint)pBias;
                int outDim = lin.OutDim;
                Parallel.For(0, batchSize, t =>
                {
                    AddInPlaceSimd((float*)yAddr + (long)t * outDim, (float*)bAddr, outDim);
                });
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyNormRows(float[] src, float[]? weight, float[]? bias, float[] dst, int rows, int dim, float eps)
    {
        fixed (float* pSrc = src, pW = weight, pB = bias, pDst = dst)
        {
            nint srcAddr = (nint)pSrc;
            nint wAddr = (nint)pW;
            nint bAddr = (nint)pB;
            nint dstAddr = (nint)pDst;
            bool isLayerNorm = bias != null;

            Parallel.For(0, rows, r =>
            {
                float* s = (float*)srcAddr + (long)r * dim;
                float* d = (float*)dstAddr + (long)r * dim;
                float* w = (float*)wAddr;
                float* b = (float*)bAddr;

                if (isLayerNorm)
                {
                    double sum = 0.0;
                    for (int i = 0; i < dim; i++) sum += s[i];
                    float mean = (float)(sum / dim);

                    double varSum = 0.0;
                    for (int i = 0; i < dim; i++)
                    {
                        double diff = s[i] - mean;
                        varSum += diff * diff;
                    }
                    float invStd = (float)(1.0 / Math.Sqrt(varSum / dim + eps));
                    for (int i = 0; i < dim; i++)
                    {
                        float norm = (s[i] - mean) * invStd;
                        if (w != null) norm *= w[i];
                        if (b != null) norm += b[i];
                        d[i] = norm;
                    }
                }
                else
                {
                    double ss = DotSelfDouble(s, dim);
                    float invRms = (float)(1.0 / Math.Sqrt(ss / dim + eps));
                    int i = 0;
                    if (Vector512.IsHardwareAccelerated && dim >= 16)
                    {
                        var vInv = Vector512.Create(invRms);
                        if (w != null)
                        {
                            for (; i <= dim - 16; i += 16)
                                (Vector512.Load(s + i) * vInv * Vector512.Load(w + i)).Store(d + i);
                        }
                        else
                        {
                            for (; i <= dim - 16; i += 16)
                                (Vector512.Load(s + i) * vInv).Store(d + i);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated && i <= dim - 8)
                    {
                        var vInv = Vector256.Create(invRms);
                        if (w != null)
                        {
                            for (; i <= dim - 8; i += 8)
                                (Vector256.Load(s + i) * vInv * Vector256.Load(w + i)).Store(d + i);
                        }
                        else
                        {
                            for (; i <= dim - 8; i += 8)
                                (Vector256.Load(s + i) * vInv).Store(d + i);
                        }
                    }
                    if (w != null)
                        for (; i < dim; i++) d[i] = s[i] * invRms * w[i];
                    else
                        for (; i < dim; i++) d[i] = s[i] * invRms;
                }
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RmsNormSingleInPlace(float* x, float* w, int dim, float eps)
    {
        double ss = DotSelfDouble(x, dim);
        float invRms = (float)(1.0 / Math.Sqrt(ss / dim + eps));
        int i = 0;
        if (Vector512.IsHardwareAccelerated && dim >= 16)
        {
            var vInv = Vector512.Create(invRms);
            if (w != null)
                for (; i <= dim - 16; i += 16) (Vector512.Load(x + i) * vInv * Vector512.Load(w + i)).Store(x + i);
            else
                for (; i <= dim - 16; i += 16) (Vector512.Load(x + i) * vInv).Store(x + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= dim - 8)
        {
            var vInv = Vector256.Create(invRms);
            if (w != null)
                for (; i <= dim - 8; i += 8) (Vector256.Load(x + i) * vInv * Vector256.Load(w + i)).Store(x + i);
            else
                for (; i <= dim - 8; i += 8) (Vector256.Load(x + i) * vInv).Store(x + i);
        }
        if (w != null)
            for (; i < dim; i++) x[i] = x[i] * invRms * w[i];
        else
            for (; i < dim; i++) x[i] *= invRms;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ApplyAxialRope2D(float* qHead, float* kHead, int x, int y)
    {
        int half = HeadDim >> 1;
        int quarter = half >> 1;
        for (int axis = 0; axis < 2; axis++)
        {
            int pos = axis == 0 ? x : y;
            int baseOff = axis * half;
            for (int j = 0; j < quarter; j++)
            {
                float ang = pos * _ropeInvFreq[j];
                float c = MathF.Cos(ang);
                float s = MathF.Sin(ang);

                float qu = qHead[baseOff + j], qw = qHead[baseOff + j + quarter];
                qHead[baseOff + j] = qu * c - qw * s;
                qHead[baseOff + j + quarter] = qw * c + qu * s;

                float ku = kHead[baseOff + j], kw = kHead[baseOff + j + quarter];
                kHead[baseOff + j] = ku * c - kw * s;
                kHead[baseOff + j + quarter] = kw * c + ku * s;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotSelfDouble(float* x, int len)
    {
        double ss = 0.0;
        for (int i = 0; i < len; i++)
        {
            double v = x[i];
            ss += v * v;
        }
        return ss;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInPlaceSimd(float* dst, float* src, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            for (; i <= count - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        for (; i < count; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddTwoVectorsSimd(float* dst, float* a, float* b, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(a + i) + Vector512.Load(b + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            for (; i <= count - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(a + i) + Vector256.Load(b + i)).Store(dst + i);
        }
        for (; i < count; i++) dst[i] += a[i] + b[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyGeluTanhMulInPlace(float* gate, float* up, int count)
    {
        const float sqrt2OverPi = 0.7978845608f;
        const float coeff = 0.044715f;
        nint gAddr = (nint)gate;
        nint uAddr = (nint)up;
        int chunks = (count + 16383) / 16384;
        Parallel.For(0, chunks, c =>
        {
            int start = c * 16384;
            int end = Math.Min(count, start + 16384);
            float* pg = (float*)gAddr;
            float* pu = (float*)uAddr;
            for (int i = start; i < end; i++)
            {
                float x = pg[i];
                float gelu = 0.5f * x * (1.0f + MathF.Tanh(sqrt2OverPi * (x + coeff * x * x * x)));
                pg[i] = gelu * pu[i];
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyGeluTanhInPlace(float* data, int count)
    {
        const float sqrt2OverPi = 0.7978845608f;
        const float coeff = 0.044715f;
        nint dAddr = (nint)data;
        int chunks = (count + 16383) / 16384;
        Parallel.For(0, chunks, c =>
        {
            int start = c * 16384;
            int end = Math.Min(count, start + 16384);
            float* pd = (float*)dAddr;
            for (int i = start; i < end; i++)
            {
                float x = pd[i];
                pd[i] = 0.5f * x * (1.0f + MathF.Tanh(sqrt2OverPi * (x + coeff * x * x * x)));
            }
        });
    }

    private static GgufTensorInfo RequireTensor(GgufFile gguf, string name)
    {
        if (!gguf.Tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Required vision tensor '{name}' not found in GGUF '{gguf.FilePath}'.");
        return info;
    }

    private static float[] LoadPatchEmbeddingWeight(GgufFile gguf, GgufTensorInfo pe, int patchSize, int hiddenDim)
    {
        int patchDim = patchSize * patchSize * 3;
        int total = checked(hiddenDim * patchDim);
        float[] raw = LoadTensorAsFloats(gguf, pe, total);

        // 4D conv kernel [patchW, patchH, 3, hiddenDim] (px fastest, py, c, out) -> [hiddenDim, py, px, c]
        if (pe.Dimensions.Length == 4 && (int)pe.Dimensions[0] == patchSize && (int)pe.Dimensions[1] == patchSize && (int)pe.Dimensions[2] == 3)
        {
            var reordered = new float[total];
            for (int o = 0; o < hiddenDim; o++)
            {
                for (int c = 0; c < 3; c++)
                {
                    for (int py = 0; py < patchSize; py++)
                    {
                        for (int px = 0; px < patchSize; px++)
                        {
                            reordered[o * patchDim + (py * patchSize + px) * 3 + c] =
                                raw[(((long)o * 3 + c) * patchSize + py) * patchSize + px];
                        }
                    }
                }
            }
            return reordered;
        }

        // 2D already in [hiddenDim, patchDim] row-major
        return raw;
    }

    private static LinearTensor LoadLinear(GgufFile gguf, string weightName, string biasName, int expectedIn, int expectedOut)
    {
        var info = RequireTensor(gguf, weightName);
        int inDim = (int)info.Dimensions[0];
        int outDim = info.Dimensions.Length > 1 ? (int)info.Dimensions[1] : expectedOut;
        if (inDim != expectedIn || outDim != expectedOut)
            throw new InvalidDataException($"Tensor '{weightName}' shape [{inDim}, {outDim}] does not match expected [{expectedIn}, {expectedOut}].");

        return new LinearTensor
        {
            Weight = info,
            WeightPtr = gguf.GetTensorPointer(info),
            InDim = inDim,
            OutDim = outDim,
            Bias = TryLoadVector(gguf, biasName, outDim)
        };
    }

    private static LinearTensor? TryLoadLinear(GgufFile gguf, string weightName, string biasName, int expectedIn, int expectedOut)
    {
        if (!gguf.Tensors.ContainsKey(weightName)) return null;
        return LoadLinear(gguf, weightName, biasName, expectedIn, expectedOut);
    }

    private static float[] LoadVector(GgufFile gguf, string name, int expectedLen)
        => LoadTensorAsFloats(gguf, RequireTensor(gguf, name), expectedLen);

    private static float[]? TryLoadVector(GgufFile gguf, string name, int expectedLen)
    {
        if (!gguf.Tensors.TryGetValue(name, out var info)) return null;
        return LoadTensorAsFloats(gguf, info, expectedLen);
    }

    private static float[] LoadTensorAsFloats(GgufFile gguf, GgufTensorInfo info, int expectedCount)
    {
        if (expectedCount < 0)
            throw new ArgumentOutOfRangeException(nameof(expectedCount));
        if (info.ElementCount < (ulong)expectedCount || info.ElementCount > int.MaxValue)
            throw new InvalidDataException($"Tensor '{info.Name}' element count ({info.ElementCount}) does not satisfy expected count ({expectedCount}).");

        int count = expectedCount;
        ulong minBytes = info.Type switch
        {
            GgufType.F32 => (ulong)count * 4UL,
            GgufType.F16 or GgufType.BF16 => (ulong)count * 2UL,
            _ => 0UL
        };
        if (minBytes > 0 && info.GetByteSize() < minBytes)
            throw new InvalidDataException($"Tensor '{info.Name}' byte size ({info.GetByteSize()}) is smaller than required ({minBytes}).");

        float[] dst = new float[expectedCount];
        byte* ptr = gguf.GetTensorPointer(info);

        switch (info.Type)
        {
            case GgufType.F32:
                new ReadOnlySpan<float>(ptr, count).CopyTo(dst);
                break;
            case GgufType.F16:
            {
                Half* h = (Half*)ptr;
                for (int i = 0; i < count; i++) dst[i] = (float)h[i];
                break;
            }
            case GgufType.BF16:
            {
                ushort* u = (ushort*)ptr;
                for (int i = 0; i < count; i++) dst[i] = BitConverter.UInt32BitsToSingle((uint)u[i] << 16);
                break;
            }
            default:
            {
                // Dequantize quantized 1D/2D/4D tensor (Q8_0, Q4_K, Q5_K, Q6_K, etc.) cleanly via QuantKernels.ExtractEmbedding
                int nCols = (int)info.Dimensions[0];
                int nRows = Math.Max(1, count / Math.Max(1, nCols));
                fixed (float* pDst = dst)
                {
                    for (int r = 0; r < nRows; r++)
                    {
                        QuantKernels.ExtractEmbedding(info.Type, ptr, r, pDst + (long)r * nCols, nCols);
                    }
                }
                break;
            }
        }

        return dst;
    }

    private static uint InferBlockCount(GgufFile gguf)
    {
        uint count = 0;
        while (gguf.Tensors.ContainsKey($"v.blk.{count}.attn_q.weight")) count++;
        return count;
    }

    private static uint InferHiddenDim(GgufFile gguf)
    {
        if (gguf.Tensors.TryGetValue("v.blk.0.ln1.weight", out var ln1))
            return (uint)ln1.Dimensions[0];
        if (gguf.Tensors.TryGetValue("v.patch_embd.weight", out var pe))
            return (uint)pe.Dimensions[^1];
        return 768;
    }

    private static uint InferFfnDim(GgufFile gguf, int hiddenDim)
    {
        if (gguf.Tensors.TryGetValue("v.blk.0.ffn_up.weight", out var up) && up.Dimensions.Length >= 2)
            return (uint)up.Dimensions[1];
        return (uint)(hiddenDim * 4);
    }

    private static uint InferPatchSize(GgufFile gguf)
    {
        if (gguf.Tensors.TryGetValue("v.patch_embd.weight", out var pe) && pe.Dimensions.Length == 4)
            return (uint)pe.Dimensions[0];
        return 16;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_ownsGguf)
            {
                _gguf.Dispose();
            }
        }
    }
}
