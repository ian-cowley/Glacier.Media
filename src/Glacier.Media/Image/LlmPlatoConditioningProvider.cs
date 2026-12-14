namespace Glacier.Media.Image;

using System;
using System.Buffers;
using Glacier.Inference.Engine;
using Glacier.Inference.Model;

/// <summary>
/// <see cref="IPromptConditioningProvider"/> backed by a <see cref="Glacier.Inference"/> LLM
/// (<see cref="InferenceSession"/> + <see cref="IHiddenStateSource"/>) and a zero-training
/// Plato's Key <see cref="PlatoKeyProjector"/>.
/// Extracts per-token pre-LM-head hidden states with <c>computeLogits: false</c> (skipping the
/// vocabulary head) and projects them into FLUX / Wan 2.1 conditioning space via AVX-512/AVX2 GEMM.
/// </summary>
public sealed class LlmPlatoConditioningProvider : IPromptConditioningProvider
{
    private readonly InferenceSession _session;
    private readonly IHiddenStateSource _hiddenStateSource;
    private readonly PlatoKeyProjector _sequenceProjector;
    private readonly PlatoKeyProjector? _pooledProjector;
    private readonly bool _pooledFromProjectedSpace;
    private readonly bool _padToMaxTokens;
    private readonly TokenPoolingMode _pooledMode;
    private readonly bool _ownsSession;
    private readonly bool _ownsProjectors;
    private readonly object _syncRoot = new();
    private bool _disposed;

    public int EmbeddingDim => _sequenceProjector.TargetDim;
    public int MaxSequenceLength { get; }
    public int SourceHiddenDim => _hiddenStateSource.HiddenDim;
    public bool PadToMaxTokens => _padToMaxTokens;
    public TokenPoolingMode PooledMode => _pooledMode;
    public bool HasPooledProjector => _pooledProjector != null;
    public InferenceSession Session => _session;
    public PlatoKeyProjector SequenceProjector => _sequenceProjector;
    public PlatoKeyProjector? PooledProjector => _pooledProjector;

    public LlmPlatoConditioningProvider(
        InferenceSession session,
        PlatoKeyProjector sequenceProjector,
        PlatoKeyProjector? pooledProjector = null,
        int maxSequenceLength = 64,
        bool padToMaxTokens = false,
        TokenPoolingMode pooledMode = TokenPoolingMode.Mean,
        bool ownsSession = false,
        bool ownsProjectors = false)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(sequenceProjector);
        if (maxSequenceLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxSequenceLength), "maxSequenceLength must be positive.");

        IHiddenStateSource? source = session.HiddenStateSource;
        if (source == null)
        {
            throw new NotSupportedException(
                $"InferenceSession backend '{session.ActiveBackend}' does not expose IHiddenStateSource required for Plato's Key prompt conditioning.");
        }

        if (sequenceProjector.SourceDim != source.HiddenDim)
        {
            throw new ArgumentException(
                $"sequenceProjector.SourceDim ({sequenceProjector.SourceDim}) must match LLM hidden dimension ({source.HiddenDim}).",
                nameof(sequenceProjector));
        }

        bool pooledFromProjected = false;
        if (pooledProjector != null)
        {
            if (pooledProjector.SourceDim == source.HiddenDim)
            {
                pooledFromProjected = false;
            }
            else if (pooledProjector.SourceDim == sequenceProjector.TargetDim)
            {
                pooledFromProjected = true;
            }
            else
            {
                throw new ArgumentException(
                    $"pooledProjector.SourceDim ({pooledProjector.SourceDim}) must match either LLM hidden dimension ({source.HiddenDim}) or sequenceProjector.TargetDim ({sequenceProjector.TargetDim}).",
                    nameof(pooledProjector));
            }
        }

        _session = session;
        _hiddenStateSource = source;
        _sequenceProjector = sequenceProjector;
        _pooledProjector = pooledProjector;
        _pooledFromProjectedSpace = pooledFromProjected;
        MaxSequenceLength = maxSequenceLength;
        _padToMaxTokens = padToMaxTokens;
        _pooledMode = pooledMode;
        _ownsSession = ownsSession;
        _ownsProjectors = ownsProjectors;

        _hiddenStateSource.EnablePositionHistory();
    }

    /// <summary>
    /// Opens an LLM GGUF backbone and Plato's Key Safetensors projector(s) as a single owned conditioning provider.
    /// </summary>
    public static LlmPlatoConditioningProvider Open(
        string llmGgufPath,
        string sequenceProjectorSafetensorsPath,
        string? pooledProjectorSafetensorsPath = null,
        int maxSequenceLength = 128,
        InferenceDevice device = InferenceDevice.Auto,
        bool padToMaxTokens = false,
        TokenPoolingMode pooledMode = TokenPoolingMode.Mean)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(llmGgufPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(sequenceProjectorSafetensorsPath);
        if (maxSequenceLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxSequenceLength), "maxSequenceLength must be positive.");

        InferenceSession? session = null;
        PlatoKeyProjector? seqProj = null;
        PlatoKeyProjector? poolProj = null;

        try
        {
            session = new InferenceSession(llmGgufPath, maxSeqLen: Math.Max(maxSequenceLength, 16), device: device);
            seqProj = PlatoKeyProjector.Open(sequenceProjectorSafetensorsPath);
            if (!string.IsNullOrWhiteSpace(pooledProjectorSafetensorsPath))
            {
                poolProj = PlatoKeyProjector.Open(pooledProjectorSafetensorsPath);
            }

            return new LlmPlatoConditioningProvider(
                session,
                seqProj,
                poolProj,
                maxSequenceLength: maxSequenceLength,
                padToMaxTokens: padToMaxTokens,
                pooledMode: pooledMode,
                ownsSession: true,
                ownsProjectors: true);
        }
        catch
        {
            poolProj?.Dispose();
            seqProj?.Dispose();
            session?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Extracts raw per-token pre-LM-head hidden states <c>[ValidCount, SourceHiddenDim]</c> from the LLM.
    /// Useful both for conditioning projection and offline <see cref="PlatoKeyCalibrator"/> alignment dataset capture.
    /// </summary>
    public (float[] HiddenStates, int ValidCount) ExtractHiddenStates(string prompt, int? maxTokens = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompt);

        int requestedMax = maxTokens ?? MaxSequenceLength;
        if (requestedMax <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxTokens), "maxTokens must be positive.");

        int tokenCap = Math.Min(requestedMax, Math.Max(1, _session.MaxSeqLen));
        int srcDim = _hiddenStateSource.HiddenDim;

        lock (_syncRoot)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            int[] tokens = TokenizeForForward(prompt, tokenCap, out int validCount);
            var hidden = new float[checked(validCount * srcDim)];
            ExtractHiddenStatesLocked(tokens, validCount, hidden);
            return (hidden, validCount);
        }
    }

    /// <inheritdoc />
    public (float[] SequenceEmbeddings, int SeqLen, float[]? PooledEmbedding) EncodePrompt(
        string prompt,
        int? maxTokens = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompt);

        int requestedMax = maxTokens ?? MaxSequenceLength;
        if (requestedMax <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxTokens), "maxTokens must be positive.");

        int tokenCap = Math.Min(requestedMax, Math.Max(1, _session.MaxSeqLen));
        int srcDim = _hiddenStateSource.HiddenDim;
        int dstDim = _sequenceProjector.TargetDim;

        lock (_syncRoot)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            int[] tokens = TokenizeForForward(prompt, tokenCap, out int validCount);
            int outputSeqLen = _padToMaxTokens ? requestedMax : validCount;
            var sequenceOut = new float[checked(outputSeqLen * dstDim)];

            int hiddenLen = checked(validCount * srcDim);
            float[] rentedHidden = ArrayPool<float>.Shared.Rent(hiddenLen);
            try
            {
                Span<float> hiddenSpan = rentedHidden.AsSpan(0, hiddenLen);
                ExtractHiddenStatesLocked(tokens, validCount, hiddenSpan);

                // Project valid tokens via cache-blocked AVX-512/AVX2 SgemmNT; padded tail remains 0.0f
                _sequenceProjector.Project(
                    hiddenSpan,
                    sequenceOut.AsSpan(0, checked(validCount * dstDim)),
                    validCount);

                float[]? pooledOut = null;
                if (_pooledProjector != null)
                {
                    pooledOut = new float[_pooledProjector.TargetDim];
                    int poolInputDim = _pooledProjector.SourceDim;
                    float[] rentedPoolIn = ArrayPool<float>.Shared.Rent(poolInputDim);
                    try
                    {
                        Span<float> poolInSpan = rentedPoolIn.AsSpan(0, poolInputDim);
                        ReadOnlySpan<float> poolSource = _pooledFromProjectedSpace
                            ? sequenceOut.AsSpan(0, checked(validCount * dstDim))
                            : hiddenSpan;

                        PlatoKeyProjector.PoolTokens(
                            poolSource,
                            validCount,
                            poolInputDim,
                            poolInSpan,
                            mode: _pooledMode,
                            l2Normalize: false,
                            validTokenCount: validCount);

                        _pooledProjector.Project(poolInSpan, pooledOut, tokenCount: 1);
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(rentedPoolIn);
                    }
                }

                return (sequenceOut, outputSeqLen, pooledOut);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rentedHidden);
            }
        }
    }

    private int[] TokenizeForForward(string prompt, int tokenCap, out int validCount)
    {
        int[] encoded = _session.Tokenizer.Encode(prompt);
        if (encoded.Length == 0)
        {
            int fallbackToken = _session.Tokenizer.EosTokenId >= 0 ? _session.Tokenizer.EosTokenId : 0;
            validCount = 1;
            return [fallbackToken];
        }

        validCount = Math.Min(encoded.Length, tokenCap);
        return encoded;
    }

    private void ExtractHiddenStatesLocked(int[] tokens, int validCount, Span<float> destination)
    {
        int srcDim = _hiddenStateSource.HiddenDim;
        _session.ResetKvCache();
        _hiddenStateSource.EnablePositionHistory();

        for (int pos = 0; pos < validCount; pos++)
        {
            // Forward token without computing the full vocabulary LM-head logits
            _session.ForwardToken(tokens[pos], pos, computeLogits: false);

            Span<float> dstRow = destination.Slice(pos * srcDim, srcDim);
            if (!_hiddenStateSource.TryGetHiddenStateAt(pos, dstRow))
            {
                ReadOnlySpan<float> lastHidden = _hiddenStateSource.GetLastHiddenState();
                if (lastHidden.Length < srcDim)
                {
                    throw new InvalidOperationException(
                        $"IHiddenStateSource failed to produce a {srcDim}-dim hidden state at token position {pos} (got length {lastHidden.Length}).");
                }
                lastHidden.Slice(0, srcDim).CopyTo(dstRow);
            }
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_ownsProjectors)
            {
                _sequenceProjector.Dispose();
                _pooledProjector?.Dispose();
            }
            if (_ownsSession)
            {
                _session.Dispose();
            }
        }
    }
}
