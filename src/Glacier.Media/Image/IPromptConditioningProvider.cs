namespace Glacier.Media.Image;

using System;

/// <summary>
/// Unified prompt-conditioning abstraction allowing FLUX image and Wan 2.1 video pipelines
/// to consume text embeddings from native encoders (T5-XXL / UMT5) or LLM-backed Plato's Key projectors.
/// </summary>
public interface IPromptConditioningProvider : IDisposable
{
    /// <summary>
    /// Target per-token conditioning dimension (e.g., 4096 for FLUX T5-XXL and Wan 2.1 UMT5).
    /// </summary>
    int EmbeddingDim { get; }

    /// <summary>
    /// Default maximum sequence length emitted when callers omit <c>maxTokens</c>.
    /// </summary>
    int MaxSequenceLength { get; }

    /// <summary>
    /// Encodes <paramref name="prompt"/> into flattened row-major sequence embeddings
    /// <c>[SeqLen, EmbeddingDim]</c> and an optional pooled conditioning vector
    /// (e.g., 768-dim CLIP-L pooled conditioning for FLUX, or <see langword="null"/> when unused).
    /// </summary>
    (float[] SequenceEmbeddings, int SeqLen, float[]? PooledEmbedding) EncodePrompt(
        string prompt,
        int? maxTokens = null);
}
