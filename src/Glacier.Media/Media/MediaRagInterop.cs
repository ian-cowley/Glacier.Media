namespace Glacier.Media;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Media.Audio;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Image;
using Glacier.Media.Video;

/// <summary>
/// Decoded 24-bit RGB image payload ready for direct handoff to multimodal embedding engines
/// such as <c>EmbeddingGemma2Model.EmbedImage</c> or <c>Glacier.Rag</c>.
/// </summary>
public readonly record struct DecodedRgbImage(byte[] Rgb24, int Width, int Height);

/// <summary>
/// 16 kHz mono FP32 PCM audio payload ready for direct handoff to <c>EmbeddingGemma2Model.EmbedAudio</c>
/// or Whisper/VAD engines.
/// </summary>
public readonly record struct PreparedAudioClip(float[] Pcm16kMono, int SampleRate, int SourceSampleRate);

/// <summary>
/// Motion-selected RGB24 video keyframes ready for direct handoff to <c>EmbeddingGemma2Model.EmbedVideo</c>.
/// </summary>
public readonly record struct SampledVideoKeyframes(List<byte[]> KeyframesRgb24, int[] SelectedIndices, int Width, int Height);

/// <summary>
/// Zero-new-dependency interop helpers bridging <c>Glacier.Media</c> codecs, DSP resamplers,
/// keyframe samplers, and <see cref="PlatoKeyProjector"/> token pooling into
/// <c>EmbeddingGemma2Model</c>-compatible RGB24, 16 kHz mono PCM, and L2-normalized vector payloads
/// for multimodal <c>Glacier.Rag</c> and <c>Glacier.Vector</c> pipelines.
/// </summary>
public static class MediaRagInterop
{
    public const int EmbeddingAudioSampleRate = 16_000;

    /// <summary>
    /// Decodes an encoded PNG, BMP, JPEG, or QOI image buffer into raw 24-bit RGB pixels.
    /// </summary>
    public static DecodedRgbImage DecodeImageToRgb24(ReadOnlySpan<byte> encodedImageBytes, string? formatHint = null)
    {
        var (rgb, width, height) = ImageDecoder.Decode(encodedImageBytes, formatHint);
        return new DecodedRgbImage(rgb, width, height);
    }

    /// <summary>
    /// Loads and decodes a PNG, BMP, JPEG, or QOI image file into raw 24-bit RGB pixels.
    /// </summary>
    public static DecodedRgbImage LoadImageToRgb24(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        var (rgb, width, height) = ImageDecoder.Load(filePath);
        return new DecodedRgbImage(rgb, width, height);
    }

    /// <summary>
    /// Decodes a RIFF WAVE audio buffer (8/16/24/32-bit PCM or IEEE float, mono or multi-channel)
    /// and bandlimited-resamples it to 16 kHz mono FP32 samples ready for multimodal audio embedding.
    /// </summary>
    public static PreparedAudioClip DecodeWavTo16kMono(ReadOnlySpan<byte> wavBytes)
    {
        float[] mono = WavWriter.ReadMonoFloat(wavBytes, out int sourceSampleRate);
        float[] pcm16k = sourceSampleRate == EmbeddingAudioSampleRate
            ? mono
            : AudioResampler.Resample(mono, sourceSampleRate, EmbeddingAudioSampleRate);

        return new PreparedAudioClip(pcm16k, EmbeddingAudioSampleRate, sourceSampleRate);
    }

    /// <summary>
    /// Reads a WAV file from disk and converts it into 16 kHz mono FP32 samples.
    /// </summary>
    public static PreparedAudioClip LoadWavTo16kMono(string wavPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(wavPath);
        return DecodeWavTo16kMono(File.ReadAllBytes(wavPath));
    }

    /// <summary>
    /// Resamples mono FP32 PCM samples from <paramref name="sourceSampleRate"/> to 16 kHz mono.
    /// </summary>
    public static float[] PreparePcm16kMono(ReadOnlySpan<float> monoSamples, int sourceSampleRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceSampleRate);
        if (monoSamples.IsEmpty) return Array.Empty<float>();
        return sourceSampleRate == EmbeddingAudioSampleRate
            ? monoSamples.ToArray()
            : AudioResampler.Resample(monoSamples, sourceSampleRate, EmbeddingAudioSampleRate);
    }

    /// <summary>
    /// Selects motion-aware keyframes from a raw RGB24 video frame sequence using AVX-512 <c>VPSADBW</c>
    /// motion energy peaks for compact multimodal video embedding.
    /// </summary>
    public static SampledVideoKeyframes SampleVideoKeyframesForEmbedding(
        IReadOnlyList<byte[]> framesRgb24,
        int width,
        int height,
        int maxKeyframes = 8,
        float motionThreshold = 0.05f)
    {
        ArgumentNullException.ThrowIfNull(framesRgb24);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxKeyframes);

        int[] indices = VideoFrameSampler.SampleMotionKeyframes(framesRgb24, maxKeyframes, motionThreshold);
        var selected = new List<byte[]>(indices.Length);
        for (int i = 0; i < indices.Length; i++)
        {
            selected.Add(framesRgb24[indices[i]]);
        }

        return new SampledVideoKeyframes(selected, indices, width, height);
    }

    /// <summary>
    /// Zero-allocation pooling of a <c>[tokenCount, dim]</c> sequence into a single L2-normalized dense
    /// retrieval vector via <see cref="PlatoKeyProjector.PoolTokens"/>.
    /// </summary>
    public static void PoolTokenSequenceForRetrieval(
        ReadOnlySpan<float> sequenceEmbeddings,
        int tokenCount,
        int dim,
        Span<float> destination,
        TokenPoolingMode poolingMode = TokenPoolingMode.Mean,
        bool l2Normalize = true,
        int validTokenCount = -1)
    {
        PlatoKeyProjector.PoolTokens(
            sequenceEmbeddings,
            tokenCount,
            dim,
            destination,
            poolingMode,
            l2Normalize,
            validTokenCount);
    }

    /// <summary>
    /// Pools a <c>[tokenCount, dim]</c> sequence into a newly allocated L2-normalized dense retrieval vector.
    /// </summary>
    public static float[] PoolTokenSequenceForRetrieval(
        ReadOnlySpan<float> sequenceEmbeddings,
        int tokenCount,
        int dim,
        TokenPoolingMode poolingMode = TokenPoolingMode.Mean,
        bool l2Normalize = true,
        int validTokenCount = -1)
    {
        float[] pooled = new float[dim];
        PlatoKeyProjector.PoolTokens(
            sequenceEmbeddings,
            tokenCount,
            dim,
            pooled,
            poolingMode,
            l2Normalize,
            validTokenCount);
        return pooled;
    }
}
