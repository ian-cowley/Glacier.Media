namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using Glacier.Inference.Format;

/// <summary>
/// Voice style vector repository for KittenTTS / StyleTTS 2 / Kokoro-82M.
/// Loads pre-computed voice style tensors (<c>[400, 256]</c>, Kokoro <c>[510, 1, 256]</c> / <c>[510, 256]</c>,
/// or single-vector <c>[styleDim]</c>), supports arbitrary-weight voice blending, and releases file handles immediately on load.
/// </summary>
public sealed class KittenVoiceStore : IDisposable
{
    private readonly Dictionary<string, (float[] Data, int Buckets, int StyleDim)> _voices = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, (float[] Data, int Buckets, int StyleDim)> _customVoices = new(StringComparer.OrdinalIgnoreCase);

    public int StyleDim { get; private set; } = 256;

    public IReadOnlyCollection<string> AvailableVoices
    {
        get
        {
            var set = new HashSet<string>(_voices.Keys, StringComparer.OrdinalIgnoreCase);
            foreach (var custom in _customVoices.Keys) set.Add(custom);
            return set;
        }
    }

    public KittenVoiceStore()
    {
    }

    /// <summary>
    /// Loads built-in voices from a Safetensors voice pack (strict F32 by default).
    /// </summary>
    public static KittenVoiceStore Load(string filePath)
        => Load(filePath, allowHalfPrecision: false);

    /// <summary>
    /// Loads built-in voices from a KittenTTS or Kokoro-82M Safetensors voice pack, supporting
    /// <c>[N, styleDim]</c>, <c>[N, 1, styleDim]</c>, and <c>[styleDim]</c> tensors.
    /// </summary>
    public static KittenVoiceStore Load(string filePath, bool allowHalfPrecision)
    {
        var store = new KittenVoiceStore();
        try
        {
            using var file = SafetensorsFile.Open(filePath);

            foreach (var kvp in file.Tensors)
            {
                long[] shape = kvp.Value.Shape;
                int buckets;
                int styleDim;

                if (shape.Length == 2 && shape[0] > 0 && shape[1] > 0)
                {
                    buckets = checked((int)shape[0]);
                    styleDim = checked((int)shape[1]);
                }
                else if (shape.Length == 3 && shape[0] > 0 && shape[1] == 1 && shape[2] > 0)
                {
                    // Kokoro-82M voice pack format: [510, 1, 256]
                    buckets = checked((int)shape[0]);
                    styleDim = checked((int)shape[2]);
                }
                else if (shape.Length == 1 && shape[0] > 0)
                {
                    buckets = 1;
                    styleDim = checked((int)shape[0]);
                }
                else
                {
                    continue;
                }

                float[] data = KittenSafetensorsLoader.LoadFloatArray(
                    file,
                    kvp.Key,
                    expectedElementCount: checked(buckets * styleDim),
                    allowHalfPrecision: allowHalfPrecision);

                store._voices[kvp.Key] = (data, buckets, styleDim);
                store.StyleDim = styleDim;
            }

            return store;
        }
        catch
        {
            store.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Registers a custom voice style vector <c>[styleDim]</c> or matrix <c>[buckets * styleDim]</c>.
    /// </summary>
    public void RegisterVoice(string name, float[] styleData)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(styleData);

        if (styleData.Length == StyleDim)
        {
            _customVoices[name] = (styleData, 1, StyleDim);
            return;
        }

        if (styleData.Length > 0 && styleData.Length % StyleDim == 0)
        {
            _customVoices[name] = (styleData, styleData.Length / StyleDim, StyleDim);
            return;
        }

        if (styleData.Length == 256)
        {
            _customVoices[name] = (styleData, 1, 256);
            return;
        }

        if (styleData.Length == 400 * 256)
        {
            _customVoices[name] = (styleData, 400, 256);
            return;
        }

        throw new ArgumentException($"Style vector length ({styleData.Length}) must be {StyleDim} or a positive multiple of {StyleDim}.", nameof(styleData));
    }

    /// <summary>
    /// Retrieves a style vector for a given voice and length bucket (clamped to available buckets).
    /// </summary>
    public ReadOnlySpan<float> GetStyle(string voiceName, int lengthBucket)
    {
        if (_customVoices.TryGetValue(voiceName, out var custom))
        {
            int b = Math.Clamp(lengthBucket, 0, custom.Buckets - 1);
            return new ReadOnlySpan<float>(custom.Data, b * custom.StyleDim, custom.StyleDim);
        }

        if (_voices.TryGetValue(voiceName, out var builtIn))
        {
            int b = Math.Clamp(lengthBucket, 0, builtIn.Buckets - 1);
            return new ReadOnlySpan<float>(builtIn.Data, b * builtIn.StyleDim, builtIn.StyleDim);
        }

        foreach (var v in _voices.Values)
        {
            int b = Math.Clamp(lengthBucket, 0, v.Buckets - 1);
            return new ReadOnlySpan<float>(v.Data, b * v.StyleDim, v.StyleDim);
        }

        foreach (var v in _customVoices.Values)
        {
            int b = Math.Clamp(lengthBucket, 0, v.Buckets - 1);
            return new ReadOnlySpan<float>(v.Data, b * v.StyleDim, v.StyleDim);
        }

        throw new InvalidOperationException($"Voice '{voiceName}' not found and no default voices available.");
    }

    /// <summary>
    /// Computes a normalized weighted linear interpolation of multiple speaker style vectors at the specified length bucket.
    /// </summary>
    public float[] BlendVoices(IReadOnlyList<(string Voice, float Weight)> weights, int lengthBucket)
    {
        if (weights == null || weights.Count == 0)
            throw new ArgumentException("Voice blend requires at least one voice entry.", nameof(weights));

        double totalWeight = 0.0;
        for (int i = 0; i < weights.Count; i++)
        {
            if (weights[i].Weight > 0.0f) totalWeight += weights[i].Weight;
        }
        if (totalWeight <= 0.0)
            throw new ArgumentException("Voice blend weights must have a positive sum.", nameof(weights));

        float[] blended = new float[StyleDim];
        for (int i = 0; i < weights.Count; i++)
        {
            float w = weights[i].Weight;
            if (w <= 0.0f) continue;

            float normW = (float)(w / totalWeight);
            ReadOnlySpan<float> vec = GetStyle(weights[i].Voice, lengthBucket);
            int dims = Math.Min(blended.Length, vec.Length);
            for (int d = 0; d < dims; d++)
                blended[d] += vec[d] * normW;
        }

        return blended;
    }

    public void Dispose()
    {
    }
}
