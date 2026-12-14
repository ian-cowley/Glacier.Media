namespace Glacier.Media.Audio.Dsp;

using System;
using System.Buffers;
using System.Numerics;

/// <summary>
/// Zero-overhead scoped rental wrapper over a hybrid scratch pool that uses <see cref="ArrayPool{T}.Shared"/>
/// for small/medium buffers (&lt;= 4 MB) and a best-fit large-tensor cache (up to 128 MB) to eliminate LOH churn
/// across variable-length neural vocoder utterances.
/// </summary>
internal ref struct PooledFloatBuffer
{
    private float[]? _array;
    private readonly bool _fromLargePool;
    public readonly int Length;

    public PooledFloatBuffer(int length, bool clear = false)
    {
        Length = length;
        if (length > 0)
        {
            _fromLargePool = length > AudioScratchPool.SharedMaxElements;
            _array = AudioScratchPool.RentArray(length, _fromLargePool);
            if (clear)
                _array.AsSpan(0, length).Clear();
        }
        else
        {
            _fromLargePool = false;
            _array = null;
        }
    }

    public readonly Span<float> Span => _array is null ? Span<float>.Empty : _array.AsSpan(0, Length);
    public readonly ReadOnlySpan<float> ReadOnlySpan => _array is null ? ReadOnlySpan<float>.Empty : _array.AsSpan(0, Length);
    public readonly float[] RawArray => _array ?? Array.Empty<float>();

    public void Dispose()
    {
        var arr = _array;
        if (arr is not null)
        {
            _array = null;
            AudioScratchPool.ReturnArray(arr, _fromLargePool);
        }
    }
}

/// <summary>
/// Factory helper for renting pooled scratch buffers cleanly across lock-free TLS small buckets
/// and a best-fit large-tensor cache (avoiding power-of-2 bucket misses on variable-length utterances).
/// </summary>
internal static class AudioScratchPool
{
    // ArrayPool<float>.Shared caps pooled arrays at 1,048,576 elements (4 MB).
    // High-resolution iSTFTNet/HiFi-GAN vocoder stages need 2M-16M float buffers; cache up to 12 large buffers (<= 32M floats each)
    // using best-fit reuse so shorter utterances seamlessly reuse already-allocated buffers without LOH misses.
    internal const int SharedMaxElements = 1_048_576;
    private const int MaxLargePoolElements = 32 * 1024 * 1024;
    private const int MaxLargeCachedBuffers = 12;

    private static readonly object s_largeLock = new();
    private static readonly float[]?[] s_largeCache = new float[]?[MaxLargeCachedBuffers];
    private static int s_largeCacheCount;

    internal static float[] RentArray(int length, bool useLargePool)
        => useLargePool ? RentLarge(length) : ArrayPool<float>.Shared.Rent(length);

    internal static void ReturnArray(float[] array, bool fromLargePool)
    {
        if (fromLargePool)
            ReturnLarge(array);
        else
            ArrayPool<float>.Shared.Return(array);
    }

    private static float[] RentLarge(int length)
    {
        lock (s_largeLock)
        {
            int bestIdx = -1;
            int bestLen = int.MaxValue;
            for (int i = 0; i < s_largeCacheCount; i++)
            {
                float[]? candidate = s_largeCache[i];
                if (candidate != null && candidate.Length >= length && candidate.Length < bestLen)
                {
                    bestLen = candidate.Length;
                    bestIdx = i;
                }
            }

            if (bestIdx >= 0)
            {
                float[] found = s_largeCache[bestIdx]!;
                int last = --s_largeCacheCount;
                s_largeCache[bestIdx] = s_largeCache[last];
                s_largeCache[last] = null;
                return found;
            }
        }

        int allocLen = length <= MaxLargePoolElements
            ? (int)BitOperations.RoundUpToPowerOf2((uint)length)
            : length;
        return new float[allocLen];
    }

    private static void ReturnLarge(float[] array)
    {
        if (array.Length > MaxLargePoolElements)
            return;

        lock (s_largeLock)
        {
            if (s_largeCacheCount < MaxLargeCachedBuffers)
            {
                s_largeCache[s_largeCacheCount++] = array;
                return;
            }

            // Keep larger reusable buffers in cache so subsequent utterances of equal or shorter length stay 0-alloc
            int minIdx = -1;
            int minLen = array.Length;
            for (int i = 0; i < s_largeCacheCount; i++)
            {
                float[]? candidate = s_largeCache[i];
                if (candidate != null && candidate.Length < minLen)
                {
                    minLen = candidate.Length;
                    minIdx = i;
                }
            }

            if (minIdx >= 0)
                s_largeCache[minIdx] = array;
        }
    }

    public static PooledFloatBuffer Rent(int length, bool clear = false) => new(length, clear);
}
