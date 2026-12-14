namespace Glacier.Media;

using System;
using System.Collections.Generic;
using System.Threading;
using Glacier.Inference.Gpu;

/// <summary>
/// Thread-safe power-of-two / page-aligned GPU device buffer pool backed by a <see cref="NativeGpuDriver"/>.
/// Eliminates repetitive <c>cuMemAlloc</c>/<c>cuMemFree</c> (<c>hipMalloc</c>/<c>hipFree</c>) driver churn
/// during tiled VAE decoding and multi-step diffusion inference.
/// </summary>
public sealed class MediaGpuBufferPool : IDisposable
{
    private const nuint MinBucketBytes = 4096;
    private readonly NativeGpuDriver _driver;
    private readonly ulong _maxPooledBytes;
    private readonly Lock _sync = new();
    private readonly Dictionary<nuint, Stack<IntPtr>> _buckets = new();
    private ulong _pooledBytes;
    private ulong _activeRentedBytes;
    private long _cacheHits;
    private long _cacheMisses;
    private bool _disposed;

    public MediaGpuBufferPool(NativeGpuDriver driver, ulong maxPooledBytes = 512UL * 1024 * 1024)
    {
        ArgumentNullException.ThrowIfNull(driver);
        _driver = driver;
        _maxPooledBytes = maxPooledBytes;
    }

    public ulong PooledBytes
    {
        get { lock (_sync) return _pooledBytes; }
    }

    public ulong ActiveRentedBytes
    {
        get { lock (_sync) return _activeRentedBytes; }
    }

    public long CacheHits => Volatile.Read(ref _cacheHits);
    public long CacheMisses => Volatile.Read(ref _cacheMisses);

    /// <summary>
    /// Rents a device buffer of at least <paramref name="minBytes"/> bytes, rounded up to a pool bucket size.
    /// </summary>
    public (IntPtr Ptr, nuint Capacity) Rent(nuint minBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        nuint bucket = ComputeBucketSize(minBytes);

        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_buckets.TryGetValue(bucket, out var stack) && stack.Count > 0)
            {
                IntPtr reused = stack.Pop();
                _pooledBytes -= bucket;
                _activeRentedBytes += bucket;
                Interlocked.Increment(ref _cacheHits);
                return (reused, bucket);
            }
        }

        _driver.MakeCurrent();
        IntPtr allocated = _driver.AllocateDevice(bucket);
        lock (_sync)
        {
            if (_disposed)
            {
                _driver.FreeDevice(allocated);
                throw new ObjectDisposedException(nameof(MediaGpuBufferPool));
            }
            _activeRentedBytes += bucket;
        }
        Interlocked.Increment(ref _cacheMisses);
        return (allocated, bucket);
    }

    /// <summary>
    /// Returns a rented device buffer to the pool, or immediately frees it if the pool is over budget or disposed.
    /// </summary>
    public void Return(IntPtr ptr, nuint capacity)
    {
        if (ptr == IntPtr.Zero)
            return;

        bool shouldFree = false;
        lock (_sync)
        {
            if (_activeRentedBytes >= capacity)
                _activeRentedBytes -= capacity;
            else
                _activeRentedBytes = 0;

            if (_disposed || _pooledBytes + capacity > _maxPooledBytes)
            {
                shouldFree = true;
            }
            else
            {
                if (!_buckets.TryGetValue(capacity, out var stack))
                {
                    stack = new Stack<IntPtr>(4);
                    _buckets[capacity] = stack;
                }
                stack.Push(ptr);
                _pooledBytes += capacity;
            }
        }

        if (shouldFree)
        {
            _driver.MakeCurrent();
            _driver.FreeDevice(ptr);
        }
    }

    /// <summary>
    /// Releases all idle cached device buffers back to the GPU driver.
    /// </summary>
    public void Trim()
    {
        List<IntPtr>? toFree = null;
        lock (_sync)
        {
            if (_pooledBytes == 0)
                return;

            toFree = new List<IntPtr>();
            foreach (var stack in _buckets.Values)
            {
                while (stack.Count > 0)
                    toFree.Add(stack.Pop());
            }
            _buckets.Clear();
            _pooledBytes = 0;
        }

        if (toFree is { Count: > 0 })
        {
            _driver.MakeCurrent();
            for (int i = 0; i < toFree.Count; i++)
            {
                _driver.FreeDevice(toFree[i]);
            }
        }
    }

    public void Dispose()
    {
        List<IntPtr>? toFree = null;
        lock (_sync)
        {
            if (_disposed) return;
            _disposed = true;
            if (_pooledBytes > 0)
            {
                toFree = new List<IntPtr>();
                foreach (var stack in _buckets.Values)
                {
                    while (stack.Count > 0)
                        toFree.Add(stack.Pop());
                }
                _buckets.Clear();
                _pooledBytes = 0;
            }
        }

        if (toFree is { Count: > 0 })
        {
            try
            {
                _driver.MakeCurrent();
                for (int i = 0; i < toFree.Count; i++)
                {
                    _driver.FreeDevice(toFree[i]);
                }
            }
            catch
            {
                // Suppress driver teardown errors during disposal.
            }
        }
    }

    private static nuint ComputeBucketSize(nuint minBytes)
    {
        if (minBytes <= MinBucketBytes)
            return MinBucketBytes;

        // Round up to next power of two up to 16 MiB, then align to 1 MiB increments to bound fragmentation.
        const nuint sixteenMiB = 16u * 1024u * 1024u;
        if (minBytes <= sixteenMiB)
        {
            ulong v = minBytes - 1;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            v |= v >> 32;
            return (nuint)(v + 1);
        }

        const nuint oneMiB = 1024u * 1024u;
        return ((minBytes + oneMiB - 1) / oneMiB) * oneMiB;
    }
}
