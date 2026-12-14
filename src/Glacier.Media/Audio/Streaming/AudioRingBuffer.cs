namespace Glacier.Media.Audio.Streaming;

using System;
using System.Numerics;
using System.Threading;

/// <summary>
/// Lock-free Single-Producer Single-Consumer (SPSC) floating-point PCM audio ring buffer.
/// Uses power-of-2 capacity bitmasking and acquire/release volatile barriers with zero heap allocations on hot paths.
/// </summary>
public sealed class AudioRingBuffer
{
    private readonly float[] _buffer;
    private readonly int _mask;
    private long _writeIndex;
    private long _readIndex;
    private long _droppedSamples;

    public int Capacity => _buffer.Length;
    public long DroppedSamples => Volatile.Read(ref _droppedSamples);

    public int AvailableToRead
    {
        get
        {
            long w = Volatile.Read(ref _writeIndex);
            long r = Volatile.Read(ref _readIndex);
            return (int)Math.Clamp(w - r, 0, _buffer.Length);
        }
    }

    public int AvailableToWrite => _buffer.Length - AvailableToRead;

    public AudioRingBuffer(int minimumCapacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(minimumCapacity);
        int cap = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(minimumCapacity, 2));
        _buffer = new float[cap];
        _mask = cap - 1;
    }

    /// <summary>
    /// Writes as many samples as fit without blocking (producer thread only).
    /// Returns the number of samples written so callers can retry/backpressure any remaining slice
    /// without counting retried samples as dropped. Use <see cref="WriteOrDrop"/> in real-time callbacks
    /// that discard overflow samples.
    /// </summary>
    public int Write(ReadOnlySpan<float> source)
    {
        if (source.IsEmpty) return 0;

        long write = Volatile.Read(ref _writeIndex);
        long read = Volatile.Read(ref _readIndex);
        int free = _buffer.Length - (int)(write - read);
        int toWrite = Math.Min(source.Length, free);

        if (toWrite <= 0) return 0;

        int pos = (int)(write & _mask);
        int firstPart = Math.Min(toWrite, _buffer.Length - pos);
        source.Slice(0, firstPart).CopyTo(_buffer.AsSpan(pos, firstPart));

        int secondPart = toWrite - firstPart;
        if (secondPart > 0)
            source.Slice(firstPart, secondPart).CopyTo(_buffer.AsSpan(0, secondPart));

        Volatile.Write(ref _writeIndex, write + toWrite);
        return toWrite;
    }

    /// <summary>
    /// Writes as many samples as fit without blocking and records any unwritten overflow samples
    /// in <see cref="DroppedSamples"/> (for real-time audio callbacks that discard overflows).
    /// </summary>
    public int WriteOrDrop(ReadOnlySpan<float> source)
    {
        int written = Write(source);
        if (written < source.Length)
            Interlocked.Add(ref _droppedSamples, source.Length - written);
        return written;
    }

    /// <summary>
    /// Reads up to <paramref name="destination"/> length samples without blocking (consumer thread only).
    /// </summary>
    public int Read(Span<float> destination)
    {
        if (destination.IsEmpty) return 0;

        long write = Volatile.Read(ref _writeIndex);
        long read = Volatile.Read(ref _readIndex);
        int avail = (int)(write - read);
        int toRead = Math.Min(destination.Length, avail);

        if (toRead <= 0) return 0;

        int pos = (int)(read & _mask);
        int firstPart = Math.Min(toRead, _buffer.Length - pos);
        _buffer.AsSpan(pos, firstPart).CopyTo(destination.Slice(0, firstPart));

        int secondPart = toRead - firstPart;
        if (secondPart > 0)
            _buffer.AsSpan(0, secondPart).CopyTo(destination.Slice(firstPart, secondPart));

        Volatile.Write(ref _readIndex, read + toRead);
        return toRead;
    }

    /// <summary>
    /// Discards all unread samples (safe on consumer thread or when paused).
    /// </summary>
    public void Clear()
    {
        long w = Volatile.Read(ref _writeIndex);
        Volatile.Write(ref _readIndex, w);
    }
}
