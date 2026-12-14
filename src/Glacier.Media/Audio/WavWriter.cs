namespace Glacier.Media.Audio;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Pure C# high-performance SIMD WAV audio encoder and decoder for 16-bit PCM and 32-bit IEEE float formats.
/// Supports AVX-512/AVX2 vectorized PCM conversion, zero-allocation streaming <see cref="Stream"/> and
/// <see cref="IBufferWriter{T}"/> output, and interleaved multi-channel audio. Zero external dependencies, Native AOT compatible.
/// </summary>
public static class WavWriter
{
    public const int HeaderSize = 44;

    /// <summary>
    /// Writes a 44-byte RIFF WAVE header into <paramref name="header"/>.
    /// Pass <paramref name="dataChunkSize"/> = <c>-1</c> (0xFFFFFFFF) for open-ended streaming WAV responses.
    /// </summary>
    public static void WriteWavHeader(
        Span<byte> header,
        int sampleRate,
        short channels,
        short bitsPerSample,
        short audioFormat,
        int dataChunkSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (header.Length < HeaderSize)
            throw new ArgumentException($"Header buffer must be at least {HeaderSize} bytes.", nameof(header));

        int bytesPerSample = bitsPerSample / 8;
        int blockAlign = checked(channels * bytesPerSample);
        int byteRate = checked(sampleRate * blockAlign);
        uint riffSize = dataChunkSize < 0 ? 0xFFFFFFFFu : (uint)(36 + dataChunkSize);
        uint dataSize = dataChunkSize < 0 ? 0xFFFFFFFFu : (uint)dataChunkSize;

        // "RIFF"
        header[0] = (byte)'R'; header[1] = (byte)'I'; header[2] = (byte)'F'; header[3] = (byte)'F';
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(4, 4), riffSize);
        // "WAVE"
        header[8] = (byte)'W'; header[9] = (byte)'A'; header[10] = (byte)'V'; header[11] = (byte)'E';
        // "fmt "
        header[12] = (byte)'f'; header[13] = (byte)'m'; header[14] = (byte)'t'; header[15] = (byte)' ';
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(16, 4), 16);
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(20, 2), audioFormat);
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(22, 2), channels);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(24, 4), sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(28, 4), byteRate);
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(32, 2), (short)blockAlign);
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(34, 2), bitsPerSample);
        // "data"
        header[36] = (byte)'d'; header[37] = (byte)'a'; header[38] = (byte)'t'; header[39] = (byte)'a';
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(40, 4), dataSize);
    }

    /// <summary>
    /// Writes a 44-byte RIFF WAVE header to a stream (pass <paramref name="dataChunkSize"/> = -1 for streaming HTTP responses).
    /// </summary>
    public static void WriteWavHeader(
        Stream stream,
        int sampleRate = 24000,
        short channels = 1,
        short bitsPerSample = 16,
        short audioFormat = 1,
        int dataChunkSize = -1)
    {
        ArgumentNullException.ThrowIfNull(stream);
        Span<byte> header = stackalloc byte[HeaderSize];
        WriteWavHeader(header, sampleRate, channels, bitsPerSample, audioFormat, dataChunkSize);
        stream.Write(header);
    }

    /// <summary>
    /// Writes 32-bit floating-point mono audio samples (-1.0f to +1.0f) as a 16-bit PCM WAV file.
    /// When <paramref name="channels"/> &gt; 1, each mono sample is replicated across channels.
    /// </summary>
    public static void WritePcm16(string filePath, ReadOnlySpan<float> samples, int sampleRate = 24000, short channels = 1)
    {
        using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 65536);
        WritePcm16(stream, samples, sampleRate, channels);
    }

    /// <summary>
    /// Writes a complete 16-bit PCM WAV stream using AVX-512/AVX2 vectorized sample conversion with zero per-sample allocations.
    /// </summary>
    public static void WritePcm16(Stream stream, ReadOnlySpan<float> samples, int sampleRate = 24000, short channels = 1)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);

        long totalBytes = (long)samples.Length * sizeof(short) * channels;
        if (totalBytes > int.MaxValue - HeaderSize)
            throw new ArgumentOutOfRangeException(nameof(samples), "Audio buffer exceeds maximum WAV file size.");

        WriteWavHeader(stream, sampleRate, channels, bitsPerSample: 16, audioFormat: 1, dataChunkSize: (int)totalBytes);
        WriteRawPcm16(stream, samples, channels);
    }

    /// <summary>
    /// Writes raw 16-bit PCM sample bytes (no RIFF header) directly into <paramref name="stream"/> using pooled SIMD buffers.
    /// Ideal for chunked HTTP audio streaming (e.g., <c>/v1/audio/speech</c>).
    /// </summary>
    public static void WriteRawPcm16(Stream stream, ReadOnlySpan<float> samples, short channels = 1)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (samples.IsEmpty) return;

        const int ChunkSamples = 4096;
        short[] pcmBuf = ArrayPool<short>.Shared.Rent(ChunkSamples);
        short[]? repBuf = channels > 1 ? ArrayPool<short>.Shared.Rent(ChunkSamples * channels) : null;
        try
        {
            int offset = 0;
            while (offset < samples.Length)
            {
                int count = Math.Min(ChunkSamples, samples.Length - offset);
                SimdAudioMath.Float32ToInt16(samples.Slice(offset, count), pcmBuf.AsSpan(0, count));

                if (channels == 1)
                {
                    WriteLittleEndianInt16Span(stream, pcmBuf.AsSpan(0, count));
                }
                else
                {
                    Span<short> dst = repBuf.AsSpan(0, count * channels);
                    for (int i = 0; i < count; i++)
                    {
                        short v = pcmBuf[i];
                        int dstBase = i * channels;
                        for (int c = 0; c < channels; c++) dst[dstBase + c] = v;
                    }
                    WriteLittleEndianInt16Span(stream, dst);
                }

                offset += count;
            }
        }
        finally
        {
            ArrayPool<short>.Shared.Return(pcmBuf);
            if (repBuf != null) ArrayPool<short>.Shared.Return(repBuf);
        }
    }

    /// <summary>
    /// Appends raw 16-bit little-endian PCM bytes directly into an <see cref="IBufferWriter{T}"/> using AVX-512/AVX2 SIMD.
    /// </summary>
    public static void WriteChunkedPcm16(IBufferWriter<byte> writer, ReadOnlySpan<float> samples)
    {
        ArgumentNullException.ThrowIfNull(writer);
        if (samples.IsEmpty) return;

        int byteCount = checked(samples.Length * sizeof(short));
        Span<byte> span = writer.GetSpan(byteCount);
        Span<short> pcmSpan = MemoryMarshal.Cast<byte, short>(span.Slice(0, byteCount));
        SimdAudioMath.Float32ToInt16(samples, pcmSpan);

        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < pcmSpan.Length; i++)
                pcmSpan[i] = BinaryPrimitives.ReverseEndianness(pcmSpan[i]);
        }

        writer.Advance(byteCount);
    }

    /// <summary>
    /// Writes interleaved multi-channel floating-point samples (<c>samples.Length % channels == 0</c>) as a 16-bit PCM WAV file.
    /// </summary>
    public static void WriteInterleavedPcm16(string filePath, ReadOnlySpan<float> interleavedSamples, int sampleRate, short channels)
    {
        using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 65536);
        WriteInterleavedPcm16(stream, interleavedSamples, sampleRate, channels);
    }

    /// <summary>
    /// Writes interleaved multi-channel floating-point samples as a 16-bit PCM WAV stream.
    /// </summary>
    public static void WriteInterleavedPcm16(Stream stream, ReadOnlySpan<float> interleavedSamples, int sampleRate, short channels)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (interleavedSamples.Length % channels != 0)
            throw new ArgumentException($"Interleaved sample count ({interleavedSamples.Length}) must be divisible by channels ({channels}).", nameof(interleavedSamples));

        long totalBytes = (long)interleavedSamples.Length * sizeof(short);
        if (totalBytes > int.MaxValue - HeaderSize)
            throw new ArgumentOutOfRangeException(nameof(interleavedSamples), "Audio buffer exceeds maximum WAV file size.");

        WriteWavHeader(stream, sampleRate, channels, bitsPerSample: 16, audioFormat: 1, dataChunkSize: (int)totalBytes);
        WriteRawPcm16(stream, interleavedSamples, channels: 1);
    }

    /// <summary>
    /// Encodes interleaved multi-channel float samples into an in-memory 16-bit PCM WAV byte array.
    /// </summary>
    public static byte[] ToInterleavedPcm16Bytes(ReadOnlySpan<float> interleavedSamples, int sampleRate, short channels)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (interleavedSamples.Length % channels != 0)
            throw new ArgumentException($"Interleaved sample count ({interleavedSamples.Length}) must be divisible by channels ({channels}).", nameof(interleavedSamples));

        long totalBytes = (long)interleavedSamples.Length * sizeof(short);
        if (totalBytes > int.MaxValue - HeaderSize)
            throw new ArgumentOutOfRangeException(nameof(interleavedSamples), "Audio buffer exceeds maximum WAV buffer size.");

        int dataChunkSize = (int)totalBytes;
        byte[] buffer = new byte[HeaderSize + dataChunkSize];
        WriteWavHeader(buffer.AsSpan(0, HeaderSize), sampleRate, channels, bitsPerSample: 16, audioFormat: 1, dataChunkSize: dataChunkSize);

        Span<short> pcmDst = MemoryMarshal.Cast<byte, short>(buffer.AsSpan(HeaderSize, dataChunkSize));
        SimdAudioMath.Float32ToInt16(interleavedSamples, pcmDst);
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < pcmDst.Length; i++)
                pcmDst[i] = BinaryPrimitives.ReverseEndianness(pcmDst[i]);
        }

        return buffer;
    }

    /// <summary>
    /// Writes 32-bit floating-point audio samples as a 32-bit IEEE float WAV file.
    /// </summary>
    public static void WriteFloat32(string filePath, ReadOnlySpan<float> samples, int sampleRate = 24000, short channels = 1)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);

        long totalBytes = (long)samples.Length * sizeof(float) * channels;
        if (totalBytes > int.MaxValue - HeaderSize)
            throw new ArgumentOutOfRangeException(nameof(samples), "Audio buffer exceeds maximum WAV file size.");

        using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 65536);
        WriteWavHeader(stream, sampleRate, channels, bitsPerSample: 32, audioFormat: 3, dataChunkSize: (int)totalBytes);

        if (channels == 1 && BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(samples));
            return;
        }

        const int ChunkSamples = 4096;
        byte[] buf = ArrayPool<byte>.Shared.Rent(ChunkSamples * channels * sizeof(float));
        try
        {
            int offset = 0;
            while (offset < samples.Length)
            {
                int count = Math.Min(ChunkSamples, samples.Length - offset);
                int bytePos = 0;
                for (int i = 0; i < count; i++)
                {
                    float v = samples[offset + i];
                    for (int c = 0; c < channels; c++)
                    {
                        BinaryPrimitives.WriteSingleLittleEndian(buf.AsSpan(bytePos, 4), v);
                        bytePos += 4;
                    }
                }
                stream.Write(buf, 0, bytePos);
                offset += count;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buf);
        }
    }

    /// <summary>
    /// Encodes mono float samples into an in-memory byte buffer containing the complete 16-bit PCM WAV using AVX-512/AVX2 SIMD.
    /// When <paramref name="channels"/> &gt; 1, each mono sample is replicated across channels.
    /// </summary>
    public static byte[] ToPcm16Bytes(ReadOnlySpan<float> samples, int sampleRate = 24000, short channels = 1)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);

        long totalBytes = (long)samples.Length * sizeof(short) * channels;
        if (totalBytes > int.MaxValue - HeaderSize)
            throw new ArgumentOutOfRangeException(nameof(samples), "Audio buffer exceeds maximum WAV buffer size.");

        int dataChunkSize = (int)totalBytes;
        byte[] buffer = new byte[HeaderSize + dataChunkSize];
        WriteWavHeader(buffer.AsSpan(0, HeaderSize), sampleRate, channels, bitsPerSample: 16, audioFormat: 1, dataChunkSize: dataChunkSize);

        if (samples.IsEmpty) return buffer;

        Span<short> pcmDst = MemoryMarshal.Cast<byte, short>(buffer.AsSpan(HeaderSize, dataChunkSize));
        if (channels == 1)
        {
            SimdAudioMath.Float32ToInt16(samples, pcmDst);
        }
        else
        {
            short[] monoPcm = ArrayPool<short>.Shared.Rent(samples.Length);
            try
            {
                SimdAudioMath.Float32ToInt16(samples, monoPcm.AsSpan(0, samples.Length));
                for (int i = 0; i < samples.Length; i++)
                {
                    short v = monoPcm[i];
                    int dstBase = i * channels;
                    for (int c = 0; c < channels; c++)
                        pcmDst[dstBase + c] = v;
                }
            }
            finally
            {
                ArrayPool<short>.Shared.Return(monoPcm);
            }
        }

        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < pcmDst.Length; i++)
                pcmDst[i] = BinaryPrimitives.ReverseEndianness(pcmDst[i]);
        }

        return buffer;
    }

    /// <summary>
    /// Parses a standard RIFF WAVE file (supporting arbitrary intermediate chunks such as LIST/JUNK/fact,
    /// 8/16/24/32-bit PCM, 32-bit IEEE float, WAVE_FORMAT_EXTENSIBLE, and multi-channel downmixing) into mono float samples.
    /// </summary>
    public static float[] ReadMonoFloat(ReadOnlySpan<byte> wavBytes, out int sampleRate)
    {
        if (wavBytes.Length < 12 ||
            wavBytes[0] != (byte)'R' || wavBytes[1] != (byte)'I' || wavBytes[2] != (byte)'F' || wavBytes[3] != (byte)'F' ||
            wavBytes[8] != (byte)'W' || wavBytes[9] != (byte)'A' || wavBytes[10] != (byte)'V' || wavBytes[11] != (byte)'E')
        {
            throw new InvalidDataException("Invalid RIFF WAVE header.");
        }

        bool foundFmt = false;
        ushort audioFormat = 0;
        ushort channels = 0;
        sampleRate = 0;
        ushort bitsPerSample = 0;
        int dataOffset = -1;
        int dataLength = 0;

        int pos = 12;
        while (pos + 8 <= wavBytes.Length)
        {
            uint chunkId = BinaryPrimitives.ReadUInt32LittleEndian(wavBytes.Slice(pos, 4));
            uint rawChunkSize = BinaryPrimitives.ReadUInt32LittleEndian(wavBytes.Slice(pos + 4, 4));
            if (rawChunkSize > int.MaxValue && chunkId != 0x61746164u)
            {
                throw new InvalidDataException("Corrupt RIFF chunk size.");
            }

            int payloadStart = pos + 8;
            int available = wavBytes.Length - payloadStart;
            int effectiveSize = rawChunkSize == 0xFFFFFFFFu ? available : (int)Math.Min(rawChunkSize, (uint)available);

            if (chunkId == 0x20746D66u) // 'fmt '
            {
                if (effectiveSize < 16)
                    throw new InvalidDataException("RIFF 'fmt ' chunk is truncated.");

                var fmt = wavBytes.Slice(payloadStart, effectiveSize);
                audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(0, 2));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(2, 2));
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(fmt.Slice(4, 4));
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(14, 2));

                if (audioFormat == 0xFFFE && effectiveSize >= 26)
                {
                    audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(fmt.Slice(24, 2));
                }
                foundFmt = true;
            }
            else if (chunkId == 0x61746164u) // 'data'
            {
                dataOffset = payloadStart;
                dataLength = effectiveSize;
                break;
            }

            long nextPos = (long)payloadStart + rawChunkSize + (rawChunkSize & 1);
            if (nextPos > wavBytes.Length || nextPos <= pos) break;
            pos = (int)nextPos;
        }

        if (!foundFmt || channels == 0 || sampleRate <= 0)
            throw new InvalidDataException("RIFF WAVE file is missing a valid 'fmt ' chunk.");
        if (dataOffset < 0)
            throw new InvalidDataException("RIFF WAVE file is missing a 'data' chunk.");

        int bytesPerSample = bitsPerSample / 8;
        if (bytesPerSample <= 0)
            throw new NotSupportedException($"Unsupported WAV bitsPerSample: {bitsPerSample}.");

        int frameStride = bytesPerSample * channels;
        int frameCount = dataLength / frameStride;
        var mono = new float[frameCount];
        var data = wavBytes.Slice(dataOffset, frameCount * frameStride);

        // SIMD fast path for 16-bit mono PCM on little-endian architectures
        if (audioFormat == 1 && bitsPerSample == 16 && channels == 1 && BitConverter.IsLittleEndian)
        {
            SimdAudioMath.Int16ToFloat32(MemoryMarshal.Cast<byte, short>(data), mono);
            return mono;
        }

        // Fast path for 32-bit IEEE float mono
        if (audioFormat == 3 && bitsPerSample == 32 && channels == 1 && BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, float>(data).CopyTo(mono);
            return mono;
        }

        float invChannels = 1.0f / channels;
        for (int f = 0; f < frameCount; f++)
        {
            float sum = 0f;
            int frameBase = f * frameStride;
            for (int c = 0; c < channels; c++)
            {
                int off = frameBase + c * bytesPerSample;
                float sample = (audioFormat, bitsPerSample) switch
                {
                    (1, 8) => (data[off] - 128) / 128.0f,
                    (1, 16) => BinaryPrimitives.ReadInt16LittleEndian(data.Slice(off, 2)) / 32768.0f,
                    (1, 24) => (((sbyte)data[off + 2] << 16) | (data[off + 1] << 8) | data[off]) / 8388608.0f,
                    (1, 32) => BinaryPrimitives.ReadInt32LittleEndian(data.Slice(off, 4)) / 2147483648.0f,
                    (3, 32) => BinaryPrimitives.ReadSingleLittleEndian(data.Slice(off, 4)),
                    _ => throw new NotSupportedException($"Unsupported WAV encoding (format={audioFormat}, bits={bitsPerSample}).")
                };
                sum += sample;
            }
            mono[f] = sum * invChannels;
        }

        return mono;
    }

    private static void WriteLittleEndianInt16Span(Stream stream, Span<short> samples)
    {
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < samples.Length; i++)
                samples[i] = BinaryPrimitives.ReverseEndianness(samples[i]);
        }
        stream.Write(MemoryMarshal.AsBytes(samples));
    }
}
