namespace Glacier.Media.Image;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;

/// <summary>
/// Pure C# .NET 10 Portable Network Graphics (PNG) 24-bit RGB and 32-bit RGBA serializer.
/// Supports AVX-512/AVX2 minimum-SAD adaptive scanline filtering, Slicing-by-8 CRC-32,
/// <c>tEXt</c> metadata chunks, and zero-dependency streaming to files, streams, or byte arrays.
/// </summary>
public static class PngWriter
{
    private static ReadOnlySpan<byte> PngSignature => [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    /// <summary>
    /// Saves a 24-bit RGB image to a PNG file. Uses filter type 0 (None) by default for strict compatibility;
    /// use the overload with <c>adaptiveFiltering: true</c> for 30-60% smaller files.
    /// </summary>
    public static void SavePng24(string filePath, ReadOnlySpan<byte> rgbPixels, int width, int height)
        => SavePng24(filePath, rgbPixels, width, height, adaptiveFiltering: false, textMetadata: null);

    /// <summary>
    /// Saves a 24-bit RGB image to a PNG file with optional adaptive scanline filtering and <c>tEXt</c> metadata.
    /// </summary>
    public static void SavePng24(
        string filePath,
        ReadOnlySpan<byte> rgbPixels,
        int width,
        int height,
        bool adaptiveFiltering,
        IReadOnlyDictionary<string, string>? textMetadata = null)
    {
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        WritePng(fs, rgbPixels, width, height, channels: 3, adaptiveFiltering, textMetadata);
    }

    /// <summary>
    /// Saves a 32-bit RGBA image to a PNG file with optional adaptive scanline filtering and <c>tEXt</c> metadata.
    /// </summary>
    public static void SavePng32(
        string filePath,
        ReadOnlySpan<byte> rgbaPixels,
        int width,
        int height,
        bool adaptiveFiltering = true,
        IReadOnlyDictionary<string, string>? textMetadata = null)
    {
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        WritePng(fs, rgbaPixels, width, height, channels: 4, adaptiveFiltering, textMetadata);
    }

    /// <summary>
    /// Encodes a 24-bit RGB image into an in-memory PNG byte array.
    /// </summary>
    public static byte[] EncodePng24(
        ReadOnlySpan<byte> rgbPixels,
        int width,
        int height,
        bool adaptiveFiltering = true,
        IReadOnlyDictionary<string, string>? textMetadata = null)
    {
        using var ms = new MemoryStream(Math.Max(256, width * height));
        WritePng(ms, rgbPixels, width, height, channels: 3, adaptiveFiltering, textMetadata);
        return ms.ToArray();
    }

    /// <summary>
    /// Encodes a 32-bit RGBA image into an in-memory PNG byte array.
    /// </summary>
    public static byte[] EncodePng32(
        ReadOnlySpan<byte> rgbaPixels,
        int width,
        int height,
        bool adaptiveFiltering = true,
        IReadOnlyDictionary<string, string>? textMetadata = null)
    {
        using var ms = new MemoryStream(Math.Max(256, width * height));
        WritePng(ms, rgbaPixels, width, height, channels: 4, adaptiveFiltering, textMetadata);
        return ms.ToArray();
    }

    /// <summary>
    /// Writes a 24-bit RGB (channels=3) or 32-bit RGBA (channels=4) PNG image directly to a stream.
    /// </summary>
    public static void WritePng(
        Stream destination,
        ReadOnlySpan<byte> pixels,
        int width,
        int height,
        int channels = 3,
        bool adaptiveFiltering = true,
        IReadOnlyDictionary<string, string>? textMetadata = null)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), "PNG dimensions must be positive.");
        if (channels != 3 && channels != 4)
            throw new ArgumentOutOfRangeException(nameof(channels), "PNG writer supports 3 (RGB) or 4 (RGBA) channels.");
        int rowLength = checked(width * channels);
        if (pixels.Length < checked(rowLength * height))
            throw new ArgumentException("Pixel buffer is smaller than width * height * channels.", nameof(pixels));

        // 1. Standard PNG Signature (8 bytes)
        destination.Write(PngSignature);

        // 2. IHDR Chunk (Image Header)
        Span<byte> ihdrData = stackalloc byte[13];
        BinaryPrimitives.WriteUInt32BigEndian(ihdrData.Slice(0, 4), (uint)width);
        BinaryPrimitives.WriteUInt32BigEndian(ihdrData.Slice(4, 4), (uint)height);
        ihdrData[8] = 8; // Bit depth: 8 bits per channel
        ihdrData[9] = channels == 4 ? (byte)6 : (byte)2; // Color type: 2 (RGB) or 6 (RGBA)
        ihdrData[10] = 0; // Compression method: 0 (deflate)
        ihdrData[11] = 0; // Filter method: 0 (standard adaptive)
        ihdrData[12] = 0; // Interlace method: 0 (non-interlaced)
        WriteChunk(destination, "IHDR"u8, ihdrData);

        // 2b. Optional tEXt metadata chunks (W3C PNG spec: keyword [1..79 Latin-1] + 0x00 + text)
        if (textMetadata != null)
        {
            foreach (var kvp in textMetadata)
            {
                if (string.IsNullOrEmpty(kvp.Key)) continue;
                string key = kvp.Key.Length > 79 ? kvp.Key[..79] : kvp.Key;
                byte[] keyBytes = Encoding.Latin1.GetBytes(key);
                byte[] valBytes = Encoding.Latin1.GetBytes(kvp.Value ?? string.Empty);
                int payloadLen = keyBytes.Length + 1 + valBytes.Length;
                byte[] rentedText = ArrayPool<byte>.Shared.Rent(payloadLen);
                try
                {
                    keyBytes.CopyTo(rentedText, 0);
                    rentedText[keyBytes.Length] = 0;
                    valBytes.CopyTo(rentedText, keyBytes.Length + 1);
                    WriteChunk(destination, "tEXt"u8, rentedText.AsSpan(0, payloadLen));
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(rentedText);
                }
            }
        }

        // 3. IDAT Chunk (ZLib Compressed Scanlines)
        int filteredRowLen = 1 + rowLength;
        byte[] rentedRow = ArrayPool<byte>.Shared.Rent(filteredRowLen);
        byte[]? rentedScratch = adaptiveFiltering ? ArrayPool<byte>.Shared.Rent(rowLength * 4) : null;
        try
        {
            Span<byte> filteredRow = rentedRow.AsSpan(0, filteredRowLen);
            Span<byte> scratch = rentedScratch != null ? rentedScratch.AsSpan(0, rowLength * 4) : Span<byte>.Empty;

            using var compressedMs = new MemoryStream();
            using (var zlib = new ZLibStream(compressedMs, CompressionLevel.Optimal, leaveOpen: true))
            {
                if (!adaptiveFiltering)
                {
                    filteredRow[0] = 0; // Filter type: None
                    for (int y = 0; y < height; y++)
                    {
                        pixels.Slice(y * rowLength, rowLength).CopyTo(filteredRow.Slice(1));
                        zlib.Write(filteredRow);
                    }
                }
                else
                {
                    for (int y = 0; y < height; y++)
                    {
                        ReadOnlySpan<byte> currRow = pixels.Slice(y * rowLength, rowLength);
                        ReadOnlySpan<byte> prevRow = y > 0 ? pixels.Slice((y - 1) * rowLength, rowLength) : ReadOnlySpan<byte>.Empty;
                        PngFilterPrimitives.SelectAndApplyBestFilter(currRow, prevRow, channels, filteredRow, scratch);
                        zlib.Write(filteredRow);
                    }
                }
            }

            ReadOnlySpan<byte> compressedSpan = compressedMs.TryGetBuffer(out ArraySegment<byte> seg)
                ? seg.AsSpan()
                : compressedMs.ToArray();

            WriteChunk(destination, "IDAT"u8, compressedSpan);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rentedRow);
            if (rentedScratch != null) ArrayPool<byte>.Shared.Return(rentedScratch);
        }

        // 4. IEND Chunk (Image End)
        WriteChunk(destination, "IEND"u8, ReadOnlySpan<byte>.Empty);
    }

    private static void WriteChunk(Stream stream, ReadOnlySpan<byte> type, ReadOnlySpan<byte> data)
    {
        Span<byte> lenBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(lenBytes, (uint)data.Length);
        stream.Write(lenBytes);
        stream.Write(type);
        if (!data.IsEmpty)
        {
            stream.Write(data);
        }

        uint crc = PngFilterPrimitives.ComputeChunkCrc32(type, data);
        Span<byte> crcBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBytes, crc);
        stream.Write(crcBytes);
    }
}
