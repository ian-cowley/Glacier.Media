namespace Glacier.Media.Video;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;

/// <summary>
/// Pure C# .NET 10 Animated Portable Network Graphics (APNG) Serializer.
/// Supports 24-bit lossless RGB per frame, animation control (acTL), frame control (fcTL),
/// frame data (fdAT) chunks, Slicing-by-8 CRC-32, and optional AVX-512/AVX2 adaptive scanline filtering.
/// </summary>
public static class ApngWriter
{
    /// <summary>
    /// Saves a sequence of 24-bit RGB frames as an Animated PNG (APNG) file.
    /// Defaults <paramref name="adaptiveFiltering"/> to <see langword="false"/> (Filter 0) for strict backwards compatibility;
    /// pass <c>adaptiveFiltering: true</c> for 30-55% smaller lossless files.
    /// </summary>
    public static void SaveApng(
        string filePath,
        IReadOnlyList<byte[]> frames,
        int width,
        int height,
        int fps = 8,
        bool adaptiveFiltering = false)
    {
        if (frames == null || frames.Count == 0)
        {
            throw new ArgumentException("Frames collection must contain at least one frame.", nameof(frames));
        }

        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs);

        // 1. Standard PNG Signature (8 bytes)
        ReadOnlySpan<byte> pngSig = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        bw.Write(pngSig);

        // 2. IHDR Chunk (Image Header)
        Span<byte> ihdrData = stackalloc byte[13];
        BinaryPrimitives.WriteUInt32BigEndian(ihdrData.Slice(0, 4), (uint)width);
        BinaryPrimitives.WriteUInt32BigEndian(ihdrData.Slice(4, 4), (uint)height);
        ihdrData[8] = 8; // Bit depth: 8 bits per channel
        ihdrData[9] = 2; // Color type: 2 (RGB truecolor)
        ihdrData[10] = 0; // Deflate
        ihdrData[11] = 0; // Standard adaptive filtering
        ihdrData[12] = 0; // Non-interlaced
        WriteChunk(bw, "IHDR"u8, ihdrData);

        // 3. acTL Chunk (Animation Control)
        Span<byte> actlData = stackalloc byte[8];
        BinaryPrimitives.WriteUInt32BigEndian(actlData.Slice(0, 4), (uint)frames.Count);
        BinaryPrimitives.WriteUInt32BigEndian(actlData.Slice(4, 4), 0); // 0 = infinite loop
        WriteChunk(bw, "acTL"u8, actlData);

        uint sequenceNumber = 0;
        int rowLength = width * 3;
        int filteredRowLen = 1 + rowLength;

        byte[] rentedRow = ArrayPool<byte>.Shared.Rent(filteredRowLen);
        byte[]? rentedScratch = adaptiveFiltering ? ArrayPool<byte>.Shared.Rent(rowLength * 4) : null;
        try
        {
            Span<byte> filteredRow = rentedRow.AsSpan(0, filteredRowLen);
            Span<byte> scratch = rentedScratch != null ? rentedScratch.AsSpan(0, rowLength * 4) : Span<byte>.Empty;
            Span<byte> fctlData = stackalloc byte[26];

            for (int i = 0; i < frames.Count; i++)
            {
                // 4. fcTL Chunk (Frame Control - 26 bytes)
                BinaryPrimitives.WriteUInt32BigEndian(fctlData.Slice(0, 4), sequenceNumber++);
                BinaryPrimitives.WriteUInt32BigEndian(fctlData.Slice(4, 4), (uint)width);
                BinaryPrimitives.WriteUInt32BigEndian(fctlData.Slice(8, 4), (uint)height);
                BinaryPrimitives.WriteUInt32BigEndian(fctlData.Slice(12, 4), 0); // x_offset = 0
                BinaryPrimitives.WriteUInt32BigEndian(fctlData.Slice(16, 4), 0); // y_offset = 0

                ushort delayNum = 1;
                ushort delayDen = (ushort)Math.Clamp(fps, 1, 1000);
                fctlData[20] = (byte)((delayNum >> 8) & 0xFF);
                fctlData[21] = (byte)(delayNum & 0xFF);
                fctlData[22] = (byte)((delayDen >> 8) & 0xFF);
                fctlData[23] = (byte)(delayDen & 0xFF);

                fctlData[24] = 0; // APNG_DISPOSE_OP_NONE
                fctlData[25] = 0; // APNG_BLEND_OP_SOURCE
                WriteChunk(bw, "fcTL"u8, fctlData);

                using var compressedMs = new MemoryStream();
                using (var zlib = new ZLibStream(compressedMs, CompressionLevel.Optimal, leaveOpen: true))
                {
                    ReadOnlySpan<byte> framePixels = frames[i];
                    if (!adaptiveFiltering)
                    {
                        filteredRow[0] = 0; // Filter type: None
                        for (int y = 0; y < height; y++)
                        {
                            framePixels.Slice(y * rowLength, rowLength).CopyTo(filteredRow.Slice(1));
                            zlib.Write(filteredRow);
                        }
                    }
                    else
                    {
                        for (int y = 0; y < height; y++)
                        {
                            ReadOnlySpan<byte> currRow = framePixels.Slice(y * rowLength, rowLength);
                            ReadOnlySpan<byte> prevRow = y > 0 ? framePixels.Slice((y - 1) * rowLength, rowLength) : ReadOnlySpan<byte>.Empty;
                            PngFilterPrimitives.SelectAndApplyBestFilter(currRow, prevRow, 3, filteredRow, scratch);
                            zlib.Write(filteredRow);
                        }
                    }
                }

                ReadOnlySpan<byte> compressedSpan = compressedMs.TryGetBuffer(out ArraySegment<byte> seg)
                    ? seg.AsSpan()
                    : compressedMs.ToArray();

                if (i == 0)
                {
                    WriteChunk(bw, "IDAT"u8, compressedSpan);
                }
                else
                {
                    WriteFdatChunk(bw, sequenceNumber++, compressedSpan);
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rentedRow);
            if (rentedScratch != null) ArrayPool<byte>.Shared.Return(rentedScratch);
        }

        // 5. IEND Chunk
        WriteChunk(bw, "IEND"u8, ReadOnlySpan<byte>.Empty);
    }

    private static void WriteChunk(BinaryWriter bw, ReadOnlySpan<byte> type, ReadOnlySpan<byte> data)
    {
        Span<byte> lenBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(lenBytes, (uint)data.Length);
        bw.Write(lenBytes);
        bw.Write(type);
        if (!data.IsEmpty) bw.Write(data);

        uint crc = PngFilterPrimitives.ComputeChunkCrc32(type, data);
        Span<byte> crcBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBytes, crc);
        bw.Write(crcBytes);
    }

    private static void WriteFdatChunk(BinaryWriter bw, uint seqNum, ReadOnlySpan<byte> compressedData)
    {
        Span<byte> lenBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(lenBytes, (uint)(4 + compressedData.Length));
        bw.Write(lenBytes);

        bw.Write("fdAT"u8);

        Span<byte> seqBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(seqBytes, seqNum);
        bw.Write(seqBytes);

        bw.Write(compressedData);

        uint crc = PngFilterPrimitives.ComputeFdatCrc32("fdAT"u8, seqBytes, compressedData);
        Span<byte> crcBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBytes, crc);
        bw.Write(crcBytes);
    }
}
