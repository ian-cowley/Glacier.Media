namespace Glacier.Media.Image;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;

/// <summary>
/// Pure C# .NET 10 zero-dependency image decoder supporting PNG (RGB, RGBA, Grayscale, Gray+Alpha,
/// PLTE indexed + tRNS), BMP (24/32-bit), Baseline DCT JPEG, and lossless QOI formats.
/// </summary>
public static class ImageDecoder
{
    /// <summary>
    /// Loads and decodes a PNG, BMP, JPEG, or QOI image file into 24-bit uncompressed RGB pixels [width * height * 3].
    /// </summary>
    public static (byte[] rgbPixels, int width, int height) Load(string filePath)
    {
        byte[] fileBytes = File.ReadAllBytes(filePath);
        return Decode(fileBytes, Path.GetExtension(filePath));
    }

    /// <summary>
    /// Auto-detects format by magic bytes (PNG, BMP, JPEG, QOI) and decodes into 24-bit RGB pixels.
    /// </summary>
    public static (byte[] rgbPixels, int width, int height) Decode(ReadOnlySpan<byte> fileBytes, string? formatHint = null)
    {
        if (fileBytes.Length >= 8 &&
            fileBytes[0] == 0x89 && fileBytes[1] == 0x50 && fileBytes[2] == 0x4E && fileBytes[3] == 0x47)
        {
            return DecodePng(fileBytes);
        }

        if (fileBytes.Length >= 2 && fileBytes[0] == 'B' && fileBytes[1] == 'M')
        {
            return DecodeBmp(fileBytes);
        }

        if (fileBytes.Length >= 2 && fileBytes[0] == 0xFF && fileBytes[1] == 0xD8)
        {
            return JpegDecoder.Decode(fileBytes);
        }

        if (fileBytes.Length >= 14 &&
            fileBytes[0] == 'q' && fileBytes[1] == 'o' && fileBytes[2] == 'i' && fileBytes[3] == 'f')
        {
            return QoiCodec.DecodeRgb(fileBytes);
        }

        throw new NotSupportedException(
            $"Unsupported image format{(string.IsNullOrEmpty(formatHint) ? string.Empty : $" ({formatHint})")}. Supported: PNG, BMP, JPEG, QOI.");
    }

    /// <summary>
    /// Decodes a W3C-standard PNG image (RGB, RGBA, Grayscale, Gray+Alpha, or PLTE indexed) into 24-bit RGB.
    /// </summary>
    public static (byte[] rgbPixels, int width, int height) DecodePng(ReadOnlySpan<byte> pngBytes)
        => DecodePngCore(pngBytes, outputRgba: false);

    /// <summary>
    /// Decodes a W3C-standard PNG image (RGB, RGBA, Grayscale, Gray+Alpha, or PLTE indexed + tRNS) into 32-bit RGBA.
    /// </summary>
    public static (byte[] rgbaPixels, int width, int height) DecodePngRgba(ReadOnlySpan<byte> pngBytes)
        => DecodePngCore(pngBytes, outputRgba: true);

    /// <summary>
    /// Extracts all W3C PNG <c>tEXt</c> metadata key-value pairs from a PNG byte stream.
    /// </summary>
    public static Dictionary<string, string> ReadPngTextMetadata(ReadOnlySpan<byte> pngBytes)
    {
        if (pngBytes.Length < 33 || pngBytes[0] != 0x89 || pngBytes[1] != 0x50 || pngBytes[2] != 0x4E || pngBytes[3] != 0x47)
            throw new InvalidDataException("Invalid PNG signature.");

        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        int offset = 8;
        while (offset + 12 <= pngBytes.Length)
        {
            uint chunkLenU = BinaryPrimitives.ReadUInt32BigEndian(pngBytes.Slice(offset, 4));
            if (chunkLenU > (uint)(pngBytes.Length - offset - 12))
                throw new InvalidDataException($"Truncated or out-of-bounds PNG chunk length: {chunkLenU}.");

            int chunkLen = (int)chunkLenU;
            ReadOnlySpan<byte> type = pngBytes.Slice(offset + 4, 4);
            ReadOnlySpan<byte> data = pngBytes.Slice(offset + 8, chunkLen);

            if (type.SequenceEqual("tEXt"u8))
            {
                int sep = data.IndexOf((byte)0);
                if (sep > 0)
                {
                    string key = Encoding.Latin1.GetString(data.Slice(0, sep));
                    string val = Encoding.Latin1.GetString(data.Slice(sep + 1));
                    result[key] = val;
                }
            }
            else if (type.SequenceEqual("IEND"u8))
            {
                break;
            }

            offset += 12 + chunkLen;
        }

        return result;
    }

    private static (byte[] pixels, int width, int height) DecodePngCore(ReadOnlySpan<byte> pngBytes, bool outputRgba)
    {
        if (pngBytes.Length < 33 || pngBytes[0] != 0x89 || pngBytes[1] != 0x50 || pngBytes[2] != 0x4E || pngBytes[3] != 0x47)
        {
            throw new InvalidDataException("Invalid PNG signature.");
        }

        int width = (int)BinaryPrimitives.ReadUInt32BigEndian(pngBytes.Slice(16, 4));
        int height = (int)BinaryPrimitives.ReadUInt32BigEndian(pngBytes.Slice(20, 4));
        if (width <= 0 || height <= 0 || (long)width * height > 64_000_000L)
        {
            throw new InvalidDataException($"Invalid PNG dimensions: {width}x{height}.");
        }

        byte bitDepth = pngBytes[24];
        byte colorType = pngBytes[25]; // 0=Gray, 2=RGB, 3=Indexed, 4=Gray+Alpha, 6=RGBA
        byte interlace = pngBytes[28];

        if (interlace != 0)
        {
            throw new NotSupportedException($"Interlaced PNG (method {interlace}) is not supported.");
        }

        bool validCombo = colorType switch
        {
            0 => bitDepth == 8,
            2 => bitDepth == 8,
            3 => bitDepth is 1 or 2 or 4 or 8,
            4 => bitDepth == 8,
            6 => bitDepth == 8,
            _ => false
        };
        if (!validCombo)
        {
            throw new NotSupportedException($"Unsupported PNG bitDepth={bitDepth}, colorType={colorType}.");
        }

        int filterBpp = colorType switch
        {
            0 => 1,
            2 => 3,
            3 => 1,
            4 => 2,
            6 => 4,
            _ => 1
        };
        int rowBytes = colorType == 3
            ? checked((width * bitDepth + 7) / 8)
            : checked(width * filterBpp);

        // Parse chunks: PLTE, tRNS, IDAT, IEND
        byte[]? palette = null;
        byte[]? trns = null;

        using var compressedMs = new MemoryStream();
        int offset = 8;
        while (offset + 12 <= pngBytes.Length)
        {
            uint chunkLenU = BinaryPrimitives.ReadUInt32BigEndian(pngBytes.Slice(offset, 4));
            if (chunkLenU > (uint)(pngBytes.Length - offset - 12))
            {
                throw new InvalidDataException($"Truncated or out-of-bounds PNG chunk length: {chunkLenU}.");
            }
            int chunkLen = (int)chunkLenU;
            ReadOnlySpan<byte> chunkType = pngBytes.Slice(offset + 4, 4);
            ReadOnlySpan<byte> chunkData = pngBytes.Slice(offset + 8, chunkLen);

            if (chunkType.SequenceEqual("IDAT"u8))
            {
                compressedMs.Write(chunkData);
            }
            else if (chunkType.SequenceEqual("PLTE"u8))
            {
                palette = chunkData.ToArray();
            }
            else if (chunkType.SequenceEqual("tRNS"u8))
            {
                trns = chunkData.ToArray();
            }
            else if (chunkType.SequenceEqual("IEND"u8))
            {
                break;
            }

            offset += 12 + chunkLen;
        }

        if (colorType == 3 && (palette == null || palette.Length < 3))
        {
            throw new InvalidDataException("Indexed PNG (color type 3) is missing a valid PLTE palette chunk.");
        }

        compressedMs.Position = 0;

        int filteredStride = checked(1 + rowBytes);
        int outChannels = outputRgba ? 4 : 3;
        byte[] outPixels = new byte[checked(width * height * outChannels)];

        byte[] rawRowBuf = ArrayPool<byte>.Shared.Rent(filteredStride);
        byte[] prevRowBuf = ArrayPool<byte>.Shared.Rent(rowBytes);
        byte[] currRowBuf = ArrayPool<byte>.Shared.Rent(rowBytes);

        try
        {
            Span<byte> rawRowWithFilter = rawRowBuf.AsSpan(0, filteredStride);
            Span<byte> prevRow = prevRowBuf.AsSpan(0, rowBytes);
            Span<byte> currRow = currRowBuf.AsSpan(0, rowBytes);
            prevRow.Clear();

            using var zlib = new ZLibStream(compressedMs, CompressionMode.Decompress);

            for (int y = 0; y < height; y++)
            {
                int read = 0;
                while (read < filteredStride)
                {
                    int n = zlib.Read(rawRowWithFilter.Slice(read));
                    if (n == 0)
                        throw new InvalidDataException($"Truncated PNG IDAT stream at scanline {y}.");
                    read += n;
                }

                byte filterType = rawRowWithFilter[0];
                PngFilterPrimitives.UnfilterScanline(
                    filterType,
                    rawRowWithFilter.Slice(1, rowBytes),
                    y > 0 ? prevRow : ReadOnlySpan<byte>.Empty,
                    currRow,
                    filterBpp);

                ConvertScanlineToOutput(
                    currRow,
                    outPixels.AsSpan(y * width * outChannels, width * outChannels),
                    width,
                    colorType,
                    bitDepth,
                    outputRgba,
                    palette,
                    trns);

                currRow.CopyTo(prevRow);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rawRowBuf);
            ArrayPool<byte>.Shared.Return(prevRowBuf);
            ArrayPool<byte>.Shared.Return(currRowBuf);
        }

        return (outPixels, width, height);
    }

    private static void ConvertScanlineToOutput(
        ReadOnlySpan<byte> scanline,
        Span<byte> dstRow,
        int width,
        byte colorType,
        byte bitDepth,
        bool outputRgba,
        byte[]? palette,
        byte[]? trns)
    {
        if (colorType == 2 && !outputRgba)
        {
            scanline.Slice(0, width * 3).CopyTo(dstRow);
            return;
        }
        if (colorType == 6 && outputRgba)
        {
            scanline.Slice(0, width * 4).CopyTo(dstRow);
            return;
        }

        int outStride = outputRgba ? 4 : 3;
        switch (colorType)
        {
            case 2: // RGB -> RGBA
            {
                bool hasTrns = trns != null && trns.Length >= 6;
                byte trR = hasTrns ? trns![1] : (byte)0;
                byte trG = hasTrns ? trns![3] : (byte)0;
                byte trB = hasTrns ? trns![5] : (byte)0;
                for (int x = 0; x < width; x++)
                {
                    byte r = scanline[x * 3];
                    byte g = scanline[x * 3 + 1];
                    byte b = scanline[x * 3 + 2];
                    int o = x * 4;
                    dstRow[o] = r;
                    dstRow[o + 1] = g;
                    dstRow[o + 2] = b;
                    dstRow[o + 3] = (hasTrns && r == trR && g == trG && b == trB) ? (byte)0 : (byte)255;
                }
                break;
            }
            case 6: // RGBA -> RGB
            {
                for (int x = 0; x < width; x++)
                {
                    int s = x * 4;
                    int o = x * 3;
                    dstRow[o] = scanline[s];
                    dstRow[o + 1] = scanline[s + 1];
                    dstRow[o + 2] = scanline[s + 2];
                }
                break;
            }
            case 0: // Grayscale
            {
                bool hasTrns = outputRgba && trns != null && trns.Length >= 2;
                byte trGray = hasTrns ? trns![1] : (byte)0;
                for (int x = 0; x < width; x++)
                {
                    byte g = scanline[x];
                    int o = x * outStride;
                    dstRow[o] = g;
                    dstRow[o + 1] = g;
                    dstRow[o + 2] = g;
                    if (outputRgba) dstRow[o + 3] = (hasTrns && g == trGray) ? (byte)0 : (byte)255;
                }
                break;
            }
            case 4: // Grayscale + Alpha
            {
                for (int x = 0; x < width; x++)
                {
                    byte g = scanline[x * 2];
                    byte a = scanline[x * 2 + 1];
                    int o = x * outStride;
                    dstRow[o] = g;
                    dstRow[o + 1] = g;
                    dstRow[o + 2] = g;
                    if (outputRgba) dstRow[o + 3] = a;
                }
                break;
            }
            case 3: // Indexed PLTE (+ optional tRNS)
            {
                byte[] pal = palette!;
                int palEntries = pal.Length / 3;
                int mask = (1 << bitDepth) - 1;
                int pixelsPerByte = 8 / bitDepth;
                for (int x = 0; x < width; x++)
                {
                    int idx;
                    if (bitDepth == 8)
                    {
                        idx = scanline[x];
                    }
                    else
                    {
                        byte packed = scanline[x / pixelsPerByte];
                        int shift = 8 - bitDepth * ((x % pixelsPerByte) + 1);
                        idx = (packed >> shift) & mask;
                    }

                    if (idx >= palEntries) idx = 0;
                    int o = x * outStride;
                    dstRow[o] = pal[idx * 3];
                    dstRow[o + 1] = pal[idx * 3 + 1];
                    dstRow[o + 2] = pal[idx * 3 + 2];
                    if (outputRgba)
                    {
                        dstRow[o + 3] = (trns != null && idx < trns.Length) ? trns[idx] : (byte)255;
                    }
                }
                break;
            }
        }
    }

    /// <summary>
    /// Decodes an uncompressed standard 24-bit or 32-bit Windows Bitmap (.bmp).
    /// </summary>
    public static (byte[] rgbPixels, int width, int height) DecodeBmp(ReadOnlySpan<byte> bmpBytes)
    {
        if (bmpBytes.Length < 54 || bmpBytes[0] != 'B' || bmpBytes[1] != 'M')
        {
            throw new InvalidDataException("Invalid BMP signature.");
        }

        int pixelOffset = BitConverter.ToInt32(bmpBytes.Slice(10, 4));
        int width = BitConverter.ToInt32(bmpBytes.Slice(18, 4));
        int rawHeight = BitConverter.ToInt32(bmpBytes.Slice(22, 4));
        if (width <= 0 || rawHeight == 0 || rawHeight == int.MinValue)
        {
            throw new InvalidDataException($"Invalid BMP dimensions: {width}x{rawHeight}.");
        }
        int height = Math.Abs(rawHeight);
        if ((long)width * height > 64_000_000L)
        {
            throw new InvalidDataException($"BMP image exceeds maximum pixel count: {width}x{height}.");
        }
        short bpp = BitConverter.ToInt16(bmpBytes.Slice(28, 2));

        if (bpp != 24 && bpp != 32)
        {
            throw new NotSupportedException($"Only 24-bit and 32-bit BMP files supported (found {bpp} bpp).");
        }

        int bytesPerPixel = bpp / 8;
        int rowStride = (width * bytesPerPixel + 3) & ~3; // 4-byte aligned scanlines
        if (pixelOffset < 54 || (long)pixelOffset + (long)height * rowStride > bmpBytes.Length)
        {
            throw new InvalidDataException("BMP pixel buffer extends beyond input bounds.");
        }

        byte[] rgbPixels = new byte[checked(width * height * 3)];

        for (int y = 0; y < height; y++)
        {
            // Positive BMP height is bottom-up; negative height is top-down
            int bmpY = rawHeight > 0 ? height - 1 - y : y;
            int srcRow = pixelOffset + bmpY * rowStride;
            int dstRow = y * width * 3;

            for (int x = 0; x < width; x++)
            {
                int srcIdx = srcRow + x * bytesPerPixel;
                int dstIdx = dstRow + x * 3;

                // BMP stores pixels as BGR / BGRA
                byte b = bmpBytes[srcIdx];
                byte g = bmpBytes[srcIdx + 1];
                byte r = bmpBytes[srcIdx + 2];

                rgbPixels[dstIdx] = r;
                rgbPixels[dstIdx + 1] = g;
                rgbPixels[dstIdx + 2] = b;
            }
        }

        return (rgbPixels, width, height);
    }
}
