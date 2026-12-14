namespace Glacier.Media.Image;

using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.CompilerServices;

/// <summary>
/// Pure C# .NET 10 Native AOT lossless QOI (Quite OK Image Format) encoder and decoder
/// supporting 24-bit RGB and 32-bit RGBA pixel buffers with zero external dependencies.
/// </summary>
public static class QoiCodec
{
    private const byte OpIndex = 0x00;
    private const byte OpDiff = 0x40;
    private const byte OpLuma = 0x80;
    private const byte OpRun = 0xC0;
    private const byte OpRgb = 0xFE;
    private const byte OpRgba = 0xFF;
    private const byte Mask2 = 0xC0;

    /// <summary>
    /// Encodes packed RGB (channels=3) or RGBA (channels=4) pixels into a lossless QOI byte array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static byte[] Encode(
        ReadOnlySpan<byte> pixels,
        int width,
        int height,
        int channels = 3,
        byte colorSpace = 0)
    {
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), "QOI dimensions must be positive.");
        if (channels != 3 && channels != 4)
            throw new ArgumentOutOfRangeException(nameof(channels), "QOI supports 3 (RGB) or 4 (RGBA) channels.");
        int pixelCount = checked(width * height);
        if (pixels.Length < checked(pixelCount * channels))
            throw new ArgumentException("Pixel buffer smaller than width * height * channels.", nameof(pixels));

        int maxSize = checked(14 + pixelCount * (channels + 1) + 8);
        byte[] output = new byte[maxSize];

        // 14-byte QOI Header
        output[0] = (byte)'q';
        output[1] = (byte)'o';
        output[2] = (byte)'i';
        output[3] = (byte)'f';
        BinaryPrimitives.WriteUInt32BigEndian(output.AsSpan(4, 4), (uint)width);
        BinaryPrimitives.WriteUInt32BigEndian(output.AsSpan(8, 4), (uint)height);
        output[12] = (byte)channels;
        output[13] = colorSpace;

        Span<uint> index = stackalloc uint[64];
        index.Clear();

        byte prevR = 0, prevG = 0, prevB = 0, prevA = 255;
        int run = 0;
        int outPos = 14;
        int lastPixel = pixelCount - 1;

        for (int p = 0; p < pixelCount; p++)
        {
            int src = p * channels;
            byte r = pixels[src];
            byte g = pixels[src + 1];
            byte b = pixels[src + 2];
            byte a = channels == 4 ? pixels[src + 3] : (byte)255;

            if (r == prevR && g == prevG && b == prevB && a == prevA)
            {
                run++;
                if (run == 62 || p == lastPixel)
                {
                    output[outPos++] = (byte)(OpRun | (run - 1));
                    run = 0;
                }
            }
            else
            {
                if (run > 0)
                {
                    output[outPos++] = (byte)(OpRun | (run - 1));
                    run = 0;
                }

                int hash = (r * 3 + g * 5 + b * 7 + a * 11) & 63;
                uint packed = Pack(r, g, b, a);
                if (index[hash] == packed)
                {
                    output[outPos++] = (byte)(OpIndex | hash);
                }
                else
                {
                    index[hash] = packed;
                    if (a == prevA)
                    {
                        sbyte dr = (sbyte)(r - prevR);
                        sbyte dg = (sbyte)(g - prevG);
                        sbyte db = (sbyte)(b - prevB);

                        if (dr >= -2 && dr <= 1 && dg >= -2 && dg <= 1 && db >= -2 && db <= 1)
                        {
                            output[outPos++] = (byte)(OpDiff | ((dr + 2) << 4) | ((dg + 2) << 2) | (db + 2));
                        }
                        else
                        {
                            sbyte drDg = (sbyte)(dr - dg);
                            sbyte dbDg = (sbyte)(db - dg);
                            if (dg >= -32 && dg <= 31 && drDg >= -8 && drDg <= 7 && dbDg >= -8 && dbDg <= 7)
                            {
                                output[outPos++] = (byte)(OpLuma | (dg + 32));
                                output[outPos++] = (byte)(((drDg + 8) << 4) | (dbDg + 8));
                            }
                            else
                            {
                                output[outPos++] = OpRgb;
                                output[outPos++] = r;
                                output[outPos++] = g;
                                output[outPos++] = b;
                            }
                        }
                    }
                    else
                    {
                        output[outPos++] = OpRgba;
                        output[outPos++] = r;
                        output[outPos++] = g;
                        output[outPos++] = b;
                        output[outPos++] = a;
                    }
                }

                prevR = r;
                prevG = g;
                prevB = b;
                prevA = a;
            }
        }

        // 8-byte QOI end marker: 7 zero bytes + 0x01
        output.AsSpan(outPos, 7).Clear();
        output[outPos + 7] = 1;
        outPos += 8;

        Array.Resize(ref output, outPos);
        return output;
    }

    /// <summary>
    /// Decodes a QOI byte stream into its native channel layout (3=RGB or 4=RGBA).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static (byte[] pixels, int width, int height, int channels) Decode(ReadOnlySpan<byte> qoiBytes)
    {
        if (qoiBytes.Length < 22 ||
            qoiBytes[0] != 'q' || qoiBytes[1] != 'o' || qoiBytes[2] != 'i' || qoiBytes[3] != 'f')
        {
            throw new InvalidDataException("Invalid QOI header signature.");
        }

        int width = (int)BinaryPrimitives.ReadUInt32BigEndian(qoiBytes.Slice(4, 4));
        int height = (int)BinaryPrimitives.ReadUInt32BigEndian(qoiBytes.Slice(8, 4));
        int channels = qoiBytes[12];
        if (width <= 0 || height <= 0 || (long)width * height > 64_000_000L)
            throw new InvalidDataException($"Invalid QOI dimensions: {width}x{height}.");
        if (channels != 3 && channels != 4)
            throw new InvalidDataException($"Invalid QOI channel count: {channels}.");

        int pixelCount = checked(width * height);
        byte[] output = new byte[checked(pixelCount * channels)];

        Span<uint> index = stackalloc uint[64];
        index.Clear();

        byte r = 0, g = 0, b = 0, a = 255;
        int run = 0;
        int pos = 14;
        int chunksEnd = qoiBytes.Length - 8;

        for (int p = 0; p < pixelCount; p++)
        {
            if (run > 0)
            {
                run--;
            }
            else if (pos < chunksEnd)
            {
                byte b1 = qoiBytes[pos++];
                if (b1 == OpRgb)
                {
                    if (pos + 3 > qoiBytes.Length) throw new InvalidDataException("Truncated QOI_OP_RGB.");
                    r = qoiBytes[pos++];
                    g = qoiBytes[pos++];
                    b = qoiBytes[pos++];
                }
                else if (b1 == OpRgba)
                {
                    if (pos + 4 > qoiBytes.Length) throw new InvalidDataException("Truncated QOI_OP_RGBA.");
                    r = qoiBytes[pos++];
                    g = qoiBytes[pos++];
                    b = qoiBytes[pos++];
                    a = qoiBytes[pos++];
                }
                else
                {
                    byte tag = (byte)(b1 & Mask2);
                    if (tag == OpIndex)
                    {
                        uint px = index[b1 & 0x3F];
                        r = (byte)(px >> 24);
                        g = (byte)(px >> 16);
                        b = (byte)(px >> 8);
                        a = (byte)px;
                    }
                    else if (tag == OpDiff)
                    {
                        r = (byte)(r + ((b1 >> 4) & 3) - 2);
                        g = (byte)(g + ((b1 >> 2) & 3) - 2);
                        b = (byte)(b + (b1 & 3) - 2);
                    }
                    else if (tag == OpLuma)
                    {
                        if (pos >= qoiBytes.Length) throw new InvalidDataException("Truncated QOI_OP_LUMA.");
                        byte b2 = qoiBytes[pos++];
                        int dg = (b1 & 0x3F) - 32;
                        r = (byte)(r + dg - 8 + ((b2 >> 4) & 0x0F));
                        g = (byte)(g + dg);
                        b = (byte)(b + dg - 8 + (b2 & 0x0F));
                    }
                    else // OpRun
                    {
                        run = b1 & 0x3F;
                    }
                }

                index[(r * 3 + g * 5 + b * 7 + a * 11) & 63] = Pack(r, g, b, a);
            }

            int dst = p * channels;
            output[dst] = r;
            output[dst + 1] = g;
            output[dst + 2] = b;
            if (channels == 4) output[dst + 3] = a;
        }

        return (output, width, height, channels);
    }

    /// <summary>
    /// Decodes a QOI byte stream and guarantees packed 24-bit RGB output (dropping alpha if RGBA).
    /// </summary>
    public static (byte[] rgbPixels, int width, int height) DecodeRgb(ReadOnlySpan<byte> qoiBytes)
    {
        var (pixels, width, height, channels) = Decode(qoiBytes);
        if (channels == 3) return (pixels, width, height);

        int count = width * height;
        byte[] rgb = new byte[count * 3];
        for (int i = 0; i < count; i++)
        {
            rgb[i * 3] = pixels[i * 4];
            rgb[i * 3 + 1] = pixels[i * 4 + 1];
            rgb[i * 3 + 2] = pixels[i * 4 + 2];
        }
        return (rgb, width, height);
    }

    public static void Save(string filePath, ReadOnlySpan<byte> pixels, int width, int height, int channels = 3)
        => File.WriteAllBytes(filePath, Encode(pixels, width, height, channels));

    public static (byte[] pixels, int width, int height, int channels) Load(string filePath)
        => Decode(File.ReadAllBytes(filePath));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Pack(byte r, byte g, byte b, byte a)
        => ((uint)r << 24) | ((uint)g << 16) | ((uint)b << 8) | a;
}
