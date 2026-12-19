namespace Glacier.Media.Video;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Text;

/// <summary>
/// Pure C# .NET 10 streaming YUV4MPEG2 (Y4M) video serializer and parser.
/// Uses AVX-512/AVX2 <see cref="MediaKernels.RgbToYuv420p"/> for zero-alloc BT.709/BT.601 conversion,
/// producing standard raw YUV420p (<c>C420jpeg</c>) streams directly pipeable to FFmpeg, x264, SVT-AV1, or VLC.
/// </summary>
public static class Y4mWriter
{
    /// <summary>
    /// Saves a sequence of 24-bit RGB frames to a YUV4MPEG2 (.y4m) file in planar 4:2:0 format.
    /// </summary>
    public static void SaveY4m(
        string filePath,
        IReadOnlyList<byte[]> frames,
        int width,
        int height,
        int fps = 16,
        ColorMatrix matrix = ColorMatrix.Bt709Full)
    {
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        WriteY4m(fs, frames, width, height, fps, matrix);
    }

    /// <summary>
    /// Streams a sequence of 24-bit RGB frames as YUV4MPEG2 (<c>C420jpeg</c>) directly to any output stream.
    /// </summary>
    public static void WriteY4m(
        Stream destination,
        IReadOnlyList<byte[]> frames,
        int width,
        int height,
        int fps = 16,
        ColorMatrix matrix = ColorMatrix.Bt709Full)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (frames == null || frames.Count == 0)
            throw new ArgumentException("Frames collection must contain at least one frame.", nameof(frames));
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), "Y4M dimensions must be positive.");
        if ((width & 1) != 0 || (height & 1) != 0)
            throw new ArgumentException($"Y4M C420jpeg requires even dimensions (got {width}x{height}).");

        int clampedFps = Math.Clamp(fps, 1, 240);
        string header = $"YUV4MPEG2 W{width} H{height} F{clampedFps}:1 Ip A1:1 C420jpeg\n";
        destination.Write(Encoding.ASCII.GetBytes(header));

        int ySize = checked(width * height);
        int uvSize = checked((width >> 1) * (height >> 1));
        int frameYuvSize = checked(ySize + uvSize * 2);

        byte[] rented = ArrayPool<byte>.Shared.Rent(frameYuvSize);
        ReadOnlySpan<byte> frameTag = "FRAME\n"u8;

        try
        {
            Span<byte> yuvSpan = rented.AsSpan(0, frameYuvSize);
            Span<byte> yPlane = yuvSpan.Slice(0, ySize);
            Span<byte> uPlane = yuvSpan.Slice(ySize, uvSize);
            Span<byte> vPlane = yuvSpan.Slice(ySize + uvSize, uvSize);

            for (int f = 0; f < frames.Count; f++)
            {
                MediaKernels.RgbToYuv420p(frames[f], width, height, yPlane, uPlane, vPlane, matrix);
                destination.Write(frameTag);
                destination.Write(yuvSpan);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }
}

/// <summary>
/// Pure C# .NET 10 streaming YUV4MPEG2 (Y4M) parser for deterministic round-trip verification and ingestion.
/// </summary>
public sealed class Y4mReader : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private bool _disposed;

    public int Width { get; }
    public int Height { get; }
    public int FpsNumerator { get; }
    public int FpsDenominator { get; }
    public string Chroma { get; } = "420jpeg";
    public int FrameDataSize { get; }

    public Y4mReader(Stream stream, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        _stream = stream;
        _leaveOpen = leaveOpen;

        string? headerLine = ReadAsciiLine(_stream);
        if (string.IsNullOrEmpty(headerLine) || !headerLine.StartsWith("YUV4MPEG2 ", StringComparison.Ordinal))
            throw new InvalidDataException("Invalid or missing YUV4MPEG2 header signature.");

        int w = 0, h = 0, fpsN = 25, fpsD = 1;
        string chroma = "420jpeg";

        string[] tokens = headerLine.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 1; i < tokens.Length; i++)
        {
            string tok = tokens[i];
            if (tok.Length < 2) continue;
            switch (tok[0])
            {
                case 'W': w = int.Parse(tok.AsSpan(1)); break;
                case 'H': h = int.Parse(tok.AsSpan(1)); break;
                case 'C': chroma = tok[1..]; break;
                case 'F':
                    int colon = tok.IndexOf(':');
                    if (colon > 1)
                    {
                        fpsN = int.Parse(tok.AsSpan(1, colon - 1));
                        fpsD = int.Parse(tok.AsSpan(colon + 1));
                    }
                    break;
            }
        }

        const int MaxDimension = 16_384;
        const long MaxFramePixels = 64_000_000L;
        if (w <= 0 || h <= 0)
            throw new InvalidDataException($"Invalid Y4M dimensions: {w}x{h}.");
        if (w > MaxDimension || h > MaxDimension || (long)w * h > MaxFramePixels)
            throw new InvalidDataException($"Y4M dimensions {w}x{h} exceed maximum supported limits.");

        Width = w;
        Height = h;
        FpsNumerator = fpsN;
        FpsDenominator = fpsD;
        Chroma = chroma;

        FrameDataSize = chroma.StartsWith("420", StringComparison.Ordinal)
            ? checked(w * h + 2 * ((w >> 1) * (h >> 1)))
            : chroma.StartsWith("444", StringComparison.Ordinal)
                ? checked(w * h * 3)
                : throw new NotSupportedException($"Unsupported Y4M chroma format: {chroma}");
    }

    /// <summary>
    /// Reads the next raw planar YUV frame into <paramref name="destination"/>. Returns false at EOF.
    /// </summary>
    public bool ReadNextFrame(Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (destination.Length < FrameDataSize)
            throw new ArgumentException($"Destination span ({destination.Length}) smaller than FrameDataSize ({FrameDataSize}).", nameof(destination));

        string? marker = ReadAsciiLine(_stream);
        if (marker == null) return false;
        if (!marker.StartsWith("FRAME", StringComparison.Ordinal))
            throw new InvalidDataException($"Expected Y4M FRAME marker, found '{marker}'.");

        int totalRead = 0;
        while (totalRead < FrameDataSize)
        {
            int n = _stream.Read(destination.Slice(totalRead, FrameDataSize - totalRead));
            if (n == 0) throw new EndOfStreamException("Unexpected EOF while reading Y4M frame payload.");
            totalRead += n;
        }
        return true;
    }

    /// <summary>
    /// Reads all remaining frames from the Y4M stream and converts them back to 24-bit RGB.
    /// </summary>
    public List<byte[]> ReadAllFramesAsRgb(ColorMatrix matrix = ColorMatrix.Bt709Full)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!Chroma.StartsWith("420", StringComparison.Ordinal))
            throw new NotSupportedException($"ReadAllFramesAsRgb currently supports 4:2:0 Y4M streams (got {Chroma}).");

        int ySize = Width * Height;
        int uvSize = (Width >> 1) * (Height >> 1);
        byte[] yuv = ArrayPool<byte>.Shared.Rent(FrameDataSize);
        var frames = new List<byte[]>();

        try
        {
            Span<byte> yuvSpan = yuv.AsSpan(0, FrameDataSize);
            while (ReadNextFrame(yuvSpan))
            {
                byte[] rgb = new byte[checked(Width * Height * 3)];
                MediaKernels.Yuv420pToRgb(
                    yuvSpan.Slice(0, ySize),
                    yuvSpan.Slice(ySize, uvSize),
                    yuvSpan.Slice(ySize + uvSize, uvSize),
                    Width,
                    Height,
                    rgb,
                    matrix);
                frames.Add(rgb);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(yuv);
        }

        return frames;
    }

    private static string? ReadAsciiLine(Stream stream)
    {
        Span<byte> buf = stackalloc byte[256];
        int len = 0;
        while (true)
        {
            int b = stream.ReadByte();
            if (b == -1) return len == 0 ? null : Encoding.ASCII.GetString(buf.Slice(0, len));
            if (b == '\n') return Encoding.ASCII.GetString(buf.Slice(0, len));
            if (b != '\r' && len < buf.Length) buf[len++] = (byte)b;
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (!_leaveOpen) _stream.Dispose();
        }
    }
}
