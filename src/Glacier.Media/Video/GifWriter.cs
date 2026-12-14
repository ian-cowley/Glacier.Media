namespace Glacier.Media.Video;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Media.Image;

/// <summary>Palette quantization strategy for <see cref="GifWriter"/>.</summary>
public enum GifQuantizerMode
{
    /// <summary>Xiaolin Wu optimal 3D variance quantizer with Oklab perceptual nearest-color LUT.</summary>
    WuOklab = 0,

    /// <summary>Legacy adaptive Median-Cut quantizer with weighted RGB LUT.</summary>
    MedianCut = 1
}

/// <summary>Dithering strategy for <see cref="GifWriter"/>.</summary>
public enum GifDitherMode
{
    /// <summary>Floyd-Steinberg error diffusion dithering.</summary>
    FloydSteinberg = 0,

    /// <summary>4x4 Bayer ordered dithering (eliminates temporal dither boil in animations).</summary>
    OrderedBayer4x4 = 1,

    /// <summary>No dithering (direct nearest palette color lookup).</summary>
    None = 2
}

/// <summary>Configuration options for animated GIF89a encoding.</summary>
public sealed record GifEncodingOptions
{
    public GifQuantizerMode Quantizer { get; init; } = GifQuantizerMode.WuOklab;
    public GifDitherMode Dither { get; init; } = GifDitherMode.FloydSteinberg;
    public bool EnableTemporalDelta { get; init; } = false;
    public int TemporalDeltaThreshold { get; init; } = 10;

    /// <summary>Default full-frame high-fidelity options (Wu+Oklab + Floyd-Steinberg, full frame rects).</summary>
    public static GifEncodingOptions Default { get; } = new();

    /// <summary>Compact animated GIF options (Wu+Oklab + 4x4 Bayer ordered dither + temporal dirty-rect transparency).</summary>
    public static GifEncodingOptions HighCompression { get; } = new()
    {
        Quantizer = GifQuantizerMode.WuOklab,
        Dither = GifDitherMode.OrderedBayer4x4,
        EnableTemporalDelta = true,
        TemporalDeltaThreshold = 12
    };
}

/// <summary>
/// Pure C# .NET 10 Animated GIF89a Serializer.
/// Features Netscape 2.0 looping, Xiaolin Wu optimal 3D-moment variance quantization with
/// Oklab perceptual SIMD 15-bit LUT, temporal dirty-rectangle delta framing with transparent index 255,
/// 4x4 Bayer ordered &amp; Floyd-Steinberg dithering, and pooled open-addressing LZW compression.
/// </summary>
public static unsafe class GifWriter
{
    private const int LzwTableSize = 5003;
    private const int WuSide = 33; // indices 1..32, index 0 zero-padded
    private const int WuCubeSize = WuSide * WuSide * WuSide;
    private const byte TransparentIndex = 255;

    private static readonly float[] SrgbToLinearLut = BuildSrgbToLinearLut();

    private static readonly IComparer<(byte r, byte g, byte b)> SortByR =
        Comparer<(byte r, byte g, byte b)>.Create((a, b) => a.r.CompareTo(b.r));
    private static readonly IComparer<(byte r, byte g, byte b)> SortByG =
        Comparer<(byte r, byte g, byte b)>.Create((a, b) => a.g.CompareTo(b.g));
    private static readonly IComparer<(byte r, byte g, byte b)> SortByB =
        Comparer<(byte r, byte g, byte b)>.Create((a, b) => a.b.CompareTo(b.b));

    /// <summary>
    /// Saves a sequence of 24-bit RGB frames as an Animated GIF89a file using default Wu+Oklab options.
    /// </summary>
    public static void SaveGif(string filePath, IReadOnlyList<byte[]> frames, int width, int height, int fps = 8)
        => SaveGif(filePath, frames, width, height, fps, GifEncodingOptions.Default);

    /// <summary>
    /// Saves a sequence of 24-bit RGB frames as an Animated GIF89a file with explicit encoding options.
    /// </summary>
    public static void SaveGif(
        string filePath,
        IReadOnlyList<byte[]> frames,
        int width,
        int height,
        int fps,
        GifEncodingOptions options)
    {
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        WriteGif(fs, frames, width, height, fps, options);
    }

    /// <summary>
    /// Encodes a sequence of 24-bit RGB frames into an in-memory Animated GIF89a byte array.
    /// </summary>
    public static byte[] EncodeGif(
        IReadOnlyList<byte[]> frames,
        int width,
        int height,
        int fps = 8,
        GifEncodingOptions? options = null)
    {
        using var ms = new MemoryStream();
        WriteGif(ms, frames, width, height, fps, options ?? GifEncodingOptions.Default);
        return ms.ToArray();
    }

    /// <summary>
    /// Writes a sequence of 24-bit RGB frames as an Animated GIF89a stream.
    /// </summary>
    public static void WriteGif(
        Stream destination,
        IReadOnlyList<byte[]> frames,
        int width,
        int height,
        int fps,
        GifEncodingOptions options)
    {
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentNullException.ThrowIfNull(options);
        if (frames == null || frames.Count == 0)
        {
            throw new ArgumentException("Frames collection must contain at least one frame.", nameof(frames));
        }

        using var bw = new BinaryWriter(destination, System.Text.Encoding.ASCII, leaveOpen: true);

        // 1. GIF89a Header
        bw.Write("GIF89a"u8);

        // 2. Logical Screen Descriptor (10 bytes)
        bw.Write((ushort)width);
        bw.Write((ushort)height);
        bw.Write((byte)0xF7); // GCT Flag=1, ColorRes=7, Sort=0, GCTSize=7 (256 colors)
        bw.Write((byte)0);    // Background Color Index
        bw.Write((byte)0);    // Pixel Aspect Ratio

        // 3. Global 256-Color Palette (reserve index 255 if temporal delta transparency is enabled)
        int maxOpaqueColors = options.EnableTemporalDelta && frames.Count > 1 ? 255 : 256;
        byte[] globalPalette = options.Quantizer == GifQuantizerMode.WuOklab
            ? GenerateWuPalette(frames, maxOpaqueColors)
            : GenerateMedianCutPalette(frames, maxOpaqueColors);
        bw.Write(globalPalette);

        // 4. Netscape 2.0 Looping Application Extension (Infinite Loop)
        bw.Write((byte)0x21);
        bw.Write((byte)0xFF);
        bw.Write((byte)0x0B);
        bw.Write("NETSCAPE2.0"u8);
        bw.Write((byte)0x03);
        bw.Write((byte)0x01);
        bw.Write((ushort)0);
        bw.Write((byte)0x00);

        ushort delayTime = (ushort)Math.Max(1, (int)MathF.Round(100.0f / Math.Clamp(fps, 1, 100)));

        // 5. Build 15-bit SIMD nearest-color lookup table (Oklab perceptual or weighted RGB)
        byte[] colorLookup = options.Quantizer == GifQuantizerMode.WuOklab
            ? BuildOklabColorLookup(globalPalette, maxOpaqueColors)
            : BuildRgbColorLookup(globalPalette, maxOpaqueColors);

        // 6. Quantize frames in parallel
        byte[][] indexedFrames = new byte[frames.Count][];
        Parallel.For(0, frames.Count, f =>
        {
            indexedFrames[f] = options.Dither switch
            {
                GifDitherMode.OrderedBayer4x4 => QuantizeFrameBayer(frames[f], width, height, colorLookup),
                GifDitherMode.None => QuantizeFrameNearest(frames[f], width, height, colorLookup),
                _ => QuantizeFrameFloydSteinberg(frames[f], globalPalette, width, height, colorLookup)
            };
        });

        // 7. Serialize Each Frame (full frame or temporal dirty-rectangle delta)
        if (!options.EnableTemporalDelta || frames.Count == 1)
        {
            for (int f = 0; f < frames.Count; f++)
            {
                WriteGce(bw, delayTime, hasTransparency: false, transparentIndex: 0);
                WriteImageDescriptor(bw, 0, 0, width, height);
                WriteLzwData(bw, indexedFrames[f], 8);
            }
        }
        else
        {
            int pixelCount = checked(width * height);
            byte[] canvasIdx = ArrayPool<byte>.Shared.Rent(pixelCount);
            byte[] canvasOrigRgb = ArrayPool<byte>.Shared.Rent(pixelCount * 3);
            byte[] deltaIndices = ArrayPool<byte>.Shared.Rent(pixelCount);
            int deltaThreshold = Math.Max(0, options.TemporalDeltaThreshold);

            try
            {
                // Frame 0: full opaque base frame
                byte[] f0Idx = indexedFrames[0];
                Array.Copy(f0Idx, 0, canvasIdx, 0, pixelCount);
                Array.Copy(frames[0], 0, canvasOrigRgb, 0, pixelCount * 3);

                WriteGce(bw, delayTime, hasTransparency: false, transparentIndex: 0);
                WriteImageDescriptor(bw, 0, 0, width, height);
                WriteLzwData(bw, f0Idx, 8);

                // Frames 1..N: compute dirty bounding box & mask unchanged pixels to TransparentIndex (255)
                for (int f = 1; f < frames.Count; f++)
                {
                    byte[] currIdx = indexedFrames[f];
                    byte[] currRgb = frames[f];
                    int minX = width, minY = height, maxX = -1, maxY = -1;

                    for (int y = 0; y < height; y++)
                    {
                        int rowP = y * width;
                        for (int x = 0; x < width; x++)
                        {
                            int p = rowP + x;
                            byte idx = currIdx[p];
                            int o = p * 3;
                            int diff = Math.Abs(currRgb[o] - canvasOrigRgb[o]) +
                                       Math.Abs(currRgb[o + 1] - canvasOrigRgb[o + 1]) +
                                       Math.Abs(currRgb[o + 2] - canvasOrigRgb[o + 2]);
                            if (idx == canvasIdx[p] || diff <= deltaThreshold)
                            {
                                deltaIndices[p] = TransparentIndex;
                            }
                            else
                            {
                                deltaIndices[p] = idx;
                                canvasIdx[p] = idx;
                                canvasOrigRgb[o] = currRgb[o];
                                canvasOrigRgb[o + 1] = currRgb[o + 1];
                                canvasOrigRgb[o + 2] = currRgb[o + 2];

                                if (x < minX) minX = x;
                                if (x > maxX) maxX = x;
                                if (y < minY) minY = y;
                                if (y > maxY) maxY = y;
                            }
                        }
                    }

                    if (maxX < minX)
                    {
                        // Identical frame: emit minimal 1x1 transparent sub-frame
                        WriteGce(bw, delayTime, hasTransparency: true, transparentIndex: TransparentIndex);
                        WriteImageDescriptor(bw, 0, 0, 1, 1);
                        ReadOnlySpan<byte> singleTransparent = [TransparentIndex];
                        WriteLzwData(bw, singleTransparent, 8);
                    }
                    else
                    {
                        int cropW = maxX - minX + 1;
                        int cropH = maxY - minY + 1;
                        byte[] cropped = ArrayPool<byte>.Shared.Rent(cropW * cropH);
                        try
                        {
                            for (int cy = 0; cy < cropH; cy++)
                            {
                                Array.Copy(deltaIndices, (minY + cy) * width + minX, cropped, cy * cropW, cropW);
                            }
                            WriteGce(bw, delayTime, hasTransparency: true, transparentIndex: TransparentIndex);
                            WriteImageDescriptor(bw, minX, minY, cropW, cropH);
                            WriteLzwData(bw, cropped.AsSpan(0, cropW * cropH), 8);
                        }
                        finally
                        {
                            ArrayPool<byte>.Shared.Return(cropped);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(canvasIdx);
                ArrayPool<byte>.Shared.Return(canvasOrigRgb);
                ArrayPool<byte>.Shared.Return(deltaIndices);
            }
        }

        // 8. GIF Trailer
        bw.Write((byte)0x3B);
    }

    private static void WriteGce(BinaryWriter bw, ushort delayTime, bool hasTransparency, byte transparentIndex)
    {
        bw.Write((byte)0x21); // Extension Introducer
        bw.Write((byte)0xF9); // Graphic Control Label
        bw.Write((byte)0x04); // Block Size
        bw.Write(hasTransparency ? (byte)0x05 : (byte)0x04); // Disposal 1 (do not dispose) | transparent flag
        bw.Write(delayTime);
        bw.Write(transparentIndex);
        bw.Write((byte)0x00); // Block Terminator
    }

    private static void WriteImageDescriptor(BinaryWriter bw, int left, int top, int width, int height)
    {
        bw.Write((byte)0x2C);
        bw.Write((ushort)left);
        bw.Write((ushort)top);
        bw.Write((ushort)width);
        bw.Write((ushort)height);
        bw.Write((byte)0x00); // No local color table
    }

    // =========================================================================
    // Xiaolin Wu Optimal 3D-Moment Variance Quantizer (Graphics Gems II)
    // =========================================================================

    private struct WuBox
    {
        public int R0, R1, G0, G1, B0, B1;
        public int Vol;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int WuIdx(int r, int g, int b) => (r * WuSide + g) * WuSide + b;

    private static byte[] GenerateWuPalette(IReadOnlyList<byte[]> frames, int maxColors)
    {
        long[] wt = ArrayPool<long>.Shared.Rent(WuCubeSize);
        long[] mr = ArrayPool<long>.Shared.Rent(WuCubeSize);
        long[] mg = ArrayPool<long>.Shared.Rent(WuCubeSize);
        long[] mb = ArrayPool<long>.Shared.Rent(WuCubeSize);
        double[] m2 = ArrayPool<double>.Shared.Rent(WuCubeSize);

        try
        {
            Array.Clear(wt, 0, WuCubeSize);
            Array.Clear(mr, 0, WuCubeSize);
            Array.Clear(mg, 0, WuCubeSize);
            Array.Clear(mb, 0, WuCubeSize);
            Array.Clear(m2, 0, WuCubeSize);

            // 1. Accumulate 3D color histogram across ALL frames (fast O(N) pass)
            foreach (var frame in frames)
            {
                int pixels = frame.Length / 3;
                for (int i = 0; i < pixels; i++)
                {
                    int r = frame[i * 3];
                    int g = frame[i * 3 + 1];
                    int b = frame[i * 3 + 2];
                    int idx = WuIdx((r >> 3) + 1, (g >> 3) + 1, (b >> 3) + 1);
                    wt[idx]++;
                    mr[idx] += r;
                    mg[idx] += g;
                    mb[idx] += b;
                    m2[idx] += r * r + g * g + b * b;
                }
            }

            // 2. Build 3D prefix-sum moment tables in O(32^3)
            Span<long> areaWt = stackalloc long[WuSide];
            Span<long> areaR = stackalloc long[WuSide];
            Span<long> areaG = stackalloc long[WuSide];
            Span<long> areaB = stackalloc long[WuSide];
            Span<double> area2 = stackalloc double[WuSide];

            for (int r = 1; r <= 32; r++)
            {
                areaWt.Clear(); areaR.Clear(); areaG.Clear(); areaB.Clear(); area2.Clear();
                for (int g = 1; g <= 32; g++)
                {
                    long lineWt = 0, lineR = 0, lineG = 0, lineB = 0;
                    double line2 = 0.0;
                    for (int b = 1; b <= 32; b++)
                    {
                        int idx = WuIdx(r, g, b);
                        lineWt += wt[idx];
                        lineR += mr[idx];
                        lineG += mg[idx];
                        lineB += mb[idx];
                        line2 += m2[idx];

                        areaWt[b] += lineWt;
                        areaR[b] += lineR;
                        areaG[b] += lineG;
                        areaB[b] += lineB;
                        area2[b] += line2;

                        int prev = WuIdx(r - 1, g, b);
                        wt[idx] = wt[prev] + areaWt[b];
                        mr[idx] = mr[prev] + areaR[b];
                        mg[idx] = mg[prev] + areaG[b];
                        mb[idx] = mb[prev] + areaB[b];
                        m2[idx] = m2[prev] + area2[b];
                    }
                }
            }

            // 3. Greedy variance-minimizing recursive box cutting
            var cubes = new WuBox[maxColors];
            var vv = new double[maxColors];
            cubes[0] = new WuBox { R0 = 0, R1 = 32, G0 = 0, G1 = 32, B0 = 0, B1 = 32 };
            int next = 0;
            int actualColors = maxColors;

            for (int i = 1; i < maxColors; i++)
            {
                if (WuCut(ref cubes[next], ref cubes[i], wt, mr, mg, mb))
                {
                    vv[next] = cubes[next].Vol > 1 ? WuVariance(cubes[next], wt, mr, mg, mb, m2) : 0.0;
                    vv[i] = cubes[i].Vol > 1 ? WuVariance(cubes[i], wt, mr, mg, mb, m2) : 0.0;
                }
                else
                {
                    vv[next] = 0.0;
                    i--;
                }

                next = 0;
                double temp = vv[0];
                for (int k = 1; k <= i; k++)
                {
                    if (vv[k] > temp)
                    {
                        temp = vv[k];
                        next = k;
                    }
                }
                if (temp <= 0.0)
                {
                    actualColors = i + 1;
                    break;
                }
            }

            // 4. Emit centroid colors into 256-entry RGB palette
            byte[] palette = new byte[256 * 3];
            int filled = 0;
            for (int k = 0; k < actualColors; k++)
            {
                long w = WuVol(cubes[k], wt);
                if (w > 0)
                {
                    palette[filled * 3 + 0] = (byte)Math.Clamp((int)(WuVol(cubes[k], mr) / w), 0, 255);
                    palette[filled * 3 + 1] = (byte)Math.Clamp((int)(WuVol(cubes[k], mg) / w), 0, 255);
                    palette[filled * 3 + 2] = (byte)Math.Clamp((int)(WuVol(cubes[k], mb) / w), 0, 255);
                    filled++;
                }
            }

            if (filled == 0) filled = 1;
            for (int k = filled; k < 256; k++)
            {
                byte shade = (byte)((k - filled) * 255 / Math.Max(1, 256 - filled));
                palette[k * 3 + 0] = shade;
                palette[k * 3 + 1] = shade;
                palette[k * 3 + 2] = shade;
            }
            return palette;
        }
        finally
        {
            ArrayPool<long>.Shared.Return(wt);
            ArrayPool<long>.Shared.Return(mr);
            ArrayPool<long>.Shared.Return(mg);
            ArrayPool<long>.Shared.Return(mb);
            ArrayPool<double>.Shared.Return(m2);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long WuVol(in WuBox c, long[] m) =>
        m[WuIdx(c.R1, c.G1, c.B1)] - m[WuIdx(c.R1, c.G1, c.B0)] -
        m[WuIdx(c.R1, c.G0, c.B1)] + m[WuIdx(c.R1, c.G0, c.B0)] -
        m[WuIdx(c.R0, c.G1, c.B1)] + m[WuIdx(c.R0, c.G1, c.B0)] +
        m[WuIdx(c.R0, c.G0, c.B1)] - m[WuIdx(c.R0, c.G0, c.B0)];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double WuVolD(in WuBox c, double[] m) =>
        m[WuIdx(c.R1, c.G1, c.B1)] - m[WuIdx(c.R1, c.G1, c.B0)] -
        m[WuIdx(c.R1, c.G0, c.B1)] + m[WuIdx(c.R1, c.G0, c.B0)] -
        m[WuIdx(c.R0, c.G1, c.B1)] + m[WuIdx(c.R0, c.G1, c.B0)] +
        m[WuIdx(c.R0, c.G0, c.B1)] - m[WuIdx(c.R0, c.G0, c.B0)];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long WuTop(in WuBox c, int dir, int pos, long[] m) => dir switch
    {
        0 => m[WuIdx(pos, c.G1, c.B1)] - m[WuIdx(pos, c.G1, c.B0)] - m[WuIdx(pos, c.G0, c.B1)] + m[WuIdx(pos, c.G0, c.B0)],
        1 => m[WuIdx(c.R1, pos, c.B1)] - m[WuIdx(c.R1, pos, c.B0)] - m[WuIdx(c.R0, pos, c.B1)] + m[WuIdx(c.R0, pos, c.B0)],
        _ => m[WuIdx(c.R1, c.G1, pos)] - m[WuIdx(c.R1, c.G0, pos)] - m[WuIdx(c.R0, c.G1, pos)] + m[WuIdx(c.R0, c.G0, pos)]
    };

    private static double WuVariance(in WuBox c, long[] wt, long[] mr, long[] mg, long[] mb, double[] m2)
    {
        long w = WuVol(c, wt);
        if (w <= 0) return 0.0;
        double dr = WuVol(c, mr);
        double dg = WuVol(c, mg);
        double db = WuVol(c, mb);
        double xx = WuVolD(c, m2);
        return xx - (dr * dr + dg * dg + db * db) / w;
    }

    private static double WuMaximize(
        in WuBox c, int dir, int first, int last,
        out int cut, long wholeR, long wholeG, long wholeB, long wholeW,
        long[] wt, long[] mr, long[] mg, long[] mb)
    {
        int start = dir == 0 ? c.R0 : (dir == 1 ? c.G0 : c.B0);
        long baseW = WuTop(c, dir, start, wt);
        long baseR = WuTop(c, dir, start, mr);
        long baseG = WuTop(c, dir, start, mg);
        long baseB = WuTop(c, dir, start, mb);

        double max = 0.0;
        cut = -1;

        for (int i = first; i < last; i++)
        {
            long halfW = WuTop(c, dir, i, wt) - baseW;
            if (halfW <= 0) continue;
            long remW = wholeW - halfW;
            if (remW <= 0) continue;

            double halfR = WuTop(c, dir, i, mr) - baseR;
            double halfG = WuTop(c, dir, i, mg) - baseG;
            double halfB = WuTop(c, dir, i, mb) - baseB;
            double score = (halfR * halfR + halfG * halfG + halfB * halfB) / halfW;

            double remR = wholeR - halfR;
            double remG = wholeG - halfG;
            double remB = wholeB - halfB;
            score += (remR * remR + remG * remG + remB * remB) / remW;

            if (score > max)
            {
                max = score;
                cut = i;
            }
        }
        return max;
    }

    private static bool WuCut(ref WuBox set1, ref WuBox set2, long[] wt, long[] mr, long[] mg, long[] mb)
    {
        long wholeR = WuVol(set1, mr);
        long wholeG = WuVol(set1, mg);
        long wholeB = WuVol(set1, mb);
        long wholeW = WuVol(set1, wt);

        double maxR = WuMaximize(set1, 0, set1.R0 + 1, set1.R1, out int cutR, wholeR, wholeG, wholeB, wholeW, wt, mr, mg, mb);
        double maxG = WuMaximize(set1, 1, set1.G0 + 1, set1.G1, out int cutG, wholeR, wholeG, wholeB, wholeW, wt, mr, mg, mb);
        double maxB = WuMaximize(set1, 2, set1.B0 + 1, set1.B1, out int cutB, wholeR, wholeG, wholeB, wholeW, wt, mr, mg, mb);

        int dir;
        if (maxR >= maxG && maxR >= maxB)
        {
            dir = 0;
            if (cutR < 0) return false;
        }
        else if (maxG >= maxR && maxG >= maxB)
        {
            dir = 1;
            if (cutG < 0) return false;
        }
        else
        {
            dir = 2;
            if (cutB < 0) return false;
        }

        set2.R1 = set1.R1;
        set2.G1 = set1.G1;
        set2.B1 = set1.B1;

        if (dir == 0)
        {
            set2.R0 = set1.R1 = cutR;
            set2.G0 = set1.G0;
            set2.B0 = set1.B0;
        }
        else if (dir == 1)
        {
            set2.G0 = set1.G1 = cutG;
            set2.R0 = set1.R0;
            set2.B0 = set1.B0;
        }
        else
        {
            set2.B0 = set1.B1 = cutB;
            set2.R0 = set1.R0;
            set2.G0 = set1.G0;
        }

        set1.Vol = (set1.R1 - set1.R0) * (set1.G1 - set1.G0) * (set1.B1 - set1.B0);
        set2.Vol = (set2.R1 - set2.R0) * (set2.G1 - set2.G0) * (set2.B1 - set2.B0);
        return true;
    }

    // =========================================================================
    // Oklab Perceptual & Weighted-RGB 15-bit SIMD Color Lookup Tables
    // =========================================================================

    private static float[] BuildSrgbToLinearLut()
    {
        var lut = new float[256];
        for (int i = 0; i < 256; i++)
        {
            float c = i / 255.0f;
            lut[i] = c <= 0.04045f ? c / 12.92f : MathF.Pow((c + 0.055f) / 1.055f, 2.4f);
        }
        return lut;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RgbToOklab(int r8, int g8, int b8, out float L, out float a, out float b)
    {
        float r = SrgbToLinearLut[r8];
        float g = SrgbToLinearLut[g8];
        float bl = SrgbToLinearLut[b8];

        float l = MathF.Cbrt(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * bl);
        float m = MathF.Cbrt(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * bl);
        float s = MathF.Cbrt(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * bl);

        L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
        a = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
        b = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
    }

    private static byte[] BuildOklabColorLookup(byte[] palette, int activeColors)
    {
        float[] palL = new float[256];
        float[] palA = new float[256];
        float[] palB = new float[256];

        for (int c = 0; c < activeColors; c++)
        {
            RgbToOklab(palette[c * 3], palette[c * 3 + 1], palette[c * 3 + 2], out palL[c], out palA[c], out palB[c]);
        }
        for (int c = activeColors; c < 256; c++)
        {
            palL[c] = 1e6f; palA[c] = 1e6f; palB[c] = 1e6f;
        }

        var colorLookup = new byte[32768];
        Parallel.For(0, 32768, idx =>
        {
            int r = ((idx >> 10) & 0x1F) * 255 / 31;
            int g = ((idx >> 5) & 0x1F) * 255 / 31;
            int b = (idx & 0x1F) * 255 / 31;
            RgbToOklab(r, g, b, out float qL, out float qA, out float qB);

            int bestIdx = 0;
            float bestDist = float.MaxValue;

            if (Vector512.IsHardwareAccelerated)
            {
                var vL = Vector512.Create(qL);
                var vA = Vector512.Create(qA);
                var vB = Vector512.Create(qB);
                for (int c = 0; c < 256; c += 16)
                {
                    var dL = vL - Vector512.LoadUnsafe(ref palL[c]);
                    var dA = vA - Vector512.LoadUnsafe(ref palA[c]);
                    var dB = vB - Vector512.LoadUnsafe(ref palB[c]);
                    var dist = dL * dL + dA * dA + dB * dB;
                    if (Vector512.LessThanAny(dist, Vector512.Create(bestDist)))
                    {
                        for (int i = 0; i < 16; i++)
                        {
                            float d = dist.GetElement(i);
                            if (d < bestDist) { bestDist = d; bestIdx = c + i; }
                        }
                    }
                }
            }
            else if (Vector256.IsHardwareAccelerated)
            {
                var vL = Vector256.Create(qL);
                var vA = Vector256.Create(qA);
                var vB = Vector256.Create(qB);
                for (int c = 0; c < 256; c += 8)
                {
                    var dL = vL - Vector256.LoadUnsafe(ref palL[c]);
                    var dA = vA - Vector256.LoadUnsafe(ref palA[c]);
                    var dB = vB - Vector256.LoadUnsafe(ref palB[c]);
                    var dist = dL * dL + dA * dA + dB * dB;
                    if (Vector256.LessThanAny(dist, Vector256.Create(bestDist)))
                    {
                        for (int i = 0; i < 8; i++)
                        {
                            float d = dist.GetElement(i);
                            if (d < bestDist) { bestDist = d; bestIdx = c + i; }
                        }
                    }
                }
            }
            else
            {
                for (int c = 0; c < activeColors; c++)
                {
                    float dL = qL - palL[c], dA = qA - palA[c], dB = qB - palB[c];
                    float d = dL * dL + dA * dA + dB * dB;
                    if (d < bestDist) { bestDist = d; bestIdx = c; }
                }
            }

            colorLookup[idx] = (byte)bestIdx;
        });

        return colorLookup;
    }

    private static byte[] BuildRgbColorLookup(byte[] palette, int activeColors)
    {
        int[] palR = new int[256];
        int[] palG = new int[256];
        int[] palB = new int[256];
        for (int c = 0; c < activeColors; c++)
        {
            palR[c] = palette[c * 3 + 0];
            palG[c] = palette[c * 3 + 1];
            palB[c] = palette[c * 3 + 2];
        }
        for (int c = activeColors; c < 256; c++)
        {
            palR[c] = 10000; palG[c] = 10000; palB[c] = 10000;
        }

        var colorLookup = new byte[32768];
        Parallel.For(0, 32768, idx =>
        {
            int r = ((idx >> 10) & 0x1F) * 255 / 31;
            int g = ((idx >> 5) & 0x1F) * 255 / 31;
            int b = (idx & 0x1F) * 255 / 31;

            int bestIdx = 0;
            int bestDist = int.MaxValue;

            if (Vector256.IsHardwareAccelerated)
            {
                var vr = Vector256.Create(r); var vg = Vector256.Create(g); var vb = Vector256.Create(b);
                var wR = Vector256.Create(3); var wG = Vector256.Create(4); var wB = Vector256.Create(2);
                for (int c = 0; c < 256; c += 8)
                {
                    var dr = vr - Vector256.LoadUnsafe(ref palR[c]);
                    var dg = vg - Vector256.LoadUnsafe(ref palG[c]);
                    var db = vb - Vector256.LoadUnsafe(ref palB[c]);
                    var dist = dr * dr * wR + dg * dg * wG + db * db * wB;
                    if (Vector256.LessThanAny(dist, Vector256.Create(bestDist)))
                    {
                        for (int i = 0; i < 8; i++)
                        {
                            int d = dist.GetElement(i);
                            if (d < bestDist)
                            {
                                bestDist = d;
                                bestIdx = c + i;
                                if (d == 0) goto Found;
                            }
                        }
                    }
                }
            }
            else
            {
                for (int c = 0; c < activeColors; c++)
                {
                    int dr = r - palR[c], dg = g - palG[c], db = b - palB[c];
                    int dist = dr * dr * 3 + dg * dg * 4 + db * db * 2;
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        bestIdx = c;
                        if (dist == 0) break;
                    }
                }
            }
        Found:
            colorLookup[idx] = (byte)bestIdx;
        });

        return colorLookup;
    }

    // =========================================================================
    // Legacy Median-Cut Palette (preserved for ablation/comparison)
    // =========================================================================

    private static byte[] GenerateMedianCutPalette(IReadOnlyList<byte[]> frames, int maxColors)
    {
        const int maxSamples = 16384;
        var samples = new List<(byte r, byte g, byte b)>(maxSamples);
        int totalPixelsAcrossFrames = frames.Count * (frames[0].Length / 3);
        int stride = Math.Max(1, totalPixelsAcrossFrames / maxSamples);

        int sampleCounter = 0;
        foreach (var frame in frames)
        {
            int numPixels = frame.Length / 3;
            for (int i = 0; i < numPixels; i++)
            {
                if ((sampleCounter++ % stride) == 0 && samples.Count < maxSamples)
                {
                    samples.Add((frame[i * 3 + 0], frame[i * 3 + 1], frame[i * 3 + 2]));
                }
            }
        }
        if (samples.Count == 0) samples.Add((0, 0, 0));

        var boxes = new List<ColorBox>(maxColors) { new ColorBox(0, samples.Count, samples) };
        while (boxes.Count < maxColors)
        {
            int bestBoxIdx = -1;
            int maxRange = -1;
            for (int i = 0; i < boxes.Count; i++)
            {
                if (boxes[i].Count > 1 && boxes[i].MaxSpread > maxRange)
                {
                    maxRange = boxes[i].MaxSpread;
                    bestBoxIdx = i;
                }
            }
            if (bestBoxIdx == -1 || maxRange <= 0) break;

            var boxToSplit = boxes[bestBoxIdx];
            int axis = boxToSplit.LongestAxis;
            if (axis == 0) samples.Sort(boxToSplit.Start, boxToSplit.Count, SortByR);
            else if (axis == 1) samples.Sort(boxToSplit.Start, boxToSplit.Count, SortByG);
            else samples.Sort(boxToSplit.Start, boxToSplit.Count, SortByB);

            int half = boxToSplit.Count / 2;
            boxes[bestBoxIdx] = new ColorBox(boxToSplit.Start, half, samples);
            boxes.Add(new ColorBox(boxToSplit.Start + half, boxToSplit.Count - half, samples));
        }

        byte[] palette = new byte[256 * 3];
        for (int i = 0; i < boxes.Count && i < maxColors; i++)
        {
            var (avgR, avgG, avgB) = boxes[i].GetAverageColor(samples);
            palette[i * 3 + 0] = avgR;
            palette[i * 3 + 1] = avgG;
            palette[i * 3 + 2] = avgB;
        }
        for (int i = boxes.Count; i < 256; i++)
        {
            byte shade = (byte)((i - boxes.Count) * 255 / Math.Max(1, 256 - boxes.Count));
            palette[i * 3 + 0] = shade;
            palette[i * 3 + 1] = shade;
            palette[i * 3 + 2] = shade;
        }
        return palette;
    }

    private struct ColorBox
    {
        public int Start, Count;
        public byte MinR, MaxR, MinG, MaxG, MinB, MaxB;

        public ColorBox(int start, int count, List<(byte r, byte g, byte b)> samples)
        {
            Start = start; Count = count;
            MinR = MinG = MinB = 255; MaxR = MaxG = MaxB = 0;
            for (int i = start; i < start + count; i++)
            {
                var s = samples[i];
                if (s.r < MinR) MinR = s.r; if (s.r > MaxR) MaxR = s.r;
                if (s.g < MinG) MinG = s.g; if (s.g > MaxG) MaxG = s.g;
                if (s.b < MinB) MinB = s.b; if (s.b > MaxB) MaxB = s.b;
            }
        }

        public int MaxSpread => Math.Max(MaxR - MinR, Math.Max(MaxG - MinG, MaxB - MinB));

        public int LongestAxis
        {
            get
            {
                int rRange = MaxR - MinR, gRange = MaxG - MinG, bRange = MaxB - MinB;
                if (rRange >= gRange && rRange >= bRange) return 0;
                if (gRange >= rRange && gRange >= bRange) return 1;
                return 2;
            }
        }

        public (byte r, byte g, byte b) GetAverageColor(List<(byte r, byte g, byte b)> samples)
        {
            if (Count == 0) return (0, 0, 0);
            long sumR = 0, sumG = 0, sumB = 0;
            for (int i = Start; i < Start + Count; i++)
            {
                sumR += samples[i].r; sumG += samples[i].g; sumB += samples[i].b;
            }
            return ((byte)(sumR / Count), (byte)(sumG / Count), (byte)(sumB / Count));
        }
    }

    // =========================================================================
    // Frame Quantizers (Pooled Floyd-Steinberg, Ordered 4x4 Bayer, Nearest)
    // =========================================================================

    private static byte[] QuantizeFrameFloydSteinberg(
        byte[] rgbPixels, byte[] palette, int width, int height, byte[] colorLookup)
    {
        byte[] indices = new byte[width * height];
        int errLen = (width + 2) * 3;
        float[] errCurr = ArrayPool<float>.Shared.Rent(errLen);
        float[] errNext = ArrayPool<float>.Shared.Rent(errLen);
        try
        {
            Array.Clear(errCurr, 0, errLen);
            for (int y = 0; y < height; y++)
            {
                Array.Clear(errNext, 0, errLen);
                int rowOffset = y * width * 3;

                for (int x = 0; x < width; x++)
                {
                    int srcIdx = rowOffset + x * 3;
                    int errIdx = (x + 1) * 3;

                    float rF = Math.Clamp(rgbPixels[srcIdx + 0] + errCurr[errIdx + 0], 0f, 255f);
                    float gF = Math.Clamp(rgbPixels[srcIdx + 1] + errCurr[errIdx + 1], 0f, 255f);
                    float bF = Math.Clamp(rgbPixels[srcIdx + 2] + errCurr[errIdx + 2], 0f, 255f);

                    byte r = (byte)MathF.Round(rF);
                    byte g = (byte)MathF.Round(gF);
                    byte b = (byte)MathF.Round(bF);

                    int key = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
                    byte palIdx = colorLookup[key];
                    indices[y * width + x] = palIdx;

                    float errR = rF - palette[palIdx * 3 + 0];
                    float errG = gF - palette[palIdx * 3 + 1];
                    float errB = bF - palette[palIdx * 3 + 2];

                    errCurr[(x + 2) * 3 + 0] += errR * 0.4375f;
                    errCurr[(x + 2) * 3 + 1] += errG * 0.4375f;
                    errCurr[(x + 2) * 3 + 2] += errB * 0.4375f;

                    errNext[x * 3 + 0] += errR * 0.1875f;
                    errNext[x * 3 + 1] += errG * 0.1875f;
                    errNext[x * 3 + 2] += errB * 0.1875f;

                    errNext[(x + 1) * 3 + 0] += errR * 0.3125f;
                    errNext[(x + 1) * 3 + 1] += errG * 0.3125f;
                    errNext[(x + 1) * 3 + 2] += errB * 0.3125f;

                    errNext[(x + 2) * 3 + 0] += errR * 0.0625f;
                    errNext[(x + 2) * 3 + 1] += errG * 0.0625f;
                    errNext[(x + 2) * 3 + 2] += errB * 0.0625f;
                }

                (errCurr, errNext) = (errNext, errCurr);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(errCurr);
            ArrayPool<float>.Shared.Return(errNext);
        }

        return indices;
    }

    private static byte[] QuantizeFrameBayer(byte[] rgbPixels, int width, int height, byte[] colorLookup)
    {
        byte[] indices = new byte[width * height];
        float[] bayer = ImageColorOps.Bayer4x4;
        const float spread = 16.0f;

        for (int y = 0; y < height; y++)
        {
            int bRow = (y & 3) * 4;
            int rowBase = y * width * 3;
            int outRow = y * width;
            for (int x = 0; x < width; x++)
            {
                float bias = (bayer[bRow + (x & 3)] - 0.5f) * spread;
                int o = rowBase + x * 3;
                int r = Math.Clamp((int)(rgbPixels[o] + bias), 0, 255);
                int g = Math.Clamp((int)(rgbPixels[o + 1] + bias), 0, 255);
                int b = Math.Clamp((int)(rgbPixels[o + 2] + bias), 0, 255);
                indices[outRow + x] = colorLookup[((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)];
            }
        }
        return indices;
    }

    private static byte[] QuantizeFrameNearest(byte[] rgbPixels, int width, int height, byte[] colorLookup)
    {
        int count = width * height;
        byte[] indices = new byte[count];
        for (int i = 0; i < count; i++)
        {
            int o = i * 3;
            indices[i] = colorLookup[((rgbPixels[o] >> 3) << 10) | ((rgbPixels[o + 1] >> 3) << 5) | (rgbPixels[o + 2] >> 3)];
        }
        return indices;
    }

    // =========================================================================
    // Open-Addressing Variable-Length LZW Compression
    // =========================================================================

    private static void WriteLzwData(BinaryWriter bw, ReadOnlySpan<byte> indexedPixels, int colorDepth)
    {
        int initCodeSize = colorDepth;
        bw.Write((byte)initCodeSize);

        int clearCode = 1 << initCodeSize; // 256
        int eoiCode = clearCode + 1;       // 257
        int nextCode = eoiCode + 1;
        int codeSize = initCodeSize + 1;   // 9 bits initially
        int codeLimit = 1 << codeSize;

        var bitWriter = new LzwBitWriter(bw, stackalloc byte[256]);

        int[] hashKeys = ArrayPool<int>.Shared.Rent(LzwTableSize);
        int[] hashCodes = ArrayPool<int>.Shared.Rent(LzwTableSize);
        hashKeys.AsSpan(0, LzwTableSize).Fill(-1);

        try
        {
            bitWriter.WriteBits(clearCode, codeSize);
            int curPrefix = -1;

            for (int i = 0; i < indexedPixels.Length; i++)
            {
                byte k = indexedPixels[i];
                if (curPrefix == -1)
                {
                    curPrefix = k;
                    continue;
                }

                int key = (curPrefix << 8) | k;
                int h = (int)((uint)key % LzwTableSize);
                bool found = false;

                while (hashKeys[h] != -1)
                {
                    if (hashKeys[h] == key)
                    {
                        curPrefix = hashCodes[h];
                        found = true;
                        break;
                    }
                    h++;
                    if (h >= LzwTableSize) h = 0;
                }

                if (!found)
                {
                    bitWriter.WriteBits(curPrefix, codeSize);

                    if (nextCode < 4096)
                    {
                        hashKeys[h] = key;
                        hashCodes[h] = nextCode++;
                        if (nextCode > codeLimit && codeSize < 12)
                        {
                            codeSize++;
                            codeLimit = 1 << codeSize;
                        }
                    }
                    else
                    {
                        bitWriter.WriteBits(clearCode, codeSize);
                        hashKeys.AsSpan(0, LzwTableSize).Fill(-1);
                        codeSize = initCodeSize + 1;
                        codeLimit = 1 << codeSize;
                        nextCode = eoiCode + 1;
                    }

                    curPrefix = k;
                }
            }

            if (curPrefix != -1) bitWriter.WriteBits(curPrefix, codeSize);
            bitWriter.WriteBits(eoiCode, codeSize);
            bitWriter.Flush();
            bw.Write((byte)0x00); // Block Terminator
        }
        finally
        {
            ArrayPool<int>.Shared.Return(hashKeys);
            ArrayPool<int>.Shared.Return(hashCodes);
        }
    }

    private ref struct LzwBitWriter
    {
        private readonly BinaryWriter _bw;
        private readonly Span<byte> _subBlock;
        private int _subBlockLen;
        private uint _bitAccumulator;
        private int _bitsInAccumulator;

        public LzwBitWriter(BinaryWriter bw, Span<byte> subBlock)
        {
            _bw = bw;
            _subBlock = subBlock;
            _subBlockLen = 0;
            _bitAccumulator = 0;
            _bitsInAccumulator = 0;
        }

        public void WriteBits(int code, int size)
        {
            _bitAccumulator |= (uint)(code << _bitsInAccumulator);
            _bitsInAccumulator += size;
            while (_bitsInAccumulator >= 8)
            {
                _subBlock[1 + _subBlockLen++] = (byte)(_bitAccumulator & 0xFF);
                if (_subBlockLen == 255)
                {
                    _subBlock[0] = 255;
                    _bw.Write(_subBlock);
                    _subBlockLen = 0;
                }
                _bitAccumulator >>= 8;
                _bitsInAccumulator -= 8;
            }
        }

        public void Flush()
        {
            if (_bitsInAccumulator > 0)
            {
                _subBlock[1 + _subBlockLen++] = (byte)(_bitAccumulator & 0xFF);
                if (_subBlockLen == 255)
                {
                    _subBlock[0] = 255;
                    _bw.Write(_subBlock);
                    _subBlockLen = 0;
                }
            }
            if (_subBlockLen > 0)
            {
                _subBlock[0] = (byte)_subBlockLen;
                _bw.Write(_subBlock.Slice(0, 1 + _subBlockLen));
                _subBlockLen = 0;
            }
        }
    }
}
