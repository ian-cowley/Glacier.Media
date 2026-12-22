namespace Glacier.Media;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// Color space conversion matrix and range specification for RGB/YUV transforms.
/// </summary>
public enum ColorMatrix
{
    /// <summary>ITU-R BT.709 full-range [0..255] (JFIF / HD computer graphics / Y4M 420jpeg).</summary>
    Bt709Full = 0,

    /// <summary>ITU-R BT.709 studio-swing (Y in [16..235], U/V in [16..240]).</summary>
    Bt709Studio = 1,

    /// <summary>ITU-R BT.601 full-range [0..255] (standard Baseline JPEG JFIF).</summary>
    Bt601Full = 2,

    /// <summary>ITU-R BT.601 studio-swing (SD video, Y in [16..235], U/V in [16..240]).</summary>
    Bt601Studio = 3
}

/// <summary>
/// Resampling interpolation kernel for image scaling.
/// </summary>
public enum ResizeKernel
{
    /// <summary>Separable bilinear (triangle) filter.</summary>
    Bilinear = 0,

    /// <summary>Antialiased Catmull-Rom bicubic filter (a = -0.5, Pillow-compatible).</summary>
    Bicubic = 1,

    /// <summary>Antialiased 3-lobe Lanczos windowed sinc filter.</summary>
    Lanczos3 = 2
}

/// <summary>
/// Hardware-accelerated SIMD media processing, pixel format conversion, resampling,
/// planar tensor packing, temporal interpolation, and motion-energy kernels.
/// </summary>
public static unsafe class MediaKernels
{
    // Shuffles 5 pixels (15 bytes): R0,G0,B0 .. R4,G4,B4 -> B0,G0,R0 .. B4,G4,R4.
    // Trailing 16th byte is preserved and overwritten on the next 15-byte step.
    private static readonly Vector128<byte> RgbToBgrShuffleMask15 = Vector128.Create(
        (byte)2, (byte)1, (byte)0,
        (byte)5, (byte)4, (byte)3,
        (byte)8, (byte)7, (byte)6,
        (byte)11, (byte)10, (byte)9,
        (byte)14, (byte)13, (byte)12,
        (byte)15
    );

    // AVX-512 VBMI mask for 15 pixels (45 bytes); trailing 19 bytes untouched and overwritten next step.
    private static readonly Vector512<byte> RgbToBgrShuffleMask45 = Vector512.Create(
        (byte)2, (byte)1, (byte)0, (byte)5, (byte)4, (byte)3, (byte)8, (byte)7,
        (byte)6, (byte)11, (byte)10, (byte)9, (byte)14, (byte)13, (byte)12, (byte)17,
        (byte)16, (byte)15, (byte)20, (byte)19, (byte)18, (byte)23, (byte)22, (byte)21,
        (byte)26, (byte)25, (byte)24, (byte)29, (byte)28, (byte)27, (byte)32, (byte)31,
        (byte)30, (byte)35, (byte)34, (byte)33, (byte)38, (byte)37, (byte)36, (byte)41,
        (byte)40, (byte)39, (byte)44, (byte)43, (byte)42, (byte)45, (byte)46, (byte)47,
        (byte)48, (byte)49, (byte)50, (byte)51, (byte)52, (byte)53, (byte)54, (byte)55,
        (byte)56, (byte)57, (byte)58, (byte)59, (byte)60, (byte)61, (byte)62, (byte)63
    );

    /// <summary>
    /// Converts a single scanline from 24-bit RGB to 24-bit BGR with AVX-512/SIMD acceleration
    /// and 4-byte row zero-padding.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static void ConvertRgbToBgrRow(ReadOnlySpan<byte> srcRow, Span<byte> dstRow, int width, int rowStride)
    {
        if (width < 0)
            throw new ArgumentOutOfRangeException(nameof(width), "width must be non-negative.");
        int rowBytes = checked(width * 3);
        if (rowStride < rowBytes)
            throw new ArgumentOutOfRangeException(nameof(rowStride), "rowStride must be at least width * 3.");
        if (srcRow.Length < rowBytes)
            throw new ArgumentException("srcRow buffer too small.", nameof(srcRow));
        if (dstRow.Length < rowStride)
            throw new ArgumentException("dstRow buffer too small.", nameof(dstRow));
        int x = 0;

        if (rowBytes >= 16)
        {
            ref byte rSrc = ref MemoryMarshal.GetReference(srcRow);
            ref byte rDst = ref MemoryMarshal.GetReference(dstRow);

            if (Avx512Vbmi.IsSupported && rowBytes >= 64)
            {
                var mask512 = RgbToBgrShuffleMask45;
                int limit512 = rowBytes - 64;
                while (x <= limit512)
                {
                    var v = Vector512.LoadUnsafe(ref rSrc, (nuint)x);
                    Avx512Vbmi.PermuteVar64x8(v, mask512).StoreUnsafe(ref rDst, (nuint)x);
                    x += 45;
                }
            }

            if (AdvSimd.Arm64.IsSupported)
            {
                var mask = RgbToBgrShuffleMask15;

                int limit2 = rowBytes - 31;
                while (x <= limit2)
                {
                    var v0 = Vector128.LoadUnsafe(ref rSrc, (nuint)x);
                    var v1 = Vector128.LoadUnsafe(ref rSrc, (nuint)(x + 15));
                    AdvSimd.Arm64.VectorTableLookup(v0, mask).StoreUnsafe(ref rDst, (nuint)x);
                    AdvSimd.Arm64.VectorTableLookup(v1, mask).StoreUnsafe(ref rDst, (nuint)(x + 15));
                    x += 30;
                }

                int limit1 = rowBytes - 16;
                while (x <= limit1)
                {
                    var v = Vector128.LoadUnsafe(ref rSrc, (nuint)x);
                    AdvSimd.Arm64.VectorTableLookup(v, mask).StoreUnsafe(ref rDst, (nuint)x);
                    x += 15;
                }
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                var mask = RgbToBgrShuffleMask15;

                int limit2 = rowBytes - 31;
                while (x <= limit2)
                {
                    var v0 = Vector128.LoadUnsafe(ref rSrc, (nuint)x);
                    var v1 = Vector128.LoadUnsafe(ref rSrc, (nuint)(x + 15));
                    Vector128.Shuffle(v0, mask).StoreUnsafe(ref rDst, (nuint)x);
                    Vector128.Shuffle(v1, mask).StoreUnsafe(ref rDst, (nuint)(x + 15));
                    x += 30;
                }

                int limit1 = rowBytes - 16;
                while (x <= limit1)
                {
                    var v = Vector128.LoadUnsafe(ref rSrc, (nuint)x);
                    Vector128.Shuffle(v, mask).StoreUnsafe(ref rDst, (nuint)x);
                    x += 15;
                }
            }
        }

        // Process remaining pixels in scalar fallback
        int pixelIndex = x / 3;
        while (pixelIndex < width)
        {
            int srcIdx = pixelIndex * 3;
            byte r = srcRow[srcIdx + 0];
            byte g = srcRow[srcIdx + 1];
            byte b = srcRow[srcIdx + 2];

            dstRow[srcIdx + 0] = b;
            dstRow[srcIdx + 1] = g;
            dstRow[srcIdx + 2] = r;
            pixelIndex++;
        }

        // Zero-pad stride to 4-byte boundary
        for (int p = rowBytes; p < rowStride; p++)
        {
            dstRow[p] = 0;
        }
    }

    /// <summary>
    /// Converts a full frame from top-down RGB to bottom-up BGR scanlines in dstBgrFrame.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ConvertFrameBottomUp(
        ReadOnlySpan<byte> srcRgb,
        Span<byte> dstBgrFrame,
        int width,
        int height,
        int rowStride)
    {
        if (width < 0 || height < 0)
            throw new ArgumentOutOfRangeException(nameof(width), "Dimensions must be non-negative.");
        int srcRowStride = checked(width * 3);
        if (rowStride < srcRowStride)
            throw new ArgumentOutOfRangeException(nameof(rowStride), "rowStride must be at least width * 3.");
        if (srcRgb.Length < checked((long)srcRowStride * height))
            throw new ArgumentException("srcRgb buffer too small.", nameof(srcRgb));
        if (dstBgrFrame.Length < checked((long)rowStride * height))
            throw new ArgumentException("dstBgrFrame buffer too small.", nameof(dstBgrFrame));
        for (int y = 0; y < height; y++)
        {
            int srcY = height - 1 - y; // Bottom-up
            ReadOnlySpan<byte> srcRow = srcRgb.Slice(srcY * srcRowStride, srcRowStride);
            Span<byte> dstRow = dstBgrFrame.Slice(y * rowStride, rowStride);
            ConvertRgbToBgrRow(srcRow, dstRow, width, rowStride);
        }
    }

    // -------------------------------------------------------------------------
    // RGB24 <-> YUV420p (I420) & NV12 (BT.709 / BT.601, Fixed-Point SIMD, 0-Alloc)
    // -------------------------------------------------------------------------

    private readonly struct RgbToYuvCoeffs
    {
        public readonly int Yr, Yg, Yb, YOff, YMin, YMax;
        public readonly int Ur, Ug, Ub, Vr, Vg, Vb, UvMin, UvMax;

        public RgbToYuvCoeffs(ColorMatrix matrix)
        {
            switch (matrix)
            {
                case ColorMatrix.Bt709Studio:
                    Yr = 5983; Yg = 20127; Yb = 2032; YOff = 16; YMin = 16; YMax = 235;
                    Ur = -3298; Ug = -11094; Ub = 14392;
                    Vr = 14392; Vg = -13073; Vb = -1319; UvMin = 16; UvMax = 240;
                    break;
                case ColorMatrix.Bt601Full:
                    Yr = 9798; Yg = 19235; Yb = 3736; YOff = 0; YMin = 0; YMax = 255;
                    Ur = -5529; Ug = -10855; Ub = 16384;
                    Vr = 16384; Vg = -13720; Vb = -2664; UvMin = 0; UvMax = 255;
                    break;
                case ColorMatrix.Bt601Studio:
                    Yr = 8414; Yg = 16519; Yb = 3208; YOff = 16; YMin = 16; YMax = 235;
                    Ur = -4857; Ug = -9535; Ub = 14392;
                    Vr = 14392; Vg = -12051; Vb = -2341; UvMin = 16; UvMax = 240;
                    break;
                default: // Bt709Full
                    Yr = 6966; Yg = 23436; Yb = 2366; YOff = 0; YMin = 0; YMax = 255;
                    Ur = -3755; Ug = -12629; Ub = 16384;
                    Vr = 16384; Vg = -14883; Vb = -1501; UvMin = 0; UvMax = 255;
                    break;
            }
        }
    }

    private readonly struct YuvToRgbCoeffs
    {
        public readonly int YScale, YOff;
        public readonly int Rv, Gu, Gv, Bu;

        public YuvToRgbCoeffs(ColorMatrix matrix)
        {
            // Q14 fixed-point (scale = 16384)
            switch (matrix)
            {
                case ColorMatrix.Bt709Studio:
                    YScale = 19077; YOff = 16;
                    Rv = 29372; Gu = -3494; Gv = -8731; Bu = 34610;
                    break;
                case ColorMatrix.Bt601Full:
                    YScale = 16384; YOff = 0;
                    Rv = 22970; Gu = -5638; Gv = -11700; Bu = 29032;
                    break;
                case ColorMatrix.Bt601Studio:
                    YScale = 19077; YOff = 16;
                    Rv = 26149; Gu = -6419; Gv = -13320; Bu = 33050;
                    break;
                default: // Bt709Full
                    YScale = 16384; YOff = 0;
                    Rv = 25802; Gu = -3069; Gv = -7670; Bu = 30402;
                    break;
            }
        }
    }

    /// <summary>
    /// Converts 24-bit packed RGB to planar YUV420p (I420) using zero-alloc fixed-point AVX-512/AVX2 SIMD
    /// and fused 2x2 chroma box averaging. Supports both even and odd image dimensions.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RgbToYuv420p(
        ReadOnlySpan<byte> rgb,
        int width,
        int height,
        Span<byte> yPlane,
        Span<byte> uPlane,
        Span<byte> vPlane,
        ColorMatrix matrix = ColorMatrix.Bt709Full)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width), "Dimensions must be positive.");
        int chromaW = (width + 1) >> 1;
        int chromaH = (height + 1) >> 1;
        if (rgb.Length < checked(width * height * 3)) throw new ArgumentException("RGB input buffer too small.", nameof(rgb));
        if (yPlane.Length < width * height) throw new ArgumentException("Y plane buffer too small.", nameof(yPlane));
        if (uPlane.Length < chromaW * chromaH || vPlane.Length < chromaW * chromaH)
            throw new ArgumentException("U/V plane buffer too small.");

        var c = new RgbToYuvCoeffs(matrix);
        int rgbStride = width * 3;

        fixed (byte* pRgb = rgb)
        fixed (byte* pY = yPlane)
        fixed (byte* pU = uPlane)
        fixed (byte* pV = vPlane)
        {
            // 1. Luma plane: SIMD 16-wide (AVX-512) / 8-wide (AVX2) / scalar tail
            for (int y = 0; y < height; y++)
            {
                ComputeLumaRow(pRgb + (nint)y * rgbStride, pY + (nint)y * width, width, in c);
            }

            // 2. Subsampled 2x2 chroma planes
            int* rAvgBuf = stackalloc int[16];
            int* gAvgBuf = stackalloc int[16];
            int* bAvgBuf = stackalloc int[16];
            int* uOutBuf = stackalloc int[16];
            int* vOutBuf = stackalloc int[16];

            for (int cy = 0; cy < chromaH; cy++)
            {
                int y0 = cy << 1;
                int y1 = Math.Min(y0 + 1, height - 1);
                byte* row0 = pRgb + (nint)y0 * rgbStride;
                byte* row1 = pRgb + (nint)y1 * rgbStride;
                byte* dstU = pU + (nint)cy * chromaW;
                byte* dstV = pV + (nint)cy * chromaW;

                int cx = 0;
                int evenChromaPairs = width >> 1;

                if (Vector512.IsHardwareAccelerated && evenChromaPairs >= 16)
                {
                    var vUr = Vector512.Create(c.Ur); var vUg = Vector512.Create(c.Ug); var vUb = Vector512.Create(c.Ub);
                    var vVr = Vector512.Create(c.Vr); var vVg = Vector512.Create(c.Vg); var vVb = Vector512.Create(c.Vb);
                    var vRound = Vector512.Create(16384);
                    var v128 = Vector512.Create(128);
                    var vMin = Vector512.Create(c.UvMin);
                    var vMax = Vector512.Create(c.UvMax);

                    for (; cx <= evenChromaPairs - 16; cx += 16)
                    {
                        for (int k = 0; k < 16; k++)
                        {
                            int o0 = ((cx + k) << 1) * 3;
                            rAvgBuf[k] = (row0[o0] + row0[o0 + 3] + row1[o0] + row1[o0 + 3] + 2) >> 2;
                            gAvgBuf[k] = (row0[o0 + 1] + row0[o0 + 4] + row1[o0 + 1] + row1[o0 + 4] + 2) >> 2;
                            bAvgBuf[k] = (row0[o0 + 2] + row0[o0 + 5] + row1[o0 + 2] + row1[o0 + 5] + 2) >> 2;
                        }

                        var vr = Vector512.Load(rAvgBuf);
                        var vg = Vector512.Load(gAvgBuf);
                        var vb = Vector512.Load(bAvgBuf);

                        var vu = ((vr * vUr + vg * vUg + vb * vUb + vRound) >> 15) + v128;
                        var vv = ((vr * vVr + vg * vVg + vb * vVb + vRound) >> 15) + v128;

                        Vector512.Min(Vector512.Max(vu, vMin), vMax).Store(uOutBuf);
                        Vector512.Min(Vector512.Max(vv, vMin), vMax).Store(vOutBuf);

                        for (int k = 0; k < 16; k++)
                        {
                            dstU[cx + k] = (byte)uOutBuf[k];
                            dstV[cx + k] = (byte)vOutBuf[k];
                        }
                    }
                }
                else if (Vector256.IsHardwareAccelerated && evenChromaPairs >= 8)
                {
                    var vUr = Vector256.Create(c.Ur); var vUg = Vector256.Create(c.Ug); var vUb = Vector256.Create(c.Ub);
                    var vVr = Vector256.Create(c.Vr); var vVg = Vector256.Create(c.Vg); var vVb = Vector256.Create(c.Vb);
                    var vRound = Vector256.Create(16384);
                    var v128 = Vector256.Create(128);
                    var vMin = Vector256.Create(c.UvMin);
                    var vMax = Vector256.Create(c.UvMax);

                    for (; cx <= evenChromaPairs - 8; cx += 8)
                    {
                        for (int k = 0; k < 8; k++)
                        {
                            int o0 = ((cx + k) << 1) * 3;
                            rAvgBuf[k] = (row0[o0] + row0[o0 + 3] + row1[o0] + row1[o0 + 3] + 2) >> 2;
                            gAvgBuf[k] = (row0[o0 + 1] + row0[o0 + 4] + row1[o0 + 1] + row1[o0 + 4] + 2) >> 2;
                            bAvgBuf[k] = (row0[o0 + 2] + row0[o0 + 5] + row1[o0 + 2] + row1[o0 + 5] + 2) >> 2;
                        }

                        var vr = Vector256.Load(rAvgBuf);
                        var vg = Vector256.Load(gAvgBuf);
                        var vb = Vector256.Load(bAvgBuf);

                        var vu = ((vr * vUr + vg * vUg + vb * vUb + vRound) >> 15) + v128;
                        var vv = ((vr * vVr + vg * vVg + vb * vVb + vRound) >> 15) + v128;

                        Vector256.Min(Vector256.Max(vu, vMin), vMax).Store(uOutBuf);
                        Vector256.Min(Vector256.Max(vv, vMin), vMax).Store(vOutBuf);

                        for (int k = 0; k < 8; k++)
                        {
                            dstU[cx + k] = (byte)uOutBuf[k];
                            dstV[cx + k] = (byte)vOutBuf[k];
                        }
                    }
                }
                else if (AdvSimd.Arm64.IsSupported && evenChromaPairs >= 8)
                {
                    cx = ComputeChromaRowYuv420pArm64(row0, row1, dstU, dstV, evenChromaPairs, in c);
                }

                for (; cx < chromaW; cx++)
                {
                    int x0 = cx << 1;
                    int x1 = Math.Min(x0 + 1, width - 1);
                    int o0 = x0 * 3;
                    int o1 = x1 * 3;
                    int r = (row0[o0] + row0[o1] + row1[o0] + row1[o1] + 2) >> 2;
                    int g = (row0[o0 + 1] + row0[o1 + 1] + row1[o0 + 1] + row1[o1 + 1] + 2) >> 2;
                    int b = (row0[o0 + 2] + row0[o1 + 2] + row1[o0 + 2] + row1[o1 + 2] + 2) >> 2;

                    int u = ((r * c.Ur + g * c.Ug + b * c.Ub + 16384) >> 15) + 128;
                    int v = ((r * c.Vr + g * c.Vg + b * c.Vb + 16384) >> 15) + 128;
                    dstU[cx] = (byte)Math.Clamp(u, c.UvMin, c.UvMax);
                    dstV[cx] = (byte)Math.Clamp(v, c.UvMin, c.UvMax);
                }
            }
        }
    }

    /// <summary>
    /// Converts 24-bit packed RGB to semi-planar NV12 (Y plane + interleaved UV plane) with zero GC allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RgbToNv12(
        ReadOnlySpan<byte> rgb,
        int width,
        int height,
        Span<byte> yPlane,
        Span<byte> uvPlane,
        ColorMatrix matrix = ColorMatrix.Bt709Full)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width), "Dimensions must be positive.");
        int chromaW = (width + 1) >> 1;
        int chromaH = (height + 1) >> 1;
        if (rgb.Length < checked(width * height * 3)) throw new ArgumentException("RGB input buffer too small.", nameof(rgb));
        if (yPlane.Length < width * height) throw new ArgumentException("Y plane buffer too small.", nameof(yPlane));
        if (uvPlane.Length < chromaW * chromaH * 2) throw new ArgumentException("UV plane buffer too small.", nameof(uvPlane));

        var c = new RgbToYuvCoeffs(matrix);
        int rgbStride = width * 3;

        fixed (byte* pRgb = rgb)
        fixed (byte* pY = yPlane)
        fixed (byte* pUv = uvPlane)
        {
            for (int y = 0; y < height; y++)
            {
                ComputeLumaRow(pRgb + (nint)y * rgbStride, pY + (nint)y * width, width, in c);
            }

            int* rAvgBuf = stackalloc int[16];
            int* gAvgBuf = stackalloc int[16];
            int* bAvgBuf = stackalloc int[16];
            int* uOutBuf = stackalloc int[16];
            int* vOutBuf = stackalloc int[16];

            for (int cy = 0; cy < chromaH; cy++)
            {
                int y0 = cy << 1;
                int y1 = Math.Min(y0 + 1, height - 1);
                byte* row0 = pRgb + (nint)y0 * rgbStride;
                byte* row1 = pRgb + (nint)y1 * rgbStride;
                byte* dstUv = pUv + (nint)cy * chromaW * 2;

                int cx = 0;
                int evenChromaPairs = width >> 1;

                if (Vector512.IsHardwareAccelerated && evenChromaPairs >= 16)
                {
                    var vUr = Vector512.Create(c.Ur); var vUg = Vector512.Create(c.Ug); var vUb = Vector512.Create(c.Ub);
                    var vVr = Vector512.Create(c.Vr); var vVg = Vector512.Create(c.Vg); var vVb = Vector512.Create(c.Vb);
                    var vRound = Vector512.Create(16384);
                    var v128 = Vector512.Create(128);
                    var vMin = Vector512.Create(c.UvMin);
                    var vMax = Vector512.Create(c.UvMax);

                    for (; cx <= evenChromaPairs - 16; cx += 16)
                    {
                        for (int k = 0; k < 16; k++)
                        {
                            int o0 = ((cx + k) << 1) * 3;
                            rAvgBuf[k] = (row0[o0] + row0[o0 + 3] + row1[o0] + row1[o0 + 3] + 2) >> 2;
                            gAvgBuf[k] = (row0[o0 + 1] + row0[o0 + 4] + row1[o0 + 1] + row1[o0 + 4] + 2) >> 2;
                            bAvgBuf[k] = (row0[o0 + 2] + row0[o0 + 5] + row1[o0 + 2] + row1[o0 + 5] + 2) >> 2;
                        }

                        var vr = Vector512.Load(rAvgBuf);
                        var vg = Vector512.Load(gAvgBuf);
                        var vb = Vector512.Load(bAvgBuf);

                        var vu = ((vr * vUr + vg * vUg + vb * vUb + vRound) >> 15) + v128;
                        var vv = ((vr * vVr + vg * vVg + vb * vVb + vRound) >> 15) + v128;

                        Vector512.Min(Vector512.Max(vu, vMin), vMax).Store(uOutBuf);
                        Vector512.Min(Vector512.Max(vv, vMin), vMax).Store(vOutBuf);

                        for (int k = 0; k < 16; k++)
                        {
                            int o = (cx + k) << 1;
                            dstUv[o] = (byte)uOutBuf[k];
                            dstUv[o + 1] = (byte)vOutBuf[k];
                        }
                    }
                }
                else if (Vector256.IsHardwareAccelerated && evenChromaPairs >= 8)
                {
                    var vUr = Vector256.Create(c.Ur); var vUg = Vector256.Create(c.Ug); var vUb = Vector256.Create(c.Ub);
                    var vVr = Vector256.Create(c.Vr); var vVg = Vector256.Create(c.Vg); var vVb = Vector256.Create(c.Vb);
                    var vRound = Vector256.Create(16384);
                    var v128 = Vector256.Create(128);
                    var vMin = Vector256.Create(c.UvMin);
                    var vMax = Vector256.Create(c.UvMax);

                    for (; cx <= evenChromaPairs - 8; cx += 8)
                    {
                        for (int k = 0; k < 8; k++)
                        {
                            int o0 = ((cx + k) << 1) * 3;
                            rAvgBuf[k] = (row0[o0] + row0[o0 + 3] + row1[o0] + row1[o0 + 3] + 2) >> 2;
                            gAvgBuf[k] = (row0[o0 + 1] + row0[o0 + 4] + row1[o0 + 1] + row1[o0 + 4] + 2) >> 2;
                            bAvgBuf[k] = (row0[o0 + 2] + row0[o0 + 5] + row1[o0 + 2] + row1[o0 + 5] + 2) >> 2;
                        }

                        var vr = Vector256.Load(rAvgBuf);
                        var vg = Vector256.Load(gAvgBuf);
                        var vb = Vector256.Load(bAvgBuf);

                        var vu = ((vr * vUr + vg * vUg + vb * vUb + vRound) >> 15) + v128;
                        var vv = ((vr * vVr + vg * vVg + vb * vVb + vRound) >> 15) + v128;

                        Vector256.Min(Vector256.Max(vu, vMin), vMax).Store(uOutBuf);
                        Vector256.Min(Vector256.Max(vv, vMin), vMax).Store(vOutBuf);

                        for (int k = 0; k < 8; k++)
                        {
                            int o = (cx + k) << 1;
                            dstUv[o] = (byte)uOutBuf[k];
                            dstUv[o + 1] = (byte)vOutBuf[k];
                        }
                    }
                }
                else if (AdvSimd.Arm64.IsSupported && evenChromaPairs >= 8)
                {
                    cx = ComputeChromaRowNv12Arm64(row0, row1, dstUv, evenChromaPairs, in c);
                }

                for (; cx < chromaW; cx++)
                {
                    int x0 = cx << 1;
                    int x1 = Math.Min(x0 + 1, width - 1);
                    int o0 = x0 * 3;
                    int o1 = x1 * 3;
                    int r = (row0[o0] + row0[o1] + row1[o0] + row1[o1] + 2) >> 2;
                    int g = (row0[o0 + 1] + row0[o1 + 1] + row1[o0 + 1] + row1[o1 + 1] + 2) >> 2;
                    int b = (row0[o0 + 2] + row0[o1 + 2] + row1[o0 + 2] + row1[o1 + 2] + 2) >> 2;

                    int u = ((r * c.Ur + g * c.Ug + b * c.Ub + 16384) >> 15) + 128;
                    int v = ((r * c.Vr + g * c.Vg + b * c.Vb + 16384) >> 15) + 128;
                    dstUv[cx << 1] = (byte)Math.Clamp(u, c.UvMin, c.UvMax);
                    dstUv[(cx << 1) + 1] = (byte)Math.Clamp(v, c.UvMin, c.UvMax);
                }
            }
        }
    }

    private static readonly Vector128<byte> RgbDeinterleaveR0 = Vector128.Create((byte)0, 3, 6, 9, 12, 15, 18, 21, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> RgbDeinterleaveG0 = Vector128.Create((byte)1, 4, 7, 10, 13, 16, 19, 22, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> RgbDeinterleaveB0 = Vector128.Create((byte)2, 5, 8, 11, 14, 17, 20, 23, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> RgbDeinterleaveR1 = Vector128.Create((byte)8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> RgbDeinterleaveG1 = Vector128.Create((byte)9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0, 0, 0, 0);
    private static readonly Vector128<byte> RgbDeinterleaveB1 = Vector128.Create((byte)10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0, 0, 0, 0);

    // Uses 3x 16-byte loads + ARM64 TBL2 (avoids multi-register LD3 hazard in RyuJIT ARM64 when two LD3s share a loop).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LoadRgb16Arm64(byte* p, out Vector128<byte> r, out Vector128<byte> g, out Vector128<byte> b)
    {
        var v0 = Vector128.Load(p);
        var v1 = Vector128.Load(p + 16);
        var v2 = Vector128.Load(p + 32);
        r = Vector128.Create(
            AdvSimd.Arm64.VectorTableLookup((v0, v1), RgbDeinterleaveR0).GetLower(),
            AdvSimd.Arm64.VectorTableLookup((v1, v2), RgbDeinterleaveR1).GetLower());
        g = Vector128.Create(
            AdvSimd.Arm64.VectorTableLookup((v0, v1), RgbDeinterleaveG0).GetLower(),
            AdvSimd.Arm64.VectorTableLookup((v1, v2), RgbDeinterleaveG1).GetLower());
        b = Vector128.Create(
            AdvSimd.Arm64.VectorTableLookup((v0, v1), RgbDeinterleaveB0).GetLower(),
            AdvSimd.Arm64.VectorTableLookup((v1, v2), RgbDeinterleaveB1).GetLower());
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static int ComputeChromaRowYuv420pArm64(
        byte* row0,
        byte* row1,
        byte* dstU,
        byte* dstV,
        int evenChromaPairs,
        in RgbToYuvCoeffs c)
    {
        var vUr = Vector128.Create(c.Ur); var vUg = Vector128.Create(c.Ug); var vUb = Vector128.Create(c.Ub);
        var vVr = Vector128.Create(c.Vr); var vVg = Vector128.Create(c.Vg); var vVb = Vector128.Create(c.Vb);
        var vRound = Vector128.Create(16384);
        var v128 = Vector128.Create(128);
        var vMin = Vector128.Create(c.UvMin);
        var vMax = Vector128.Create(c.UvMax);
        var vTwo = Vector128.Create((ushort)2);

        int cx = 0;
        for (; cx <= evenChromaPairs - 8; cx += 8)
        {
            int off = (cx << 1) * 3;
            LoadRgb16Arm64(row0 + off, out var r0, out var g0, out var b0);
            LoadRgb16Arm64(row1 + off, out var r1, out var g1, out var b1);
            var rAvg = AdvSimd.ShiftRightLogical(AdvSimd.Add(AdvSimd.Add(AdvSimd.AddPairwiseWidening(r0), AdvSimd.AddPairwiseWidening(r1)), vTwo), 2);
            var gAvg = AdvSimd.ShiftRightLogical(AdvSimd.Add(AdvSimd.Add(AdvSimd.AddPairwiseWidening(g0), AdvSimd.AddPairwiseWidening(g1)), vTwo), 2);
            var bAvg = AdvSimd.ShiftRightLogical(AdvSimd.Add(AdvSimd.Add(AdvSimd.AddPairwiseWidening(b0), AdvSimd.AddPairwiseWidening(b1)), vTwo), 2);

            var rLo = AdvSimd.ZeroExtendWideningLower(rAvg.GetLower()).AsInt32();
            var rHi = AdvSimd.ZeroExtendWideningUpper(rAvg).AsInt32();
            var gLo = AdvSimd.ZeroExtendWideningLower(gAvg.GetLower()).AsInt32();
            var gHi = AdvSimd.ZeroExtendWideningUpper(gAvg).AsInt32();
            var bLo = AdvSimd.ZeroExtendWideningLower(bAvg.GetLower()).AsInt32();
            var bHi = AdvSimd.ZeroExtendWideningUpper(bAvg).AsInt32();

            var uLo = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rLo, vUr), AdvSimd.Multiply(gLo, vUg)), AdvSimd.Multiply(bLo, vUb)), vRound), 15), v128), vMin), vMax);
            var uHi = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rHi, vUr), AdvSimd.Multiply(gHi, vUg)), AdvSimd.Multiply(bHi, vUb)), vRound), 15), v128), vMin), vMax);
            var vLo = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rLo, vVr), AdvSimd.Multiply(gLo, vVg)), AdvSimd.Multiply(bLo, vVb)), vRound), 15), v128), vMin), vMax);
            var vHi = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rHi, vVr), AdvSimd.Multiply(gHi, vVg)), AdvSimd.Multiply(bHi, vVb)), vRound), 15), v128), vMin), vMax);

            var u16 = AdvSimd.ExtractNarrowingSaturateUnsignedUpper(AdvSimd.ExtractNarrowingSaturateUnsignedLower(uLo), uHi);
            var v16 = AdvSimd.ExtractNarrowingSaturateUnsignedUpper(AdvSimd.ExtractNarrowingSaturateUnsignedLower(vLo), vHi);
            AdvSimd.ExtractNarrowingLower(u16).Store(dstU + cx);
            AdvSimd.ExtractNarrowingLower(v16).Store(dstV + cx);
        }
        return cx;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static int ComputeChromaRowNv12Arm64(
        byte* row0,
        byte* row1,
        byte* dstUv,
        int evenChromaPairs,
        in RgbToYuvCoeffs c)
    {
        var vUr = Vector128.Create(c.Ur); var vUg = Vector128.Create(c.Ug); var vUb = Vector128.Create(c.Ub);
        var vVr = Vector128.Create(c.Vr); var vVg = Vector128.Create(c.Vg); var vVb = Vector128.Create(c.Vb);
        var vRound = Vector128.Create(16384);
        var v128 = Vector128.Create(128);
        var vMin = Vector128.Create(c.UvMin);
        var vMax = Vector128.Create(c.UvMax);
        var vTwo = Vector128.Create((ushort)2);

        int cx = 0;
        for (; cx <= evenChromaPairs - 8; cx += 8)
        {
            int off = (cx << 1) * 3;
            LoadRgb16Arm64(row0 + off, out var r0, out var g0, out var b0);
            LoadRgb16Arm64(row1 + off, out var r1, out var g1, out var b1);
            var rAvg = AdvSimd.ShiftRightLogical(AdvSimd.Add(AdvSimd.Add(AdvSimd.AddPairwiseWidening(r0), AdvSimd.AddPairwiseWidening(r1)), vTwo), 2);
            var gAvg = AdvSimd.ShiftRightLogical(AdvSimd.Add(AdvSimd.Add(AdvSimd.AddPairwiseWidening(g0), AdvSimd.AddPairwiseWidening(g1)), vTwo), 2);
            var bAvg = AdvSimd.ShiftRightLogical(AdvSimd.Add(AdvSimd.Add(AdvSimd.AddPairwiseWidening(b0), AdvSimd.AddPairwiseWidening(b1)), vTwo), 2);

            var rLo = AdvSimd.ZeroExtendWideningLower(rAvg.GetLower()).AsInt32();
            var rHi = AdvSimd.ZeroExtendWideningUpper(rAvg).AsInt32();
            var gLo = AdvSimd.ZeroExtendWideningLower(gAvg.GetLower()).AsInt32();
            var gHi = AdvSimd.ZeroExtendWideningUpper(gAvg).AsInt32();
            var bLo = AdvSimd.ZeroExtendWideningLower(bAvg.GetLower()).AsInt32();
            var bHi = AdvSimd.ZeroExtendWideningUpper(bAvg).AsInt32();

            var uLo = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rLo, vUr), AdvSimd.Multiply(gLo, vUg)), AdvSimd.Multiply(bLo, vUb)), vRound), 15), v128), vMin), vMax);
            var uHi = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rHi, vUr), AdvSimd.Multiply(gHi, vUg)), AdvSimd.Multiply(bHi, vUb)), vRound), 15), v128), vMin), vMax);
            var vLo = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rLo, vVr), AdvSimd.Multiply(gLo, vVg)), AdvSimd.Multiply(bLo, vVb)), vRound), 15), v128), vMin), vMax);
            var vHi = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(rHi, vVr), AdvSimd.Multiply(gHi, vVg)), AdvSimd.Multiply(bHi, vVb)), vRound), 15), v128), vMin), vMax);

            var u16 = AdvSimd.ExtractNarrowingSaturateUnsignedUpper(AdvSimd.ExtractNarrowingSaturateUnsignedLower(uLo), uHi);
            var v16 = AdvSimd.ExtractNarrowingSaturateUnsignedUpper(AdvSimd.ExtractNarrowingSaturateUnsignedLower(vLo), vHi);
            var u8 = AdvSimd.ExtractNarrowingLower(u16);
            var v8 = AdvSimd.ExtractNarrowingLower(v16);
            AdvSimd.Arm64.ZipLow(u8.ToVector128(), v8.ToVector128()).Store(dstUv + (cx << 1));
        }
        return cx;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ComputeLumaRow(byte* rgbRow, byte* yRow, int width, in RgbToYuvCoeffs c)
    {
        int x = 0;
        int* rBuf = stackalloc int[16];
        int* gBuf = stackalloc int[16];
        int* bBuf = stackalloc int[16];
        int* yBuf = stackalloc int[16];

        if (Vector512.IsHardwareAccelerated && width >= 16)
        {
            var vYr = Vector512.Create(c.Yr);
            var vYg = Vector512.Create(c.Yg);
            var vYb = Vector512.Create(c.Yb);
            var vRound = Vector512.Create(16384);
            var vOff = Vector512.Create(c.YOff);
            var vMin = Vector512.Create(c.YMin);
            var vMax = Vector512.Create(c.YMax);

            for (; x <= width - 16; x += 16)
            {
                byte* p = rgbRow + x * 3;
                for (int k = 0; k < 16; k++)
                {
                    rBuf[k] = p[k * 3];
                    gBuf[k] = p[k * 3 + 1];
                    bBuf[k] = p[k * 3 + 2];
                }
                var vy = ((Vector512.Load(rBuf) * vYr + Vector512.Load(gBuf) * vYg + Vector512.Load(bBuf) * vYb + vRound) >> 15) + vOff;
                Vector512.Min(Vector512.Max(vy, vMin), vMax).Store(yBuf);
                for (int k = 0; k < 16; k++) yRow[x + k] = (byte)yBuf[k];
            }
        }
        else if (Vector256.IsHardwareAccelerated && width >= 8)
        {
            var vYr = Vector256.Create(c.Yr);
            var vYg = Vector256.Create(c.Yg);
            var vYb = Vector256.Create(c.Yb);
            var vRound = Vector256.Create(16384);
            var vOff = Vector256.Create(c.YOff);
            var vMin = Vector256.Create(c.YMin);
            var vMax = Vector256.Create(c.YMax);

            for (; x <= width - 8; x += 8)
            {
                byte* p = rgbRow + x * 3;
                for (int k = 0; k < 8; k++)
                {
                    rBuf[k] = p[k * 3];
                    gBuf[k] = p[k * 3 + 1];
                    bBuf[k] = p[k * 3 + 2];
                }
                var vy = ((Vector256.Load(rBuf) * vYr + Vector256.Load(gBuf) * vYg + Vector256.Load(bBuf) * vYb + vRound) >> 15) + vOff;
                Vector256.Min(Vector256.Max(vy, vMin), vMax).Store(yBuf);
                for (int k = 0; k < 8; k++) yRow[x + k] = (byte)yBuf[k];
            }
        }
        else if (AdvSimd.Arm64.IsSupported && width >= 16)
        {
            var vYr = Vector128.Create(c.Yr);
            var vYg = Vector128.Create(c.Yg);
            var vYb = Vector128.Create(c.Yb);
            var vRound = Vector128.Create(16384);
            var vOff = Vector128.Create(c.YOff);
            var vMin = Vector128.Create(c.YMin);
            var vMax = Vector128.Create(c.YMax);

            for (; x <= width - 16; x += 16)
            {
                LoadRgb16Arm64(rgbRow + x * 3, out var r8, out var g8, out var b8);

                var rLo16 = AdvSimd.ZeroExtendWideningLower(r8.GetLower());
                var rHi16 = AdvSimd.ZeroExtendWideningUpper(r8);
                var gLo16 = AdvSimd.ZeroExtendWideningLower(g8.GetLower());
                var gHi16 = AdvSimd.ZeroExtendWideningUpper(g8);
                var bLo16 = AdvSimd.ZeroExtendWideningLower(b8.GetLower());
                var bHi16 = AdvSimd.ZeroExtendWideningUpper(b8);

                var y0 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(AdvSimd.ZeroExtendWideningLower(rLo16.GetLower()).AsInt32(), vYr), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningLower(gLo16.GetLower()).AsInt32(), vYg)), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningLower(bLo16.GetLower()).AsInt32(), vYb)), vRound), 15), vOff), vMin), vMax);
                var y1 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(AdvSimd.ZeroExtendWideningUpper(rLo16).AsInt32(), vYr), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningUpper(gLo16).AsInt32(), vYg)), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningUpper(bLo16).AsInt32(), vYb)), vRound), 15), vOff), vMin), vMax);
                var y2 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(AdvSimd.ZeroExtendWideningLower(rHi16.GetLower()).AsInt32(), vYr), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningLower(gHi16.GetLower()).AsInt32(), vYg)), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningLower(bHi16.GetLower()).AsInt32(), vYb)), vRound), 15), vOff), vMin), vMax);
                var y3 = AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(AdvSimd.Add(AdvSimd.Multiply(AdvSimd.ZeroExtendWideningUpper(rHi16).AsInt32(), vYr), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningUpper(gHi16).AsInt32(), vYg)), AdvSimd.Multiply(AdvSimd.ZeroExtendWideningUpper(bHi16).AsInt32(), vYb)), vRound), 15), vOff), vMin), vMax);

                var sLo = AdvSimd.ExtractNarrowingSaturateUnsignedUpper(AdvSimd.ExtractNarrowingSaturateUnsignedLower(y0), y1);
                var sHi = AdvSimd.ExtractNarrowingSaturateUnsignedUpper(AdvSimd.ExtractNarrowingSaturateUnsignedLower(y2), y3);
                AdvSimd.ExtractNarrowingUpper(AdvSimd.ExtractNarrowingLower(sLo), sHi).Store(yRow + x);
            }
        }

        for (; x < width; x++)
        {
            int o = x * 3;
            int yv = ((rgbRow[o] * c.Yr + rgbRow[o + 1] * c.Yg + rgbRow[o + 2] * c.Yb + 16384) >> 15) + c.YOff;
            yRow[x] = (byte)Math.Clamp(yv, c.YMin, c.YMax);
        }
    }

    /// <summary>
    /// Converts planar YUV420p (I420) to packed 24-bit RGB using zero-alloc fixed-point AVX-512/AVX2 SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Yuv420pToRgb(
        ReadOnlySpan<byte> yPlane,
        ReadOnlySpan<byte> uPlane,
        ReadOnlySpan<byte> vPlane,
        int width,
        int height,
        Span<byte> dstRgb,
        ColorMatrix matrix = ColorMatrix.Bt709Full)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width), "Dimensions must be positive.");
        int chromaW = (width + 1) >> 1;
        int chromaH = (height + 1) >> 1;
        if (yPlane.Length < width * height) throw new ArgumentException("Y plane buffer too small.", nameof(yPlane));
        if (uPlane.Length < chromaW * chromaH || vPlane.Length < chromaW * chromaH)
            throw new ArgumentException("U/V plane buffer too small.");
        if (dstRgb.Length < checked(width * height * 3)) throw new ArgumentException("RGB output buffer too small.", nameof(dstRgb));

        var c = new YuvToRgbCoeffs(matrix);
        int rgbStride = width * 3;

        int* yBuf = stackalloc int[16];
        int* uBuf = stackalloc int[16];
        int* vBuf = stackalloc int[16];
        int* rOut = stackalloc int[16];
        int* gOut = stackalloc int[16];
        int* bOut = stackalloc int[16];

        fixed (byte* pY = yPlane)
        fixed (byte* pU = uPlane)
        fixed (byte* pV = vPlane)
        fixed (byte* pDst = dstRgb)
        {
            for (int y = 0; y < height; y++)
            {
                byte* yRow = pY + (nint)y * width;
                byte* uRow = pU + (nint)(y >> 1) * chromaW;
                byte* vRow = pV + (nint)(y >> 1) * chromaW;
                byte* rgbRow = pDst + (nint)y * rgbStride;

                int x = 0;
                if (Vector512.IsHardwareAccelerated && width >= 16)
                {
                    var vYScale = Vector512.Create(c.YScale);
                    var vYOff = Vector512.Create(c.YOff);
                    var v128 = Vector512.Create(128);
                    var vRv = Vector512.Create(c.Rv);
                    var vGu = Vector512.Create(c.Gu);
                    var vGv = Vector512.Create(c.Gv);
                    var vBu = Vector512.Create(c.Bu);
                    var vRound = Vector512.Create(8192);
                    var vZero = Vector512<int>.Zero;
                    var v255 = Vector512.Create(255);

                    for (; x <= width - 16; x += 16)
                    {
                        for (int k = 0; k < 16; k++)
                        {
                            int cx = (x + k) >> 1;
                            yBuf[k] = yRow[x + k];
                            uBuf[k] = uRow[cx];
                            vBuf[k] = vRow[cx];
                        }

                        var vy = (Vector512.Load(yBuf) - vYOff) * vYScale + vRound;
                        var vu = Vector512.Load(uBuf) - v128;
                        var vv = Vector512.Load(vBuf) - v128;

                        var vr = (vy + vv * vRv) >> 14;
                        var vg = (vy + vu * vGu + vv * vGv) >> 14;
                        var vb = (vy + vu * vBu) >> 14;

                        Vector512.Min(Vector512.Max(vr, vZero), v255).Store(rOut);
                        Vector512.Min(Vector512.Max(vg, vZero), v255).Store(gOut);
                        Vector512.Min(Vector512.Max(vb, vZero), v255).Store(bOut);

                        byte* dst = rgbRow + x * 3;
                        for (int k = 0; k < 16; k++)
                        {
                            dst[k * 3] = (byte)rOut[k];
                            dst[k * 3 + 1] = (byte)gOut[k];
                            dst[k * 3 + 2] = (byte)bOut[k];
                        }
                    }
                }
                else if (Vector256.IsHardwareAccelerated && width >= 8)
                {
                    var vYScale = Vector256.Create(c.YScale);
                    var vYOff = Vector256.Create(c.YOff);
                    var v128 = Vector256.Create(128);
                    var vRv = Vector256.Create(c.Rv);
                    var vGu = Vector256.Create(c.Gu);
                    var vGv = Vector256.Create(c.Gv);
                    var vBu = Vector256.Create(c.Bu);
                    var vRound = Vector256.Create(8192);
                    var vZero = Vector256<int>.Zero;
                    var v255 = Vector256.Create(255);

                    for (; x <= width - 8; x += 8)
                    {
                        for (int k = 0; k < 8; k++)
                        {
                            int cx = (x + k) >> 1;
                            yBuf[k] = yRow[x + k];
                            uBuf[k] = uRow[cx];
                            vBuf[k] = vRow[cx];
                        }

                        var vy = (Vector256.Load(yBuf) - vYOff) * vYScale + vRound;
                        var vu = Vector256.Load(uBuf) - v128;
                        var vv = Vector256.Load(vBuf) - v128;

                        var vr = (vy + vv * vRv) >> 14;
                        var vg = (vy + vu * vGu + vv * vGv) >> 14;
                        var vb = (vy + vu * vBu) >> 14;

                        Vector256.Min(Vector256.Max(vr, vZero), v255).Store(rOut);
                        Vector256.Min(Vector256.Max(vg, vZero), v255).Store(gOut);
                        Vector256.Min(Vector256.Max(vb, vZero), v255).Store(bOut);

                        byte* dst = rgbRow + x * 3;
                        for (int k = 0; k < 8; k++)
                        {
                            dst[k * 3] = (byte)rOut[k];
                            dst[k * 3 + 1] = (byte)gOut[k];
                            dst[k * 3 + 2] = (byte)bOut[k];
                        }
                    }
                }
                else if (AdvSimd.IsSupported && width >= 4)
                {
                    var vYScale = Vector128.Create(c.YScale);
                    var vYOff = Vector128.Create(c.YOff);
                    var v128 = Vector128.Create(128);
                    var vRv = Vector128.Create(c.Rv);
                    var vGu = Vector128.Create(c.Gu);
                    var vGv = Vector128.Create(c.Gv);
                    var vBu = Vector128.Create(c.Bu);
                    var vRound = Vector128.Create(8192);
                    var vZero = Vector128<int>.Zero;
                    var v255 = Vector128.Create(255);

                    for (; x <= width - 4; x += 4)
                    {
                        for (int k = 0; k < 4; k++)
                        {
                            int cx = (x + k) >> 1;
                            yBuf[k] = yRow[x + k];
                            uBuf[k] = uRow[cx];
                            vBuf[k] = vRow[cx];
                        }

                        var vy = AdvSimd.Add(AdvSimd.Multiply(AdvSimd.Subtract(Vector128.Load(yBuf), vYOff), vYScale), vRound);
                        var vu = AdvSimd.Subtract(Vector128.Load(uBuf), v128);
                        var vv = AdvSimd.Subtract(Vector128.Load(vBuf), v128);

                        var vr = AdvSimd.ShiftRightArithmetic(AdvSimd.Add(vy, AdvSimd.Multiply(vv, vRv)), 14);
                        var vg = AdvSimd.ShiftRightArithmetic(AdvSimd.Add(AdvSimd.Add(vy, AdvSimd.Multiply(vu, vGu)), AdvSimd.Multiply(vv, vGv)), 14);
                        var vb = AdvSimd.ShiftRightArithmetic(AdvSimd.Add(vy, AdvSimd.Multiply(vu, vBu)), 14);

                        AdvSimd.Min(AdvSimd.Max(vr, vZero), v255).Store(rOut);
                        AdvSimd.Min(AdvSimd.Max(vg, vZero), v255).Store(gOut);
                        AdvSimd.Min(AdvSimd.Max(vb, vZero), v255).Store(bOut);

                        byte* dst = rgbRow + x * 3;
                        for (int k = 0; k < 4; k++)
                        {
                            dst[k * 3] = (byte)rOut[k];
                            dst[k * 3 + 1] = (byte)gOut[k];
                            dst[k * 3 + 2] = (byte)bOut[k];
                        }
                    }
                }

                for (; x < width; x++)
                {
                    int cx = x >> 1;
                    int yv = (yRow[x] - c.YOff) * c.YScale + 8192;
                    int uv = uRow[cx] - 128;
                    int vv = vRow[cx] - 128;

                    int r = (yv + vv * c.Rv) >> 14;
                    int g = (yv + uv * c.Gu + vv * c.Gv) >> 14;
                    int b = (yv + uv * c.Bu) >> 14;

                    int o = x * 3;
                    rgbRow[o] = (byte)Math.Clamp(r, 0, 255);
                    rgbRow[o + 1] = (byte)Math.Clamp(g, 0, 255);
                    rgbRow[o + 2] = (byte)Math.Clamp(b, 0, 255);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Zero-Alloc Separable SIMD Resizing (Bilinear, Antialiased Bicubic, Lanczos-3)
    // -------------------------------------------------------------------------

    /// <summary>
    /// Resizes packed RGB/RGBA image data using separable bilinear resampling with SIMD acceleration.
    /// </summary>
    public static void ResizeBilinear(
        ReadOnlySpan<byte> src, int srcWidth, int srcHeight, int channels,
        Span<byte> dst, int dstWidth, int dstHeight)
        => ResizeSeparable(src, srcWidth, srcHeight, channels, dst, dstWidth, dstHeight, ResizeKernel.Bilinear);

    /// <summary>
    /// Resizes packed RGB/RGBA image data using antialiased Catmull-Rom bicubic (a = -0.5, Pillow-compatible)
    /// separable resampling with AVX-512/AVX2 SIMD acceleration.
    /// </summary>
    public static void ResizeBicubic(
        ReadOnlySpan<byte> src, int srcWidth, int srcHeight, int channels,
        Span<byte> dst, int dstWidth, int dstHeight)
        => ResizeSeparable(src, srcWidth, srcHeight, channels, dst, dstWidth, dstHeight, ResizeKernel.Bicubic);

    /// <summary>
    /// Resizes packed RGB/RGBA image data using antialiased 3-lobe Lanczos windowed-sinc
    /// separable resampling with AVX-512/AVX2 SIMD acceleration.
    /// </summary>
    public static void ResizeLanczos3(
        ReadOnlySpan<byte> src, int srcWidth, int srcHeight, int channels,
        Span<byte> dst, int dstWidth, int dstHeight)
        => ResizeSeparable(src, srcWidth, srcHeight, channels, dst, dstWidth, dstHeight, ResizeKernel.Lanczos3);

    /// <summary>
    /// Resizes packed image data into a float32 HWC buffer with per-channel affine normalization
    /// (<c>dst = pixel * scale + bias</c>). Used by VisionPreprocessor for zero-aliasing VLM preprocessing.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ResizeAndNormalizeRgbToFloatHwc(
        ReadOnlySpan<byte> src, int srcWidth, int srcHeight, int srcChannels,
        Span<float> dstFloatRgb, int dstWidth, int dstHeight,
        float scaleR, float scaleG, float scaleB,
        float biasR, float biasG, float biasB,
        ResizeKernel kernel = ResizeKernel.Bicubic)
    {
        if (srcWidth <= 0 || srcHeight <= 0 || dstWidth <= 0 || dstHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(srcWidth), "Dimensions must be positive.");
        if (srcChannels < 3 || srcChannels > 4)
            throw new ArgumentOutOfRangeException(nameof(srcChannels), "Source channels must be 3 (RGB) or 4 (RGBA).");
        if (src.Length < checked(srcWidth * srcHeight * srcChannels))
            throw new ArgumentException("Source buffer too small.", nameof(src));
        if (dstFloatRgb.Length < checked(dstWidth * dstHeight * 3))
            throw new ArgumentException("Destination float buffer too small.", nameof(dstFloatRgb));

        int hMaxTaps = ComputeMaxTaps(srcWidth, dstWidth, kernel);
        int vMaxTaps = ComputeMaxTaps(srcHeight, dstHeight, kernel);

        int[] hStarts = ArrayPool<int>.Shared.Rent(dstWidth);
        int[] hCounts = ArrayPool<int>.Shared.Rent(dstWidth);
        float[] hWeights = ArrayPool<float>.Shared.Rent(dstWidth * hMaxTaps);
        int[] vStarts = ArrayPool<int>.Shared.Rent(dstHeight);
        int[] vCounts = ArrayPool<int>.Shared.Rent(dstHeight);
        float[] vWeights = ArrayPool<float>.Shared.Rent(dstHeight * vMaxTaps);
        float[] tmpRowBuf = ArrayPool<float>.Shared.Rent(checked(srcHeight * dstWidth * 3));

        try
        {
            BuildFilterTable(srcWidth, dstWidth, kernel, hMaxTaps, hStarts, hCounts, hWeights);
            BuildFilterTable(srcHeight, dstHeight, kernel, vMaxTaps, vStarts, vCounts, vWeights);

            int rowFloats = dstWidth * 3;
            fixed (byte* pSrc = src)
            fixed (float* pTmp = tmpRowBuf)
            fixed (float* pDst = dstFloatRgb)
            fixed (int* pHs = hStarts, pHc = hCounts, pVs = vStarts, pVc = vCounts)
            fixed (float* pHw = hWeights, pVw = vWeights)
            {
                // Pass 1: Horizontal filter (src uint8 -> tmp float32 RGB)
                for (int y = 0; y < srcHeight; y++)
                {
                    byte* sRow = pSrc + (nint)y * srcWidth * srcChannels;
                    float* tRow = pTmp + (nint)y * rowFloats;
                    for (int x = 0; x < dstWidth; x++)
                    {
                        int x0 = pHs[x];
                        int n = pHc[x];
                        float* w = pHw + (nint)x * hMaxTaps;
                        float r = 0f, g = 0f, b = 0f;
                        for (int t = 0; t < n; t++)
                        {
                            float wt = w[t];
                            byte* px = sRow + (x0 + t) * srcChannels;
                            r = MathF.FusedMultiplyAdd(px[0], wt, r);
                            g = MathF.FusedMultiplyAdd(px[1], wt, g);
                            b = MathF.FusedMultiplyAdd(px[2], wt, b);
                        }
                        tRow[x * 3] = r;
                        tRow[x * 3 + 1] = g;
                        tRow[x * 3 + 2] = b;
                    }
                }

                // Pass 2: Vertical SIMD FMA + clamp [0,255] + affine normalize
                for (int y = 0; y < dstHeight; y++)
                {
                    int y0 = pVs[y];
                    int n = pVc[y];
                    float* w = pVw + (nint)y * vMaxTaps;
                    float* dRow = pDst + (nint)y * rowFloats;
                    VerticalAccumulateSimd(pTmp, dRow, rowFloats, y0, n, w);

                    // Clamp to [0, 255] (prevents bicubic/Lanczos ringing overshoot) and apply affine norm
                    for (int x = 0; x < dstWidth; x++)
                    {
                        int o = x * 3;
                        float r = Math.Clamp(dRow[o], 0f, 255f);
                        float g = Math.Clamp(dRow[o + 1], 0f, 255f);
                        float b = Math.Clamp(dRow[o + 2], 0f, 255f);
                        dRow[o] = r * scaleR + biasR;
                        dRow[o + 1] = g * scaleG + biasG;
                        dRow[o + 2] = b * scaleB + biasB;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(hStarts);
            ArrayPool<int>.Shared.Return(hCounts);
            ArrayPool<float>.Shared.Return(hWeights);
            ArrayPool<int>.Shared.Return(vStarts);
            ArrayPool<int>.Shared.Return(vCounts);
            ArrayPool<float>.Shared.Return(vWeights);
            ArrayPool<float>.Shared.Return(tmpRowBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ResizeSeparable(
        ReadOnlySpan<byte> src, int srcWidth, int srcHeight, int channels,
        Span<byte> dst, int dstWidth, int dstHeight, ResizeKernel kernel)
    {
        if (srcWidth <= 0 || srcHeight <= 0 || dstWidth <= 0 || dstHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(srcWidth), "Dimensions must be positive.");
        if (channels < 1 || channels > 4)
            throw new ArgumentOutOfRangeException(nameof(channels), "Channels must be between 1 and 4.");
        if (src.Length < checked(srcWidth * srcHeight * channels))
            throw new ArgumentException("Source buffer too small.", nameof(src));
        if (dst.Length < checked(dstWidth * dstHeight * channels))
            throw new ArgumentException("Destination buffer too small.", nameof(dst));

        if (srcWidth == dstWidth && srcHeight == dstHeight)
        {
            src.Slice(0, dstWidth * dstHeight * channels).CopyTo(dst);
            return;
        }

        int hMaxTaps = ComputeMaxTaps(srcWidth, dstWidth, kernel);
        int vMaxTaps = ComputeMaxTaps(srcHeight, dstHeight, kernel);
        int rowFloats = dstWidth * channels;

        int[] hStarts = ArrayPool<int>.Shared.Rent(dstWidth);
        int[] hCounts = ArrayPool<int>.Shared.Rent(dstWidth);
        float[] hWeights = ArrayPool<float>.Shared.Rent(dstWidth * hMaxTaps);
        int[] vStarts = ArrayPool<int>.Shared.Rent(dstHeight);
        int[] vCounts = ArrayPool<int>.Shared.Rent(dstHeight);
        float[] vWeights = ArrayPool<float>.Shared.Rent(dstHeight * vMaxTaps);
        float[] tmpBuf = ArrayPool<float>.Shared.Rent(checked(srcHeight * rowFloats));
        float[] rowOutBuf = ArrayPool<float>.Shared.Rent(rowFloats);

        try
        {
            BuildFilterTable(srcWidth, dstWidth, kernel, hMaxTaps, hStarts, hCounts, hWeights);
            BuildFilterTable(srcHeight, dstHeight, kernel, vMaxTaps, vStarts, vCounts, vWeights);

            fixed (byte* pSrc = src, pDst = dst)
            fixed (float* pTmp = tmpBuf, pRowOut = rowOutBuf, pHw = hWeights, pVw = vWeights)
            fixed (int* pHs = hStarts, pHc = hCounts, pVs = vStarts, pVc = vCounts)
            {
                // Horizontal pass
                for (int y = 0; y < srcHeight; y++)
                {
                    byte* sRow = pSrc + (nint)y * srcWidth * channels;
                    float* tRow = pTmp + (nint)y * rowFloats;
                    for (int x = 0; x < dstWidth; x++)
                    {
                        int x0 = pHs[x];
                        int n = pHc[x];
                        float* w = pHw + (nint)x * hMaxTaps;
                        if (channels == 3)
                        {
                            float r = 0f, g = 0f, b = 0f;
                            for (int t = 0; t < n; t++)
                            {
                                float wt = w[t];
                                byte* px = sRow + (x0 + t) * 3;
                                r = MathF.FusedMultiplyAdd(px[0], wt, r);
                                g = MathF.FusedMultiplyAdd(px[1], wt, g);
                                b = MathF.FusedMultiplyAdd(px[2], wt, b);
                            }
                            tRow[x * 3] = r;
                            tRow[x * 3 + 1] = g;
                            tRow[x * 3 + 2] = b;
                        }
                        else if (channels == 4)
                        {
                            float c0 = 0f, c1 = 0f, c2 = 0f, c3 = 0f;
                            for (int t = 0; t < n; t++)
                            {
                                float wt = w[t];
                                byte* px = sRow + ((x0 + t) << 2);
                                c0 = MathF.FusedMultiplyAdd(px[0], wt, c0);
                                c1 = MathF.FusedMultiplyAdd(px[1], wt, c1);
                                c2 = MathF.FusedMultiplyAdd(px[2], wt, c2);
                                c3 = MathF.FusedMultiplyAdd(px[3], wt, c3);
                            }
                            int o = x << 2;
                            tRow[o] = c0; tRow[o + 1] = c1; tRow[o + 2] = c2; tRow[o + 3] = c3;
                        }
                        else
                        {
                            for (int ch = 0; ch < channels; ch++)
                            {
                                float acc = 0f;
                                for (int t = 0; t < n; t++)
                                {
                                    acc = MathF.FusedMultiplyAdd(sRow[(x0 + t) * channels + ch], w[t], acc);
                                }
                                tRow[x * channels + ch] = acc;
                            }
                        }
                    }
                }

                // Vertical pass with SIMD FMA + float-to-byte rounding
                for (int y = 0; y < dstHeight; y++)
                {
                    int y0 = pVs[y];
                    int n = pVc[y];
                    float* w = pVw + (nint)y * vMaxTaps;
                    VerticalAccumulateSimd(pTmp, pRowOut, rowFloats, y0, n, w);
                    ClampFloatRowToBytes(pRowOut, pDst + (nint)y * rowFloats, rowFloats);
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(hStarts);
            ArrayPool<int>.Shared.Return(hCounts);
            ArrayPool<float>.Shared.Return(hWeights);
            ArrayPool<int>.Shared.Return(vStarts);
            ArrayPool<int>.Shared.Return(vCounts);
            ArrayPool<float>.Shared.Return(vWeights);
            ArrayPool<float>.Shared.Return(tmpBuf);
            ArrayPool<float>.Shared.Return(rowOutBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void VerticalAccumulateSimd(float* pTmp, float* pOut, int rowFloats, int y0, int tapCount, float* weights)
    {
        float w0 = weights[0];
        float* src0 = pTmp + (nint)y0 * rowFloats;
        int i = 0;

        if (Vector512.IsHardwareAccelerated && rowFloats >= 16)
        {
            var vw0 = Vector512.Create(w0);
            for (; i <= rowFloats - 16; i += 16)
            {
                var acc = Vector512.Load(src0 + i) * vw0;
                for (int t = 1; t < tapCount; t++)
                {
                    acc = Vector512.FusedMultiplyAdd(
                        Vector512.Load(pTmp + (nint)(y0 + t) * rowFloats + i),
                        Vector512.Create(weights[t]),
                        acc);
                }
                acc.Store(pOut + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= rowFloats - 8)
        {
            var vw0 = Vector256.Create(w0);
            for (; i <= rowFloats - 8; i += 8)
            {
                var acc = Vector256.Load(src0 + i) * vw0;
                for (int t = 1; t < tapCount; t++)
                {
                    acc = Vector256.FusedMultiplyAdd(
                        Vector256.Load(pTmp + (nint)(y0 + t) * rowFloats + i),
                        Vector256.Create(weights[t]),
                        acc);
                }
                acc.Store(pOut + i);
            }
        }
        if (AdvSimd.IsSupported && i <= rowFloats - 4)
        {
            var vw0 = Vector128.Create(w0);
            for (; i <= rowFloats - 4; i += 4)
            {
                var acc = AdvSimd.Multiply(Vector128.Load(src0 + i), vw0);
                for (int t = 1; t < tapCount; t++)
                {
                    acc = AdvSimd.FusedMultiplyAdd(
                        acc,
                        Vector128.Load(pTmp + (nint)(y0 + t) * rowFloats + i),
                        Vector128.Create(weights[t]));
                }
                acc.Store(pOut + i);
            }
        }
        for (; i < rowFloats; i++)
        {
            float acc = src0[i] * w0;
            for (int t = 1; t < tapCount; t++)
            {
                acc = MathF.FusedMultiplyAdd(pTmp[(nint)(y0 + t) * rowFloats + i], weights[t], acc);
            }
            pOut[i] = acc;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ClampFloatRowToBytes(float* src, byte* dst, int count)
    {
        int i = 0;
        int* tmp = stackalloc int[16];
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            var vZero = Vector512<float>.Zero;
            var v255 = Vector512.Create(255f);
            var vHalf = Vector512.Create(0.5f);
            for (; i <= count - 16; i += 16)
            {
                var v = Vector512.Min(Vector512.Max(Vector512.Load(src + i), vZero), v255) + vHalf;
                Vector512.ConvertToInt32(v).Store(tmp);
                for (int k = 0; k < 16; k++) dst[i + k] = (byte)tmp[k];
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            var vZero = Vector256<float>.Zero;
            var v255 = Vector256.Create(255f);
            var vHalf = Vector256.Create(0.5f);
            for (; i <= count - 8; i += 8)
            {
                var v = Vector256.Min(Vector256.Max(Vector256.Load(src + i), vZero), v255) + vHalf;
                Vector256.ConvertToInt32(v).Store(tmp);
                for (int k = 0; k < 8; k++) dst[i + k] = (byte)tmp[k];
            }
        }
        if (AdvSimd.IsSupported && i <= count - 4)
        {
            var vZero = Vector128<float>.Zero;
            var v255 = Vector128.Create(255f);
            var vHalf = Vector128.Create(0.5f);
            for (; i <= count - 4; i += 4)
            {
                var v = AdvSimd.Add(AdvSimd.Min(AdvSimd.Max(Vector128.Load(src + i), vZero), v255), vHalf);
                AdvSimd.ConvertToInt32RoundToZero(v).Store(tmp);
                for (int k = 0; k < 4; k++) dst[i + k] = (byte)tmp[k];
            }
        }
        for (; i < count; i++)
        {
            float v = Math.Clamp(src[i], 0f, 255f);
            dst[i] = (byte)(int)(v + 0.5f);
        }
    }

    private static int ComputeMaxTaps(int inSize, int outSize, ResizeKernel kernel)
    {
        double radius = kernel switch
        {
            ResizeKernel.Bilinear => 1.0,
            ResizeKernel.Bicubic => 2.0,
            _ => 3.0
        };
        double scale = (double)inSize / outSize;
        double filterScale = Math.Max(scale, 1.0);
        return Math.Min(inSize, (int)Math.Ceiling(2.0 * radius * filterScale) + 2);
    }

    private static void BuildFilterTable(
        int inSize, int outSize, ResizeKernel kernel, int maxTaps,
        int[] starts, int[] counts, float[] weights)
    {
        double radius = kernel switch
        {
            ResizeKernel.Bilinear => 1.0,
            ResizeKernel.Bicubic => 2.0,
            _ => 3.0
        };
        double scale = (double)inSize / outSize;
        double filterScale = Math.Max(scale, 1.0);
        double support = radius * filterScale;

        for (int i = 0; i < outSize; i++)
        {
            double center = (i + 0.5) * scale;
            int xmin = Math.Max(0, (int)Math.Floor(center - support + 0.5));
            int xmax = Math.Min(inSize, (int)Math.Ceiling(center + support + 0.5));
            int n = Math.Clamp(xmax - xmin, 1, maxTaps);
            if (xmin + n > inSize) xmin = Math.Max(0, inSize - n);

            starts[i] = xmin;
            counts[i] = n;
            int wOff = i * maxTaps;

            double sum = 0.0;
            for (int j = 0; j < n; j++)
            {
                double x = (j + xmin - center + 0.5) / filterScale;
                double wt = EvaluateKernel(x, kernel);
                weights[wOff + j] = (float)wt;
                sum += wt;
            }

            if (Math.Abs(sum) > 1e-12)
            {
                float inv = (float)(1.0 / sum);
                for (int j = 0; j < n; j++) weights[wOff + j] *= inv;
            }
            else
            {
                // Fallback to nearest pixel if center fell exactly between samples
                int nearest = Math.Clamp((int)Math.Floor(center), 0, inSize - 1);
                starts[i] = nearest;
                counts[i] = 1;
                weights[wOff] = 1.0f;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double EvaluateKernel(double x, ResizeKernel kernel)
    {
        x = Math.Abs(x);
        switch (kernel)
        {
            case ResizeKernel.Bilinear:
                return x < 1.0 ? 1.0 - x : 0.0;
            case ResizeKernel.Bicubic:
            {
                const double a = -0.5;
                if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
                if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
                return 0.0;
            }
            default: // Lanczos3
            {
                if (x < 1e-8) return 1.0;
                if (x >= 3.0) return 0.0;
                double px = Math.PI * x;
                double px3 = px / 3.0;
                return (Math.Sin(px) / px) * (Math.Sin(px3) / px3);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Planar Float32 CHW <-> Packed RGB24/RGBA32 (Zero-Alloc AVX-512/AVX2)
    // -------------------------------------------------------------------------

    /// <summary>
    /// Converts packed 24-bit RGB or 32-bit RGBA bytes into planar float32 CHW [3, H, W]
    /// with per-channel affine normalization (<c>dst = byte * scale + bias</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RgbToPlanarFloatChw(
        ReadOnlySpan<byte> srcPixels,
        int width,
        int height,
        int channels,
        Span<float> dstChw,
        float scaleR = 1.0f / 255.0f,
        float scaleG = 1.0f / 255.0f,
        float scaleB = 1.0f / 255.0f,
        float biasR = 0.0f,
        float biasG = 0.0f,
        float biasB = 0.0f)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (channels != 3 && channels != 4) throw new ArgumentOutOfRangeException(nameof(channels), "Channels must be 3 or 4.");
        int spatial = checked(width * height);
        if (srcPixels.Length < checked(spatial * channels)) throw new ArgumentException("Source pixel buffer too small.", nameof(srcPixels));
        if (dstChw.Length < checked(spatial * 3)) throw new ArgumentException("Destination CHW buffer too small.", nameof(dstChw));

        int* rInt = stackalloc int[16];
        int* gInt = stackalloc int[16];
        int* bInt = stackalloc int[16];

        fixed (byte* pSrc = srcPixels)
        fixed (float* pDst = dstChw)
        {
            float* dstR = pDst;
            float* dstG = pDst + spatial;
            float* dstB = pDst + (nint)spatial * 2;
            int s = 0;

            if (Vector512.IsHardwareAccelerated && spatial >= 16)
            {
                var vSr = Vector512.Create(scaleR); var vBr = Vector512.Create(biasR);
                var vSg = Vector512.Create(scaleG); var vBg = Vector512.Create(biasG);
                var vSb = Vector512.Create(scaleB); var vBb = Vector512.Create(biasB);

                for (; s <= spatial - 16; s += 16)
                {
                    byte* p = pSrc + (nint)s * channels;
                    for (int k = 0; k < 16; k++)
                    {
                        rInt[k] = p[k * channels];
                        gInt[k] = p[k * channels + 1];
                        bInt[k] = p[k * channels + 2];
                    }
                    Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(Vector512.Load(rInt)), vSr, vBr).Store(dstR + s);
                    Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(Vector512.Load(gInt)), vSg, vBg).Store(dstG + s);
                    Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(Vector512.Load(bInt)), vSb, vBb).Store(dstB + s);
                }
            }
            if (Vector256.IsHardwareAccelerated && s <= spatial - 8)
            {
                var vSr = Vector256.Create(scaleR); var vBr = Vector256.Create(biasR);
                var vSg = Vector256.Create(scaleG); var vBg = Vector256.Create(biasG);
                var vSb = Vector256.Create(scaleB); var vBb = Vector256.Create(biasB);

                for (; s <= spatial - 8; s += 8)
                {
                    byte* p = pSrc + (nint)s * channels;
                    for (int k = 0; k < 8; k++)
                    {
                        rInt[k] = p[k * channels];
                        gInt[k] = p[k * channels + 1];
                        bInt[k] = p[k * channels + 2];
                    }
                    Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(Vector256.Load(rInt)), vSr, vBr).Store(dstR + s);
                    Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(Vector256.Load(gInt)), vSg, vBg).Store(dstG + s);
                    Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(Vector256.Load(bInt)), vSb, vBb).Store(dstB + s);
                }
            }
            if (AdvSimd.IsSupported && s <= spatial - 4)
            {
                var vSr = Vector128.Create(scaleR); var vBr = Vector128.Create(biasR);
                var vSg = Vector128.Create(scaleG); var vBg = Vector128.Create(biasG);
                var vSb = Vector128.Create(scaleB); var vBb = Vector128.Create(biasB);

                for (; s <= spatial - 4; s += 4)
                {
                    byte* p = pSrc + (nint)s * channels;
                    for (int k = 0; k < 4; k++)
                    {
                        rInt[k] = p[k * channels];
                        gInt[k] = p[k * channels + 1];
                        bInt[k] = p[k * channels + 2];
                    }
                    AdvSimd.FusedMultiplyAdd(vBr, AdvSimd.ConvertToSingle(Vector128.Load(rInt)), vSr).Store(dstR + s);
                    AdvSimd.FusedMultiplyAdd(vBg, AdvSimd.ConvertToSingle(Vector128.Load(gInt)), vSg).Store(dstG + s);
                    AdvSimd.FusedMultiplyAdd(vBb, AdvSimd.ConvertToSingle(Vector128.Load(bInt)), vSb).Store(dstB + s);
                }
            }
            for (; s < spatial; s++)
            {
                byte* p = pSrc + (nint)s * channels;
                dstR[s] = p[0] * scaleR + biasR;
                dstG[s] = p[1] * scaleG + biasG;
                dstB[s] = p[2] * scaleB + biasB;
            }
        }
    }

    /// <summary>
    /// Converts planar float32 CHW [3, H, W] into packed 24-bit RGB with affine mapping
    /// (<c>byte = clamp(val * scale + bias, 0, 255)</c>; default maps [-1, 1] -> [0, 255]).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PlanarFloatChwToRgb(
        ReadOnlySpan<float> srcChw,
        int width,
        int height,
        Span<byte> dstRgb,
        float scale = 127.5f,
        float bias = 127.5f)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        int spatial = checked(width * height);
        if (srcChw.Length < checked(spatial * 3)) throw new ArgumentException("Source CHW buffer too small.", nameof(srcChw));
        if (dstRgb.Length < checked(spatial * 3)) throw new ArgumentException("Destination RGB buffer too small.", nameof(dstRgb));

        int* rOut = stackalloc int[16];
        int* gOut = stackalloc int[16];
        int* bOut = stackalloc int[16];

        fixed (float* pSrc = srcChw)
        fixed (byte* pDst = dstRgb)
        {
            float* srcR = pSrc;
            float* srcG = pSrc + spatial;
            float* srcB = pSrc + (nint)spatial * 2;
            int s = 0;

            if (Vector512.IsHardwareAccelerated && spatial >= 16)
            {
                var vScale = Vector512.Create(scale);
                var vBias = Vector512.Create(bias);
                var vZero = Vector512<float>.Zero;
                var v255 = Vector512.Create(255.0f);
                var vHalf = Vector512.Create(0.5f);

                for (; s <= spatial - 16; s += 16)
                {
                    var vr = Vector512.Min(Vector512.Max(Vector512.FusedMultiplyAdd(Vector512.Load(srcR + s), vScale, vBias), vZero), v255) + vHalf;
                    var vg = Vector512.Min(Vector512.Max(Vector512.FusedMultiplyAdd(Vector512.Load(srcG + s), vScale, vBias), vZero), v255) + vHalf;
                    var vb = Vector512.Min(Vector512.Max(Vector512.FusedMultiplyAdd(Vector512.Load(srcB + s), vScale, vBias), vZero), v255) + vHalf;

                    Vector512.ConvertToInt32(vr).Store(rOut);
                    Vector512.ConvertToInt32(vg).Store(gOut);
                    Vector512.ConvertToInt32(vb).Store(bOut);

                    byte* dst = pDst + (nint)s * 3;
                    for (int k = 0; k < 16; k++)
                    {
                        dst[k * 3] = (byte)rOut[k];
                        dst[k * 3 + 1] = (byte)gOut[k];
                        dst[k * 3 + 2] = (byte)bOut[k];
                    }
                }
            }
            if (Vector256.IsHardwareAccelerated && s <= spatial - 8)
            {
                var vScale = Vector256.Create(scale);
                var vBias = Vector256.Create(bias);
                var vZero = Vector256<float>.Zero;
                var v255 = Vector256.Create(255.0f);
                var vHalf = Vector256.Create(0.5f);

                for (; s <= spatial - 8; s += 8)
                {
                    var vr = Vector256.Min(Vector256.Max(Vector256.FusedMultiplyAdd(Vector256.Load(srcR + s), vScale, vBias), vZero), v255) + vHalf;
                    var vg = Vector256.Min(Vector256.Max(Vector256.FusedMultiplyAdd(Vector256.Load(srcG + s), vScale, vBias), vZero), v255) + vHalf;
                    var vb = Vector256.Min(Vector256.Max(Vector256.FusedMultiplyAdd(Vector256.Load(srcB + s), vScale, vBias), vZero), v255) + vHalf;

                    Vector256.ConvertToInt32(vr).Store(rOut);
                    Vector256.ConvertToInt32(vg).Store(gOut);
                    Vector256.ConvertToInt32(vb).Store(bOut);

                    byte* dst = pDst + (nint)s * 3;
                    for (int k = 0; k < 8; k++)
                    {
                        dst[k * 3] = (byte)rOut[k];
                        dst[k * 3 + 1] = (byte)gOut[k];
                        dst[k * 3 + 2] = (byte)bOut[k];
                    }
                }
            }
            if (AdvSimd.IsSupported && s <= spatial - 4)
            {
                var vScale = Vector128.Create(scale);
                var vBias = Vector128.Create(bias);
                var vZero = Vector128<float>.Zero;
                var v255 = Vector128.Create(255.0f);
                var vHalf = Vector128.Create(0.5f);

                for (; s <= spatial - 4; s += 4)
                {
                    var vr = AdvSimd.Add(AdvSimd.Min(AdvSimd.Max(AdvSimd.FusedMultiplyAdd(vBias, Vector128.Load(srcR + s), vScale), vZero), v255), vHalf);
                    var vg = AdvSimd.Add(AdvSimd.Min(AdvSimd.Max(AdvSimd.FusedMultiplyAdd(vBias, Vector128.Load(srcG + s), vScale), vZero), v255), vHalf);
                    var vb = AdvSimd.Add(AdvSimd.Min(AdvSimd.Max(AdvSimd.FusedMultiplyAdd(vBias, Vector128.Load(srcB + s), vScale), vZero), v255), vHalf);

                    AdvSimd.ConvertToInt32RoundToZero(vr).Store(rOut);
                    AdvSimd.ConvertToInt32RoundToZero(vg).Store(gOut);
                    AdvSimd.ConvertToInt32RoundToZero(vb).Store(bOut);

                    byte* dst = pDst + (nint)s * 3;
                    for (int k = 0; k < 4; k++)
                    {
                        dst[k * 3] = (byte)rOut[k];
                        dst[k * 3 + 1] = (byte)gOut[k];
                        dst[k * 3 + 2] = (byte)bOut[k];
                    }
                }
            }
            for (; s < spatial; s++)
            {
                float r = Math.Clamp(srcR[s] * scale + bias, 0f, 255f);
                float g = Math.Clamp(srcG[s] * scale + bias, 0f, 255f);
                float b = Math.Clamp(srcB[s] * scale + bias, 0f, 255f);
                byte* dst = pDst + (nint)s * 3;
                dst[0] = (byte)(int)(r + 0.5f);
                dst[1] = (byte)(int)(g + 0.5f);
                dst[2] = (byte)(int)(b + 0.5f);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Zero-Alloc SIMD Catmull-Rom Temporal Frame Blending
    // -------------------------------------------------------------------------

    /// <summary>
    /// Interpolates four consecutive byte frames using C^1 Catmull-Rom cubic spline weights
    /// with AVX-512/AVX2 vectorization and zero GC allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BlendFramesCatmullRom(
        ReadOnlySpan<byte> frame0,
        ReadOnlySpan<byte> frame1,
        ReadOnlySpan<byte> frame2,
        ReadOnlySpan<byte> frame3,
        float frac,
        Span<byte> dst)
    {
        int len = dst.Length;
        if (frame0.Length < len || frame1.Length < len || frame2.Length < len || frame3.Length < len)
            throw new ArgumentException("Source frame buffers must be at least as large as destination buffer.");

        float f = Math.Clamp(frac, 0f, 1f);
        float f2 = f * f;
        float f3 = f2 * f;

        float w0 = 0.5f * (-f + 2.0f * f2 - f3);
        float w1 = 0.5f * (2.0f - 5.0f * f2 + 3.0f * f3);
        float w2 = 0.5f * (f + 4.0f * f2 - 3.0f * f3);
        float w3 = 0.5f * (-f2 + f3);

        int* tmpOut = stackalloc int[16];

        fixed (byte* p0 = frame0, p1 = frame1, p2 = frame2, p3 = frame3, pDst = dst)
        {
            int i = 0;

            if (Vector512.IsHardwareAccelerated && len >= 16)
            {
                var vw0 = Vector512.Create(w0);
                var vw1 = Vector512.Create(w1);
                var vw2 = Vector512.Create(w2);
                var vw3 = Vector512.Create(w3);
                var vZero = Vector512<float>.Zero;
                var v255 = Vector512.Create(255.0f);
                var vHalf = Vector512.Create(0.5f);

                for (; i <= len - 16; i += 16)
                {
                    var v0 = Vector512.ConvertToSingle(WidenByte16ToInt512(p0 + i));
                    var v1 = Vector512.ConvertToSingle(WidenByte16ToInt512(p1 + i));
                    var v2 = Vector512.ConvertToSingle(WidenByte16ToInt512(p2 + i));
                    var v3 = Vector512.ConvertToSingle(WidenByte16ToInt512(p3 + i));

                    var acc = v0 * vw0;
                    acc = Vector512.FusedMultiplyAdd(v1, vw1, acc);
                    acc = Vector512.FusedMultiplyAdd(v2, vw2, acc);
                    acc = Vector512.FusedMultiplyAdd(v3, vw3, acc);

                    acc = Vector512.Min(Vector512.Max(acc, vZero), v255) + vHalf;
                    Vector512.ConvertToInt32(acc).Store(tmpOut);
                    for (int k = 0; k < 16; k++) pDst[i + k] = (byte)tmpOut[k];
                }
            }
            if (Vector256.IsHardwareAccelerated && i <= len - 8)
            {
                var vw0 = Vector256.Create(w0);
                var vw1 = Vector256.Create(w1);
                var vw2 = Vector256.Create(w2);
                var vw3 = Vector256.Create(w3);
                var vZero = Vector256<float>.Zero;
                var v255 = Vector256.Create(255.0f);
                var vHalf = Vector256.Create(0.5f);

                for (; i <= len - 8; i += 8)
                {
                    var v0 = Vector256.ConvertToSingle(WidenByte8ToInt256(p0 + i));
                    var v1 = Vector256.ConvertToSingle(WidenByte8ToInt256(p1 + i));
                    var v2 = Vector256.ConvertToSingle(WidenByte8ToInt256(p2 + i));
                    var v3 = Vector256.ConvertToSingle(WidenByte8ToInt256(p3 + i));

                    var acc = v0 * vw0;
                    acc = Vector256.FusedMultiplyAdd(v1, vw1, acc);
                    acc = Vector256.FusedMultiplyAdd(v2, vw2, acc);
                    acc = Vector256.FusedMultiplyAdd(v3, vw3, acc);

                    acc = Vector256.Min(Vector256.Max(acc, vZero), v255) + vHalf;
                    Vector256.ConvertToInt32(acc).Store(tmpOut);
                    for (int k = 0; k < 8; k++) pDst[i + k] = (byte)tmpOut[k];
                }
            }
            if (AdvSimd.IsSupported && i <= len - 4)
            {
                var vw0 = Vector128.Create(w0);
                var vw1 = Vector128.Create(w1);
                var vw2 = Vector128.Create(w2);
                var vw3 = Vector128.Create(w3);
                var vZero = Vector128<float>.Zero;
                var v255 = Vector128.Create(255.0f);
                var vHalf = Vector128.Create(0.5f);

                for (; i <= len - 4; i += 4)
                {
                    var v0 = AdvSimd.ConvertToSingle(WidenByte4ToInt128(p0 + i));
                    var v1 = AdvSimd.ConvertToSingle(WidenByte4ToInt128(p1 + i));
                    var v2 = AdvSimd.ConvertToSingle(WidenByte4ToInt128(p2 + i));
                    var v3 = AdvSimd.ConvertToSingle(WidenByte4ToInt128(p3 + i));

                    var acc = AdvSimd.Multiply(v0, vw0);
                    acc = AdvSimd.FusedMultiplyAdd(acc, v1, vw1);
                    acc = AdvSimd.FusedMultiplyAdd(acc, v2, vw2);
                    acc = AdvSimd.FusedMultiplyAdd(acc, v3, vw3);

                    acc = AdvSimd.Add(AdvSimd.Min(AdvSimd.Max(acc, vZero), v255), vHalf);
                    AdvSimd.ConvertToInt32RoundToZero(acc).Store(tmpOut);
                    for (int k = 0; k < 4; k++) pDst[i + k] = (byte)tmpOut[k];
                }
            }
            for (; i < len; i++)
            {
                float val = w0 * p0[i] + w1 * p1[i] + w2 * p2[i] + w3 * p3[i];
                pDst[i] = (byte)Math.Clamp((int)MathF.Round(val), 0, 255);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> WidenByte16ToInt512(byte* ptr)
    {
        if (Avx512F.IsSupported)
        {
            return Avx512F.ConvertToVector512Int32(Vector128.Load(ptr));
        }
        var v16 = Vector128.Load(ptr);
        var (lo16, hi16) = Vector128.Widen(v16);
        var (a, b) = Vector128.Widen(lo16);
        var (c, d) = Vector128.Widen(hi16);
        return Vector512.Create(Vector256.Create(a, b), Vector256.Create(c, d)).AsInt32();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> WidenByte8ToInt256(byte* ptr)
    {
        if (Avx2.IsSupported)
        {
            return Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)ptr).AsByte());
        }
        return Vector256.Create(
            (int)ptr[0], ptr[1], ptr[2], ptr[3],
            ptr[4], ptr[5], ptr[6], ptr[7]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> WidenByte4ToInt128(byte* ptr)
    {
        return Vector128.Create((int)ptr[0], ptr[1], ptr[2], ptr[3]);
    }

    // -------------------------------------------------------------------------
    // Zero-Alloc SIMD VPSADBW Mean Absolute Difference (Motion Energy)
    // -------------------------------------------------------------------------

    /// <summary>
    /// Computes the exact normalized mean absolute difference in [0.0, 1.0] across every byte of
    /// two frame buffers using AVX-512BW / AVX2 / SSE2 <c>VPSADBW</c> hardware instructions.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float ComputeMeanAbsoluteDifference(ReadOnlySpan<byte> frameA, ReadOnlySpan<byte> frameB)
    {
        int len = Math.Min(frameA.Length, frameB.Length);
        if (len <= 0) return 0.0f;

        ulong totalDiff = 0;
        fixed (byte* pA = frameA, pB = frameB)
        {
            int i = 0;

            if (Avx512BW.IsSupported && len >= 64)
            {
                var acc = Vector512<ulong>.Zero;
                for (; i <= len - 64; i += 64)
                {
                    var va = Vector512.Load(pA + i);
                    var vb = Vector512.Load(pB + i);
                    acc += Avx512BW.SumAbsoluteDifferences(va, vb).AsUInt64();
                }
                totalDiff += Vector512.Sum(acc);
            }
            if (Avx2.IsSupported && i <= len - 32)
            {
                var acc = Vector256<ulong>.Zero;
                for (; i <= len - 32; i += 32)
                {
                    var va = Vector256.Load(pA + i);
                    var vb = Vector256.Load(pB + i);
                    acc += Avx2.SumAbsoluteDifferences(va, vb).AsUInt64();
                }
                totalDiff += Vector256.Sum(acc);
            }
            if (Sse2.IsSupported && i <= len - 16)
            {
                var acc = Vector128<ulong>.Zero;
                for (; i <= len - 16; i += 16)
                {
                    var va = Vector128.Load(pA + i);
                    var vb = Vector128.Load(pB + i);
                    acc += Sse2.SumAbsoluteDifferences(va, vb).AsUInt64();
                }
                totalDiff += acc.GetElement(0) + acc.GetElement(1);
            }
            if (AdvSimd.IsSupported && i <= len - 16)
            {
                var acc = Vector128<ulong>.Zero;
                for (; i <= len - 16; i += 16)
                {
                    var diff = AdvSimd.AbsoluteDifference(Vector128.Load(pA + i), Vector128.Load(pB + i));
                    var sum16 = AdvSimd.AddPairwiseWidening(diff);
                    var sum32 = AdvSimd.AddPairwiseWidening(sum16);
                    acc = AdvSimd.Add(acc, AdvSimd.AddPairwiseWidening(sum32));
                }
                totalDiff += acc.GetElement(0) + acc.GetElement(1);
            }
            for (; i < len; i++)
            {
                int d = pA[i] - pB[i];
                totalDiff += (ulong)(d < 0 ? -d : d);
            }
        }

        return (float)(totalDiff / (len * 255.0));
    }
}
