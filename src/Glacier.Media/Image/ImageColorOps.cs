namespace Glacier.Media.Image;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Hardware-accelerated SIMD color management, transfer functions (sRGB &lt;-&gt; Linear),
/// filmic HDR tone-mapping (ACES Narkowicz &amp; AgX), and Bayer ordered dithering (4x4 / 8x8).
/// </summary>
public static unsafe class ImageColorOps
{
    private static readonly float[] SrgbByteToLinearLut = BuildSrgbToLinearLut();

    internal static readonly float[] Bayer4x4 =
    [
         0f / 16f,  8f / 16f,  2f / 16f, 10f / 16f,
        12f / 16f,  4f / 16f, 14f / 16f,  6f / 16f,
         3f / 16f, 11f / 16f,  1f / 16f,  9f / 16f,
        15f / 16f,  7f / 16f, 13f / 16f,  5f / 16f
    ];

    private static readonly float[] Bayer8x8 = BuildBayer8x8();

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

    private static float[] BuildBayer8x8()
    {
        // Recursive Bayer expansion from 4x4 -> 8x8 normalized to [0, 63]/64
        var m = new float[64];
        for (int y = 0; y < 8; y++)
        {
            for (int x = 0; x < 8; x++)
            {
                int b4 = (int)(Bayer4x4[(y & 3) * 4 + (x & 3)] * 16f);
                int q = ((y >> 2) << 1) | (x >> 2);
                int qOff = q switch { 0 => 0, 1 => 2, 2 => 3, _ => 1 };
                m[y * 8 + x] = (b4 * 4 + qOff) / 64.0f;
            }
        }
        return m;
    }

    /// <summary>
    /// Converts IEC 61966-2-1 sRGB float values in [0, 1] to scene-linear float values.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SrgbToLinear(ReadOnlySpan<float> srgb, Span<float> linear)
    {
        int len = Math.Min(srgb.Length, linear.Length);
        for (int i = 0; i < len; i++)
        {
            float c = Math.Clamp(srgb[i], 0.0f, 1.0f);
            linear[i] = c <= 0.04045f ? c / 12.92f : MathF.Pow((c + 0.055f) / 1.055f, 2.4f);
        }
    }

    /// <summary>
    /// Converts 8-bit sRGB pixel bytes directly to scene-linear float values via a 256-entry exact LUT (zero alloc).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SrgbBytesToLinear(ReadOnlySpan<byte> srgbBytes, Span<float> linear)
    {
        int len = Math.Min(srgbBytes.Length, linear.Length);
        float[] lut = SrgbByteToLinearLut;
        for (int i = 0; i < len; i++)
        {
            linear[i] = lut[srgbBytes[i]];
        }
    }

    /// <summary>
    /// Converts scene-linear float values in [0, 1] to IEC 61966-2-1 sRGB float values.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearToSrgb(ReadOnlySpan<float> linear, Span<float> srgb)
    {
        int len = Math.Min(linear.Length, srgb.Length);
        const float invGamma = 1.0f / 2.4f;
        for (int i = 0; i < len; i++)
        {
            float c = Math.Clamp(linear[i], 0.0f, 1.0f);
            srgb[i] = c <= 0.0031308f ? c * 12.92f : 1.055f * MathF.Pow(c, invGamma) - 0.055f;
        }
    }

    /// <summary>
    /// Applies Narkowicz ACES Filmic HDR tone-mapping across linear RGB floats using AVX-512/AVX2 SIMD:
    /// <c>y = clamp((x*(2.51*x + 0.03)) / (x*(2.43*x + 0.59) + 0.14), 0, 1)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyAcesToneMap(ReadOnlySpan<float> hdrLinear, Span<float> ldrLinear, float exposure = 1.0f)
    {
        int len = Math.Min(hdrLinear.Length, ldrLinear.Length);
        fixed (float* pSrc = hdrLinear, pDst = ldrLinear)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && len >= 16)
            {
                var vExp = Vector512.Create(exposure);
                var va = Vector512.Create(2.51f);
                var vb = Vector512.Create(0.03f);
                var vc = Vector512.Create(2.43f);
                var vd = Vector512.Create(0.59f);
                var ve = Vector512.Create(0.14f);
                var vZero = Vector512<float>.Zero;
                var vOne = Vector512.Create(1.0f);

                for (; i <= len - 16; i += 16)
                {
                    var x = Vector512.Max(Vector512.Load(pSrc + i) * vExp, vZero);
                    var num = x * Vector512.FusedMultiplyAdd(x, va, vb);
                    var den = Vector512.FusedMultiplyAdd(x, Vector512.FusedMultiplyAdd(x, vc, vd), ve);
                    Vector512.Min(Vector512.Max(num / den, vZero), vOne).Store(pDst + i);
                }
            }
            if (Vector256.IsHardwareAccelerated && i <= len - 8)
            {
                var vExp = Vector256.Create(exposure);
                var va = Vector256.Create(2.51f);
                var vb = Vector256.Create(0.03f);
                var vc = Vector256.Create(2.43f);
                var vd = Vector256.Create(0.59f);
                var ve = Vector256.Create(0.14f);
                var vZero = Vector256<float>.Zero;
                var vOne = Vector256.Create(1.0f);

                for (; i <= len - 8; i += 8)
                {
                    var x = Vector256.Max(Vector256.Load(pSrc + i) * vExp, vZero);
                    var num = x * Vector256.FusedMultiplyAdd(x, va, vb);
                    var den = Vector256.FusedMultiplyAdd(x, Vector256.FusedMultiplyAdd(x, vc, vd), ve);
                    Vector256.Min(Vector256.Max(num / den, vZero), vOne).Store(pDst + i);
                }
            }
            for (; i < len; i++)
            {
                float x = MathF.Max(0.0f, pSrc[i] * exposure);
                float num = x * (2.51f * x + 0.03f);
                float den = x * (2.43f * x + 0.59f) + 0.14f;
                pDst[i] = Math.Clamp(num / den, 0.0f, 1.0f);
            }
        }
    }

    /// <summary>
    /// Applies Troy Sobotka's AgX filmic tone-mapping (inset matrix, log2 dynamic range encoding,
    /// 6th-order sigmoid contrast curve, and outset matrix) on interleaved linear RGB triplets.
    /// Outputs display-referred values in [0, 1].
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyAgxToneMap(ReadOnlySpan<float> hdrLinearRgb, Span<float> ldrDisplayRgb, float exposure = 1.0f)
    {
        int pixels = Math.Min(hdrLinearRgb.Length, ldrDisplayRgb.Length) / 3;
        const float minEv = -12.47393f;
        const float maxEv = 4.026069f;
        const float invEvRange = 1.0f / (maxEv - minEv);

        for (int p = 0; p < pixels; p++)
        {
            int o = p * 3;
            float r = MathF.Max(1e-10f, hdrLinearRgb[o] * exposure);
            float g = MathF.Max(1e-10f, hdrLinearRgb[o + 1] * exposure);
            float b = MathF.Max(1e-10f, hdrLinearRgb[o + 2] * exposure);

            // AgX inset matrix (column-major transpose -> row dot products)
            float ir = 0.84247906f * r + 0.07843360f * g + 0.07922375f * b;
            float ig = 0.04232824f * r + 0.87846864f * g + 0.07916613f * b;
            float ib = 0.04237565f * r + 0.07843360f * g + 0.87914297f * b;

            // Log2 encoding into [0, 1]
            ir = Math.Clamp((MathF.Log2(MathF.Max(ir, 1e-10f)) - minEv) * invEvRange, 0.0f, 1.0f);
            ig = Math.Clamp((MathF.Log2(MathF.Max(ig, 1e-10f)) - minEv) * invEvRange, 0.0f, 1.0f);
            ib = Math.Clamp((MathF.Log2(MathF.Max(ib, 1e-10f)) - minEv) * invEvRange, 0.0f, 1.0f);

            // 6th-order AgX default contrast approximation
            ir = AgxSigmoid(ir);
            ig = AgxSigmoid(ig);
            ib = AgxSigmoid(ib);

            // AgX outset matrix
            float or =  1.19687900f * ir - 0.09802088f * ig - 0.09902974f * ib;
            float og = -0.05289685f * ir + 1.15190313f * ig - 0.09896118f * ib;
            float ob = -0.05297163f * ir - 0.09804345f * ig + 1.15107367f * ib;

            ldrDisplayRgb[o] = Math.Clamp(or, 0.0f, 1.0f);
            ldrDisplayRgb[o + 1] = Math.Clamp(og, 0.0f, 1.0f);
            ldrDisplayRgb[o + 2] = Math.Clamp(ob, 0.0f, 1.0f);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float AgxSigmoid(float x)
    {
        float x2 = x * x;
        float x4 = x2 * x2;
        return 15.5f * x4 * x2
             - 40.14f * x4 * x
             + 31.96f * x4
             - 6.868f * x2 * x
             + 0.4298f * x2
             + 0.1191f * x
             - 0.00232f;
    }

    /// <summary>
    /// Quantizes normalized float RGB [0, 1] into 8-bit RGB using a 4x4 Bayer ordered dithering matrix
    /// (zero GC allocations, zero temporal boiling across video frames).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyBayerDither4x4(
        ReadOnlySpan<float> rgb01,
        int width,
        int height,
        Span<byte> dstRgb,
        int quantizationLevels = 256)
        => ApplyBayerDitherCore(rgb01, width, height, dstRgb, quantizationLevels, Bayer4x4, 4);

    /// <summary>
    /// Quantizes normalized float RGB [0, 1] into 8-bit RGB using an 8x8 Bayer ordered dithering matrix.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyBayerDither8x8(
        ReadOnlySpan<float> rgb01,
        int width,
        int height,
        Span<byte> dstRgb,
        int quantizationLevels = 256)
        => ApplyBayerDitherCore(rgb01, width, height, dstRgb, quantizationLevels, Bayer8x8, 8);

    private static void ApplyBayerDitherCore(
        ReadOnlySpan<float> rgb01,
        int width,
        int height,
        Span<byte> dstRgb,
        int levels,
        float[] matrix,
        int dim)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (levels < 2 || levels > 256) throw new ArgumentOutOfRangeException(nameof(levels), "Levels must be in [2, 256].");
        int count = checked(width * height * 3);
        if (rgb01.Length < count || dstRgb.Length < count)
            throw new ArgumentException("RGB buffers smaller than width * height * 3.");

        int mask = dim - 1;
        float maxStep = levels - 1;
        float scaleToByte = 255.0f / maxStep;

        for (int y = 0; y < height; y++)
        {
            int mRow = (y & mask) * dim;
            int rowBase = y * width * 3;
            for (int x = 0; x < width; x++)
            {
                float threshold = matrix[mRow + (x & mask)] - 0.5f;
                int o = rowBase + x * 3;
                for (int c = 0; c < 3; c++)
                {
                    float scaled = Math.Clamp(rgb01[o + c], 0.0f, 1.0f) * maxStep + threshold;
                    int q = Math.Clamp((int)MathF.Round(scaled), 0, levels - 1);
                    dstRgb[o + c] = (byte)Math.Clamp((int)MathF.Round(q * scaleToByte), 0, 255);
                }
            }
        }
    }
}
