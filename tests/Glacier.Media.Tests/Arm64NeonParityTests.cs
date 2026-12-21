namespace Glacier.Media.Tests;

using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;
using Glacier.Media;
using Xunit;
using Xunit.Abstractions;

public sealed class Arm64NeonParityTests(ITestOutputHelper output)
{
    private void LogParity(string message)
    {
        output.WriteLine(message);
        Console.WriteLine(message);
    }

    [Fact]
    public void Arm64_HardwareSupport_Check()
    {
        var arch = RuntimeInformation.ProcessArchitecture;
        bool advSimd = AdvSimd.IsSupported;
        bool advSimdArm64 = AdvSimd.Arm64.IsSupported;
        LogParity($"[PARITY] Glacier.Media arch={arch} AdvSimd={advSimd} AdvSimd.Arm64={advSimdArm64}");

        if (arch == Architecture.Arm64)
        {
            Assert.True(advSimd, "Expected AdvSimd.IsSupported on ARM64.");
            Assert.True(advSimdArm64, "Expected AdvSimd.Arm64.IsSupported on ARM64.");
        }
    }

    [Fact]
    public void ConvertRgbToBgrRow_BitExactVsScalar()
    {
        var rng = new Random(101);
        int[] widths = [0, 1, 5, 6, 10, 11, 15, 16, 21, 31, 32, 63, 64, 129, 257];
        foreach (int w in widths)
        {
            int rowBytes = w * 3;
            int stride = (rowBytes + 3) & ~3;
            byte[] src = new byte[rowBytes];
            rng.NextBytes(src);

            byte[] dstSimd = new byte[stride];
            byte[] dstRef = new byte[stride];
            Array.Fill(dstSimd, (byte)0xAA);
            Array.Fill(dstRef, (byte)0xAA);

            MediaKernels.ConvertRgbToBgrRow(src, dstSimd, w, stride);
            for (int x = 0; x < w; x++)
            {
                dstRef[x * 3 + 0] = src[x * 3 + 2];
                dstRef[x * 3 + 1] = src[x * 3 + 1];
                dstRef[x * 3 + 2] = src[x * 3 + 0];
            }
            for (int p = rowBytes; p < stride; p++) dstRef[p] = 0;

            Assert.Equal(dstRef, dstSimd);
        }

        LogParity($"[PARITY] ConvertRgbToBgrRow widths={widths.Length} maxByteDiff=0 (bit-exact) AdvSimd.Arm64={AdvSimd.Arm64.IsSupported}");
    }

    [Fact]
    public void ColorConversion_RgbToYuv420p_Nv12_AndBack_BitExactVsScalar()
    {
        var rng = new Random(202);
        var matrices = Enum.GetValues<ColorMatrix>();
        (int w, int h)[] dims = [(1, 1), (3, 3), (7, 5), (8, 4), (9, 7), (15, 9), (16, 16), (33, 17), (64, 48)];
        int cases = 0;

        foreach (var matrix in matrices)
        {
            foreach (var (w, h) in dims)
            {
                int cw = (w + 1) >> 1;
                int ch = (h + 1) >> 1;
                byte[] rgb = new byte[w * h * 3];
                rng.NextBytes(rgb);

                byte[] ySimd = new byte[w * h], uSimd = new byte[cw * ch], vSimd = new byte[cw * ch];
                byte[] yRef = new byte[w * h], uRef = new byte[cw * ch], vRef = new byte[cw * ch];
                byte[] uvSimd = new byte[cw * ch * 2], uvRef = new byte[cw * ch * 2];
                byte[] yNvSimd = new byte[w * h];

                MediaKernels.RgbToYuv420p(rgb, w, h, ySimd, uSimd, vSimd, matrix);
                MediaKernels.RgbToNv12(rgb, w, h, yNvSimd, uvSimd, matrix);
                ScalarRgbToYuv420p(rgb, w, h, yRef, uRef, vRef, matrix);

                for (int i = 0; i < cw * ch; i++)
                {
                    uvRef[i * 2] = uRef[i];
                    uvRef[i * 2 + 1] = vRef[i];
                }

                Assert.Equal(yRef, ySimd);
                Assert.Equal(uRef, uSimd);
                Assert.Equal(vRef, vSimd);
                Assert.Equal(yRef, yNvSimd);
                Assert.Equal(uvRef, uvSimd);

                byte[] rgbOutSimd = new byte[w * h * 3];
                byte[] rgbOutRef = new byte[w * h * 3];
                MediaKernels.Yuv420pToRgb(yRef, uRef, vRef, w, h, rgbOutSimd, matrix);
                ScalarYuv420pToRgb(yRef, uRef, vRef, w, h, rgbOutRef, matrix);
                Assert.Equal(rgbOutRef, rgbOutSimd);
                cases++;
            }
        }

        LogParity($"[PARITY] RgbToYuv420p/RgbToNv12/Yuv420pToRgb cases={cases} maxByteDiff=0 (bit-exact) AdvSimd={AdvSimd.IsSupported}");
    }

    [Fact]
    public void PlanarFloatChw_RoundTrip_AndParityVsScalar()
    {
        var rng = new Random(303);
        int[] channelsList = [3, 4];
        (int w, int h)[] dims = [(1, 1), (3, 1), (2, 2), (7, 3), (16, 8), (33, 17)];
        float maxFwdErr = 0f;
        int maxInvByteErr = 0;
        double dot = 0, normA = 0, normB = 0;

        foreach (int ch in channelsList)
        {
            foreach (var (w, h) in dims)
            {
                int spatial = w * h;
                byte[] pixels = new byte[spatial * ch];
                rng.NextBytes(pixels);

                const float sr = 1f / 255f * 1.1f, sg = 1f / 255f * 0.9f, sb = 1f / 255f * 1.2f;
                const float br = -0.45f, bg = -0.50f, bb = -0.55f;

                float[] chwSimd = new float[spatial * 3];
                float[] chwRef = new float[spatial * 3];
                MediaKernels.RgbToPlanarFloatChw(pixels, w, h, ch, chwSimd, sr, sg, sb, br, bg, bb);

                for (int s = 0; s < spatial; s++)
                {
                    chwRef[s] = pixels[s * ch] * sr + br;
                    chwRef[spatial + s] = pixels[s * ch + 1] * sg + bg;
                    chwRef[spatial * 2 + s] = pixels[s * ch + 2] * sb + bb;
                }

                for (int i = 0; i < chwRef.Length; i++)
                {
                    float err = MathF.Abs(chwSimd[i] - chwRef[i]);
                    if (err > maxFwdErr) maxFwdErr = err;
                    dot += (double)chwSimd[i] * chwRef[i];
                    normA += (double)chwSimd[i] * chwSimd[i];
                    normB += (double)chwRef[i] * chwRef[i];
                }

                byte[] rgbBackSimd = new byte[spatial * 3];
                byte[] rgbBackRef = new byte[spatial * 3];
                MediaKernels.PlanarFloatChwToRgb(chwRef, w, h, rgbBackSimd, scale: 127.5f, bias: 127.5f);

                for (int s = 0; s < spatial; s++)
                {
                    for (int c = 0; c < 3; c++)
                    {
                        float val = Math.Clamp(chwRef[c * spatial + s] * 127.5f + 127.5f, 0f, 255f);
                        rgbBackRef[s * 3 + c] = (byte)(int)(val + 0.5f);
                    }
                }

                for (int i = 0; i < rgbBackRef.Length; i++)
                {
                    int diff = Math.Abs(rgbBackSimd[i] - rgbBackRef[i]);
                    if (diff > maxInvByteErr) maxInvByteErr = diff;
                }
            }
        }

        double cos = dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        LogParity($"[PARITY] RgbToPlanarFloatChw maxAbsErr={maxFwdErr:E3} cosSim={cos:F9} PlanarFloatChwToRgb maxByteDiff={maxInvByteErr} AdvSimd={AdvSimd.IsSupported}");
        Assert.True(maxFwdErr <= 1e-6f, $"RgbToPlanarFloatChw maxAbsErr={maxFwdErr}");
        Assert.True(cos >= 0.9999999, $"RgbToPlanarFloatChw cosSim={cos}");
        Assert.True(maxInvByteErr <= 1, $"PlanarFloatChwToRgb maxByteDiff={maxInvByteErr}");
    }

    [Fact]
    public void BlendFramesCatmullRom_MatchesScalarReference()
    {
        var rng = new Random(404);
        int[] lengths = [0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 127, 513];
        float[] fracs = [0f, 0.25f, 0.5f, 0.75f, 1f];
        int maxDiff = 0;

        foreach (int len in lengths)
        {
            byte[] f0 = new byte[len], f1 = new byte[len], f2 = new byte[len], f3 = new byte[len];
            rng.NextBytes(f0); rng.NextBytes(f1); rng.NextBytes(f2); rng.NextBytes(f3);
            byte[] dstSimd = new byte[len];

            foreach (float frac in fracs)
            {
                MediaKernels.BlendFramesCatmullRom(f0, f1, f2, f3, frac, dstSimd);
                float f2v = frac * frac, f3v = f2v * frac;
                float w0 = 0.5f * (-frac + 2f * f2v - f3v);
                float w1 = 0.5f * (2f - 5f * f2v + 3f * f3v);
                float w2 = 0.5f * (frac + 4f * f2v - 3f * f3v);
                float w3 = 0.5f * (-f2v + f3v);

                for (int i = 0; i < len; i++)
                {
                    float val = w0 * f0[i] + w1 * f1[i] + w2 * f2[i] + w3 * f3[i];
                    byte expected = (byte)Math.Clamp((int)MathF.Round(val), 0, 255);
                    int diff = Math.Abs(dstSimd[i] - expected);
                    if (diff > maxDiff) maxDiff = diff;
                }
            }
        }

        LogParity($"[PARITY] BlendFramesCatmullRom maxByteDiff={maxDiff} AdvSimd={AdvSimd.IsSupported}");
        // Round-half-to-even (MathF.Round) vs (int)(v + 0.5f) may differ by at most 1 at exact .5 ties.
        Assert.True(maxDiff <= 1, $"BlendFramesCatmullRom maxByteDiff={maxDiff}");
    }

    [Fact]
    public void ResizeSeparable_ExercisesVerticalAccumulateAndClamp()
    {
        var rng = new Random(505);
        byte[] src = new byte[37 * 29 * 3];
        rng.NextBytes(src);

        // Verify constant image preserves constant value across all kernels and sizes (including non-multiple-of-4/8/16)
        byte[] solid = new byte[23 * 19 * 3];
        for (int i = 0; i < solid.Length; i += 3)
        {
            solid[i] = 42; solid[i + 1] = 137; solid[i + 2] = 219;
        }

        float maxNormErr = 0f;
        foreach (ResizeKernel kernel in Enum.GetValues<ResizeKernel>())
        {
            byte[] dst = new byte[17 * 13 * 3];
            switch (kernel)
            {
                case ResizeKernel.Bilinear: MediaKernels.ResizeBilinear(solid, 23, 19, 3, dst, 17, 13); break;
                case ResizeKernel.Bicubic: MediaKernels.ResizeBicubic(solid, 23, 19, 3, dst, 17, 13); break;
                case ResizeKernel.Lanczos3: MediaKernels.ResizeLanczos3(solid, 23, 19, 3, dst, 17, 13); break;
            }
            for (int i = 0; i < dst.Length; i += 3)
            {
                Assert.InRange(Math.Abs(dst[i] - 42), 0, 1);
                Assert.InRange(Math.Abs(dst[i + 1] - 137), 0, 1);
                Assert.InRange(Math.Abs(dst[i + 2] - 219), 0, 1);
            }

            float[] dstFloat = new float[17 * 13 * 3];
            MediaKernels.ResizeAndNormalizeRgbToFloatHwc(
                solid, 23, 19, 3, dstFloat, 17, 13,
                1f / 255f, 1f / 255f, 1f / 255f, 0f, 0f, 0f, kernel);
            for (int i = 0; i < dstFloat.Length; i += 3)
            {
                maxNormErr = MathF.Max(maxNormErr, MathF.Abs(dstFloat[i] - 42f / 255f));
                maxNormErr = MathF.Max(maxNormErr, MathF.Abs(dstFloat[i + 1] - 137f / 255f));
                maxNormErr = MathF.Max(maxNormErr, MathF.Abs(dstFloat[i + 2] - 219f / 255f));
            }
        }

        LogParity($"[PARITY] ResizeSeparable+ResizeAndNormalizeRgbToFloatHwc maxAbsErr={maxNormErr:E3} AdvSimd={AdvSimd.IsSupported}");
        Assert.True(maxNormErr <= 1e-4f, $"Resize solid norm error too high: {maxNormErr}");
    }

    [Fact]
    public void ComputeMeanAbsoluteDifference_BitExactVsScalar()
    {
        var rng = new Random(606);
        int[] lengths = [0, 1, 15, 16, 17, 31, 32, 63, 64, 65, 1023, 4096];
        float maxAbs = 0f;

        foreach (int len in lengths)
        {
            byte[] a = new byte[len];
            byte[] b = new byte[len];
            rng.NextBytes(a);
            rng.NextBytes(b);

            float got = MediaKernels.ComputeMeanAbsoluteDifference(a, b);
            ulong sum = 0;
            for (int i = 0; i < len; i++)
            {
                int d = a[i] - b[i];
                sum += (ulong)(d < 0 ? -d : d);
            }
            float expected = len == 0 ? 0f : (float)(sum / (len * 255.0));
            float err = MathF.Abs(got - expected);
            if (err > maxAbs) maxAbs = err;
            Assert.Equal(expected, got);
        }

        // Max-diff overflow guard test (0 vs 255)
        byte[] zeros = new byte[4096];
        byte[] maxes = new byte[4096];
        Array.Fill(maxes, (byte)255);
        Assert.Equal(1.0f, MediaKernels.ComputeMeanAbsoluteDifference(zeros, maxes));

        LogParity($"[PARITY] ComputeMeanAbsoluteDifference cases={lengths.Length + 1} maxAbsErr={maxAbs:E3} (bit-exact) AdvSimd={AdvSimd.IsSupported}");
    }

    [Fact]
    public void PngFilterPrimitives_BitExactVsScalar()
    {
        var rng = new Random(707);
        int[] lengths = [0, 1, 3, 4, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256, 517];

        // Explicit 0..255 byte sweep including 0x80 (-128 -> |sbyte| = 128)
        byte[] allBytes = new byte[512];
        for (int i = 0; i < allBytes.Length; i++) allBytes[i] = (byte)(i & 0xFF);
        long allExpected = 0;
        for (int i = 0; i < allBytes.Length; i++)
        {
            int b = allBytes[i];
            allExpected += b < 128 ? b : 256 - b;
        }
        Assert.Equal(allExpected, PngFilterPrimitives.ComputeSignedAbsSum(allBytes));

        int cases = 0;
        foreach (int len in lengths)
        {
            byte[] curr = new byte[len];
            byte[] prev = new byte[len];
            rng.NextBytes(curr);
            rng.NextBytes(prev);

            long expectedSad = 0;
            for (int i = 0; i < len; i++)
            {
                int b = curr[i];
                expectedSad += b < 128 ? b : 256 - b;
            }
            Assert.Equal(expectedSad, PngFilterPrimitives.ComputeSignedAbsSum(curr));

            byte[] filtered = new byte[len + 1];
            byte[] scratch = new byte[len * 4];
            byte[] unfilt = new byte[len];

            foreach (int bpp in new[] { 1, 3, 4 })
            {
                foreach (bool hasPrev in new[] { false, true })
                {
                    ReadOnlySpan<byte> prevSpan = hasPrev ? prev : ReadOnlySpan<byte>.Empty;
                    byte chosen = PngFilterPrimitives.SelectAndApplyBestFilter(curr, prevSpan, bpp, filtered, scratch);
                    Assert.Equal(chosen, filtered[0]);

                    PngFilterPrimitives.UnfilterScanline(chosen, filtered.AsSpan(1, len), prevSpan, unfilt, bpp);
                    Assert.Equal(curr, unfilt);

                    // Explicitly verify Up (2) round-trip
                    byte[] upFilt = new byte[len];
                    for (int i = 0; i < len; i++) upFilt[i] = (byte)(curr[i] - (hasPrev ? prev[i] : 0));
                    PngFilterPrimitives.UnfilterScanline(2, upFilt, prevSpan, unfilt, bpp);
                    Assert.Equal(curr, unfilt);
                    cases++;
                }
            }
        }

        LogParity($"[PARITY] PngFilterPrimitives (SAD incl 0x80 + filter/unfilter) cases={cases} maxByteDiff=0 (bit-exact) AdvSimd={AdvSimd.IsSupported}");
    }

    // -------------------------------------------------------------------------
    // Scalar color conversion references (matching exact integer math)
    // -------------------------------------------------------------------------

    private static (int Yr, int Yg, int Yb, int YOff, int YMin, int YMax,
                    int Ur, int Ug, int Ub, int Vr, int Vg, int Vb, int UvMin, int UvMax) GetRgbToYuv(ColorMatrix m) => m switch
    {
        ColorMatrix.Bt709Studio => (5983, 20127, 2032, 16, 16, 235, -3298, -11094, 14392, 14392, -13073, -1319, 16, 240),
        ColorMatrix.Bt601Full => (9798, 19235, 3736, 0, 0, 255, -5529, -10855, 16384, 16384, -13720, -2664, 0, 255),
        ColorMatrix.Bt601Studio => (8414, 16519, 3208, 16, 16, 235, -4857, -9535, 14392, 14392, -12051, -2341, 16, 240),
        _ => (6966, 23436, 2366, 0, 0, 255, -3755, -12629, 16384, 16384, -14883, -1501, 0, 255)
    };

    private static (int YScale, int YOff, int Rv, int Gu, int Gv, int Bu) GetYuvToRgb(ColorMatrix m) => m switch
    {
        ColorMatrix.Bt709Studio => (19077, 16, 29372, -3494, -8731, 34610),
        ColorMatrix.Bt601Full => (16384, 0, 22970, -5638, -11700, 29032),
        ColorMatrix.Bt601Studio => (19077, 16, 26149, -6419, -13320, 33050),
        _ => (16384, 0, 25802, -3069, -7670, 30402)
    };

    private static void ScalarRgbToYuv420p(ReadOnlySpan<byte> rgb, int w, int h, Span<byte> yP, Span<byte> uP, Span<byte> vP, ColorMatrix m)
    {
        var c = GetRgbToYuv(m);
        int cw = (w + 1) >> 1;
        int ch = (h + 1) >> 1;
        int stride = w * 3;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int o = y * stride + x * 3;
                int yv = ((rgb[o] * c.Yr + rgb[o + 1] * c.Yg + rgb[o + 2] * c.Yb + 16384) >> 15) + c.YOff;
                yP[y * w + x] = (byte)Math.Clamp(yv, c.YMin, c.YMax);
            }
        for (int cy = 0; cy < ch; cy++)
        {
            int y0 = cy << 1;
            int y1 = Math.Min(y0 + 1, h - 1);
            for (int cx = 0; cx < cw; cx++)
            {
                int x0 = cx << 1;
                int x1 = Math.Min(x0 + 1, w - 1);
                int o00 = y0 * stride + x0 * 3, o01 = y0 * stride + x1 * 3;
                int o10 = y1 * stride + x0 * 3, o11 = y1 * stride + x1 * 3;
                int r = (rgb[o00] + rgb[o01] + rgb[o10] + rgb[o11] + 2) >> 2;
                int g = (rgb[o00 + 1] + rgb[o01 + 1] + rgb[o10 + 1] + rgb[o11 + 1] + 2) >> 2;
                int b = (rgb[o00 + 2] + rgb[o01 + 2] + rgb[o10 + 2] + rgb[o11 + 2] + 2) >> 2;
                uP[cy * cw + cx] = (byte)Math.Clamp(((r * c.Ur + g * c.Ug + b * c.Ub + 16384) >> 15) + 128, c.UvMin, c.UvMax);
                vP[cy * cw + cx] = (byte)Math.Clamp(((r * c.Vr + g * c.Vg + b * c.Vb + 16384) >> 15) + 128, c.UvMin, c.UvMax);
            }
        }
    }

    private static void ScalarYuv420pToRgb(ReadOnlySpan<byte> yP, ReadOnlySpan<byte> uP, ReadOnlySpan<byte> vP, int w, int h, Span<byte> rgb, ColorMatrix m)
    {
        var c = GetYuvToRgb(m);
        int cw = (w + 1) >> 1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int cx = x >> 1, cy = y >> 1;
                int yv = (yP[y * w + x] - c.YOff) * c.YScale + 8192;
                int uv = uP[cy * cw + cx] - 128;
                int vv = vP[cy * cw + cx] - 128;
                int o = (y * w + x) * 3;
                rgb[o] = (byte)Math.Clamp((yv + vv * c.Rv) >> 14, 0, 255);
                rgb[o + 1] = (byte)Math.Clamp((yv + uv * c.Gu + vv * c.Gv) >> 14, 0, 255);
                rgb[o + 2] = (byte)Math.Clamp((yv + uv * c.Bu) >> 14, 0, 255);
            }
    }
}
