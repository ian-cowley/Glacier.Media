namespace Glacier.Media.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using Glacier.Inference.Embedding;
using Glacier.Media.Image;
using Glacier.Media.Video;
using Glacier.Media.Vision;
using Xunit;

public sealed class MediaKernelsAndCodecsTests
{
    private static byte[] MakeSmoothGradientRgb(int width, int height, int seed = 0)
    {
        byte[] rgb = new byte[width * height * 3];
        int shiftR = (seed * 7) % 40;
        int shiftG = (seed * 5) % 40;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int o = (y * width + x) * 3;
                rgb[o + 0] = (byte)Math.Clamp(shiftR + (x * 200) / Math.Max(1, width - 1), 0, 255);
                rgb[o + 1] = (byte)Math.Clamp(shiftG + (y * 200) / Math.Max(1, height - 1), 0, 255);
                rgb[o + 2] = (byte)Math.Clamp(40 + ((x + y) * 160) / Math.Max(1, width + height - 2), 0, 255);
            }
        }
        return rgb;
    }

    private static byte[] MakePhotographicTestRgb(int width, int height)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            float ny = (float)y / Math.Max(1, height - 1);
            for (int x = 0; x < width; x++)
            {
                float nx = (float)x / Math.Max(1, width - 1);
                float r = 0.5f + 0.45f * MathF.Sin(nx * MathF.PI * 2.0f) * MathF.Cos(ny * MathF.PI);
                float g = 0.5f + 0.45f * MathF.Cos(ny * MathF.PI * 1.5f + nx * 1.2f);
                float b = 0.25f + 0.65f * (1.0f - ny) + 0.1f * MathF.Sin((nx + ny) * 6.0f);
                int o = (y * width + x) * 3;
                rgb[o + 0] = (byte)Math.Clamp((int)(r * 255f), 0, 255);
                rgb[o + 1] = (byte)Math.Clamp((int)(g * 255f), 0, 255);
                rgb[o + 2] = (byte)Math.Clamp((int)(b * 255f), 0, 255);
            }
        }
        return rgb;
    }

    private static double ComputePsnr(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        Assert.Equal(a.Length, b.Length);
        double mse = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            mse += d * d;
        }
        mse /= a.Length;
        if (mse <= 1e-12) return 99.0;
        return 10.0 * Math.Log10((255.0 * 255.0) / mse);
    }

    private static string? FindRepoAsset(string relativePath)
    {
        string dir = AppContext.BaseDirectory;
        for (int depth = 0; depth < 8 && !string.IsNullOrEmpty(dir); depth++)
        {
            string candidate = Path.Combine(dir, relativePath);
            if (File.Exists(candidate)) return candidate;
            string nested = Path.Combine(dir, "Glacier.Media", relativePath);
            if (File.Exists(nested)) return nested;
            dir = Directory.GetParent(dir)?.FullName ?? string.Empty;
        }
        return null;
    }

    // =========================================================================
    // 1. MediaKernels: YUV420p, NV12, Resize, Float CHW, Catmull-Rom, VPSADBW
    // =========================================================================

    [Theory]
    [InlineData(2, 2, ColorMatrix.Bt709Full, true, 40.0)]
    [InlineData(16, 16, ColorMatrix.Bt709Full, true, 40.0)]
    [InlineData(64, 48, ColorMatrix.Bt709Full, false, 36.5)]
    [InlineData(64, 48, ColorMatrix.Bt709Studio, false, 36.5)]
    [InlineData(64, 48, ColorMatrix.Bt601Full, false, 36.5)]
    [InlineData(64, 48, ColorMatrix.Bt601Studio, false, 36.5)]
    [InlineData(129, 65, ColorMatrix.Bt709Full, false, 40.0)]
    [InlineData(320, 240, ColorMatrix.Bt709Full, false, 40.0)]
    public void MediaKernels_RgbYuv420pRoundtrip_HighPsnr_AndMatchesNv12(
        int width, int height, ColorMatrix matrix, bool smoothLowFreq, double minPsnrDb)
    {
        byte[] src = smoothLowFreq ? MakeLowFreqTestRgb(width, height) : MakePhotographicTestRgb(width, height);
        int chromaW = (width + 1) >> 1;
        int chromaH = (height + 1) >> 1;
        byte[] yPlane = new byte[width * height];
        byte[] uPlane = new byte[chromaW * chromaH];
        byte[] vPlane = new byte[chromaW * chromaH];
        byte[] roundtrip = new byte[width * height * 3];

        MediaKernels.RgbToYuv420p(src, width, height, yPlane, uPlane, vPlane, matrix);
        MediaKernels.Yuv420pToRgb(yPlane, uPlane, vPlane, width, height, roundtrip, matrix);

        // Verify exact <= 1 LSB parity against floating-point scalar 4:2:0 oracle
        VerifyYuv420pAgainstFloatOracle(src, width, height, matrix, yPlane, uPlane, vPlane);

        double psnr = ComputePsnr(src, roundtrip);
        Assert.True(psnr > minPsnrDb, $"Expected YUV420p roundtrip PSNR > {minPsnrDb:F1} dB for {width}x{height} {matrix}, got {psnr:F2} dB");

        // Verify NV12 planes match YUV420p bit-for-bit
        byte[] nv12Y = new byte[width * height];
        byte[] nv12Uv = new byte[chromaW * chromaH * 2];
        MediaKernels.RgbToNv12(src, width, height, nv12Y, nv12Uv, matrix);

        Assert.Equal(yPlane, nv12Y);
        for (int i = 0; i < uPlane.Length; i++)
        {
            Assert.Equal(uPlane[i], nv12Uv[i * 2]);
            Assert.Equal(vPlane[i], nv12Uv[i * 2 + 1]);
        }
    }

    private static void VerifyYuv420pAgainstFloatOracle(
        byte[] src, int width, int height, ColorMatrix matrix,
        byte[] yPlane, byte[] uPlane, byte[] vPlane)
    {
        bool bt709 = matrix is ColorMatrix.Bt709Full or ColorMatrix.Bt709Studio;
        bool studio = matrix is ColorMatrix.Bt709Studio or ColorMatrix.Bt601Studio;
        double kr = bt709 ? 0.2126 : 0.299;
        double kb = bt709 ? 0.0722 : 0.114;
        double kg = 1.0 - kr - kb;
        double yScale = studio ? 219.0 / 255.0 : 1.0;
        double uvScale = studio ? 224.0 / 255.0 : 1.0;
        double yOff = studio ? 16.0 : 0.0;
        int yMin = studio ? 16 : 0, yMax = studio ? 235 : 255;
        int uvMin = studio ? 16 : 0, uvMax = studio ? 240 : 255;

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int o = (y * width + x) * 3;
                double yRef = yOff + yScale * (kr * src[o] + kg * src[o + 1] + kb * src[o + 2]);
                int expY = Math.Clamp((int)Math.Round(yRef), yMin, yMax);
                Assert.InRange(Math.Abs(yPlane[y * width + x] - expY), 0, 1);
            }
        }

        int cw = (width + 1) >> 1;
        int ch = (height + 1) >> 1;
        for (int cy = 0; cy < ch; cy++)
        {
            int y0 = cy << 1, y1 = Math.Min(y0 + 1, height - 1);
            for (int cx = 0; cx < cw; cx++)
            {
                int x0 = cx << 1, x1 = Math.Min(x0 + 1, width - 1);
                int o00 = (y0 * width + x0) * 3, o10 = (y0 * width + x1) * 3;
                int o01 = (y1 * width + x0) * 3, o11 = (y1 * width + x1) * 3;
                double r = (src[o00] + src[o10] + src[o01] + src[o11]) * 0.25;
                double g = (src[o00 + 1] + src[o10 + 1] + src[o01 + 1] + src[o11 + 1]) * 0.25;
                double b = (src[o00 + 2] + src[o10 + 2] + src[o01 + 2] + src[o11 + 2]) * 0.25;
                double yL = kr * r + kg * g + kb * b;
                double uRef = 128.0 + uvScale * 0.5 * (b - yL) / (1.0 - kb);
                double vRef = 128.0 + uvScale * 0.5 * (r - yL) / (1.0 - kr);
                int expU = Math.Clamp((int)Math.Round(uRef), uvMin, uvMax);
                int expV = Math.Clamp((int)Math.Round(vRef), uvMin, uvMax);
                Assert.InRange(Math.Abs(uPlane[cy * cw + cx] - expU), 0, 1);
                Assert.InRange(Math.Abs(vPlane[cy * cw + cx] - expV), 0, 1);
            }
        }
    }

    private static byte[] MakeLowFreqTestRgb(int width, int height)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int o = (y * width + x) * 3;
                rgb[o + 0] = (byte)(120 + (x & ~1) * 4);
                rgb[o + 1] = (byte)(90 + (y & ~1) * 4);
                rgb[o + 2] = (byte)(160 - ((x & ~1) + (y & ~1)) * 2);
            }
        }
        return rgb;
    }

    [Fact]
    public void MediaKernels_HotPaths_ZeroGcAllocations()
    {
        const int w = 160, h = 120;
        byte[] rgbA = MakePhotographicTestRgb(w, h);
        byte[] rgbB = MakeSmoothGradientRgb(w, h, seed: 3);
        byte[] y = new byte[w * h];
        byte[] u = new byte[(w / 2) * (h / 2)];
        byte[] v = new byte[(w / 2) * (h / 2)];
        byte[] uv = new byte[(w / 2) * (h / 2) * 2];
        byte[] dstRgb = new byte[w * h * 3];
        float[] chw = new float[w * h * 3];

        // Warm up JIT
        for (int i = 0; i < 5; i++)
        {
            MediaKernels.RgbToYuv420p(rgbA, w, h, y, u, v);
            MediaKernels.Yuv420pToRgb(y, u, v, w, h, dstRgb);
            MediaKernels.RgbToNv12(rgbA, w, h, y, uv);
            MediaKernels.RgbToPlanarFloatChw(rgbA, w, h, 3, chw);
            MediaKernels.PlanarFloatChwToRgb(chw, w, h, dstRgb, scale: 255f, bias: 0f);
            MediaKernels.BlendFramesCatmullRom(rgbA, rgbB, rgbA, rgbB, 0.35f, dstRgb);
            _ = MediaKernels.ComputeMeanAbsoluteDifference(rgbA, rgbB);
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++)
        {
            MediaKernels.RgbToYuv420p(rgbA, w, h, y, u, v);
            MediaKernels.Yuv420pToRgb(y, u, v, w, h, dstRgb);
            MediaKernels.RgbToNv12(rgbA, w, h, y, uv);
            MediaKernels.RgbToPlanarFloatChw(rgbA, w, h, 3, chw);
            MediaKernels.PlanarFloatChwToRgb(chw, w, h, dstRgb, scale: 255f, bias: 0f);
            MediaKernels.BlendFramesCatmullRom(rgbA, rgbB, rgbA, rgbB, 0.35f, dstRgb);
            _ = MediaKernels.ComputeMeanAbsoluteDifference(rgbA, rgbB);
        }
        long after = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, after - before);
    }

    [Theory]
    [InlineData(ResizeKernel.Bilinear)]
    [InlineData(ResizeKernel.Bicubic)]
    [InlineData(ResizeKernel.Lanczos3)]
    public void MediaKernels_Resize_PreservesConstantColorAndHandlesOddDims(ResizeKernel kernel)
    {
        byte[] solid = new byte[53 * 37 * 3];
        for (int i = 0; i < solid.Length; i += 3)
        {
            solid[i] = 42; solid[i + 1] = 173; solid[i + 2] = 219;
        }

        byte[] dst = new byte[111 * 79 * 3];
        switch (kernel)
        {
            case ResizeKernel.Bilinear: MediaKernels.ResizeBilinear(solid, 53, 37, 3, dst, 111, 79); break;
            case ResizeKernel.Bicubic: MediaKernels.ResizeBicubic(solid, 53, 37, 3, dst, 111, 79); break;
            default: MediaKernels.ResizeLanczos3(solid, 53, 37, 3, dst, 111, 79); break;
        }

        for (int i = 0; i < dst.Length; i += 3)
        {
            Assert.InRange(dst[i], 41, 43);
            Assert.InRange(dst[i + 1], 172, 174);
            Assert.InRange(dst[i + 2], 218, 220);
        }
    }

    [Fact]
    public void MediaKernels_ResizeBicubic_MatchesGemma4PillowBicubicReference()
    {
        byte[] src = MakePhotographicTestRgb(160, 120);
        byte[] refDst = Gemma4ImagePreprocessor.ResizeBicubic(src, 160, 120, 96, 96);
        byte[] fastDst = new byte[96 * 96 * 3];
        MediaKernels.ResizeBicubic(src, 160, 120, 3, fastDst, 96, 96);

        double psnr = ComputePsnr(refDst, fastDst);
        Assert.True(psnr > 48.0, $"Expected Bicubic PSNR > 48 dB vs Gemma4 reference, got {psnr:F2} dB");
    }

    [Fact]
    public void MediaKernels_PlanarChwAndCatmullRomAndMad_MatchScalarOracles()
    {
        const int w = 73, h = 41;
        byte[] rgb = MakePhotographicTestRgb(w, h);
        float[] chw = new float[w * h * 3];
        byte[] restored = new byte[w * h * 3];

        MediaKernels.RgbToPlanarFloatChw(rgb, w, h, 3, chw, 2.0f / 255f, 2.0f / 255f, 2.0f / 255f, -1f, -1f, -1f);
        MediaKernels.PlanarFloatChwToRgb(chw, w, h, restored, 127.5f, 127.5f);
        for (int i = 0; i < rgb.Length; i++)
        {
            Assert.InRange(Math.Abs(rgb[i] - restored[i]), 0, 1);
        }

        // Catmull-Rom blend vs scalar oracle
        byte[] f0 = MakeSmoothGradientRgb(w, h, 0);
        byte[] f1 = MakeSmoothGradientRgb(w, h, 2);
        byte[] f2 = MakeSmoothGradientRgb(w, h, 5);
        byte[] f3 = MakeSmoothGradientRgb(w, h, 8);
        byte[] blended = new byte[w * h * 3];
        const float frac = 0.37f;
        MediaKernels.BlendFramesCatmullRom(f0, f1, f2, f3, frac, blended);

        float s2 = frac * frac, s3 = s2 * frac;
        float w0 = 0.5f * (-frac + 2f * s2 - s3);
        float w1 = 0.5f * (2f - 5f * s2 + 3f * s3);
        float w2 = 0.5f * (frac + 4f * s2 - 3f * s3);
        float w3 = 0.5f * (-s2 + s3);
        for (int i = 0; i < blended.Length; i++)
        {
            byte exp = (byte)Math.Clamp((int)MathF.Round(w0 * f0[i] + w1 * f1[i] + w2 * f2[i] + w3 * f3[i]), 0, 255);
            Assert.InRange(Math.Abs(blended[i] - exp), 0, 1);
        }

        // VPSADBW Mean Absolute Difference vs exact scalar oracle
        float mad = MediaKernels.ComputeMeanAbsoluteDifference(f0, f2);
        long scalarSum = 0;
        for (int i = 0; i < f0.Length; i++) scalarSum += Math.Abs(f0[i] - f2[i]);
        float expectedMad = (float)(scalarSum / (f0.Length * 255.0));
        Assert.InRange(MathF.Abs(mad - expectedMad), 0f, 1e-6f);
        Assert.Equal(mad, VideoFrameSampler.ComputeMotionEnergy(f0, f2));
    }

    // =========================================================================
    // 2. PngFilterPrimitives, PngWriter, ApngWriter, ImageDecoder
    // =========================================================================

    [Fact]
    public void PngFilterPrimitives_SlicingBy8Crc32_MatchesReferenceOracle()
    {
        uint[] table = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[n] = c;
        }

        foreach (int len in new[] { 0, 1, 3, 7, 8, 9, 15, 63, 257, 4099 })
        {
            byte[] data = new byte[len];
            for (int i = 0; i < len; i++) data[i] = (byte)((i * 37 + 13) & 0xFF);

            uint expected = 0xFFFFFFFFu;
            for (int i = 0; i < len; i++) expected = (expected >> 8) ^ table[(expected ^ data[i]) & 0xFF];
            expected ^= 0xFFFFFFFFu;

            uint actual = PngFilterPrimitives.UpdateCrc32(0xFFFFFFFFu, data) ^ 0xFFFFFFFFu;
            Assert.Equal(expected, actual);
        }
    }

    [Fact]
    public void PngWriter_AdaptiveFiltering_ShrinksSizeByOver25Pct_AndRoundtripsRgbaAndMetadata()
    {
        const int w = 256, h = 256;
        byte[] rgb = MakePhotographicTestRgb(w, h);

        byte[] pngNone = PngWriter.EncodePng24(rgb, w, h, adaptiveFiltering: false);
        byte[] pngAdaptive = PngWriter.EncodePng24(rgb, w, h, adaptiveFiltering: true,
            textMetadata: new Dictionary<string, string> { ["Software"] = "Glacier.Media", ["Prompt"] = "Aurora" });

        double savings = 1.0 - (double)pngAdaptive.Length / pngNone.Length;
        Assert.True(savings >= 0.25, $"Expected adaptive PNG filtering >= 25% savings, got {savings:P1} ({pngAdaptive.Length} vs {pngNone.Length})");

        var (decRgb, dw, dh) = ImageDecoder.DecodePng(pngAdaptive);
        Assert.Equal(w, dw);
        Assert.Equal(h, dh);
        Assert.Equal(rgb, decRgb);

        var meta = ImageDecoder.ReadPngTextMetadata(pngAdaptive);
        Assert.Equal("Glacier.Media", meta["Software"]);
        Assert.Equal("Aurora", meta["Prompt"]);

        // RGBA roundtrip
        byte[] rgba = new byte[64 * 48 * 4];
        for (int i = 0; i < 64 * 48; i++)
        {
            rgba[i * 4 + 0] = (byte)(i & 0xFF);
            rgba[i * 4 + 1] = (byte)((i * 3) & 0xFF);
            rgba[i * 4 + 2] = (byte)((i * 7) & 0xFF);
            rgba[i * 4 + 3] = (byte)(i % 256);
        }
        byte[] png32 = PngWriter.EncodePng32(rgba, 64, 48, adaptiveFiltering: true);
        var (decRgba, aw, ah) = ImageDecoder.DecodePngRgba(png32);
        Assert.Equal(64, aw);
        Assert.Equal(48, ah);
        Assert.Equal(rgba, decRgba);
    }

    [Fact]
    public void ImageDecoder_DecodesIndexedPlteWithTrns_AndGrayscaleAlphaPng()
    {
        // Build a synthetic 4x2 indexed (colorType=3, 8-bit) PNG with PLTE + tRNS
        byte[] plte = [255, 0, 0,  0, 255, 0,  0, 0, 255,  255, 255, 0];
        byte[] trns = [255, 128, 0]; // idx 0 opaque, idx 1 half alpha, idx 2 transparent, idx 3 defaults 255
        byte[] scanlines = [0, 0, 1, 2, 3,  0, 3, 2, 1, 0]; // 2 rows, filter=0
        byte[] indexedPng = BuildSyntheticPng(4, 2, bitDepth: 8, colorType: 3, scanlines, plte, trns);

        var (rgba, w, h) = ImageDecoder.DecodePngRgba(indexedPng);
        Assert.Equal(4, w);
        Assert.Equal(2, h);
        // Pixel (0,0) = idx 0 -> (255,0,0,255); Pixel (1,0) = idx 1 -> (0,255,0,128); Pixel (2,0) = idx 2 -> (0,0,255,0)
        Assert.Equal((255, 0, 0, 255), (rgba[0], rgba[1], rgba[2], rgba[3]));
        Assert.Equal((0, 255, 0, 128), (rgba[4], rgba[5], rgba[6], rgba[7]));
        Assert.Equal((0, 0, 255, 0), (rgba[8], rgba[9], rgba[10], rgba[11]));
        Assert.Equal((255, 255, 0, 255), (rgba[12], rgba[13], rgba[14], rgba[15]));

        // Build a 2x2 Grayscale+Alpha (colorType=4, 8-bit) PNG
        byte[] gaScan = [0, 100, 200, 50, 10,  0, 250, 255, 0, 0];
        byte[] gaPng = BuildSyntheticPng(2, 2, bitDepth: 8, colorType: 4, gaScan, null, null);
        var (gaRgba, gw, gh) = ImageDecoder.DecodePngRgba(gaPng);
        Assert.Equal(2, gw);
        Assert.Equal(2, gh);
        Assert.Equal((100, 100, 100, 200), (gaRgba[0], gaRgba[1], gaRgba[2], gaRgba[3]));
        Assert.Equal((50, 50, 50, 10), (gaRgba[4], gaRgba[5], gaRgba[6], gaRgba[7]));
    }

    [Fact]
    public void ApngWriter_AdaptiveFiltering_ReducesFileSizeOver25Pct()
    {
        var frames = Enumerable.Range(0, 4).Select(_ => MakePhotographicTestRgb(160, 120)).ToList();
        string pNone = Path.Combine(Path.GetTempPath(), $"glacier_apng_none_{Guid.NewGuid():N}.apng");
        string pAdap = Path.Combine(Path.GetTempPath(), $"glacier_apng_adap_{Guid.NewGuid():N}.apng");
        try
        {
            ApngWriter.SaveApng(pNone, frames, 160, 120, fps: 12, adaptiveFiltering: false);
            ApngWriter.SaveApng(pAdap, frames, 160, 120, fps: 12, adaptiveFiltering: true);

            long szNone = new FileInfo(pNone).Length;
            long szAdap = new FileInfo(pAdap).Length;
            double savings = 1.0 - (double)szAdap / szNone;
            Assert.True(savings >= 0.25, $"Expected adaptive APNG >= 25% savings, got {savings:P1} ({szAdap} vs {szNone})");

            // Frame 0 IDAT must still decode losslessly as a standard PNG
            var (frame0, dw, dh) = ImageDecoder.DecodePng(File.ReadAllBytes(pAdap));
            Assert.Equal(160, dw);
            Assert.Equal(120, dh);
            Assert.Equal(frames[0], frame0);
        }
        finally
        {
            if (File.Exists(pNone)) File.Delete(pNone);
            if (File.Exists(pAdap)) File.Delete(pAdap);
        }
    }

    // =========================================================================
    // 3. QOI Lossless Codec & ImageColorOps
    // =========================================================================

    [Theory]
    [InlineData(1, 1, 3)]
    [InlineData(17, 31, 3)]
    [InlineData(128, 96, 3)]
    [InlineData(65, 49, 4)]
    public void QoiCodec_BitExactLosslessRoundtrip_AndImageDecoderDispatch(int w, int h, int channels)
    {
        byte[] pixels = new byte[w * h * channels];
        var rng = new Random(1337 + w * 13 + channels);
        for (int i = 0; i < pixels.Length; i++)
        {
            // Mix runs, small diffs, luma diffs, and random colors to hit all 6 QOI opcodes
            pixels[i] = (i % 40 < 12) ? (byte)120 : (byte)rng.Next(256);
        }

        byte[] encoded = QoiCodec.Encode(pixels, w, h, channels);
        var (decoded, dw, dh, dc) = QoiCodec.Decode(encoded);
        Assert.Equal(w, dw);
        Assert.Equal(h, dh);
        Assert.Equal(channels, dc);
        Assert.Equal(pixels, decoded);

        if (channels == 3)
        {
            var (autoRgb, aw, ah) = ImageDecoder.Decode(encoded);
            Assert.Equal(w, aw);
            Assert.Equal(h, ah);
            Assert.Equal(pixels, autoRgb);
        }
    }

    [Fact]
    public void ImageColorOps_SrgbToneMappingAndBayerDithering_ValidInvariants()
    {
        float[] srgb = new float[256];
        for (int i = 0; i < 256; i++) srgb[i] = i / 255f;
        float[] linear = new float[256];
        float[] roundtrip = new float[256];
        ImageColorOps.SrgbToLinear(srgb, linear);
        ImageColorOps.LinearToSrgb(linear, roundtrip);
        for (int i = 0; i < 256; i++) Assert.InRange(MathF.Abs(srgb[i] - roundtrip[i]), 0f, 1e-5f);

        // ACES & AgX monotonicity and [0,1] bounds on HDR ramp [0..10]
        float[] hdr = new float[33 * 3];
        for (int p = 0; p < 33; p++)
        {
            float v = p * 0.3f;
            hdr[p * 3] = v; hdr[p * 3 + 1] = v; hdr[p * 3 + 2] = v;
        }
        float[] aces = new float[hdr.Length];
        float[] agx = new float[hdr.Length];
        ImageColorOps.ApplyAcesToneMap(hdr, aces);
        ImageColorOps.ApplyAgxToneMap(hdr, agx);

        for (int p = 0; p < 33; p++)
        {
            Assert.InRange(aces[p * 3], 0f, 1f);
            Assert.InRange(agx[p * 3], 0f, 1f);
            if (p > 0)
            {
                Assert.True(aces[p * 3] >= aces[(p - 1) * 3] - 1e-6f);
                Assert.True(agx[p * 3] >= agx[(p - 1) * 3] - 1e-3f);
            }
        }

        // Bayer 4x4 & 8x8 dither mean preservation on mid-gray
        float[] gray = new float[32 * 32 * 3];
        Array.Fill(gray, 0.5f);
        byte[] d4 = new byte[gray.Length];
        byte[] d8 = new byte[gray.Length];
        ImageColorOps.ApplyBayerDither4x4(gray, 32, 32, d4, quantizationLevels: 4);
        ImageColorOps.ApplyBayerDither8x8(gray, 32, 32, d8, quantizationLevels: 4);
        double avg4 = d4.Average(b => (double)b);
        double avg8 = d8.Average(b => (double)b);
        Assert.InRange(avg4, 115.0, 140.0);
        Assert.InRange(avg8, 115.0, 140.0);
    }

    // =========================================================================
    // 4. JpegDecoder (Real Repo Assets) + MjpegEncoder + SaveMjpegAvi + Y4mWriter
    // =========================================================================

    [Fact]
    public void JpegDecoder_DecodesRealRepositoryAssets_BannerAndOverview()
    {
        string? bannerPath = FindRepoAsset(Path.Combine("assets", "banner.jpg"));
        string? overviewPath = FindRepoAsset(Path.Combine("assets", "overview.jpg"));
        Assert.NotNull(bannerPath);
        Assert.NotNull(overviewPath);

        // banner.jpg: 1600x460 4:4:4 Baseline DCT
        var (bannerRgb, bw, bh) = ImageDecoder.Load(bannerPath!);
        Assert.Equal(1600, bw);
        Assert.Equal(460, bh);
        Assert.Equal(bw * bh * 3, bannerRgb.Length);
        Assert.True(ComputeByteStdDev(bannerRgb) > 20.0, "Decoded banner.jpg has unexpectedly low pixel variance.");

        // overview.jpg: 1280x720 4:2:0 Baseline DCT
        var (overviewRgb, ow, oh) = JpegDecoder.Load(overviewPath!);
        Assert.Equal(1280, ow);
        Assert.Equal(720, oh);
        Assert.Equal(ow * oh * 3, overviewRgb.Length);
        Assert.True(ComputeByteStdDev(overviewRgb) > 20.0, "Decoded overview.jpg has unexpectedly low pixel variance.");
    }

    [Theory]
    [InlineData(256, 192, true)]
    [InlineData(130, 74, true)]
    [InlineData(128, 96, false)]
    public void MjpegEncoder_RoundtripsThroughJpegDecoder_Exceeds34DbPsnr(int w, int h, bool subsample420)
    {
        byte[] src = MakePhotographicTestRgb(w, h);
        byte[] jpeg = MjpegEncoder.EncodeFrame(src, w, h, quality: 90, subsample420: subsample420);

        Assert.Equal(0xFF, jpeg[0]);
        Assert.Equal(0xD8, jpeg[1]);
        Assert.Equal(0xFF, jpeg[^2]);
        Assert.Equal(0xD9, jpeg[^1]);

        var (dec, dw, dh) = JpegDecoder.Decode(jpeg);
        Assert.Equal(w, dw);
        Assert.Equal(h, dh);
        double psnr = ComputePsnr(src, dec);
        Assert.True(psnr > 34.0, $"Expected MjpegEncoder->JpegDecoder PSNR > 34 dB ({w}x{h}, 420={subsample420}), got {psnr:F2} dB");
    }

    [Fact]
    public void AviWriter_SaveMjpegAvi_CompressesOver4xAndFramesDecodeCleanly()
    {
        const int w = 160, h = 120;
        var frames = Enumerable.Range(0, 4).Select(f => MakeSmoothGradientRgb(w, h, f * 5)).ToList();
        string rawAvi = Path.Combine(Path.GetTempPath(), $"glacier_raw_{Guid.NewGuid():N}.avi");
        string mjpegAvi = Path.Combine(Path.GetTempPath(), $"glacier_mjpg_{Guid.NewGuid():N}.avi");
        try
        {
            AviWriter.SaveAvi(rawAvi, frames, w, h, fps: 12);
            AviWriter.SaveMjpegAvi(mjpegAvi, frames, w, h, fps: 12, quality: 85);

            long rawLen = new FileInfo(rawAvi).Length;
            long mjpgLen = new FileInfo(mjpegAvi).Length;
            Assert.True(mjpgLen * 4 < rawLen, $"Expected MJPEG AVI < 25% of raw AVI, got {mjpgLen} vs {rawLen}");

            byte[] aviBytes = File.ReadAllBytes(mjpegAvi);
            string ascii = System.Text.Encoding.ASCII.GetString(aviBytes);
            Assert.Contains("MJPG", ascii);
            Assert.Contains("idx1", ascii);

            // Locate first '00dc' JPEG chunk inside movi and verify it decodes via JpegDecoder
            int dcPos = IndexOfAscii(aviBytes, "00dc"u8);
            Assert.True(dcPos > 0);
            int jpegLen = (int)BinaryPrimitives.ReadUInt32LittleEndian(aviBytes.AsSpan(dcPos + 4, 4));
            var (decFrame0, dw, dh) = JpegDecoder.Decode(aviBytes.AsSpan(dcPos + 8, jpegLen));
            Assert.Equal(w, dw);
            Assert.Equal(h, dh);
            Assert.True(ComputePsnr(frames[0], decFrame0) > 32.0);
        }
        finally
        {
            if (File.Exists(rawAvi)) File.Delete(rawAvi);
            if (File.Exists(mjpegAvi)) File.Delete(mjpegAvi);
        }
    }

    [Fact]
    public void Y4mWriter_AndY4mReader_StreamRoundtrip_Exceeds40DbPsnr()
    {
        const int w = 128, h = 96;
        var frames = new List<byte[]>
        {
            MakePhotographicTestRgb(w, h),
            MakeSmoothGradientRgb(w, h, seed: 4),
            MakeSmoothGradientRgb(w, h, seed: 9)
        };

        using var ms = new MemoryStream();
        Y4mWriter.WriteY4m(ms, frames, w, h, fps: 16, ColorMatrix.Bt709Full);
        ms.Position = 0;

        using var reader = new Y4mReader(ms, leaveOpen: true);
        Assert.Equal(w, reader.Width);
        Assert.Equal(h, reader.Height);
        Assert.Equal(16, reader.FpsNumerator);
        Assert.Equal(1, reader.FpsDenominator);
        Assert.Equal("420jpeg", reader.Chroma);

        var decoded = reader.ReadAllFramesAsRgb(ColorMatrix.Bt709Full);
        Assert.Equal(frames.Count, decoded.Count);
        for (int f = 0; f < frames.Count; f++)
        {
            double psnr = ComputePsnr(frames[f], decoded[f]);
            Assert.True(psnr > 40.0, $"Y4M roundtrip frame {f} PSNR {psnr:F2} dB <= 40 dB");
        }
    }

    // =========================================================================
    // 5. GifWriter: Wu+Oklab Quality & Temporal Dirty-Rect Delta Compression
    // =========================================================================

    [Fact]
    public void GifWriter_WuOklab_BeatsLegacyMedianCut_AndTemporalDeltaShrinksSizeOver50Pct()
    {
        const int w = 128, h = 96;
        byte[] richFrame = MakePhotographicTestRgb(w, h);

        byte[] wuGif = GifWriter.EncodeGif([richFrame], w, h, fps: 10, new GifEncodingOptions
        {
            Quantizer = GifQuantizerMode.WuOklab,
            Dither = GifDitherMode.None
        });
        byte[] mcGif = GifWriter.EncodeGif([richFrame], w, h, fps: 10, new GifEncodingOptions
        {
            Quantizer = GifQuantizerMode.MedianCut,
            Dither = GifDitherMode.None
        });

        var decWu = GifOracleDecoder.Decode(wuGif);
        var decMc = GifOracleDecoder.Decode(mcGif);
        double psnrWu = ComputePsnr(richFrame, ExpandIndexedToRgb(decWu.Frames[0].Indices, decWu.GlobalColorTable!));
        double psnrMc = ComputePsnr(richFrame, ExpandIndexedToRgb(decMc.Frames[0].Indices, decMc.GlobalColorTable!));
        Assert.True(psnrWu >= psnrMc, $"Expected Wu+Oklab PSNR ({psnrWu:F2} dB) >= MedianCut ({psnrMc:F2} dB)");

        // Temporal delta test: static rich background with a small 16x16 moving bright square over 8 frames
        var animFrames = new List<byte[]>(8);
        for (int f = 0; f < 8; f++)
        {
            byte[] frame = (byte[])richFrame.Clone();
            int bx = 10 + f * 12;
            for (int y = 40; y < 56; y++)
            {
                for (int x = bx; x < bx + 16; x++)
                {
                    int o = (y * w + x) * 3;
                    frame[o] = 250; frame[o + 1] = 240; frame[o + 2] = 20;
                }
            }
            animFrames.Add(frame);
        }

        byte[] fullGif = GifWriter.EncodeGif(animFrames, w, h, fps: 12, GifEncodingOptions.Default);
        byte[] deltaGif = GifWriter.EncodeGif(animFrames, w, h, fps: 12, GifEncodingOptions.HighCompression);

        Assert.True(deltaGif.Length * 2 < fullGif.Length,
            $"Expected temporal delta GIF < 50% of full GIF, got {deltaGif.Length} vs {fullGif.Length} bytes");

        var decDelta = GifOracleDecoder.Decode(deltaGif);
        Assert.Equal(8, decDelta.Frames.Count);
        Assert.Equal(w, decDelta.Frames[0].Width);
        Assert.Equal(h, decDelta.Frames[0].Height);
        // Subsequent frames must have tight cropped dirty rectangles strictly smaller than full frame
        for (int f = 1; f < 8; f++)
        {
            Assert.True(decDelta.Frames[f].Width < w || decDelta.Frames[f].Height < h,
                $"Expected frame {f} dirty rect < {w}x{h}, got {decDelta.Frames[f].Width}x{decDelta.Frames[f].Height}");
        }
    }

    // =========================================================================
    // 6. VisionPreprocessor (NaViT Dynamic Grid) & VisualTokenCompressor (DivPrune + ToMe)
    // =========================================================================

    [Theory]
    [InlineData(1920, 1080)]
    [InlineData(1080, 1920)]
    [InlineData(448, 448)]
    [InlineData(3000, 1000)]
    [InlineData(96, 64)]
    public void VisionPreprocessor_ComputeDynamicGrid_RespectsFactorAndPixelBudget(int srcW, int srcH)
    {
        const int patch = 14, merge = 2;
        int minPx = 64 * 28 * 28;
        int maxPx = 512 * 28 * 28;

        var grid = VisionPreprocessor.ComputeDynamicGrid(srcW, srcH, patch, merge, minPx, maxPx);
        int factor = patch * merge;

        Assert.Equal(0, grid.TargetWidth % factor);
        Assert.Equal(0, grid.TargetHeight % factor);
        Assert.True((long)grid.TargetWidth * grid.TargetHeight <= maxPx);
        Assert.Equal(grid.TargetWidth / patch, grid.GridW);
        Assert.Equal(grid.TargetHeight / patch, grid.GridH);
        Assert.Equal(grid.GridW * grid.GridH, grid.PatchCount);
        Assert.Equal((grid.GridW / merge) * (grid.GridH / merge), grid.MergedTokenCount);

        // Aspect ratio preserved closely (within factor rounding)
        double srcRatio = (double)srcW / srcH;
        double dstRatio = (double)grid.TargetWidth / grid.TargetHeight;
        Assert.InRange(dstRatio / srcRatio, 0.70, 1.43);
    }

    [Fact]
    public void VisionPreprocessor_ExtractDynamicPatches_ProducesFiniteNormalizedPatches()
    {
        byte[] img = MakePhotographicTestRgb(320, 180);
        var (patches, grid) = VisionPreprocessor.ExtractDynamicPatches(
            img, 320, 180, channels: 3, patchSize: 14, spatialMergeFactor: 2,
            minPixels: 16 * 28 * 28, maxPixels: 64 * 28 * 28, useSigLipNorm: true);

        Assert.Equal(grid.PatchCount * 14 * 14 * 3, patches.Length);
        for (int i = 0; i < patches.Length; i++)
        {
            Assert.False(float.IsNaN(patches[i]));
            Assert.InRange(patches[i], -1.01f, 1.01f);
        }
    }

    [Fact]
    public void VisualTokenCompressor_DivPrune_Achieves100PctClusterRecallOn10Clusters()
    {
        const int numClusters = 10;
        const int perCluster = 10;
        const int totalTokens = numClusters * perCluster;
        const int dim = 32;

        // Build 10 mutually orthogonal cluster prototypes with tiny perturbations
        float[] tokens = new float[totalTokens * dim];
        var rng = new Random(42);
        for (int c = 0; c < numClusters; c++)
        {
            for (int m = 0; m < perCluster; m++)
            {
                int tok = c * perCluster + m;
                int off = tok * dim;
                tokens[off + c * 3] = 1.0f;
                for (int d = 0; d < dim; d++)
                {
                    tokens[off + d] += (float)(rng.NextDouble() * 0.02 - 0.01);
                }
            }
        }

        int[] selected = VisualTokenCompressor.SelectDivPruneIndices(tokens, totalTokens, dim, keepCount: numClusters);
        Assert.Equal(numClusters, selected.Length);

        // Must be sorted ascending and cover all 10 distinct clusters (100% recall)
        var coveredClusters = new HashSet<int>();
        for (int i = 0; i < selected.Length; i++)
        {
            if (i > 0) Assert.True(selected[i] > selected[i - 1], "DivPrune indices must be strictly ascending.");
            coveredClusters.Add(selected[i] / perCluster);
        }
        Assert.Equal(numClusters, coveredClusters.Count);

        float[] compressed = new float[numClusters * dim];
        int kept = VisualTokenCompressor.CompressDivPrune(tokens, totalTokens, dim, numClusters, compressed);
        Assert.Equal(numClusters, kept);
    }

    [Fact]
    public void VisualTokenCompressor_ToMe_ConservesMassCentroidAndProportionalAttention()
    {
        const int tokenCount = 32;
        const int dim = 24;
        float[] tokens = new float[tokenCount * dim];
        var rng = new Random(99);
        for (int t = 0; t < tokenCount; t++)
        {
            int grp = t / 4; // Duplicate-heavy groups so BSM finds clear merges
            for (int d = 0; d < dim; d++)
            {
                tokens[t * dim + d] = MathF.Sin((grp + 1) * 0.7f + d * 0.3f) + (float)(rng.NextDouble() * 0.05);
            }
        }

        var res = VisualTokenCompressor.MergeTokensBipartite(tokens, tokenCount, dim, mergeCount: 10);
        Assert.Equal(tokenCount - 10, res.OutputTokenCount);
        Assert.Equal(res.OutputTokenCount, res.TokenMasses.Length);

        // 1. Exact total token mass conservation: sum(s_out) == tokenCount
        float totalMass = res.TokenMasses.Sum();
        Assert.InRange(MathF.Abs(totalMass - tokenCount), 0f, 1e-4f);

        // 2. Exact mass-weighted centroid conservation: sum(s_out * x_out) == sum(x_in)
        for (int d = 0; d < dim; d++)
        {
            double inSum = 0.0;
            for (int t = 0; t < tokenCount; t++) inSum += tokens[t * dim + d];

            double outSum = 0.0;
            for (int t = 0; t < res.OutputTokenCount; t++)
                outSum += res.TokenMasses[t] * res.MergedTokens[t * dim + d];

            Assert.InRange(Math.Abs(inSum - outSum), 0.0, 1e-3);
        }

        // 3. Exact Proportional Attention equivalence: 2 identical keys + 1 distinct key vs merged (mass=2, 1)
        float[] logitsFull = [1.5f, 1.5f, 0.4f];
        float[] probsFull = Softmax(logitsFull);
        float mergedProbExpected = probsFull[0] + probsFull[1];

        float[] logitsMerged = [1.5f, 0.4f];
        float[] masses = [2.0f, 1.0f];
        VisualTokenCompressor.ApplyProportionalAttentionLogBias(logitsMerged, masses);
        float[] probsMerged = Softmax(logitsMerged);

        Assert.InRange(MathF.Abs(probsMerged[0] - mergedProbExpected), 0f, 1e-6f);
        Assert.InRange(MathF.Abs(probsMerged[1] - probsFull[2]), 0f, 1e-6f);
    }

    // =========================================================================
    // Test Helpers
    // =========================================================================

    private static float[] Softmax(float[] x)
    {
        float max = x.Max();
        float[] e = new float[x.Length];
        float sum = 0f;
        for (int i = 0; i < x.Length; i++) { e[i] = MathF.Exp(x[i] - max); sum += e[i]; }
        for (int i = 0; i < x.Length; i++) e[i] /= sum;
        return e;
    }

    private static double ComputeByteStdDev(byte[] data)
    {
        double mean = 0.0;
        for (int i = 0; i < data.Length; i++) mean += data[i];
        mean /= data.Length;
        double var = 0.0;
        for (int i = 0; i < data.Length; i++) { double d = data[i] - mean; var += d * d; }
        return Math.Sqrt(var / data.Length);
    }

    private static byte[] ExpandIndexedToRgb(byte[] indices, byte[] gct)
    {
        byte[] rgb = new byte[indices.Length * 3];
        for (int i = 0; i < indices.Length; i++)
        {
            int pi = indices[i] * 3;
            rgb[i * 3] = gct[pi];
            rgb[i * 3 + 1] = gct[pi + 1];
            rgb[i * 3 + 2] = gct[pi + 2];
        }
        return rgb;
    }

    private static int IndexOfAscii(byte[] haystack, ReadOnlySpan<byte> needle)
    {
        for (int i = 0; i <= haystack.Length - needle.Length; i++)
        {
            if (haystack.AsSpan(i, needle.Length).SequenceEqual(needle)) return i;
        }
        return -1;
    }

    private static byte[] BuildSyntheticPng(
        int width, int height, byte bitDepth, byte colorType,
        byte[] rawFilteredScanlines, byte[]? plte, byte[]? trns)
    {
        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);

        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(0, 4), (uint)width);
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(4, 4), (uint)height);
        ihdr[8] = bitDepth;
        ihdr[9] = colorType;
        WritePngChunk(ms, "IHDR"u8, ihdr);

        if (plte != null) WritePngChunk(ms, "PLTE"u8, plte);
        if (trns != null) WritePngChunk(ms, "tRNS"u8, trns);

        using var idatMs = new MemoryStream();
        using (var zlib = new ZLibStream(idatMs, CompressionLevel.Fastest, leaveOpen: true))
        {
            zlib.Write(rawFilteredScanlines, 0, rawFilteredScanlines.Length);
        }
        WritePngChunk(ms, "IDAT"u8, idatMs.ToArray());
        WritePngChunk(ms, "IEND"u8, ReadOnlySpan<byte>.Empty);
        return ms.ToArray();
    }

    private static void WritePngChunk(Stream s, ReadOnlySpan<byte> type, ReadOnlySpan<byte> data)
    {
        Span<byte> b4 = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(b4, (uint)data.Length);
        s.Write(b4);
        s.Write(type);
        if (!data.IsEmpty) s.Write(data);
        BinaryPrimitives.WriteUInt32BigEndian(b4, PngFilterPrimitives.ComputeChunkCrc32(type, data));
        s.Write(b4);
    }
}
