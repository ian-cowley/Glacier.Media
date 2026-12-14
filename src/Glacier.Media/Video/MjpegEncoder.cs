namespace Glacier.Media.Video;

using System;
using System.Buffers;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Glacier.Media.Image;

/// <summary>
/// Pure C# .NET 10 Native AOT Baseline DCT JPEG (SOF0) frame encoder for Motion-JPEG (MJPEG) video streams
/// and standalone JPEG image compression. Shares orthonormal 8x8 DCT/zig-zag tables with <see cref="JpegDecoder"/>
/// and accelerates forward 8x8 DCT via SIMD FMA with zero external dependencies.
/// </summary>
public static unsafe class MjpegEncoder
{
    // Standard ITU-T T.81 Annex K luminance quantization table (natural order)
    private static readonly byte[] BaseLumQuant =
    [
        16, 11, 10, 16,  24,  40,  51,  61,
        12, 12, 14, 19,  26,  58,  60,  55,
        14, 13, 16, 24,  40,  57,  69,  56,
        14, 17, 22, 29,  51,  87,  80,  62,
        18, 22, 37, 56,  68, 109, 103,  77,
        24, 35, 55, 64,  81, 104, 113,  92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103,  99
    ];

    // Standard ITU-T T.81 Annex K chrominance quantization table (natural order)
    private static readonly byte[] BaseChromQuant =
    [
        17, 18, 24, 47, 99, 99, 99, 99,
        18, 21, 26, 66, 99, 99, 99, 99,
        24, 26, 56, 99, 99, 99, 99, 99,
        47, 66, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99
    ];

    // Standard ITU-T T.81 Annex K Huffman specifications
    private static readonly byte[] DcLumBits = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    private static readonly byte[] DcLumVals = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    private static readonly byte[] DcChromBits = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    private static readonly byte[] DcChromVals = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    private static readonly byte[] AcLumBits = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
    private static readonly byte[] AcLumVals =
    [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
        0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
        0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
        0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
        0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
        0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
        0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
        0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
        0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
        0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
        0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA
    ];

    private static readonly byte[] AcChromBits = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
    private static readonly byte[] AcChromVals =
    [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
        0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
        0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
        0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
        0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
        0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
        0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
        0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
        0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
        0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
        0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
        0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
        0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
        0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA
    ];

    private static readonly (ushort Code, byte Len)[] DcLumLut = BuildEncodeLut(DcLumBits, DcLumVals);
    private static readonly (ushort Code, byte Len)[] DcChromLut = BuildEncodeLut(DcChromBits, DcChromVals);
    private static readonly (ushort Code, byte Len)[] AcLumLut = BuildEncodeLut(AcLumBits, AcLumVals);
    private static readonly (ushort Code, byte Len)[] AcChromLut = BuildEncodeLut(AcChromBits, AcChromVals);

    private static (ushort Code, byte Len)[] BuildEncodeLut(byte[] bits, byte[] vals)
    {
        var lut = new (ushort Code, byte Len)[256];
        ushort code = 0;
        int idx = 0;
        for (int len = 1; len <= 16; len++)
        {
            int count = bits[len - 1];
            for (int i = 0; i < count; i++)
            {
                lut[vals[idx++]] = (code, (byte)len);
                code++;
            }
            code <<= 1;
        }
        return lut;
    }

    private ref struct JpegBitWriter
    {
        private readonly MemoryStream _stream;
        private uint _bitBuf;
        private int _bitCount;

        public JpegBitWriter(MemoryStream stream)
        {
            _stream = stream;
            _bitBuf = 0;
            _bitCount = 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void WriteBits(uint value, int count)
        {
            if (count <= 0) return;
            _bitBuf = (_bitBuf << count) | (value & ((1u << count) - 1u));
            _bitCount += count;
            while (_bitCount >= 8)
            {
                _bitCount -= 8;
                byte b = (byte)((_bitBuf >> _bitCount) & 0xFFu);
                _stream.WriteByte(b);
                if (b == 0xFF)
                {
                    _stream.WriteByte(0x00); // JPEG byte stuffing
                }
            }
        }

        public void Flush()
        {
            if (_bitCount > 0)
            {
                // Pad remaining bits in final byte with 1s per ITU-T T.81
                int pad = 8 - _bitCount;
                WriteBits((1u << pad) - 1u, pad);
            }
        }
    }

    /// <summary>
    /// Encodes a 24-bit RGB frame into a complete Baseline DCT JFIF JPEG byte array.
    /// </summary>
    /// <param name="rgbPixels">Packed 24-bit RGB buffer (<c>width * height * 3</c> bytes).</param>
    /// <param name="width">Frame width in pixels.</param>
    /// <param name="height">Frame height in pixels.</param>
    /// <param name="quality">JPEG quality factor in [1..100] (default 85).</param>
    /// <param name="subsample420">If true, uses 4:2:0 chroma subsampling (smaller); if false, uses 4:4:4 (sharper chroma).</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static byte[] EncodeFrame(
        ReadOnlySpan<byte> rgbPixels,
        int width,
        int height,
        int quality = 85,
        bool subsample420 = true)
    {
        if (width <= 0 || height <= 0 || width > 65535 || height > 65535)
            throw new ArgumentOutOfRangeException(nameof(width), "JPEG dimensions must be in [1..65535].");
        if (rgbPixels.Length < checked(width * height * 3))
            throw new ArgumentException("RGB pixel buffer too small.", nameof(rgbPixels));

        quality = Math.Clamp(quality, 1, 100);
        int scale = quality < 50 ? 5000 / quality : 200 - quality * 2;

        byte* qLum = stackalloc byte[64];
        byte* qChrom = stackalloc byte[64];
        float* invQLum = stackalloc float[64];
        float* invQChrom = stackalloc float[64];

        for (int i = 0; i < 64; i++)
        {
            int ql = Math.Clamp((BaseLumQuant[i] * scale + 50) / 100, 1, 255);
            int qc = Math.Clamp((BaseChromQuant[i] * scale + 50) / 100, 1, 255);
            qLum[i] = (byte)ql;
            qChrom[i] = (byte)qc;
            invQLum[i] = 1.0f / ql;
            invQChrom[i] = 1.0f / qc;
        }

        using var ms = new MemoryStream(Math.Max(1024, width * height / 4));

        // 1. SOI
        ms.WriteByte(0xFF); ms.WriteByte(0xD8);

        // 2. APP0 JFIF header
        ms.Write([0xFF, 0xE0, 0x00, 0x10, (byte)'J', (byte)'F', (byte)'I', (byte)'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00]);

        // 3. DQT (Luminance table 0 + Chrominance table 1, written in zig-zag order)
        WriteDqt(ms, 0, qLum);
        WriteDqt(ms, 1, qChrom);

        // 4. SOF0 (Baseline DCT)
        ms.WriteByte(0xFF); ms.WriteByte(0xC0);
        ms.WriteByte(0x00); ms.WriteByte(0x11); // length 17
        ms.WriteByte(8); // 8-bit precision
        ms.WriteByte((byte)(height >> 8)); ms.WriteByte((byte)(height & 0xFF));
        ms.WriteByte((byte)(width >> 8)); ms.WriteByte((byte)(width & 0xFF));
        ms.WriteByte(3); // 3 components (Y, Cb, Cr)
        // Component 1 (Y)
        ms.WriteByte(1); ms.WriteByte(subsample420 ? (byte)0x22 : (byte)0x11); ms.WriteByte(0);
        // Component 2 (Cb)
        ms.WriteByte(2); ms.WriteByte(0x11); ms.WriteByte(1);
        // Component 3 (Cr)
        ms.WriteByte(3); ms.WriteByte(0x11); ms.WriteByte(1);

        // 5. DHT (Standard Annex K DC/AC Luminance & Chrominance tables)
        WriteDht(ms, 0x00, DcLumBits, DcLumVals);
        WriteDht(ms, 0x10, AcLumBits, AcLumVals);
        WriteDht(ms, 0x01, DcChromBits, DcChromVals);
        WriteDht(ms, 0x11, AcChromBits, AcChromVals);

        // 6. SOS (Start of Scan)
        ms.Write([0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00]);

        // 7. Encode MCUs
        var bw = new JpegBitWriter(ms);
        int prevDcY = 0, prevDcCb = 0, prevDcCr = 0;

        float* blockY = stackalloc float[64];
        float* blockCb = stackalloc float[64];
        float* blockCr = stackalloc float[64];
        float* dctOut = stackalloc float[64];
        int* qCoeffs = stackalloc int[64];

        fixed (byte* pRgb = rgbPixels)
        fixed (float* pDct = JpegDecoder.DctBasis, pIdct = JpegDecoder.IdctBasis)
        {
            if (subsample420)
            {
                float* mcuCb = stackalloc float[64];
                float* mcuCr = stackalloc float[64];

                for (int my = 0; my < height; my += 16)
                {
                    for (int mx = 0; mx < width; mx += 16)
                    {
                        new Span<float>(mcuCb, 64).Clear();
                        new Span<float>(mcuCr, 64).Clear();

                        // 4 Y blocks in 2x2 order: (0,0), (0,8), (8,0), (8,8)
                        for (int bv = 0; bv < 2; bv++)
                        {
                            for (int bh = 0; bh < 2; bh++)
                            {
                                int bBaseY = my + bv * 8;
                                int bBaseX = mx + bh * 8;

                                for (int py = 0; py < 8; py++)
                                {
                                    int sy = Math.Min(bBaseY + py, height - 1);
                                    byte* row = pRgb + (nint)sy * width * 3;
                                    int cRow = (bv * 4 + (py >> 1)) * 8;

                                    for (int px = 0; px < 8; px++)
                                    {
                                        int sx = Math.Min(bBaseX + px, width - 1);
                                        byte* p = row + sx * 3;
                                        float r = p[0], g = p[1], b = p[2];

                                        blockY[py * 8 + px] = (0.299f * r + 0.587f * g + 0.114f * b) - 128.0f;
                                        int cIdx = cRow + (bh * 4 + (px >> 1));
                                        mcuCb[cIdx] += -0.168736f * r - 0.331264f * g + 0.500000f * b;
                                        mcuCr[cIdx] +=  0.500000f * r - 0.418688f * g - 0.081312f * b;
                                    }
                                }

                                EncodeBlock(blockY, dctOut, qCoeffs, pDct, pIdct, invQLum, ref prevDcY, DcLumLut, AcLumLut, ref bw);
                            }
                        }

                        // Average 2x2 chroma sums
                        for (int i = 0; i < 64; i++)
                        {
                            mcuCb[i] *= 0.25f;
                            mcuCr[i] *= 0.25f;
                        }

                        EncodeBlock(mcuCb, dctOut, qCoeffs, pDct, pIdct, invQChrom, ref prevDcCb, DcChromLut, AcChromLut, ref bw);
                        EncodeBlock(mcuCr, dctOut, qCoeffs, pDct, pIdct, invQChrom, ref prevDcCr, DcChromLut, AcChromLut, ref bw);
                    }
                }
            }
            else
            {
                // 4:4:4 mode
                for (int my = 0; my < height; my += 8)
                {
                    for (int mx = 0; mx < width; mx += 8)
                    {
                        for (int py = 0; py < 8; py++)
                        {
                            int sy = Math.Min(my + py, height - 1);
                            byte* row = pRgb + (nint)sy * width * 3;
                            for (int px = 0; px < 8; px++)
                            {
                                int sx = Math.Min(mx + px, width - 1);
                                byte* p = row + sx * 3;
                                float r = p[0], g = p[1], b = p[2];
                                int idx = py * 8 + px;
                                blockY[idx] = (0.299f * r + 0.587f * g + 0.114f * b) - 128.0f;
                                blockCb[idx] = -0.168736f * r - 0.331264f * g + 0.500000f * b;
                                blockCr[idx] =  0.500000f * r - 0.418688f * g - 0.081312f * b;
                            }
                        }

                        EncodeBlock(blockY, dctOut, qCoeffs, pDct, pIdct, invQLum, ref prevDcY, DcLumLut, AcLumLut, ref bw);
                        EncodeBlock(blockCb, dctOut, qCoeffs, pDct, pIdct, invQChrom, ref prevDcCb, DcChromLut, AcChromLut, ref bw);
                        EncodeBlock(blockCr, dctOut, qCoeffs, pDct, pIdct, invQChrom, ref prevDcCr, DcChromLut, AcChromLut, ref bw);
                    }
                }
            }
        }

        bw.Flush();

        // 8. EOI
        ms.WriteByte(0xFF); ms.WriteByte(0xD9);
        return ms.ToArray();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static void EncodeBlock(
        float* spatial,
        float* dctOut,
        int* qCoeffs,
        float* dctBasis,
        float* idctBasis,
        float* invQuant,
        ref int prevDc,
        (ushort Code, byte Len)[] dcLut,
        (ushort Code, byte Len)[] acLut,
        ref JpegBitWriter bw)
    {
        // Forward 8x8 DCT: F = C * f * C^T
        Fdct8x8(spatial, dctOut, dctBasis, idctBasis);

        // Quantize in zig-zag order (clamped to ITU-T T.81 Baseline Huffman category ranges)
        int[] zz = JpegDecoder.ZigZagToNatural;
        qCoeffs[0] = Math.Clamp((int)MathF.Round(dctOut[0] * invQuant[0]), -1023, 1023);
        for (int k = 1; k < 64; k++)
        {
            int nat = zz[k];
            float v = dctOut[nat] * invQuant[nat];
            qCoeffs[k] = Math.Clamp((int)MathF.Round(v), -1023, 1023);
        }

        // Encode DC differential
        int dc = qCoeffs[0];
        int diff = Math.Clamp(dc - prevDc, -2047, 2047);
        prevDc = dc;
        int dcCat = BitCategory(diff);
        var (dcCode, dcLen) = dcLut[dcCat];
        bw.WriteBits(dcCode, dcLen);
        if (dcCat > 0)
        {
            uint mag = diff >= 0 ? (uint)diff : (uint)(diff + (1 << dcCat) - 1);
            bw.WriteBits(mag, dcCat);
        }

        // Encode AC coefficients (1..63)
        int zeroRun = 0;
        for (int k = 1; k < 64; k++)
        {
            int ac = qCoeffs[k];
            if (ac == 0)
            {
                zeroRun++;
                continue;
            }

            while (zeroRun >= 16)
            {
                var (zrlCode, zrlLen) = acLut[0xF0];
                bw.WriteBits(zrlCode, zrlLen);
                zeroRun -= 16;
            }

            int acCat = BitCategory(ac);
            int sym = (zeroRun << 4) | acCat;
            var (acCode, acLen) = acLut[sym];
            bw.WriteBits(acCode, acLen);

            uint mag = ac >= 0 ? (uint)ac : (uint)(ac + (1 << acCat) - 1);
            bw.WriteBits(mag, acCat);
            zeroRun = 0;
        }

        if (zeroRun > 0)
        {
            var (eobCode, eobLen) = acLut[0x00];
            bw.WriteBits(eobCode, eobLen);
        }
    }

    /// <summary>
    /// Exact SIMD separable 8x8 2D Forward DCT: <c>dst = C * src * C^T</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    internal static void Fdct8x8(float* src, float* dst, float* dctBasis, float* idctBasis)
    {
        float* tmp = stackalloc float[64];

        if (Vector256.IsHardwareAccelerated)
        {
            // tmp = src * C^T (row y of tmp = sum_x src[y, x] * idctBasis[x, :])
            var ct0 = Vector256.Load(idctBasis + 0);
            var ct1 = Vector256.Load(idctBasis + 8);
            var ct2 = Vector256.Load(idctBasis + 16);
            var ct3 = Vector256.Load(idctBasis + 24);
            var ct4 = Vector256.Load(idctBasis + 32);
            var ct5 = Vector256.Load(idctBasis + 40);
            var ct6 = Vector256.Load(idctBasis + 48);
            var ct7 = Vector256.Load(idctBasis + 56);

            for (int y = 0; y < 8; y++)
            {
                float* sr = src + y * 8;
                var acc = Vector256.Create(sr[0]) * ct0;
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[1]), ct1, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[2]), ct2, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[3]), ct3, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[4]), ct4, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[5]), ct5, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[6]), ct6, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[7]), ct7, acc);
                acc.Store(tmp + y * 8);
            }

            // dst = C * tmp (row u of dst = sum_y dctBasis[u, y] * tmp[y, :])
            var t0 = Vector256.Load(tmp + 0);
            var t1 = Vector256.Load(tmp + 8);
            var t2 = Vector256.Load(tmp + 16);
            var t3 = Vector256.Load(tmp + 24);
            var t4 = Vector256.Load(tmp + 32);
            var t5 = Vector256.Load(tmp + 40);
            var t6 = Vector256.Load(tmp + 48);
            var t7 = Vector256.Load(tmp + 56);

            for (int u = 0; u < 8; u++)
            {
                float* cr = dctBasis + u * 8;
                var acc = Vector256.Create(cr[0]) * t0;
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(cr[1]), t1, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(cr[2]), t2, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(cr[3]), t3, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(cr[4]), t4, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(cr[5]), t5, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(cr[6]), t6, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(cr[7]), t7, acc);
                acc.Store(dst + u * 8);
            }
            return;
        }

        // Scalar fallback
        for (int y = 0; y < 8; y++)
        {
            for (int v = 0; v < 8; v++)
            {
                float s = 0f;
                for (int x = 0; x < 8; x++) s += src[y * 8 + x] * idctBasis[x * 8 + v];
                tmp[y * 8 + v] = s;
            }
        }
        for (int u = 0; u < 8; u++)
        {
            for (int v = 0; v < 8; v++)
            {
                float s = 0f;
                for (int y = 0; y < 8; y++) s += dctBasis[u * 8 + y] * tmp[y * 8 + v];
                dst[u * 8 + v] = s;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BitCategory(int v)
    {
        if (v < 0) v = -v;
        if (v == 0) return 0;
        return 32 - System.Numerics.BitOperations.LeadingZeroCount((uint)v);
    }

    private static void WriteDqt(MemoryStream ms, byte tableId, byte* naturalTable)
    {
        ms.WriteByte(0xFF); ms.WriteByte(0xDB);
        ms.WriteByte(0x00); ms.WriteByte(67); // 2 + 1 + 64
        ms.WriteByte(tableId);
        int[] zz = JpegDecoder.ZigZagToNatural;
        for (int i = 0; i < 64; i++)
        {
            ms.WriteByte(naturalTable[zz[i]]);
        }
    }

    private static void WriteDht(MemoryStream ms, byte tcTh, byte[] bits, byte[] vals)
    {
        int len = 2 + 1 + 16 + vals.Length;
        ms.WriteByte(0xFF); ms.WriteByte(0xC4);
        ms.WriteByte((byte)(len >> 8)); ms.WriteByte((byte)(len & 0xFF));
        ms.WriteByte(tcTh);
        ms.Write(bits, 0, 16);
        ms.Write(vals, 0, vals.Length);
    }
}
