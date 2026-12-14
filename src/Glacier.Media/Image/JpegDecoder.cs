namespace Glacier.Media.Image;

using System;
using System.Buffers;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Pure C# .NET 10 Native AOT Baseline DCT JPEG (SOF0 / SOF1) Decoder.
/// Supports grayscale, 4:4:4, 4:2:2, 4:4:0, and 4:2:0 chroma subsampling, multi-table DQT/DHT segments,
/// restart intervals (DRI/RST0-7), and SIMD-accelerated separable 8x8 IDCT.
/// </summary>
public static unsafe class JpegDecoder
{
    /// <summary>Standard JPEG zig-zag scan order mapping scan index [0..63] to natural row-major [0..63].</summary>
    internal static readonly int[] ZigZagToNatural =
    [
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    ];

    // Precomputed orthonormal 8x8 cosine basis C[u, x] = alpha(u) * cos((2x + 1) * u * pi / 16)
    // Forward DCT: F = C * f * C^T; Inverse DCT: f = C^T * F * C
    internal static readonly float[] DctBasis = BuildDctBasis();
    internal static readonly float[] IdctBasis = BuildIdctBasis(); // Transpose of DctBasis

    private static float[] BuildDctBasis()
    {
        var c = new float[64];
        for (int u = 0; u < 8; u++)
        {
            double alpha = u == 0 ? Math.Sqrt(1.0 / 8.0) : Math.Sqrt(2.0 / 8.0);
            for (int x = 0; x < 8; x++)
            {
                c[u * 8 + x] = (float)(alpha * Math.Cos((2 * x + 1) * u * Math.PI / 16.0));
            }
        }
        return c;
    }

    private static float[] BuildIdctBasis()
    {
        var c = BuildDctBasis();
        var t = new float[64];
        for (int r = 0; r < 8; r++)
            for (int col = 0; col < 8; col++)
                t[r * 8 + col] = c[col * 8 + r];
        return t;
    }

    private sealed class HuffmanTable
    {
        public readonly int[] FastSymbol = new int[256]; // 8-bit fast lookup: -1 if len > 8
        public readonly byte[] FastLen = new byte[256];
        public readonly int[] MaxCode = new int[17];
        public readonly int[] ValOffset = new int[17];
        public readonly byte[] Values = new byte[256];

        public void Build(ReadOnlySpan<byte> counts, ReadOnlySpan<byte> symbols)
        {
            Array.Fill(FastSymbol, -1);
            Array.Clear(FastLen);
            Array.Clear(Values);

            int code = 0;
            int idx = 0;
            for (int len = 1; len <= 16; len++)
            {
                int cnt = counts[len - 1];
                if (cnt == 0)
                {
                    MaxCode[len] = -1;
                    ValOffset[len] = 0;
                }
                else
                {
                    ValOffset[len] = idx - code;
                    for (int i = 0; i < cnt; i++)
                    {
                        byte sym = symbols[idx];
                        Values[idx] = sym;
                        if (len <= 8)
                        {
                            int shift = 8 - len;
                            int basePrefix = code << shift;
                            int fillCount = 1 << shift;
                            for (int f = 0; f < fillCount; f++)
                            {
                                FastSymbol[basePrefix + f] = sym;
                                FastLen[basePrefix + f] = (byte)len;
                            }
                        }
                        code++;
                        idx++;
                    }
                    MaxCode[len] = code - 1;
                }
                code <<= 1;
            }
        }
    }

    private struct ComponentInfo
    {
        public int Id;
        public int HSamp;
        public int VSamp;
        public int QTableId;
        public int DcTableId;
        public int AcTableId;
        public int DcPredictor;
    }

    private ref struct JpegBitReader
    {
        private readonly ReadOnlySpan<byte> _data;
        private int _pos;
        private uint _bitBuf;
        private int _bitCount;
        private bool _hitMarker;

        public int Position => _pos;

        public JpegBitReader(ReadOnlySpan<byte> data, int startPos)
        {
            _data = data;
            _pos = startPos;
            _bitBuf = 0;
            _bitCount = 0;
            _hitMarker = false;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Fill()
        {
            while (_bitCount <= 24)
            {
                if (_hitMarker || _pos >= _data.Length)
                {
                    _bitBuf <<= 8;
                    _bitCount += 8;
                    continue;
                }

                byte b = _data[_pos++];
                if (b == 0xFF)
                {
                    // Skip any pad 0xFF bytes
                    while (_pos < _data.Length && _data[_pos] == 0xFF)
                        _pos++;

                    if (_pos >= _data.Length)
                    {
                        _hitMarker = true;
                        _bitBuf <<= 8;
                        _bitCount += 8;
                        continue;
                    }

                    byte next = _data[_pos++];
                    if (next == 0x00)
                    {
                        // Byte-stuffed literal 0xFF
                        _bitBuf = (_bitBuf << 8) | 0xFFu;
                        _bitCount += 8;
                    }
                    else
                    {
                        // Marker encountered (e.g., RSTm or EOI): rewind marker so caller can consume it
                        _pos -= 2;
                        _hitMarker = true;
                        _bitBuf <<= 8;
                        _bitCount += 8;
                    }
                }
                else
                {
                    _bitBuf = (_bitBuf << 8) | b;
                    _bitCount += 8;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int DecodeHuffman(HuffmanTable table)
        {
            if (_bitCount < 16) Fill();

            int peek8 = (int)((_bitBuf >> (_bitCount - 8)) & 0xFFu);
            int fastSym = table.FastSymbol[peek8];
            if (fastSym >= 0)
            {
                _bitCount -= table.FastLen[peek8];
                return fastSym;
            }

            int code = 0;
            for (int len = 1; len <= 16; len++)
            {
                if (_bitCount < 1) Fill();
                _bitCount--;
                code = (code << 1) | (int)((_bitBuf >> _bitCount) & 1u);
                if (code <= table.MaxCode[len])
                {
                    int valIdx = code + table.ValOffset[len];
                    if ((uint)valIdx >= (uint)table.Values.Length)
                        throw new InvalidDataException("Corrupt JPEG Huffman symbol index.");
                    return table.Values[valIdx];
                }
            }

            throw new InvalidDataException("Invalid JPEG Huffman code.");
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int ReadSignedBits(int count)
        {
            if (count == 0) return 0;
            if (_bitCount < count) Fill();
            _bitCount -= count;
            int v = (int)((_bitBuf >> _bitCount) & ((1u << count) - 1u));
            int threshold = 1 << (count - 1);
            if (v < threshold)
            {
                v -= (1 << count) - 1;
            }
            return v;
        }

        public void ConsumeRestartMarker()
        {
            _bitBuf = 0;
            _bitCount = 0;
            _hitMarker = false;

            while (_pos < _data.Length - 1)
            {
                if (_data[_pos] == 0xFF)
                {
                    while (_pos < _data.Length && _data[_pos] == 0xFF) _pos++;
                    if (_pos < _data.Length && _data[_pos] >= 0xD0 && _data[_pos] <= 0xD7)
                    {
                        _pos++;
                        return;
                    }
                    // If it was EOI or something else, leave positioned
                    return;
                }
                _pos++;
            }
        }
    }

    /// <summary>
    /// Decodes a Baseline DCT JPEG file from disk into packed 24-bit RGB pixels [width * height * 3].
    /// </summary>
    public static (byte[] rgbPixels, int width, int height) Load(string filePath)
        => Decode(File.ReadAllBytes(filePath));

    /// <summary>
    /// Decodes a Baseline DCT JPEG byte stream into packed 24-bit RGB pixels [width * height * 3].
    /// </summary>
    public static (byte[] rgbPixels, int width, int height) Decode(ReadOnlySpan<byte> jpegBytes)
    {
        if (jpegBytes.Length < 4 || jpegBytes[0] != 0xFF || jpegBytes[1] != 0xD8)
            throw new InvalidDataException("Invalid JPEG SOI signature (expected 0xFF 0xD8).");

        var qTables = new float[4][];
        var dcTables = new HuffmanTable?[4];
        var acTables = new HuffmanTable?[4];

        int width = 0, height = 0, numComponents = 0;
        var components = new ComponentInfo[4];
        int restartInterval = 0;
        bool foundSof = false;
        bool isRgbColorSpace = false;

        int pos = 2;
        while (pos < jpegBytes.Length - 1)
        {
            if (jpegBytes[pos] != 0xFF)
            {
                pos++;
                continue;
            }
            while (pos < jpegBytes.Length && jpegBytes[pos] == 0xFF) pos++;
            if (pos >= jpegBytes.Length) break;

            byte marker = jpegBytes[pos++];
            if (marker == 0xD9) break; // EOI
            if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) continue;

            if (pos + 2 > jpegBytes.Length)
                throw new InvalidDataException("Truncated JPEG marker length.");

            int segLen = (jpegBytes[pos] << 8) | jpegBytes[pos + 1];
            if (segLen < 2 || pos + segLen > jpegBytes.Length)
                throw new InvalidDataException($"Invalid JPEG marker 0x{marker:X2} segment length {segLen}.");

            int segStart = pos + 2;
            int segEnd = pos + segLen;

            switch (marker)
            {
                case 0xDB: // DQT (Define Quantization Table)
                {
                    int p = segStart;
                    while (p < segEnd)
                    {
                        byte info = jpegBytes[p++];
                        int precision = info >> 4; // 0 = 8-bit, 1 = 16-bit
                        int tq = info & 0x0F;
                        if (tq > 3) throw new InvalidDataException($"Invalid DQT table id {tq}.");

                        var qt = new float[64];
                        if (precision == 0)
                        {
                            if (p + 64 > segEnd) throw new InvalidDataException("Truncated 8-bit DQT.");
                            for (int i = 0; i < 64; i++) qt[ZigZagToNatural[i]] = jpegBytes[p++];
                        }
                        else
                        {
                            if (p + 128 > segEnd) throw new InvalidDataException("Truncated 16-bit DQT.");
                            for (int i = 0; i < 64; i++)
                            {
                                qt[ZigZagToNatural[i]] = (jpegBytes[p] << 8) | jpegBytes[p + 1];
                                p += 2;
                            }
                        }
                        qTables[tq] = qt;
                    }
                    break;
                }

                case 0xC4: // DHT (Define Huffman Table)
                {
                    int p = segStart;
                    while (p < segEnd)
                    {
                        if (p + 17 > segEnd) throw new InvalidDataException("Truncated DHT header.");
                        byte info = jpegBytes[p++];
                        int tc = info >> 4; // 0 = DC, 1 = AC
                        int th = info & 0x0F;
                        if (tc > 1 || th > 3) throw new InvalidDataException($"Invalid DHT class/id ({tc}/{th}).");

                        ReadOnlySpan<byte> counts = jpegBytes.Slice(p, 16);
                        p += 16;
                        int totalSyms = 0;
                        for (int i = 0; i < 16; i++) totalSyms += counts[i];
                        if (p + totalSyms > segEnd || totalSyms > 256)
                            throw new InvalidDataException("Truncated or oversized DHT symbol table.");

                        var ht = new HuffmanTable();
                        ht.Build(counts, jpegBytes.Slice(p, totalSyms));
                        p += totalSyms;

                        if (tc == 0) dcTables[th] = ht;
                        else acTables[th] = ht;
                    }
                    break;
                }

                case 0xC0: // SOF0 Baseline DCT
                case 0xC1: // SOF1 Extended Sequential DCT
                {
                    if (segEnd - segStart < 6) throw new InvalidDataException("Truncated SOF marker.");
                    byte precision = jpegBytes[segStart];
                    if (precision != 8) throw new NotSupportedException($"Only 8-bit JPEG precision supported (got {precision}).");

                    height = (jpegBytes[segStart + 1] << 8) | jpegBytes[segStart + 2];
                    width = (jpegBytes[segStart + 3] << 8) | jpegBytes[segStart + 4];
                    numComponents = jpegBytes[segStart + 5];

                    if (width <= 0 || height <= 0 || (long)width * height > 64_000_000L)
                        throw new InvalidDataException($"Invalid JPEG dimensions: {width}x{height}.");
                    if (numComponents != 1 && numComponents != 3)
                        throw new NotSupportedException($"Only 1-component (grayscale) and 3-component (YCbCr/RGB) JPEGs supported (got {numComponents}).");
                    if (segStart + 6 + numComponents * 3 > segEnd)
                        throw new InvalidDataException("Truncated SOF component specification.");

                    for (int c = 0; c < numComponents; c++)
                    {
                        int off = segStart + 6 + c * 3;
                        int id = jpegBytes[off];
                        int hv = jpegBytes[off + 1];
                        int qt = jpegBytes[off + 2];
                        int hSamp = hv >> 4;
                        int vSamp = hv & 0x0F;
                        if (hSamp < 1 || hSamp > 4 || vSamp < 1 || vSamp > 4 || qt > 3)
                            throw new InvalidDataException($"Invalid component sampling factors ({hSamp}x{vSamp}) or qt={qt}.");

                        components[c] = new ComponentInfo
                        {
                            Id = id,
                            HSamp = hSamp,
                            VSamp = vSamp,
                            QTableId = qt
                        };
                    }

                    if (numComponents == 3 && components[0].Id == 'R' && components[1].Id == 'G' && components[2].Id == 'B')
                    {
                        isRgbColorSpace = true;
                    }

                    foundSof = true;
                    break;
                }

                case 0xC2:
                    throw new NotSupportedException("Progressive JPEG (SOF2) is not supported by Baseline JpegDecoder.");

                case 0xDD: // DRI (Define Restart Interval)
                    if (segEnd - segStart >= 2)
                        restartInterval = (jpegBytes[segStart] << 8) | jpegBytes[segStart + 1];
                    break;

                case 0xEE: // APP14 Adobe marker (detect explicit RGB transform=0)
                    if (segEnd - segStart >= 12 &&
                        jpegBytes[segStart] == 'A' && jpegBytes[segStart + 1] == 'd' &&
                        jpegBytes[segStart + 2] == 'o' && jpegBytes[segStart + 3] == 'b' &&
                        jpegBytes[segStart + 4] == 'e' && jpegBytes[segStart + 11] == 0)
                    {
                        isRgbColorSpace = true;
                    }
                    break;

                case 0xDA: // SOS (Start of Scan)
                {
                    if (!foundSof) throw new InvalidDataException("JPEG SOS encountered before SOF0.");
                    int ns = jpegBytes[segStart];
                    if (ns != numComponents)
                        throw new NotSupportedException($"Non-interleaved multi-scan JPEG (ns={ns} != {numComponents}) is not supported.");

                    var scanOrder = new int[ns];
                    for (int s = 0; s < ns; s++)
                    {
                        int off = segStart + 1 + s * 2;
                        int cid = jpegBytes[off];
                        int tdta = jpegBytes[off + 1];
                        int compIdx = -1;
                        for (int c = 0; c < numComponents; c++)
                        {
                            if (components[c].Id == cid) { compIdx = c; break; }
                        }
                        if (compIdx < 0) throw new InvalidDataException($"Unknown SOS component id {cid}.");
                        components[compIdx].DcTableId = tdta >> 4;
                        components[compIdx].AcTableId = tdta & 0x0F;
                        scanOrder[s] = compIdx;
                    }

                    return DecodeEntropyScan(
                        jpegBytes,
                        segEnd,
                        width,
                        height,
                        numComponents,
                        components,
                        scanOrder,
                        qTables,
                        dcTables,
                        acTables,
                        restartInterval,
                        isRgbColorSpace);
                }
            }

            pos = segEnd;
        }

        throw new InvalidDataException("JPEG stream ended before SOS scan data.");
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static (byte[] rgbPixels, int width, int height) DecodeEntropyScan(
        ReadOnlySpan<byte> jpegBytes,
        int entropyStart,
        int width,
        int height,
        int numComponents,
        ComponentInfo[] components,
        int[] scanOrder,
        float[][] qTables,
        HuffmanTable?[] dcTables,
        HuffmanTable?[] acTables,
        int restartInterval,
        bool isRgbColorSpace)
    {
        int maxH = 1, maxV = 1;
        for (int c = 0; c < numComponents; c++)
        {
            if (components[c].HSamp > maxH) maxH = components[c].HSamp;
            if (components[c].VSamp > maxV) maxV = components[c].VSamp;
            if (qTables[components[c].QTableId] == null)
                throw new InvalidDataException($"Missing quantization table {components[c].QTableId}.");
            if (dcTables[components[c].DcTableId] == null || acTables[components[c].AcTableId] == null)
                throw new InvalidDataException("Missing Huffman table referenced by SOS.");
        }

        int mcuW = maxH * 8;
        int mcuH = maxV * 8;
        int mcusX = (width + mcuW - 1) / mcuW;
        int mcusY = (height + mcuH - 1) / mcuH;

        byte[] rgb = new byte[checked(width * height * 3)];
        var reader = new JpegBitReader(jpegBytes, entropyStart);

        // Per-component MCU plane buffers (max 4x4 blocks = 32x32 floats = 1024 floats each)
        float* comp0 = stackalloc float[1024];
        float* comp1 = stackalloc float[1024];
        float* comp2 = stackalloc float[1024];
        float* coeffs = stackalloc float[64];
        float* spatial = stackalloc float[64];

        int mcuCount = 0;

        fixed (float* pIdct = IdctBasis, pDct = DctBasis)
        fixed (byte* pRgb = rgb)
        {
            for (int my = 0; my < mcusY; my++)
            {
                for (int mx = 0; mx < mcusX; mx++)
                {
                    if (restartInterval > 0 && mcuCount > 0 && (mcuCount % restartInterval) == 0)
                    {
                        reader.ConsumeRestartMarker();
                        for (int c = 0; c < numComponents; c++) components[c].DcPredictor = 0;
                    }

                    // Decode every block in this MCU
                    for (int s = 0; s < scanOrder.Length; s++)
                    {
                        int cIdx = scanOrder[s];
                        ref var comp = ref components[cIdx];
                        float[] qt = qTables[comp.QTableId];
                        HuffmanTable dcTable = dcTables[comp.DcTableId]!;
                        HuffmanTable acTable = acTables[comp.AcTableId]!;
                        float* compPlane = cIdx == 0 ? comp0 : (cIdx == 1 ? comp1 : comp2);
                        int planeStride = comp.HSamp * 8;

                        for (int bv = 0; bv < comp.VSamp; bv++)
                        {
                            for (int bh = 0; bh < comp.HSamp; bh++)
                            {
                                new Span<float>(coeffs, 64).Clear();

                                // DC coefficient
                                int dcLen = reader.DecodeHuffman(dcTable);
                                int dcDiff = reader.ReadSignedBits(dcLen);
                                comp.DcPredictor += dcDiff;
                                coeffs[0] = comp.DcPredictor * qt[0];

                                // AC coefficients (1..63 in zig-zag order)
                                int k = 1;
                                while (k < 64)
                                {
                                    int rs = reader.DecodeHuffman(acTable);
                                    if (rs == 0) break; // EOB
                                    int run = rs >> 4;
                                    int size = rs & 0x0F;
                                    if (size == 0)
                                    {
                                        if (run == 15) { k += 16; continue; } // ZRL
                                        break;
                                    }
                                    k += run;
                                    if (k >= 64) break;
                                    int acVal = reader.ReadSignedBits(size);
                                    int natIdx = ZigZagToNatural[k];
                                    coeffs[natIdx] = acVal * qt[natIdx];
                                    k++;
                                }

                                // 8x8 Separable IDCT: spatial = C^T * coeffs * C
                                Idct8x8(coeffs, spatial, pIdct, pDct);

                                // Store 8x8 block into component MCU plane
                                int dstBaseY = bv * 8;
                                int dstBaseX = bh * 8;
                                for (int r = 0; r < 8; r++)
                                {
                                    float* dstRow = compPlane + (dstBaseY + r) * planeStride + dstBaseX;
                                    float* srcRow = spatial + r * 8;
                                    for (int col = 0; col < 8; col++)
                                        dstRow[col] = srcRow[col] + 128.0f;
                                }
                            }
                        }
                    }

                    // Convert MCU planes to RGB24 inside image bounds
                    int baseY = my * mcuH;
                    int baseX = mx * mcuW;
                    int copyH = Math.Min(mcuH, height - baseY);
                    int copyW = Math.Min(mcuW, width - baseX);

                    if (numComponents == 1)
                    {
                        int stride0 = components[0].HSamp * 8;
                        for (int py = 0; py < copyH; py++)
                        {
                            byte* dstRow = pRgb + (nint)(baseY + py) * width * 3 + baseX * 3;
                            float* srcRow = comp0 + py * stride0;
                            for (int px = 0; px < copyW; px++)
                            {
                                byte g = ClampByte(srcRow[px]);
                                dstRow[px * 3] = g;
                                dstRow[px * 3 + 1] = g;
                                dstRow[px * 3 + 2] = g;
                            }
                        }
                    }
                    else
                    {
                        int h0 = components[0].HSamp, v0 = components[0].VSamp, s0 = h0 * 8;
                        int h1 = components[1].HSamp, v1 = components[1].VSamp, s1 = h1 * 8;
                        int h2 = components[2].HSamp, v2 = components[2].VSamp, s2 = h2 * 8;

                        for (int py = 0; py < copyH; py++)
                        {
                            int y0 = (py * v0) / maxV;
                            int y1 = (py * v1) / maxV;
                            int y2 = (py * v2) / maxV;
                            byte* dstRow = pRgb + (nint)(baseY + py) * width * 3 + baseX * 3;

                            for (int px = 0; px < copyW; px++)
                            {
                                float c0 = comp0[y0 * s0 + (px * h0) / maxH];
                                float c1 = comp1[y1 * s1 + (px * h1) / maxH];
                                float c2 = comp2[y2 * s2 + (px * h2) / maxH];

                                if (isRgbColorSpace)
                                {
                                    dstRow[px * 3] = ClampByte(c0);
                                    dstRow[px * 3 + 1] = ClampByte(c1);
                                    dstRow[px * 3 + 2] = ClampByte(c2);
                                }
                                else
                                {
                                    float cb = c1 - 128.0f;
                                    float cr = c2 - 128.0f;
                                    float r = c0 + 1.402f * cr;
                                    float g = c0 - 0.344136f * cb - 0.714136f * cr;
                                    float b = c0 + 1.772f * cb;
                                    dstRow[px * 3] = ClampByte(r);
                                    dstRow[px * 3 + 1] = ClampByte(g);
                                    dstRow[px * 3 + 2] = ClampByte(b);
                                }
                            }
                        }
                    }

                    mcuCount++;
                }
            }
        }

        return (rgb, width, height);
    }

    /// <summary>
    /// Exact SIMD separable 8x8 2D Inverse DCT: <c>dst = C^T * src * C</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    internal static void Idct8x8(float* src, float* dst, float* idctBasis, float* dctBasis)
    {
        float* tmp = stackalloc float[64];

        if (Vector256.IsHardwareAccelerated)
        {
            // tmp = src * C (row i of tmp = sum_k src[i,k] * C[k, :])
            var c0 = Vector256.Load(dctBasis + 0);
            var c1 = Vector256.Load(dctBasis + 8);
            var c2 = Vector256.Load(dctBasis + 16);
            var c3 = Vector256.Load(dctBasis + 24);
            var c4 = Vector256.Load(dctBasis + 32);
            var c5 = Vector256.Load(dctBasis + 40);
            var c6 = Vector256.Load(dctBasis + 48);
            var c7 = Vector256.Load(dctBasis + 56);

            for (int r = 0; r < 8; r++)
            {
                float* sr = src + r * 8;
                var acc = Vector256.Create(sr[0]) * c0;
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[1]), c1, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[2]), c2, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[3]), c3, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[4]), c4, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[5]), c5, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[6]), c6, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(sr[7]), c7, acc);
                acc.Store(tmp + r * 8);
            }

            // dst = C^T * tmp (row y of dst = sum_u idctBasis[y, u] * tmp[u, :])
            var t0 = Vector256.Load(tmp + 0);
            var t1 = Vector256.Load(tmp + 8);
            var t2 = Vector256.Load(tmp + 16);
            var t3 = Vector256.Load(tmp + 24);
            var t4 = Vector256.Load(tmp + 32);
            var t5 = Vector256.Load(tmp + 40);
            var t6 = Vector256.Load(tmp + 48);
            var t7 = Vector256.Load(tmp + 56);

            for (int y = 0; y < 8; y++)
            {
                float* br = idctBasis + y * 8;
                var acc = Vector256.Create(br[0]) * t0;
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(br[1]), t1, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(br[2]), t2, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(br[3]), t3, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(br[4]), t4, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(br[5]), t5, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(br[6]), t6, acc);
                acc = Vector256.FusedMultiplyAdd(Vector256.Create(br[7]), t7, acc);
                acc.Store(dst + y * 8);
            }
            return;
        }

        // Scalar fallback
        for (int r = 0; r < 8; r++)
        {
            for (int x = 0; x < 8; x++)
            {
                float s = 0f;
                for (int u = 0; u < 8; u++) s += src[r * 8 + u] * dctBasis[u * 8 + x];
                tmp[r * 8 + x] = s;
            }
        }
        for (int y = 0; y < 8; y++)
        {
            for (int x = 0; x < 8; x++)
            {
                float s = 0f;
                for (int v = 0; v < 8; v++) s += idctBasis[y * 8 + v] * tmp[v * 8 + x];
                dst[y * 8 + x] = s;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte ClampByte(float v)
    {
        int iv = (int)(v + 0.5f);
        if (iv < 0) return 0;
        if (iv > 255) return 255;
        return (byte)iv;
    }
}
