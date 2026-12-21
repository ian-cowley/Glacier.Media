namespace Glacier.Media;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// Shared PNG/APNG scanline filtering (None, Sub, Up, Average, Paeth) with AVX-512/AVX2
/// minimum-SAD adaptive filter selection and Slicing-by-8 IEEE 802.3 CRC-32 acceleration.
/// </summary>
public static unsafe class PngFilterPrimitives
{
    private static readonly uint[] CrcSliceTables = BuildSlicingBy8Tables();

    /// <summary>
    /// Computes the IEEE 802.3 CRC-32 of a PNG chunk (4-byte chunk type concatenated with payload).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static uint ComputeChunkCrc32(ReadOnlySpan<byte> chunkType, ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        crc = UpdateCrc32(crc, chunkType);
        if (!data.IsEmpty)
        {
            crc = UpdateCrc32(crc, data);
        }
        return crc ^ 0xFFFFFFFFu;
    }

    /// <summary>
    /// Computes the IEEE 802.3 CRC-32 of an APNG fdAT chunk (4-byte type + 4-byte sequence number + data).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static uint ComputeFdatCrc32(ReadOnlySpan<byte> chunkType, ReadOnlySpan<byte> seqBytes, ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        crc = UpdateCrc32(crc, chunkType);
        crc = UpdateCrc32(crc, seqBytes);
        if (!data.IsEmpty)
        {
            crc = UpdateCrc32(crc, data);
        }
        return crc ^ 0xFFFFFFFFu;
    }

    /// <summary>
    /// Updates a running CRC-32 accumulator using Slicing-by-8 (8 bytes/iteration, zero allocations).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static uint UpdateCrc32(uint crc, ReadOnlySpan<byte> data)
    {
        int len = data.Length;
        if (len == 0) return crc;

        fixed (byte* pData = data)
        fixed (uint* t = CrcSliceTables)
        {
            uint* t0 = t;
            uint* t1 = t + 256;
            uint* t2 = t + 512;
            uint* t3 = t + 768;
            uint* t4 = t + 1024;
            uint* t5 = t + 1280;
            uint* t6 = t + 1536;
            uint* t7 = t + 1792;

            int i = 0;
            if (BitConverter.IsLittleEndian)
            {
                while (i <= len - 8)
                {
                    uint one = *(uint*)(pData + i) ^ crc;
                    uint two = *(uint*)(pData + i + 4);
                    crc = t7[one & 0xFF] ^
                          t6[(one >> 8) & 0xFF] ^
                          t5[(one >> 16) & 0xFF] ^
                          t4[(one >> 24) & 0xFF] ^
                          t3[two & 0xFF] ^
                          t2[(two >> 8) & 0xFF] ^
                          t1[(two >> 16) & 0xFF] ^
                          t0[(two >> 24) & 0xFF];
                    i += 8;
                }
            }

            while (i < len)
            {
                crc = (crc >> 8) ^ t0[(crc ^ pData[i]) & 0xFF];
                i++;
            }
        }

        return crc;
    }

    /// <summary>
    /// Evaluates all 5 W3C PNG scanline filters (None, Sub, Up, Average, Paeth) and writes the
    /// minimum-SAD filtered scanline (with leading filter-type byte) into <paramref name="outFilteredRow"/>.
    /// Uses caller-supplied scratch buffer (length >= <c>currRow.Length * 4</c>) for zero GC allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static byte SelectAndApplyBestFilter(
        ReadOnlySpan<byte> currRow,
        ReadOnlySpan<byte> prevRow,
        int bytesPerPixel,
        Span<byte> outFilteredRow,
        Span<byte> scratch4Rows)
    {
        int rowLen = currRow.Length;
        if (bytesPerPixel < 0)
            throw new ArgumentOutOfRangeException(nameof(bytesPerPixel), "bytesPerPixel must be non-negative.");
        if (outFilteredRow.Length < rowLen + 1)
            throw new ArgumentException("Output filtered row buffer must be at least rowLen + 1 bytes.", nameof(outFilteredRow));
        if (scratch4Rows.Length < checked(rowLen * 4))
            throw new ArgumentException("Scratch buffer must be at least rowLen * 4 bytes.", nameof(scratch4Rows));

        bool hasPrev = !prevRow.IsEmpty;
        if (hasPrev && prevRow.Length < rowLen)
            throw new ArgumentException("Previous row buffer must be at least rowLen bytes.", nameof(prevRow));
        Span<byte> candSub = scratch4Rows.Slice(0, rowLen);
        Span<byte> candUp = scratch4Rows.Slice(rowLen, rowLen);
        Span<byte> candAvg = scratch4Rows.Slice(rowLen * 2, rowLen);
        Span<byte> candPaeth = scratch4Rows.Slice(rowLen * 3, rowLen);

        // 0: None
        long bestSad = ComputeSignedAbsSum(currRow);
        byte bestType = 0;

        // 1: Sub
        ApplySub(currRow, bytesPerPixel, candSub);
        long subSad = ComputeSignedAbsSum(candSub);
        if (subSad < bestSad)
        {
            bestSad = subSad;
            bestType = 1;
        }

        // 2: Up
        if (hasPrev)
        {
            ApplyUp(currRow, prevRow, candUp);
            long upSad = ComputeSignedAbsSum(candUp);
            if (upSad < bestSad)
            {
                bestSad = upSad;
                bestType = 2;
            }

            // 3: Average
            ApplyAverage(currRow, prevRow, bytesPerPixel, candAvg);
            long avgSad = ComputeSignedAbsSum(candAvg);
            if (avgSad < bestSad)
            {
                bestSad = avgSad;
                bestType = 3;
            }

            // 4: Paeth
            ApplyPaeth(currRow, prevRow, bytesPerPixel, candPaeth);
            long paethSad = ComputeSignedAbsSum(candPaeth);
            if (paethSad < bestSad)
            {
                bestType = 4;
            }
        }

        outFilteredRow[0] = bestType;
        Span<byte> payload = outFilteredRow.Slice(1, rowLen);
        switch (bestType)
        {
            case 0: currRow.CopyTo(payload); break;
            case 1: candSub.CopyTo(payload); break;
            case 2: candUp.CopyTo(payload); break;
            case 3: candAvg.CopyTo(payload); break;
            default: candPaeth.CopyTo(payload); break;
        }

        return bestType;
    }

    /// <summary>
    /// Reverses a W3C PNG scanline filter (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth) in place into <paramref name="currRow"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void UnfilterScanline(
        byte filterType,
        ReadOnlySpan<byte> rawRow,
        ReadOnlySpan<byte> prevRow,
        Span<byte> currRow,
        int bytesPerPixel)
    {
        int len = rawRow.Length;
        if (bytesPerPixel < 0)
            throw new ArgumentOutOfRangeException(nameof(bytesPerPixel), "bytesPerPixel must be non-negative.");
        if (currRow.Length < len)
            throw new ArgumentException("Output row buffer must be at least rawRow.Length bytes.", nameof(currRow));
        if (!prevRow.IsEmpty && prevRow.Length < len)
            throw new ArgumentException("Previous row buffer must be at least rawRow.Length bytes.", nameof(prevRow));
        switch (filterType)
        {
            case 0: // None
                rawRow.CopyTo(currRow);
                return;

            case 1: // Sub
            {
                fixed (byte* pRaw = rawRow, pCurr = currRow)
                {
                    int bpp = Math.Min(bytesPerPixel, len);
                    for (int i = 0; i < bpp; i++) pCurr[i] = pRaw[i];
                    for (int i = bpp; i < len; i++) pCurr[i] = (byte)(pRaw[i] + pCurr[i - bpp]);
                }
                return;
            }

            case 2: // Up (SIMD byte add!)
            {
                if (prevRow.IsEmpty)
                {
                    rawRow.CopyTo(currRow);
                    return;
                }
                fixed (byte* pRaw = rawRow, pPrev = prevRow, pCurr = currRow)
                {
                    int i = 0;
                    if (Vector512.IsHardwareAccelerated && len >= 64)
                    {
                        for (; i <= len - 64; i += 64)
                            (Vector512.Load(pRaw + i) + Vector512.Load(pPrev + i)).Store(pCurr + i);
                    }
                    if (Vector256.IsHardwareAccelerated && i <= len - 32)
                    {
                        for (; i <= len - 32; i += 32)
                            (Vector256.Load(pRaw + i) + Vector256.Load(pPrev + i)).Store(pCurr + i);
                    }
                    if (AdvSimd.IsSupported && i <= len - 16)
                    {
                        for (; i <= len - 16; i += 16)
                            AdvSimd.Add(Vector128.Load(pRaw + i), Vector128.Load(pPrev + i)).Store(pCurr + i);
                    }
                    else if (Vector128.IsHardwareAccelerated && i <= len - 16)
                    {
                        for (; i <= len - 16; i += 16)
                            (Vector128.Load(pRaw + i) + Vector128.Load(pPrev + i)).Store(pCurr + i);
                    }
                    for (; i < len; i++) pCurr[i] = (byte)(pRaw[i] + pPrev[i]);
                }
                return;
            }

            case 3: // Average
            {
                bool hasPrev = !prevRow.IsEmpty;
                fixed (byte* pRaw = rawRow, pPrev = prevRow, pCurr = currRow)
                {
                    int bpp = Math.Min(bytesPerPixel, len);
                    for (int i = 0; i < bpp; i++)
                    {
                        byte b = hasPrev ? pPrev[i] : (byte)0;
                        pCurr[i] = (byte)(pRaw[i] + (b >> 1));
                    }
                    for (int i = bpp; i < len; i++)
                    {
                        byte a = pCurr[i - bpp];
                        byte b = hasPrev ? pPrev[i] : (byte)0;
                        pCurr[i] = (byte)(pRaw[i] + ((a + b) >> 1));
                    }
                }
                return;
            }

            case 4: // Paeth
            {
                bool hasPrev = !prevRow.IsEmpty;
                fixed (byte* pRaw = rawRow, pPrev = prevRow, pCurr = currRow)
                {
                    int bpp = Math.Min(bytesPerPixel, len);
                    for (int i = 0; i < bpp; i++)
                    {
                        byte b = hasPrev ? pPrev[i] : (byte)0;
                        pCurr[i] = (byte)(pRaw[i] + b);
                    }
                    for (int i = bpp; i < len; i++)
                    {
                        byte a = pCurr[i - bpp];
                        byte b = hasPrev ? pPrev[i] : (byte)0;
                        byte c = hasPrev ? pPrev[i - bpp] : (byte)0;
                        pCurr[i] = (byte)(pRaw[i] + PaethPredictor(a, b, c));
                    }
                }
                return;
            }

            default:
                rawRow.CopyTo(currRow);
                return;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplySub(ReadOnlySpan<byte> curr, int bpp, Span<byte> dst)
    {
        int len = curr.Length;
        fixed (byte* pCurr = curr, pDst = dst)
        {
            int head = Math.Min(bpp, len);
            for (int i = 0; i < head; i++) pDst[i] = pCurr[i];
            int i2 = head;
            if (Vector512.IsHardwareAccelerated && len - i2 >= 64)
            {
                for (; i2 <= len - 64; i2 += 64)
                    (Vector512.Load(pCurr + i2) - Vector512.Load(pCurr + i2 - bpp)).Store(pDst + i2);
            }
            if (Vector256.IsHardwareAccelerated && len - i2 >= 32)
            {
                for (; i2 <= len - 32; i2 += 32)
                    (Vector256.Load(pCurr + i2) - Vector256.Load(pCurr + i2 - bpp)).Store(pDst + i2);
            }
            if (AdvSimd.IsSupported && len - i2 >= 16)
            {
                for (; i2 <= len - 16; i2 += 16)
                    AdvSimd.Subtract(Vector128.Load(pCurr + i2), Vector128.Load(pCurr + i2 - bpp)).Store(pDst + i2);
            }
            for (; i2 < len; i2++) pDst[i2] = (byte)(pCurr[i2] - pCurr[i2 - bpp]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyUp(ReadOnlySpan<byte> curr, ReadOnlySpan<byte> prev, Span<byte> dst)
    {
        int len = curr.Length;
        fixed (byte* pCurr = curr, pPrev = prev, pDst = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && len >= 64)
            {
                for (; i <= len - 64; i += 64)
                    (Vector512.Load(pCurr + i) - Vector512.Load(pPrev + i)).Store(pDst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= len - 32)
            {
                for (; i <= len - 32; i += 32)
                    (Vector256.Load(pCurr + i) - Vector256.Load(pPrev + i)).Store(pDst + i);
            }
            if (AdvSimd.IsSupported && i <= len - 16)
            {
                for (; i <= len - 16; i += 16)
                    AdvSimd.Subtract(Vector128.Load(pCurr + i), Vector128.Load(pPrev + i)).Store(pDst + i);
            }
            else if (Vector128.IsHardwareAccelerated && i <= len - 16)
            {
                for (; i <= len - 16; i += 16)
                    (Vector128.Load(pCurr + i) - Vector128.Load(pPrev + i)).Store(pDst + i);
            }
            for (; i < len; i++) pDst[i] = (byte)(pCurr[i] - pPrev[i]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyAverage(ReadOnlySpan<byte> curr, ReadOnlySpan<byte> prev, int bpp, Span<byte> dst)
    {
        int len = curr.Length;
        fixed (byte* pCurr = curr, pPrev = prev, pDst = dst)
        {
            int head = Math.Min(bpp, len);
            for (int i = 0; i < head; i++)
                pDst[i] = (byte)(pCurr[i] - (pPrev[i] >> 1));

            for (int i = head; i < len; i++)
                pDst[i] = (byte)(pCurr[i] - ((pCurr[i - bpp] + pPrev[i]) >> 1));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyPaeth(ReadOnlySpan<byte> curr, ReadOnlySpan<byte> prev, int bpp, Span<byte> dst)
    {
        int len = curr.Length;
        fixed (byte* pCurr = curr, pPrev = prev, pDst = dst)
        {
            int head = Math.Min(bpp, len);
            for (int i = 0; i < head; i++)
                pDst[i] = (byte)(pCurr[i] - pPrev[i]);

            for (int i = head; i < len; i++)
                pDst[i] = (byte)(pCurr[i] - PaethPredictor(pCurr[i - bpp], pPrev[i], pPrev[i - bpp]));
        }
    }

    /// <summary>
    /// Computes the standard libpng minimum-entropy heuristic: sum of |sbyte(b)| across the filtered row
    /// using AVX-512BW / AVX2 <c>VPSADBW</c> over absolute signed residuals.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static long ComputeSignedAbsSum(ReadOnlySpan<byte> row)
    {
        int len = row.Length;
        ulong sum = 0;
        fixed (byte* p = row)
        {
            int i = 0;
            if (Avx512BW.IsSupported && len >= 64)
            {
                var zero = Vector512<byte>.Zero;
                var acc = Vector512<ulong>.Zero;
                for (; i <= len - 64; i += 64)
                {
                    var v = Vector512.Load((sbyte*)(p + i));
                    // Abs(sbyte) handles -128 -> 0x80u = 128 correctly in unsigned byte space!
                    var absB = Vector512.Abs(v).AsByte();
                    acc += Avx512BW.SumAbsoluteDifferences(absB, zero).AsUInt64();
                }
                sum += Vector512.Sum(acc);
            }
            if (Avx2.IsSupported && i <= len - 32)
            {
                var zero = Vector256<byte>.Zero;
                var acc = Vector256<ulong>.Zero;
                for (; i <= len - 32; i += 32)
                {
                    var v = Vector256.Load((sbyte*)(p + i));
                    var absB = Vector256.Abs(v).AsByte();
                    acc += Avx2.SumAbsoluteDifferences(absB, zero).AsUInt64();
                }
                sum += Vector256.Sum(acc);
            }
            if (AdvSimd.IsSupported && i <= len - 16)
            {
                var acc = Vector128<ulong>.Zero;
                for (; i <= len - 16; i += 16)
                {
                    var v = Vector128.Load((sbyte*)(p + i));
                    // Abs(sbyte) handles -128 -> 0x80u = 128 correctly in unsigned byte space.
                    var absB = AdvSimd.Abs(v).AsByte();
                    var sum16 = AdvSimd.AddPairwiseWidening(absB);
                    var sum32 = AdvSimd.AddPairwiseWidening(sum16);
                    acc = AdvSimd.Add(acc, AdvSimd.AddPairwiseWidening(sum32));
                }
                sum += acc.GetElement(0) + acc.GetElement(1);
            }
            for (; i < len; i++)
            {
                int b = p[i];
                sum += (ulong)(b < 128 ? b : 256 - b);
            }
        }
        return (long)sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte PaethPredictor(byte a, byte b, byte c)
    {
        int p = a + b - c;
        int pa = Math.Abs(p - a);
        int pb = Math.Abs(p - b);
        int pc = Math.Abs(p - c);

        if (pa <= pb && pa <= pc) return a;
        if (pb <= pc) return b;
        return c;
    }

    private static uint[] BuildSlicingBy8Tables()
    {
        var tables = new uint[8 * 256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++)
            {
                c = (c & 1) != 0 ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            tables[n] = c;
        }
        for (int t = 1; t < 8; t++)
        {
            int prevOff = (t - 1) * 256;
            int currOff = t * 256;
            for (int n = 0; n < 256; n++)
            {
                uint prev = tables[prevOff + n];
                tables[currOff + n] = (prev >> 8) ^ tables[prev & 0xFF];
            }
        }
        return tables;
    }
}
