namespace Glacier.Media.Video.Ltx2;

using System;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;

/// <summary>
/// Weight storage precision for native LTX-2 linear projections.
/// Matches <see cref="MediaGpuRuntime"/> CUDA/HIP batched GEMM kernels with zero Python conversion.
/// </summary>
public enum Ltx2WeightPrecision
{
    /// <summary>Lossless 16-bit bfloat16 (2 bytes/element).</summary>
    Bf16 = 0,
    /// <summary>GGML Q8_0 block quantization (34 bytes per 32 elements, INT8 Matrix-Core fast path).</summary>
    Q8_0 = 1,
    /// <summary>GGML Q4_0 block quantization (18 bytes per 32 elements, ~3.56x smaller than BF16).</summary>
    Q4_0 = 2,
    /// <summary>GGML Q4_K super-block quantization (144 bytes per 256 elements, INT8 Matrix-Core fast path).</summary>
    Q4_K = 3
}

/// <summary>
/// Zero-dependency GGML-compatible BF16/Q8_0/Q4_0/Q4_K packer, optional distilled-LoRA fuser,
/// and SIMD CPU reference quantized GEMM matching <see cref="MediaGpuRuntime"/> layouts bit-for-bit.
/// </summary>
public static unsafe class Ltx2WeightQuantizer
{
    public const int BlockSize = 32;
    public const int SuperBlockSize = 256;
    public const int Q8_0BlockBytes = 34;  // 2-byte fp16 scale + 32 x sbyte
    public const int Q4_0BlockBytes = 18;  // 2-byte fp16 scale + 16 x packed 4-bit nibbles
    public const int Q4_KBlockBytes = 144; // 2B d (fp16) + 2B dmin (fp16) + 12B scales/mins + 128B qs

    public static GgufType ToGgufType(Ltx2WeightPrecision precision) => precision switch
    {
        Ltx2WeightPrecision.Bf16 => GgufType.BF16,
        Ltx2WeightPrecision.Q8_0 => GgufType.Q8_0,
        Ltx2WeightPrecision.Q4_0 => GgufType.Q4_0,
        Ltx2WeightPrecision.Q4_K => GgufType.Q4_K,
        _ => throw new ArgumentOutOfRangeException(nameof(precision), precision, "Unsupported LTX-2 weight precision.")
    };

    public static long GetEncodedByteSize(int rows, int cols, Ltx2WeightPrecision precision)
    {
        if (rows < 0 || cols < 0)
            throw new ArgumentOutOfRangeException(nameof(rows), "Matrix dimensions must be non-negative.");
        if (precision is Ltx2WeightPrecision.Q8_0 or Ltx2WeightPrecision.Q4_0 && (cols % BlockSize) != 0)
            throw new ArgumentException($"Columns ({cols}) must be a multiple of {BlockSize} for {precision} quantization.", nameof(cols));
        if (precision == Ltx2WeightPrecision.Q4_K && (cols % SuperBlockSize) != 0)
            throw new ArgumentException($"Columns ({cols}) must be a multiple of {SuperBlockSize} for Q4_K quantization.", nameof(cols));

        return precision switch
        {
            Ltx2WeightPrecision.Bf16 => checked((long)rows * cols * 2L),
            Ltx2WeightPrecision.Q8_0 => checked((long)rows * (cols / BlockSize) * Q8_0BlockBytes),
            Ltx2WeightPrecision.Q4_0 => checked((long)rows * (cols / BlockSize) * Q4_0BlockBytes),
            Ltx2WeightPrecision.Q4_K => checked((long)rows * (cols / SuperBlockSize) * Q4_KBlockBytes),
            _ => throw new ArgumentOutOfRangeException(nameof(precision))
        };
    }

    public static void QuantizeFloatToPrecision(ReadOnlySpan<float> src, Span<byte> dst, int rows, int cols, Ltx2WeightPrecision precision)
    {
        switch (precision)
        {
            case Ltx2WeightPrecision.Bf16:
            {
                int count = checked(rows * cols);
                if (dst.Length < count * 2)
                    throw new ArgumentException("Destination buffer too small for BF16.", nameof(dst));
                for (int i = 0; i < count; i++)
                {
                    BinaryPrimitives.WriteUInt16LittleEndian(dst.Slice(i * 2, 2), ShardedSafetensorsStore.FloatToBf16(src[i]));
                }
                break;
            }
            case Ltx2WeightPrecision.Q8_0:
                QuantizeFloatToQ8_0(src, dst, rows, cols);
                break;
            case Ltx2WeightPrecision.Q4_0:
                QuantizeFloatToQ4_0(src, dst, rows, cols);
                break;
            case Ltx2WeightPrecision.Q4_K:
                QuantizeFloatToQ4_K(src, dst, rows, cols);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(precision));
        }
    }

    public static void QuantizeBf16ToQ8_0(ReadOnlySpan<ushort> bf16, Span<byte> dst, int rows, int cols)
    {
        if (cols % BlockSize != 0)
            throw new ArgumentException($"Columns ({cols}) must be divisible by {BlockSize}.", nameof(cols));
        int blocksPerRow = cols / BlockSize;
        long totalBlocks = (long)rows * blocksPerRow;
        if (dst.Length < totalBlocks * Q8_0BlockBytes)
            throw new ArgumentException("Destination buffer too small for Q8_0.", nameof(dst));

        Span<float> blockVals = stackalloc float[BlockSize];
        int dstOff = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                int baseIdx = rowBase + b * BlockSize;
                float amax = 0f;
                for (int k = 0; k < BlockSize; k++)
                {
                    float v = ShardedSafetensorsStore.Bf16ToFloat(bf16[baseIdx + k]);
                    blockVals[k] = v;
                    float av = MathF.Abs(v);
                    if (av > amax) amax = av;
                }
                WriteQ8_0Block(blockVals, amax, dst.Slice(dstOff, Q8_0BlockBytes));
                dstOff += Q8_0BlockBytes;
            }
        }
    }

    public static void QuantizeFloatToQ8_0(ReadOnlySpan<float> src, Span<byte> dst, int rows, int cols)
    {
        if (cols % BlockSize != 0)
            throw new ArgumentException($"Columns ({cols}) must be divisible by {BlockSize}.", nameof(cols));
        int blocksPerRow = cols / BlockSize;
        long totalBlocks = (long)rows * blocksPerRow;
        if (dst.Length < totalBlocks * Q8_0BlockBytes)
            throw new ArgumentException("Destination buffer too small for Q8_0.", nameof(dst));

        int dstOff = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                ReadOnlySpan<float> block = src.Slice(rowBase + b * BlockSize, BlockSize);
                float amax = 0f;
                for (int k = 0; k < BlockSize; k++)
                {
                    float av = MathF.Abs(block[k]);
                    if (av > amax) amax = av;
                }
                WriteQ8_0Block(block, amax, dst.Slice(dstOff, Q8_0BlockBytes));
                dstOff += Q8_0BlockBytes;
            }
        }
    }

    /// <summary>
    /// Multi-core row-parallel <c>Q8_0</c> quantization (bit-identical to <see cref="QuantizeFloatToQ8_0"/>)
    /// used to accelerate large Video VAE encoder weight loading on cold start.
    /// </summary>
    public static void QuantizeFloatToQ8_0Parallel(float[] src, byte[] dst, int rows, int cols)
    {
        ArgumentNullException.ThrowIfNull(src);
        ArgumentNullException.ThrowIfNull(dst);
        if (cols % BlockSize != 0)
            throw new ArgumentException($"Columns ({cols}) must be divisible by {BlockSize}.", nameof(cols));
        int blocksPerRow = cols / BlockSize;
        long totalBlocks = (long)rows * blocksPerRow;
        if (dst.Length < totalBlocks * Q8_0BlockBytes)
            throw new ArgumentException("Destination buffer too small for Q8_0.", nameof(dst));

        if (rows < 32 || totalBlocks < 4096)
        {
            QuantizeFloatToQ8_0(src, dst, rows, cols);
            return;
        }

        int rowDstBytes = blocksPerRow * Q8_0BlockBytes;
        Parallel.For(0, rows, r =>
        {
            int rowBase = r * cols;
            int dstOff = r * rowDstBytes;
            for (int b = 0; b < blocksPerRow; b++)
            {
                ReadOnlySpan<float> block = src.AsSpan(rowBase + b * BlockSize, BlockSize);
                float amax = 0f;
                for (int k = 0; k < BlockSize; k++)
                {
                    float av = MathF.Abs(block[k]);
                    if (av > amax) amax = av;
                }
                WriteQ8_0Block(block, amax, dst.AsSpan(dstOff, Q8_0BlockBytes));
                dstOff += Q8_0BlockBytes;
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteQ8_0Block(ReadOnlySpan<float> block, float amax, Span<byte> outBlock)
    {
        float d = amax / 127f;
        Half dh = (Half)d;
        float dExact = (float)dh;
        float invD = dExact != 0f ? 1f / dExact : 0f;
        BinaryPrimitives.WriteUInt16LittleEndian(outBlock[..2], BitConverter.HalfToUInt16Bits(dh));
        for (int k = 0; k < BlockSize; k++)
        {
            int q = (int)MathF.Round(block[k] * invD);
            if (q > 127) q = 127;
            else if (q < -128) q = -128;
            outBlock[2 + k] = (byte)(sbyte)q;
        }
    }

    public static void QuantizeBf16ToQ4_0(ReadOnlySpan<ushort> bf16, Span<byte> dst, int rows, int cols)
    {
        if (cols % BlockSize != 0)
            throw new ArgumentException($"Columns ({cols}) must be divisible by {BlockSize}.", nameof(cols));
        int blocksPerRow = cols / BlockSize;
        long totalBlocks = (long)rows * blocksPerRow;
        if (dst.Length < totalBlocks * Q4_0BlockBytes)
            throw new ArgumentException("Destination buffer too small for Q4_0.", nameof(dst));

        Span<float> blockVals = stackalloc float[BlockSize];
        int dstOff = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                int baseIdx = rowBase + b * BlockSize;
                float amax = 0f;
                float maxSigned = 0f;
                for (int k = 0; k < BlockSize; k++)
                {
                    float v = ShardedSafetensorsStore.Bf16ToFloat(bf16[baseIdx + k]);
                    blockVals[k] = v;
                    float av = MathF.Abs(v);
                    if (av > amax)
                    {
                        amax = av;
                        maxSigned = v;
                    }
                }
                WriteQ4_0Block(blockVals, maxSigned, dst.Slice(dstOff, Q4_0BlockBytes));
                dstOff += Q4_0BlockBytes;
            }
        }
    }

    public static void QuantizeFloatToQ4_0(ReadOnlySpan<float> src, Span<byte> dst, int rows, int cols)
    {
        if (cols % BlockSize != 0)
            throw new ArgumentException($"Columns ({cols}) must be divisible by {BlockSize}.", nameof(cols));
        int blocksPerRow = cols / BlockSize;
        long totalBlocks = (long)rows * blocksPerRow;
        if (dst.Length < totalBlocks * Q4_0BlockBytes)
            throw new ArgumentException("Destination buffer too small for Q4_0.", nameof(dst));

        int dstOff = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                ReadOnlySpan<float> block = src.Slice(rowBase + b * BlockSize, BlockSize);
                float amax = 0f;
                float maxSigned = 0f;
                for (int k = 0; k < BlockSize; k++)
                {
                    float v = block[k];
                    float av = MathF.Abs(v);
                    if (av > amax)
                    {
                        amax = av;
                        maxSigned = v;
                    }
                }
                WriteQ4_0Block(block, maxSigned, dst.Slice(dstOff, Q4_0BlockBytes));
                dstOff += Q4_0BlockBytes;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteQ4_0Block(ReadOnlySpan<float> block, float maxSigned, Span<byte> outBlock)
    {
        // Canonical GGML Q4_0 encoding: d = maxSigned / -8.0, low nibble = [0..15], high nibble = [16..31]
        float d = maxSigned / -8.0f;
        Half dh = (Half)d;
        float dExact = (float)dh;
        float invD = dExact != 0f ? 1f / dExact : 0f;
        BinaryPrimitives.WriteUInt16LittleEndian(outBlock[..2], BitConverter.HalfToUInt16Bits(dh));
        for (int j = 0; j < 16; j++)
        {
            float v0 = block[j] * invD;
            float v1 = block[j + 16] * invD;
            int q0 = Math.Clamp((int)MathF.Truncate(v0 + 8.5f), 0, 15);
            int q1 = Math.Clamp((int)MathF.Truncate(v1 + 8.5f), 0, 15);
            outBlock[2 + j] = (byte)(q0 | (q1 << 4));
        }
    }

    public static void DequantizeQ8_0ToFloat(ReadOnlySpan<byte> q8, Span<float> dst, int rows, int cols)
    {
        int blocksPerRow = cols / BlockSize;
        int off = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float d = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(q8.Slice(off, 2)));
                int baseIdx = rowBase + b * BlockSize;
                for (int k = 0; k < BlockSize; k++)
                    dst[baseIdx + k] = (sbyte)q8[off + 2 + k] * d;
                off += Q8_0BlockBytes;
            }
        }
    }

    public static void DequantizeQ4_0ToFloat(ReadOnlySpan<byte> q4, Span<float> dst, int rows, int cols)
    {
        int blocksPerRow = cols / BlockSize;
        int off = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                float d = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(q4.Slice(off, 2)));
                int baseIdx = rowBase + b * BlockSize;
                for (int j = 0; j < 16; j++)
                {
                    byte packed = q4[off + 2 + j];
                    dst[baseIdx + j] = ((packed & 0x0F) - 8) * d;
                    dst[baseIdx + j + 16] = ((packed >> 4) - 8) * d;
                }
                off += Q4_0BlockBytes;
            }
        }
    }

    public static void QuantizeFloatToQ4_K(ReadOnlySpan<float> src, Span<byte> dst, int rows, int cols)
    {
        if (cols % SuperBlockSize != 0)
            throw new ArgumentException($"Columns ({cols}) must be divisible by {SuperBlockSize}.", nameof(cols));
        int blocksPerRow = cols / SuperBlockSize;
        long totalBlocks = (long)rows * blocksPerRow;
        if (dst.Length < totalBlocks * Q4_KBlockBytes)
            throw new ArgumentException("Destination buffer too small for Q4_K.", nameof(dst));

        Span<float> subScales = stackalloc float[8];
        Span<float> subMins = stackalloc float[8];
        Span<byte> qScales = stackalloc byte[8];
        Span<byte> qMins = stackalloc byte[8];
        Span<byte> qVals = stackalloc byte[SuperBlockSize];

        int dstOff = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                ReadOnlySpan<float> sb = src.Slice(rowBase + b * SuperBlockSize, SuperBlockSize);
                float maxScale = 0f;
                float maxMin = 0f;

                for (int j = 0; j < 8; j++)
                {
                    ReadOnlySpan<float> group = sb.Slice(j * 32, 32);
                    float gMin = 0f;
                    float gMax = 0f;
                    for (int l = 0; l < 32; l++)
                    {
                        float v = group[l];
                        if (v < gMin) gMin = v;
                        if (v > gMax) gMax = v;
                    }
                    // Asymmetric unsigned 4-bit range [0..15]: x ~ scale * q - min where min >= 0
                    float negMin = -gMin;
                    float scale = (gMax + negMin) / 15f;
                    subScales[j] = scale;
                    subMins[j] = negMin;
                    if (scale > maxScale) maxScale = scale;
                    if (negMin > maxMin) maxMin = negMin;
                }

                float d = maxScale / 63f;
                float dmin = maxMin / 63f;
                Half dh = (Half)d;
                Half dmh = (Half)dmin;
                float dExact = (float)dh;
                float dminExact = (float)dmh;
                float invD = dExact > 0f ? 1f / dExact : 0f;
                float invDmin = dminExact > 0f ? 1f / dminExact : 0f;

                Span<byte> outBlk = dst.Slice(dstOff, Q4_KBlockBytes);
                BinaryPrimitives.WriteUInt16LittleEndian(outBlk[..2], BitConverter.HalfToUInt16Bits(dh));
                BinaryPrimitives.WriteUInt16LittleEndian(outBlk.Slice(2, 2), BitConverter.HalfToUInt16Bits(dmh));

                for (int j = 0; j < 8; j++)
                {
                    int qsc = dExact > 0f ? Math.Clamp((int)MathF.Round(subScales[j] * invD), 0, 63) : 0;
                    int qm = dminExact > 0f ? Math.Clamp((int)MathF.Round(subMins[j] * invDmin), 0, 63) : 0;
                    qScales[j] = (byte)qsc;
                    qMins[j] = (byte)qm;

                    float effScale = dExact * qsc;
                    float effMin = dminExact * qm;
                    float invEff = effScale > 0f ? 1f / effScale : 0f;
                    int gOff = j * 32;
                    for (int l = 0; l < 32; l++)
                    {
                        int q = effScale > 0f ? Math.Clamp((int)MathF.Round((sb[gOff + l] + effMin) * invEff), 0, 15) : 0;
                        qVals[gOff + l] = (byte)q;
                    }
                }

                // Exact GGML Q4_K 12-byte packed 6-bit scales/mins matching GetScaleMinK4
                Span<byte> scBytes = outBlk.Slice(4, 12);
                for (int j = 0; j < 4; j++)
                {
                    scBytes[j] = (byte)(qScales[j] & 63);
                    scBytes[j + 4] = (byte)(qMins[j] & 63);
                }
                for (int j = 4; j < 8; j++)
                {
                    scBytes[j + 4] = (byte)((qScales[j] & 0x0F) | ((qMins[j] & 0x0F) << 4));
                    scBytes[j - 4] |= (byte)((qScales[j] >> 4) << 6);
                    scBytes[j] |= (byte)((qMins[j] >> 4) << 6);
                }

                // Pack 256 4-bit nibbles: low nibble = group 2*k, high nibble = group 2*k+1
                Span<byte> qs = outBlk.Slice(16, 128);
                for (int k = 0; k < 4; k++)
                {
                    int g0 = k * 64;
                    int g1 = g0 + 32;
                    int qOut = k * 32;
                    for (int l = 0; l < 32; l++)
                        qs[qOut + l] = (byte)(qVals[g0 + l] | (qVals[g1 + l] << 4));
                }

                dstOff += Q4_KBlockBytes;
            }
        }
    }

    public static void DequantizeQ4_KToFloat(ReadOnlySpan<byte> q4k, Span<float> dst, int rows, int cols)
    {
        int blocksPerRow = cols / SuperBlockSize;
        int off = 0;
        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int b = 0; b < blocksPerRow; b++)
            {
                ReadOnlySpan<byte> blk = q4k.Slice(off, Q4_KBlockBytes);
                float d = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(blk[..2]));
                float dmin = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(blk.Slice(2, 2)));
                ReadOnlySpan<byte> scBytes = blk.Slice(4, 12);
                ReadOnlySpan<byte> qs = blk.Slice(16, 128);
                int dstBase = rowBase + b * SuperBlockSize;

                for (int k = 0; k < 4; k++)
                {
                    int isIdx = k * 2;
                    GetScaleMinK4(isIdx, scBytes, out byte sc0, out byte m0);
                    GetScaleMinK4(isIdx + 1, scBytes, out byte sc1, out byte m1);
                    float d1 = d * sc0, min1 = dmin * m0;
                    float d2 = d * sc1, min2 = dmin * m1;
                    int qBase = k * 32;
                    int outBase = dstBase + k * 64;
                    for (int l = 0; l < 32; l++)
                    {
                        byte packed = qs[qBase + l];
                        dst[outBase + l] = d1 * (packed & 0x0F) - min1;
                        dst[outBase + 32 + l] = d2 * (packed >> 4) - min2;
                    }
                }
                off += Q4_KBlockBytes;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GetScaleMinK4(int j, ReadOnlySpan<byte> q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    /// <summary>
    /// Computes <c>Y[batch, rows] = X[batch, cols] * W[rows, cols]^T (+ bias)</c> directly from
    /// packed BF16/Q8_0/Q4_0 bytes using multi-core CPU SIMD-friendly inner loops.
    /// </summary>
    public static void MatMulQuantizedCpu(
        Ltx2WeightPrecision precision,
        ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> bias,
        ReadOnlySpan<float> x,
        Span<float> y,
        int cols,
        int rows,
        int batch)
    {
        fixed (byte* pW = weights)
        fixed (float* pB = bias)
        fixed (float* pX = x)
        fixed (float* pY = y)
        {
            byte* wPtr = pW;
            float* bPtr = bias.IsEmpty ? null : pB;
            float* xPtr = pX;
            float* yPtr = pY;
            int localCols = cols;
            int localRows = rows;
            int localBatch = batch;

            if (batch * (long)rows >= 4096)
            {
                Parallel.For(0, localBatch, t =>
                {
                    ComputeRow(precision, wPtr, bPtr, xPtr + t * localCols, yPtr + t * localRows, localCols, localRows);
                });
            }
            else
            {
                for (int t = 0; t < localBatch; t++)
                {
                    ComputeRow(precision, wPtr, bPtr, xPtr + t * localCols, yPtr + t * localRows, localCols, localRows);
                }
            }
        }
    }

    private static void ComputeRow(
        Ltx2WeightPrecision precision,
        byte* wPtr,
        float* bPtr,
        float* xRow,
        float* yRow,
        int cols,
        int rows)
    {
        switch (precision)
        {
            case Ltx2WeightPrecision.Bf16:
            {
                ushort* w = (ushort*)wPtr;
                for (int r = 0; r < rows; r++)
                {
                    ushort* wr = w + (long)r * cols;
                    float sum = bPtr != null ? bPtr[r] : 0f;
                    for (int c = 0; c < cols; c++)
                        sum += xRow[c] * BitConverter.UInt32BitsToSingle((uint)wr[c] << 16);
                    yRow[r] = sum;
                }
                break;
            }
            case Ltx2WeightPrecision.Q8_0:
            {
                int bpr = cols / BlockSize;
                long rowBytes = (long)bpr * Q8_0BlockBytes;
                for (int r = 0; r < rows; r++)
                {
                    byte* wr = wPtr + r * rowBytes;
                    float sum = bPtr != null ? bPtr[r] : 0f;
                    for (int b = 0; b < bpr; b++)
                    {
                        byte* blk = wr + b * Q8_0BlockBytes;
                        float d = (float)BitConverter.UInt16BitsToHalf(*(ushort*)blk);
                        sbyte* qs = (sbyte*)(blk + 2);
                        float* xb = xRow + b * BlockSize;
                        float bsum = 0f;
                        for (int k = 0; k < BlockSize; k++)
                            bsum += qs[k] * xb[k];
                        sum += bsum * d;
                    }
                    yRow[r] = sum;
                }
                break;
            }
            case Ltx2WeightPrecision.Q4_0:
            {
                int bpr = cols / BlockSize;
                long rowBytes = (long)bpr * Q4_0BlockBytes;
                for (int r = 0; r < rows; r++)
                {
                    byte* wr = wPtr + r * rowBytes;
                    float sum = bPtr != null ? bPtr[r] : 0f;
                    for (int b = 0; b < bpr; b++)
                    {
                        byte* blk = wr + b * Q4_0BlockBytes;
                        float d = (float)BitConverter.UInt16BitsToHalf(*(ushort*)blk);
                        byte* qs = blk + 2;
                        float* xb = xRow + b * BlockSize;
                        float bsum = 0f;
                        for (int j = 0; j < 16; j++)
                        {
                            byte packed = qs[j];
                            bsum += ((packed & 0x0F) - 8) * xb[j] + ((packed >> 4) - 8) * xb[j + 16];
                        }
                        sum += bsum * d;
                    }
                    yRow[r] = sum;
                }
                break;
            }
            case Ltx2WeightPrecision.Q4_K:
            {
                int bpr = cols / SuperBlockSize;
                long rowBytes = (long)bpr * Q4_KBlockBytes;
                for (int r = 0; r < rows; r++)
                {
                    byte* wr = wPtr + r * rowBytes;
                    float sum = bPtr != null ? bPtr[r] : 0f;
                    for (int b = 0; b < bpr; b++)
                    {
                        byte* blk = wr + b * Q4_KBlockBytes;
                        float d = (float)BitConverter.UInt16BitsToHalf(*(ushort*)blk);
                        float dmin = (float)BitConverter.UInt16BitsToHalf(*(ushort*)(blk + 2));
                        var scSpan = new ReadOnlySpan<byte>(blk + 4, 12);
                        byte* qs = blk + 16;
                        float* xb = xRow + b * SuperBlockSize;
                        for (int k = 0; k < 4; k++)
                        {
                            GetScaleMinK4(k * 2, scSpan, out byte sc0, out byte m0);
                            GetScaleMinK4(k * 2 + 1, scSpan, out byte sc1, out byte m1);
                            float d1 = d * sc0, min1 = dmin * m0;
                            float d2 = d * sc1, min2 = dmin * m1;
                            byte* qk = qs + k * 32;
                            float* xk = xb + k * 64;
                            for (int l = 0; l < 32; l++)
                            {
                                byte packed = qk[l];
                                sum += (d1 * (packed & 0x0F) - min1) * xk[l];
                                sum += (d2 * (packed >> 4) - min2) * xk[32 + l];
                            }
                        }
                    }
                    yRow[r] = sum;
                }
                break;
            }
        }
    }

    /// <summary>
    /// Mathematically fuses a LoRA adapter delta <c>W += (alpha / rank) * (B @ A)</c> into a float32 weight matrix
    /// <paramref name="baseWeight"/> of shape <c>[rows, cols]</c>.
    /// </summary>
    public static void FuseLoraDelta(
        Span<float> baseWeight,
        int rows,
        int cols,
        ReadOnlySpan<float> loraA,
        ReadOnlySpan<float> loraB,
        int rank,
        float alpha)
    {
        if (rank <= 0)
            throw new ArgumentOutOfRangeException(nameof(rank), "LoRA rank must be > 0.");
        if (loraA.Length != rank * cols)
            throw new ArgumentException($"loraA length {loraA.Length} != rank*cols ({rank * cols}).", nameof(loraA));
        if (loraB.Length != rows * rank)
            throw new ArgumentException($"loraB length {loraB.Length} != rows*rank ({rows * rank}).", nameof(loraB));

        float scale = alpha / rank;
        fixed (float* pW = baseWeight)
        fixed (float* pA = loraA)
        fixed (float* pB = loraB)
        {
            float* wPtr = pW;
            float* aPtr = pA;
            float* bPtr = pB;
            int localRows = rows;
            int localCols = cols;
            int localRank = rank;
            float localScale = scale;

            Action<int> computeRow = r =>
            {
                float* wRow = wPtr + (long)r * localCols;
                float* bRow = bPtr + (long)r * localRank;
                int vecWidth = Vector<float>.Count;
                for (int k = 0; k < localRank; k++)
                {
                    float bVal = bRow[k] * localScale;
                    if (bVal == 0f) continue;
                    float* aRow = aPtr + (long)k * localCols;
                    int c = 0;
                    if (Vector.IsHardwareAccelerated && localCols >= vecWidth)
                    {
                        var vB = new Vector<float>(bVal);
                        int limit = localCols - vecWidth;
                        for (; c <= limit; c += vecWidth)
                        {
                            var vW = Vector.Load(wRow + c);
                            var vA = Vector.Load(aRow + c);
                            Vector.Store(vW + vA * vB, wRow + c);
                        }
                    }
                    for (; c < localCols; c++)
                        wRow[c] += bVal * aRow[c];
                }
            };

            if (localRows * (long)localRank * localCols >= 1_000_000)
                Parallel.For(0, localRows, computeRow);
            else
                for (int r = 0; r < localRows; r++) computeRow(r);
        }
    }

    /// <summary>
    /// Attempts to locate and fuse matching distilled LoRA tensors from <paramref name="loraStore"/>
    /// into <paramref name="baseWeight"/> for a diffusers weight tensor key (e.g. <c>transformer_blocks.0.attn1.to_q.weight</c>).
    /// Maps Lightricks <c>diffusion_model.adaln_single.*</c> / <c>diffusion_model.audio_adaln_single.*</c> aliases cleanly.
    /// Returns <see langword="true"/> if a LoRA pair was found and fused.
    /// </summary>
    public static bool TryFuseFromStore(
        ShardedSafetensorsStore? loraStore,
        string baseWeightKey,
        Span<float> baseWeight,
        int rows,
        int cols)
    {
        if (loraStore == null || string.IsNullOrEmpty(baseWeightKey))
            return false;

        string stem = baseWeightKey.EndsWith(".weight", StringComparison.Ordinal)
            ? baseWeightKey[..^".weight".Length]
            : baseWeightKey;

        // Map diffusers key aliases to Lightricks distilled LoRA checkpoint keys
        string altStem = stem;
        if (stem.StartsWith("time_embed.", StringComparison.Ordinal))
            altStem = "adaln_single." + stem["time_embed.".Length..];
        else if (stem.StartsWith("audio_time_embed.", StringComparison.Ordinal))
            altStem = "audio_adaln_single." + stem["audio_time_embed.".Length..];

        string? aKey = FindKey(
            loraStore,
            $"{stem}.lora_A.weight",
            $"{stem}.lora_A.default.weight",
            $"transformer.{stem}.lora_A.weight",
            $"diffusion_model.{stem}.lora_A.weight",
            $"diffusion_model.{altStem}.lora_A.weight",
            $"{altStem}.lora_A.weight");
        string? bKey = FindKey(
            loraStore,
            $"{stem}.lora_B.weight",
            $"{stem}.lora_B.default.weight",
            $"transformer.{stem}.lora_B.weight",
            $"diffusion_model.{stem}.lora_B.weight",
            $"diffusion_model.{altStem}.lora_B.weight",
            $"{altStem}.lora_B.weight");
        if (aKey == null || bKey == null)
            return false;

        SafetensorsTensorInfo aInfo = loraStore.GetTensorInfo(aKey);
        SafetensorsTensorInfo bInfo = loraStore.GetTensorInfo(bKey);
        if (aInfo.Shape.Length != 2 || bInfo.Shape.Length != 2)
            return false;

        int rank = (int)aInfo.Shape[0];
        if ((int)aInfo.Shape[1] != cols || (int)bInfo.Shape[0] != rows || (int)bInfo.Shape[1] != rank)
            return false;

        float alpha = rank;
        string? alphaKey = FindKey(
            loraStore,
            $"{stem}.alpha",
            $"transformer.{stem}.alpha",
            $"diffusion_model.{stem}.alpha",
            $"diffusion_model.{altStem}.alpha",
            $"{altStem}.alpha");
        if (alphaKey != null && loraStore.GetTensorInfo(alphaKey).ElementCount == 1)
        {
            Span<float> aBuf = stackalloc float[1];
            loraStore.ReadAsFloat32(alphaKey, aBuf);
            alpha = aBuf[0];
        }

        float[] aVals = loraStore.ReadAsFloat32Array(aKey);
        float[] bVals = loraStore.ReadAsFloat32Array(bKey);
        FuseLoraDelta(baseWeight, rows, cols, aVals, bVals, rank, alpha);
        return true;
    }

    private static string? FindKey(ShardedSafetensorsStore store, params string[] candidates)
    {
        foreach (string c in candidates)
        {
            if (store.Contains(c))
                return c;
        }
        return null;
    }
}
