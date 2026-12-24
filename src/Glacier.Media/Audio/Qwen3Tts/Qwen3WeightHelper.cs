namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

/// <summary>
/// Linear projection tensor descriptor supporting zero-copy CPU mmap (<c>BF16</c>/<c>F16</c>/<c>F32</c>)
/// and optional dual-vendor CUDA / ROCm/HIP device offload via <see cref="MediaGpuRuntime"/>.
/// </summary>
internal unsafe struct Qwen3LinearWeight
{
    public byte* CpuPtr;
    public GgufType Type;
    public int InFeatures;
    public int OutFeatures;
    public float[]? Bias;
    public IntPtr GpuWeightPtr;
    public IntPtr GpuBiasPtr;
}

internal readonly unsafe struct Qwen3RawEmbedding(byte* ptr, GgufType type, long[] shape)
{
    public readonly byte* Ptr = ptr;
    public readonly GgufType Type = type;
    public readonly long[] Shape = shape;
}

/// <summary>
/// SafeTensors tensor loader and cross-platform linear dispatcher (CUDA / ROCm HIP / AVX-512 / AVX2 / ARM64 NEON).
/// </summary>
internal sealed unsafe class Qwen3WeightContext : IDisposable
{
    private const ulong MinGpuVramHeadroomBytes = 2_100_000_000UL;

    private readonly SafetensorsFile _file;
    private readonly MediaGpuRuntime? _gpu;
    private readonly bool _useQ8_0;
    private readonly List<IntPtr> _gpuAllocations = new();
    private readonly List<nint> _cpuNativeAllocations = new();
    private IntPtr _dScratchX;
    private nuint _dScratchXBytes;
    private IntPtr _dScratchY;
    private nuint _dScratchYBytes;
    private bool _disposed;

    public SafetensorsFile File => _file;
    public MediaGpuRuntime? Gpu => _gpu;
    public bool IsGpuActive => _gpu != null;
    public bool UseQ8_0 => _useQ8_0;
    public string ActiveBackend => _gpu != null
        ? (_useQ8_0 ? $"Qwen3Tts{_gpu.ActiveBackend}Q8_0" : $"Qwen3Tts{_gpu.ActiveBackend}")
        : (_useQ8_0 ? "Qwen3TtsCpuSimdQ8_0" : "Qwen3TtsCpuSimd");

    public Qwen3WeightContext(SafetensorsFile file, MediaDevicePreference devicePreference = MediaDevicePreference.Auto, bool enableGpu = true)
    {
        _file = file ?? throw new ArgumentNullException(nameof(file));
        _useQ8_0 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_BF16"), "1", StringComparison.Ordinal);
        if (!enableGpu || devicePreference == MediaDevicePreference.Cpu)
            return;

        string? noGpuEnv = Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_CPU");
        if (string.Equals(noGpuEnv, "1", StringComparison.Ordinal))
            return;

        MediaGpuRuntime? runtime = MediaGpuRuntime.TryAcquire(devicePreference);
        if (runtime == null)
            return;

        try
        {
            if (!runtime.SupportsGpuMatMul(GgufType.BF16))
            {
                runtime.Dispose();
                return;
            }

            var headroom = runtime.QueryVramHeadroom();
            if (headroom.SafeAvailableBytes < MinGpuVramHeadroomBytes)
            {
                GlacierDiagnostics.LogInformation(
                    $"[Qwen3TTS] GPU {runtime.DeviceName} free VRAM {headroom.SafeAvailableBytes / (1024.0 * 1024.0):F0} MiB < " +
                    $"{MinGpuVramHeadroomBytes / (1024.0 * 1024.0):F0} MiB threshold; using zero-copy CPU SIMD.");
                runtime.Dispose();
                return;
            }

            _gpu = runtime;
            GlacierDiagnostics.LogInformation(
                $"[Qwen3TTS] Using GPU acceleration on {runtime.DeviceName} ({runtime.ActiveBackend} {runtime.ArchString}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Qwen3TTS] GPU initialization skipped: {ex.Message}", ex);
            runtime.Dispose();
        }
    }

    public static GgufType ParseDtype(string dtype) => dtype switch
    {
        "F32" => GgufType.F32,
        "F16" => GgufType.F16,
        "BF16" => GgufType.BF16,
        _ => throw new NotSupportedException($"Unsupported SafeTensors dtype '{dtype}' for Qwen3-TTS.")
    };

    public float[] ReadFloatArray(string name)
    {
        var info = RequireTensor(name);
        long count = info.ElementCount;
        var dst = new float[checked((int)count)];
        byte* src = _file.GetTensorPointer(name);
        ConvertToFloat(src, info.Dtype, dst);
        return dst;
    }

    public Qwen3RawEmbedding GetRawEmbedding(string name)
    {
        var info = RequireTensor(name);
        return new Qwen3RawEmbedding(_file.GetTensorPointer(name), ParseDtype(info.Dtype), info.Shape);
    }

    public static void LookupEmbeddingRow(byte* table, GgufType type, int tokenId, int dim, float* dst)
    {
        long rowBytes = GgufTypes.GetRowBytes(type, dim);
        byte* row = table + (nint)tokenId * rowBytes;
        switch (type)
        {
            case GgufType.F32:
                Buffer.MemoryCopy(row, dst, dim * sizeof(float), dim * sizeof(float));
                break;
            case GgufType.BF16:
                ushort* bf = (ushort*)row;
                for (int i = 0; i < dim; i++)
                    dst[i] = BitConverter.UInt32BitsToSingle((uint)bf[i] << 16);
                break;
            case GgufType.F16:
                Half* hf = (Half*)row;
                for (int i = 0; i < dim; i++)
                    dst[i] = (float)hf[i];
                break;
            default:
                throw new NotSupportedException($"Unsupported embedding dtype {type}.");
        }
    }

    /// <summary>
    /// Quantizes a row-major <c>BF16</c>/<c>F16</c>/<c>F32</c> matrix <c>[outFeatures, inFeatures]</c>
    /// into GGML <c>Q8_0</c> blocks (34 bytes per 32 elements: FP16 scale + 32 signed int8s).
    /// </summary>
    public static byte[] QuantizeRowMajorToQ8_0(byte* srcPtr, GgufType srcType, int outFeatures, int inFeatures)
    {
        if (inFeatures <= 0 || (inFeatures & 31) != 0)
            throw new ArgumentException($"inFeatures ({inFeatures}) must be a positive multiple of 32 for Q8_0 quantization.", nameof(inFeatures));

        int blocksPerRow = inFeatures >> 5;
        long qRowBytes = (long)blocksPerRow * 34L;
        long srcRowBytes = GgufTypes.GetRowBytes(srcType, inFeatures);
        var dst = new byte[checked(outFeatures * qRowBytes)];

        fixed (byte* pDst = dst)
        {
            byte* dstPtr = pDst;
            Parallel.For(0, outFeatures, r =>
            {
                byte* srcRow = srcPtr + (nint)r * srcRowBytes;
                byte* dstRow = dstPtr + (nint)r * qRowBytes;
                Span<float> vals = stackalloc float[32];

                for (int b = 0; b < blocksPerRow; b++)
                {
                    int colBase = b << 5;
                    float amax = 0f;
                    switch (srcType)
                    {
                        case GgufType.BF16:
                        {
                            ushort* bf = (ushort*)srcRow + colBase;
                            for (int i = 0; i < 32; i++)
                            {
                                float v = BitConverter.UInt32BitsToSingle((uint)bf[i] << 16);
                                vals[i] = v;
                                float av = MathF.Abs(v);
                                if (av > amax) amax = av;
                            }
                            break;
                        }
                        case GgufType.F16:
                        {
                            Half* hf = (Half*)srcRow + colBase;
                            for (int i = 0; i < 32; i++)
                            {
                                float v = (float)hf[i];
                                vals[i] = v;
                                float av = MathF.Abs(v);
                                if (av > amax) amax = av;
                            }
                            break;
                        }
                        case GgufType.F32:
                        {
                            float* ff = (float*)srcRow + colBase;
                            for (int i = 0; i < 32; i++)
                            {
                                float v = ff[i];
                                vals[i] = v;
                                float av = MathF.Abs(v);
                                if (av > amax) amax = av;
                            }
                            break;
                        }
                        default:
                            throw new NotSupportedException($"Unsupported source dtype {srcType} for Q8_0 quantization.");
                    }

                    BlockQ8_0* blk = (BlockQ8_0*)(dstRow + (nint)b * 34);
                    float d = amax / 127.0f;
                    float id = amax > 0f ? 127.0f / amax : 0f;
                    blk->Delta = (Half)d;
                    for (int i = 0; i < 32; i++)
                    {
                        int q = (int)MathF.Round(vals[i] * id);
                        blk->Qs[i] = (sbyte)Math.Clamp(q, -127, 127);
                    }
                }
            });
        }

        return dst;
    }

    public Qwen3LinearWeight LoadLinear(string weightName, string? biasName = null, bool uploadToGpu = true, bool allowQuantize = true)
    {
        var info = RequireTensor(weightName);
        if (info.Shape.Length != 2)
            throw new InvalidDataException($"Expected 2D linear weight '{weightName}', got rank {info.Shape.Length}.");

        int outFeatures = checked((int)info.Shape[0]);
        int inFeatures = checked((int)info.Shape[1]);
        GgufType type = ParseDtype(info.Dtype);
        byte* cpuPtr = _file.GetTensorPointer(weightName);
        nuint wBytes = checked((nuint)info.ByteSize);

        if (allowQuantize && _useQ8_0 && (inFeatures & 31) == 0 && type is GgufType.BF16 or GgufType.F16 or GgufType.F32)
        {
            byte[] q8Bytes = QuantizeRowMajorToQ8_0(cpuPtr, type, outFeatures, inFeatures);
            byte* nativePtr = (byte*)NativeMemory.Alloc((nuint)q8Bytes.Length);
            _cpuNativeAllocations.Add((nint)nativePtr);
            fixed (byte* pQ8 = q8Bytes)
                Buffer.MemoryCopy(pQ8, nativePtr, q8Bytes.Length, q8Bytes.Length);
            cpuPtr = nativePtr;
            type = GgufType.Q8_0;
            wBytes = (nuint)q8Bytes.Length;
        }

        float[]? bias = null;
        if (biasName != null && _file.ContainsTensor(biasName))
            bias = ReadFloatArray(biasName);

        IntPtr dW = IntPtr.Zero;
        IntPtr dB = IntPtr.Zero;
        if (uploadToGpu && _gpu != null && _gpu.SupportsGpuMatMul(type))
        {
            dW = _gpu.AllocateDevice(wBytes);
            _gpuAllocations.Add(dW);
            _gpu.CopyToDevice(dW, (IntPtr)cpuPtr, wBytes);

            if (bias != null)
            {
                nuint bBytes = checked((nuint)(bias.Length * sizeof(float)));
                dB = _gpu.AllocateDevice(bBytes);
                _gpuAllocations.Add(dB);
                fixed (float* pB = bias)
                    _gpu.CopyToDevice(dB, (IntPtr)pB, bBytes);
            }
        }

        return new Qwen3LinearWeight
        {
            CpuPtr = cpuPtr,
            Type = type,
            InFeatures = inFeatures,
            OutFeatures = outFeatures,
            Bias = bias,
            GpuWeightPtr = dW,
            GpuBiasPtr = dB
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void LinearForward(in Qwen3LinearWeight w, float* x, float* y, int batchSize = 1)
    {
        if (batchSize <= 0)
            return;

        if (_gpu != null && w.GpuWeightPtr != IntPtr.Zero)
        {
            nuint xBytes = checked((nuint)(batchSize * w.InFeatures * sizeof(float)));
            nuint yBytes = checked((nuint)(batchSize * w.OutFeatures * sizeof(float)));
            EnsureGpuScratch(xBytes, yBytes);
            _gpu.CopyToDevice(_dScratchX, (IntPtr)x, xBytes);
            _gpu.LaunchMatMulBatch(
                w.Type,
                w.GpuWeightPtr,
                w.GpuBiasPtr,
                _dScratchX,
                _dScratchY,
                w.InFeatures,
                w.OutFeatures,
                batchSize,
                allowMmaQ8: false,
                allowWmma: false);
            _gpu.CopyToHost((IntPtr)y, _dScratchY, yBytes);
            return;
        }

        if (batchSize == 1)
            QuantKernels.MatVecMul(w.Type, w.CpuPtr, x, y, w.InFeatures, w.OutFeatures);
        else
            QuantKernels.MatMulBatch(w.Type, w.CpuPtr, x, y, w.InFeatures, w.OutFeatures, batchSize);

        if (w.Bias != null)
        {
            fixed (float* pB = w.Bias)
            {
                for (int b = 0; b < batchSize; b++)
                {
                    float* row = y + (nint)b * w.OutFeatures;
                    for (int o = 0; o < w.OutFeatures; o++)
                        row[o] += pB[o];
                }
            }
        }
    }

    /// <summary>
    /// Runs 3 linear projections sharing the same input matrix <paramref name="x"/> (uploads <paramref name="x"/> once on GPU).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void LinearForwardTriple(
        in Qwen3LinearWeight w1, float* y1,
        in Qwen3LinearWeight w2, float* y2,
        in Qwen3LinearWeight w3, float* y3,
        float* x,
        int batchSize)
    {
        if (batchSize <= 0)
            return;

        if (_gpu != null && w1.GpuWeightPtr != IntPtr.Zero && w2.GpuWeightPtr != IntPtr.Zero && w3.GpuWeightPtr != IntPtr.Zero)
        {
            int maxOut = Math.Max(w1.OutFeatures, Math.Max(w2.OutFeatures, w3.OutFeatures));
            nuint xBytes = checked((nuint)(batchSize * w1.InFeatures * sizeof(float)));
            nuint yBytes = checked((nuint)(batchSize * maxOut * sizeof(float)));
            EnsureGpuScratch(xBytes, yBytes);
            _gpu.CopyToDevice(_dScratchX, (IntPtr)x, xBytes);

            _gpu.LaunchMatMulBatch(w1.Type, w1.GpuWeightPtr, w1.GpuBiasPtr, _dScratchX, _dScratchY, w1.InFeatures, w1.OutFeatures, batchSize, allowMmaQ8: false, allowWmma: false);
            _gpu.CopyToHost((IntPtr)y1, _dScratchY, checked((nuint)(batchSize * w1.OutFeatures * sizeof(float))));

            _gpu.LaunchMatMulBatch(w2.Type, w2.GpuWeightPtr, w2.GpuBiasPtr, _dScratchX, _dScratchY, w2.InFeatures, w2.OutFeatures, batchSize, allowMmaQ8: false, allowWmma: false);
            _gpu.CopyToHost((IntPtr)y2, _dScratchY, checked((nuint)(batchSize * w2.OutFeatures * sizeof(float))));

            _gpu.LaunchMatMulBatch(w3.Type, w3.GpuWeightPtr, w3.GpuBiasPtr, _dScratchX, _dScratchY, w3.InFeatures, w3.OutFeatures, batchSize, allowMmaQ8: false, allowWmma: false);
            _gpu.CopyToHost((IntPtr)y3, _dScratchY, checked((nuint)(batchSize * w3.OutFeatures * sizeof(float))));
            return;
        }

        LinearForward(w1, x, y1, batchSize);
        LinearForward(w2, x, y2, batchSize);
        LinearForward(w3, x, y3, batchSize);
    }

    /// <summary>
    /// Runs 2 linear projections sharing the same input matrix <paramref name="x"/> (uploads <paramref name="x"/> once on GPU).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void LinearForwardPair(
        in Qwen3LinearWeight w1, float* y1,
        in Qwen3LinearWeight w2, float* y2,
        float* x,
        int batchSize)
    {
        if (batchSize <= 0)
            return;

        if (_gpu != null && w1.GpuWeightPtr != IntPtr.Zero && w2.GpuWeightPtr != IntPtr.Zero)
        {
            int maxOut = Math.Max(w1.OutFeatures, w2.OutFeatures);
            nuint xBytes = checked((nuint)(batchSize * w1.InFeatures * sizeof(float)));
            nuint yBytes = checked((nuint)(batchSize * maxOut * sizeof(float)));
            EnsureGpuScratch(xBytes, yBytes);
            _gpu.CopyToDevice(_dScratchX, (IntPtr)x, xBytes);

            _gpu.LaunchMatMulBatch(w1.Type, w1.GpuWeightPtr, w1.GpuBiasPtr, _dScratchX, _dScratchY, w1.InFeatures, w1.OutFeatures, batchSize, allowMmaQ8: false, allowWmma: false);
            _gpu.CopyToHost((IntPtr)y1, _dScratchY, checked((nuint)(batchSize * w1.OutFeatures * sizeof(float))));

            _gpu.LaunchMatMulBatch(w2.Type, w2.GpuWeightPtr, w2.GpuBiasPtr, _dScratchX, _dScratchY, w2.InFeatures, w2.OutFeatures, batchSize, allowMmaQ8: false, allowWmma: false);
            _gpu.CopyToHost((IntPtr)y2, _dScratchY, checked((nuint)(batchSize * w2.OutFeatures * sizeof(float))));
            return;
        }

        LinearForward(w1, x, y1, batchSize);
        LinearForward(w2, x, y2, batchSize);
    }

    private void EnsureGpuScratch(nuint xBytes, nuint yBytes)
    {
        if (xBytes > _dScratchXBytes)
        {
            if (_dScratchX != IntPtr.Zero)
                _gpu!.FreeDevice(_dScratchX);
            nuint alloc = Math.Max(xBytes, (nuint)(1024UL * 1024UL));
            _dScratchX = _gpu!.AllocateDevice(alloc);
            _dScratchXBytes = alloc;
        }
        if (yBytes > _dScratchYBytes)
        {
            if (_dScratchY != IntPtr.Zero)
                _gpu!.FreeDevice(_dScratchY);
            nuint alloc = Math.Max(yBytes, (nuint)(2UL * 1024UL * 1024UL));
            _dScratchY = _gpu!.AllocateDevice(alloc);
            _dScratchYBytes = alloc;
        }
    }

    private SafetensorsTensorInfo RequireTensor(string name)
    {
        if (!_file.Tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Required Qwen3-TTS tensor '{name}' not found in '{_file.FilePath}'.");
        return info;
    }

    private static void ConvertToFloat(byte* src, string dtype, float[] dst)
    {
        switch (dtype)
        {
            case "F32":
                fixed (float* pDst = dst)
                    Buffer.MemoryCopy(src, pDst, (long)dst.Length * sizeof(float), (long)dst.Length * sizeof(float));
                break;
            case "BF16":
                ushort* bf = (ushort*)src;
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = BitConverter.UInt32BitsToSingle((uint)bf[i] << 16);
                break;
            case "F16":
                Half* hf = (Half*)src;
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = (float)hf[i];
                break;
            default:
                throw new NotSupportedException($"Unsupported SafeTensors dtype '{dtype}'.");
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;

        if (_gpu != null)
        {
            if (_dScratchX != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dScratchX);
                _dScratchX = IntPtr.Zero;
            }
            if (_dScratchY != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dScratchY);
                _dScratchY = IntPtr.Zero;
            }
            for (int i = 0; i < _gpuAllocations.Count; i++)
                _gpu.FreeDevice(_gpuAllocations[i]);
            _gpuAllocations.Clear();
            _gpu.Dispose();
        }
        for (int i = 0; i < _cpuNativeAllocations.Count; i++)
            NativeMemory.Free((void*)_cpuNativeAllocations[i]);
        _cpuNativeAllocations.Clear();
        _file.Dispose();
    }
}
