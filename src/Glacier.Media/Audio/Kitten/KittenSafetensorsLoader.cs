namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using Glacier.Inference.Format;

/// <summary>
/// Shared Safetensors validation and loading helpers for KittenTTS and Kokoro-82M modules.
/// Supports strict F32 validation (default), opt-in F16/BF16 half-precision upcasting, and
/// load-time PyTorch WeightNorm (<c>weight_g</c> / <c>weight_v</c>) fusion.
/// </summary>
internal static unsafe class KittenSafetensorsLoader
{
    public static float* ValidateAndGetFloat32Pointer(
        SafetensorsFile file,
        string tensorName,
        out ulong elementCount,
        out ulong byteSize,
        int? expectedElementCount = null)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentException.ThrowIfNullOrEmpty(tensorName);

        if (!file.Tensors.TryGetValue(tensorName, out var info))
            throw new KeyNotFoundException($"Tensor '{tensorName}' not found in KittenTTS Safetensors file.");

        if (!string.Equals(info.Dtype, "F32", StringComparison.Ordinal))
            throw new NotSupportedException($"KittenTTS requires F32 Safetensors weights, but tensor '{tensorName}' has dtype '{info.Dtype}'.");

        if (info.ElementCount < 0)
            throw new InvalidDataException($"Tensor '{tensorName}' has negative element count {info.ElementCount}.");

        ulong elemCount = (ulong)info.ElementCount;
        ulong expectedBytes = checked(elemCount * (ulong)sizeof(float));
        if (info.ByteSize != expectedBytes)
            throw new InvalidDataException($"Tensor '{tensorName}' byte size {info.ByteSize} does not match F32 element count {elemCount} (expected {expectedBytes} bytes).");

        if (expectedElementCount is int expectedCount && (expectedCount < 0 || elemCount != (ulong)expectedCount))
            throw new InvalidDataException($"Tensor '{tensorName}' element count {elemCount} does not match expected {expectedCount}.");

        elementCount = elemCount;
        byteSize = info.ByteSize;
        return (float*)file.GetTensorPointer(tensorName);
    }

    public static float[] LoadFloat32Array(
        SafetensorsFile file,
        string tensorName,
        int? expectedElementCount = null)
        => LoadFloatArray(file, tensorName, expectedElementCount, allowHalfPrecision: false);

    /// <summary>
    /// Loads a Safetensors tensor as F32. When <paramref name="allowHalfPrecision"/> is <see langword="true"/>,
    /// seamlessly upcasts IEEE-754 F16 and BF16 checkpoints to F32 on load.
    /// </summary>
    public static float[] LoadFloatArray(
        SafetensorsFile file,
        string tensorName,
        int? expectedElementCount = null,
        bool allowHalfPrecision = false)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentException.ThrowIfNullOrEmpty(tensorName);

        if (!file.Tensors.TryGetValue(tensorName, out var info))
            throw new KeyNotFoundException($"Tensor '{tensorName}' not found in Safetensors file.");

        if (string.Equals(info.Dtype, "F32", StringComparison.Ordinal))
        {
            float* pSrc = ValidateAndGetFloat32Pointer(file, tensorName, out ulong elementCount, out ulong byteSize, expectedElementCount);
            float[] arr = new float[checked((int)elementCount)];
            if (elementCount > 0)
            {
                fixed (float* pDst = arr)
                {
                    Buffer.MemoryCopy(pSrc, pDst, (long)byteSize, (long)byteSize);
                }
            }
            return arr;
        }

        if (!allowHalfPrecision || (info.Dtype != "F16" && info.Dtype != "BF16"))
        {
            throw new NotSupportedException($"KittenTTS requires F32 Safetensors weights, but tensor '{tensorName}' has dtype '{info.Dtype}'.");
        }

        if (info.ElementCount < 0)
            throw new InvalidDataException($"Tensor '{tensorName}' has negative element count {info.ElementCount}.");

        ulong elems = (ulong)info.ElementCount;
        ulong reqBytes = checked(elems * 2UL);
        if (info.ByteSize != reqBytes)
            throw new InvalidDataException($"Tensor '{tensorName}' byte size {info.ByteSize} does not match {info.Dtype} element count {elems} (expected {reqBytes} bytes).");

        if (expectedElementCount is int expCount && (expCount < 0 || elems != (ulong)expCount))
            throw new InvalidDataException($"Tensor '{tensorName}' element count {elems} does not match expected {expCount}.");

        int count = checked((int)elems);
        float[] dst = new float[count];
        byte* srcPtr = file.GetTensorPointer(tensorName);

        if (info.Dtype == "F16")
        {
            ushort* pHalf = (ushort*)srcPtr;
            for (int i = 0; i < count; i++)
                dst[i] = (float)BitConverter.UInt16BitsToHalf(pHalf[i]);
        }
        else // BF16: shift left by 16 bits into IEEE float32
        {
            ushort* pBf16 = (ushort*)srcPtr;
            for (int i = 0; i < count; i++)
                dst[i] = BitConverter.UInt32BitsToSingle((uint)pBf16[i] << 16);
        }

        return dst;
    }

    /// <summary>
    /// Loads a Conv1D / ConvTranspose1D / Linear weight tensor, automatically fusing PyTorch WeightNorm
    /// (<c>{prefix}.weight_g</c> and <c>{prefix}.weight_v</c>, dim 0) when pre-fused <c>{prefix}.weight</c> is absent.
    /// </summary>
    public static float[] LoadWeightOrFusedWeightNorm(
        SafetensorsFile file,
        string prefix,
        bool allowHalfPrecision = false)
    {
        string directName = $"{prefix}.weight";
        if (file.ContainsTensor(directName))
            return LoadFloatArray(file, directName, allowHalfPrecision: allowHalfPrecision);

        string gName = $"{prefix}.weight_g";
        string vName = $"{prefix}.weight_v";
        if (file.ContainsTensor(gName) && file.ContainsTensor(vName))
        {
            float[] g = LoadFloatArray(file, gName, allowHalfPrecision: allowHalfPrecision);
            float[] v = LoadFloatArray(file, vName, allowHalfPrecision: allowHalfPrecision);
            var vShape = file.Tensors[vName].Shape;
            int dim0 = vShape.Length > 0 ? checked((int)vShape[0]) : g.Length;
            return FuseWeightNormDim0(g, v, dim0);
        }

        throw new KeyNotFoundException($"Neither '{directName}' nor WeightNorm pair ('{gName}', '{vName}') found in Safetensors file.");
    }

    /// <summary>
    /// Fuses PyTorch WeightNorm along dim 0: <c>W[i, ..] = g[i] * v[i, ..] / (||v[i, ..]||_2 + 1e-12)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float[] FuseWeightNormDim0(ReadOnlySpan<float> g, ReadOnlySpan<float> v, int dim0)
    {
        if (dim0 <= 0 || v.Length % dim0 != 0 || g.Length != dim0)
            throw new InvalidDataException($"Invalid WeightNorm shapes: g.Length={g.Length}, v.Length={v.Length}, dim0={dim0}.");

        int rowStride = v.Length / dim0;
        float[] fused = new float[v.Length];

        for (int i = 0; i < dim0; i++)
        {
            int rowBase = i * rowStride;
            double sumSq = 0.0;
            for (int j = 0; j < rowStride; j++)
            {
                double val = v[rowBase + j];
                sumSq += val * val;
            }
            float scale = g[i] / (float)(Math.Sqrt(sumSq) + 1e-12);
            for (int j = 0; j < rowStride; j++)
                fused[rowBase + j] = v[rowBase + j] * scale;
        }

        return fused;
    }

    public static long[] GetWeightShape(SafetensorsFile file, string prefix)
    {
        if (file.Tensors.TryGetValue($"{prefix}.weight", out var direct))
            return direct.Shape;
        if (file.Tensors.TryGetValue($"{prefix}.weight_v", out var wn))
            return wn.Shape;
        throw new KeyNotFoundException($"Tensor '{prefix}.weight' (or '.weight_v') not found.");
    }
}
