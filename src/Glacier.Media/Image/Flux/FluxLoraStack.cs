namespace Glacier.Media.Image.Flux;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;

/// <summary>
/// Represents an attached <see cref="FluxLoraAdapter"/> together with its live dynamic strength multiplier.
/// </summary>
public sealed class FluxLoraEntry
{
    public FluxLoraAdapter Adapter { get; }
    public float Strength { get; internal set; }
    public bool OwnsAdapter { get; }

    internal FluxLoraEntry(FluxLoraAdapter adapter, float strength, bool ownsAdapter)
    {
        Adapter = adapter;
        Strength = strength;
        OwnsAdapter = ownsAdapter;
    }
}

/// <summary>
/// Runtime multi-LoRA stack for quantized FLUX.1 GGUF models with zero base-weight dequantization:
/// <c>y = W_quant * x + sum_k (alpha_k / r_k) * s_k * B_k * (A_k * x)</c>.
/// Supports dynamic live strength scaling <c>s_k</c>, Kohya fused and Diffusers split Q/K/V/MLP targets,
/// AVX-512/AVX2 <see cref="QuantKernels.SgemmNT"/> CPU execution, and device-resident NVIDIA CUDA /
/// AMD ROCm HIP execution via <see cref="MediaGpuRuntime"/>.
/// </summary>
public sealed unsafe class FluxLoraStack : IDisposable
{
    private sealed class GpuTargetCache
    {
        public int Version;
        public int InDim;
        public int OutDim;
        public int TotalRank;
        public IntPtr D_Down;
        public IntPtr D_UpScaled;
    }

    private readonly object _sync = new();
    private readonly List<FluxLoraEntry> _entries = new();
    private readonly HashSet<string> _activeTargets = new(StringComparer.Ordinal);
    private readonly Dictionary<MediaGpuRuntime, Dictionary<string, GpuTargetCache>> _gpuCaches =
        new(ReferenceEqualityComparer.Instance);

    private int _version;
    private int _targetsVersion = -1;
    private bool _disposed;

    public int Count
    {
        get { lock (_sync) return _entries.Count; }
    }

    public bool IsEmpty => Count == 0;

    public int Version
    {
        get { lock (_sync) return _version; }
    }

    public IReadOnlyList<FluxLoraEntry> Entries
    {
        get { lock (_sync) return _entries.ToArray(); }
    }

    public FluxLoraStack Add(FluxLoraAdapter adapter, float strength = 1.0f, bool ownsAdapter = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(adapter);
        if (!float.IsFinite(strength))
            throw new ArgumentOutOfRangeException(nameof(strength), "LoRA strength must be finite.");

        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _entries.Add(new FluxLoraEntry(adapter, strength, ownsAdapter));
            _version++;
        }
        return this;
    }

    public FluxLoraStack AddFromFile(string safetensorsPath, float strength = 1.0f, string? name = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var adapter = FluxLoraAdapter.Open(safetensorsPath, name);
        try
        {
            return Add(adapter, strength, ownsAdapter: true);
        }
        catch
        {
            adapter.Dispose();
            throw;
        }
    }

    public bool SetStrength(int index, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!float.IsFinite(strength))
            throw new ArgumentOutOfRangeException(nameof(strength), "LoRA strength must be finite.");

        lock (_sync)
        {
            if ((uint)index >= (uint)_entries.Count)
                return false;
            if (MathF.Abs(_entries[index].Strength - strength) < 1e-9f)
                return true;
            _entries[index].Strength = strength;
            _version++;
            return true;
        }
    }

    public bool SetStrength(string adapterName, float strength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(adapterName);
        if (!float.IsFinite(strength))
            throw new ArgumentOutOfRangeException(nameof(strength), "LoRA strength must be finite.");

        lock (_sync)
        {
            bool updated = false;
            for (int i = 0; i < _entries.Count; i++)
            {
                if (string.Equals(_entries[i].Adapter.Name, adapterName, StringComparison.Ordinal))
                {
                    _entries[i].Strength = strength;
                    updated = true;
                }
            }
            if (updated) _version++;
            return updated;
        }
    }

    public bool Remove(int index)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        FluxLoraEntry? removed = null;
        lock (_sync)
        {
            if ((uint)index >= (uint)_entries.Count)
                return false;
            removed = _entries[index];
            _entries.RemoveAt(index);
            _version++;
        }

        if (removed.OwnsAdapter)
            removed.Adapter.Dispose();
        return true;
    }

    public bool Remove(string adapterName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(adapterName);

        List<FluxLoraEntry>? removed = null;
        lock (_sync)
        {
            for (int i = _entries.Count - 1; i >= 0; i--)
            {
                if (string.Equals(_entries[i].Adapter.Name, adapterName, StringComparison.Ordinal))
                {
                    removed ??= new List<FluxLoraEntry>();
                    removed.Add(_entries[i]);
                    _entries.RemoveAt(i);
                }
            }
            if (removed != null) _version++;
        }

        if (removed != null)
        {
            foreach (var entry in removed)
            {
                if (entry.OwnsAdapter) entry.Adapter.Dispose();
            }
            return true;
        }
        return false;
    }

    public void Clear()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        FluxLoraEntry[] oldEntries;
        lock (_sync)
        {
            oldEntries = _entries.ToArray();
            _entries.Clear();
            _version++;
        }

        EvictGpuCache();
        foreach (var entry in oldEntries)
        {
            if (entry.OwnsAdapter) entry.Adapter.Dispose();
        }
    }

    /// <summary>Returns true if any attached adapter targets <paramref name="targetKey"/> with non-zero strength.</summary>
    public bool HasTarget(string targetKey)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_sync)
        {
            EnsureActiveTargetsLocked();
            return _activeTargets.Contains(targetKey);
        }
    }

    /// <summary>
    /// Adds the stacked decoupled LoRA residual <c>sum_k (alpha_k/r_k)*s_k * B_k(A_k * x)</c> into
    /// <paramref name="yBatch"/> (<c>[batchSize, outDim]</c>) on CPU using <see cref="QuantKernels.SgemmNT"/>.
    /// </summary>
    public void ApplyToCpu(
        string targetKey,
        ReadOnlySpan<float> xBatch,
        Span<float> yBatch,
        int inDim,
        int outDim,
        int batchSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (batchSize <= 0 || inDim <= 0 || outDim <= 0) return;
        if (xBatch.Length < checked(batchSize * inDim))
            throw new ArgumentException($"xBatch length ({xBatch.Length}) < batchSize * inDim ({batchSize * inDim}).", nameof(xBatch));
        if (yBatch.Length < checked(batchSize * outDim))
            throw new ArgumentException($"yBatch length ({yBatch.Length}) < batchSize * outDim ({batchSize * outDim}).", nameof(yBatch));

        fixed (float* pX = xBatch)
        fixed (float* pY = yBatch)
        {
            ApplyToCpu(targetKey, pX, pY, inDim, outDim, batchSize);
        }
    }

    /// <summary>
    /// Pointer-level zero-overhead CPU LoRA residual injection into <paramref name="yBatch"/>.
    /// Returns immediately when no active adapter targets <paramref name="targetKey"/>.
    /// </summary>
    public void ApplyToCpu(
        string targetKey,
        float* xBatch,
        float* yBatch,
        int inDim,
        int outDim,
        int batchSize)
    {
        if (_disposed || batchSize <= 0 || inDim <= 0 || outDim <= 0) return;

        List<(FluxLoraLayer Layer, float EffectiveScale)>? matched = CollectMatchedLayers(targetKey, inDim, outDim);
        if (matched == null || matched.Count == 0)
            return;

        int maxRank = 0;
        int maxSliceOut = 0;
        bool needsSliceBuf = false;
        for (int i = 0; i < matched.Count; i++)
        {
            FluxLoraLayer layer = matched[i].Layer;
            if (layer.Rank > maxRank) maxRank = layer.Rank;
            if (layer.OutOffset != 0 || layer.OutDim != outDim)
            {
                needsSliceBuf = true;
                if (layer.OutDim > maxSliceOut) maxSliceOut = layer.OutDim;
            }
        }

        float[] hiddenArr = ArrayPool<float>.Shared.Rent(checked(batchSize * maxRank));
        float[]? sliceArr = needsSliceBuf ? ArrayPool<float>.Shared.Rent(checked(batchSize * maxSliceOut)) : null;

        try
        {
            fixed (float* pHidden = hiddenArr)
            fixed (float* pSlice = sliceArr)
            {
                for (int i = 0; i < matched.Count; i++)
                {
                    var (layer, effScale) = matched[i];
                    int rank = layer.Rank;

                    fixed (float* pDown = layer.DownWeightArray)
                    fixed (float* pUp = layer.UpWeightArray)
                    {
                        // Stage 1: H[batchSize, rank] = X[batchSize, inDim] * A_down[rank, inDim]^T
                        QuantKernels.SgemmNT(xBatch, pDown, pHidden, batchSize, rank, inDim, bias: null, accumulate: false);

                        // Scale intermediate low-rank activations by (alpha / rank) * strength
                        if (MathF.Abs(effScale - 1.0f) >= 1e-7f)
                        {
                            ScaleInPlaceSimd(pHidden, batchSize * rank, effScale);
                        }

                        // Stage 2: Y[batchSize, outDim] += H[batchSize, rank] * B_up[outDim, rank]^T
                        if (layer.OutOffset == 0 && layer.OutDim == outDim)
                        {
                            QuantKernels.SgemmNT(pHidden, pUp, yBatch, batchSize, outDim, rank, bias: null, accumulate: true);
                        }
                        else
                        {
                            int sliceOut = layer.OutDim;
                            int outOffset = layer.OutOffset;
                            QuantKernels.SgemmNT(pHidden, pUp, pSlice, batchSize, sliceOut, rank, bias: null, accumulate: false);

                            for (int t = 0; t < batchSize; t++)
                            {
                                AddInPlaceSimd(
                                    yBatch + (nint)t * outDim + outOffset,
                                    pSlice + (nint)t * sliceOut,
                                    sliceOut);
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(hiddenArr);
            if (sliceArr != null) ArrayPool<float>.Shared.Return(sliceArr);
        }
    }

    /// <summary>
    /// Adds the stacked decoupled LoRA residual directly on GPU (NVIDIA CUDA or AMD ROCm/HIP) into
    /// device buffer <paramref name="dY"/> (<c>[batchSize, outDim]</c>) using device-resident stacked
    /// FP32 LoRA factors and <see cref="MediaGpuRuntime.LaunchMatMulBatch"/> (<c>gemm_fp32_batch</c>
    /// with fused in-place <c>dResidual</c> accumulation).
    /// </summary>
    public void ApplyToGpu(
        MediaGpuRuntime gpu,
        string targetKey,
        IntPtr dX,
        IntPtr dY,
        int inDim,
        int outDim,
        int batchSize,
        IntPtr stream = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(gpu);
        if (batchSize <= 0 || inDim <= 0 || outDim <= 0) return;

        GpuTargetCache? cache = GetOrBuildGpuTargetCache(gpu, targetKey, inDim, outDim);
        if (cache == null || cache.TotalRank <= 0)
            return;

        int totalRank = cache.TotalRank;
        nuint hiddenBytes = checked((nuint)((long)batchSize * totalRank * sizeof(float)));
        var (dHidden, hiddenCap) = gpu.BufferPool.Rent(hiddenBytes);
        try
        {
            // Stage 1: dHidden[batchSize, R] = dX[batchSize, inDim] * dA_down[R, inDim]^T
            gpu.LaunchMatMulBatch(
                GgufType.F32,
                dW: cache.D_Down,
                dB: IntPtr.Zero,
                dX: dX,
                dY: dHidden,
                nCols: inDim,
                nRows: totalRank,
                batchSize: batchSize,
                dResidual: IntPtr.Zero,
                stream: stream);

            // Stage 2: dY[batchSize, outDim] += dHidden[batchSize, R] * dB_up_scaled[outDim, R]^T
            // Passing dY=IntPtr.Zero and dResidual=dY accumulates directly in-place inside gemm_fp32_batch.
            gpu.LaunchMatMulBatch(
                GgufType.F32,
                dW: cache.D_UpScaled,
                dB: IntPtr.Zero,
                dX: dHidden,
                dY: IntPtr.Zero,
                nCols: totalRank,
                nRows: outDim,
                batchSize: batchSize,
                dResidual: dY,
                stream: stream);
        }
        finally
        {
            if (stream != IntPtr.Zero)
                gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(flux_lora)");
            gpu.BufferPool.Return(dHidden, hiddenCap);
        }
    }

    /// <summary>
    /// Evicts cached device-resident LoRA weights from GPU VRAM (for a specific runtime or all runtimes).
    /// </summary>
    public void EvictGpuCache(MediaGpuRuntime? gpu = null)
    {
        lock (_sync)
        {
            if (gpu != null)
            {
                if (_gpuCaches.Remove(gpu, out var map))
                {
                    FreeGpuTargetMap(gpu, map);
                }
                return;
            }

            foreach (var kvp in _gpuCaches)
            {
                FreeGpuTargetMap(kvp.Key, kvp.Value);
            }
            _gpuCaches.Clear();
        }
    }

    private List<(FluxLoraLayer Layer, float EffectiveScale)>? CollectMatchedLayers(string targetKey, int inDim, int outDim)
    {
        lock (_sync)
        {
            if (_entries.Count == 0) return null;
            EnsureActiveTargetsLocked();
            if (!_activeTargets.Contains(targetKey)) return null;

            List<(FluxLoraLayer Layer, float EffectiveScale)>? list = null;
            for (int i = 0; i < _entries.Count; i++)
            {
                FluxLoraEntry entry = _entries[i];
                if (MathF.Abs(entry.Strength) < 1e-8f) continue;
                if (!entry.Adapter.TryGetLayersArray(targetKey, out FluxLoraLayer[] layers)) continue;

                for (int j = 0; j < layers.Length; j++)
                {
                    FluxLoraLayer layer = layers[j];
                    float effScale = layer.BaseScale * entry.Strength;
                    if (MathF.Abs(effScale) < 1e-8f) continue;

                    if (layer.InDim != inDim || layer.OutOffset + layer.OutDim > outDim)
                    {
                        throw new InvalidOperationException(
                            $"LoRA adapter '{entry.Adapter.Name}' layer '{layer.SourcePrefix}' (target '{targetKey}') " +
                            $"dimensions [in={layer.InDim}, out={layer.OutDim}, offset={layer.OutOffset}] are incompatible with projection [in={inDim}, out={outDim}].");
                    }

                    list ??= new List<(FluxLoraLayer, float)>(4);
                    list.Add((layer, effScale));
                }
            }
            return list;
        }
    }

    private GpuTargetCache? GetOrBuildGpuTargetCache(MediaGpuRuntime gpu, string targetKey, int inDim, int outDim)
    {
        lock (_sync)
        {
            if (_entries.Count == 0) return null;
            EnsureActiveTargetsLocked();
            if (!_activeTargets.Contains(targetKey)) return null;

            if (!_gpuCaches.TryGetValue(gpu, out var targetMap))
            {
                targetMap = new Dictionary<string, GpuTargetCache>(StringComparer.Ordinal);
                _gpuCaches[gpu] = targetMap;
            }

            if (targetMap.TryGetValue(targetKey, out var existing))
            {
                if (existing.Version == _version && existing.InDim == inDim && existing.OutDim == outDim)
                    return existing.TotalRank > 0 ? existing : null;

                FreeGpuTargetCache(gpu, existing);
                targetMap.Remove(targetKey);
            }

            // Stack all active adapter layers for this target into a single block-diagonal (A_stack, B_stack_scaled)
            var matched = new List<(FluxLoraLayer Layer, float EffectiveScale)>(4);
            int totalRank = 0;
            for (int i = 0; i < _entries.Count; i++)
            {
                FluxLoraEntry entry = _entries[i];
                if (MathF.Abs(entry.Strength) < 1e-8f) continue;
                if (!entry.Adapter.TryGetLayersArray(targetKey, out FluxLoraLayer[] layers)) continue;

                for (int j = 0; j < layers.Length; j++)
                {
                    FluxLoraLayer layer = layers[j];
                    float effScale = layer.BaseScale * entry.Strength;
                    if (MathF.Abs(effScale) < 1e-8f) continue;

                    if (layer.InDim != inDim || layer.OutOffset + layer.OutDim > outDim)
                    {
                        throw new InvalidOperationException(
                            $"LoRA adapter '{entry.Adapter.Name}' layer '{layer.SourcePrefix}' (target '{targetKey}') " +
                            $"dimensions [in={layer.InDim}, out={layer.OutDim}, offset={layer.OutOffset}] are incompatible with projection [in={inDim}, out={outDim}].");
                    }

                    matched.Add((layer, effScale));
                    totalRank = checked(totalRank + layer.Rank);
                }
            }

            if (totalRank == 0)
            {
                targetMap[targetKey] = new GpuTargetCache
                {
                    Version = _version,
                    InDim = inDim,
                    OutDim = outDim,
                    TotalRank = 0
                };
                return null;
            }

            var hostDown = new float[checked(totalRank * inDim)];
            var hostUpScaled = new float[checked(outDim * totalRank)];

            int rankOffset = 0;
            for (int i = 0; i < matched.Count; i++)
            {
                var (layer, effScale) = matched[i];
                int r = layer.Rank;
                float[] downSrc = layer.DownWeightArray;
                float[] upSrc = layer.UpWeightArray;

                // Stack A_k vertically into [totalRank, inDim]
                Array.Copy(downSrc, 0, hostDown, rankOffset * inDim, r * inDim);

                // Place scaled B_k into [outOffset..outOffset+layer.OutDim, rankOffset..rankOffset+r]
                int outOff = layer.OutOffset;
                int sliceOut = layer.OutDim;
                for (int row = 0; row < sliceOut; row++)
                {
                    int srcRow = row * r;
                    int dstRow = (outOff + row) * totalRank + rankOffset;
                    for (int k = 0; k < r; k++)
                    {
                        hostUpScaled[dstRow + k] = upSrc[srcRow + k] * effScale;
                    }
                }

                rankOffset += r;
            }

            nuint downBytes = checked((nuint)((long)hostDown.Length * sizeof(float)));
            nuint upBytes = checked((nuint)((long)hostUpScaled.Length * sizeof(float)));
            gpu.MakeCurrent();
            IntPtr dDown = gpu.AllocateDevice(downBytes);
            IntPtr dUp = IntPtr.Zero;
            try
            {
                dUp = gpu.AllocateDevice(upBytes);
                fixed (float* pDown = hostDown)
                fixed (float* pUp = hostUpScaled)
                {
                    gpu.CopyToDevice(dDown, (IntPtr)pDown, downBytes);
                    gpu.CopyToDevice(dUp, (IntPtr)pUp, upBytes);
                }
            }
            catch
            {
                if (dDown != IntPtr.Zero) gpu.FreeDevice(dDown);
                if (dUp != IntPtr.Zero) gpu.FreeDevice(dUp);
                throw;
            }

            var built = new GpuTargetCache
            {
                Version = _version,
                InDim = inDim,
                OutDim = outDim,
                TotalRank = totalRank,
                D_Down = dDown,
                D_UpScaled = dUp
            };
            targetMap[targetKey] = built;
            return built;
        }
    }

    private void EnsureActiveTargetsLocked()
    {
        if (_targetsVersion == _version) return;
        _activeTargets.Clear();
        for (int i = 0; i < _entries.Count; i++)
        {
            FluxLoraEntry entry = _entries[i];
            if (MathF.Abs(entry.Strength) < 1e-8f) continue;
            foreach (string key in entry.Adapter.TargetKeys)
                _activeTargets.Add(key);
        }
        _targetsVersion = _version;
    }

    private static void FreeGpuTargetMap(MediaGpuRuntime gpu, Dictionary<string, GpuTargetCache> map)
    {
        foreach (var cache in map.Values)
            FreeGpuTargetCache(gpu, cache);
        map.Clear();
    }

    private static void FreeGpuTargetCache(MediaGpuRuntime gpu, GpuTargetCache cache)
    {
        if (cache.D_Down != IntPtr.Zero) { gpu.FreeDevice(cache.D_Down); cache.D_Down = IntPtr.Zero; }
        if (cache.D_UpScaled != IntPtr.Zero) { gpu.FreeDevice(cache.D_UpScaled); cache.D_UpScaled = IntPtr.Zero; }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleInPlaceSimd(float* data, int count, float scale)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            var vS = Vector512.Create(scale);
            for (; i <= count - 16; i += 16)
                (Vector512.Load(data + i) * vS).Store(data + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            var vS = Vector256.Create(scale);
            for (; i <= count - 8; i += 8)
                (Vector256.Load(data + i) * vS).Store(data + i);
        }
        for (; i < count; i++) data[i] *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInPlaceSimd(float* dst, float* src, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            for (; i <= count - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        for (; i < count; i++) dst[i] += src[i];
    }

    public void Dispose()
    {
        if (_disposed) return;
        FluxLoraEntry[] entries;
        lock (_sync)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var kvp in _gpuCaches)
                FreeGpuTargetMap(kvp.Key, kvp.Value);
            _gpuCaches.Clear();
            entries = _entries.ToArray();
            _entries.Clear();
        }

        foreach (var entry in entries)
        {
            if (entry.OwnsAdapter)
                entry.Adapter.Dispose();
        }
    }
}
