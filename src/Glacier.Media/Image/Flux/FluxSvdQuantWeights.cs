namespace Glacier.Media.Image.Flux;

using System;
using System.Collections.Generic;
using System.Threading;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gpu;

/// <summary>
/// Optional runtime map of canonical FLUX.1 layer keys (for example,
/// <c>double_blocks.0.img_attn.qkv</c>, <c>single_blocks.0.linear1</c>, or <c>final_layer.linear</c>)
/// to packed SVDQuant (<c>W4A4</c> INT4 Tensor Core + optional FP16 Rank-32 residual) weights.
/// Zero overhead when unused; shares <see cref="MediaGpuRuntime"/>'s CUDA <see cref="GpuContext"/>
/// with zero duplicate contexts and gracefully falls back to the standard GGUF kernel path on
/// non-CUDA backends, HIP, or pre-SM80 GPUs unless <see cref="AllowSm75Fallback"/> is enabled.
/// </summary>
public sealed unsafe class FluxSvdQuantWeights : IDisposable
{
    private sealed class RuntimeCache
    {
        public CudaSvdQuantRunner? Runner;
        public IntPtr FnAddBiasBatch;
        public bool Disabled;
        public readonly Dictionary<string, CudaSvdQuantRunner.DeviceLayer> Layers =
            new(StringComparer.Ordinal);
    }

    private readonly Lock _sync = new();
    private readonly Dictionary<string, SvdQuantPackedMatrix> _packed = new(StringComparer.Ordinal);
    private readonly Dictionary<MediaGpuRuntime, RuntimeCache> _gpuCaches =
        new(ReferenceEqualityComparer.Instance);
    private bool _disposed;

    /// <summary>
    /// When <see langword="false"/> (default), SVDQuant only dispatches on NVIDIA SM80+ Tensor Core GPUs
    /// and falls back gracefully on SM75/HIP/CPU. When <see langword="true"/>, allows the portable SM75
    /// CUDA fallback kernel in <c>svdquant.cuh</c>.
    /// </summary>
    public bool AllowSm75Fallback { get; init; }

    public int Count
    {
        get { lock (_sync) return _packed.Count; }
    }

    public bool IsEmpty => Count == 0;

    public long TotalPackedBytes
    {
        get
        {
            lock (_sync)
            {
                long total = 0;
                foreach (var mat in _packed.Values)
                    total += mat.PackedBytes;
                return total;
            }
        }
    }

    public IReadOnlyCollection<string> LayerKeys
    {
        get { lock (_sync) return _packed.Keys.ToArray(); }
    }

    /// <summary>
    /// Returns <see langword="true"/> if <paramref name="gpu"/> is a compatible NVIDIA CUDA runtime
    /// for <see cref="CudaSvdQuantRunner"/> dispatch.
    /// </summary>
    public static bool IsSupportedOnRuntime(MediaGpuRuntime? gpu, bool allowSm75Fallback = false)
    {
        if (gpu == null || gpu.IsHip) return false;
        if (gpu.Driver.CudaContext is not GpuContext cudaCtx) return false;
        return allowSm75Fallback || cudaCtx.ComputeCapability.Major >= 8;
    }

    /// <summary>
    /// Attaches or replaces a packed SVDQuant matrix for <paramref name="layerKey"/>.
    /// For zero-overhead fused epilogue bias addition, set <see cref="SvdQuantPackedMatrix.Bias"/>;
    /// if omitted, <see cref="TryDispatchDevice(MediaGpuRuntime, string, IntPtr, IntPtr, IntPtr, int, int, int, IntPtr)"/> applies any non-zero GGUF fallback bias via <c>add_bias_batch</c>.
    /// </summary>
    public FluxSvdQuantWeights Attach(string layerKey, SvdQuantPackedMatrix matrix)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(layerKey))
            throw new ArgumentException("Layer key must be non-empty.", nameof(layerKey));
        ArgumentNullException.ThrowIfNull(matrix);
        ValidatePackedMatrix(layerKey, matrix);

        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _packed[layerKey] = matrix;
            EvictKeyFromAllCachesLocked(layerKey);
        }
        return this;
    }

    public bool Remove(string layerKey)
    {
        if (string.IsNullOrWhiteSpace(layerKey)) return false;
        lock (_sync)
        {
            bool removed = _packed.Remove(layerKey);
            if (removed)
                EvictKeyFromAllCachesLocked(layerKey);
            return removed;
        }
    }

    public void Clear()
    {
        lock (_sync)
        {
            _packed.Clear();
            EvictAllGpuCachesLocked();
        }
    }

    public bool IsAttached(string layerKey)
    {
        if (string.IsNullOrWhiteSpace(layerKey)) return false;
        lock (_sync) return _packed.ContainsKey(layerKey);
    }

    public bool TryGet(string layerKey, out SvdQuantPackedMatrix? matrix)
    {
        if (string.IsNullOrWhiteSpace(layerKey))
        {
            matrix = null;
            return false;
        }
        lock (_sync) return _packed.TryGetValue(layerKey, out matrix);
    }

    /// <summary>
    /// Estimates total VRAM compression relative to FP16 weights across all attached layers.
    /// </summary>
    public double EstimateTotalVramReductionFactor()
    {
        lock (_sync)
        {
            double fp16Bytes = 0.0;
            double packedBytes = 0.0;
            foreach (var mat in _packed.Values)
            {
                fp16Bytes += (double)mat.M * mat.K * sizeof(ushort);
                packedBytes += mat.PackedBytes;
            }
            return packedBytes > 0.0 ? fp16Bytes / packedBytes : 0.0;
        }
    }

    /// <summary>
    /// Attempts to execute <c>dY[batchSize, nRows] = dX[batchSize, nCols] * W_svd^T (+ bias)</c> directly on
    /// <paramref name="gpu"/> using <see cref="CudaSvdQuantRunner.ForwardFp32"/>.
    /// Returns <see langword="false"/> if the runtime is unsupported, disabled after init failure, or
    /// <paramref name="layerKey"/> is not attached. Throws <see cref="InvalidOperationException"/> if an
    /// attached layer's dimensions do not match <paramref name="nCols"/> / <paramref name="nRows"/>.
    /// </summary>
    public bool TryDispatchDevice(
        MediaGpuRuntime gpu,
        string layerKey,
        IntPtr dX,
        IntPtr dY,
        IntPtr dBiasFallback,
        int nCols,
        int nRows,
        int batchSize,
        IntPtr stream = default)
        => TryDispatchDevice(gpu, layerKey, dX, dY, dBiasFallback, nCols, nRows, batchSize, out _, stream);

    private bool TryDispatchDevice(
        MediaGpuRuntime gpu,
        string layerKey,
        IntPtr dX,
        IntPtr dY,
        IntPtr dBiasFallback,
        int nCols,
        int nRows,
        int batchSize,
        out bool usedPackedBias,
        IntPtr stream = default)
    {
        usedPackedBias = false;
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!IsSupportedOnRuntime(gpu, AllowSm75Fallback)) return false;
        if (string.IsNullOrWhiteSpace(layerKey) || batchSize <= 0 || nCols <= 0 || nRows <= 0) return false;
        if (dX == IntPtr.Zero || dY == IntPtr.Zero) return false;

        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_packed.TryGetValue(layerKey, out var mat))
                return false;

            if (mat.K != nCols || mat.M != nRows)
            {
                throw new InvalidOperationException(
                    $"SVDQuant shape mismatch for '{layerKey}': attached [{mat.M}, {mat.K}] != dispatch [{nRows}, {nCols}].");
            }

            if (!_gpuCaches.TryGetValue(gpu, out var cache))
            {
                cache = CreateRuntimeCache(gpu);
                _gpuCaches[gpu] = cache;
            }

            if (cache.Disabled || cache.Runner == null)
                return false;

            if (!cache.Layers.TryGetValue(layerKey, out var devLayer))
            {
                devLayer = cache.Runner.Upload(mat);
                cache.Layers[layerKey] = devLayer;
            }

            cache.Runner.ForwardFp32(devLayer, dX, dY, batchSize, stream);
            usedPackedBias = devLayer.Bias != IntPtr.Zero;

            // If packed layer carried no fused bias, apply caller's GGUF device bias so it is never silently dropped.
            if (!usedPackedBias && dBiasFallback != IntPtr.Zero)
            {
                int total = checked(batchSize * nRows);
                if (cache.FnAddBiasBatch == IntPtr.Zero)
                    throw new MissingMethodException("CUDA kernel 'add_bias_batch' is required to apply fallback bias when SvdQuantPackedMatrix.Bias is null.");

                IntPtr pY = dY;
                IntPtr pB = dBiasFallback;
                int size = nRows;
                int totalElems = total;
                IntPtr* args = stackalloc IntPtr[4];
                args[0] = (IntPtr)(&pY);
                args[1] = (IntPtr)(&pB);
                args[2] = (IntPtr)(&size);
                args[3] = (IntPtr)(&totalElems);
                gpu.LaunchKernel(
                    cache.FnAddBiasBatch,
                    (uint)((total + 255) / 256), 1, 1,
                    256, 1, 1,
                    0, stream, (IntPtr)args, "add_bias_batch(svdquant_fallback)");
            }

            return true;
        }
    }

    /// <summary>
    /// Host-pointer variant for <c>FluxDiT</c> hybrid dispatch. Executes via <see cref="TryDispatchDevice(MediaGpuRuntime, string, IntPtr, IntPtr, IntPtr, int, int, int, IntPtr)"/>
    /// using <paramref name="gpu"/> pooled scratch buffers when supported and attached; otherwise returns <see langword="false"/>.
    /// </summary>
    public bool TryDispatchHost(
        MediaGpuRuntime? gpu,
        string layerKey,
        float* xBatch,
        float* yBatch,
        float* biasFallback,
        int nCols,
        int nRows,
        int batchSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (gpu == null || !IsSupportedOnRuntime(gpu, AllowSm75Fallback)) return false;
        if (string.IsNullOrWhiteSpace(layerKey) || xBatch == null || yBatch == null || batchSize <= 0 || nCols <= 0 || nRows <= 0)
            return false;

        nuint xBytes = checked((nuint)((long)batchSize * nCols * sizeof(float)));
        nuint yBytes = checked((nuint)((long)batchSize * nRows * sizeof(float)));
        var (dX, xCap) = gpu.BufferPool.Rent(xBytes);
        var (dY, yCap) = gpu.BufferPool.Rent(yBytes);
        try
        {
            gpu.CopyToDevice(dX, (IntPtr)xBatch, xBytes);
            bool ran = TryDispatchDevice(gpu, layerKey, dX, dY, IntPtr.Zero, nCols, nRows, batchSize, out bool usedPackedBias);
            if (!ran) return false;
            gpu.Synchronize();
            gpu.CopyToHost((IntPtr)yBatch, dY, yBytes);

            if (!usedPackedBias && biasFallback != null)
            {
                for (int b = 0; b < batchSize; b++)
                {
                    float* row = yBatch + (long)b * nRows;
                    for (int r = 0; r < nRows; r++)
                        row[r] += biasFallback[r];
                }
            }
            return true;
        }
        finally
        {
            gpu.BufferPool.Return(dY, yCap);
            gpu.BufferPool.Return(dX, xCap);
        }
    }

    /// <summary>
    /// Evicts cached SVDQuant device layers and runner state for <paramref name="gpu"/> (or all runtimes when <see langword="null"/>).
    /// </summary>
    public void EvictGpuCache(MediaGpuRuntime? gpu = null)
    {
        lock (_sync)
        {
            if (gpu != null)
            {
                if (_gpuCaches.Remove(gpu, out var cache))
                    DisposeRuntimeCache(cache);
                return;
            }
            EvictAllGpuCachesLocked();
        }
    }

    private RuntimeCache CreateRuntimeCache(MediaGpuRuntime gpu)
    {
        var cache = new RuntimeCache();
        try
        {
            var cudaCtx = gpu.Driver.CudaContext!;
            cache.Runner = new CudaSvdQuantRunner(cudaCtx, ownsContext: false);
            cache.FnAddBiasBatch = gpu.TryGetFunction("add_bias_batch");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning(
                $"[FluxSvdQuantWeights] CUDA SVDQuant init skipped [{ex.GetType().Name}]: {ex.Message}; falling back to standard GGUF kernels.",
                ex);
            cache.Disabled = true;
            cache.Runner?.Dispose();
            cache.Runner = null;
        }
        return cache;
    }

    private static void ValidatePackedMatrix(string layerKey, SvdQuantPackedMatrix mat)
    {
        if (mat.M <= 0 || mat.K <= 0)
            throw new ArgumentOutOfRangeException(nameof(mat), $"SVDQuant '{layerKey}' dimensions must be positive (M={mat.M}, K={mat.K}).");
        if (mat.GroupSize is not (64 or 128) || (mat.K % mat.GroupSize) != 0)
            throw new ArgumentException($"SVDQuant '{layerKey}' GroupSize={mat.GroupSize} must be 64 or 128 and divide K={mat.K}.", nameof(mat));
        if (mat.Rank is not (0 or SvdQuantizer.SupportedLoraRank))
            throw new ArgumentException($"SVDQuant '{layerKey}' Rank={mat.Rank} must be 0 or 32.", nameof(mat));

        long expectedWs4 = (long)mat.M * (mat.K >> 3);
        long expectedWsc = (long)mat.M * (mat.K / mat.GroupSize);
        if (mat.WS4 == null || mat.WS4.Length < expectedWs4)
            throw new ArgumentException($"SVDQuant '{layerKey}' WS4 length {mat.WS4?.Length ?? 0} < required {expectedWs4}.", nameof(mat));
        if (mat.WScFp16 == null || mat.WScFp16.Length < expectedWsc)
            throw new ArgumentException($"SVDQuant '{layerKey}' WScFp16 length {mat.WScFp16?.Length ?? 0} < required {expectedWsc}.", nameof(mat));

        if (mat.Rank == SvdQuantizer.SupportedLoraRank)
        {
            if (mat.L1Fp16 == null || mat.L2Fp16 == null)
                throw new ArgumentException($"SVDQuant '{layerKey}' Rank=32 requires both L1Fp16 and L2Fp16.", nameof(mat));
            long expectedL1 = (long)mat.M * SvdQuantizer.SupportedLoraRank;
            long expectedL2 = (long)SvdQuantizer.SupportedLoraRank * mat.K;
            if (mat.L1Fp16.Length < expectedL1)
                throw new ArgumentException($"SVDQuant '{layerKey}' L1Fp16 length {mat.L1Fp16.Length} < required {expectedL1}.", nameof(mat));
            if (mat.L2Fp16.Length < expectedL2)
                throw new ArgumentException($"SVDQuant '{layerKey}' L2Fp16 length {mat.L2Fp16.Length} < required {expectedL2}.", nameof(mat));
        }

        if (mat.Bias != null && mat.Bias.Length < mat.M)
            throw new ArgumentException($"SVDQuant '{layerKey}' Bias length {mat.Bias.Length} < required {mat.M}.", nameof(mat));
    }

    private void EvictKeyFromAllCachesLocked(string layerKey)
    {
        foreach (var cache in _gpuCaches.Values)
        {
            if (cache.Layers.Remove(layerKey, out var layer))
            {
                try { layer.Dispose(); } catch { /* runtime may already be disposed */ }
            }
        }
    }

    private void EvictAllGpuCachesLocked()
    {
        foreach (var cache in _gpuCaches.Values)
            DisposeRuntimeCache(cache);
        _gpuCaches.Clear();
    }

    private static void DisposeRuntimeCache(RuntimeCache cache)
    {
        foreach (var layer in cache.Layers.Values)
        {
            try { layer.Dispose(); } catch { /* ignore during teardown */ }
        }
        cache.Layers.Clear();
        try { cache.Runner?.Dispose(); } catch { /* ignore during teardown */ }
        cache.Runner = null;
    }

    public void Dispose()
    {
        if (_disposed) return;
        lock (_sync)
        {
            if (_disposed) return;
            _disposed = true;
            EvictAllGpuCachesLocked();
            _packed.Clear();
        }
    }
}
