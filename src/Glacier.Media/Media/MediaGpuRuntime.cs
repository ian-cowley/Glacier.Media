namespace Glacier.Media;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;

/// <summary>
/// Selects which compute backend <see cref="MediaGpuRuntime"/> should target.
/// </summary>
public enum MediaDevicePreference
{
    /// <summary>Prefer NVIDIA CUDA if available, then AMD ROCm/HIP, else CPU SIMD fallback.</summary>
    Auto = 0,
    /// <summary>Force NVIDIA CUDA (<c>nvcuda.dll</c> / <c>libcuda.so.1</c>).</summary>
    Cuda = 1,
    /// <summary>Force AMD ROCm/HIP (<c>amdhip64*.dll</c> / <c>libamdhip64.so</c>).</summary>
    Hip = 2,
    /// <summary>Disable GPU acceleration and execute on CPU SIMD.</summary>
    Cpu = 3,
    /// <summary>Force Apple Silicon Metal 3/4 zero-copy UMA (macOS <c>osx-arm64</c>).</summary>
    Metal = 4
}

/// <summary>
/// Unified dual-vendor GPU execution runtime for <c>Glacier.Media</c> built directly on
/// <see cref="NativeGpuDriver"/> (NVIDIA CUDA + AMD ROCm/HIP Wave32/Wave64).
/// Shares a ref-counted driver context, compiled kernel module (<c>kernels.cubin</c> / <c>kernels_*.hsaco</c>),
/// pooled VRAM arena (<see cref="MediaGpuBufferPool"/>), <see cref="WddmVramGuard"/> headroom inspection,
/// and hardware Tensor-Core / RDNA 3.5 WMMA quantized GEMM dispatch across FLUX and Wan pipelines.
/// </summary>
public sealed unsafe class MediaGpuRuntime : IDisposable
{
    private sealed class SharedBackend : IDisposable
    {
        public readonly (bool IsHip, int DeviceOrdinal) Key;
        public readonly NativeGpuDriver Driver;
        public readonly IntPtr Module;
        public readonly MediaGpuBufferPool BufferPool;
        public readonly ConcurrentDictionary<string, IntPtr> KernelCache = new(StringComparer.Ordinal);
        public readonly bool IsWmmaAvailable;
        public readonly bool IsMmaQ8Available;
        public readonly bool IsIntegratedApu;
        public int RefCount;
        public bool Disposed;

        // Pre-resolved quantized GEMM kernels
        public readonly IntPtr FnQuantQ8_1Batch;
        public readonly IntPtr FnGemmQ4KMma;
        public readonly IntPtr FnGemmQ5KMma;
        public readonly IntPtr FnGemmQ6KMma;
        public readonly IntPtr FnGemmQ2_0Mma;
        public readonly IntPtr FnGemmQ4KMmaQ8;
        public readonly IntPtr FnGemmQ5KMmaQ8;
        public readonly IntPtr FnGemmQ6KMmaQ8;
        public readonly IntPtr FnGemmQ8_0MmaQ8;
        public readonly IntPtr FnGemmQ4KMmaQ8_128;
        public readonly IntPtr FnGemmQ5KMmaQ8_128;
        public readonly IntPtr FnGemmQ8_0MmaQ8_128;

        public readonly IntPtr FnGemmQ4KBatch;
        public readonly IntPtr FnGemmQ5KBatch;
        public readonly IntPtr FnGemmQ6KBatch;
        public readonly IntPtr FnGemmQ8_0Batch;
        public readonly IntPtr FnGemmQ4_0Batch;
        public readonly IntPtr FnGemmQ3KBatch;
        public readonly IntPtr FnGemmQ2KBatch;
        public readonly IntPtr FnGemmGgmlQ2_0Batch;
        public readonly IntPtr FnGemmF16Batch;
        public readonly IntPtr FnGemmF16MmaAsync;
        public readonly IntPtr FnGemmBf16Batch;
        public readonly IntPtr FnGemmFp32Batch;
        public readonly IntPtr FnF32ToF16Batch;

        public SharedBackend((bool IsHip, int DeviceOrdinal) key, NativeGpuDriver driver, IntPtr module)
        {
            Key = key;
            Driver = driver;
            Module = module;
            BufferPool = new MediaGpuBufferPool(driver);
            RefCount = 1;

            IsIntegratedApu = driver.IsHip && (
                driver.ArchString.StartsWith("gfx115", StringComparison.OrdinalIgnoreCase) ||
                driver.DeviceName.Contains("890M", StringComparison.OrdinalIgnoreCase) ||
                driver.DeviceName.Contains("880M", StringComparison.OrdinalIgnoreCase) ||
                driver.DeviceName.Contains("780M", StringComparison.OrdinalIgnoreCase) ||
                driver.DeviceName.Contains("Radeon(TM) Graphics", StringComparison.OrdinalIgnoreCase));

            FnQuantQ8_1Batch = TryGetFunction("quantize_q8_1_batch");
            FnGemmQ4KMma = TryGetFunction("gemm_q4_k_mma");
            FnGemmQ5KMma = TryGetFunction("gemm_q5_k_mma");
            FnGemmQ6KMma = TryGetFunction("gemm_q6_k_mma");
            FnGemmQ2_0Mma = TryGetFunction("gemm_ggml_q2_0_mma");
            FnGemmQ4KMmaQ8 = TryGetFunction("gemm_q4_k_mma_q8");
            FnGemmQ5KMmaQ8 = TryGetFunction("gemm_q5_k_mma_q8");
            FnGemmQ6KMmaQ8 = TryGetFunction("gemm_q6_k_mma_q8");
            FnGemmQ8_0MmaQ8 = TryGetFunction("gemm_q8_0_mma_q8");
            bool isCudaSm80Plus = !driver.IsHip && (
                (driver.ArchString.StartsWith("sm_", StringComparison.OrdinalIgnoreCase) &&
                 int.TryParse(driver.ArchString.AsSpan(3), out int sm) && sm >= 80));
            FnGemmQ4KMmaQ8_128 = isCudaSm80Plus ? TryGetFunction("gemm_q4_k_mma_q8_128x128") : IntPtr.Zero;
            FnGemmQ5KMmaQ8_128 = isCudaSm80Plus ? TryGetFunction("gemm_q5_k_mma_q8_128x128") : IntPtr.Zero;
            FnGemmQ8_0MmaQ8_128 = isCudaSm80Plus ? TryGetFunction("gemm_q8_0_mma_q8_128x128") : IntPtr.Zero;

            FnGemmQ4KBatch = TryGetFunction("gemm_q4_k_batch");
            FnGemmQ5KBatch = TryGetFunction("gemm_q5_k_batch");
            FnGemmQ6KBatch = TryGetFunction("gemm_q6_k_batch");
            FnGemmQ8_0Batch = TryGetFunction("gemm_q8_0_batch");
            FnGemmQ4_0Batch = TryGetFunction("gemm_q4_0_batch");
            FnGemmQ3KBatch = TryGetFunction("gemm_q3_k_batch");
            FnGemmQ2KBatch = TryGetFunction("gemm_q2_k_batch");
            FnGemmGgmlQ2_0Batch = TryGetFunction("gemm_ggml_q2_0_batch");
            FnGemmF16Batch = TryGetFunction("gemm_f16_batch");
            FnGemmF16MmaAsync = TryGetFunction("gemm_f16_mma_async");
            FnGemmBf16Batch = TryGetFunction("gemm_bf16_batch");
            FnGemmFp32Batch = TryGetFunction("gemm_fp32_batch");
            FnF32ToF16Batch = TryGetFunction("f32_to_f16_batch");

            bool archHasWmma = !driver.IsHip || driver.ArchString.StartsWith("gfx11", StringComparison.OrdinalIgnoreCase);
            IsWmmaAvailable = archHasWmma && FnGemmQ4KMma != IntPtr.Zero;
            IsMmaQ8Available = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_MEDIA_NO_MMA_Q8"), "1", StringComparison.Ordinal)
                && FnQuantQ8_1Batch != IntPtr.Zero
                && FnGemmQ4KMmaQ8 != IntPtr.Zero;
        }

        public IntPtr TryGetFunction(string name)
        {
            return KernelCache.GetOrAdd(name, n =>
            {
                Driver.MakeCurrent();
                return Driver.ModuleGetFunction(out IntPtr fn, Module, n) == 0 ? fn : IntPtr.Zero;
            });
        }

        public IntPtr GetFunction(string name)
        {
            IntPtr fn = TryGetFunction(name);
            if (fn == IntPtr.Zero)
                throw new MissingMethodException($"GPU kernel '{name}' was not found in loaded {(Driver.IsHip ? "HSACO" : "CUBIN")} module for {Driver.ArchString}.");
            return fn;
        }

        public void Dispose()
        {
            if (Disposed) return;
            Disposed = true;
            try
            {
                BufferPool.Dispose();
                if (Module != IntPtr.Zero)
                {
                    Driver.MakeCurrent();
                    Driver.ModuleUnload(Module);
                }
            }
            catch
            {
                // Ignore unload errors during teardown.
            }
            finally
            {
                Driver.Dispose();
            }
        }
    }

    private static readonly Lock s_registryLock = new();
    private static readonly Dictionary<(bool IsHip, int DeviceOrdinal), SharedBackend> s_sharedBackends = new();

    private readonly SharedBackend _backend;
    private readonly bool _isShared;
    private readonly Lock _mmaQ8Lock = new();
    private readonly Dictionary<IntPtr, (IntPtr DQ, nuint QCap, IntPtr DDS, nuint DsCap)> _mmaQ8Scratch = new();
    private int _disposed;

    private MediaGpuRuntime(SharedBackend backend, bool isShared)
    {
        _backend = backend;
        _isShared = isShared;
    }

    public static bool IsCudaAvailable => NativeGpuDriver.IsCudaSupported;
    public static bool IsHipAvailable => NativeGpuDriver.IsHipSupported;
    public static bool IsAnyGpuAvailable => NativeGpuDriver.IsCudaSupported || NativeGpuDriver.IsHipSupported;

    public NativeGpuDriver Driver => _backend.Driver;
    public MediaGpuBufferPool BufferPool => _backend.BufferPool;
    public bool IsHip => _backend.Driver.IsHip;
    public string ActiveBackend => _backend.Driver.IsHip ? "Hip" : "Cuda";
    public string DeviceName => _backend.Driver.DeviceName;
    public string ArchString => _backend.Driver.ArchString;
    public ulong TotalVramBytes => _backend.Driver.TotalVramBytes;
    public int WarpSize => _backend.Driver.WarpSize;
    public int MultiprocessorCount => _backend.Driver.MultiprocessorCount;
    public bool IsWmmaAvailable => _backend.IsWmmaAvailable;
    public bool IsMmaQ8Available => _backend.IsMmaQ8Available;
    public bool IsIntegratedApu => _backend.IsIntegratedApu;

    /// <summary>
    /// Attempts to acquire a <see cref="MediaGpuRuntime"/> matching <paramref name="preference"/>.
    /// Returns <see langword="null"/> if CPU was requested or no matching GPU driver/binary is available.
    /// </summary>
    public static MediaGpuRuntime? TryAcquire(
        MediaDevicePreference preference = MediaDevicePreference.Auto,
        int deviceOrdinal = 0,
        bool shared = true)
    {
        if (preference == MediaDevicePreference.Cpu)
            return null;

        if (preference == MediaDevicePreference.Cuda)
            return TryAcquireSpecific(isHip: false, deviceOrdinal, shared);

        if (preference == MediaDevicePreference.Hip)
            return TryAcquireSpecific(isHip: true, deviceOrdinal, shared);

        // Auto: prefer NVIDIA CUDA first, then AMD ROCm/HIP.
        var cuda = TryAcquireSpecific(isHip: false, deviceOrdinal, shared);
        if (cuda != null)
            return cuda;

        return TryAcquireSpecific(isHip: true, deviceOrdinal, shared);
    }

    private static MediaGpuRuntime? TryAcquireSpecific(bool isHip, int deviceOrdinal, bool shared)
    {
        if (isHip && !NativeGpuDriver.IsHipSupported) return null;
        if (!isHip && !NativeGpuDriver.IsCudaSupported) return null;

        var key = (isHip, deviceOrdinal);
        if (shared)
        {
            lock (s_registryLock)
            {
                if (s_sharedBackends.TryGetValue(key, out var existing) && !existing.Disposed)
                {
                    existing.RefCount++;
                    return new MediaGpuRuntime(existing, isShared: true);
                }
            }
        }

        NativeGpuDriver? driver = null;
        IntPtr module = IntPtr.Zero;
        try
        {
            driver = isHip
                ? NativeGpuDriver.CreateHip(deviceOrdinal)
                : NativeGpuDriver.CreateCuda(deviceOrdinal);

            byte[] image = isHip
                ? KernelCompiler.GetHipKernels(driver.ArchString)
                : KernelCompiler.GetOrCompileKernels(driver.ArchString);

            driver.MakeCurrent();
            driver.Check(driver.ModuleLoadData(out module, image), isHip ? "hipModuleLoadData" : "cuModuleLoadData");

            var created = new SharedBackend(key, driver, module);

            if (shared)
            {
                lock (s_registryLock)
                {
                    if (s_sharedBackends.TryGetValue(key, out var raceExisting) && !raceExisting.Disposed)
                    {
                        raceExisting.RefCount++;
                        created.Dispose();
                        return new MediaGpuRuntime(raceExisting, isShared: true);
                    }
                    s_sharedBackends[key] = created;
                }
            }

            GlacierDiagnostics.LogInformation(
                $"[MediaGpuRuntime] Initialized {created.Driver.DeviceName} ({(isHip ? "HIP" : "CUDA")} {created.Driver.ArchString}, Wave{created.Driver.WarpSize}, WMMA={created.IsWmmaAvailable}, MmaQ8={created.IsMmaQ8Available}).");
            return new MediaGpuRuntime(created, isShared: shared);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning(
                $"[MediaGpuRuntime] {(isHip ? "HIP" : "CUDA")} init skipped [{ex.GetType().Name}]: {ex.Message}", ex);
            if (driver != null)
            {
                if (module != IntPtr.Zero)
                {
                    try { driver.ModuleUnload(module); } catch { /* ignore */ }
                }
                driver.Dispose();
            }
            return null;
        }
    }

    public IntPtr GetFunction(string kernelName)
    {
        ThrowIfDisposed();
        return _backend.GetFunction(kernelName);
    }

    public IntPtr TryGetFunction(string kernelName)
    {
        ThrowIfDisposed();
        return _backend.TryGetFunction(kernelName);
    }

    public void MakeCurrent()
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
    }

    public void Synchronize()
    {
        ThrowIfDisposed();
        _backend.Driver.Synchronize();
    }

    public IntPtr AllocateDevice(nuint bytes)
    {
        ThrowIfDisposed();
        return _backend.Driver.AllocateDevice(bytes);
    }

    public void FreeDevice(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero) return;
        if (Volatile.Read(ref _disposed) != 0) return;
        _backend.Driver.FreeDevice(ptr);
    }

    public void CopyToDevice(IntPtr dstDevice, IntPtr srcHost, nuint bytes)
    {
        ThrowIfDisposed();
        _backend.Driver.CopyToDevice(dstDevice, srcHost, bytes);
    }

    public void CopyToDeviceAsync(IntPtr dstDevice, IntPtr srcHost, nuint bytes, IntPtr stream)
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.MemcpyHtoDAsync(dstDevice, srcHost, bytes, stream), "MemcpyHtoDAsync");
    }

    public void CopyToHost(IntPtr dstHost, IntPtr srcDevice, nuint bytes)
    {
        ThrowIfDisposed();
        _backend.Driver.CopyToHost(dstHost, srcDevice, bytes);
    }

    public void MemsetZero(IntPtr dstDevice, nuint bytes)
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.MemsetD8(dstDevice, 0, bytes), "MemsetD8(0)");
    }

    public IntPtr AllocHostPinned(nuint bytes)
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        return _backend.Driver.MemHostAlloc(out IntPtr ptr, bytes, 0) == 0 ? ptr : IntPtr.Zero;
    }

    public void FreeHostPinned(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero || Volatile.Read(ref _disposed) != 0) return;
        _backend.Driver.MakeCurrent();
        _backend.Driver.MemFreeHost(ptr);
    }

    public IntPtr CreateStream()
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.StreamCreate(out IntPtr s, 0), "StreamCreate");
        return s;
    }

    public void DestroyStream(IntPtr stream)
    {
        if (stream == IntPtr.Zero || Volatile.Read(ref _disposed) != 0) return;
        _backend.Driver.MakeCurrent();
        _backend.Driver.StreamDestroy(stream);
    }

    public void StreamSynchronize(IntPtr stream)
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.StreamSynchronize(stream), "StreamSynchronize");
    }

    public void StreamWaitEvent(IntPtr stream, IntPtr ev)
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.StreamWaitEvent(stream, ev, 0), "StreamWaitEvent");
    }

    public IntPtr CreateEvent()
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        // CU_EVENT_DISABLE_TIMING = 0x02
        _backend.Driver.Check(_backend.Driver.EventCreate(out IntPtr ev, 0x02), "EventCreate");
        return ev;
    }

    public void DestroyEvent(IntPtr ev)
    {
        if (ev == IntPtr.Zero || Volatile.Read(ref _disposed) != 0) return;
        _backend.Driver.MakeCurrent();
        _backend.Driver.EventDestroy(ev);
    }

    public void RecordEvent(IntPtr ev, IntPtr stream)
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.EventRecord(ev, stream), "EventRecord");
    }

    public void EventSynchronize(IntPtr ev)
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.EventSynchronize(ev), "EventSynchronize");
    }

    public bool HasF16MmaAsync => _backend.FnGemmF16MmaAsync != IntPtr.Zero;

    public void CastF32ToF16(IntPtr dSrcF32, IntPtr dDstF16, int count, IntPtr stream = default)
    {
        ThrowIfDisposed();
        if (count <= 0) return;
        IntPtr fn = _backend.FnF32ToF16Batch != IntPtr.Zero ? _backend.FnF32ToF16Batch : GetFunction("f32_to_f16_batch");
        int localCount = count;
        int nVec4 = (count + 3) >> 2;
        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dSrcF32;
        pArgs[1] = &dDstF16;
        pArgs[2] = &localCount;
        LaunchKernel(fn, (uint)((nVec4 + 255) >> 8), 1, 1, 256, 1, 1, 0, stream, (IntPtr)pArgs, "f32_to_f16_batch");
    }

    /// <summary>
    /// Launches FP16 Tensor Core GEMM (<c>gemm_f16_mma_async</c>) with strict <c>(nCols &amp; 31) == 0</c> alignment guard.
    /// Returns <see langword="false"/> if unsupported or unaligned so callers can fall back to FP32-input <c>gemm_f16_batch</c>.
    /// </summary>
    public bool TryLaunchGemmF16MmaAsync(
        IntPtr dW_f16, IntPtr dB_f32, IntPtr dX_f16, IntPtr dY_f32,
        int nCols, int nRows, int batchSize,
        IntPtr dResidual = default, IntPtr stream = default)
    {
        ThrowIfDisposed();
        if (_backend.FnGemmF16MmaAsync == IntPtr.Zero || batchSize < 16 || (nCols & 31) != 0 || nRows <= 0)
            return false;

        int localK = nCols;
        int localM = nRows;
        int localB = batchSize;
        void** args = stackalloc void*[8];
        args[0] = &dY_f32;
        args[1] = &dX_f16;
        args[2] = &dW_f16;
        args[3] = &localK;
        args[4] = &localM;
        args[5] = &localB;
        args[6] = &dB_f32;
        args[7] = &dResidual;
        LaunchKernel(
            _backend.FnGemmF16MmaAsync,
            (uint)((nRows + 127) / 128), (uint)((batchSize + 127) / 128), 1,
            256, 1, 1,
            0, stream, (IntPtr)args, "gemm_f16_mma_async");
        return true;
    }

    public void CopyDeviceToDevice(IntPtr dstDevice, IntPtr srcDevice, nuint bytes, string opName = "MemcpyDtoD")
    {
        ThrowIfDisposed();
        _backend.Driver.MakeCurrent();
        _backend.Driver.Check(_backend.Driver.MemcpyDtoD(dstDevice, srcDevice, bytes), opName);
    }

    public (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo()
    {
        ThrowIfDisposed();
        return _backend.Driver.GetMemoryInfo();
    }

    /// <summary>
    /// Evaluates current GPU VRAM headroom against <see cref="WddmVramGuard"/> safety ceilings.
    /// </summary>
    public VramHeadroomSnapshot QueryVramHeadroom(ulong? explicitReserveBytes = null)
    {
        ThrowIfDisposed();
        var (freeBytes, totalBytes) = _backend.Driver.GetMemoryInfo();
        ulong usedBytes = totalBytes > freeBytes ? totalBytes - freeBytes : 0UL;
        return WddmVramGuard.EvaluateHeadroom(
            dedicatedVramBytes: totalBytes,
            osBudgetBytes: totalBytes,
            currentUsageBytes: usedBytes,
            isWindowsWddm: OperatingSystem.IsWindows(),
            isUnifiedMemory: _backend.IsIntegratedApu,
            explicitReserveBytes: explicitReserveBytes);
    }

    public void LaunchKernel(
        IntPtr fn,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes,
        IntPtr stream,
        IntPtr kernelParams,
        string opName)
    {
        ThrowIfDisposed();
        _backend.Driver.Check(
            _backend.Driver.LaunchKernel(
                fn,
                gridDimX, gridDimY, gridDimZ,
                blockDimX, blockDimY, blockDimZ,
                sharedMemBytes,
                stream,
                kernelParams,
                IntPtr.Zero),
            opName);
    }

    /// <summary>
    /// Returns true if <paramref name="type"/> has a compiled GPU batched GEMM kernel in this runtime.
    /// </summary>
    public bool SupportsGpuMatMul(GgufType type)
    {
        ThrowIfDisposed();
        return type switch
        {
            GgufType.Q4_K => _backend.FnGemmQ4KBatch != IntPtr.Zero,
            GgufType.Q5_K => _backend.FnGemmQ5KBatch != IntPtr.Zero,
            GgufType.Q6_K => _backend.FnGemmQ6KBatch != IntPtr.Zero,
            GgufType.Q8_0 => _backend.FnGemmQ8_0Batch != IntPtr.Zero,
            GgufType.Q4_0 => _backend.FnGemmQ4_0Batch != IntPtr.Zero,
            GgufType.Q3_K => _backend.FnGemmQ3KBatch != IntPtr.Zero,
            GgufType.Q2_K => _backend.FnGemmQ2KBatch != IntPtr.Zero,
            GgufType.GgmlQ2_0 => _backend.FnGemmGgmlQ2_0Batch != IntPtr.Zero,
            GgufType.F16 => _backend.FnGemmF16Batch != IntPtr.Zero,
            GgufType.BF16 => _backend.FnGemmBf16Batch != IntPtr.Zero,
            GgufType.F32 => _backend.FnGemmFp32Batch != IntPtr.Zero,
            _ => false
        };
    }

    /// <summary>
    /// Pre-allocates per-stream <c>mma_q8</c> scratch capacity before CUDA Graph capture so graph
    /// recording never triggers lazy buffer reallocation or host synchronization.
    /// </summary>
    public void EnsureMmaQ8ScratchCapacity(IntPtr stream, int maxCols, int maxBatch)
    {
        ThrowIfDisposed();
        if (maxCols <= 0 || maxBatch <= 0 || !_backend.IsMmaQ8Available) return;
        nuint qBytes = (nuint)((long)maxBatch * maxCols);
        nuint dsBytes = (nuint)((long)maxBatch * ((maxCols + 31) >> 5) * 8L);
        EnsureMmaQ8Scratch(stream, qBytes, dsBytes);
    }

    /// <summary>
    /// Quantizes activation matrix <c>X[batchSize, nCols]</c> into <c>Q8_1</c> blocks on <paramref name="stream"/>
    /// so multiple projections sharing the same input reuse one quantization pass.
    /// </summary>
    public bool TryQuantizeInputQ8_1(
        IntPtr dX,
        IntPtr dQ8Q,
        IntPtr dQ8DS,
        int nCols,
        int batchSize,
        IntPtr stream = default)
    {
        ThrowIfDisposed();
        if (batchSize < 16 || batchSize > 65535 || !_backend.IsMmaQ8Available || (nCols & 31) != 0 || dQ8Q == IntPtr.Zero || dQ8DS == IntPtr.Zero)
            return false;

        int localK = nCols;
        int localB = batchSize;
        void** qArgs = stackalloc void*[5];
        qArgs[0] = &dX;
        qArgs[1] = &dQ8Q;
        qArgs[2] = &dQ8DS;
        qArgs[3] = &localK;
        qArgs[4] = &localB;

        LaunchKernel(
            _backend.FnQuantQ8_1Batch,
            (uint)(((nCols >> 5) + 31) / 32), (uint)batchSize, 1,
            256, 1, 1,
            0, stream, (IntPtr)qArgs, "quantize_q8_1_batch");
        return true;
    }

    /// <summary>
    /// Dispatches <c>gemm_*_mma_q8</c> directly from pre-quantized <c>Q8_1</c> activations,
    /// falling back to standard <see cref="LaunchMatMulBatch"/> if unsupported.
    /// </summary>
    public void LaunchMatMulBatchPreQuantized(
        GgufType weightType,
        IntPtr dW,
        IntPtr dB,
        IntPtr dQ8Q,
        IntPtr dQ8DS,
        IntPtr dXFallback,
        IntPtr dY,
        int nCols,
        int nRows,
        int batchSize,
        IntPtr dResidual = default,
        IntPtr stream = default)
    {
        ThrowIfDisposed();
        if (batchSize <= 0 || nRows <= 0 || nCols <= 0)
            return;

        if (batchSize >= 16 && batchSize <= 65535 && _backend.IsMmaQ8Available && dQ8Q != IntPtr.Zero && dQ8DS != IntPtr.Zero)
        {
            bool use128 = batchSize >= 128;
            IntPtr fnMmaQ8 = weightType switch
            {
                GgufType.Q4_K when (nCols & 255) == 0 => use128 && _backend.FnGemmQ4KMmaQ8_128 != IntPtr.Zero ? _backend.FnGemmQ4KMmaQ8_128 : _backend.FnGemmQ4KMmaQ8,
                GgufType.Q5_K when (nCols & 255) == 0 => use128 && _backend.FnGemmQ5KMmaQ8_128 != IntPtr.Zero ? _backend.FnGemmQ5KMmaQ8_128 : _backend.FnGemmQ5KMmaQ8,
                GgufType.Q6_K when (nCols & 255) == 0 => _backend.FnGemmQ6KMmaQ8,
                GgufType.Q8_0 when (nCols & 31) == 0 => use128 && _backend.FnGemmQ8_0MmaQ8_128 != IntPtr.Zero ? _backend.FnGemmQ8_0MmaQ8_128 : _backend.FnGemmQ8_0MmaQ8,
                _ => IntPtr.Zero
            };

            if (fnMmaQ8 != IntPtr.Zero)
            {
                bool isTile128 = fnMmaQ8 == _backend.FnGemmQ4KMmaQ8_128 || fnMmaQ8 == _backend.FnGemmQ5KMmaQ8_128 || fnMmaQ8 == _backend.FnGemmQ8_0MmaQ8_128;
                int localK = nCols;
                int localM = nRows;
                int localB = batchSize;
                void** mArgs = stackalloc void*[9];
                mArgs[0] = &dY;
                mArgs[1] = &dQ8Q;
                mArgs[2] = &dQ8DS;
                mArgs[3] = &dW;
                mArgs[4] = &localK;
                mArgs[5] = &localM;
                mArgs[6] = &localB;
                mArgs[7] = &dB;
                mArgs[8] = &dResidual;

                uint gridY = isTile128 ? (uint)((batchSize + 127) / 128) : (uint)((batchSize + 63) / 64);
                LaunchKernel(
                    fnMmaQ8,
                    (uint)((nRows + 127) / 128), gridY, 1,
                    256, 1, 1,
                    0, stream, (IntPtr)mArgs, $"gemm_{weightType}_mma_q8_preq");
                return;
            }
        }

        LaunchMatMulBatch(weightType, dW, dB, dXFallback, dY, nCols, nRows, batchSize, dResidual, stream);
    }

    /// <summary>
    /// Dispatches batched matrix multiplication <c>Y[batchSize, nRows] = X[batchSize, nCols] * W[nRows, nCols]^T (+ bias)</c>
    /// on CUDA or HIP, automatically selecting hardware Matrix-Core INT8 (<c>gemm_*_mma_q8</c>),
    /// FP16 WMMA (<c>gemm_*_mma</c>), or warp-batched fallback (<c>gemm_*_batch</c>) per <paramref name="weightType"/>.
    /// </summary>
    public void LaunchMatMulBatch(
        GgufType weightType,
        IntPtr dW,
        IntPtr dB,
        IntPtr dX,
        IntPtr dY,
        int nCols,
        int nRows,
        int batchSize,
        IntPtr dResidual = default,
        IntPtr stream = default,
        bool allowMmaQ8 = true,
        bool allowWmma = true)
    {
        ThrowIfDisposed();
        if (batchSize <= 0 || nRows <= 0 || nCols <= 0)
            return;

        // 1. Hardware INT8 Matrix-Core GEMM (gemm_*_mma_q8) for large batches on Q4_K/Q5_K/Q6_K/Q8_0
        // Note: quantize_q8_1_batch launches gridDimY = batchSize, which must stay <= CUDA/HIP maxGridSize.y (65535).
        if (allowMmaQ8 && batchSize >= 16 && batchSize <= 65535 && _backend.IsMmaQ8Available)
        {
            bool use128 = batchSize >= 128;
            IntPtr fnMmaQ8 = weightType switch
            {
                GgufType.Q4_K when (nCols & 255) == 0 => use128 && _backend.FnGemmQ4KMmaQ8_128 != IntPtr.Zero ? _backend.FnGemmQ4KMmaQ8_128 : _backend.FnGemmQ4KMmaQ8,
                GgufType.Q5_K when (nCols & 255) == 0 => use128 && _backend.FnGemmQ5KMmaQ8_128 != IntPtr.Zero ? _backend.FnGemmQ5KMmaQ8_128 : _backend.FnGemmQ5KMmaQ8,
                GgufType.Q6_K when (nCols & 255) == 0 => _backend.FnGemmQ6KMmaQ8,
                GgufType.Q8_0 when (nCols & 31) == 0 => use128 && _backend.FnGemmQ8_0MmaQ8_128 != IntPtr.Zero ? _backend.FnGemmQ8_0MmaQ8_128 : _backend.FnGemmQ8_0MmaQ8,
                _ => IntPtr.Zero
            };

            if (fnMmaQ8 != IntPtr.Zero)
            {
                bool isTile128 = fnMmaQ8 == _backend.FnGemmQ4KMmaQ8_128 || fnMmaQ8 == _backend.FnGemmQ5KMmaQ8_128 || fnMmaQ8 == _backend.FnGemmQ8_0MmaQ8_128;
                nuint qBytes = (nuint)((long)batchSize * nCols);
                nuint dsBytes = (nuint)((long)batchSize * ((nCols + 31) >> 5) * 8L);
                // Per-stream persistent scratch buffers preserve strict FIFO GPU ordering
                // with zero host-side StreamSynchronize stalls between GEMM layers.
                var (dQ8Q, dQ8DS) = EnsureMmaQ8Scratch(stream, qBytes, dsBytes);
                int localK = nCols;
                int localM = nRows;
                int localB = batchSize;

                void** qArgs = stackalloc void*[5];
                qArgs[0] = &dX;
                qArgs[1] = &dQ8Q;
                qArgs[2] = &dQ8DS;
                qArgs[3] = &localK;
                qArgs[4] = &localB;

                LaunchKernel(
                    _backend.FnQuantQ8_1Batch,
                    (uint)(((nCols >> 5) + 31) / 32), (uint)batchSize, 1,
                    256, 1, 1,
                    0, stream, (IntPtr)qArgs, "quantize_q8_1_batch");

                void** mArgs = stackalloc void*[9];
                mArgs[0] = &dY;
                mArgs[1] = &dQ8Q;
                mArgs[2] = &dQ8DS;
                mArgs[3] = &dW;
                mArgs[4] = &localK;
                mArgs[5] = &localM;
                mArgs[6] = &localB;
                mArgs[7] = &dB;
                mArgs[8] = &dResidual;

                uint q8GridY = isTile128 ? (uint)((batchSize + 127) / 128) : (uint)((batchSize + 63) / 64);
                LaunchKernel(
                    fnMmaQ8,
                    (uint)((nRows + 127) / 128), q8GridY, 1,
                    256, 1, 1,
                    0, stream, (IntPtr)mArgs, $"gemm_{weightType}_mma_q8");
                return;
            }
        }

        // 2. Hardware FP16 Tensor-Core / RDNA 3.5 WMMA GEMM (gemm_*_mma)
        if (allowWmma && batchSize >= 16 && _backend.IsWmmaAvailable)
        {
            IntPtr fnMma = weightType switch
            {
                GgufType.Q4_K when (nCols & 255) == 0 => _backend.FnGemmQ4KMma,
                GgufType.Q5_K when (nCols & 255) == 0 => _backend.FnGemmQ5KMma,
                GgufType.Q6_K when (nCols & 255) == 0 => _backend.FnGemmQ6KMma,
                GgufType.GgmlQ2_0 when (nCols & 63) == 0 => _backend.FnGemmQ2_0Mma,
                _ => IntPtr.Zero
            };

            if (fnMma != IntPtr.Zero)
            {
                int localK = nCols;
                int localM = nRows;
                int localB = batchSize;

                void** mmaArgs = stackalloc void*[8];
                mmaArgs[0] = &dY;
                mmaArgs[1] = &dX;
                mmaArgs[2] = &dW;
                mmaArgs[3] = &localK;
                mmaArgs[4] = &localM;
                mmaArgs[5] = &localB;
                mmaArgs[6] = &dB;
                mmaArgs[7] = &dResidual;

                LaunchKernel(
                    fnMma,
                    (uint)((nRows + 63) / 64), (uint)((batchSize + 63) / 64), 1,
                    128, 1, 1,
                    0, stream, (IntPtr)mmaArgs, $"gemm_{weightType}_mma");
                return;
            }
        }

        // 3. Universal warp-batched GEMM fallback covering all 11 GGUF weight formats
        IntPtr fnBatch = ResolveBatchGemmKernel(weightType, out int tokPerTile, out bool gridIs1D);
        if (fnBatch == IntPtr.Zero)
            throw new NotSupportedException($"GPU batched GEMM kernel for GgufType.{weightType} is not available in the loaded module.");

        int bCols = nCols;
        int bRows = nRows;
        int bBatch = batchSize;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dY;
        pArgs[1] = &dX;
        pArgs[2] = &dW;
        pArgs[3] = &bCols;
        pArgs[4] = &bRows;
        pArgs[5] = &bBatch;
        pArgs[6] = &dB;
        pArgs[7] = &dResidual;

        uint gridX = gridIs1D
            ? (uint)(((long)nRows * ((batchSize + tokPerTile - 1) / tokPerTile) + 3) / 4)
            : (uint)((nRows + 3) / 4);
        uint gridY = gridIs1D ? 1u : (uint)((batchSize + tokPerTile - 1) / tokPerTile);

        LaunchKernel(
            fnBatch,
            gridX, gridY, 1,
            128, 1, 1,
            0, stream, (IntPtr)pArgs, $"gemm_{weightType}_batch");
    }

    private IntPtr ResolveBatchGemmKernel(GgufType type, out int tokPerTile, out bool gridIs1D)
    {
        switch (type)
        {
            case GgufType.Q4_K:
                tokPerTile = 16; gridIs1D = false; return _backend.FnGemmQ4KBatch;
            case GgufType.Q4_0:
                tokPerTile = 16; gridIs1D = false; return _backend.FnGemmQ4_0Batch;
            case GgufType.Q5_K:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmQ5KBatch;
            case GgufType.Q6_K:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmQ6KBatch;
            case GgufType.Q8_0:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmQ8_0Batch;
            case GgufType.Q3_K:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmQ3KBatch;
            case GgufType.Q2_K:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmQ2KBatch;
            case GgufType.GgmlQ2_0:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmGgmlQ2_0Batch;
            case GgufType.F16:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmF16Batch;
            case GgufType.BF16:
                tokPerTile = 8; gridIs1D = false; return _backend.FnGemmBf16Batch;
            case GgufType.F32:
                tokPerTile = 8; gridIs1D = true; return _backend.FnGemmFp32Batch;
            default:
                tokPerTile = 8; gridIs1D = false; return IntPtr.Zero;
        }
    }

    private (IntPtr DQ, IntPtr DDS) EnsureMmaQ8Scratch(IntPtr stream, nuint qBytes, nuint dsBytes)
    {
        lock (_mmaQ8Lock)
        {
            _mmaQ8Scratch.TryGetValue(stream, out var cur);
            if (cur.QCap >= qBytes && cur.DsCap >= dsBytes)
                return (cur.DQ, cur.DDS);

            // Wait for any in-flight kernel on this stream before freeing an undersized scratch buffer.
            if (cur.DQ != IntPtr.Zero || cur.DDS != IntPtr.Zero)
            {
                _backend.Driver.MakeCurrent();
                if (stream != IntPtr.Zero)
                    _backend.Driver.StreamSynchronize(stream);
                else
                    _backend.Driver.Synchronize();
            }

            if (cur.QCap < qBytes)
            {
                if (cur.DQ != IntPtr.Zero)
                    _backend.BufferPool.Return(cur.DQ, cur.QCap);
                (cur.DQ, cur.QCap) = _backend.BufferPool.Rent(qBytes);
            }
            if (cur.DsCap < dsBytes)
            {
                if (cur.DDS != IntPtr.Zero)
                    _backend.BufferPool.Return(cur.DDS, cur.DsCap);
                (cur.DDS, cur.DsCap) = _backend.BufferPool.Rent(dsBytes);
            }
            _mmaQ8Scratch[stream] = cur;
            return (cur.DQ, cur.DDS);
        }
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(MediaGpuRuntime));
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        lock (_mmaQ8Lock)
        {
            foreach (var kv in _mmaQ8Scratch)
            {
                if (kv.Value.DQ != IntPtr.Zero)
                    _backend.BufferPool.Return(kv.Value.DQ, kv.Value.QCap);
                if (kv.Value.DDS != IntPtr.Zero)
                    _backend.BufferPool.Return(kv.Value.DDS, kv.Value.DsCap);
            }
            _mmaQ8Scratch.Clear();
        }

        if (!_isShared)
        {
            _backend.Dispose();
            return;
        }

        SharedBackend? toDispose = null;
        lock (s_registryLock)
        {
            _backend.RefCount--;
            if (_backend.RefCount <= 0)
            {
                if (s_sharedBackends.TryGetValue(_backend.Key, out var current) && ReferenceEquals(current, _backend))
                    s_sharedBackends.Remove(_backend.Key);
                toDispose = _backend;
            }
        }
        toDispose?.Dispose();
    }
}
