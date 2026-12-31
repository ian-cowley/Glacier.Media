namespace Glacier.Media;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gpu;

/// <summary>
/// Hybrid VRAM-resident + two-slot ping-pong GPU block streamer using dedicated async H2D transfer
/// and compute streams on <see cref="MediaGpuRuntime"/> (NVIDIA CUDA + AMD ROCm/HIP).
/// Pins as many leading transformer blocks (<c>0..ResidentBlockCount-1</c>) permanently in VRAM as
/// fit within the safe headroom budget, and streams only the remaining tail through a 2-slot ring
/// buffer. When partial residency is active, blocks <c>R</c> and <c>R+1</c> are prefetched on the
/// transfer stream while resident blocks <c>0..R-1</c> execute on the compute stream for zero pipeline bubble.
/// </summary>
public sealed unsafe class AsyncBlockStreamer : IDisposable
{
    private const int SlotCount = 2;
    private const uint CuMemHostRegisterPortable = 0x01;
    private const uint CuMemHostRegisterReadOnly = 0x08;
    private const uint HipHostRegisterPortable = 0x01;
    private const uint HipHostRegisterReadOnly = 0x08;
    private const ulong PageSize = 4096UL;

    private readonly MediaGpuRuntime _runtime;
    private readonly NativeGpuDriver _driver;
    private readonly nuint _slotCapacityBytes;
    private readonly bool _usePinnedStaging;

    private readonly IntPtr[] _deviceSlots = new IntPtr[SlotCount];
    private readonly IntPtr[] _pinnedHostSlots = new IntPtr[SlotCount];
    private readonly IntPtr[] _transferDoneEvents = new IntPtr[SlotCount];
    private readonly IntPtr[] _computeDoneEvents = new IntPtr[SlotCount];
    private readonly bool[] _slotHasPendingCompute = new bool[SlotCount];
    private readonly bool[] _slotHasPendingTransfer = new bool[SlotCount];

    private readonly List<IntPtr> _residentDeviceSlots = new();
    private readonly List<nuint> _residentSlotSizes = new();
    private readonly List<(IntPtr BasePtr, ulong ByteLength)> _registeredHostRanges = new();
    private ulong _residentVramBytes;
    private bool _streamSlotsAllocated;
    private bool _pinnedHostAllocated;

    private IntPtr _transferStream;
    private IntPtr _computeStream;
    private long _blocksStreamed;
    private long _blocksServedFromVram;
    private bool _disposed;

    // Optional native driver exports for page-locked zero-copy DMA from OS mmap cache.
    private static readonly object s_hostRegLock = new();
    private static bool s_cudaHostRegResolved;
    private static delegate* unmanaged<IntPtr, nuint, uint, int> s_cuMemHostRegister;
    private static delegate* unmanaged<IntPtr, int> s_cuMemHostUnregister;
    private static bool s_hipHostRegResolved;
    private static delegate* unmanaged<IntPtr, nuint, uint, int> s_hipHostRegister;
    private static delegate* unmanaged<IntPtr, int> s_hipHostUnregister;

    public MediaGpuRuntime Runtime => _runtime;
    public nuint SlotCapacityBytes => _slotCapacityBytes;
    public int ResidentBlockCount => _residentDeviceSlots.Count;
    public ulong ResidentWeightVramBytes => _residentVramBytes;
    public ulong StreamRingVramBytes => _streamSlotsAllocated ? (ulong)_slotCapacityBytes * SlotCount : 0UL;
    public ulong PeakResidentVramBytes => _residentVramBytes + StreamRingVramBytes;
    public bool AreStreamSlotsAllocated => _streamSlotsAllocated;
    public int RegisteredHostRangeCount => _registeredHostRanges.Count;
    public IntPtr ComputeStream => _computeStream;
    public IntPtr TransferStream => _transferStream;
    public long BlocksStreamed => _blocksStreamed;
    public long BlocksServedFromVram => _blocksServedFromVram;
    public IntPtr GetDeviceSlotPointer(int slot) => _deviceSlots[slot & 1];
    public IntPtr GetResidentSlotPointer(int blockIndex) =>
        (uint)blockIndex < (uint)_residentDeviceSlots.Count ? _residentDeviceSlots[blockIndex] : IntPtr.Zero;
    public bool IsBlockResident(int blockIndex) =>
        (uint)blockIndex < (uint)_residentDeviceSlots.Count && _residentDeviceSlots[blockIndex] != IntPtr.Zero;

    public AsyncBlockStreamer(
        MediaGpuRuntime runtime,
        nuint slotCapacityBytes,
        bool usePinnedStaging = false,
        bool allocateStreamSlots = true)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (slotCapacityBytes == 0)
            throw new ArgumentOutOfRangeException(nameof(slotCapacityBytes), "Slot capacity must be > 0.");

        _runtime = runtime;
        _driver = runtime.Driver;
        _slotCapacityBytes = slotCapacityBytes;
        _usePinnedStaging = usePinnedStaging;

        _driver.MakeCurrent();
        try
        {
            _driver.Check(_driver.StreamCreate(out _transferStream, 0), "StreamCreate(transfer)");
            _driver.Check(_driver.StreamCreate(out _computeStream, 0), "StreamCreate(compute)");

            for (int i = 0; i < SlotCount; i++)
            {
                _driver.Check(_driver.EventCreate(out _transferDoneEvents[i], 0), $"EventCreate(xfer:{i})");
                _driver.Check(_driver.EventCreate(out _computeDoneEvents[i], 0), $"EventCreate(comp:{i})");
            }

            if (allocateStreamSlots)
                EnsureStreamSlots();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Computes the maximum number of equal-sized blocks that safely fit in <paramref name="safeAvailableBytes"/>.
    /// When <paramref name="allowZeroRingWhenFull"/> is true and all <paramref name="totalBlocks"/> fit without
    /// a 2-slot ping-pong ring, returns <paramref name="totalBlocks"/>; otherwise reserves 2 slots for streaming.
    /// </summary>
    public static int ComputeMaxResidentBlockCount(
        int totalBlocks,
        nuint blockByteSize,
        ulong safeAvailableBytes,
        bool allowZeroRingWhenFull = true)
    {
        if (totalBlocks <= 0 || blockByteSize == 0 || safeAvailableBytes == 0)
            return 0;

        ulong blockBytes = blockByteSize;
        if (allowZeroRingWhenFull && (ulong)totalBlocks <= safeAvailableBytes / blockBytes)
            return totalBlocks;

        ulong ringBytes = checked(blockBytes * SlotCount);
        if (safeAvailableBytes <= ringBytes)
            return 0;

        ulong usableForResident = safeAvailableBytes - ringBytes;
        int maxFit = (int)Math.Min((ulong)Math.Max(0, totalBlocks - 1), usableForResident / blockBytes);
        return Math.Max(0, maxFit);
    }

    /// <summary>
    /// Pins up to <paramref name="maxBlocksToPin"/> leading blocks (<c>0..pinned-1</c>) permanently in VRAM
    /// via one-time synchronous H2D uploads directly from <paramref name="getBlockSource"/> (zero CPU staging copy).
    /// Handles VRAM exhaustion gracefully by stopping at the last successfully allocated block.
    /// </summary>
    public int PinResidentBlocks(
        int maxBlocksToPin,
        Func<int, (IntPtr HostPtr, nuint ByteSize)> getBlockSource,
        int totalBlockCount = 0,
        bool releaseStreamSlotsIfAllResident = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(getBlockSource);
        if (maxBlocksToPin <= 0)
        {
            if (totalBlockCount > 0 && _residentDeviceSlots.Count < totalBlockCount)
                EnsureStreamSlots();
            return _residentDeviceSlots.Count;
        }

        _driver.MakeCurrent();
        int target = totalBlockCount > 0 ? Math.Min(maxBlocksToPin, totalBlockCount) : maxBlocksToPin;

        // If all blocks will fit, release any pre-allocated ring slots BEFORE pinning so those bytes count toward residency.
        if (releaseStreamSlotsIfAllResident && totalBlockCount > 0 && target >= totalBlockCount && _streamSlotsAllocated)
        {
            FreeStreamSlots();
        }

        // Double-buffered temporary pinned host staging cuts cold mmap H2D pin time ~3-4x on Windows WDDM
        // (pageable cuMemcpyHtoD bounces through a tiny driver buffer instead of full PCIe 4.0 DMA).
        IntPtr pinStage0 = IntPtr.Zero, pinStage1 = IntPtr.Zero;
        IntPtr ev0 = IntPtr.Zero, ev1 = IntPtr.Zero;
        bool hasStage0 = false, hasStage1 = false;
        bool useAsyncPin = target - _residentDeviceSlots.Count >= 2 && _slotCapacityBytes > 0 && !_driver.IsMetal;
        if (useAsyncPin)
        {
            if (_driver.MemHostAlloc(out pinStage0, _slotCapacityBytes, 0) != 0) pinStage0 = IntPtr.Zero;
            if (pinStage0 != IntPtr.Zero && _driver.MemHostAlloc(out pinStage1, _slotCapacityBytes, 0) != 0) pinStage1 = IntPtr.Zero;
            if (pinStage0 != IntPtr.Zero && pinStage1 != IntPtr.Zero)
            {
                if (_driver.EventCreate(out ev0, 0) != 0) ev0 = IntPtr.Zero;
                if (_driver.EventCreate(out ev1, 0) != 0) ev1 = IntPtr.Zero;
            }
        }
        bool doubleBufferedPin = pinStage0 != IntPtr.Zero && pinStage1 != IntPtr.Zero && ev0 != IntPtr.Zero && ev1 != IntPtr.Zero;
        int pinIdx = 0;

        try
        {
            for (int b = _residentDeviceSlots.Count; b < target; b++)
            {
                var (hostPtr, byteSize) = getBlockSource(b);
                if (byteSize > _slotCapacityBytes)
                {
                    throw new ArgumentOutOfRangeException(
                        nameof(getBlockSource),
                        $"Block {b} size ({byteSize} bytes) exceeds streamer slot capacity ({_slotCapacityBytes} bytes).");
                }

                IntPtr devPtr = IntPtr.Zero;
                try
                {
                    nuint allocBytes = byteSize > 0 ? byteSize : 1;
                    devPtr = _driver.AllocateDevice(allocBytes);
                    if (byteSize > 0)
                    {
                        if (doubleBufferedPin)
                        {
                            int s = pinIdx & 1;
                            IntPtr stage = s == 0 ? pinStage0 : pinStage1;
                            IntPtr ev = s == 0 ? ev0 : ev1;
                            bool pending = s == 0 ? hasStage0 : hasStage1;
                            if (pending)
                                _driver.Check(_driver.EventSynchronize(ev), $"EventSynchronize(pinStage:{s})");
                            Buffer.MemoryCopy((void*)hostPtr, (void*)stage, _slotCapacityBytes, byteSize);
                            _driver.Check(_driver.MemcpyHtoDAsync(devPtr, stage, byteSize, _transferStream), $"MemcpyHtoDAsync(resident:{b})");
                            _driver.Check(_driver.EventRecord(ev, _transferStream), $"EventRecord(pinStage:{s})");
                            if (s == 0) hasStage0 = true; else hasStage1 = true;
                            pinIdx++;
                        }
                        else
                        {
                            _driver.Check(_driver.MemcpyHtoD(devPtr, hostPtr, byteSize), $"MemcpyHtoD(resident:{b})");
                        }
                    }

                    _residentDeviceSlots.Add(devPtr);
                    _residentSlotSizes.Add(allocBytes);
                    _residentVramBytes += allocBytes;
                    devPtr = IntPtr.Zero;
                }
                catch (Exception ex)
                {
                    if (devPtr != IntPtr.Zero)
                    {
                        try { _driver.FreeDevice(devPtr); } catch { /* ignore */ }
                    }
                    GlacierDiagnostics.LogWarning(
                        $"[AsyncBlockStreamer] Stopped pinning resident blocks at {b}/{target} ({ex.Message}); streaming remaining blocks.", ex);
                    break;
                }
            }
        }
        finally
        {
            if (hasStage0 || hasStage1)
            {
                try { _driver.StreamSynchronize(_transferStream); } catch { /* ignore */ }
            }
            if (ev0 != IntPtr.Zero) _driver.EventDestroy(ev0);
            if (ev1 != IntPtr.Zero) _driver.EventDestroy(ev1);
            if (pinStage0 != IntPtr.Zero) _driver.MemFreeHost(pinStage0);
            if (pinStage1 != IntPtr.Zero) _driver.MemFreeHost(pinStage1);
        }

        bool allResident = totalBlockCount > 0 && _residentDeviceSlots.Count >= totalBlockCount;
        if (allResident && releaseStreamSlotsIfAllResident && _streamSlotsAllocated)
        {
            FreeStreamSlots();
        }
        else if (!allResident && !_streamSlotsAllocated)
        {
            EnsureStreamSlotsWithEviction();
        }

        return _residentDeviceSlots.Count;
    }

    /// <summary>
    /// Releases all permanently pinned resident VRAM blocks while leaving the streamer usable via its 2-slot ring.
    /// </summary>
    public void ReleaseResidentBlocks()
    {
        if (_disposed || _residentDeviceSlots.Count == 0)
            return;

        _driver.MakeCurrent();
        if (_computeStream != IntPtr.Zero) _driver.StreamSynchronize(_computeStream);
        if (_transferStream != IntPtr.Zero) _driver.StreamSynchronize(_transferStream);

        for (int i = _residentDeviceSlots.Count - 1; i >= 0; i--)
        {
            IntPtr ptr = _residentDeviceSlots[i];
            if (ptr != IntPtr.Zero)
            {
                try { _driver.FreeDevice(ptr); } catch { /* ignore */ }
            }
        }
        _residentDeviceSlots.Clear();
        _residentSlotSizes.Clear();
        _residentVramBytes = 0;
    }

    /// <summary>
    /// Attempts to page-lock a read-only host address range (e.g. non-resident mmap slab tail) via
    /// <c>cuMemHostRegister_v2</c> / <c>hipHostRegister</c> so streamed <c>MemcpyHtoDAsync</c> transfers
    /// bypass CPU <c>Buffer.MemoryCopy</c> into staging slots. Returns <see langword="false"/> safely if
    /// disabled or unsupported by the driver/OS.
    /// </summary>
    public bool TryRegisterHostRange(IntPtr hostPtr, nuint byteLength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (hostPtr == IntPtr.Zero || byteLength == 0)
            return false;
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_NO_HOST_REGISTER"), "1", StringComparison.Ordinal))
            return false;

        if (IsHostPointerRegistered(hostPtr, byteLength))
            return true;

        ulong startAddr = (ulong)hostPtr;
        ulong endAddr = checked(startAddr + byteLength);
        ulong alignedStart = startAddr & ~(PageSize - 1UL);
        ulong alignedEnd = (endAddr + PageSize - 1UL) & ~(PageSize - 1UL);
        ulong alignedLen = alignedEnd - alignedStart;

        try
        {
            _driver.MakeCurrent();
            int res = -1;
            if (_driver.IsHip)
            {
                EnsureHipHostRegisterResolved();
                if (s_hipHostRegister == null) return false;
                res = s_hipHostRegister((IntPtr)alignedStart, (nuint)alignedLen, HipHostRegisterPortable | HipHostRegisterReadOnly);
                if (res != 0)
                    res = s_hipHostRegister((IntPtr)alignedStart, (nuint)alignedLen, HipHostRegisterPortable);
            }
            else if (!_driver.IsMetal)
            {
                EnsureCudaHostRegisterResolved();
                if (s_cuMemHostRegister == null) return false;
                res = s_cuMemHostRegister((IntPtr)alignedStart, (nuint)alignedLen, CuMemHostRegisterPortable | CuMemHostRegisterReadOnly);
                if (res != 0)
                    res = s_cuMemHostRegister((IntPtr)alignedStart, (nuint)alignedLen, CuMemHostRegisterPortable);
            }

            if (res == 0)
            {
                _registeredHostRanges.Add(((IntPtr)alignedStart, alignedLen));
                return true;
            }

            GlacierDiagnostics.LogInformation(
                $"[AsyncBlockStreamer] Host register skipped (code={res}, {alignedLen / 1048576.0:F1} MiB); using pinned staging fallback.");
            return false;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogInformation($"[AsyncBlockStreamer] Host register unavailable ({ex.Message}); using pinned staging fallback.");
            return false;
        }
    }

    public bool IsHostPointerRegistered(IntPtr hostPtr, nuint byteLength)
    {
        if (_registeredHostRanges.Count == 0 || hostPtr == IntPtr.Zero)
            return false;
        ulong start = (ulong)hostPtr;
        ulong end = start + byteLength;
        for (int i = 0; i < _registeredHostRanges.Count; i++)
        {
            var r = _registeredHostRanges[i];
            ulong rs = (ulong)r.BasePtr;
            ulong re = rs + r.ByteLength;
            if (start >= rs && end <= re)
                return true;
        }
        return false;
    }

    /// <summary>
    /// Executes <paramref name="blockCount"/> sequential blocks: permanently resident blocks <c>0..R-1</c>
    /// run directly from VRAM with zero PCIe traffic while blocks <c>R</c> and <c>R+1</c> are prefetched
    /// concurrently into the 2-slot ring; remaining blocks <c>R..blockCount-1</c> stream through the ring
    /// with full DMA/compute overlap.
    /// </summary>
    public void StreamBlocks(
        int blockCount,
        Func<int, (IntPtr HostPtr, nuint ByteSize)> getBlockSource,
        Action<int, IntPtr, IntPtr> executeBlockOnComputeStream)
        => StreamBlockRange(0, blockCount, getBlockSource, executeBlockOnComputeStream);

    /// <summary>
    /// Executes blocks <c>[startBlock, endBlockExclusive)</c> using permanently resident VRAM slabs
    /// for indices <c>&lt; ResidentBlockCount</c> and the 2-slot ping-pong ring for any remaining tail.
    /// Supports Dual-Stream First-Block Cache (FBCache) running block <c>0</c> first and conditionally
    /// skipping or executing <c>[1, N)</c>.
    /// </summary>
    public void StreamBlockRange(
        int startBlock,
        int endBlockExclusive,
        Func<int, (IntPtr HostPtr, nuint ByteSize)> getBlockSource,
        Action<int, IntPtr, IntPtr> executeBlockOnComputeStream)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(getBlockSource);
        ArgumentNullException.ThrowIfNull(executeBlockOnComputeStream);
        if (startBlock < 0)
            throw new ArgumentOutOfRangeException(nameof(startBlock));
        if (endBlockExclusive <= startBlock) return;

        _driver.MakeCurrent();
        int residentEnd = Math.Min(_residentDeviceSlots.Count, endBlockExclusive);
        int residentStart = Math.Min(startBlock, residentEnd);
        int residentCount = residentEnd - residentStart;

        int tailStart = Math.Max(startBlock, residentEnd);
        int tailCount = endBlockExclusive - tailStart;

        // Fast path: entire requested range is resident in VRAM — zero H2D DMA, zero CPU copy, zero events.
        if (tailCount <= 0)
        {
            for (int b = residentStart; b < residentEnd; b++)
            {
                executeBlockOnComputeStream(b, _residentDeviceSlots[b], _computeStream);
                _blocksServedFromVram++;
            }
            _driver.Check(_driver.StreamSynchronize(_computeStream), "StreamSynchronize(compute)");
            return;
        }

        // Remaining tail requires the 2-slot ping-pong ring.
        if (!_streamSlotsAllocated)
        {
            EnsureStreamSlotsWithEviction();
            // Eviction may shed trailing resident blocks; recompute so tailStart and indexing stay consistent.
            residentEnd = Math.Min(_residentDeviceSlots.Count, endBlockExclusive);
            residentStart = Math.Min(startBlock, residentEnd);
            residentCount = residentEnd - residentStart;
            tailStart = Math.Max(startBlock, residentEnd);
            tailCount = endBlockExclusive - tailStart;
        }

        _slotHasPendingCompute[0] = false;
        _slotHasPendingCompute[1] = false;
        _slotHasPendingTransfer[0] = false;
        _slotHasPendingTransfer[1] = false;

        // Pre-enqueue the first 1-2 streamed tail blocks into ring slots before resident compute begins
        // so resident execution completely hides PCIe transfer latency of tailStart (and tailStart+1).
        int preEnqueued = 0;
        EnqueueBlockUpload(slot: 0, blockIndex: tailStart, getBlockSource);
        preEnqueued = 1;
        if (residentCount > 0 && tailCount > 1)
        {
            EnqueueBlockUpload(slot: 1, blockIndex: tailStart + 1, getBlockSource);
            preEnqueued = 2;
        }

        // Execute permanently resident blocks in the range with zero PCIe wait.
        for (int b = residentStart; b < residentEnd; b++)
        {
            executeBlockOnComputeStream(b, _residentDeviceSlots[b], _computeStream);
            _blocksServedFromVram++;
        }

        // Stream remaining tail blocks through the 2-slot ping-pong ring.
        for (int ringIdx = 0; ringIdx < tailCount; ringIdx++)
        {
            int b = tailStart + ringIdx;
            int curSlot = ringIdx & 1;
            int nextSlot = (ringIdx + 1) & 1;

            _driver.Check(
                _driver.StreamWaitEvent(_computeStream, _transferDoneEvents[curSlot], 0),
                "StreamWaitEvent(compute<-xfer)");

            int nextRingIdx = ringIdx + 1;
            if (nextRingIdx >= preEnqueued && nextRingIdx < tailCount)
            {
                if (_slotHasPendingCompute[nextSlot])
                {
                    _driver.Check(
                        _driver.StreamWaitEvent(_transferStream, _computeDoneEvents[nextSlot], 0),
                        "StreamWaitEvent(xfer<-compute)");
                }
                EnqueueBlockUpload(slot: nextSlot, blockIndex: tailStart + nextRingIdx, getBlockSource);
                preEnqueued = nextRingIdx + 1;
            }

            executeBlockOnComputeStream(b, _deviceSlots[curSlot], _computeStream);

            _driver.Check(
                _driver.EventRecord(_computeDoneEvents[curSlot], _computeStream),
                "EventRecord(computeDone)");
            _slotHasPendingCompute[curSlot] = true;
            _blocksStreamed++;
        }

        _driver.Check(_driver.StreamSynchronize(_computeStream), "StreamSynchronize(compute)");
        _driver.Check(_driver.StreamSynchronize(_transferStream), "StreamSynchronize(transfer)");
    }

    /// <summary>
    /// Managed convenience overload that executes blocks <c>[startBlock, endBlockExclusive)</c>
    /// from a list of host byte arrays.
    /// </summary>
    public void StreamBlockRange(
        int startBlock,
        int endBlockExclusive,
        IReadOnlyList<byte[]> hostBlocks,
        Action<int, IntPtr, IntPtr> executeBlockOnComputeStream)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(hostBlocks);
        if (startBlock < 0)
            throw new ArgumentOutOfRangeException(nameof(startBlock));
        if (endBlockExclusive > hostBlocks.Count)
            endBlockExclusive = hostBlocks.Count;
        if (endBlockExclusive <= startBlock) return;

        // If every block in the range is already resident in VRAM, avoid pinning managed byte[] arrays altogether.
        if (_residentDeviceSlots.Count >= endBlockExclusive)
        {
            StreamBlockRange(startBlock, endBlockExclusive, static _ => (IntPtr.Zero, 0), executeBlockOnComputeStream);
            return;
        }

        GCHandle[] handles = new GCHandle[endBlockExclusive - startBlock];
        try
        {
            for (int i = startBlock; i < endBlockExclusive; i++)
                handles[i - startBlock] = GCHandle.Alloc(hostBlocks[i], GCHandleType.Pinned);

            StreamBlockRange(
                startBlock,
                endBlockExclusive,
                b => (handles[b - startBlock].AddrOfPinnedObject(), (nuint)hostBlocks[b].Length),
                executeBlockOnComputeStream);
        }
        finally
        {
            for (int i = 0; i < handles.Length; i++)
            {
                if (handles[i].IsAllocated) handles[i].Free();
            }
        }
    }

    /// <summary>
    /// Managed convenience overload that pins a list of host block byte arrays and executes them via
    /// resident VRAM slabs and/or the 2-slot VRAM ring.
    /// </summary>
    public void StreamBlocks(
        IReadOnlyList<byte[]> hostBlocks,
        Action<int, IntPtr, IntPtr> executeBlockOnComputeStream)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(hostBlocks);
        if (hostBlocks.Count == 0) return;

        // If every block is already resident in VRAM, avoid pinning managed byte[] arrays altogether.
        if (_residentDeviceSlots.Count >= hostBlocks.Count)
        {
            StreamBlocks(hostBlocks.Count, static _ => (IntPtr.Zero, 0), executeBlockOnComputeStream);
            return;
        }

        GCHandle[] handles = new GCHandle[hostBlocks.Count];
        try
        {
            for (int i = 0; i < hostBlocks.Count; i++)
                handles[i] = GCHandle.Alloc(hostBlocks[i], GCHandleType.Pinned);

            StreamBlocks(
                hostBlocks.Count,
                b => (handles[b].AddrOfPinnedObject(), (nuint)hostBlocks[b].Length),
                executeBlockOnComputeStream);
        }
        finally
        {
            for (int i = 0; i < handles.Length; i++)
            {
                if (handles[i].IsAllocated) handles[i].Free();
            }
        }
    }

    private void EnsureStreamSlots()
    {
        if (_streamSlotsAllocated) return;
        _driver.MakeCurrent();
        try
        {
            for (int i = 0; i < SlotCount; i++)
            {
                if (_deviceSlots[i] == IntPtr.Zero)
                    _deviceSlots[i] = _driver.AllocateDevice(_slotCapacityBytes);

                if (_usePinnedStaging && _pinnedHostSlots[i] == IntPtr.Zero)
                {
                    if (_driver.MemHostAlloc(out IntPtr pinned, _slotCapacityBytes, 0) == 0)
                    {
                        _pinnedHostSlots[i] = pinned;
                        _pinnedHostAllocated = true;
                    }
                }
            }
            _streamSlotsAllocated = true;
        }
        catch
        {
            FreeStreamSlots();
            throw;
        }
    }

    private void EnsureStreamSlotsWithEviction()
    {
        while (!_streamSlotsAllocated)
        {
            try
            {
                EnsureStreamSlots();
                return;
            }
            catch
            {
                if (_residentDeviceSlots.Count == 0)
                    throw;
                int last = _residentDeviceSlots.Count - 1;
                IntPtr ptr = _residentDeviceSlots[last];
                nuint sz = _residentSlotSizes[last];
                _residentDeviceSlots.RemoveAt(last);
                _residentSlotSizes.RemoveAt(last);
                _residentVramBytes -= sz;
                if (ptr != IntPtr.Zero)
                {
                    try { _driver.FreeDevice(ptr); } catch { /* ignore */ }
                }
            }
        }
    }

    private void FreeStreamSlots()
    {
        for (int i = 0; i < SlotCount; i++)
        {
            if (_deviceSlots[i] != IntPtr.Zero)
            {
                try { _driver.FreeDevice(_deviceSlots[i]); } catch { /* ignore */ }
                _deviceSlots[i] = IntPtr.Zero;
            }
            if (_pinnedHostSlots[i] != IntPtr.Zero)
            {
                try { _driver.MemFreeHost(_pinnedHostSlots[i]); } catch { /* ignore */ }
                _pinnedHostSlots[i] = IntPtr.Zero;
            }
        }
        _streamSlotsAllocated = false;
        _pinnedHostAllocated = false;
    }

    private void EnqueueBlockUpload(int slot, int blockIndex, Func<int, (IntPtr HostPtr, nuint ByteSize)> getBlockSource)
    {
        var (hostPtr, byteSize) = getBlockSource(blockIndex);
        if (byteSize > _slotCapacityBytes)
            throw new ArgumentOutOfRangeException(
                nameof(blockIndex),
                $"Block {blockIndex} size ({byteSize} bytes) exceeds streamer slot capacity ({_slotCapacityBytes} bytes).");

        if (byteSize > 0)
        {
            IntPtr src = hostPtr;
            // Skip CPU Buffer.MemoryCopy when the source range is already page-locked for direct DMA.
            if (!IsHostPointerRegistered(hostPtr, byteSize) && _pinnedHostAllocated && _pinnedHostSlots[slot] != IntPtr.Zero)
            {
                if (_slotHasPendingTransfer[slot])
                    _driver.Check(_driver.EventSynchronize(_transferDoneEvents[slot]), "EventSynchronize(pinnedStagingXfer)");

                Buffer.MemoryCopy((void*)hostPtr, (void*)_pinnedHostSlots[slot], _slotCapacityBytes, byteSize);
                src = _pinnedHostSlots[slot];
            }

            _driver.Check(
                _driver.MemcpyHtoDAsync(_deviceSlots[slot], src, byteSize, _transferStream),
                "MemcpyHtoDAsync(block)");
        }

        _driver.Check(
            _driver.EventRecord(_transferDoneEvents[slot], _transferStream),
            "EventRecord(transferDone)");
        _slotHasPendingTransfer[slot] = true;
    }

    private static void EnsureCudaHostRegisterResolved()
    {
        lock (s_hostRegLock)
        {
            if (s_cudaHostRegResolved) return;
            s_cudaHostRegResolved = true;
            IntPtr lib = IntPtr.Zero;
            bool loaded = OperatingSystem.IsWindows()
                ? NativeLibrary.TryLoad("nvcuda.dll", out lib)
                : OperatingSystem.IsLinux() && (NativeLibrary.TryLoad("libcuda.so.1", out lib) || NativeLibrary.TryLoad("libcuda.so", out lib));
            if (!loaded || lib == IntPtr.Zero) return;

            if (NativeLibrary.TryGetExport(lib, "cuMemHostRegister_v2", out IntPtr reg) &&
                NativeLibrary.TryGetExport(lib, "cuMemHostUnregister", out IntPtr unreg))
            {
                s_cuMemHostRegister = (delegate* unmanaged<IntPtr, nuint, uint, int>)reg;
                s_cuMemHostUnregister = (delegate* unmanaged<IntPtr, int>)unreg;
            }
        }
    }

    private static void EnsureHipHostRegisterResolved()
    {
        lock (s_hostRegLock)
        {
            if (s_hipHostRegResolved) return;
            s_hipHostRegResolved = true;
            IntPtr lib = IntPtr.Zero;
            bool loaded = false;
            if (OperatingSystem.IsWindows())
            {
                loaded = NativeLibrary.TryLoad("amdhip64_7.dll", typeof(AsyncBlockStreamer).Assembly, DllImportSearchPath.System32, out lib)
                    || NativeLibrary.TryLoad("amdhip64_6.dll", typeof(AsyncBlockStreamer).Assembly, DllImportSearchPath.System32, out lib)
                    || NativeLibrary.TryLoad("amdhip64.dll", typeof(AsyncBlockStreamer).Assembly, DllImportSearchPath.System32, out lib);
            }
            else if (OperatingSystem.IsLinux())
            {
                loaded = NativeLibrary.TryLoad("libamdhip64.so", out lib)
                    || NativeLibrary.TryLoad("libamdhip64.so.7", out lib)
                    || NativeLibrary.TryLoad("libamdhip64.so.6", out lib);
            }
            if (!loaded || lib == IntPtr.Zero) return;

            if (NativeLibrary.TryGetExport(lib, "hipHostRegister", out IntPtr reg) &&
                NativeLibrary.TryGetExport(lib, "hipHostUnregister", out IntPtr unreg))
            {
                s_hipHostRegister = (delegate* unmanaged<IntPtr, nuint, uint, int>)reg;
                s_hipHostUnregister = (delegate* unmanaged<IntPtr, int>)unreg;
            }
        }
    }

    private void UnregisterHostRanges()
    {
        if (_registeredHostRanges.Count == 0) return;
        for (int i = _registeredHostRanges.Count - 1; i >= 0; i--)
        {
            IntPtr basePtr = _registeredHostRanges[i].BasePtr;
            try
            {
                if (_driver.IsHip && s_hipHostUnregister != null)
                    s_hipHostUnregister(basePtr);
                else if (!_driver.IsHip && !_driver.IsMetal && s_cuMemHostUnregister != null)
                    s_cuMemHostUnregister(basePtr);
            }
            catch
            {
                // Ignore unregister errors during teardown.
            }
        }
        _registeredHostRanges.Clear();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        try
        {
            _driver.MakeCurrent();
            if (_computeStream != IntPtr.Zero)
            {
                _driver.StreamSynchronize(_computeStream);
                _driver.StreamDestroy(_computeStream);
                _computeStream = IntPtr.Zero;
            }
            if (_transferStream != IntPtr.Zero)
            {
                _driver.StreamSynchronize(_transferStream);
                _driver.StreamDestroy(_transferStream);
                _transferStream = IntPtr.Zero;
            }
            for (int i = 0; i < SlotCount; i++)
            {
                if (_transferDoneEvents[i] != IntPtr.Zero)
                {
                    _driver.EventDestroy(_transferDoneEvents[i]);
                    _transferDoneEvents[i] = IntPtr.Zero;
                }
                if (_computeDoneEvents[i] != IntPtr.Zero)
                {
                    _driver.EventDestroy(_computeDoneEvents[i]);
                    _computeDoneEvents[i] = IntPtr.Zero;
                }
            }
            for (int i = _residentDeviceSlots.Count - 1; i >= 0; i--)
            {
                if (_residentDeviceSlots[i] != IntPtr.Zero)
                    _driver.FreeDevice(_residentDeviceSlots[i]);
            }
            _residentDeviceSlots.Clear();
            _residentSlotSizes.Clear();
            _residentVramBytes = 0;

            FreeStreamSlots();
            UnregisterHostRanges();
        }
        catch
        {
            // Ignore teardown errors during disposal.
        }
        GC.SuppressFinalize(this);
    }
}
