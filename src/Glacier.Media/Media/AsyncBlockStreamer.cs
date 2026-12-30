namespace Glacier.Media;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Glacier.Inference.Gpu;

/// <summary>
/// Two-slot ping-pong GPU VRAM block streamer using dedicated async H2D transfer and compute streams
/// on <see cref="MediaGpuRuntime"/> (NVIDIA CUDA + AMD ROCm/HIP).
/// Prefetches transformer block <c>b + 1</c> via <c>MemcpyHtoDAsync</c> while block <c>b</c> executes
/// on the compute stream, bounding resident DiT weight VRAM to <c>2 * slotCapacityBytes</c> (&lt; 2.5 GB).
/// </summary>
public sealed unsafe class AsyncBlockStreamer : IDisposable
{
    private const int SlotCount = 2;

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

    private IntPtr _transferStream;
    private IntPtr _computeStream;
    private long _blocksStreamed;
    private bool _disposed;

    public MediaGpuRuntime Runtime => _runtime;
    public nuint SlotCapacityBytes => _slotCapacityBytes;
    public ulong PeakResidentVramBytes => (ulong)_slotCapacityBytes * SlotCount;
    public IntPtr ComputeStream => _computeStream;
    public IntPtr TransferStream => _transferStream;
    public long BlocksStreamed => _blocksStreamed;
    public IntPtr GetDeviceSlotPointer(int slot) => _deviceSlots[slot & 1];

    public AsyncBlockStreamer(MediaGpuRuntime runtime, nuint slotCapacityBytes, bool usePinnedStaging = false)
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
                _deviceSlots[i] = _driver.AllocateDevice(_slotCapacityBytes);
                _driver.Check(_driver.EventCreate(out _transferDoneEvents[i], 0), $"EventCreate(xfer:{i})");
                _driver.Check(_driver.EventCreate(out _computeDoneEvents[i], 0), $"EventCreate(comp:{i})");

                if (_usePinnedStaging)
                {
                    if (_driver.MemHostAlloc(out IntPtr pinned, _slotCapacityBytes, 0) == 0)
                    {
                        _pinnedHostSlots[i] = pinned;
                    }
                }
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Streams <paramref name="blockCount"/> host weight blocks through the 2-slot VRAM ring buffer,
    /// overlapping block <c>b + 1</c> H2D DMA transfer with block <c>b</c> GPU compute execution.
    /// </summary>
    /// <param name="blockCount">Total number of sequential blocks to stream.</param>
    /// <param name="getBlockSource">Returns <c>(HostPtr, ByteSize)</c> for block index <c>b</c>.</param>
    /// <param name="executeBlockOnComputeStream">
    /// Callback invoked with <c>(blockIndex, deviceSlotPtr, computeStream)</c> once block <c>b</c> is resident in VRAM.
    /// </param>
    public void StreamBlocks(
        int blockCount,
        Func<int, (IntPtr HostPtr, nuint ByteSize)> getBlockSource,
        Action<int, IntPtr, IntPtr> executeBlockOnComputeStream)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(getBlockSource);
        ArgumentNullException.ThrowIfNull(executeBlockOnComputeStream);
        if (blockCount <= 0) return;

        _driver.MakeCurrent();
        _slotHasPendingCompute[0] = false;
        _slotHasPendingCompute[1] = false;
        _slotHasPendingTransfer[0] = false;
        _slotHasPendingTransfer[1] = false;

        // Prefetch block 0 into slot 0
        EnqueueBlockUpload(slot: 0, blockIndex: 0, getBlockSource);

        for (int b = 0; b < blockCount; b++)
        {
            int curSlot = b & 1;
            int nextSlot = (b + 1) & 1;

            // Ensure compute stream waits until current slot's H2D DMA has finished
            _driver.Check(
                _driver.StreamWaitEvent(_computeStream, _transferDoneEvents[curSlot], 0),
                "StreamWaitEvent(compute<-xfer)");

            // Overlap: prefetch block b+1 into the alternate slot while block b executes
            if (b + 1 < blockCount)
            {
                if (_slotHasPendingCompute[nextSlot])
                {
                    // Prevent transfer stream from overwriting nextSlot before prior compute finishes reading it
                    _driver.Check(
                        _driver.StreamWaitEvent(_transferStream, _computeDoneEvents[nextSlot], 0),
                        "StreamWaitEvent(xfer<-compute)");
                }
                EnqueueBlockUpload(slot: nextSlot, blockIndex: b + 1, getBlockSource);
            }

            // Execute compute kernels for block b on _computeStream
            executeBlockOnComputeStream(b, _deviceSlots[curSlot], _computeStream);

            // Signal compute completion for curSlot so future transfer to curSlot waits safely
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
    /// Managed convenience overload that pins a list of host block byte arrays and streams them through the 2-slot VRAM ring.
    /// </summary>
    public void StreamBlocks(
        IReadOnlyList<byte[]> hostBlocks,
        Action<int, IntPtr, IntPtr> executeBlockOnComputeStream)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(hostBlocks);
        if (hostBlocks.Count == 0) return;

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
            if (_pinnedHostSlots[slot] != IntPtr.Zero)
            {
                // Triple-overlap: only wait for DMA to finish reading this pinned host slot
                // (never stall CPU on GPU compute completion of the device slot; GPU-side
                // StreamWaitEvent(_transferStream, _computeDoneEvents[nextSlot]) protects VRAM).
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
                if (_deviceSlots[i] != IntPtr.Zero)
                {
                    _driver.FreeDevice(_deviceSlots[i]);
                    _deviceSlots[i] = IntPtr.Zero;
                }
                if (_pinnedHostSlots[i] != IntPtr.Zero)
                {
                    _driver.MemFreeHost(_pinnedHostSlots[i]);
                    _pinnedHostSlots[i] = IntPtr.Zero;
                }
            }
        }
        catch
        {
            // Ignore teardown errors during disposal.
        }
        GC.SuppressFinalize(this);
    }
}
