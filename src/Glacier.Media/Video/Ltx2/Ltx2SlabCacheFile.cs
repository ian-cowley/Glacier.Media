namespace Glacier.Media.Video.Ltx2;

using System;
using System.Buffers.Binary;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Text.Json;
using System.Text.Json.Serialization;

/// <summary>
/// Non-block FP32 parameters serialized inside a zero-copy <c>.ltx2q4</c>/<c>.ltx2q8</c>/<c>.ltx2bf16</c> slab cache file.
/// </summary>
public sealed class Ltx2SlabCacheHeader
{
    [JsonPropertyName("numLayers")] public int NumLayers { get; set; }
    [JsonPropertyName("videoDim")] public int VideoDim { get; set; }
    [JsonPropertyName("audioDim")] public int AudioDim { get; set; }
    [JsonPropertyName("captionChannels")] public int CaptionChannels { get; set; }
    [JsonPropertyName("inChannels")] public int InChannels { get; set; }
    [JsonPropertyName("outChannels")] public int OutChannels { get; set; }
    [JsonPropertyName("audioInChannels")] public int AudioInChannels { get; set; }
    [JsonPropertyName("audioOutChannels")] public int AudioOutChannels { get; set; }
    [JsonPropertyName("blockSlabBytes")] public int BlockSlabBytes { get; set; }
    [JsonPropertyName("precision")] public int Precision { get; set; }
    [JsonPropertyName("loraFusedCount")] public int LoraFusedCount { get; set; }
    [JsonPropertyName("nonBlockBlobOffset")] public long NonBlockBlobOffset { get; set; }
    [JsonPropertyName("nonBlockBlobBytes")] public long NonBlockBlobBytes { get; set; }
    [JsonPropertyName("slabsBaseOffset")] public long SlabsBaseOffset { get; set; }
}

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(Ltx2SlabCacheHeader))]
internal sealed partial class Ltx2SlabCacheJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Zero-copy <see cref="MemoryMappedFile"/> container (<c>GLTX2SLB</c>) storing pre-packed,
/// optionally LoRA-fused <c>BF16</c>/<c>Q8_0</c>/<c>Q4_0</c> LTX-2 block slabs on disk.
/// Opens the full 48-block 19B DiT (<c>9.74 GB</c> Q4_0) in milliseconds with zero managed heap copies
/// and hands raw 256-byte-aligned mmap pointers directly to <see cref="AsyncBlockStreamer"/>.
/// </summary>
public sealed unsafe class Ltx2SlabCacheFile : IDisposable
{
    public const ulong Magic = 0x424C533258544C47UL; // "GLTX2SLB" little-endian
    public const uint FormatVersion = 1u;
    private const int Alignment = 256;

    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private byte* _basePtr;
    private bool _disposed;

    public string FilePath { get; }
    public Ltx2SlabCacheHeader Header { get; }
    public Ltx2WeightPrecision Precision => (Ltx2WeightPrecision)Header.Precision;
    public int NumLayers => Header.NumLayers;
    public int BlockSlabBytes => Header.BlockSlabBytes;

    private Ltx2SlabCacheFile(
        string filePath,
        Ltx2SlabCacheHeader header,
        MemoryMappedFile mmf,
        MemoryMappedViewAccessor accessor,
        byte* basePtr)
    {
        FilePath = filePath;
        Header = header;
        _mmf = mmf;
        _accessor = accessor;
        _basePtr = basePtr;
    }

    public static void Save(string cachePath, Ltx2DiT model)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(cachePath);
        ArgumentNullException.ThrowIfNull(model);

        string fullPath = Path.GetFullPath(cachePath);
        string? dir = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        byte[] nonBlockBytes = model.SerializeNonBlockParameters();
        const int fixedPrefix = 8 + 4 + 4; // magic + version + headerJsonLen

        var hdr = new Ltx2SlabCacheHeader
        {
            NumLayers = model.Config.NumLayers,
            VideoDim = model.Config.VideoDim,
            AudioDim = model.Config.AudioDim,
            CaptionChannels = model.Config.CaptionChannels,
            InChannels = model.Config.InChannels,
            OutChannels = model.Config.OutChannels,
            AudioInChannels = model.Config.AudioInChannels,
            AudioOutChannels = model.Config.AudioOutChannels,
            BlockSlabBytes = model.BlockSlabBytes,
            Precision = (int)model.WeightPrecision,
            LoraFusedCount = model.DistilledLoraTensorsFused,
            NonBlockBlobBytes = nonBlockBytes.LongLength
        };

        // Compute aligned offsets (two-pass so JSON length stabilizes cleanly)
        hdr.NonBlockBlobOffset = Align256(fixedPrefix + 1024);
        hdr.SlabsBaseOffset = Align256(hdr.NonBlockBlobOffset + hdr.NonBlockBlobBytes);
        byte[] jsonBytes = JsonSerializer.SerializeToUtf8Bytes(hdr, Ltx2SlabCacheJsonContext.Default.Ltx2SlabCacheHeader);
        if (fixedPrefix + jsonBytes.Length > hdr.NonBlockBlobOffset)
        {
            hdr.NonBlockBlobOffset = Align256(fixedPrefix + jsonBytes.Length + 64);
            hdr.SlabsBaseOffset = Align256(hdr.NonBlockBlobOffset + hdr.NonBlockBlobBytes);
            jsonBytes = JsonSerializer.SerializeToUtf8Bytes(hdr, Ltx2SlabCacheJsonContext.Default.Ltx2SlabCacheHeader);
        }

        string tmpPath = fullPath + ".tmp";
        try
        {
            using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 1 << 20))
            {
                Span<byte> prefix = stackalloc byte[fixedPrefix];
                BinaryPrimitives.WriteUInt64LittleEndian(prefix[..8], Magic);
                BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(8, 4), FormatVersion);
                BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(12, 4), (uint)jsonBytes.Length);
                fs.Write(prefix);
                fs.Write(jsonBytes);

                long pad1 = hdr.NonBlockBlobOffset - fs.Position;
                if (pad1 > 0) fs.Seek(pad1, SeekOrigin.Current);
                fs.Write(nonBlockBytes);

                long pad2 = hdr.SlabsBaseOffset - fs.Position;
                if (pad2 > 0) fs.Seek(pad2, SeekOrigin.Current);
                for (int b = 0; b < model.Config.NumLayers; b++)
                {
                    fs.Write(model.GetPackedBlockSpan(b));
                }
            }

            File.Move(tmpPath, fullPath, overwrite: true);
        }
        catch
        {
            if (File.Exists(tmpPath))
                File.Delete(tmpPath);
            throw;
        }
    }

    public static Ltx2SlabCacheFile? TryOpen(
        string cachePath,
        Ltx2TransformerConfig expectedConfig,
        Ltx2WeightPrecision expectedPrecision)
    {
        if (string.IsNullOrWhiteSpace(cachePath) || !File.Exists(cachePath))
            return null;

        var fi = new FileInfo(cachePath);
        if (fi.Length < 64)
            return null;

        MemoryMappedFile? mmf = null;
        MemoryMappedViewAccessor? accessor = null;
        byte* ptr = null;
        try
        {
            var fs = new FileStream(cachePath, FileMode.Open, FileAccess.Read, FileShare.Read);
            mmf = MemoryMappedFile.CreateFromFile(fs, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
            accessor = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);

            ulong magic = BinaryPrimitives.ReadUInt64LittleEndian(new ReadOnlySpan<byte>(ptr, 8));
            uint ver = BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(ptr + 8, 4));
            uint jsonLen = BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(ptr + 12, 4));
            if (magic != Magic || ver != FormatVersion || jsonLen == 0 || 16L + jsonLen > fi.Length)
                throw new InvalidDataException("Invalid GLTX2SLB header.");

            var hdr = JsonSerializer.Deserialize(new ReadOnlySpan<byte>(ptr + 16, (int)jsonLen), Ltx2SlabCacheJsonContext.Default.Ltx2SlabCacheHeader)
                ?? throw new InvalidDataException("Failed to deserialize GLTX2SLB header JSON.");

            long expectedTotal = checked(hdr.SlabsBaseOffset + (long)hdr.NumLayers * hdr.BlockSlabBytes);
            if (expectedTotal > fi.Length)
                throw new InvalidDataException("GLTX2SLB cache file is truncated.");

            var expectedLayout = new Ltx2BlockSlabLayout(expectedConfig, expectedPrecision);
            if (hdr.NumLayers != expectedConfig.NumLayers ||
                hdr.VideoDim != expectedConfig.VideoDim ||
                hdr.AudioDim != expectedConfig.AudioDim ||
                hdr.CaptionChannels != expectedConfig.CaptionChannels ||
                hdr.Precision != (int)expectedPrecision ||
                hdr.BlockSlabBytes != expectedLayout.TotalBytes)
            {
                throw new InvalidDataException("GLTX2SLB cache configuration mismatch.");
            }

            var opened = new Ltx2SlabCacheFile(Path.GetFullPath(cachePath), hdr, mmf, accessor, ptr);
            mmf = null;
            accessor = null;
            ptr = null;
            return opened;
        }
        catch
        {
            if (ptr != null && accessor != null)
            {
                try { accessor.SafeMemoryMappedViewHandle.ReleasePointer(); } catch { /* ignore */ }
            }
            accessor?.Dispose();
            mmf?.Dispose();
            return null;
        }
    }

    public ReadOnlySpan<byte> GetNonBlockBlob()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new ReadOnlySpan<byte>(_basePtr + Header.NonBlockBlobOffset, checked((int)Header.NonBlockBlobBytes));
    }

    public (IntPtr HostPtr, nuint ByteSize) GetBlockPointer(int blockIndex)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)blockIndex >= (uint)Header.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(blockIndex));
        byte* p = _basePtr + Header.SlabsBaseOffset + (long)blockIndex * Header.BlockSlabBytes;
        return ((IntPtr)p, (nuint)Header.BlockSlabBytes);
    }

    private static long Align256(long value) => (value + Alignment - 1) & ~(Alignment - 1L);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_basePtr != null)
        {
            try { _accessor.SafeMemoryMappedViewHandle.ReleasePointer(); } catch { /* ignore */ }
            _basePtr = null;
        }
        _accessor.Dispose();
        _mmf.Dispose();
    }
}
