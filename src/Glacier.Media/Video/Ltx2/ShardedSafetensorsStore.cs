namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text.Json;
using Glacier.Inference.Format;

/// <summary>
/// Zero-copy memory-mapped reader over single or multi-shard Hugging Face <c>.safetensors</c> checkpoints.
/// Maps gigabyte-scale models directly into virtual address space in milliseconds with strict
/// path-traversal validation on <c>*.safetensors.index.json</c> shard references.
/// </summary>
public sealed unsafe class ShardedSafetensorsStore : IDisposable
{
    private readonly List<SafetensorsFile> _shards;
    private readonly Dictionary<string, (SafetensorsFile Shard, SafetensorsTensorInfo Info)> _index;
    private bool _disposed;

    public string RootPath { get; }
    public int ShardCount => _shards.Count;
    public int TensorCount => _index.Count;
    public IEnumerable<string> TensorNames => _index.Keys;

    private ShardedSafetensorsStore(
        string rootPath,
        List<SafetensorsFile> shards,
        Dictionary<string, (SafetensorsFile Shard, SafetensorsTensorInfo Info)> index)
    {
        RootPath = rootPath;
        _shards = shards;
        _index = index;
    }

    /// <summary>
    /// Opens a single <c>.safetensors</c> file, an indexed shard directory (<c>*.safetensors.index.json</c>),
    /// or a flat directory of <c>*.safetensors</c> files.
    /// </summary>
    public static ShardedSafetensorsStore Open(string pathOrDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pathOrDirectory);
        string fullRoot = Path.GetFullPath(pathOrDirectory);

        if (File.Exists(fullRoot))
        {
            if (fullRoot.EndsWith(".index.json", StringComparison.OrdinalIgnoreCase))
            {
                string dir = Path.GetDirectoryName(fullRoot)
                    ?? throw new InvalidDataException($"Cannot resolve directory for index file '{fullRoot}'.");
                return OpenIndexedDirectory(dir, fullRoot);
            }

            var single = SafetensorsFile.Open(fullRoot);
            var map = new Dictionary<string, (SafetensorsFile, SafetensorsTensorInfo)>(single.Tensors.Count, StringComparer.Ordinal);
            foreach (var kv in single.Tensors)
                map[kv.Key] = (single, kv.Value);
            return new ShardedSafetensorsStore(fullRoot, [single], map);
        }

        if (!Directory.Exists(fullRoot))
            throw new FileNotFoundException($"Safetensors path not found: '{pathOrDirectory}'.", pathOrDirectory);

        string? indexFile = Directory.GetFiles(fullRoot, "*.safetensors.index.json", SearchOption.TopDirectoryOnly)
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();
        if (indexFile != null)
            return OpenIndexedDirectory(fullRoot, indexFile);

        string[] shardPaths = Directory.GetFiles(fullRoot, "*.safetensors", SearchOption.TopDirectoryOnly)
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (shardPaths.Length == 0)
            throw new FileNotFoundException($"No .safetensors files found in directory '{fullRoot}'.", fullRoot);

        return OpenShardList(fullRoot, shardPaths);
    }

    private static ShardedSafetensorsStore OpenIndexedDirectory(string rootDir, string indexPath)
    {
        string canonicalRoot = Path.GetFullPath(rootDir);
        string rootWithSep = canonicalRoot.EndsWith(Path.DirectorySeparatorChar)
            ? canonicalRoot
            : canonicalRoot + Path.DirectorySeparatorChar;

        byte[] jsonBytes = File.ReadAllBytes(indexPath);
        using var doc = JsonDocument.Parse(jsonBytes);
        if (!doc.RootElement.TryGetProperty("weight_map", out JsonElement weightMap) ||
            weightMap.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException($"Invalid safetensors index '{indexPath}': missing object 'weight_map'.");
        }

        var uniqueShardNames = new SortedSet<string>(StringComparer.Ordinal);
        foreach (JsonProperty prop in weightMap.EnumerateObject())
        {
            string? shardName = prop.Value.GetString();
            if (string.IsNullOrWhiteSpace(shardName))
                throw new InvalidDataException($"Invalid empty shard entry for tensor '{prop.Name}' in '{indexPath}'.");

            if (shardName.Contains("..", StringComparison.Ordinal) ||
                Path.IsPathRooted(shardName) ||
                shardName.Contains('/') ||
                shardName.Contains('\\'))
            {
                throw new InvalidDataException($"Unsafe shard path '{shardName}' rejected in '{indexPath}'.");
            }

            uniqueShardNames.Add(shardName);
        }

        var shardPaths = new string[uniqueShardNames.Count];
        int idx = 0;
        foreach (string name in uniqueShardNames)
        {
            string resolved = Path.GetFullPath(Path.Combine(canonicalRoot, name));
            if (!resolved.StartsWith(rootWithSep, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Shard path '{name}' escapes model directory '{canonicalRoot}'.");
            if (!File.Exists(resolved))
                throw new FileNotFoundException($"Referenced safetensors shard not found: '{resolved}'.", resolved);
            shardPaths[idx++] = resolved;
        }

        return OpenShardList(canonicalRoot, shardPaths);
    }

    private static ShardedSafetensorsStore OpenShardList(string rootDir, IReadOnlyList<string> shardPaths)
    {
        var shards = new List<SafetensorsFile>(shardPaths.Count);
        var map = new Dictionary<string, (SafetensorsFile, SafetensorsTensorInfo)>(StringComparer.Ordinal);
        try
        {
            foreach (string path in shardPaths)
            {
                SafetensorsFile sf = SafetensorsFile.Open(path);
                shards.Add(sf);
                foreach (var kv in sf.Tensors)
                {
                    map[kv.Key] = (sf, kv.Value);
                }
            }
            return new ShardedSafetensorsStore(rootDir, shards, map);
        }
        catch
        {
            foreach (var s in shards)
                s.Dispose();
            throw;
        }
    }

    public bool Contains(string tensorName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _index.ContainsKey(tensorName);
    }

    public bool TryGetTensor(string tensorName, out SafetensorsTensorInfo info, out byte* dataPtr)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_index.TryGetValue(tensorName, out var entry))
        {
            info = entry.Info;
            dataPtr = entry.Shard.BasePointer + entry.Shard.DataOffset + entry.Info.StartOffset;
            return true;
        }

        info = null!;
        dataPtr = null;
        return false;
    }

    public SafetensorsTensorInfo GetTensorInfo(string tensorName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_index.TryGetValue(tensorName, out var entry))
            throw new KeyNotFoundException($"Tensor '{tensorName}' not found in '{RootPath}'.");
        return entry.Info;
    }

    /// <summary>
    /// Decodes tensor elements (BF16, F16, or F32) directly from mmap into <paramref name="dst"/>.
    /// </summary>
    public void ReadAsFloat32(string tensorName, Span<float> dst)
    {
        if (!TryGetTensor(tensorName, out SafetensorsTensorInfo info, out byte* ptr))
            throw new KeyNotFoundException($"Tensor '{tensorName}' not found in '{RootPath}'.");

        long elemCount = info.ElementCount;
        if (elemCount > dst.Length)
            throw new ArgumentException($"Destination span length {dst.Length} is smaller than tensor '{tensorName}' ({elemCount} elems).", nameof(dst));

        DecodeToFloat32(ptr, info.Dtype, (int)elemCount, dst);
    }

    public float[] ReadAsFloat32Array(string tensorName)
    {
        SafetensorsTensorInfo info = GetTensorInfo(tensorName);
        int count = checked((int)info.ElementCount);
        var arr = new float[count];
        ReadAsFloat32(tensorName, arr);
        return arr;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Bf16ToFloat(ushort bits) => BitConverter.UInt32BitsToSingle((uint)bits << 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FloatToBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        // Round-to-nearest-even for accurate BF16 packing
        uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)((bits + rounding) >> 16);
    }

    public static void DecodeToFloat32(byte* src, string dtype, int count, Span<float> dst)
    {
        switch (dtype)
        {
            case "BF16":
            {
                ushort* p = (ushort*)src;
                for (int i = 0; i < count; i++)
                    dst[i] = BitConverter.UInt32BitsToSingle((uint)p[i] << 16);
                break;
            }
            case "F16":
            {
                Half* p = (Half*)src;
                for (int i = 0; i < count; i++)
                    dst[i] = (float)p[i];
                break;
            }
            case "F32":
            {
                float* p = (float*)src;
                new ReadOnlySpan<float>(p, count).CopyTo(dst);
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported Safetensors dtype '{dtype}' for float32 decoding.");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var shard in _shards)
            shard.Dispose();
        _shards.Clear();
        _index.Clear();
    }
}
