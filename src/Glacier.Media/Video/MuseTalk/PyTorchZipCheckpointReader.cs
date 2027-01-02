namespace Glacier.Media.Video.MuseTalk;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using Glacier.Media.Video.Ltx2;

/// <summary>
/// Tensor descriptor shared across PyTorch ZIP (<c>.pth</c>/<c>.pt</c>) and <c>.safetensors</c> checkpoints.
/// </summary>
public sealed record MuseTalkTensorInfo(
    string Name,
    string Dtype,
    long[] Shape,
    long StorageOffset = 0,
    long[]? Stride = null)
{
    public long ElementCount
    {
        get
        {
            if (Shape.Length == 0) return 1;
            long count = 1;
            checked
            {
                for (int i = 0; i < Shape.Length; i++) count *= Shape[i];
            }
            return count;
        }
    }
}

/// <summary>
/// Internal abstraction unifying PyTorch ZIP checkpoints and SafeTensors archives for MuseTalk loaders.
/// </summary>
internal interface IMuseTalkWeightStore : IDisposable
{
    IReadOnlyCollection<string> TensorNames { get; }
    bool Contains(string key);
    MuseTalkTensorInfo GetTensorInfo(string key);
    float[] ReadAsFloat32Array(string key);
}

internal sealed class SafetensorsWeightStore : IMuseTalkWeightStore
{
    private readonly ShardedSafetensorsStore _store;
    private readonly string[] _names;

    public SafetensorsWeightStore(string pathOrDirectory)
    {
        _store = ShardedSafetensorsStore.Open(pathOrDirectory);
        _names = _store.TensorNames.ToArray();
    }

    public IReadOnlyCollection<string> TensorNames => _names;
    public bool Contains(string key) => _store.Contains(key);

    public MuseTalkTensorInfo GetTensorInfo(string key)
    {
        var info = _store.GetTensorInfo(key);
        return new MuseTalkTensorInfo(info.Name, info.Dtype, info.Shape);
    }

    public float[] ReadAsFloat32Array(string key) => _store.ReadAsFloat32Array(key);
    public void Dispose() => _store.Dispose();
}

internal sealed class PyTorchZipWeightStore : IMuseTalkWeightStore
{
    private readonly PyTorchZipCheckpointReader _reader;
    public PyTorchZipWeightStore(string path) => _reader = PyTorchZipCheckpointReader.Open(path);
    public IReadOnlyCollection<string> TensorNames => _reader.TensorNames;
    public bool Contains(string key) => _reader.Contains(key);
    public MuseTalkTensorInfo GetTensorInfo(string key) => _reader.GetTensorInfo(key);
    public float[] ReadAsFloat32Array(string key) => _reader.ReadAsFloat32Array(key);
    public void Dispose() => _reader.Dispose();
}

/// <summary>
/// Pure .NET 10 Native AOT reader for PyTorch ZIP checkpoints (<c>.pth</c> / <c>.pt</c>) using a
/// self-contained, reflection-free Pickle Protocol 2–5 stack-machine parser. Zero Python required.
/// Supports <c>FloatStorage</c> (F32), <c>HalfStorage</c> (F16), <c>BFloat16Storage</c> (BF16),
/// <c>DoubleStorage</c> (F64), <c>LongStorage</c> (I64), and <c>IntStorage</c> (I32), including
/// contiguous and strided tensors and <c>OrderedDict</c>/<c>state_dict</c>/<c>model</c> wrappers.
/// </summary>
public sealed class PyTorchZipCheckpointReader : IDisposable
{
    private sealed record PyTorchStorageRef(string StorageTypeName, string Key, string Location, long NumElements);
    private sealed record PyTorchTensorEntry(MuseTalkTensorInfo Info, PyTorchStorageRef Storage);
    private sealed record GlobalSymbol(string Module, string Name);
    private sealed record ReduceCall(object Callable, object?[] Args);
    private sealed class MarkObject { public static readonly MarkObject Instance = new(); }

    private sealed class OrderedDictBox : Dictionary<object, object?>
    {
        public OrderedDictBox() : base() { }
    }

    private readonly ZipArchive _zip;
    private readonly Stream? _ownedStream;
    private readonly string _archivePrefix;
    private readonly Dictionary<string, PyTorchTensorEntry> _tensors = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ZipArchiveEntry> _dataEntries = new(StringComparer.OrdinalIgnoreCase);
    private bool _disposed;

    public IReadOnlyCollection<string> TensorNames => _tensors.Keys;
    public int TensorCount => _tensors.Count;

    private PyTorchZipCheckpointReader(ZipArchive zip, Stream? ownedStream, string archivePrefix)
    {
        _zip = zip;
        _ownedStream = ownedStream;
        _archivePrefix = archivePrefix;
    }

    public static PyTorchZipCheckpointReader Open(string pthPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pthPath);
        if (!File.Exists(pthPath))
            throw new FileNotFoundException($"PyTorch checkpoint not found: '{pthPath}'.", pthPath);

        var fs = new FileStream(pthPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        try
        {
            return Open(fs, leaveOpen: false);
        }
        catch
        {
            fs.Dispose();
            throw;
        }
    }

    public static PyTorchZipCheckpointReader Open(Stream stream, bool leaveOpen = true)
    {
        ArgumentNullException.ThrowIfNull(stream);
        var zip = new ZipArchive(stream, ZipArchiveMode.Read, leaveOpen: true);
        try
        {
            ZipArchiveEntry? pklEntry = zip.Entries.FirstOrDefault(e =>
                e.FullName.EndsWith("/data.pkl", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(e.FullName, "data.pkl", StringComparison.OrdinalIgnoreCase));
            if (pklEntry == null)
                throw new InvalidDataException("Not a PyTorch ZIP checkpoint: missing data.pkl entry.");

            int slash = pklEntry.FullName.LastIndexOf('/');
            string prefix = slash >= 0 ? pklEntry.FullName[..(slash + 1)] : string.Empty;
            string dataDir = prefix + "data/";

            var reader = new PyTorchZipCheckpointReader(zip, leaveOpen ? null : stream, prefix);
            foreach (var entry in zip.Entries)
            {
                if (entry.FullName.StartsWith(dataDir, StringComparison.OrdinalIgnoreCase) && entry.FullName.Length > dataDir.Length)
                {
                    string storageKey = entry.FullName[dataDir.Length..];
                    reader._dataEntries[storageKey] = entry;
                }
            }

            byte[] pklBytes;
            using (var es = pklEntry.Open())
            using (var ms = new MemoryStream())
            {
                es.CopyTo(ms);
                pklBytes = ms.ToArray();
            }

            object? root = ParsePickle(pklBytes);
            reader.ExtractTensors(root);
            if (reader._tensors.Count == 0)
                throw new InvalidDataException("PyTorch checkpoint data.pkl contained zero recognizable tensors.");

            return reader;
        }
        catch
        {
            zip.Dispose();
            throw;
        }
    }

    public bool Contains(string key) => _tensors.ContainsKey(key);

    public MuseTalkTensorInfo GetTensorInfo(string key)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_tensors.TryGetValue(key, out var entry))
            throw new KeyNotFoundException($"Tensor '{key}' not found in PyTorch checkpoint.");
        return entry.Info;
    }

    public float[] ReadAsFloat32Array(string key)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_tensors.TryGetValue(key, out var entry))
            throw new KeyNotFoundException($"Tensor '{key}' not found in PyTorch checkpoint.");

        if (!_dataEntries.TryGetValue(entry.Storage.Key, out var zipEntry))
            throw new InvalidDataException($"Missing storage blob '{_archivePrefix}data/{entry.Storage.Key}' for tensor '{key}'.");

        int elemBytes = GetElementByteSize(entry.Info.Dtype);
        long elemCount = entry.Info.ElementCount;
        long[] shape = entry.Info.Shape;
        long[]? stride = entry.Info.Stride;
        bool isContiguous = IsContiguous(shape, stride);

        using var es = zipEntry.Open();
        long startByte = checked(entry.Info.StorageOffset * elemBytes);

        if (isContiguous)
        {
            long byteLen = checked(elemCount * elemBytes);
            byte[] raw = ReadSliceFromStream(es, startByte, checked((int)byteLen));
            var dst = new float[checked((int)elemCount)];
            DecodeRawToFloat32(raw, entry.Info.Dtype, dst);
            return dst;
        }

        // Non-contiguous strided fallback: determine span needed and gather elements in row-major order.
        long maxElemOffset = 0;
        for (int d = 0; d < shape.Length; d++)
            if (shape[d] > 1) maxElemOffset += (shape[d] - 1) * stride![d];
        long spanBytes = checked((maxElemOffset + 1) * elemBytes);
        byte[] blob = ReadSliceFromStream(es, startByte, checked((int)spanBytes));
        var outArr = new float[checked((int)elemCount)];
        var coords = new long[shape.Length];
        for (long i = 0; i < elemCount; i++)
        {
            long srcElem = 0;
            for (int d = 0; d < shape.Length; d++)
                srcElem += coords[d] * stride![d];
            outArr[i] = DecodeSingleToFloat32(blob.AsSpan(checked((int)(srcElem * elemBytes)), elemBytes), entry.Info.Dtype);
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                coords[d]++;
                if (coords[d] < shape[d]) break;
                coords[d] = 0;
            }
        }
        return outArr;
    }

    private void ExtractTensors(object? root)
    {
        if (root is not IDictionary<object, object?> dict)
            throw new InvalidDataException($"Expected root dictionary in PyTorch data.pkl, got {root?.GetType().Name ?? "null"}.");

        // Unwrap common wrappers: {"state_dict": ...} or {"model": ...}
        IDictionary<object, object?> tensorMap = dict;
        if (!dict.Values.Any(v => v is PyTorchTensorEntry))
        {
            foreach (string wrapperKey in new[] { "state_dict", "model", "module" })
            {
                if (dict.TryGetValue(wrapperKey, out object? inner) && inner is IDictionary<object, object?> innerDict &&
                    innerDict.Values.Any(v => v is PyTorchTensorEntry))
                {
                    tensorMap = innerDict;
                    break;
                }
            }
        }

        foreach (var kv in tensorMap)
        {
            if (kv.Key is not string rawName || kv.Value is not PyTorchTensorEntry entry)
                continue;
            string name = rawName.StartsWith("module.", StringComparison.Ordinal) ? rawName[7..] : rawName;
            _tensors[name] = entry with { Info = entry.Info with { Name = name } };
        }
    }

    private static bool IsContiguous(long[] shape, long[]? stride)
    {
        if (stride == null || stride.Length != shape.Length) return true;
        long expected = 1;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            if (shape[d] > 1 && stride[d] != expected)
                return false;
            expected *= Math.Max(1, shape[d]);
        }
        return true;
    }

    private static byte[] ReadSliceFromStream(Stream stream, long offset, int length)
    {
        if (offset > 0)
        {
            if (stream.CanSeek)
            {
                stream.Seek(offset, SeekOrigin.Current);
            }
            else
            {
                byte[] skipBuf = new byte[Math.Min(65536, offset)];
                long rem = offset;
                while (rem > 0)
                {
                    int read = stream.Read(skipBuf, 0, (int)Math.Min(skipBuf.Length, rem));
                    if (read <= 0) throw new EndOfStreamException($"Unexpected EOF while skipping {offset} bytes in ZIP entry.");
                    rem -= read;
                }
            }
        }

        var result = new byte[length];
        int total = 0;
        while (total < length)
        {
            int n = stream.Read(result, total, length - total);
            if (n <= 0) throw new EndOfStreamException($"Unexpected EOF reading PyTorch tensor blob: got {total}/{length} bytes.");
            total += n;
        }
        return result;
    }

    private static string MapStorageDtype(string storageTypeName)
    {
        int dot = storageTypeName.LastIndexOf('.');
        string shortName = dot >= 0 ? storageTypeName[(dot + 1)..] : storageTypeName;
        return shortName switch
        {
            "FloatStorage" => "F32",
            "HalfStorage" => "F16",
            "BFloat16Storage" => "BF16",
            "DoubleStorage" => "F64",
            "LongStorage" => "I64",
            "IntStorage" => "I32",
            _ => throw new NotSupportedException($"Unsupported PyTorch storage type: '{storageTypeName}'.")
        };
    }

    private static int GetElementByteSize(string dtype) => dtype switch
    {
        "F32" => 4,
        "F16" => 2,
        "BF16" => 2,
        "F64" => 8,
        "I64" => 8,
        "I32" => 4,
        _ => throw new NotSupportedException($"Unsupported tensor dtype: '{dtype}'.")
    };

    private static void DecodeRawToFloat32(ReadOnlySpan<byte> raw, string dtype, Span<float> dst)
    {
        switch (dtype)
        {
            case "F32":
                System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(raw).CopyTo(dst);
                return;
            case "F16":
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(raw.Slice(i * 2, 2));
                return;
            case "BF16":
                for (int i = 0; i < dst.Length; i++)
                {
                    uint bits = (uint)BinaryPrimitives.ReadUInt16LittleEndian(raw.Slice(i * 2, 2)) << 16;
                    dst[i] = BitConverter.UInt32BitsToSingle(bits);
                }
                return;
            case "F64":
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(raw.Slice(i * 8, 8));
                return;
            case "I64":
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = BinaryPrimitives.ReadInt64LittleEndian(raw.Slice(i * 8, 8));
                return;
            case "I32":
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = BinaryPrimitives.ReadInt32LittleEndian(raw.Slice(i * 4, 4));
                return;
            default:
                throw new NotSupportedException($"Unsupported tensor dtype: '{dtype}'.");
        }
    }

    private static float DecodeSingleToFloat32(ReadOnlySpan<byte> elem, string dtype) => dtype switch
    {
        "F32" => BinaryPrimitives.ReadSingleLittleEndian(elem),
        "F16" => (float)BinaryPrimitives.ReadHalfLittleEndian(elem),
        "BF16" => BitConverter.UInt32BitsToSingle((uint)BinaryPrimitives.ReadUInt16LittleEndian(elem) << 16),
        "F64" => (float)BinaryPrimitives.ReadDoubleLittleEndian(elem),
        "I64" => BinaryPrimitives.ReadInt64LittleEndian(elem),
        "I32" => BinaryPrimitives.ReadInt32LittleEndian(elem),
        _ => throw new NotSupportedException($"Unsupported tensor dtype: '{dtype}'.")
    };

    private static object? ParsePickle(byte[] data)
    {
        var stack = new List<object?>(1024);
        var memo = new Dictionary<long, object?>(1024);
        int pos = 0;
        int len = data.Length;

        object? Pop()
        {
            int idx = stack.Count - 1;
            object? v = stack[idx];
            stack.RemoveAt(idx);
            return v;
        }

        List<object?> PopSinceMark()
        {
            int markIdx = stack.Count - 1;
            while (markIdx >= 0 && !ReferenceEquals(stack[markIdx], MarkObject.Instance))
                markIdx--;
            if (markIdx < 0)
                throw new InvalidDataException($"Pickle MARK not found before opcode at offset {pos}.");
            int count = stack.Count - markIdx - 1;
            var items = new List<object?>(count);
            for (int i = markIdx + 1; i < stack.Count; i++) items.Add(stack[i]);
            stack.RemoveRange(markIdx, count + 1);
            return items;
        }

        string ReadLineAscii()
        {
            int start = pos;
            while (pos < len && data[pos] != (byte)'\n') pos++;
            string s = Encoding.ASCII.GetString(data, start, pos - start);
            if (pos < len) pos++; // consume '\n'
            return s;
        }

        static long ParseSignedLittleEndian(ReadOnlySpan<byte> bytes)
        {
            if (bytes.IsEmpty) return 0;
            long val = 0;
            for (int i = 0; i < Math.Min(8, bytes.Length); i++)
                val |= (long)bytes[i] << (i * 8);
            if (bytes.Length < 8 && (bytes[^1] & 0x80) != 0)
                val |= -1L << (bytes.Length * 8);
            return val;
        }

        static long ToLong(object? o) => o switch
        {
            long l => l,
            int i => i,
            byte b => b,
            ushort u => u,
            short s => s,
            bool bo => bo ? 1L : 0L,
            _ => throw new InvalidDataException($"Expected integer in pickle tensor metadata, got {o?.GetType().Name ?? "null"} ({o}).")
        };

        static long[] ToLongArray(object? o)
        {
            if (o is object?[] arr)
            {
                var res = new long[arr.Length];
                for (int i = 0; i < arr.Length; i++) res[i] = ToLong(arr[i]);
                return res;
            }
            if (o is List<object?> list)
            {
                var res = new long[list.Count];
                for (int i = 0; i < list.Count; i++) res[i] = ToLong(list[i]);
                return res;
            }
            throw new InvalidDataException($"Expected tuple/list of ints in pickle, got {o?.GetType().Name ?? "null"}.");
        }

        object? InvokeReduce(object? callable, object? argsObj)
        {
            object?[] args = argsObj switch
            {
                object?[] a => a,
                List<object?> l => l.ToArray(),
                _ => argsObj == null ? [] : [argsObj]
            };

            if (callable is GlobalSymbol sym)
            {
                if (sym.Name == "OrderedDict")
                {
                    var od = new OrderedDictBox();
                    if (args.Length == 1 && args[0] is IEnumerable<object?> pairs)
                    {
                        foreach (var p in pairs)
                            if (p is object?[] pair && pair.Length == 2 && pair[0] != null)
                                od[pair[0]!] = pair[1];
                    }
                    return od;
                }

                if (sym.Name is "_rebuild_tensor_v2" or "_rebuild_tensor" or "_rebuild_tensor_v3")
                {
                    // (storage, storage_offset, size, stride, requires_grad, backward_hooks, ...)
                    if (args.Length < 4 || args[0] is not PyTorchStorageRef storage)
                        throw new InvalidDataException($"Unexpected arguments to {sym.Module}.{sym.Name}.");

                    long storageOffset = ToLong(args[1]);
                    long[] size = ToLongArray(args[2]);
                    long[] stride = ToLongArray(args[3]);
                    string dtype = MapStorageDtype(storage.StorageTypeName);
                    return new PyTorchTensorEntry(
                        new MuseTalkTensorInfo(string.Empty, dtype, size, storageOffset, stride),
                        storage);
                }

                return new ReduceCall(sym, args);
            }

            return new ReduceCall(callable ?? string.Empty, args);
        }

        while (pos < len)
        {
            byte op = data[pos++];
            switch (op)
            {
                case 0x80: // PROTO
                    pos++;
                    break;
                case 0x95: // FRAME (protocol 4/5 framing hint — skip 8-byte length)
                    pos += 8;
                    break;
                case 0x2E: // STOP
                    return stack.Count > 0 ? Pop() : null;
                case 0x28: // MARK
                    stack.Add(MarkObject.Instance);
                    break;
                case 0x30: // POP
                    if (stack.Count > 0) Pop();
                    break;
                case 0x31: // POP_MARK
                    PopSinceMark();
                    break;
                case 0x32: // DUP
                    stack.Add(stack[^1]);
                    break;
                case 0x4E: // NONE
                    stack.Add(null);
                    break;
                case 0x88: // NEWTRUE
                    stack.Add(true);
                    break;
                case 0x89: // NEWFALSE
                    stack.Add(false);
                    break;
                case 0x4A: // BININT (signed int32 LE)
                    stack.Add((long)BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos, 4)));
                    pos += 4;
                    break;
                case 0x4B: // BININT1 (uint8)
                    stack.Add((long)data[pos++]);
                    break;
                case 0x4D: // BININT2 (uint16 LE)
                    stack.Add((long)BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(pos, 2)));
                    pos += 2;
                    break;
                case 0x8A: // LONG1
                {
                    int n = data[pos++];
                    stack.Add(ParseSignedLittleEndian(data.AsSpan(pos, n)));
                    pos += n;
                    break;
                }
                case 0x8B: // LONG4
                {
                    int n = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos, 4));
                    pos += 4;
                    stack.Add(ParseSignedLittleEndian(data.AsSpan(pos, n)));
                    pos += n;
                    break;
                }
                case 0x47: // BINFLOAT (float64 BE)
                    stack.Add(BinaryPrimitives.ReadDoubleBigEndian(data.AsSpan(pos, 8)));
                    pos += 8;
                    break;
                case 0x8C: // SHORT_BINUNICODE
                {
                    int n = data[pos++];
                    stack.Add(Encoding.UTF8.GetString(data, pos, n));
                    pos += n;
                    break;
                }
                case 0x58: // BINUNICODE
                {
                    int n = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos, 4)));
                    pos += 4;
                    stack.Add(Encoding.UTF8.GetString(data, pos, n));
                    pos += n;
                    break;
                }
                case 0x8D: // BINUNICODE8
                {
                    int n = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(pos, 8)));
                    pos += 8;
                    stack.Add(Encoding.UTF8.GetString(data, pos, n));
                    pos += n;
                    break;
                }
                case 0x55: // SHORT_BINSTRING
                {
                    int n = data[pos++];
                    stack.Add(Encoding.Latin1.GetString(data, pos, n));
                    pos += n;
                    break;
                }
                case 0x54: // BINSTRING
                {
                    int n = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos, 4));
                    pos += 4;
                    stack.Add(Encoding.Latin1.GetString(data, pos, n));
                    pos += n;
                    break;
                }
                case 0x43: // SHORT_BINBYTES
                {
                    int n = data[pos++];
                    var b = new byte[n];
                    Array.Copy(data, pos, b, 0, n);
                    stack.Add(b);
                    pos += n;
                    break;
                }
                case 0x42: // BINBYTES
                {
                    int n = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos, 4)));
                    pos += 4;
                    var b = new byte[n];
                    Array.Copy(data, pos, b, 0, n);
                    stack.Add(b);
                    pos += n;
                    break;
                }
                case 0x8E: // BINBYTES8
                {
                    int n = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(pos, 8)));
                    pos += 8;
                    var b = new byte[n];
                    Array.Copy(data, pos, b, 0, n);
                    stack.Add(b);
                    pos += n;
                    break;
                }
                case 0x7D: // EMPTY_DICT
                    stack.Add(new Dictionary<object, object?>());
                    break;
                case 0x5D: // EMPTY_LIST
                    stack.Add(new List<object?>());
                    break;
                case 0x29: // EMPTY_TUPLE
                    stack.Add(Array.Empty<object?>());
                    break;
                case 0x74: // TUPLE
                    stack.Add(PopSinceMark().ToArray());
                    break;
                case 0x85: // TUPLE1
                    stack.Add(new[] { Pop() });
                    break;
                case 0x86: // TUPLE2
                {
                    object? b = Pop(); object? a = Pop();
                    stack.Add(new[] { a, b });
                    break;
                }
                case 0x87: // TUPLE3
                {
                    object? c = Pop(); object? b = Pop(); object? a = Pop();
                    stack.Add(new[] { a, b, c });
                    break;
                }
                case 0x6C: // LIST
                    stack.Add(PopSinceMark());
                    break;
                case 0x64: // DICT
                {
                    var items = PopSinceMark();
                    var d = new Dictionary<object, object?>(items.Count / 2);
                    for (int i = 0; i + 1 < items.Count; i += 2)
                        if (items[i] != null) d[items[i]!] = items[i + 1];
                    stack.Add(d);
                    break;
                }
                case 0x73: // SETITEM
                {
                    object? val = Pop(); object? key = Pop();
                    if (stack[^1] is IDictionary<object, object?> d && key != null)
                        d[key] = val;
                    break;
                }
                case 0x75: // SETITEMS
                {
                    var items = PopSinceMark();
                    if (stack[^1] is IDictionary<object, object?> d)
                    {
                        for (int i = 0; i + 1 < items.Count; i += 2)
                            if (items[i] != null) d[items[i]!] = items[i + 1];
                    }
                    break;
                }
                case 0x61: // APPEND
                {
                    object? item = Pop();
                    if (stack[^1] is List<object?> list) list.Add(item);
                    break;
                }
                case 0x65: // APPENDS
                {
                    var items = PopSinceMark();
                    if (stack[^1] is List<object?> list) list.AddRange(items);
                    break;
                }
                case 0x63: // GLOBAL
                {
                    string module = ReadLineAscii();
                    string name = ReadLineAscii();
                    stack.Add(new GlobalSymbol(module, name));
                    break;
                }
                case 0x93: // STACK_GLOBAL
                {
                    string name = Pop() as string ?? string.Empty;
                    string module = Pop() as string ?? string.Empty;
                    stack.Add(new GlobalSymbol(module, name));
                    break;
                }
                case 0x52: // REDUCE
                {
                    object? args = Pop();
                    object? callable = Pop();
                    stack.Add(InvokeReduce(callable, args));
                    break;
                }
                case 0x62: // BUILD
                {
                    object? state = Pop();
                    object? inst = stack[^1];
                    if (inst is OrderedDictBox od && state is IDictionary<object, object?> sd)
                    {
                        foreach (var kv in sd) od[kv.Key] = kv.Value;
                    }
                    break;
                }
                case 0x51: // BINPERSID
                {
                    object? pid = Pop();
                    if (pid is object?[] arr && arr.Length >= 5 && arr[0] as string == "storage")
                    {
                        string storageType = arr[1] is GlobalSymbol gs ? $"{gs.Module}.{gs.Name}" : arr[1]?.ToString() ?? string.Empty;
                        string key = arr[2]?.ToString() ?? string.Empty;
                        string location = arr[3]?.ToString() ?? string.Empty;
                        long numElems = ToLong(arr[4]);
                        stack.Add(new PyTorchStorageRef(storageType, key, location, numElems));
                    }
                    else
                    {
                        stack.Add(pid);
                    }
                    break;
                }
                case 0x70: // PUT
                {
                    long key = long.Parse(ReadLineAscii(), System.Globalization.CultureInfo.InvariantCulture);
                    memo[key] = stack[^1];
                    break;
                }
                case 0x71: // BINPUT
                    memo[data[pos++]] = stack[^1];
                    break;
                case 0x72: // LONG_BINPUT
                    memo[BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos, 4))] = stack[^1];
                    pos += 4;
                    break;
                case 0x94: // MEMOIZE
                    memo[memo.Count] = stack[^1];
                    break;
                case 0x67: // GET
                {
                    long key = long.Parse(ReadLineAscii(), System.Globalization.CultureInfo.InvariantCulture);
                    stack.Add(memo[key]);
                    break;
                }
                case 0x68: // BINGET
                    stack.Add(memo[data[pos++]]);
                    break;
                case 0x6A: // LONG_BINGET
                    stack.Add(memo[BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos, 4))]);
                    pos += 4;
                    break;
                case 0x81: // NEWOBJ
                {
                    object? args = Pop();
                    object? cls = Pop();
                    stack.Add(InvokeReduce(cls, args));
                    break;
                }
                default:
                    throw new NotSupportedException($"Unsupported Pickle opcode 0x{op:X2} at byte offset {pos - 1}.");
            }
        }

        throw new InvalidDataException("Pickle stream ended without STOP opcode.");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _zip.Dispose();
        _ownedStream?.Dispose();
    }
}
