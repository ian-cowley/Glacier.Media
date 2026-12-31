namespace Glacier.Media.Video.Ltx2;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

/// <summary>
/// Pure .NET 10 Hugging Face <c>tokenizer.json</c> SentencePiece-style BPE tokenizer for Gemma 3 12B
/// (normalizes spaces to <c>U+2581</c>, supports greedy BPE rank merging and <c>&lt;0xNN&gt;</c> byte fallback).
/// </summary>
public sealed class Gemma3JsonTokenizer
{
    private const string SpaceMarker = "\u2581";
    private readonly Dictionary<string, int> _tokenToId;
    private readonly Dictionary<(int Left, int Right), (int Rank, int Merged)> _merges;
    private readonly int[] _byteTokens = new int[256];
    public int BosTokenId { get; }
    public int EosTokenId { get; }
    public int PadTokenId { get; }
    public int UnkTokenId { get; }

    public Gemma3JsonTokenizer(string tokenizerJsonPath)
    {
        if (!File.Exists(tokenizerJsonPath))
            throw new FileNotFoundException($"Gemma 3 tokenizer.json not found: '{tokenizerJsonPath}'.", tokenizerJsonPath);

        using var doc = JsonDocument.Parse(File.ReadAllBytes(tokenizerJsonPath));
        JsonElement model = doc.RootElement.GetProperty("model");
        JsonElement vocab = model.GetProperty("vocab");

        _tokenToId = new Dictionary<string, int>(262208, StringComparer.Ordinal);
        if (vocab.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in vocab.EnumerateObject())
                _tokenToId.TryAdd(prop.Name, prop.Value.GetInt32());
        }
        else if (vocab.ValueKind == JsonValueKind.Array)
        {
            int idx = 0;
            foreach (var entry in vocab.EnumerateArray())
            {
                string tok = entry.ValueKind == JsonValueKind.Array ? entry[0].GetString() ?? "" : entry.GetString() ?? "";
                _tokenToId.TryAdd(tok, idx++);
            }
        }

        if (doc.RootElement.TryGetProperty("added_tokens", out JsonElement added) && added.ValueKind == JsonValueKind.Array)
        {
            foreach (var entry in added.EnumerateArray())
            {
                string? content = entry.GetProperty("content").GetString();
                int id = entry.GetProperty("id").GetInt32();
                if (!string.IsNullOrEmpty(content))
                    _tokenToId[content] = id;
            }
        }

        Array.Fill(_byteTokens, -1);
        for (int b = 0; b < 256; b++)
            if (_tokenToId.TryGetValue($"<0x{b:X2}>", out int id)) _byteTokens[b] = id;

        BosTokenId = _tokenToId.TryGetValue("<bos>", out int bos) ? bos : 2;
        EosTokenId = _tokenToId.TryGetValue("<eos>", out int eos) ? eos : 1;
        PadTokenId = _tokenToId.TryGetValue("<pad>", out int pad) ? pad : 0;
        UnkTokenId = _tokenToId.TryGetValue("<unk>", out int unk) ? unk : 3;

        _merges = new Dictionary<(int, int), (int, int)>();
        if (model.TryGetProperty("merges", out JsonElement merges) && merges.ValueKind == JsonValueKind.Array)
        {
            int rank = 0;
            foreach (var m in merges.EnumerateArray())
            {
                string l, r;
                if (m.ValueKind == JsonValueKind.Array)
                {
                    l = m[0].GetString() ?? "";
                    r = m[1].GetString() ?? "";
                }
                else
                {
                    string ms = m.GetString() ?? "";
                    int sp = ms.IndexOf(' ', 1);
                    if (sp <= 0) { rank++; continue; }
                    l = ms[..sp];
                    r = ms[(sp + 1)..];
                }
                if (_tokenToId.TryGetValue(l, out int li) && _tokenToId.TryGetValue(r, out int ri) &&
                    _tokenToId.TryGetValue(l + r, out int merged))
                {
                    _merges.TryAdd((li, ri), (rank, merged));
                }
                rank++;
            }
        }
    }

    public (int[] InputIds, int[] AttentionMask) EncodeLeftPadded(string prompt, int maxLength = 128)
    {
        string normalized = (prompt ?? string.Empty).Trim().Replace(" ", SpaceMarker, StringComparison.Ordinal);
        var ids = new List<int> { BosTokenId };

        if (normalized.Length > 0)
        {
            // Initial character/byte tokenization
            foreach (Rune rune in normalized.EnumerateRunes())
            {
                string s = rune.ToString();
                if (_tokenToId.TryGetValue(s, out int tid))
                {
                    ids.Add(tid);
                }
                else
                {
                    byte[] utf8 = Encoding.UTF8.GetBytes(s);
                    foreach (byte b in utf8)
                        ids.Add(_byteTokens[b] >= 0 ? _byteTokens[b] : UnkTokenId);
                }
            }

            // Greedy BPE merges over the prompt body (skip leading BOS at index 0)
            while (_merges.Count > 0 && ids.Count > 2)
            {
                int bestRank = int.MaxValue;
                int bestPos = -1;
                int bestMerged = -1;
                for (int i = 1; i < ids.Count - 1; i++)
                {
                    if (_merges.TryGetValue((ids[i], ids[i + 1]), out var m) && m.Rank < bestRank)
                    {
                        bestRank = m.Rank;
                        bestPos = i;
                        bestMerged = m.Merged;
                    }
                }
                if (bestPos < 0) break;
                ids[bestPos] = bestMerged;
                ids.RemoveAt(bestPos + 1);
            }
        }

        if (ids.Count > maxLength)
            ids.RemoveRange(maxLength, ids.Count - maxLength);

        var inputIds = new int[maxLength];
        var mask = new int[maxLength];
        Array.Fill(inputIds, PadTokenId);
        int padCount = maxLength - ids.Count;
        for (int i = 0; i < ids.Count; i++)
        {
            inputIds[padCount + i] = ids[i];
            mask[padCount + i] = 1;
        }
        return (inputIds, mask);
    }
}

/// <summary>
/// Pure .NET 10 Gemma 3 12B text tower encoder producing all 49 stacked hidden states
/// (<c>embed + 48 transformer layers</c>) for <see cref="Ltx2TextConnectors"/>.
/// Streams layer weights directly from zero-copy sharded safetensors mmap (zero Python, minimal VRAM).
/// </summary>
public sealed unsafe class Ltx2Gemma3TextEncoder : IDisposable
{
    public const int NumLayers = 48;
    public const int HiddenSize = 3840;
    public const int IntermediateSize = 15360;
    public const int NumQHeads = 16;
    public const int NumKvHeads = 8;
    public const int HeadDim = 256;
    public const int SlidingWindow = 1024;
    public const int SlidingWindowPattern = 6;
    public const double LocalTheta = 10000.0;
    public const double GlobalTheta = 1000000.0;
    public const double GlobalLinearScale = 8.0;
    public const float RmsEps = 1e-6f;

    private readonly ShardedSafetensorsStore _store;
    private readonly Gemma3JsonTokenizer _tokenizer;
    private readonly MediaGpuRuntime? _gpu;
    private readonly IntPtr _fnGemmaNorm;
    private readonly IntPtr _fnRopeSplit;
    private readonly IntPtr _fnGemmaAttn;
    private readonly IntPtr _fnGemmaGeluMul;
    private readonly IntPtr _fnVecAdd;
    private readonly MetalContext? _metalCtx;
    private readonly MetalInferenceKernels? _metalInf;
    private readonly Ltx2MetalKernels? _metalLtx;
    private readonly MemoryMappedFile? _slabMmf;
    private readonly MemoryMappedViewAccessor? _slabAcc;
    private byte* _slabBasePtr;
    private readonly int _slabBytes;
    private readonly Gemma3LayerLayout? _slabLayout;
    private bool _disposed;

    public bool IsGpuAccelerated => _gpu != null || _metalCtx != null;
    public bool IsMetalAccelerated => _metalCtx != null && _metalInf != null && _metalLtx != null;
    public bool IsQ4KCacheActive => _slabBasePtr != null && _slabLayout != null;
    private static bool IsGpuResidentOptIn =>
        string.Equals(Environment.GetEnvironmentVariable("GLACIER_LTX2_GEMMA_GPU_RESIDENT"), "1", StringComparison.Ordinal);

    public bool IsFullGpuResidentActive =>
        IsQ4KCacheActive &&
        ((IsGpuResidentOptIn && _gpu != null && _fnGemmaNorm != IntPtr.Zero && _fnRopeSplit != IntPtr.Zero &&
          _fnGemmaAttn != IntPtr.Zero && _fnGemmaGeluMul != IntPtr.Zero && _fnVecAdd != IntPtr.Zero) ||
         IsMetalAccelerated);

    private const ulong GemmaSlabMagic = 0x31304B3451334747UL; // "GG3Q4K01"
    private const int GemmaSlabAlign = 256;

    private sealed class Gemma3LayerLayout
    {
        public readonly int QOff, QBytes;
        public readonly int KOff, KBytes;
        public readonly int VOff, VBytes;
        public readonly int OOff, OBytes;
        public readonly int GateOff, GateBytes;
        public readonly int UpOff, UpBytes;
        public readonly int DownOff, DownBytes;
        public readonly int InNormOff, PostAttnNormOff, PreFfNormOff, PostFfNormOff, QNormOff, KNormOff;
        public readonly int TotalBytes;

        public Gemma3LayerLayout()
        {
            int cur = 0;
            (int, int) AddQ4K(int rows, int cols)
            {
                int bytes = checked((int)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q4_K));
                int off = cur;
                cur = (cur + bytes + GemmaSlabAlign - 1) & ~(GemmaSlabAlign - 1);
                return (off, bytes);
            }
            int AddF32(int count)
            {
                int bytes = checked(count * sizeof(float));
                int off = cur;
                cur = (cur + bytes + GemmaSlabAlign - 1) & ~(GemmaSlabAlign - 1);
                return off;
            }

            (QOff, QBytes) = AddQ4K(NumQHeads * HeadDim, HiddenSize);
            (KOff, KBytes) = AddQ4K(NumKvHeads * HeadDim, HiddenSize);
            (VOff, VBytes) = AddQ4K(NumKvHeads * HeadDim, HiddenSize);
            (OOff, OBytes) = AddQ4K(HiddenSize, NumQHeads * HeadDim);
            (GateOff, GateBytes) = AddQ4K(IntermediateSize, HiddenSize);
            (UpOff, UpBytes) = AddQ4K(IntermediateSize, HiddenSize);
            (DownOff, DownBytes) = AddQ4K(HiddenSize, IntermediateSize);
            InNormOff = AddF32(HiddenSize);
            PostAttnNormOff = AddF32(HiddenSize);
            PreFfNormOff = AddF32(HiddenSize);
            PostFfNormOff = AddF32(HiddenSize);
            QNormOff = AddF32(HeadDim);
            KNormOff = AddF32(HeadDim);
            TotalBytes = cur;
        }
    }

    private Ltx2Gemma3TextEncoder(
        ShardedSafetensorsStore store,
        Gemma3JsonTokenizer tokenizer,
        MediaGpuRuntime? gpu,
        MemoryMappedFile? slabMmf = null,
        MemoryMappedViewAccessor? slabAcc = null,
        byte* slabBasePtr = null,
        int slabBytes = 0,
        Gemma3LayerLayout? slabLayout = null,
        MetalContext? metalCtx = null,
        MetalInferenceKernels? metalInf = null,
        Ltx2MetalKernels? metalLtx = null)
    {
        _store = store;
        _tokenizer = tokenizer;
        _gpu = gpu;
        _metalCtx = metalCtx;
        _metalInf = metalInf;
        _metalLtx = metalLtx;
        if (_gpu != null)
        {
            _fnGemmaNorm = _gpu.TryGetFunction("gemma_rmsnorm_f32");
            _fnRopeSplit = _gpu.TryGetFunction("rope_split_in_vram");
            _fnGemmaAttn = _gpu.TryGetFunction("gemma_causal_gqa_attn_f32");
            _fnGemmaGeluMul = _gpu.TryGetFunction("gemma_gelu_mul_f32");
            _fnVecAdd = _gpu.TryGetFunction("vec_add_kernel");
        }
        _slabMmf = slabMmf;
        _slabAcc = slabAcc;
        _slabBasePtr = slabBasePtr;
        _slabBytes = slabBytes;
        _slabLayout = slabLayout;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (MetalContext? Ctx, MetalInferenceKernels? Inf, Ltx2MetalKernels? Ltx) TryInitMetal()
    {
        if (!OperatingSystem.IsMacOS()) return (null, null, null);
        MetalContext? ctx = null; MetalInferenceKernels? inf = null; Ltx2MetalKernels? ltx = null;
        try
        {
            if (!MetalContext.IsSupported) return (null, null, null);
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            ltx = new Ltx2MetalKernels(ctx);
            return (ctx, inf, ltx);
        }
        catch
        {
            ltx?.Dispose(); inf?.Dispose(); ctx?.Dispose();
            return (null, null, null);
        }
    }

    public static Ltx2Gemma3TextEncoder LoadFromDirectory(
        string modelDir,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        string? gemmaCachePath = null)
    {
        string teDir = Path.Combine(modelDir, "text_encoder");
        string tokPath = Path.Combine(modelDir, "tokenizer", "tokenizer.json");
        if (!Directory.Exists(teDir))
            throw new DirectoryNotFoundException($"LTX-2 text_encoder directory not found: '{teDir}'.");

        string modelIdx = Path.Combine(teDir, "model.safetensors.index.json");
        string diffIdx = Path.Combine(teDir, "diffusion_pytorch_model.safetensors.index.json");
        string openTarget = File.Exists(modelIdx) ? modelIdx : (File.Exists(diffIdx) ? diffIdx : teDir);

        var store = ShardedSafetensorsStore.Open(openTarget);
        var tok = new Gemma3JsonTokenizer(tokPath);
        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);
        MetalContext? metalCtx = null; MetalInferenceKernels? metalInf = null; Ltx2MetalKernels? metalLtx = null;
        if (gpu == null && (devicePreference == MediaDevicePreference.Metal || (devicePreference == MediaDevicePreference.Auto && OperatingSystem.IsMacOS())))
            (metalCtx, metalInf, metalLtx) = TryInitMetal();

        MemoryMappedFile? mmf = null;
        MemoryMappedViewAccessor? acc = null;
        byte* basePtr = null;
        Gemma3LayerLayout? layout = null;
        int slabBytes = 0;

        bool canUseQ4K = (gpu != null && gpu.SupportsGpuMatMul(GgufType.Q4_K)) || metalCtx != null;
        if (!string.IsNullOrWhiteSpace(gemmaCachePath) && canUseQ4K)
        {
            layout = new Gemma3LayerLayout();
            slabBytes = layout.TotalBytes;
            if (!File.Exists(gemmaCachePath))
                BuildQ4KSlabCache(store, layout, gemmaCachePath);

            try
            {
                mmf = MemoryMappedFile.CreateFromFile(gemmaCachePath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
                acc = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
                byte* raw = null;
                acc.SafeMemoryMappedViewHandle.AcquirePointer(ref raw);
                if (BinaryPrimitives.ReadUInt64LittleEndian(new ReadOnlySpan<byte>(raw, 8)) == GemmaSlabMagic &&
                    BinaryPrimitives.ReadInt32LittleEndian(new ReadOnlySpan<byte>(raw + 8, 4)) == NumLayers &&
                    BinaryPrimitives.ReadInt32LittleEndian(new ReadOnlySpan<byte>(raw + 12, 4)) == slabBytes)
                {
                    basePtr = raw + GemmaSlabAlign;
                }
                else
                {
                    acc.SafeMemoryMappedViewHandle.ReleasePointer();
                    acc.Dispose(); mmf.Dispose();
                    mmf = null; acc = null; basePtr = null; layout = null;
                }
            }
            catch
            {
                acc?.Dispose(); mmf?.Dispose();
                mmf = null; acc = null; basePtr = null; layout = null;
            }
        }

        return new Ltx2Gemma3TextEncoder(store, tok, gpu, mmf, acc, basePtr, slabBytes, layout, metalCtx, metalInf, metalLtx);
    }

    private static void BuildQ4KSlabCache(ShardedSafetensorsStore store, Gemma3LayerLayout layout, string cachePath)
    {
        string full = Path.GetFullPath(cachePath);
        string? dir = Path.GetDirectoryName(full);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string tmp = full + ".tmp";
        var slabs = new byte[NumLayers][];
        int maxDop = Math.Max(1, Math.Min(4, Environment.ProcessorCount));
        Parallel.For(0, NumLayers, new ParallelOptions { MaxDegreeOfParallelism = maxDop }, l =>
        {
            string p = $"language_model.model.layers.{l}.";
            var slab = new byte[layout.TotalBytes];
            void PackQ4K(string key, int off, int bytes, int rows, int cols)
            {
                float[] w = store.ReadAsFloat32Array(p + key);
                Ltx2WeightQuantizer.QuantizeFloatToQ4_K(w, slab.AsSpan(off, bytes), rows, cols);
            }
            void PackF32(string key, int off)
            {
                float[] w = store.ReadAsFloat32Array(p + key);
                MemoryMarshal.AsBytes(w.AsSpan()).CopyTo(slab.AsSpan(off, w.Length * sizeof(float)));
            }
            PackQ4K("self_attn.q_proj.weight", layout.QOff, layout.QBytes, NumQHeads * HeadDim, HiddenSize);
            PackQ4K("self_attn.k_proj.weight", layout.KOff, layout.KBytes, NumKvHeads * HeadDim, HiddenSize);
            PackQ4K("self_attn.v_proj.weight", layout.VOff, layout.VBytes, NumKvHeads * HeadDim, HiddenSize);
            PackQ4K("self_attn.o_proj.weight", layout.OOff, layout.OBytes, HiddenSize, NumQHeads * HeadDim);
            PackQ4K("mlp.gate_proj.weight", layout.GateOff, layout.GateBytes, IntermediateSize, HiddenSize);
            PackQ4K("mlp.up_proj.weight", layout.UpOff, layout.UpBytes, IntermediateSize, HiddenSize);
            PackQ4K("mlp.down_proj.weight", layout.DownOff, layout.DownBytes, HiddenSize, IntermediateSize);
            PackF32("input_layernorm.weight", layout.InNormOff);
            PackF32("post_attention_layernorm.weight", layout.PostAttnNormOff);
            PackF32("pre_feedforward_layernorm.weight", layout.PreFfNormOff);
            PackF32("post_feedforward_layernorm.weight", layout.PostFfNormOff);
            PackF32("self_attn.q_norm.weight", layout.QNormOff);
            PackF32("self_attn.k_norm.weight", layout.KNormOff);
            slabs[l] = slab;
        });

        using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
        {
            var hdr = new byte[GemmaSlabAlign];
            BinaryPrimitives.WriteUInt64LittleEndian(hdr.AsSpan(0, 8), GemmaSlabMagic);
            BinaryPrimitives.WriteInt32LittleEndian(hdr.AsSpan(8, 4), NumLayers);
            BinaryPrimitives.WriteInt32LittleEndian(hdr.AsSpan(12, 4), layout.TotalBytes);
            fs.Write(hdr);
            for (int l = 0; l < NumLayers; l++)
                fs.Write(slabs[l]);
        }
        if (File.Exists(full)) File.Delete(full);
        File.Move(tmp, full);
    }

    /// <summary>
    /// Encodes a prompt into <c>(hiddenStates[seqLen, 3840, 49], attentionMask[seqLen])</c>
    /// with zero Python dependencies.
    /// </summary>
    public (float[] HiddenStates, int[] AttentionMask) Encode(string prompt, int maxSequenceLength = 128)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int seqLen = Math.Max(128, ((maxSequenceLength + 127) / 128) * 128);
        var (inputIds, mask) = _tokenizer.EncodeLeftPadded(prompt, seqLen);

        int numOutLayers = NumLayers + 1; // 49
        int packedDim = HiddenSize * numOutLayers;
        var stacked = new float[checked(seqLen * packedDim)];

        // 1. Token embeddings * sqrt(hidden_size)
        var x = new float[checked(seqLen * HiddenSize)];
        float embedScale = MathF.Sqrt(HiddenSize);
        if (!_store.TryGetTensor("language_model.model.embed_tokens.weight", out SafetensorsTensorInfo embInfo, out byte* embPtr))
            throw new InvalidDataException("Missing Gemma 3 embed_tokens.weight.");

        int rowBytes = HiddenSize * (string.Equals(embInfo.Dtype, "F32", StringComparison.Ordinal) ? 4 : 2);
        for (int t = 0; t < seqLen; t++)
        {
            int id = inputIds[t];
            byte* rowPtr = embPtr + (long)id * rowBytes;
            Span<float> dst = x.AsSpan(t * HiddenSize, HiddenSize);
            ShardedSafetensorsStore.DecodeToFloat32(rowPtr, embInfo.Dtype, HiddenSize, dst);
            for (int d = 0; d < HiddenSize; d++) dst[d] *= embedScale;
        }
        StoreHiddenLayer(stacked, x, seqLen, layerIdx: 0, numOutLayers);

        // Precompute left-padded position_ids: attention_mask.cumsum(-1) - 1, clamped >= 0
        // (so <bos> starts at position 0 matching Hugging Face transformers Gemma 3)
        var posIds = new int[seqLen];
        int validRun = 0;
        for (int t = 0; t < seqLen; t++)
        {
            if (mask[t] != 0) validRun++;
            posIds[t] = Math.Max(0, validRun - 1);
        }

        // Precompute local & global RoPE cos/sin [seqLen, HeadDim/2]
        var (locCos, locSin) = BuildRope(posIds, HeadDim, LocalTheta, linearScale: 1.0);
        var (glbCos, glbSin) = BuildRope(posIds, HeadDim, GlobalTheta, linearScale: GlobalLinearScale);

        var hNorm = new float[checked(seqLen * HiddenSize)];
        var q = new float[checked(seqLen * NumQHeads * HeadDim)];
        var k = new float[checked(seqLen * NumKvHeads * HeadDim)];
        var v = new float[checked(seqLen * NumKvHeads * HeadDim)];
        var attnOut = new float[checked(seqLen * NumQHeads * HeadDim)];
        var projOut = new float[checked(seqLen * HiddenSize)];
        var gate = new float[checked(seqLen * IntermediateSize)];
        var up = new float[checked(seqLen * IntermediateSize)];
        var mlpOut = new float[checked(seqLen * HiddenSize)];
        float attnScale = 1f / MathF.Sqrt(HeadDim); // query_pre_attn_scalar = 256

        // 2. Opt-in GPU-resident 48-layer Q4_K streaming (FP32-input GEMM, avoids INT8 Q8_1 flips and FP16 overflow).
        // Default CUDA/HIP runs the visually verified hybrid Q4_K streaming path below (~2.7 s, cos > 0.999).
        if (IsQ4KCacheActive && _gpu != null && IsGpuResidentOptIn &&
            _fnGemmaNorm != IntPtr.Zero && _fnRopeSplit != IntPtr.Zero &&
            _fnGemmaAttn != IntPtr.Zero && _fnGemmaGeluMul != IntPtr.Zero && _fnVecAdd != IntPtr.Zero)
        {
            return EncodeQ4KGpuResident(x, mask, locCos, locSin, glbCos, glbSin, seqLen, attnScale);
        }
        if (IsQ4KCacheActive && IsMetalAccelerated)
        {
            return EncodeQ4KMetalResident(x, mask, locCos, locSin, glbCos, glbSin, seqLen, attnScale);
        }
        if (IsQ4KCacheActive && _gpu != null)
        {
            Gemma3LayerLayout layout = _slabLayout!;
            MediaGpuRuntime gpu = _gpu!;
            byte* slabBase = _slabBasePtr;
            int sb = _slabBytes;

            nuint hBytes = (nuint)(hNorm.Length * sizeof(float));
            nuint qBytes = (nuint)(q.Length * sizeof(float));
            nuint kvBytes = (nuint)(k.Length * sizeof(float));
            nuint mBytes = (nuint)(gate.Length * sizeof(float));
            IntPtr dH = gpu.AllocateDevice(hBytes);
            IntPtr dQ = gpu.AllocateDevice(qBytes);
            IntPtr dK = gpu.AllocateDevice(kvBytes);
            IntPtr dV = gpu.AllocateDevice(kvBytes);
            IntPtr dAttn = gpu.AllocateDevice(qBytes);
            IntPtr dProj = gpu.AllocateDevice(hBytes);
            IntPtr dGate = gpu.AllocateDevice(mBytes);
            IntPtr dUp = gpu.AllocateDevice(mBytes);
            IntPtr dMlp = gpu.AllocateDevice(hBytes);
            var inNorm = new float[HiddenSize];
            var postAttnNorm = new float[HiddenSize];
            var preFfNorm = new float[HiddenSize];
            var postFfNorm = new float[HiddenSize];
            var qNorm = new float[HeadDim];
            var kNorm = new float[HeadDim];
            float[] finalNorm = _store.ReadAsFloat32Array("language_model.model.norm.weight");

            try
            {
                using var streamer = new AsyncBlockStreamer(gpu, (nuint)sb, usePinnedStaging: true);
                streamer.StreamBlocks(
                    NumLayers,
                    l => ((IntPtr)(slabBase + (long)l * sb), (nuint)sb),
                    (l, dSlab, stream) =>
                    {
                        byte* hostSlab = slabBase + (long)l * sb;
                        new ReadOnlySpan<float>(hostSlab + layout.InNormOff, HiddenSize).CopyTo(inNorm);
                        new ReadOnlySpan<float>(hostSlab + layout.PostAttnNormOff, HiddenSize).CopyTo(postAttnNorm);
                        new ReadOnlySpan<float>(hostSlab + layout.PreFfNormOff, HiddenSize).CopyTo(preFfNorm);
                        new ReadOnlySpan<float>(hostSlab + layout.PostFfNormOff, HiddenSize).CopyTo(postFfNorm);
                        new ReadOnlySpan<float>(hostSlab + layout.QNormOff, HeadDim).CopyTo(qNorm);
                        new ReadOnlySpan<float>(hostSlab + layout.KNormOff, HeadDim).CopyTo(kNorm);

                        bool isGlobal = ((l + 1) % SlidingWindowPattern) == 0;
                        float[] rCos = isGlobal ? glbCos : locCos;
                        float[] rSin = isGlobal ? glbSin : locSin;

                        GemmaRmsNorm(x, inNorm, hNorm, seqLen, HiddenSize);
                        fixed (float* pH = hNorm) fixed (float* pQ = q) fixed (float* pK = k) fixed (float* pV = v)
                        {
                            gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dH, (IntPtr)pH, hBytes, stream), "HtoD(g3 hNorm)");
                            gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.QOff, IntPtr.Zero, dH, dQ, HiddenSize, NumQHeads * HeadDim, seqLen, stream: stream, allowMmaQ8: true);
                            gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.KOff, IntPtr.Zero, dH, dK, HiddenSize, NumKvHeads * HeadDim, seqLen, stream: stream, allowMmaQ8: true);
                            gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.VOff, IntPtr.Zero, dH, dV, HiddenSize, NumKvHeads * HeadDim, seqLen, stream: stream, allowMmaQ8: true);
                            gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "Sync(g3 qkv)");
                            gpu.CopyToHost((IntPtr)pQ, dQ, qBytes);
                            gpu.CopyToHost((IntPtr)pK, dK, kvBytes);
                            gpu.CopyToHost((IntPtr)pV, dV, kvBytes);
                        }

                        GemmaHeadRmsNormInPlace(q, qNorm, seqLen, NumQHeads, HeadDim);
                        GemmaHeadRmsNormInPlace(k, kNorm, seqLen, NumKvHeads, HeadDim);
                        ApplyRopeHalfInPlace(q, rCos, rSin, seqLen, NumQHeads, HeadDim);
                        ApplyRopeHalfInPlace(k, rCos, rSin, seqLen, NumKvHeads, HeadDim);
                        CausalGqaAttention(q, k, v, attnOut, mask, seqLen, attnScale, isGlobal ? seqLen : SlidingWindow);

                        fixed (float* pA = attnOut) fixed (float* pP = projOut)
                        {
                            gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dAttn, (IntPtr)pA, qBytes, stream), "HtoD(g3 attn)");
                            gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.OOff, IntPtr.Zero, dAttn, dProj, NumQHeads * HeadDim, HiddenSize, seqLen, stream: stream, allowMmaQ8: true);
                            gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "Sync(g3 o_proj)");
                            gpu.CopyToHost((IntPtr)pP, dProj, hBytes);
                        }

                        GemmaRmsNormInPlace(projOut, postAttnNorm, seqLen, HiddenSize);
                        AddInPlaceSimd(x, projOut);

                        GemmaRmsNorm(x, preFfNorm, hNorm, seqLen, HiddenSize);
                        fixed (float* pH = hNorm) fixed (float* pG = gate) fixed (float* pU = up)
                        {
                            gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dH, (IntPtr)pH, hBytes, stream), "HtoD(g3 preFf)");
                            gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.GateOff, IntPtr.Zero, dH, dGate, HiddenSize, IntermediateSize, seqLen, stream: stream, allowMmaQ8: true);
                            gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.UpOff, IntPtr.Zero, dH, dUp, HiddenSize, IntermediateSize, seqLen, stream: stream, allowMmaQ8: true);
                            gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "Sync(g3 gate/up)");
                            gpu.CopyToHost((IntPtr)pG, dGate, mBytes);
                            gpu.CopyToHost((IntPtr)pU, dUp, mBytes);
                        }

                        GeluMulInPlaceParallel(gate, up);

                        fixed (float* pG = gate) fixed (float* pM = mlpOut)
                        {
                            gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dGate, (IntPtr)pG, mBytes, stream), "HtoD(g3 act)");
                            gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.DownOff, IntPtr.Zero, dGate, dMlp, IntermediateSize, HiddenSize, seqLen, stream: stream, allowMmaQ8: true);
                            gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "Sync(g3 down)");
                            gpu.CopyToHost((IntPtr)pM, dMlp, hBytes);
                        }

                        GemmaRmsNormInPlace(mlpOut, postFfNorm, seqLen, HiddenSize);
                        AddInPlaceSimd(x, mlpOut);

                        if (l < NumLayers - 1)
                        {
                            StoreHiddenLayer(stacked, x, seqLen, layerIdx: l + 1, numOutLayers);
                        }
                        else
                        {
                            GemmaRmsNorm(x, finalNorm, hNorm, seqLen, HiddenSize);
                            StoreHiddenLayer(stacked, hNorm, seqLen, layerIdx: NumLayers, numOutLayers);
                        }
                    });
                return (stacked, mask);
            }
            finally
            {
                gpu.FreeDevice(dH); gpu.FreeDevice(dQ); gpu.FreeDevice(dK); gpu.FreeDevice(dV);
                gpu.FreeDevice(dAttn); gpu.FreeDevice(dProj); gpu.FreeDevice(dGate);
                gpu.FreeDevice(dUp); gpu.FreeDevice(dMlp);
            }
        }

        // 2b. Fallback: stream all 48 Gemma 3 layers directly from BF16/F32 mmap
        for (int l = 0; l < NumLayers; l++)
        {
            string p = $"language_model.model.layers.{l}.";
            bool isGlobal = ((l + 1) % SlidingWindowPattern) == 0;
            float[] rCos = isGlobal ? glbCos : locCos;
            float[] rSin = isGlobal ? glbSin : locSin;

            float[] inNorm = _store.ReadAsFloat32Array(p + "input_layernorm.weight");
            GemmaRmsNorm(x, inNorm, hNorm, seqLen, HiddenSize);

            LinearFromStore(p + "self_attn.q_proj.weight", hNorm, q, HiddenSize, NumQHeads * HeadDim, seqLen);
            LinearFromStore(p + "self_attn.k_proj.weight", hNorm, k, HiddenSize, NumKvHeads * HeadDim, seqLen);
            LinearFromStore(p + "self_attn.v_proj.weight", hNorm, v, HiddenSize, NumKvHeads * HeadDim, seqLen);

            float[] qNorm = _store.ReadAsFloat32Array(p + "self_attn.q_norm.weight");
            float[] kNorm = _store.ReadAsFloat32Array(p + "self_attn.k_norm.weight");
            GemmaHeadRmsNormInPlace(q, qNorm, seqLen, NumQHeads, HeadDim);
            GemmaHeadRmsNormInPlace(k, kNorm, seqLen, NumKvHeads, HeadDim);

            ApplyRopeHalfInPlace(q, rCos, rSin, seqLen, NumQHeads, HeadDim);
            ApplyRopeHalfInPlace(k, rCos, rSin, seqLen, NumKvHeads, HeadDim);

            CausalGqaAttention(q, k, v, attnOut, mask, seqLen, attnScale, isGlobal ? seqLen : SlidingWindow);
            LinearFromStore(p + "self_attn.o_proj.weight", attnOut, projOut, NumQHeads * HeadDim, HiddenSize, seqLen);

            float[] postAttnNorm = _store.ReadAsFloat32Array(p + "post_attention_layernorm.weight");
            GemmaRmsNormInPlace(projOut, postAttnNorm, seqLen, HiddenSize);
            for (int i = 0; i < x.Length; i++) x[i] += projOut[i];

            float[] preFfNorm = _store.ReadAsFloat32Array(p + "pre_feedforward_layernorm.weight");
            GemmaRmsNorm(x, preFfNorm, hNorm, seqLen, HiddenSize);

            LinearFromStore(p + "mlp.gate_proj.weight", hNorm, gate, HiddenSize, IntermediateSize, seqLen);
            LinearFromStore(p + "mlp.up_proj.weight", hNorm, up, HiddenSize, IntermediateSize, seqLen);
            for (int i = 0; i < gate.Length; i++)
            {
                float g = gate[i];
                float gelu = 0.5f * g * (1f + MathF.Tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
                gate[i] = gelu * up[i];
            }
            LinearFromStore(p + "mlp.down_proj.weight", gate, mlpOut, IntermediateSize, HiddenSize, seqLen);

            float[] postFfNorm = _store.ReadAsFloat32Array(p + "post_feedforward_layernorm.weight");
            GemmaRmsNormInPlace(mlpOut, postFfNorm, seqLen, HiddenSize);
            for (int i = 0; i < x.Length; i++) x[i] += mlpOut[i];

            if (l < NumLayers - 1)
            {
                StoreHiddenLayer(stacked, x, seqLen, layerIdx: l + 1, numOutLayers);
            }
            else
            {
                float[] finalNorm = _store.ReadAsFloat32Array("language_model.model.norm.weight");
                GemmaRmsNorm(x, finalNorm, hNorm, seqLen, HiddenSize);
                StoreHiddenLayer(stacked, hNorm, seqLen, layerIdx: NumLayers, numOutLayers);
            }
        }

        return (stacked, mask);
    }

    private void LinearFromStore(string key, float[] x, float[] y, int cols, int rows, int tokens)
    {
        if (!_store.TryGetTensor(key, out SafetensorsTensorInfo info, out byte* wPtr))
            throw new InvalidDataException($"Missing Gemma 3 tensor '{key}'.");

        bool isBf16 = string.Equals(info.Dtype, "BF16", StringComparison.Ordinal);
        bool isF32 = string.Equals(info.Dtype, "F32", StringComparison.Ordinal);
        if (_gpu != null && (isBf16 || isF32))
        {
            nuint wBytes = (nuint)((long)rows * cols * (isBf16 ? 2L : 4L));
            nuint xBytes = (nuint)((long)tokens * cols * sizeof(float));
            nuint yBytes = (nuint)((long)tokens * rows * sizeof(float));
            IntPtr dW = _gpu.AllocateDevice(wBytes);
            IntPtr dX = _gpu.AllocateDevice(xBytes);
            IntPtr dY = _gpu.AllocateDevice(yBytes);
            try
            {
                fixed (float* pX = x) fixed (float* pY = y)
                {
                    _gpu.CopyToDevice(dW, (IntPtr)wPtr, wBytes);
                    _gpu.CopyToDevice(dX, (IntPtr)pX, xBytes);
                    _gpu.LaunchMatMulBatch(isBf16 ? GgufType.BF16 : GgufType.F32, dW, IntPtr.Zero, dX, dY, cols, rows, tokens, allowMmaQ8: false, allowWmma: false);
                    _gpu.Driver.Synchronize();
                    _gpu.CopyToHost((IntPtr)pY, dY, yBytes);
                }
                return;
            }
            finally
            {
                _gpu.FreeDevice(dW); _gpu.FreeDevice(dX); _gpu.FreeDevice(dY);
            }
        }

        var dtype = info.Dtype;
        byte* ptr = wPtr;
        Parallel.For(0, rows, r =>
        {
            if (string.Equals(dtype, "BF16", StringComparison.Ordinal))
            {
                ushort* wr = (ushort*)ptr + (long)r * cols;
                for (int t = 0; t < tokens; t++)
                {
                    int xOff = t * cols;
                    float sum = 0f;
                    for (int c = 0; c < cols; c++)
                        sum += x[xOff + c] * BitConverter.UInt32BitsToSingle((uint)wr[c] << 16);
                    y[t * rows + r] = sum;
                }
            }
            else
            {
                float* wr = (float*)ptr + (long)r * cols;
                for (int t = 0; t < tokens; t++)
                {
                    int xOff = t * cols;
                    float sum = 0f;
                    for (int c = 0; c < cols; c++)
                        sum += x[xOff + c] * wr[c];
                    y[t * rows + r] = sum;
                }
            }
        });
    }

    private static void GeluMulInPlaceParallel(float[] gate, float[] up)
    {
        int len = gate.Length;
        int chunk = Math.Max(4096, len / Math.Max(1, Environment.ProcessorCount * 2));
        Parallel.For(0, (len + chunk - 1) / chunk, ci =>
        {
            int start = ci * chunk;
            int end = Math.Min(len, start + chunk);
            for (int i = start; i < end; i++)
            {
                float g = gate[i];
                float gelu = 0.5f * g * (1f + MathF.Tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
                gate[i] = gelu * up[i];
            }
        });
    }

    private static void AddInPlaceSimd(float[] dst, float[] src)
    {
        int len = dst.Length;
        int vw = System.Numerics.Vector<float>.Count;
        int simdEnd = len - (len % vw);
        int i = 0;
        for (; i < simdEnd; i += vw)
        {
            var v = System.Numerics.Vector.LoadUnsafe(ref dst[0], (nuint)i)
                  + System.Numerics.Vector.LoadUnsafe(ref src[0], (nuint)i);
            v.CopyTo(dst.AsSpan(i, vw));
        }
        for (; i < len; i++) dst[i] += src[i];
    }

    private static void StoreHiddenLayer(float[] stacked, float[] layer, int seqLen, int layerIdx, int numLayers)
    {
        int packedDim = HiddenSize * numLayers;
        Parallel.For(0, seqLen, t =>
        {
            int srcBase = t * HiddenSize;
            int dstBase = t * packedDim + layerIdx;
            for (int d = 0; d < HiddenSize; d++)
                stacked[dstBase + d * numLayers] = layer[srcBase + d];
        });
    }

    private static void GemmaRmsNorm(float[] src, float[] w, float[] dst, int tokens, int dim)
    {
        Parallel.For(0, tokens, t =>
        {
            int b = t * dim;
            double sumSq = 0;
            for (int i = 0; i < dim; i++) { float v = src[b + i]; sumSq += (double)v * v; }
            float inv = 1f / MathF.Sqrt((float)(sumSq / dim) + RmsEps);
            for (int i = 0; i < dim; i++) dst[b + i] = src[b + i] * inv * (1f + w[i]);
        });
    }

    private static void GemmaRmsNormInPlace(float[] x, float[] w, int tokens, int dim) => GemmaRmsNorm(x, w, x, tokens, dim);

    private static void GemmaHeadRmsNormInPlace(float[] x, float[] w, int tokens, int heads, int headDim)
    {
        Parallel.For(0, tokens, t =>
        {
            for (int h = 0; h < heads; h++)
            {
                int b = (t * heads + h) * headDim;
                double sumSq = 0;
                for (int i = 0; i < headDim; i++) { float v = x[b + i]; sumSq += (double)v * v; }
                float inv = 1f / MathF.Sqrt((float)(sumSq / headDim) + RmsEps);
                for (int i = 0; i < headDim; i++) x[b + i] = x[b + i] * inv * (1f + w[i]);
            }
        });
    }

    private static (float[] Cos, float[] Sin) BuildRope(int[] posIds, int headDim, double theta, double linearScale)
    {
        int seqLen = posIds.Length;
        int half = headDim / 2;
        var cos = new float[seqLen * half];
        var sin = new float[seqLen * half];
        for (int t = 0; t < seqLen; t++)
        {
            double pos = posIds[t] / linearScale;
            for (int i = 0; i < half; i++)
            {
                double invFreq = 1.0 / Math.Pow(theta, (double)(2 * i) / headDim);
                double ang = pos * invFreq;
                cos[t * half + i] = (float)Math.Cos(ang);
                sin[t * half + i] = (float)Math.Sin(ang);
            }
        }
        return (cos, sin);
    }

    private static void ApplyRopeHalfInPlace(float[] x, float[] cos, float[] sin, int tokens, int heads, int headDim)
    {
        int half = headDim / 2;
        Parallel.For(0, tokens, t =>
        {
            int cb = t * half;
            for (int h = 0; h < heads; h++)
            {
                int b = (t * heads + h) * headDim;
                for (int i = 0; i < half; i++)
                {
                    float x0 = x[b + i];
                    float x1 = x[b + half + i];
                    float c = cos[cb + i];
                    float s = sin[cb + i];
                    x[b + i] = x0 * c - x1 * s;
                    x[b + half + i] = x1 * c + x0 * s;
                }
            }
        });
    }

    private static void CausalGqaAttention(float[] q, float[] k, float[] v, float[] output, int[] mask, int seqLen, float scale, int window)
    {
        int ratio = NumQHeads / NumKvHeads;
        Parallel.For(0, NumQHeads, h =>
        {
            int kvH = h / ratio;
            var scores = new float[seqLen];
            for (int tq = 0; tq < seqLen; tq++)
            {
                int qBase = (tq * NumQHeads + h) * HeadDim;
                int tkStart = Math.Max(0, tq - window + 1);
                float maxS = float.NegativeInfinity;
                for (int tk = tkStart; tk <= tq; tk++)
                {
                    if (mask[tk] == 0) { scores[tk] = float.NegativeInfinity; continue; }
                    int kBase = (tk * NumKvHeads + kvH) * HeadDim;
                    float dot = 0f;
                    for (int d = 0; d < HeadDim; d++) dot += q[qBase + d] * k[kBase + d];
                    float s = dot * scale;
                    scores[tk] = s;
                    if (s > maxS) maxS = s;
                }
                if (!float.IsFinite(maxS))
                {
                    for (int d = 0; d < HeadDim; d++) output[qBase + d] = 0f;
                    continue;
                }
                float sum = 0f;
                for (int tk = tkStart; tk <= tq; tk++)
                {
                    if (mask[tk] == 0) { scores[tk] = 0f; continue; }
                    float e = MathF.Exp(scores[tk] - maxS);
                    scores[tk] = e;
                    sum += e;
                }
                float inv = 1f / Math.Max(1e-12f, sum);
                for (int d = 0; d < HeadDim; d++) output[qBase + d] = 0f;
                for (int tk = tkStart; tk <= tq; tk++)
                {
                    float w = scores[tk] * inv;
                    if (w == 0f) continue;
                    int vBase = (tk * NumKvHeads + kvH) * HeadDim;
                    for (int d = 0; d < HeadDim; d++) output[qBase + d] += w * v[vBase + d];
                }
            }
        });
    }

    private (float[] HiddenStates, int[] AttentionMask) EncodeQ4KGpuResident(
        float[] xInit, int[] mask,
        float[] locCos, float[] locSin,
        float[] glbCos, float[] glbSin,
        int seqLen, float attnScale)
    {
        Gemma3LayerLayout layout = _slabLayout!;
        MediaGpuRuntime gpu = _gpu!;
        byte* slabBase = _slabBasePtr;
        int sb = _slabBytes;
        int numOutLayers = NumLayers + 1;

        nuint hBytes = (nuint)((long)seqLen * HiddenSize * sizeof(float));
        nuint qBytes = (nuint)((long)seqLen * NumQHeads * HeadDim * sizeof(float));
        nuint kvBytes = (nuint)((long)seqLen * NumKvHeads * HeadDim * sizeof(float));
        nuint mBytes = (nuint)((long)seqLen * IntermediateSize * sizeof(float));
        nuint rBytes = (nuint)((long)locCos.Length * sizeof(float));
        nuint maskBytes = (nuint)((long)seqLen * sizeof(int));
        nuint stackedBytes = (nuint)((long)numOutLayers * seqLen * HiddenSize * sizeof(float));

        IntPtr dX = gpu.AllocateDevice(hBytes);
        IntPtr dH = gpu.AllocateDevice(hBytes);
        IntPtr dQ = gpu.AllocateDevice(qBytes);
        IntPtr dK = gpu.AllocateDevice(kvBytes);
        IntPtr dV = gpu.AllocateDevice(kvBytes);
        IntPtr dAttn = gpu.AllocateDevice(qBytes);
        IntPtr dProj = gpu.AllocateDevice(hBytes);
        IntPtr dGate = gpu.AllocateDevice(mBytes);
        IntPtr dUp = gpu.AllocateDevice(mBytes);
        IntPtr dMlp = gpu.AllocateDevice(hBytes);
        IntPtr dMask = gpu.AllocateDevice(maskBytes);
        IntPtr dLocC = gpu.AllocateDevice(rBytes);
        IntPtr dLocS = gpu.AllocateDevice(rBytes);
        IntPtr dGlbC = gpu.AllocateDevice(rBytes);
        IntPtr dGlbS = gpu.AllocateDevice(rBytes);
        IntPtr dFinalNorm = gpu.AllocateDevice((nuint)(HiddenSize * sizeof(float)));
        IntPtr dStacked = gpu.AllocateDevice(stackedBytes);

        float[] finalNorm = _store.ReadAsFloat32Array("language_model.model.norm.weight");
        fixed (float* px = xInit) gpu.CopyToDevice(dX, (IntPtr)px, hBytes);
        fixed (int* pm = mask) gpu.CopyToDevice(dMask, (IntPtr)pm, maskBytes);
        fixed (float* plc = locCos) gpu.CopyToDevice(dLocC, (IntPtr)plc, rBytes);
        fixed (float* pls = locSin) gpu.CopyToDevice(dLocS, (IntPtr)pls, rBytes);
        fixed (float* pgc = glbCos) gpu.CopyToDevice(dGlbC, (IntPtr)pgc, rBytes);
        fixed (float* pgs = glbSin) gpu.CopyToDevice(dGlbS, (IntPtr)pgs, rBytes);
        fixed (float* pfn = finalNorm) gpu.CopyToDevice(dFinalNorm, (IntPtr)pfn, (nuint)(HiddenSize * sizeof(float)));
        gpu.CopyDeviceToDevice(dStacked, dX, hBytes, "DtoD(g3 layer0)");

        try
        {
            using var streamer = new AsyncBlockStreamer(gpu, (nuint)sb, usePinnedStaging: true);

            streamer.StreamBlocks(
                NumLayers,
                l => ((IntPtr)(slabBase + (long)l * sb), (nuint)sb),
                (l, dSlab, stream) =>
                {
                    bool isGlobal = ((l + 1) % SlidingWindowPattern) == 0;
                    IntPtr dRC = isGlobal ? dGlbC : dLocC;
                    IntPtr dRS = isGlobal ? dGlbS : dLocS;
                    int window = isGlobal ? seqLen : SlidingWindow;

                    // Disable both INT8 Q8_1 (mma_q8) and FP16 WMMA (gemm_q4_k_mma) for Gemma 3 12B:
                    // massive activation outliers (21k at layer 0 -> 1.5M at layer 47) amplify INT8 rounding
                    // flips across 48 layers and overflow FP16 (max 65,504). Pure FP32-input gemm_q4_k_batch stays safe.
                    LaunchGemmaRmsNorm(gpu, stream, dX, dSlab + layout.InNormOff, dH, seqLen, HiddenSize);
                    gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.QOff, IntPtr.Zero, dH, dQ, HiddenSize, NumQHeads * HeadDim, seqLen, stream: stream, allowMmaQ8: false, allowWmma: false);
                    gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.KOff, IntPtr.Zero, dH, dK, HiddenSize, NumKvHeads * HeadDim, seqLen, stream: stream, allowMmaQ8: false, allowWmma: false);
                    gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.VOff, IntPtr.Zero, dH, dV, HiddenSize, NumKvHeads * HeadDim, seqLen, stream: stream, allowMmaQ8: false, allowWmma: false);

                    LaunchGemmaRmsNorm(gpu, stream, dQ, dSlab + layout.QNormOff, dQ, seqLen * NumQHeads, HeadDim);
                    LaunchGemmaRmsNorm(gpu, stream, dK, dSlab + layout.KNormOff, dK, seqLen * NumKvHeads, HeadDim);
                    LaunchGemmaRopeSplit(gpu, stream, dQ, dRC, dRS, seqLen, NumQHeads, HeadDim);
                    LaunchGemmaRopeSplit(gpu, stream, dK, dRC, dRS, seqLen, NumKvHeads, HeadDim);
                    LaunchGemmaAttn(gpu, stream, dQ, dK, dV, dMask, dAttn, seqLen, attnScale, window);

                    gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.OOff, IntPtr.Zero, dAttn, dProj, NumQHeads * HeadDim, HiddenSize, seqLen, stream: stream, allowMmaQ8: false, allowWmma: false);
                    LaunchGemmaRmsNorm(gpu, stream, dProj, dSlab + layout.PostAttnNormOff, dProj, seqLen, HiddenSize);
                    LaunchGemmaVecAdd(gpu, stream, dX, dProj, seqLen * HiddenSize);

                    LaunchGemmaRmsNorm(gpu, stream, dX, dSlab + layout.PreFfNormOff, dH, seqLen, HiddenSize);
                    gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.GateOff, IntPtr.Zero, dH, dGate, HiddenSize, IntermediateSize, seqLen, stream: stream, allowMmaQ8: false, allowWmma: false);
                    gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.UpOff, IntPtr.Zero, dH, dUp, HiddenSize, IntermediateSize, seqLen, stream: stream, allowMmaQ8: false, allowWmma: false);
                    LaunchGemmaGeluMul(gpu, stream, dGate, dUp, seqLen * IntermediateSize);
                    gpu.LaunchMatMulBatch(GgufType.Q4_K, dSlab + layout.DownOff, IntPtr.Zero, dGate, dMlp, IntermediateSize, HiddenSize, seqLen, stream: stream, allowMmaQ8: false, allowWmma: false);
                    LaunchGemmaRmsNorm(gpu, stream, dMlp, dSlab + layout.PostFfNormOff, dMlp, seqLen, HiddenSize);
                    LaunchGemmaVecAdd(gpu, stream, dX, dMlp, seqLen * HiddenSize);

                    IntPtr dstLayer = dStacked + (nint)((long)(l + 1) * (long)hBytes);
                    if (l < NumLayers - 1)
                    {
                        gpu.Driver.Check(gpu.Driver.MemcpyDtoDAsync(dstLayer, dX, hBytes, stream), "DtoD(g3 layer)");
                    }
                    else
                    {
                        LaunchGemmaRmsNorm(gpu, stream, dX, dFinalNorm, dstLayer, seqLen, HiddenSize);
                    }
                });

            var byLayer = new float[checked(numOutLayers * seqLen * HiddenSize)];
            fixed (float* ps = byLayer) gpu.CopyToHost((IntPtr)ps, dStacked, stackedBytes);

            var stacked = new float[byLayer.Length];
            int packedDim = HiddenSize * numOutLayers;
            Parallel.For(0, seqLen, t =>
            {
                int dstTokBase = t * packedDim;
                for (int l = 0; l < numOutLayers; l++)
                {
                    int srcBase = (l * seqLen + t) * HiddenSize;
                    for (int d = 0; d < HiddenSize; d++)
                        stacked[dstTokBase + d * numOutLayers + l] = byLayer[srcBase + d];
                }
            });
            return (stacked, mask);
        }
        finally
        {
            gpu.FreeDevice(dX); gpu.FreeDevice(dH);
            gpu.FreeDevice(dQ); gpu.FreeDevice(dK); gpu.FreeDevice(dV);
            gpu.FreeDevice(dAttn); gpu.FreeDevice(dProj);
            gpu.FreeDevice(dGate); gpu.FreeDevice(dUp); gpu.FreeDevice(dMlp);
            gpu.FreeDevice(dMask); gpu.FreeDevice(dLocC); gpu.FreeDevice(dLocS);
            gpu.FreeDevice(dGlbC); gpu.FreeDevice(dGlbS);
            gpu.FreeDevice(dFinalNorm); gpu.FreeDevice(dStacked);
        }
    }

    private (float[] HiddenStates, int[] AttentionMask) EncodeQ4KMetalResident(
        float[] xInit, int[] mask,
        float[] locCos, float[] locSin,
        float[] glbCos, float[] glbSin,
        int seqLen, float attnScale)
    {
        MetalContext ctx = _metalCtx!;
        MetalInferenceKernels inf = _metalInf!;
        Ltx2MetalKernels ltx = _metalLtx!;
        Gemma3LayerLayout layout = _slabLayout!;
        byte* slabBase = _slabBasePtr;
        int sb = _slabBytes;
        int numOutLayers = NumLayers + 1;

        var sSlab0 = ctx.AllocateSlice((nuint)sb);
        var sSlab1 = ctx.AllocateSlice((nuint)sb);
        var sX = ctx.AllocateSlice((nuint)((long)seqLen * HiddenSize * sizeof(float)));
        var sH = ctx.AllocateSlice((nuint)((long)seqLen * HiddenSize * sizeof(float)));
        var sQ = ctx.AllocateSlice((nuint)((long)seqLen * NumQHeads * HeadDim * sizeof(float)));
        var sK = ctx.AllocateSlice((nuint)((long)seqLen * NumKvHeads * HeadDim * sizeof(float)));
        var sV = ctx.AllocateSlice((nuint)((long)seqLen * NumKvHeads * HeadDim * sizeof(float)));
        var sAttn = ctx.AllocateSlice((nuint)((long)seqLen * NumQHeads * HeadDim * sizeof(float)));
        var sProj = ctx.AllocateSlice((nuint)((long)seqLen * HiddenSize * sizeof(float)));
        var sGate = ctx.AllocateSlice((nuint)((long)seqLen * IntermediateSize * sizeof(float)));
        var sUp = ctx.AllocateSlice((nuint)((long)seqLen * IntermediateSize * sizeof(float)));
        var sMlp = ctx.AllocateSlice((nuint)((long)seqLen * HiddenSize * sizeof(float)));
        var sMask = ctx.AllocateSlice((nuint)((long)seqLen * sizeof(int)));
        var sLocC = ctx.AllocateSlice((nuint)((long)locCos.Length * sizeof(float)));
        var sLocS = ctx.AllocateSlice((nuint)((long)locSin.Length * sizeof(float)));
        var sGlbC = ctx.AllocateSlice((nuint)((long)glbCos.Length * sizeof(float)));
        var sGlbS = ctx.AllocateSlice((nuint)((long)glbSin.Length * sizeof(float)));
        var sFinalNorm = ctx.AllocateSlice((nuint)(HiddenSize * sizeof(float)));

        try
        {
            xInit.AsSpan().CopyTo(new Span<float>((void*)sX.ContentsPtr, xInit.Length));
            mask.AsSpan().CopyTo(new Span<int>((void*)sMask.ContentsPtr, mask.Length));
            locCos.AsSpan().CopyTo(new Span<float>((void*)sLocC.ContentsPtr, locCos.Length));
            locSin.AsSpan().CopyTo(new Span<float>((void*)sLocS.ContentsPtr, locSin.Length));
            glbCos.AsSpan().CopyTo(new Span<float>((void*)sGlbC.ContentsPtr, glbCos.Length));
            glbSin.AsSpan().CopyTo(new Span<float>((void*)sGlbS.ContentsPtr, glbSin.Length));
            float[] finalNorm = _store.ReadAsFloat32Array("language_model.model.norm.weight");
            finalNorm.AsSpan().CopyTo(new Span<float>((void*)sFinalNorm.ContentsPtr, HiddenSize));

            var stacked = new float[checked(seqLen * HiddenSize * numOutLayers)];
            StoreHiddenLayer(stacked, xInit, seqLen, 0, numOutLayers);
            var layerHost = new float[seqLen * HiddenSize];

            for (int l = 0; l < NumLayers; l++)
            {
                var curSlab = (l & 1) == 0 ? sSlab0 : sSlab1;
                Buffer.MemoryCopy(slabBase + (long)l * sb, (void*)curSlab.ContentsPtr, sb, sb);
                bool isGlobal = ((l + 1) % SlidingWindowPattern) == 0;
                var sRC = isGlobal ? sGlbC : sLocC;
                var sRS = isGlobal ? sGlbS : sLocS;
                int window = isGlobal ? seqLen : SlidingWindow;

                ctx.BeginBatch();
                try
                {
                    // Keep Gemma 3 12B activations in FP32 on Metal (avoid FP16 overflow on >65,504 outliers)
                    ltx.GemmaRmsNorm(sX, curSlab.SubSlice((nuint)layout.InNormOff, (nuint)(HiddenSize * 4)), sH, seqLen, HiddenSize, RmsEps);
                    inf.LinearGemm(GgufType.Q4_K, curSlab.SubSlice((nuint)layout.QOff, (nuint)layout.QBytes), sH, ctx.DummySlice, sQ, (uint)seqLen, NumQHeads * HeadDim, HiddenSize, useFp16TensorCore: false);
                    inf.LinearGemm(GgufType.Q4_K, curSlab.SubSlice((nuint)layout.KOff, (nuint)layout.KBytes), sH, ctx.DummySlice, sK, (uint)seqLen, NumKvHeads * HeadDim, HiddenSize, useFp16TensorCore: false);
                    inf.LinearGemm(GgufType.Q4_K, curSlab.SubSlice((nuint)layout.VOff, (nuint)layout.VBytes), sH, ctx.DummySlice, sV, (uint)seqLen, NumKvHeads * HeadDim, HiddenSize, useFp16TensorCore: false);

                    ltx.GemmaRmsNorm(sQ, curSlab.SubSlice((nuint)layout.QNormOff, (nuint)(HeadDim * 4)), sQ, seqLen * NumQHeads, HeadDim, RmsEps);
                    ltx.GemmaRmsNorm(sK, curSlab.SubSlice((nuint)layout.KNormOff, (nuint)(HeadDim * 4)), sK, seqLen * NumKvHeads, HeadDim, RmsEps);
                    ltx.RopeSplit(sQ, sRC, sRS, seqLen, NumQHeads, HeadDim);
                    ltx.RopeSplit(sK, sRC, sRS, seqLen, NumKvHeads, HeadDim);
                    ltx.GemmaCausalGqaAttn(sQ, sK, sV, sMask, sAttn, seqLen, NumQHeads, NumKvHeads, HeadDim, attnScale, window);

                    inf.LinearGemm(GgufType.Q4_K, curSlab.SubSlice((nuint)layout.OOff, (nuint)layout.OBytes), sAttn, ctx.DummySlice, sProj, (uint)seqLen, HiddenSize, NumQHeads * HeadDim, useFp16TensorCore: false);
                    ltx.GemmaRmsNorm(sProj, curSlab.SubSlice((nuint)layout.PostAttnNormOff, (nuint)(HiddenSize * 4)), sProj, seqLen, HiddenSize, RmsEps);
                    ltx.VecAdd(sX, sProj, seqLen * HiddenSize);

                    ltx.GemmaRmsNorm(sX, curSlab.SubSlice((nuint)layout.PreFfNormOff, (nuint)(HiddenSize * 4)), sH, seqLen, HiddenSize, RmsEps);
                    inf.LinearGemm(GgufType.Q4_K, curSlab.SubSlice((nuint)layout.GateOff, (nuint)layout.GateBytes), sH, ctx.DummySlice, sGate, (uint)seqLen, IntermediateSize, HiddenSize, useFp16TensorCore: false);
                    inf.LinearGemm(GgufType.Q4_K, curSlab.SubSlice((nuint)layout.UpOff, (nuint)layout.UpBytes), sH, ctx.DummySlice, sUp, (uint)seqLen, IntermediateSize, HiddenSize, useFp16TensorCore: false);
                    ltx.GemmaGeluMul(sGate, sUp, seqLen * IntermediateSize);
                    inf.LinearGemm(GgufType.Q4_K, curSlab.SubSlice((nuint)layout.DownOff, (nuint)layout.DownBytes), sGate, ctx.DummySlice, sMlp, (uint)seqLen, HiddenSize, IntermediateSize, useFp16TensorCore: false);
                    ltx.GemmaRmsNorm(sMlp, curSlab.SubSlice((nuint)layout.PostFfNormOff, (nuint)(HiddenSize * 4)), sMlp, seqLen, HiddenSize, RmsEps);
                    ltx.VecAdd(sX, sMlp, seqLen * HiddenSize);

                    if (l == NumLayers - 1)
                        ltx.GemmaRmsNorm(sX, sFinalNorm, sH, seqLen, HiddenSize, RmsEps);

                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }

                IntPtr srcPtr = l == NumLayers - 1 ? sH.ContentsPtr : sX.ContentsPtr;
                new Span<float>((void*)srcPtr, layerHost.Length).CopyTo(layerHost);
                StoreHiddenLayer(stacked, layerHost, seqLen, l + 1, numOutLayers);
            }
            return (stacked, mask);
        }
        finally
        {
            ctx.FreeDevice(sSlab0.ContentsPtr); ctx.FreeDevice(sSlab1.ContentsPtr);
            ctx.FreeDevice(sX.ContentsPtr); ctx.FreeDevice(sH.ContentsPtr);
            ctx.FreeDevice(sQ.ContentsPtr); ctx.FreeDevice(sK.ContentsPtr); ctx.FreeDevice(sV.ContentsPtr);
            ctx.FreeDevice(sAttn.ContentsPtr); ctx.FreeDevice(sProj.ContentsPtr);
            ctx.FreeDevice(sGate.ContentsPtr); ctx.FreeDevice(sUp.ContentsPtr); ctx.FreeDevice(sMlp.ContentsPtr);
            ctx.FreeDevice(sMask.ContentsPtr); ctx.FreeDevice(sLocC.ContentsPtr); ctx.FreeDevice(sLocS.ContentsPtr);
            ctx.FreeDevice(sGlbC.ContentsPtr); ctx.FreeDevice(sGlbS.ContentsPtr); ctx.FreeDevice(sFinalNorm.ContentsPtr);
        }
    }

    private void LaunchGemmaRmsNorm(MediaGpuRuntime gpu, IntPtr stream, IntPtr dSrc, IntPtr dW, IntPtr dDst, int rows, int dim)
    {
        int rA = rows, dA = dim; float eA = RmsEps;
        void** a = stackalloc void*[6] { &dSrc, &dW, &dDst, &rA, &dA, &eA };
        gpu.LaunchKernel(_fnGemmaNorm, (uint)rows, 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "gemma_rmsnorm_f32");
    }

    private void LaunchGemmaRopeSplit(MediaGpuRuntime gpu, IntPtr stream, IntPtr dQk, IntPtr dCos, IntPtr dSin, int tokens, int heads, int headDim)
    {
        int tA = tokens, hA = heads, hdA = headDim;
        void** a = stackalloc void*[6] { &dQk, &dCos, &dSin, &tA, &hA, &hdA };
        gpu.LaunchKernel(_fnRopeSplit, (uint)tokens, (uint)heads, 1, (uint)Math.Min(128, Math.Max(1, headDim / 2)), 1, 1, 0, stream, (IntPtr)a, "rope_split_in_vram");
    }

    private void LaunchGemmaAttn(MediaGpuRuntime gpu, IntPtr stream, IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dMask, IntPtr dOut, int seqLen, float scale, int window)
    {
        int sA = seqLen, nqA = NumQHeads, nkvA = NumKvHeads, hdA = HeadDim, wA = window;
        float scA = scale;
        void** a = stackalloc void*[11] { &dQ, &dK, &dV, &dMask, &dOut, &sA, &nqA, &nkvA, &hdA, &scA, &wA };
        gpu.LaunchKernel(_fnGemmaAttn, NumQHeads, (uint)seqLen, 1, 128, 1, 1, 0, stream, (IntPtr)a, "gemma_causal_gqa_attn_f32");
    }

    private void LaunchGemmaGeluMul(MediaGpuRuntime gpu, IntPtr stream, IntPtr dGate, IntPtr dUp, int count)
    {
        int cA = count;
        void** a = stackalloc void*[3] { &dGate, &dUp, &cA };
        gpu.LaunchKernel(_fnGemmaGeluMul, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "gemma_gelu_mul_f32");
    }

    private void LaunchGemmaVecAdd(MediaGpuRuntime gpu, IntPtr stream, IntPtr dTarget, IntPtr dSrc, int count)
    {
        int cA = count;
        void** a = stackalloc void*[3] { &dTarget, &dSrc, &cA };
        gpu.LaunchKernel(_fnVecAdd, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)a, "vec_add_kernel");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_slabBasePtr != null && _slabAcc != null)
        {
            _slabAcc.SafeMemoryMappedViewHandle.ReleasePointer();
            _slabBasePtr = null;
        }
        _slabAcc?.Dispose();
        _slabMmf?.Dispose();
        _gpu?.Dispose();
        _metalLtx?.Dispose();
        _metalInf?.Dispose();
        _metalCtx?.Dispose();
        _store.Dispose();
    }
}
