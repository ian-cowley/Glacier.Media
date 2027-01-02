namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Media.Video.Ltx2;

/// <summary>
/// Configuration parameters for <see cref="WanInfiniteTalkDiT"/> (auto-populated from weights for 14B,
/// or customized directly for synthetic CPU-vs-GPU parity tests).
/// </summary>
public sealed record WanInfiniteTalkConfig
{
    public int Dim { get; init; } = 5120;
    public int FfnDim { get; init; } = 13824;
    public int NumHeads { get; init; } = 40;
    public int NumLayers { get; init; } = 40;
    public int InChannels { get; init; } = 36;
    public int OutChannels { get; init; } = 16;
    public int TextDim { get; init; } = 4096;
    public int TextLen { get; init; } = 512;
    public int ClipDim { get; init; } = 1280;
    public int ClipSeqLen { get; init; } = 257;
    public int FreqDim { get; init; } = 256;
    public int AudioWindow { get; init; } = 5;
    public int AudioVaeScale { get; init; } = 4;
    public int AudioLayers { get; init; } = 12;
    public int AudioChannels { get; init; } = 768;
    public int AudioMidDim { get; init; } = 512;
    public int AudioOutDim { get; init; } = 768;
    public int AudioContextTokens { get; init; } = 32;
    public int ClassRange { get; init; } = 24;
    public int ClassInterval { get; init; } = 4;
    public bool HasClipVision { get; init; } = true;
    public bool HasAudioCrossAttn { get; init; } = true;
    public int HeadDim => Dim / NumHeads;
    public int AudioSeqLenLatter => AudioWindow + AudioVaeScale - 1; // 8
}

/// <summary>
/// Pure .NET 10 Native AOT <c>MeiGen-AI/InfiniteTalk 14B</c> multi-speaker audio-driven Video DiT.
/// Composes three weight sources with zero Python:
/// <list type="number">
///   <item>Base <c>Wan2.1-I2V-14B-480P</c> GGUF (<c>Q4_K_M</c> / <c>Q5_K_M</c> / <c>Q6_K</c> / <c>Q8_0</c> / <c>F16</c>).</item>
///   <item>InfiniteTalk Multi-Speaker patch (<c>Wan2_1-InfiniteTalk-Multi_fp16.safetensors</c>) with L-RoPE <c>SingleStreamMutiAttention</c>.</item>
///   <item>Optional <c>LightX2V</c> rank-64 step/CFG distillation LoRA (<c>BF16</c>) with live tunable <see cref="SetLoraScale"/>.</item>
/// </list>
/// Supports double-buffered async PCIe block streaming with pinned host bounce buffers so the full 14B model
/// runs comfortably inside 8 GB (RTX 4060) and 12 GB (RTX 3060) VRAM without WDDM paging.
/// </summary>
public sealed unsafe partial class WanInfiniteTalkDiT : IDisposable
{
    public const int PatchH = 2;
    public const int PatchW = 2;
    public const int AudioSeqLenFirst = 5;
    public const int AudioSeqLenLatter = 8;
    public const int AudioLayers = 12;
    public const int AudioChannels = 768;

    public WanInfiniteTalkConfig Config { get; }
    public int Dim => Config.Dim;
    public int FfnDim => Config.FfnDim;
    public int NumHeads => Config.NumHeads;
    public int HeadDim => Config.HeadDim;
    public int NumLayers => Config.NumLayers;
    public int InChannels => Config.InChannels;
    public int OutChannels => Config.OutChannels;
    public int AudioContextTokens => Config.AudioContextTokens;
    public int AudioOutDim => Config.AudioOutDim;
    public float LoraScale => _loraScale;

    public bool IsGpuAccelerated => (_gpu != null && _gpuReady) || IsMetalAccelerated;
    public string ActiveBackend => (_gpu != null && _gpuReady) ? _gpu.ActiveBackend : (IsMetalAccelerated ? "Metal" : "Cpu");
    public string? GpuDeviceName => _gpu?.DeviceName ?? _metalCtx?.DeviceName;
    public ulong BlockSlotVramBytes { get; private set; }
    public long LastPcieWaitMs { get; private set; }
    public long LastComputeMs { get; private set; }
    public long TotalForwardMs { get; private set; }

    private GgufFile? _baseGguf;
    private ShardedSafetensorsStore? _infTalkStore;
    private ShardedSafetensorsStore? _loraStore;
    private float _loraScale;

    // Raw tensor descriptor (points either into mmap'd GGUF/safetensors or owned byte[] for synthetic tests)
    internal sealed class TensorRef
    {
        public GgufType QuantType;
        public byte* Ptr;
        public byte[]? OwnedBytes;
        public int ByteLength;
        public int OutC;
        public int InC;
        public byte* DataPtr() => OwnedBytes != null ? (byte*)Unsafe.AsPointer(ref OwnedBytes[0]) : Ptr;
    }

    internal sealed class LoraPair
    {
        public ushort[] DownF16 = Array.Empty<ushort>(); // [rank, inC]
        public ushort[] UpF16 = Array.Empty<ushort>();   // [outC, rank]
        public int Rank;
        public int InC;
        public int OutC;
        public float AlphaScale = 1.0f;
    }

    internal sealed class LinearDesc
    {
        public TensorRef Weight = null!;
        public float[] BaseBias = Array.Empty<float>();
        public float[]? DiffWeight;
        public float[]? DiffBias;
        public float[] EffectiveBias = Array.Empty<float>();
        public LoraPair? Lora;
    }

    internal sealed class NormDesc
    {
        public float[] BaseW = Array.Empty<float>();
        public float[]? DiffW;
        public float[] EffectiveW = Array.Empty<float>();
        public float[]? BaseB;
        public float[]? DiffB;
        public float[]? EffectiveB;
    }

    internal sealed class BlockDesc
    {
        public float[] Modulation = null!; // [6 * Dim]
        public float[]? DiffModulation;    // Optional Wan 2.2 LightX2V diff_m [6 * Dim]
        public float[] EffectiveModulation = null!;
        public LinearDesc SelfQ = null!, SelfK = null!, SelfV = null!, SelfO = null!;
        public NormDesc SelfNormQ = null!, SelfNormK = null!;
        public NormDesc Norm3 = null!;
        public LinearDesc CrossQ = null!, CrossK = null!, CrossV = null!, CrossO = null!;
        public LinearDesc? CrossKImg, CrossVImg;
        public NormDesc CrossNormQ = null!, CrossNormK = null!;
        public NormDesc? CrossNormKImg;
        public NormDesc? NormX;
        public LinearDesc? AudioQ, AudioKv, AudioProj;
        public LinearDesc Ffn0 = null!, Ffn2 = null!;
    }

    // Keep pinned handles if any owned arrays exist (synthetic tests)
    private readonly List<GCHandle> _pinnedHandles = new();

    // Global layers (executed on CPU: < 15 ms per forward pass, keeps VRAM lean!)
    private LinearDesc _patchEmbed = null!;
    private LinearDesc _textEmbed0 = null!, _textEmbed2 = null!;
    private LinearDesc _timeEmbed0 = null!, _timeEmbed2 = null!, _timeProj1 = null!;
    private NormDesc? _imgNorm0, _imgNorm4;
    private LinearDesc? _imgLin1, _imgLin3;
    private LinearDesc? _audioProj1, _audioProj1Vf, _audioProj2, _audioProj3;
    private NormDesc? _audioNorm;
    private float[] _headMod = null!;
    private float[]? _headDiffMod;
    private float[] _headModEffective = null!;
    private LinearDesc _headLin = null!;

    private readonly BlockDesc[] _blocks;

    // Lightweight caches across denoising steps
    private float[]? _cachedTxtRef;
    private float[]? _cachedTxtProj;
    private int _cachedTxtLen;
    private float[]? _cachedImgRef;
    private float[]? _cachedImgProj;
    private int _cachedImgLen;
    private readonly Dictionary<float[], (int LatentT, float[] Tokens)> _audioTokensCache = new(ReferenceEqualityComparer.Instance);

    private int _ropeF = -1, _ropeH = -1, _ropeW = -1;
    private float[] _ropeCos = Array.Empty<float>();
    private float[] _ropeSin = Array.Empty<float>();

    private bool _disposed;

    private WanInfiniteTalkDiT(
        WanInfiniteTalkConfig config,
        GgufFile? baseGguf,
        ShardedSafetensorsStore? infTalkStore,
        ShardedSafetensorsStore? loraStore,
        float loraScale,
        BlockDesc[] blocks)
    {
        Config = config;
        _baseGguf = baseGguf;
        _infTalkStore = infTalkStore;
        _loraStore = loraStore;
        _loraScale = loraScale;
        _blocks = blocks;
    }

    /// <summary>
    /// Opens a real <c>InfiniteTalk 14B</c> checkpoint from GGUF + InfiniteTalk FP16 safetensors + optional LightX2V BF16 LoRA.
    /// </summary>
    public static WanInfiniteTalkDiT Open(
        string baseGgufPath,
        string infiniteTalkSafetensorsPath,
        string? loraSafetensorsPath = null,
        float loraScale = 1.0f,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(infiniteTalkSafetensorsPath);
        return OpenCore(baseGgufPath, infiniteTalkSafetensorsPath, loraSafetensorsPath, loraScale, devicePreference);
    }

    /// <summary>
    /// Opens a standalone <c>Wan 2.1 / Wan 2.2 I2V 14B</c> checkpoint from GGUF + optional LightX2V BF16 LoRA.
    /// Automatically detects whether CLIP Vision conditioning (<c>img_emb.proj.1.weight</c>) is present.
    /// </summary>
    public static WanInfiniteTalkDiT OpenWanI2v(
        string baseGgufPath,
        string? loraSafetensorsPath = null,
        float loraScale = 1.0f,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
        => OpenCore(baseGgufPath, infiniteTalkSafetensorsPath: null, loraSafetensorsPath, loraScale, devicePreference);

    private static WanInfiniteTalkDiT OpenCore(
        string baseGgufPath,
        string? infiniteTalkSafetensorsPath,
        string? loraSafetensorsPath,
        float loraScale,
        MediaDevicePreference devicePreference)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseGgufPath);

        GgufFile? gguf = null;
        ShardedSafetensorsStore? infStore = null;
        ShardedSafetensorsStore? loraStore = null;
        try
        {
            gguf = GgufFile.Open(baseGgufPath);
            bool hasAudio = !string.IsNullOrWhiteSpace(infiniteTalkSafetensorsPath);
            if (hasAudio)
                infStore = ShardedSafetensorsStore.Open(infiniteTalkSafetensorsPath!);
            if (!string.IsNullOrWhiteSpace(loraSafetensorsPath))
                loraStore = ShardedSafetensorsStore.Open(loraSafetensorsPath);

            // Detect prefix (some safetensors wrap keys in "model.diffusion_model." or "diffusion_model.")
            string gPfx = gguf.Tensors.ContainsKey("blocks.0.self_attn.q.weight") ? string.Empty
                : gguf.Tensors.ContainsKey("model.diffusion_model.blocks.0.self_attn.q.weight") ? "model.diffusion_model."
                : throw new InvalidDataException($"Unrecognized Wan I2V GGUF layout in '{baseGgufPath}'.");

            string iPfx = string.Empty;
            if (infStore != null)
            {
                iPfx = infStore.Contains("blocks.0.audio_cross_attn.q_linear.weight") ? string.Empty
                    : infStore.Contains("model.diffusion_model.blocks.0.audio_cross_attn.q_linear.weight") ? "model.diffusion_model."
                    : throw new InvalidDataException($"Unrecognized InfiniteTalk safetensors layout in '{infiniteTalkSafetensorsPath}'.");
            }

            string lPfx = string.Empty;
            if (loraStore != null)
            {
                lPfx = loraStore.Contains("diffusion_model.blocks.0.self_attn.q.lora_down.weight")
                    || loraStore.Contains("diffusion_model.blocks.0.self_attn.q.lora_A.weight") ? "diffusion_model."
                    : loraStore.Contains("blocks.0.self_attn.q.lora_down.weight")
                    || loraStore.Contains("blocks.0.self_attn.q.lora_A.weight") ? string.Empty
                    : loraStore.Contains("model.diffusion_model.blocks.0.self_attn.q.lora_down.weight")
                    || loraStore.Contains("model.diffusion_model.blocks.0.self_attn.q.lora_A.weight") ? "model.diffusion_model."
                    : string.Empty;
            }

            // Infer architecture from loaded weights
            var patchInfo = gguf.Tensors[gPfx + "patch_embedding.weight"];
            var (patchInCols, dim) = GetGgufMatrixDims(patchInfo);
            int inCh = patchInCols / (PatchH * PatchW);
            var ffn0Info = gguf.Tensors[gPfx + "blocks.0.ffn.0.weight"];
            var (_, ffnDim) = GetGgufMatrixDims(ffn0Info);
            var headInfo = gguf.Tensors[gPfx + "head.head.weight"];
            var (_, headOut) = GetGgufMatrixDims(headInfo);
            int outCh = headOut / (PatchH * PatchW);
            var txt0Info = gguf.Tensors[gPfx + "text_embedding.0.weight"];
            var (textDim, _) = GetGgufMatrixDims(txt0Info);
            var time0Info = gguf.Tensors[gPfx + "time_embedding.0.weight"];
            var (freqDim, _) = GetGgufMatrixDims(time0Info);

            bool hasClip = gguf.Tensors.ContainsKey(gPfx + "img_emb.proj.1.weight");
            int clipDim = 1280;
            if (hasClip)
            {
                var img1Info = gguf.Tensors[gPfx + "img_emb.proj.1.weight"];
                (clipDim, _) = GetGgufMatrixDims(img1Info);
            }

            int numLayers = 0;
            while (gguf.Tensors.ContainsKey($"{gPfx}blocks.{numLayers}.self_attn.q.weight")) numLayers++;
            if (numLayers == 0) throw new InvalidDataException("No transformer blocks found in base GGUF.");

            int audioMidDim = 512, audioOutDim = 768, audioContextTokens = 32;
            if (infStore != null)
            {
                var aProj1 = infStore.GetTensorInfo(iPfx + "audio_proj.proj1.weight");
                audioMidDim = (int)aProj1.Shape[0];
                var aNorm = infStore.GetTensorInfo(iPfx + "audio_proj.norm.weight");
                audioOutDim = (int)aNorm.Shape[0];
                var aProj3 = infStore.GetTensorInfo(iPfx + "audio_proj.proj3.weight");
                audioContextTokens = (int)aProj3.Shape[0] / audioOutDim;
            }

            var cfg = new WanInfiniteTalkConfig
            {
                Dim = dim,
                FfnDim = ffnDim,
                NumHeads = Math.Max(1, dim / 128),
                NumLayers = numLayers,
                InChannels = inCh,
                OutChannels = outCh,
                TextDim = textDim,
                ClipDim = clipDim,
                FreqDim = freqDim,
                AudioMidDim = audioMidDim,
                AudioOutDim = audioOutDim,
                AudioContextTokens = audioContextTokens,
                HasClipVision = hasClip,
                HasAudioCrossAttn = hasAudio,
            };

            TensorRef LoadGgufWeight(string name)
            {
                var info = gguf.Tensors[gPfx + name];
                var (inC, outC) = GetGgufMatrixDims(info);
                long elems = (long)inC * outC;
                int bytes = checked((int)GetTensorByteSize(info.Type, elems));
                return new TensorRef
                {
                    QuantType = info.Type,
                    Ptr = gguf.GetTensorPointer(info),
                    ByteLength = bytes,
                    InC = inC,
                    OutC = outC,
                };
            }

            float[] LoadGgufF32(string name)
            {
                var info = gguf.Tensors[gPfx + name];
                int elems = checked((int)GetGgufElementCount(info));
                var arr = new float[elems];
                DecodeGgufToFloat32(gguf.GetTensorPointer(info), info.Type, elems, arr);
                return arr;
            }

            float[]? TryLoadLoraF32(string name)
            {
                if (loraStore == null) return null;
                string full = lPfx + name;
                return loraStore.Contains(full) ? loraStore.ReadAsFloat32Array(full) : null;
            }

            LoraPair? TryLoadLoraPair(string keyPrefix)
            {
                if (loraStore == null) return null;
                string dKey = lPfx + keyPrefix + ".lora_down.weight";
                string uKey = lPfx + keyPrefix + ".lora_up.weight";
                if (!loraStore.TryGetTensor(dKey, out var dInfo, out byte* dPtr) ||
                    !loraStore.TryGetTensor(uKey, out var uInfo, out byte* uPtr))
                {
                    dKey = lPfx + keyPrefix + ".lora_A.weight";
                    uKey = lPfx + keyPrefix + ".lora_B.weight";
                    if (!loraStore.TryGetTensor(dKey, out dInfo, out dPtr) ||
                        !loraStore.TryGetTensor(uKey, out uInfo, out uPtr))
                        return null;
                }

                int rank = (int)dInfo.Shape[0];
                int inC = (int)dInfo.Shape[1];
                int outC = (int)uInfo.Shape[0];
                float alphaScale = 1.0f;
                string aKey = lPfx + keyPrefix + ".alpha";
                if (loraStore.Contains(aKey))
                {
                    float[] aArr = loraStore.ReadAsFloat32Array(aKey);
                    if (aArr.Length > 0 && rank > 0) alphaScale = aArr[0] / rank;
                }
                return new LoraPair
                {
                    Rank = rank,
                    InC = inC,
                    OutC = outC,
                    AlphaScale = alphaScale,
                    DownF16 = ConvertPointerToF16Array(dPtr, dInfo.Dtype, checked(rank * inC)),
                    UpF16 = ConvertPointerToF16Array(uPtr, uInfo.Dtype, checked(outC * rank)),
                };
            }

            LinearDesc LoadGgufLin(string keyPrefix, bool loadWeightDiff = false)
            {
                float[] baseBias = gguf.Tensors.ContainsKey(gPfx + keyPrefix + ".bias")
                    ? LoadGgufF32(keyPrefix + ".bias")
                    : new float[GetGgufMatrixDims(gguf.Tensors[gPfx + keyPrefix + ".weight"]).OutC];
                float[]? diffW = loadWeightDiff ? TryLoadLoraF32(keyPrefix + ".diff") : null;
                float[]? diffB = TryLoadLoraF32(keyPrefix + ".diff_b");
                return new LinearDesc
                {
                    Weight = LoadGgufWeight(keyPrefix + ".weight"),
                    BaseBias = baseBias,
                    DiffWeight = diffW,
                    DiffBias = diffB,
                    EffectiveBias = (float[])baseBias.Clone(),
                    Lora = TryLoadLoraPair(keyPrefix),
                };
            }

            NormDesc LoadGgufNorm(string keyPrefix, bool hasBias)
            {
                float[] baseW = LoadGgufF32(keyPrefix + ".weight");
                float[]? diffW = TryLoadLoraF32(keyPrefix + ".diff");
                float[]? baseB = hasBias && gguf.Tensors.ContainsKey(gPfx + keyPrefix + ".bias")
                    ? LoadGgufF32(keyPrefix + ".bias") : null;
                float[]? diffB = hasBias ? TryLoadLoraF32(keyPrefix + ".diff_b") : null;
                return new NormDesc
                {
                    BaseW = baseW,
                    DiffW = diffW,
                    EffectiveW = (float[])baseW.Clone(),
                    BaseB = baseB,
                    DiffB = diffB,
                    EffectiveB = baseB != null ? (float[])baseB.Clone() : null,
                };
            }

            LinearDesc LoadInfLin(string keyPrefix)
            {
                if (!infStore!.TryGetTensor(iPfx + keyPrefix + ".weight", out var wInfo, out byte* wPtr))
                    throw new KeyNotFoundException($"Missing InfiniteTalk tensor '{iPfx}{keyPrefix}.weight'.");

                int outC = (int)wInfo.Shape[0];
                int inC = (int)wInfo.Shape[1];
                int elems = checked(outC * inC);

                TensorRef wRef;
                if (wInfo.Dtype == "F16")
                {
                    wRef = new TensorRef
                    {
                        QuantType = GgufType.F16,
                        Ptr = wPtr,
                        ByteLength = elems * sizeof(ushort),
                        InC = inC,
                        OutC = outC,
                    };
                }
                else
                {
                    // Convert BF16/F32 safetensors weights once to FP16 bytes for native Tensor Core GEMM
                    ushort[] f16 = ConvertPointerToF16Array(wPtr, wInfo.Dtype, elems);
                    byte[] owned = new byte[f16.Length * sizeof(ushort)];
                    Buffer.BlockCopy(f16, 0, owned, 0, owned.Length);
                    wRef = new TensorRef
                    {
                        QuantType = GgufType.F16,
                        OwnedBytes = owned,
                        ByteLength = owned.Length,
                        InC = inC,
                        OutC = outC,
                    };
                }

                float[] bias = infStore.Contains(iPfx + keyPrefix + ".bias")
                    ? infStore.ReadAsFloat32Array(iPfx + keyPrefix + ".bias")
                    : new float[outC];
                return new LinearDesc
                {
                    Weight = wRef,
                    BaseBias = bias,
                    EffectiveBias = (float[])bias.Clone(),
                };
            }

            var blocks = new BlockDesc[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                string b = $"blocks.{i}.";
                float[] baseMod = LoadGgufF32(b + "modulation");
                float[]? diffMod = TryLoadLoraF32(b + "diff_m");
                NormDesc? normX = null;
                LinearDesc? aQ = null, aKv = null, aProj = null;
                if (hasAudio && infStore != null)
                {
                    float[] nxW = infStore.ReadAsFloat32Array(iPfx + b + "norm_x.weight");
                    float[] nxB = infStore.ReadAsFloat32Array(iPfx + b + "norm_x.bias");
                    normX = new NormDesc { BaseW = nxW, EffectiveW = (float[])nxW.Clone(), BaseB = nxB, EffectiveB = (float[])nxB.Clone() };
                    aQ = LoadInfLin(b + "audio_cross_attn.q_linear");
                    aKv = LoadInfLin(b + "audio_cross_attn.kv_linear");
                    aProj = LoadInfLin(b + "audio_cross_attn.proj");
                }

                blocks[i] = new BlockDesc
                {
                    Modulation = baseMod,
                    DiffModulation = diffMod,
                    EffectiveModulation = (float[])baseMod.Clone(),
                    SelfQ = LoadGgufLin(b + "self_attn.q"),
                    SelfK = LoadGgufLin(b + "self_attn.k"),
                    SelfV = LoadGgufLin(b + "self_attn.v"),
                    SelfO = LoadGgufLin(b + "self_attn.o"),
                    SelfNormQ = LoadGgufNorm(b + "self_attn.norm_q", hasBias: false),
                    SelfNormK = LoadGgufNorm(b + "self_attn.norm_k", hasBias: false),
                    Norm3 = LoadGgufNorm(b + "norm3", hasBias: true),
                    CrossQ = LoadGgufLin(b + "cross_attn.q"),
                    CrossK = LoadGgufLin(b + "cross_attn.k"),
                    CrossV = LoadGgufLin(b + "cross_attn.v"),
                    CrossO = LoadGgufLin(b + "cross_attn.o"),
                    CrossKImg = hasClip ? LoadGgufLin(b + "cross_attn.k_img") : null,
                    CrossVImg = hasClip ? LoadGgufLin(b + "cross_attn.v_img") : null,
                    CrossNormQ = LoadGgufNorm(b + "cross_attn.norm_q", hasBias: false),
                    CrossNormK = LoadGgufNorm(b + "cross_attn.norm_k", hasBias: false),
                    CrossNormKImg = hasClip ? LoadGgufNorm(b + "cross_attn.norm_k_img", hasBias: false) : null,
                    NormX = normX,
                    AudioQ = aQ,
                    AudioKv = aKv,
                    AudioProj = aProj,
                    Ffn0 = LoadGgufLin(b + "ffn.0"),
                    Ffn2 = LoadGgufLin(b + "ffn.2"),
                };
            }

            float[] headMod = LoadGgufF32("head.modulation");
            var model = new WanInfiniteTalkDiT(cfg, gguf, infStore, loraStore, loraScale, blocks)
            {
                _patchEmbed = LoadGgufLin("patch_embedding", loadWeightDiff: true),
                _textEmbed0 = LoadGgufLin("text_embedding.0"),
                _textEmbed2 = LoadGgufLin("text_embedding.2"),
                _timeEmbed0 = LoadGgufLin("time_embedding.0"),
                _timeEmbed2 = LoadGgufLin("time_embedding.2"),
                _timeProj1 = LoadGgufLin("time_projection.1"),
                _imgNorm0 = hasClip ? LoadGgufNorm("img_emb.proj.0", hasBias: true) : null,
                _imgLin1 = hasClip ? LoadGgufLin("img_emb.proj.1") : null,
                _imgLin3 = hasClip ? LoadGgufLin("img_emb.proj.3") : null,
                _imgNorm4 = hasClip ? LoadGgufNorm("img_emb.proj.4", hasBias: true) : null,
                _audioProj1 = hasAudio ? LoadInfLin("audio_proj.proj1") : null,
                _audioProj1Vf = hasAudio ? LoadInfLin("audio_proj.proj1_vf") : null,
                _audioProj2 = hasAudio ? LoadInfLin("audio_proj.proj2") : null,
                _audioProj3 = hasAudio ? LoadInfLin("audio_proj.proj3") : null,
                _audioNorm = hasAudio && infStore != null ? new NormDesc
                {
                    BaseW = infStore.ReadAsFloat32Array(iPfx + "audio_proj.norm.weight"),
                    BaseB = infStore.ReadAsFloat32Array(iPfx + "audio_proj.norm.bias"),
                } : null,
                _headMod = headMod,
                _headDiffMod = TryLoadLoraF32("head.diff_m"),
                _headModEffective = (float[])headMod.Clone(),
                _headLin = LoadGgufLin("head.head", loadWeightDiff: true),
            };
            if (model._audioNorm != null)
            {
                model._audioNorm.EffectiveW = (float[])model._audioNorm.BaseW.Clone();
                model._audioNorm.EffectiveB = (float[])model._audioNorm.BaseB!.Clone();
            }

            if (hasAudio)
            {
                foreach (var lin in new[] { model._audioProj1!, model._audioProj1Vf!, model._audioProj2!, model._audioProj3! })
                {
                    if (lin.Weight.OwnedBytes != null)
                        model._pinnedHandles.Add(GCHandle.Alloc(lin.Weight.OwnedBytes, GCHandleType.Pinned));
                }
                bool quantizeAudioQ8 = !string.Equals(Environment.GetEnvironmentVariable("GLACIER_INF_AUDIO_FP16"), "1", StringComparison.Ordinal);
                float[]? audioF32Scratch = null;
                void MaybeQuantizeAudioToQ8_0(LinearDesc lin)
                {
                    if (!quantizeAudioQ8 || lin.Weight.QuantType != GgufType.F16 || lin.Weight.InC < 1024 || (lin.Weight.InC % 32) != 0)
                        return;
                    int inC = lin.Weight.InC;
                    int outC = lin.Weight.OutC;
                    int elems = checked(inC * outC);
                    if (audioF32Scratch == null || audioF32Scratch.Length < elems)
                        audioF32Scratch = new float[elems];
                    ushort* src = (ushort*)lin.Weight.DataPtr();
                    Parallel.For(0, outC, r =>
                    {
                        int off = r * inC;
                        for (int c = 0; c < inC; c++)
                            audioF32Scratch[off + c] = (float)BitConverter.UInt16BitsToHalf(src[off + c]);
                    });
                    int q8Bytes = checked((int)Ltx2WeightQuantizer.GetEncodedByteSize(outC, inC, Ltx2WeightPrecision.Q8_0));
                    byte[] q8 = new byte[q8Bytes];
                    Ltx2WeightQuantizer.QuantizeFloatToQ8_0Parallel(audioF32Scratch, q8, outC, inC);
                    lin.Weight = new TensorRef
                    {
                        QuantType = GgufType.Q8_0,
                        OwnedBytes = q8,
                        ByteLength = q8.Length,
                        InC = inC,
                        OutC = outC,
                    };
                }

                foreach (var blk in blocks)
                {
                    MaybeQuantizeAudioToQ8_0(blk.AudioQ!);
                    MaybeQuantizeAudioToQ8_0(blk.AudioProj!);
                    foreach (var lin in new[] { blk.AudioQ!, blk.AudioKv!, blk.AudioProj! })
                    {
                        if (lin.Weight.OwnedBytes != null)
                            model._pinnedHandles.Add(GCHandle.Alloc(lin.Weight.OwnedBytes, GCHandleType.Pinned));
                    }
                }
            }

            if (loraStore != null && MathF.Abs(loraScale) > 1e-6f &&
                string.Equals(Environment.GetEnvironmentVariable("GLACIER_FUSE_LORA"), "q4k", StringComparison.OrdinalIgnoreCase))
            {
                FuseBlockLorasToQ4K(blocks, baseGgufPath, loraSafetensorsPath!, loraScale, model._pinnedHandles);
            }

            model.ApplyLoraScaleToEffectiveParams();
            model.LogLoraMagnitudeSanity();
            model.InitializeGpu(devicePreference);
            if (!model.IsGpuAccelerated) model.TryInitMetal(devicePreference);

            string tag = hasAudio ? "InfiniteTalk" : (hasClip ? "Wan2.1-I2V" : "Wan2.2-I2V");
            GlacierDiagnostics.LogInformation(
                $"[{tag}] Loaded {cfg.NumLayers}L dim={cfg.Dim} ffn={cfg.FfnDim} heads={cfg.NumHeads} " +
                $"clip={hasClip} audio={hasAudio} base={blocks[0].SelfQ.Weight.QuantType} lora={(loraStore != null ? $"scale={loraScale:F2}" : "none")} " +
                $"backend={model.ActiveBackend} slotVram={model.BlockSlotVramBytes / (1024.0 * 1024.0):F1}MB");
            return model;
        }
        catch
        {
            gguf?.Dispose();
            infStore?.Dispose();
            loraStore?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a tiny synthetic <see cref="WanInfiniteTalkDiT"/> with real Q4_K / F16 weights + BF16-style LoRA
    /// for fast deterministic CPU-vs-GPU parity and L-RoPE spatial isolation unit tests.
    /// </summary>
    internal static WanInfiniteTalkDiT CreateSynthetic(
        WanInfiniteTalkConfig cfg,
        int loraRank = 16,
        float loraScale = 1.0f,
        int seed = 17,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        var rng = new Random(seed);
        var pinned = new List<GCHandle>();

        float[] RandF32(int n, float s = 0.03f)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * s;
            return a;
        }
        float[] Ones(int n) { var a = new float[n]; Array.Fill(a, 1.0f); return a; }

        TensorRef MakeF16Tensor(int outC, int inC, float s = 0.03f)
        {
            int n = outC * inC;
            var bytes = new byte[n * sizeof(ushort)];
            var ushorts = new ushort[n];
            for (int i = 0; i < n; i++) ushorts[i] = BitConverter.HalfToUInt16Bits((Half)((rng.NextDouble() * 2.0 - 1.0) * s));
            Buffer.BlockCopy(ushorts, 0, bytes, 0, bytes.Length);
            pinned.Add(GCHandle.Alloc(bytes, GCHandleType.Pinned));
            return new TensorRef { QuantType = GgufType.F16, OwnedBytes = bytes, ByteLength = bytes.Length, InC = inC, OutC = outC };
        }

        TensorRef MakeF32Tensor(int outC, int inC, float s = 0.03f)
        {
            var f = RandF32(outC * inC, s);
            var bytes = new byte[f.Length * sizeof(float)];
            Buffer.BlockCopy(f, 0, bytes, 0, bytes.Length);
            pinned.Add(GCHandle.Alloc(bytes, GCHandleType.Pinned));
            return new TensorRef { QuantType = GgufType.F32, OwnedBytes = bytes, ByteLength = bytes.Length, InC = inC, OutC = outC };
        }

        LoraPair? MakeLora(int outC, int inC, bool enable)
        {
            if (!enable || loraRank <= 0) return null;
            var down = new ushort[loraRank * inC];
            var up = new ushort[outC * loraRank];
            for (int i = 0; i < down.Length; i++) down[i] = BitConverter.HalfToUInt16Bits((Half)((rng.NextDouble() * 2.0 - 1.0) * 0.04));
            for (int i = 0; i < up.Length; i++) up[i] = BitConverter.HalfToUInt16Bits((Half)((rng.NextDouble() * 2.0 - 1.0) * 0.04));
            return new LoraPair { Rank = loraRank, InC = inC, OutC = outC, DownF16 = down, UpF16 = up };
        }

        LinearDesc Lin(int outC, int inC, bool withLora, bool useF16 = true, float s = 0.03f)
        {
            var b = RandF32(outC, 0.01f);
            return new LinearDesc
            {
                Weight = useF16 ? MakeF16Tensor(outC, inC, s) : MakeF32Tensor(outC, inC, s),
                BaseBias = b,
                DiffBias = withLora ? RandF32(outC, 0.005f) : null,
                EffectiveBias = (float[])b.Clone(),
                Lora = MakeLora(outC, inC, withLora),
            };
        }

        NormDesc Norm(int dim, bool hasBias, bool withDiff)
        {
            var w = Ones(dim);
            var b = hasBias ? new float[dim] : null;
            return new NormDesc
            {
                BaseW = w,
                DiffW = withDiff ? RandF32(dim, 0.01f) : null,
                EffectiveW = (float[])w.Clone(),
                BaseB = b,
                DiffB = hasBias && withDiff ? RandF32(dim, 0.005f) : null,
                EffectiveB = b != null ? (float[])b.Clone() : null,
            };
        }

        var blocks = new BlockDesc[cfg.NumLayers];
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            var mod = RandF32(6 * cfg.Dim, 0.02f);
            blocks[i] = new BlockDesc
            {
                Modulation = mod,
                DiffModulation = !cfg.HasAudioCrossAttn ? RandF32(6 * cfg.Dim, 0.005f) : null,
                EffectiveModulation = (float[])mod.Clone(),
                SelfQ = Lin(cfg.Dim, cfg.Dim, withLora: true),
                SelfK = Lin(cfg.Dim, cfg.Dim, withLora: true),
                SelfV = Lin(cfg.Dim, cfg.Dim, withLora: true),
                SelfO = Lin(cfg.Dim, cfg.Dim, withLora: true),
                SelfNormQ = Norm(cfg.Dim, hasBias: false, withDiff: true),
                SelfNormK = Norm(cfg.Dim, hasBias: false, withDiff: true),
                Norm3 = Norm(cfg.Dim, hasBias: true, withDiff: true),
                CrossQ = Lin(cfg.Dim, cfg.Dim, withLora: true),
                CrossK = Lin(cfg.Dim, cfg.Dim, withLora: true),
                CrossV = Lin(cfg.Dim, cfg.Dim, withLora: true),
                CrossO = Lin(cfg.Dim, cfg.Dim, withLora: true),
                CrossKImg = cfg.HasClipVision ? Lin(cfg.Dim, cfg.Dim, withLora: true) : null,
                CrossVImg = cfg.HasClipVision ? Lin(cfg.Dim, cfg.Dim, withLora: true) : null,
                CrossNormQ = Norm(cfg.Dim, hasBias: false, withDiff: true),
                CrossNormK = Norm(cfg.Dim, hasBias: false, withDiff: true),
                CrossNormKImg = cfg.HasClipVision ? Norm(cfg.Dim, hasBias: false, withDiff: true) : null,
                NormX = cfg.HasAudioCrossAttn ? Norm(cfg.Dim, hasBias: true, withDiff: false) : null,
                AudioQ = cfg.HasAudioCrossAttn ? Lin(cfg.Dim, cfg.Dim, withLora: false) : null,
                AudioKv = cfg.HasAudioCrossAttn ? Lin(cfg.Dim * 2, cfg.AudioOutDim, withLora: false) : null,
                AudioProj = cfg.HasAudioCrossAttn ? Lin(cfg.Dim, cfg.Dim, withLora: false) : null,
                Ffn0 = Lin(cfg.FfnDim, cfg.Dim, withLora: true),
                Ffn2 = Lin(cfg.Dim, cfg.FfnDim, withLora: true),
            };
        }

        int aFirstIn = cfg.AudioWindow * cfg.AudioLayers * cfg.AudioChannels;
        int aLatterIn = cfg.AudioSeqLenLatter * cfg.AudioLayers * cfg.AudioChannels;
        var headMod = RandF32(2 * cfg.Dim, 0.02f);

        var model = new WanInfiniteTalkDiT(cfg, null, null, null, loraScale, blocks)
        {
            _patchEmbed = Lin(cfg.Dim, cfg.InChannels * PatchH * PatchW, withLora: false, useF16: false),
            _textEmbed0 = Lin(cfg.Dim, cfg.TextDim, withLora: true, useF16: false),
            _textEmbed2 = Lin(cfg.Dim, cfg.Dim, withLora: true, useF16: false),
            _timeEmbed0 = Lin(cfg.Dim, cfg.FreqDim, withLora: true, useF16: false),
            _timeEmbed2 = Lin(cfg.Dim, cfg.Dim, withLora: true, useF16: false),
            _timeProj1 = Lin(6 * cfg.Dim, cfg.Dim, withLora: true, useF16: false),
            _imgNorm0 = cfg.HasClipVision ? Norm(cfg.ClipDim, hasBias: true, withDiff: true) : null,
            _imgLin1 = cfg.HasClipVision ? Lin(cfg.ClipDim, cfg.ClipDim, withLora: true, useF16: false) : null,
            _imgLin3 = cfg.HasClipVision ? Lin(cfg.Dim, cfg.ClipDim, withLora: true, useF16: false) : null,
            _imgNorm4 = cfg.HasClipVision ? Norm(cfg.Dim, hasBias: true, withDiff: true) : null,
            _audioProj1 = cfg.HasAudioCrossAttn ? Lin(cfg.AudioMidDim, aFirstIn, withLora: false, useF16: false) : null,
            _audioProj1Vf = cfg.HasAudioCrossAttn ? Lin(cfg.AudioMidDim, aLatterIn, withLora: false, useF16: false) : null,
            _audioProj2 = cfg.HasAudioCrossAttn ? Lin(cfg.AudioMidDim, cfg.AudioMidDim, withLora: false, useF16: false) : null,
            _audioProj3 = cfg.HasAudioCrossAttn ? Lin(cfg.AudioContextTokens * cfg.AudioOutDim, cfg.AudioMidDim, withLora: false, useF16: false) : null,
            _audioNorm = cfg.HasAudioCrossAttn ? Norm(cfg.AudioOutDim, hasBias: true, withDiff: false) : null,
            _headMod = headMod,
            _headDiffMod = !cfg.HasAudioCrossAttn ? RandF32(2 * cfg.Dim, 0.005f) : null,
            _headModEffective = (float[])headMod.Clone(),
            _headLin = Lin(cfg.OutChannels * PatchH * PatchW, cfg.Dim, withLora: true, useF16: false),
        };
        model._pinnedHandles.AddRange(pinned);
        model.ApplyLoraScaleToEffectiveParams();
        model.InitializeGpu(devicePreference);
        if (!model.IsGpuAccelerated) model.TryInitMetal(devicePreference);
        return model;
    }

    /// <summary>
    /// Updates the live <c>LightX2V</c> LoRA scale without reloading base weights from disk.
    /// Invalidates cached text/CLIP projections since global embedding layers carry LoRA adapters.
    /// </summary>
    public void SetLoraScale(float scale)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _loraScale = scale;
        ApplyLoraScaleToEffectiveParams();
        _cachedTxtRef = null;
        _cachedImgRef = null;
        InvalidateGpuBlockUploadCache();
    }

    private void ApplyLoraScaleToEffectiveParams()
    {
        void PatchNorm(NormDesc n)
        {
            if (n.DiffW != null)
            {
                for (int i = 0; i < n.BaseW.Length; i++) n.EffectiveW[i] = n.BaseW[i] + _loraScale * n.DiffW[i];
            }
            else
            {
                Array.Copy(n.BaseW, n.EffectiveW, n.BaseW.Length);
            }
            if (n.BaseB != null && n.EffectiveB != null)
            {
                if (n.DiffB != null)
                {
                    for (int i = 0; i < n.BaseB.Length; i++) n.EffectiveB[i] = n.BaseB[i] + _loraScale * n.DiffB[i];
                }
                else
                {
                    Array.Copy(n.BaseB, n.EffectiveB, n.BaseB.Length);
                }
            }
        }

        void PatchLin(LinearDesc l)
        {
            if (l.DiffBias != null)
            {
                for (int i = 0; i < l.BaseBias.Length; i++) l.EffectiveBias[i] = l.BaseBias[i] + _loraScale * l.DiffBias[i];
            }
            else
            {
                Array.Copy(l.BaseBias, l.EffectiveBias, l.BaseBias.Length);
            }
        }

        PatchLin(_patchEmbed);
        PatchLin(_textEmbed0); PatchLin(_textEmbed2);
        PatchLin(_timeEmbed0); PatchLin(_timeEmbed2); PatchLin(_timeProj1);
        if (_imgNorm0 != null) PatchNorm(_imgNorm0);
        if (_imgLin1 != null) PatchLin(_imgLin1);
        if (_imgLin3 != null) PatchLin(_imgLin3);
        if (_imgNorm4 != null) PatchNorm(_imgNorm4);
        PatchLin(_headLin);

        if (_headDiffMod != null)
        {
            for (int i = 0; i < _headMod.Length; i++) _headModEffective[i] = _headMod[i] + _loraScale * _headDiffMod[i];
        }
        else
        {
            Array.Copy(_headMod, _headModEffective, _headMod.Length);
        }

        foreach (var blk in _blocks)
        {
            if (blk.DiffModulation != null)
            {
                for (int i = 0; i < blk.Modulation.Length; i++)
                    blk.EffectiveModulation[i] = blk.Modulation[i] + _loraScale * blk.DiffModulation[i];
            }
            else
            {
                Array.Copy(blk.Modulation, blk.EffectiveModulation, blk.Modulation.Length);
            }
            PatchLin(blk.SelfQ); PatchLin(blk.SelfK); PatchLin(blk.SelfV); PatchLin(blk.SelfO);
            PatchNorm(blk.SelfNormQ); PatchNorm(blk.SelfNormK);
            PatchNorm(blk.Norm3);
            PatchLin(blk.CrossQ); PatchLin(blk.CrossK); PatchLin(blk.CrossV); PatchLin(blk.CrossO);
            if (blk.CrossKImg != null) PatchLin(blk.CrossKImg);
            if (blk.CrossVImg != null) PatchLin(blk.CrossVImg);
            PatchNorm(blk.CrossNormQ); PatchNorm(blk.CrossNormK);
            if (blk.CrossNormKImg != null) PatchNorm(blk.CrossNormKImg);
            if (blk.NormX != null) PatchNorm(blk.NormX);
            PatchLin(blk.Ffn0); PatchLin(blk.Ffn2);
        }
    }

    private static void FuseBlockLorasToQ4K(
        BlockDesc[] blocks,
        string baseGgufPath,
        string loraPath,
        float loraScale,
        List<GCHandle> pinnedHandles)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var targets = new List<LinearDesc>(blocks.Length * 12);
        long totalBytes = 0;
        foreach (var blk in blocks)
        {
            foreach (var lin in new[] { blk.SelfQ, blk.SelfK, blk.SelfV, blk.SelfO, blk.CrossQ, blk.CrossK, blk.CrossV, blk.CrossO, blk.CrossKImg, blk.CrossVImg, blk.Ffn0, blk.Ffn2 })
            {
                if (lin != null && lin.Lora != null && lin.Weight.QuantType == GgufType.Q4_K && (lin.Weight.InC % 256) == 0)
                {
                    targets.Add(lin);
                    totalBytes += lin.Weight.ByteLength;
                }
            }
        }
        if (targets.Count == 0) return;

        long baseLen = new FileInfo(baseGgufPath).Length;
        long loraLen = new FileInfo(loraPath).Length;
        uint scaleBits = BitConverter.SingleToUInt32Bits(loraScale);
        string cacheDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Glacier", "it_cache");
        string cacheFile = Path.Combine(cacheDir, $"fused_q4k_{baseLen}_{loraLen}_{scaleBits:X8}.bin");

        bool loadedFromCache = false;
        if (File.Exists(cacheFile) && new FileInfo(cacheFile).Length == totalBytes)
        {
            using var fs = new FileStream(cacheFile, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
            foreach (var lin in targets)
            {
                byte[] buf = new byte[lin.Weight.ByteLength];
                fs.ReadExactly(buf);
                pinnedHandles.Add(GCHandle.Alloc(buf, GCHandleType.Pinned));
                lin.Weight = new TensorRef { QuantType = GgufType.Q4_K, OwnedBytes = buf, ByteLength = buf.Length, InC = lin.Weight.InC, OutC = lin.Weight.OutC };
                lin.Lora = null;
            }
            loadedFromCache = true;
        }
        else
        {
            Directory.CreateDirectory(cacheDir);
            string tmpFile = cacheFile + ".tmp";
            using (var fs = new FileStream(tmpFile, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
            {
                foreach (var lin in targets)
                {
                    int inC = lin.Weight.InC;
                    int outC = lin.Weight.OutC;
                    int nb = inC / 256;
                    int rowBytes = nb * 144;
                    var lora = lin.Lora!;
                    int rank = lora.Rank;

                    // Pre-decode DownF16 [rank, inC] once to float32 for SIMD inner accumulation
                    var downF32 = new float[rank * inC];
                    for (int i = 0; i < downF32.Length; i++)
                        downF32[i] = (float)BitConverter.UInt16BitsToHalf(lora.DownF16[i]);
                    ushort[] upF16 = lora.UpF16;
                    byte* srcW = lin.Weight.DataPtr();
                    byte[] dstBytes = new byte[lin.Weight.ByteLength];

                    Parallel.For(0, outC, () => new float[inC], (r, _, wRow) =>
                    {
                        fixed (float* pRow = wRow)
                        {
                            QuantKernels.DequantizeQ4_K((BlockQ4_K*)(srcW + (long)r * rowBytes), pRow, inC);
                        }
                        int uOff = r * rank;
                        float effScale = loraScale * lora.AlphaScale;
                        for (int k = 0; k < rank; k++)
                        {
                            float bVal = (float)BitConverter.UInt16BitsToHalf(upF16[uOff + k]) * effScale;
                            if (bVal == 0f) continue;
                            int dOff = k * inC;
                            var vB = new Vector<float>(bVal);
                            int vw = Vector<float>.Count;
                            int c = 0;
                            for (; c <= inC - vw; c += vw)
                            {
                                var vW = new Vector<float>(wRow, c);
                                var vA = new Vector<float>(downF32, dOff + c);
                                (vW + vA * vB).CopyTo(wRow, c);
                            }
                            for (; c < inC; c++) wRow[c] += bVal * downF32[dOff + c];
                        }
                        Ltx2WeightQuantizer.QuantizeFloatToQ4_K(wRow, dstBytes.AsSpan(r * rowBytes, rowBytes), 1, inC);
                        return wRow;
                    }, _ => { });

                    fs.Write(dstBytes, 0, dstBytes.Length);
                    pinnedHandles.Add(GCHandle.Alloc(dstBytes, GCHandleType.Pinned));
                    lin.Weight = new TensorRef { QuantType = GgufType.Q4_K, OwnedBytes = dstBytes, ByteLength = dstBytes.Length, InC = inC, OutC = outC };
                    lin.Lora = null;
                }
            }
            File.Move(tmpFile, cacheFile, overwrite: true);
        }

        GlacierDiagnostics.LogInformation(
            $"[InfiniteTalk] Offline-fused {targets.Count} Q4_K+LoRA matrices ({totalBytes / (1024.0 * 1024.0 * 1024.0):F2} GB) " +
            $"in {sw.Elapsed.TotalSeconds:F2}s ({(loadedFromCache ? "cache hit" : "computed & cached")}).");
    }

    private void LogLoraMagnitudeSanity()
    {
        if (_blocks.Length == 0 || _blocks[0].SelfQ.Lora == null) return;
        var q = _blocks[0].SelfQ;
        var lora = q.Lora!;
        // Quick Frobenius norm estimate on first 128 output rows
        int sampleRows = Math.Min(128, q.Weight.OutC);
        int inC = q.Weight.InC;
        var baseBuf = new float[sampleRows * inC];
        byte* src = q.Weight.DataPtr();
        // Sample only first row via dot if quant, or full decode if F16/F32
        double baseNormSq = 0;
        if (q.Weight.QuantType is GgufType.F16 or GgufType.BF16 or GgufType.F32)
        {
            DecodeGgufToFloat32(src, q.Weight.QuantType, sampleRows * inC, baseBuf);
            for (int i = 0; i < baseBuf.Length; i++) baseNormSq += (double)baseBuf[i] * baseBuf[i];
        }
        else
        {
            var probe = new float[inC];
            var outProbe = new float[q.Weight.OutC];
            for (int i = 0; i < inC; i++) probe[i] = (i % 7 - 3) * 0.1f;
            fixed (float* pp = probe) fixed (float* op = outProbe)
                QuantKernels.MatMulBatch(q.Weight.QuantType, src, pp, op, inC, q.Weight.OutC, 1);
            for (int r = 0; r < sampleRows; r++) baseNormSq += (double)outProbe[r] * outProbe[r];
            double deltaSq = 0;
            var mid = new float[lora.Rank];
            for (int r = 0; r < lora.Rank; r++)
            {
                double s = 0;
                for (int k = 0; k < inC; k++) s += probe[k] * (float)BitConverter.UInt16BitsToHalf(lora.DownF16[r * inC + k]);
                mid[r] = (float)s;
            }
            for (int o = 0; o < sampleRows; o++)
            {
                double s = 0;
                for (int r = 0; r < lora.Rank; r++) s += mid[r] * (float)BitConverter.UInt16BitsToHalf(lora.UpF16[o * lora.Rank + r]);
                deltaSq += s * s;
            }
            double ratio = Math.Sqrt(deltaSq) / Math.Max(1e-12, Math.Sqrt(baseNormSq));
            GlacierDiagnostics.LogInformation($"[InfiniteTalk] LightX2V LoRA sanity (blocks.0.self_attn.q probe): ||dW*x||/||W*x|| = {ratio:F4} (rank={lora.Rank}, scale={_loraScale:F2})");
            return;
        }
        double dSq = 0;
        for (int o = 0; o < sampleRows; o++)
        {
            for (int k = 0; k < inC; k++)
            {
                double d = 0;
                for (int r = 0; r < lora.Rank; r++)
                    d += (float)BitConverter.UInt16BitsToHalf(lora.UpF16[o * lora.Rank + r]) * (float)BitConverter.UInt16BitsToHalf(lora.DownF16[r * inC + k]);
                dSq += d * d;
            }
        }
        GlacierDiagnostics.LogInformation($"[InfiniteTalk] LightX2V LoRA sanity (blocks.0.self_attn.q): ||dW||_F/||W||_F = {Math.Sqrt(dSq) / Math.Max(1e-12, Math.Sqrt(baseNormSq)):F4} (rank={lora.Rank}, scale={_loraScale:F2})");
    }

    public void InvalidateConditionCache()
    {
        _cachedTxtRef = null;
        _cachedImgRef = null;
        _audioTokensCache.Clear();
    }

    /// <summary>
    /// Executes one full standalone <c>Wan 2.1 / Wan 2.2 I2V 14B</c> denoising forward pass predicting
    /// flow velocity <c>[latentT, OutChannels, latentH, latentW]</c> without audio cross-attention.
    /// </summary>
    public float[] ForwardI2v(
        ReadOnlySpan<float> xNoisy,
        ReadOnlySpan<float> yCond,
        float timestep,
        float[] textEmbeds,
        int textSeqLen,
        float[]? clipEmbeds,
        int latentT,
        int latentH,
        int latentW)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var swTotal = System.Diagnostics.Stopwatch.StartNew();
        int tokenH = latentH / PatchH;
        int tokenW = latentW / PatchW;
        int spatialTokens = tokenH * tokenW;

        var xTokens = PatchifyAndProject(xNoisy, yCond, latentT, latentH, latentW);
        var (timeE, timeE0) = ComputeTimeEmbedding(timestep);

        if (!ReferenceEquals(_cachedTxtRef, textEmbeds) || _cachedTxtLen != textSeqLen)
        {
            _cachedTxtProj = ProjectText(textEmbeds, textSeqLen);
            _cachedTxtRef = textEmbeds;
            _cachedTxtLen = textSeqLen;
        }

        float[]? imgProj = null;
        int imgLen = 0;
        if (Config.HasClipVision)
        {
            if (clipEmbeds == null)
                throw new ArgumentNullException(nameof(clipEmbeds), "CLIP Vision embeddings are required for this Wan 2.1 I2V checkpoint.");
            if (!ReferenceEquals(_cachedImgRef, clipEmbeds) || _cachedImgLen != Config.ClipSeqLen)
            {
                _cachedImgProj = ProjectClipImage(clipEmbeds, Config.ClipSeqLen);
                _cachedImgRef = clipEmbeds;
                _cachedImgLen = Config.ClipSeqLen;
            }
            imgProj = _cachedImgProj;
            imgLen = Config.ClipSeqLen;
        }

        Ensure3DRoPE(latentT, tokenH, tokenW);

        float[] outTokens = (_gpu != null && _gpuReady)
            ? ExecuteBlocksGpu(
                xTokens, timeE0, _cachedTxtProj!, textSeqLen, imgProj, imgLen,
                null, 0, 0, null, latentT, spatialTokens)
            : IsMetalAccelerated
                ? ExecuteBlocksMetal(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, imgProj, imgLen,
                    null, 0, 0, null, latentT, spatialTokens)
                : ExecuteBlocksCpu(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, imgProj, imgLen,
                    null, 0, 0, null, latentT, spatialTokens);

        float[] result = ApplyHeadAndUnpatchify(outTokens, timeE, latentT, latentH, latentW);
        TotalForwardMs = swTotal.ElapsedMilliseconds;
        return result;
    }

    /// <summary>
    /// Executes one full <c>InfiniteTalk 14B</c> denoising forward pass predicting flow velocity
    /// <c>[latentT, OutChannels, latentH, latentW]</c>.
    /// </summary>
    /// <param name="xNoisy">Noisy latents <c>[latentT, 16, latentH, latentW]</c>.</param>
    /// <param name="yCond">Conditioning tensor <c>[latentT, 20, latentH, latentW]</c> (4 mask + 16 encoded ref/zeros).</param>
    /// <param name="timestep">Diffusion timestep in <c>[0, 1000]</c>.</param>
    /// <param name="textEmbeds">UMT5-XXL embeddings <c>[textSeqLen, TextDim]</c>.</param>
    /// <param name="textSeqLen">Text sequence length (512).</param>
    /// <param name="clipEmbeds">OpenCLIP ViT-H/14 embeddings <c>[257, 1280]</c>.</param>
    /// <param name="speakerAudioFirst">Per-speaker first-frame Wav2Vec2 arrays <c>[5*12*768]</c> (1 or 2 speakers).</param>
    /// <param name="speakerAudioLatter">Per-speaker latter-frame Wav2Vec2 arrays <c>[(latentT-1)*8*12*768]</c>.</param>
    /// <param name="refTargetMasks">
    /// For 2 speakers: <c>[3, tokenH * tokenW]</c> flattened float masks (Person 1, Person 2, Background).
    /// Null for single-speaker mode.
    /// </param>
    /// <param name="latentT">Number of latent temporal frames.</param>
    /// <param name="latentH">Latent height (multiple of 2).</param>
    /// <param name="latentW">Latent width (multiple of 2).</param>
    /// <param name="audioActive">When false, feeds zero audio embeddings (drop-audio CFG pass).</param>
    public float[] Forward(
        ReadOnlySpan<float> xNoisy,
        ReadOnlySpan<float> yCond,
        float timestep,
        float[] textEmbeds,
        int textSeqLen,
        float[] clipEmbeds,
        IReadOnlyList<float[]> speakerAudioFirst,
        IReadOnlyList<float[]> speakerAudioLatter,
        float[]? refTargetMasks,
        int latentT,
        int latentH,
        int latentW,
        bool audioActive = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int humanNum = speakerAudioFirst.Count;
        if (humanNum is < 1 or > 2)
            throw new ArgumentException($"InfiniteTalk supports 1 or 2 speakers, got {humanNum}.", nameof(speakerAudioFirst));

        var swTotal = System.Diagnostics.Stopwatch.StartNew();
        int tokenH = latentH / PatchH;
        int tokenW = latentW / PatchW;
        int spatialTokens = tokenH * tokenW;

        var xTokens = PatchifyAndProject(xNoisy, yCond, latentT, latentH, latentW);
        var (timeE, timeE0) = ComputeTimeEmbedding(timestep);

        if (!ReferenceEquals(_cachedTxtRef, textEmbeds) || _cachedTxtLen != textSeqLen)
        {
            _cachedTxtProj = ProjectText(textEmbeds, textSeqLen);
            _cachedTxtRef = textEmbeds;
            _cachedTxtLen = textSeqLen;
        }
        if (!ReferenceEquals(_cachedImgRef, clipEmbeds) || _cachedImgLen != Config.ClipSeqLen)
        {
            _cachedImgProj = ProjectClipImage(clipEmbeds, Config.ClipSeqLen);
            _cachedImgRef = clipEmbeds;
            _cachedImgLen = Config.ClipSeqLen;
        }

        // AudioProjModel: per-speaker [latentT, 32, 768] concatenated along token dim -> [latentT, 32 * humanNum, 768]
        int audioTokPerSpeaker = AudioContextTokens;
        int audioTokPerFrame = audioTokPerSpeaker * humanNum;
        var audioCombined = new float[latentT * audioTokPerFrame * AudioOutDim];

        if (audioActive)
        {
            for (int s = 0; s < humanNum; s++)
            {
                float[] first = speakerAudioFirst[s];
                float[] latter = speakerAudioLatter[s];
                if (!_audioTokensCache.TryGetValue(first, out var cached) || cached.LatentT != latentT)
                {
                    float[] proj = ProjectAudio(first, latter, latentT);
                    _audioTokensCache[first] = (latentT, proj);
                    cached = (latentT, proj);
                }

                for (int t = 0; t < latentT; t++)
                {
                    int srcOff = t * audioTokPerSpeaker * AudioOutDim;
                    int dstOff = (t * audioTokPerFrame + s * audioTokPerSpeaker) * AudioOutDim;
                    Array.Copy(cached.Tokens, srcOff, audioCombined, dstOff, audioTokPerSpeaker * AudioOutDim);
                }
            }
        }
        else
        {
            // Upstream drop_audio feeds zero raw audio through audio_proj (bias + LayerNorm still execute!)
            var zeroFirst = new float[speakerAudioFirst[0].Length];
            var zeroLatter = new float[speakerAudioLatter[0].Length];
            float[] zeroProj = ProjectAudio(zeroFirst, zeroLatter, latentT);
            for (int s = 0; s < humanNum; s++)
            {
                for (int t = 0; t < latentT; t++)
                {
                    int srcOff = t * audioTokPerSpeaker * AudioOutDim;
                    int dstOff = (t * audioTokPerFrame + s * audioTokPerSpeaker) * AudioOutDim;
                    Array.Copy(zeroProj, srcOff, audioCombined, dstOff, audioTokPerSpeaker * AudioOutDim);
                }
            }
        }

        Ensure3DRoPE(latentT, tokenH, tokenW);

        float[] outTokens = (_gpu != null && _gpuReady)
            ? ExecuteBlocksGpu(
                xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, Config.ClipSeqLen,
                audioCombined, audioTokPerFrame, humanNum, refTargetMasks, latentT, spatialTokens)
            : IsMetalAccelerated
                ? ExecuteBlocksMetal(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, Config.ClipSeqLen,
                    audioCombined, audioTokPerFrame, humanNum, refTargetMasks, latentT, spatialTokens)
                : ExecuteBlocksCpu(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, Config.ClipSeqLen,
                    audioCombined, audioTokPerFrame, humanNum, refTargetMasks, latentT, spatialTokens);

        float[] result = ApplyHeadAndUnpatchify(outTokens, timeE, latentT, latentH, latentW);
        TotalForwardMs = swTotal.ElapsedMilliseconds;
        return result;
    }

    private float[] PatchifyAndProject(ReadOnlySpan<float> x, ReadOnlySpan<float> y, int latentT, int H, int W)
    {
        int tokenH = H / PatchH;
        int tokenW = W / PatchW;
        int totalTokens = latentT * tokenH * tokenW;
        int patchDim = InChannels * PatchH * PatchW;
        int xCh = OutChannels;
        int yCh = InChannels - xCh;
        int hw = H * W;

        var patches = new float[totalTokens * patchDim];
        for (int f = 0; f < latentT; f++)
        {
            for (int th = 0; th < tokenH; th++)
            {
                for (int tw = 0; tw < tokenW; tw++)
                {
                    int row = (f * tokenH * tokenW + th * tokenW + tw) * patchDim;
                    int idx = 0;
                    for (int c = 0; c < InChannels; c++)
                    {
                        bool isX = c < xCh;
                        int lc = isX ? c : c - xCh;
                        int baseOff = (f * (isX ? xCh : yCh) + lc) * hw;
                        for (int py = 0; py < PatchH; py++)
                        {
                            int yOff = baseOff + (th * PatchH + py) * W + tw * PatchW;
                            for (int px = 0; px < PatchW; px++)
                                patches[row + idx++] = isX ? x[yOff + px] : y[yOff + px];
                        }
                    }
                }
            }
        }
        return ApplyLinearCpu(patches, totalTokens, _patchEmbed);
    }

    private (float[] TimeE, float[] TimeE0) ComputeTimeEmbedding(float timestep)
    {
        int half = Config.FreqDim / 2;
        var raw = new float[Config.FreqDim];
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Pow(10000.0, -(double)i / half);
            double arg = timestep * freq;
            raw[i] = (float)Math.Cos(arg);
            raw[half + i] = (float)Math.Sin(arg);
        }

        var h = ApplyLinearCpu(raw, 1, _timeEmbed0);
        for (int i = 0; i < h.Length; i++) h[i] /= (1.0f + MathF.Exp(-h[i]));
        var e = ApplyLinearCpu(h, 1, _timeEmbed2);

        var siluE = new float[Dim];
        for (int i = 0; i < Dim; i++) siluE[i] = e[i] / (1.0f + MathF.Exp(-e[i]));
        var e0 = ApplyLinearCpu(siluE, 1, _timeProj1);
        return (e, e0);
    }

    private float[] ProjectText(float[] textEmbeds, int seqLen)
    {
        var h = ApplyLinearCpu(textEmbeds, seqLen, _textEmbed0);
        ApplyTanhGeluInPlace(h);
        return ApplyLinearCpu(h, seqLen, _textEmbed2);
    }

    private float[] ProjectClipImage(float[] clipEmbeds, int seqLen)
    {
        var x = ApplyLayerNormCopy(clipEmbeds, seqLen, Config.ClipDim, _imgNorm0!.EffectiveW, _imgNorm0.EffectiveB!, 1e-5f);
        x = ApplyLinearCpu(x, seqLen, _imgLin1!);
        ApplyExactGeluInPlace(x);
        x = ApplyLinearCpu(x, seqLen, _imgLin3!);
        return ApplyLayerNormCopy(x, seqLen, Dim, _imgNorm4!.EffectiveW, _imgNorm4.EffectiveB!, 1e-5f);
    }

    private float[] ProjectAudio(float[] audioFirst, float[] audioLatter, int latentT)
    {
        var f1 = ApplyLinearCpu(audioFirst, 1, _audioProj1!);
        for (int i = 0; i < f1.Length; i++) if (f1[i] < 0f) f1[i] = 0f;

        int mid = _audioProj1!.Weight.OutC;
        var c = new float[latentT * mid];
        Array.Copy(f1, 0, c, 0, mid);
        int latterT = Math.Max(0, latentT - 1);
        if (latterT > 0)
        {
            var l1 = ApplyLinearCpu(audioLatter, latterT, _audioProj1Vf!);
            for (int i = 0; i < l1.Length; i++) if (l1[i] < 0f) l1[i] = 0f;
            Array.Copy(l1, 0, c, mid, l1.Length);
        }

        var h2 = ApplyLinearCpu(c, latentT, _audioProj2!);
        for (int i = 0; i < h2.Length; i++) if (h2[i] < 0f) h2[i] = 0f;

        var ctx = ApplyLinearCpu(h2, latentT, _audioProj3!);
        return ApplyLayerNormCopy(ctx, latentT * AudioContextTokens, AudioOutDim, _audioNorm!.EffectiveW, _audioNorm.EffectiveB!, 1e-5f);
    }

    private void Ensure3DRoPE(int frames, int tokenH, int tokenW)
    {
        if (_ropeF == frames && _ropeH == tokenH && _ropeW == tokenW) return;
        _ropeF = frames; _ropeH = tokenH; _ropeW = tokenW;

        int halfD = HeadDim / 2;
        int wPairs = halfD / 3;
        int hPairs = halfD / 3;
        int tPairs = halfD - wPairs - hPairs;

        int totalTokens = frames * tokenH * tokenW;
        _ropeCos = new float[totalTokens * halfD];
        _ropeSin = new float[totalTokens * halfD];

        for (int f = 0; f < frames; f++)
        {
            for (int th = 0; th < tokenH; th++)
            {
                for (int tw = 0; tw < tokenW; tw++)
                {
                    int bOff = (f * tokenH * tokenW + th * tokenW + tw) * halfD;
                    for (int k = 0; k < tPairs; k++)
                    {
                        double ang = f / Math.Pow(10000.0, (double)k / tPairs);
                        _ropeCos[bOff + k] = (float)Math.Cos(ang);
                        _ropeSin[bOff + k] = (float)Math.Sin(ang);
                    }
                    for (int k = 0; k < hPairs; k++)
                    {
                        double ang = th / Math.Pow(10000.0, (double)k / hPairs);
                        _ropeCos[bOff + tPairs + k] = (float)Math.Cos(ang);
                        _ropeSin[bOff + tPairs + k] = (float)Math.Sin(ang);
                    }
                    for (int k = 0; k < wPairs; k++)
                    {
                        double ang = tw / Math.Pow(10000.0, (double)k / wPairs);
                        _ropeCos[bOff + tPairs + hPairs + k] = (float)Math.Cos(ang);
                        _ropeSin[bOff + tPairs + hPairs + k] = (float)Math.Sin(ang);
                    }
                }
            }
        }
        _ropeUploaded = false;
    }

    // ==================== CPU Reference Execution (Parity + Fallback) ====================

    private float[] ExecuteBlocksCpu(
        float[] x, float[] timeE0,
        float[] txtProj, int txtLen,
        float[]? imgProj, int imgLen,
        float[]? audioTokens, int audioTokPerFrame,
        int humanNum, float[]? refTargetMasks,
        int latentT, int spatialTokens)
    {
        int totalTokens = latentT * spatialTokens;
        var normBuf = new float[totalTokens * Dim];
        var mod = new float[6 * Dim];
        float scale = 1.0f / MathF.Sqrt(HeadDim);

        bool hasClip = Config.HasClipVision && imgProj != null && imgLen > 0;
        bool hasAudio = Config.HasAudioCrossAttn && audioTokens != null && audioTokPerFrame > 0 && humanNum > 0;

        float[]? audioPos = null;
        if (hasAudio && humanNum == 2)
        {
            audioPos = new float[audioTokPerFrame];
            int half = audioTokPerFrame / 2;
            float p1 = Config.ClassInterval * 0.5f;
            float p2 = (Config.ClassRange - Config.ClassInterval + Config.ClassRange) * 0.5f;
            for (int i = 0; i < half; i++) audioPos[i] = p1;
            for (int i = half; i < audioTokPerFrame; i++) audioPos[i] = p2;
        }

        for (int bi = 0; bi < _blocks.Length; bi++)
        {
            var blk = _blocks[bi];
            for (int i = 0; i < mod.Length; i++) mod[i] = blk.EffectiveModulation[i] + timeE0[i];

            // 1. Self-Attention
            ApplyAdaLnCpu(x, normBuf, totalTokens, Dim, mod, 0, Dim);
            var q = ApplyLinearCpu(normBuf, totalTokens, blk.SelfQ);
            var k = ApplyLinearCpu(normBuf, totalTokens, blk.SelfK);
            var v = ApplyLinearCpu(normBuf, totalTokens, blk.SelfV);
            ApplyRmsNormInPlace(q, totalTokens, Dim, blk.SelfNormQ.EffectiveW, 1e-6f);
            ApplyRmsNormInPlace(k, totalTokens, Dim, blk.SelfNormK.EffectiveW, 1e-6f);
            Apply3DRoPEInPlace(q, totalTokens);
            Apply3DRoPEInPlace(k, totalTokens);

            var saOut = AttentionCpu(q, k, v, totalTokens, totalTokens, scale);
            var saProj = ApplyLinearCpu(saOut, totalTokens, blk.SelfO);
            for (int t = 0; t < totalTokens; t++)
                for (int d = 0; d < Dim; d++)
                    x[t * Dim + d] += saProj[t * Dim + d] * mod[2 * Dim + d];

            // Compute L-RoPE visual positions from Q & frame-0 K
            float[]? visualPos = null;
            if (hasAudio && humanNum == 2 && refTargetMasks != null)
            {
                var refMap = ComputeRefAttnMapCpu(q, k, refTargetMasks, totalTokens, spatialTokens, NumHeads, HeadDim, 3, scale);
                visualPos = ComputeLRoPEPositionsCpu(refMap, totalTokens, 0f, Config.ClassInterval, Config.ClassRange - Config.ClassInterval, Config.ClassRange, Config.ClassRange / 2);
            }

            // 2. I2V Cross-Attention (Text + optional CLIP)
            ApplyLayerNormInto(x, normBuf, totalTokens, Dim, blk.Norm3.EffectiveW, blk.Norm3.EffectiveB!, 1e-6f);
            var cq = ApplyLinearCpu(normBuf, totalTokens, blk.CrossQ);
            ApplyRmsNormInPlace(cq, totalTokens, Dim, blk.CrossNormQ.EffectiveW, 1e-6f);

            var kt = ApplyLinearCpu(txtProj, txtLen, blk.CrossK);
            var vt = ApplyLinearCpu(txtProj, txtLen, blk.CrossV);
            ApplyRmsNormInPlace(kt, txtLen, Dim, blk.CrossNormK.EffectiveW, 1e-6f);
            var xTxt = AttentionCpu(cq, kt, vt, totalTokens, txtLen, scale);

            float[] comb;
            if (hasClip && blk.CrossKImg != null && blk.CrossVImg != null && blk.CrossNormKImg != null)
            {
                var ki = ApplyLinearCpu(imgProj!, imgLen, blk.CrossKImg);
                var vi = ApplyLinearCpu(imgProj!, imgLen, blk.CrossVImg);
                ApplyRmsNormInPlace(ki, imgLen, Dim, blk.CrossNormKImg.EffectiveW, 1e-6f);
                var xImg = AttentionCpu(cq, ki, vi, totalTokens, imgLen, scale);
                comb = new float[totalTokens * Dim];
                for (int i = 0; i < comb.Length; i++) comb[i] = xTxt[i] + xImg[i];
            }
            else
            {
                comb = xTxt;
            }
            var caProj = ApplyLinearCpu(comb, totalTokens, blk.CrossO);
            for (int i = 0; i < x.Length; i++) x[i] += caProj[i];

            // 3. InfiniteTalk SingleStreamMutiAttention (Audio + L-RoPE)
            if (hasAudio && blk.NormX != null && blk.AudioQ != null && blk.AudioKv != null && blk.AudioProj != null)
            {
                ApplyLayerNormInto(x, normBuf, totalTokens, Dim, blk.NormX.EffectiveW, blk.NormX.EffectiveB!, 1e-6f);
                var aq = ApplyLinearCpu(normBuf, totalTokens, blk.AudioQ);
                var akv = ApplyLinearCpu(audioTokens!, latentT * audioTokPerFrame, blk.AudioKv);

                // Split interleaved [latentT * audioTokPerFrame, 2, Dim] -> K, V
                var ak = new float[latentT * audioTokPerFrame * Dim];
                var av = new float[latentT * audioTokPerFrame * Dim];
                int totalATok = latentT * audioTokPerFrame;
                for (int t = 0; t < totalATok; t++)
                {
                    Array.Copy(akv, t * 2 * Dim, ak, t * Dim, Dim);
                    Array.Copy(akv, (t * 2 + 1) * Dim, av, t * Dim, Dim);
                }

                if (humanNum == 2 && visualPos != null && audioPos != null)
                {
                    Apply1DRoPEInPlace(aq, visualPos, totalTokens, NumHeads, HeadDim, visualPos.Length, 10000.0f);
                    Apply1DRoPEInPlace(ak, audioPos, totalATok, NumHeads, HeadDim, audioPos.Length, 10000.0f);
                }

                var aOut = new float[totalTokens * Dim];
                for (int f = 0; f < latentT; f++)
                {
                    var qF = new float[spatialTokens * Dim];
                    var kF = new float[audioTokPerFrame * Dim];
                    var vF = new float[audioTokPerFrame * Dim];
                    Array.Copy(aq, f * spatialTokens * Dim, qF, 0, qF.Length);
                    Array.Copy(ak, f * audioTokPerFrame * Dim, kF, 0, kF.Length);
                    Array.Copy(av, f * audioTokPerFrame * Dim, vF, 0, vF.Length);
                    var oF = AttentionCpu(qF, kF, vF, spatialTokens, audioTokPerFrame, scale);
                    Array.Copy(oF, 0, aOut, f * spatialTokens * Dim, oF.Length);
                }
                var aProj = ApplyLinearCpu(aOut, totalTokens, blk.AudioProj);
                for (int i = 0; i < x.Length; i++) x[i] += aProj[i];
            }

            // 4. FFN
            ApplyAdaLnCpu(x, normBuf, totalTokens, Dim, mod, 3 * Dim, 4 * Dim);
            var ffnMid = ApplyLinearCpu(normBuf, totalTokens, blk.Ffn0);
            ApplyTanhGeluInPlace(ffnMid);
            var ffnOut = ApplyLinearCpu(ffnMid, totalTokens, blk.Ffn2);
            for (int t = 0; t < totalTokens; t++)
                for (int d = 0; d < Dim; d++)
                    x[t * Dim + d] += ffnOut[t * Dim + d] * mod[5 * Dim + d];
        }
        return x;
    }

    internal static float[] ComputeRefAttnMapCpu(
        ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> refMasks,
        int seqLen, int refLen, int numHeads, int headDim, int classNum, float scale)
    {
        var invSums = new float[classNum];
        for (int c = 0; c < classNum; c++)
        {
            double s = 0;
            for (int r = 0; r < refLen; r++) s += refMasks[c * refLen + r];
            invSums[c] = s > 1e-8 ? (float)(1.0 / s) : 0f;
        }

        var outMap = new float[classNum * seqLen];
        var scores = new float[refLen];
        float invH = 1.0f / numHeads;

        for (int h = 0; h < numHeads; h++)
        {
            for (int qt = 0; qt < seqLen; qt++)
            {
                int qOff = (qt * numHeads + h) * headDim;
                float maxS = float.NegativeInfinity;
                for (int r = 0; r < refLen; r++)
                {
                    int kOff = (r * numHeads + h) * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
                    float s = dot * scale;
                    scores[r] = s;
                    if (s > maxS) maxS = s;
                }
                double sumE = 0;
                for (int r = 0; r < refLen; r++)
                {
                    float e = MathF.Exp(scores[r] - maxS);
                    scores[r] = e;
                    sumE += e;
                }
                double invE = sumE > 0 ? 1.0 / sumE : 0;
                for (int c = 0; c < classNum; c++)
                {
                    double ms = 0;
                    int mOff = c * refLen;
                    for (int r = 0; r < refLen; r++) ms += scores[r] * refMasks[mOff + r];
                    outMap[c * seqLen + qt] += (float)(ms * invE * invSums[c] * invH);
                }
            }
        }
        return outMap;
    }

    internal static float[] ComputeLRoPEPositionsCpu(
        ReadOnlySpan<float> attnMap, int seqLen,
        float h1Min, float h1Max, float h2Min, float h2Max, float bakPos)
    {
        float min0 = float.PositiveInfinity, max0 = float.NegativeInfinity;
        float min1 = float.PositiveInfinity, max1 = float.NegativeInfinity;
        for (int i = 0; i < seqLen; i++)
        {
            float v0 = attnMap[i];
            float v1 = attnMap[seqLen + i];
            if (v0 < min0) min0 = v0;
            if (v0 > max0) max0 = v0;
            if (v1 < min1) min1 = v1;
            if (v1 > max1) max1 = v1;
        }
        float inv0 = (h1Max - h1Min) / (max0 - min0 + 1e-8f);
        float inv1 = (h2Max - h2Min) / (max1 - min1 + 1e-8f);

        var pos = new float[seqLen];
        for (int i = 0; i < seqLen; i++)
        {
            float m0 = attnMap[i];
            float m1 = attnMap[seqLen + i];
            float m2 = attnMap[2 * seqLen + i];
            int best = 0;
            float bv = m0;
            if (m1 > bv) { best = 1; bv = m1; }
            if (m2 > bv) { best = 2; }
            pos[i] = best == 0 ? (m0 - min0) * inv0 + h1Min
                   : best == 1 ? (m1 - min1) * inv1 + h2Min
                   : bakPos;
        }
        return pos;
    }

    internal static void Apply1DRoPEInPlace(
        Span<float> data, ReadOnlySpan<float> pos,
        int totalTokens, int numHeads, int headDim, int posLen, float baseTheta)
    {
        int half = headDim / 2;
        for (int t = 0; t < totalTokens; t++)
        {
            float p = pos[t % posLen];
            for (int j = 0; j < half; j++)
            {
                float invFreq = MathF.Pow(baseTheta, -(2f * j) / headDim);
                float ang = p * invFreq;
                float c = MathF.Cos(ang);
                float s = MathF.Sin(ang);
                for (int h = 0; h < numHeads; h++)
                {
                    int idx = (t * numHeads + h) * headDim + 2 * j;
                    float x0 = data[idx];
                    float x1 = data[idx + 1];
                    data[idx] = x0 * c - x1 * s;
                    data[idx + 1] = x1 * c + x0 * s;
                }
            }
        }
    }

    private float[] ApplyHeadAndUnpatchify(float[] tokens, float[] timeE, int latentT, int H, int W)
    {
        int tokenH = H / PatchH;
        int tokenW = W / PatchW;
        int totalTokens = latentT * tokenH * tokenW;
        var norm = new float[totalTokens * Dim];
        var mod = new float[2 * Dim];
        for (int i = 0; i < mod.Length; i++) mod[i] = _headModEffective[i] + timeE[i % Dim];

        ApplyAdaLnCpu(tokens, norm, totalTokens, Dim, mod, 0, Dim);
        var patchOut = ApplyLinearCpu(norm, totalTokens, _headLin);

        int hw = H * W;
        var outLat = new float[latentT * OutChannels * hw];
        for (int f = 0; f < latentT; f++)
        {
            for (int th = 0; th < tokenH; th++)
            {
                for (int tw = 0; tw < tokenW; tw++)
                {
                    int tok = f * tokenH * tokenW + th * tokenW + tw;
                    int pOff = tok * PatchH * PatchW * OutChannels;
                    int idx = 0;
                    for (int py = 0; py < PatchH; py++)
                    {
                        for (int px = 0; px < PatchW; px++)
                        {
                            int y = th * PatchH + py;
                            int x = tw * PatchW + px;
                            for (int c = 0; c < OutChannels; c++)
                                outLat[(f * OutChannels + c) * hw + y * W + x] = patchOut[pOff + idx++];
                        }
                    }
                }
            }
        }
        return outLat;
    }

    private float[] ApplyLinearCpu(float[] x, int batchSize, LinearDesc lin)
    {
        int inC = lin.Weight.InC;
        int outC = lin.Weight.OutC;
        var y = new float[batchSize * outC];
        fixed (float* px = x) fixed (float* py = y)
        {
            QuantKernels.MatMulBatch(lin.Weight.QuantType, lin.Weight.DataPtr(), px, py, inC, outC, batchSize);
        }
        if (lin.DiffWeight != null && MathF.Abs(_loraScale) > 1e-6f)
        {
            var dw = lin.DiffWeight;
            float sc = _loraScale;
            Parallel.For(0, batchSize, b =>
            {
                int xOff = b * inC;
                int yOff = b * outC;
                for (int o = 0; o < outC; o++)
                {
                    double s = 0;
                    int wOff = o * inC;
                    for (int k = 0; k < inC; k++) s += x[xOff + k] * dw[wOff + k];
                    y[yOff + o] += sc * (float)s;
                }
            });
        }
        if (lin.Lora != null && MathF.Abs(_loraScale) > 1e-6f)
        {
            var l = lin.Lora;
            float effScale = _loraScale * l.AlphaScale;
            var mid = new float[batchSize * l.Rank];
            Parallel.For(0, batchSize, b =>
            {
                int xOff = b * inC;
                int mOff = b * l.Rank;
                for (int r = 0; r < l.Rank; r++)
                {
                    double s = 0;
                    int dOff = r * inC;
                    for (int k = 0; k < inC; k++)
                        s += x[xOff + k] * (float)BitConverter.UInt16BitsToHalf(l.DownF16[dOff + k]);
                    mid[mOff + r] = (float)s;
                }
                int yOff = b * outC;
                for (int o = 0; o < outC; o++)
                {
                    double s = 0;
                    int uOff = o * l.Rank;
                    for (int r = 0; r < l.Rank; r++)
                        s += mid[mOff + r] * (float)BitConverter.UInt16BitsToHalf(l.UpF16[uOff + r]);
                    y[yOff + o] += effScale * (float)s;
                }
            });
        }
        var bias = lin.EffectiveBias;
        if (bias.Length == outC)
        {
            Parallel.For(0, batchSize, b =>
            {
                int off = b * outC;
                for (int o = 0; o < outC; o++) y[off + o] += bias[o];
            });
        }
        return y;
    }

    private float[] AttentionCpu(float[] q, float[] k, float[] v, int qLen, int kvLen, float scale)
    {
        var outArr = new float[qLen * Dim];
        int nh = NumHeads, hd = HeadDim;
        Parallel.For(0, nh, h =>
        {
            var scores = new float[kvLen];
            for (int qt = 0; qt < qLen; qt++)
            {
                int qOff = (qt * nh + h) * hd;
                float maxS = float.NegativeInfinity;
                for (int kt = 0; kt < kvLen; kt++)
                {
                    int kOff = (kt * nh + h) * hd;
                    float dot = 0f;
                    for (int d = 0; d < hd; d++) dot += q[qOff + d] * k[kOff + d];
                    float s = dot * scale;
                    scores[kt] = s;
                    if (s > maxS) maxS = s;
                }
                float sumE = 0f;
                for (int kt = 0; kt < kvLen; kt++)
                {
                    float e = MathF.Exp(scores[kt] - maxS);
                    scores[kt] = e;
                    sumE += e;
                }
                float inv = sumE > 0f ? 1f / sumE : 0f;
                for (int d = 0; d < hd; d++)
                {
                    float acc = 0f;
                    for (int kt = 0; kt < kvLen; kt++)
                        acc += scores[kt] * v[(kt * nh + h) * hd + d];
                    outArr[qOff + d] = acc * inv;
                }
            }
        });
        return outArr;
    }

    private void Apply3DRoPEInPlace(float[] qk, int totalTokens)
    {
        int halfD = HeadDim / 2;
        int nh = NumHeads, hd = HeadDim;
        Parallel.For(0, totalTokens, t =>
        {
            int cOff = t * halfD;
            for (int h = 0; h < nh; h++)
            {
                int baseOff = (t * nh + h) * hd;
                for (int p = 0; p < halfD; p++)
                {
                    float x0 = qk[baseOff + 2 * p];
                    float x1 = qk[baseOff + 2 * p + 1];
                    float c = _ropeCos[cOff + p];
                    float s = _ropeSin[cOff + p];
                    qk[baseOff + 2 * p] = x0 * c - x1 * s;
                    qk[baseOff + 2 * p + 1] = x0 * s + x1 * c;
                }
            }
        });
    }

    private static void ApplyAdaLnCpu(float[] src, float[] dst, int tokens, int dim, float[] mod, int shiftOff, int scaleOff)
    {
        Parallel.For(0, tokens, t =>
        {
            int off = t * dim;
            double mean = 0;
            for (int i = 0; i < dim; i++) mean += src[off + i];
            mean /= dim;
            double var = 0;
            for (int i = 0; i < dim; i++) { double d = src[off + i] - mean; var += d * d; }
            float inv = 1.0f / MathF.Sqrt((float)(var / dim) + 1e-6f);
            for (int i = 0; i < dim; i++)
                dst[off + i] = (src[off + i] - (float)mean) * inv * (1.0f + mod[scaleOff + i]) + mod[shiftOff + i];
        });
    }

    private static void ApplyLayerNormInto(float[] src, float[] dst, int tokens, int dim, float[] w, float[] b, float eps)
    {
        Parallel.For(0, tokens, t =>
        {
            int off = t * dim;
            double mean = 0;
            for (int i = 0; i < dim; i++) mean += src[off + i];
            mean /= dim;
            double var = 0;
            for (int i = 0; i < dim; i++) { double d = src[off + i] - mean; var += d * d; }
            float inv = 1.0f / MathF.Sqrt((float)(var / dim) + eps);
            for (int i = 0; i < dim; i++)
                dst[off + i] = (src[off + i] - (float)mean) * inv * w[i] + b[i];
        });
    }

    private static float[] ApplyLayerNormCopy(float[] src, int tokens, int dim, float[] w, float[] b, float eps)
    {
        var dst = new float[src.Length];
        ApplyLayerNormInto(src, dst, tokens, dim, w, b, eps);
        return dst;
    }

    private static void ApplyRmsNormInPlace(float[] data, int tokens, int dim, float[] w, float eps)
    {
        Parallel.For(0, tokens, t =>
        {
            int off = t * dim;
            double sq = 0;
            for (int i = 0; i < dim; i++) { float v = data[off + i]; sq += (double)v * v; }
            float inv = 1.0f / MathF.Sqrt((float)(sq / dim) + eps);
            for (int i = 0; i < dim; i++) data[off + i] *= inv * w[i];
        });
    }

    private static void ApplyTanhGeluInPlace(float[] x)
    {
        const float k = 0.7978845608f; // sqrt(2/pi)
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1.0f + MathF.Tanh(k * (v + 0.044715f * v * v * v)));
        }
    }

    private static void ApplyExactGeluInPlace(float[] x)
    {
        // Fast high-precision erf approx matches WanAudioDiT GELU
        const float k = 0.7978845608f;
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1.0f + MathF.Tanh(k * (v + 0.044715f * v * v * v)));
        }
    }

    private static (int InC, int OutC) GetGgufMatrixDims(GgufTensorInfo w)
    {
        if (w.Dimensions.Length == 1) return (1, (int)w.Dimensions[0]);
        if (w.Dimensions.Length == 2) return ((int)w.Dimensions[0], (int)w.Dimensions[1]);
        int nRows = (int)w.Dimensions[^1];
        int nCols = 1;
        for (int i = 0; i < w.Dimensions.Length - 1; i++) nCols *= (int)w.Dimensions[i];
        return (nCols, nRows);
    }

    private static long GetGgufElementCount(GgufTensorInfo w)
    {
        long n = 1;
        for (int i = 0; i < w.Dimensions.Length; i++) n *= (long)w.Dimensions[i];
        return n;
    }

    private static long GetTensorByteSize(GgufType type, long elems) => type switch
    {
        GgufType.F32 => elems * 4,
        GgufType.F16 or GgufType.BF16 => elems * 2,
        GgufType.Q8_0 => (elems / 32) * 34,
        GgufType.Q4_0 => (elems / 32) * 18,
        GgufType.Q4_1 => (elems / 32) * 20,
        GgufType.Q5_0 => (elems / 32) * 22,
        GgufType.Q5_1 => (elems / 32) * 24,
        GgufType.Q2_K => (elems / 256) * 84,
        GgufType.Q3_K => (elems / 256) * 110,
        GgufType.Q4_K => (elems / 256) * 144,
        GgufType.Q5_K => (elems / 256) * 176,
        GgufType.Q6_K => (elems / 256) * 210,
        _ => throw new NotSupportedException($"Unsupported GGUF tensor type {type}.")
    };

    private static void DecodeGgufToFloat32(byte* src, GgufType type, int elems, Span<float> dst)
    {
        switch (type)
        {
            case GgufType.F32:
                new ReadOnlySpan<float>((float*)src, elems).CopyTo(dst);
                break;
            case GgufType.F16:
                for (int i = 0; i < elems; i++) dst[i] = (float)((Half*)src)[i];
                break;
            case GgufType.BF16:
                for (int i = 0; i < elems; i++) dst[i] = BitConverter.UInt32BitsToSingle((uint)((ushort*)src)[i] << 16);
                break;
            default:
                throw new NotSupportedException($"Expected floating-point GGUF tensor, got {type}.");
        }
    }

    private static ushort[] ConvertPointerToF16Array(byte* src, string dtype, int elems)
    {
        var dst = new ushort[elems];
        switch (dtype)
        {
            case "F16":
                fixed (ushort* p = dst) Buffer.MemoryCopy(src, p, elems * sizeof(ushort), elems * sizeof(ushort));
                break;
            case "BF16":
                ushort* bp = (ushort*)src;
                for (int i = 0; i < elems; i++)
                {
                    float f = BitConverter.UInt32BitsToSingle((uint)bp[i] << 16);
                    dst[i] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(f, -65504f, 65504f));
                }
                break;
            case "F32":
                float* fp = (float*)src;
                for (int i = 0; i < elems; i++)
                    dst[i] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(fp[i], -65504f, 65504f));
                break;
            default:
                throw new NotSupportedException($"Unsupported dtype '{dtype}' for FP16 conversion.");
        }
        return dst;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        DisposeGpu();
        DisposeMetal();
        foreach (var h in _pinnedHandles) if (h.IsAllocated) h.Free();
        _pinnedHandles.Clear();
        _baseGguf?.Dispose(); _baseGguf = null;
        _infTalkStore?.Dispose(); _infTalkStore = null;
        _loraStore?.Dispose(); _loraStore = null;
    }
}
