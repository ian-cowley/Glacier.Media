namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Threading.Tasks;
using Glacier.Inference.Quant;
using Glacier.Media.Video.Ltx2;

/// <summary>
/// Spatially-masked audio conditioning track for multi-speaker wide shots in <see cref="WanAudioDiT.ForwardMultiSpeaker"/>.
/// </summary>
/// <param name="AudioFirst">First-frame Wav2Vec2 features <c>[5 * 12 * 768]</c>.</param>
/// <param name="AudioLatter">Latter-frame Wav2Vec2 features <c>[(latentT - 1) * 8 * 12 * 768]</c>.</param>
/// <param name="SpatialMask">Per-patch-token spatial weight in <c>[0, 1]</c>, row-major <c>[tokenH * tokenW]</c>.</param>
public sealed record SpeakerAudioCondition(
    float[] AudioFirst,
    float[] AudioLatter,
    float[] SpatialMask);

/// <summary>
/// Pure .NET 10 Native AOT implementation of <c>WanTransformerAudioMask3DModel</c>
/// (EchoMimicV3-Flash-Pro, 30 layers, <c>dim=1536</c>, <c>in_channels=36</c>, <c>out_channels=16</c>).
/// Runs natively on NVIDIA CUDA / AMD ROCm/HIP with 100% VRAM-resident FP16 weights,
/// FP16 Tensor-Core GEMMs (<c>gemm_f16_mma_async</c>), FlashAttention-2, per-shot cached
/// <c>K_txt/V_txt/K_img/V_img</c> cross-attention projections, optional TeaCache, and exact
/// deterministic CPU SIMD fallback for unit parity testing.
/// </summary>
public sealed unsafe partial class WanAudioDiT : IDisposable
{
    public const int DefaultDim = 1536;
    public const int DefaultFfnDim = 8960;
    public const int DefaultNumHeads = 12;
    public const int DefaultNumLayers = 30;
    public const int DefaultInChannels = 36;  // 16 noisy + 4 mask + 16 masked_video
    public const int DefaultOutChannels = 16;
    public const int PatchH = 2;
    public const int PatchW = 2;
    public const int TextDim = 4096;
    public const int TextLen = 512;
    public const int ClipDim = 1280;
    public const int ClipSeqLen = 257;
    public const int FreqDim = 256;
    public const int AudioSeqLenFirst = 5;
    public const int AudioSeqLenLatter = 8;
    public const int AudioLayers = 12;
    public const int AudioChannels = 768;
    public const int AudioContextTokens = 32;
    public const int AudioMidDim = 512;

    // TeaCache polynomial coefficients for Wan2.1-Fun-V1.1-1.3B (from antgroup/echomimic_v3 src/cache_utils.py)
    private static readonly double[] TeaCacheCoeffs =
    [
        -5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02
    ];

    public int Dim { get; }
    public int FfnDim { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int NumLayers { get; }
    public int InChannels { get; }
    public int OutChannels { get; }
    public int AudioTokenCount { get; }

    public bool IsGpuAccelerated => (_gpu != null && _gpuWeightsReady) || IsMetalAccelerated;
    public string ActiveBackend => (_gpu != null && _gpuWeightsReady) ? _gpu.ActiveBackend : (IsMetalAccelerated ? "Metal" : "Cpu");
    public string? GpuDeviceName => _gpu?.DeviceName ?? _metalCtx?.DeviceName;
    public int TeaCacheSkipCount { get; private set; }
    public ulong WeightVramBytes { get; private set; }

    // Architecture / weights
    private sealed class LinearW
    {
        public float[] W = Array.Empty<float>(); // [outC, inC]
        public float[] B = Array.Empty<float>(); // [outC]
        public int OutC, InC;
        public IntPtr D_W16;
        public IntPtr D_B32;
    }

    private sealed class BlockW
    {
        public LinearW SelfQ = null!, SelfK = null!, SelfV = null!, SelfO = null!;
        public float[] SelfNormQ = null!, SelfNormK = null!;
        public IntPtr D_SelfNormQ, D_SelfNormK;

        public float[] Norm3W = null!, Norm3B = null!;
        public IntPtr D_Norm3W, D_Norm3B;

        public LinearW CrossQ = null!, CrossK = null!, CrossV = null!, CrossO = null!;
        public LinearW CrossKImg = null!, CrossVImg = null!;
        public LinearW CrossKAudio = null!, CrossVAudio = null!;
        public float[] CrossNormQ = null!, CrossNormK = null!, CrossNormKImg = null!, CrossNormKAudio = null!;
        public IntPtr D_CrossNormQ, D_CrossNormK, D_CrossNormKImg, D_CrossNormKAudio;

        public LinearW Ffn0 = null!, Ffn2 = null!;
        public float[] Modulation = null!; // [6 * Dim]

        // Cached per-shot K/V projections for constant text & CLIP embeddings (HUGE speedup!)
        public IntPtr D_CachedKTxt, D_CachedVTxt;
        public IntPtr D_CachedKImg, D_CachedVImg;
    }

    private readonly float[] _patchEmbedW; // [Dim, InChannels * 2 * 2]
    private readonly float[] _patchEmbedB; // [Dim]
    private readonly LinearW _textEmbed0, _textEmbed2;
    private readonly LinearW _timeEmbed0, _timeEmbed2, _timeProj1;
    private readonly float[] _imgNorm0W, _imgNorm0B, _imgNorm4W, _imgNorm4B;
    private readonly LinearW _imgLin1, _imgLin3;
    private readonly LinearW _audioProj1, _audioProj1Vf, _audioProj2, _audioProj3;
    private readonly float[] _audioNormW, _audioNormB;
    private readonly BlockW[] _blocks;
    private readonly float[] _headMod; // [2 * Dim]
    private readonly LinearW _headLin;

    // Cached conditioning across denoising steps
    private float[]? _cachedTxtRef;
    private float[]? _cachedTxtProj;
    private float[]? _cachedImgRef;
    private float[]? _cachedImgProj;
    private float[]? _cachedAudioRef;
    private float[]? _cachedAudioTokens;
    private int _cachedAudioLatentT;
    private readonly Dictionary<float[], (int LatentT, float[] Tokens)> _audioTokensCache = new();
    private bool _kvCacheValid;

    // 3D RoPE cache (with optional RIFLEx)
    private int _ropeF = -1, _ropeH = -1, _ropeW = -1, _ropeRiflexK = -1;
    private float[] _ropeCos = Array.Empty<float>();
    private float[] _ropeSin = Array.Empty<float>();

    // TeaCache state
    private bool _teaCacheEnabled;
    private double _teaCacheThresh = 0.1;
    private int _teaCacheSkipStart = 5;
    private int _teaCacheTotalSteps = 8;
    private int _teaCacheCallCount;
    private bool _teaCacheShouldCalc = true;
    private double _teaCacheAccumL1;
    private float[]? _teaCachePrevMod;
    private float[]? _teaCachePrevResCond;
    private float[]? _teaCachePrevResUncond;

    private bool _disposed;

    private WanAudioDiT(
        int dim, int ffnDim, int numHeads, int numLayers, int inChannels, int outChannels, int audioTokenCount,
        float[] patchEmbedW, float[] patchEmbedB,
        LinearW textEmbed0, LinearW textEmbed2,
        LinearW timeEmbed0, LinearW timeEmbed2, LinearW timeProj1,
        float[] imgNorm0W, float[] imgNorm0B, LinearW imgLin1, LinearW imgLin3, float[] imgNorm4W, float[] imgNorm4B,
        LinearW audioProj1, LinearW audioProj1Vf, LinearW audioProj2, LinearW audioProj3, float[] audioNormW, float[] audioNormB,
        BlockW[] blocks,
        float[] headMod, LinearW headLin,
        MediaDevicePreference devicePreference)
    {
        Dim = dim; FfnDim = ffnDim; NumHeads = numHeads; HeadDim = dim / numHeads;
        NumLayers = numLayers; InChannels = inChannels; OutChannels = outChannels;
        AudioTokenCount = audioTokenCount;

        _patchEmbedW = patchEmbedW; _patchEmbedB = patchEmbedB;
        _textEmbed0 = textEmbed0; _textEmbed2 = textEmbed2;
        _timeEmbed0 = timeEmbed0; _timeEmbed2 = timeEmbed2; _timeProj1 = timeProj1;
        _imgNorm0W = imgNorm0W; _imgNorm0B = imgNorm0B; _imgLin1 = imgLin1; _imgLin3 = imgLin3;
        _imgNorm4W = imgNorm4W; _imgNorm4B = imgNorm4B;
        _audioProj1 = audioProj1; _audioProj1Vf = audioProj1Vf; _audioProj2 = audioProj2; _audioProj3 = audioProj3;
        _audioNormW = audioNormW; _audioNormB = audioNormB;
        _blocks = blocks;
        _headMod = headMod; _headLin = headLin;

        InitializeGpu(devicePreference);
        if (!IsGpuAccelerated) TryInitMetal(devicePreference);
    }

    public static WanAudioDiT Open(string safetensorsPath, MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        using var store = ShardedSafetensorsStore.Open(safetensorsPath);

        string pfx = store.Contains("patch_embedding.weight") ? string.Empty :
            store.Contains("model.diffusion_model.patch_embedding.weight") ? "model.diffusion_model." :
            throw new InvalidDataException($"Unrecognized EchoMimicV3 safetensors layout in '{safetensorsPath}'.");

        var patchInfo = store.GetTensorInfo(pfx + "patch_embedding.weight");
        int dim = (int)patchInfo.Shape[0];
        int inCh = (int)patchInfo.Shape[1];
        float[] patchW = store.ReadAsFloat32Array(pfx + "patch_embedding.weight");
        float[] patchB = store.ReadAsFloat32Array(pfx + "patch_embedding.bias");

        int ffnDim = (int)store.GetTensorInfo(pfx + "blocks.0.ffn.0.weight").Shape[0];
        int numHeads = Math.Max(1, dim / 128);
        int numLayers = 0;
        while (store.Contains($"{pfx}blocks.{numLayers}.self_attn.q.weight")) numLayers++;
        if (numLayers == 0) throw new InvalidDataException("No transformer blocks found in safetensors.");

        LinearW LoadLin(string keyPrefix)
        {
            var info = store.GetTensorInfo(pfx + keyPrefix + ".weight");
            return new LinearW
            {
                W = store.ReadAsFloat32Array(pfx + keyPrefix + ".weight"),
                B = store.ReadAsFloat32Array(pfx + keyPrefix + ".bias"),
                OutC = (int)info.Shape[0],
                InC = (int)info.Shape[1],
            };
        }

        var headLin = LoadLin("head.head");
        int outCh = headLin.OutC / (PatchH * PatchW);

        var audioProj3 = LoadLin("audio_injection.proj3");
        int audioTokens = audioProj3.OutC / dim;

        var blocks = new BlockW[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            string b = $"blocks.{i}.";
            blocks[i] = new BlockW
            {
                SelfQ = LoadLin(b + "self_attn.q"),
                SelfK = LoadLin(b + "self_attn.k"),
                SelfV = LoadLin(b + "self_attn.v"),
                SelfO = LoadLin(b + "self_attn.o"),
                SelfNormQ = store.ReadAsFloat32Array(pfx + b + "self_attn.norm_q.weight"),
                SelfNormK = store.ReadAsFloat32Array(pfx + b + "self_attn.norm_k.weight"),
                Norm3W = store.ReadAsFloat32Array(pfx + b + "norm3.weight"),
                Norm3B = store.ReadAsFloat32Array(pfx + b + "norm3.bias"),
                CrossQ = LoadLin(b + "cross_attn.q"),
                CrossK = LoadLin(b + "cross_attn.k"),
                CrossV = LoadLin(b + "cross_attn.v"),
                CrossO = LoadLin(b + "cross_attn.o"),
                CrossKImg = LoadLin(b + "cross_attn.k_img"),
                CrossVImg = LoadLin(b + "cross_attn.v_img"),
                CrossKAudio = LoadLin(b + "cross_attn.k_audio"),
                CrossVAudio = LoadLin(b + "cross_attn.v_audio"),
                CrossNormQ = store.ReadAsFloat32Array(pfx + b + "cross_attn.norm_q.weight"),
                CrossNormK = store.ReadAsFloat32Array(pfx + b + "cross_attn.norm_k.weight"),
                CrossNormKImg = store.ReadAsFloat32Array(pfx + b + "cross_attn.norm_k_img.weight"),
                CrossNormKAudio = store.ReadAsFloat32Array(pfx + b + "cross_attn.norm_k_audio.weight"),
                Ffn0 = LoadLin(b + "ffn.0"),
                Ffn2 = LoadLin(b + "ffn.2"),
                Modulation = store.ReadAsFloat32Array(pfx + b + "modulation"),
            };
        }

        // EchoMimicV3 safetensors stores img_emb.proj.{0,1,3,4} and audio_injection.{proj1,proj1_vf,proj2,proj3,norm}
        string imgP = store.Contains(pfx + "img_emb.proj.1.weight") ? "img_emb.proj." : "img_emb.";
        string aNormWKey = pfx + "audio_injection.norm.weight";
        float[] aNormW = store.Contains(aNormWKey) ? store.ReadAsFloat32Array(aNormWKey) : OnesArray(dim);
        float[] aNormB = store.Contains(pfx + "audio_injection.norm.bias") ? store.ReadAsFloat32Array(pfx + "audio_injection.norm.bias") : new float[dim];

        return new WanAudioDiT(
            dim, ffnDim, numHeads, numLayers, inCh, outCh, audioTokens,
            patchW, patchB,
            LoadLin("text_embedding.0"), LoadLin("text_embedding.2"),
            LoadLin("time_embedding.0"), LoadLin("time_embedding.2"), LoadLin("time_projection.1"),
            store.ReadAsFloat32Array(pfx + imgP + "0.weight"),
            store.ReadAsFloat32Array(pfx + imgP + "0.bias"),
            LoadLin(imgP + "1"), LoadLin(imgP + "3"),
            store.ReadAsFloat32Array(pfx + imgP + "4.weight"),
            store.ReadAsFloat32Array(pfx + imgP + "4.bias"),
            LoadLin("audio_injection.proj1"), LoadLin("audio_injection.proj1_vf"),
            LoadLin("audio_injection.proj2"), audioProj3, aNormW, aNormB,
            blocks,
            store.ReadAsFloat32Array(pfx + "head.modulation"),
            headLin,
            devicePreference);
    }

    /// <summary>
    /// Creates a tiny synthetic <see cref="WanAudioDiT"/> matching exact kernel geometry for fast CPU-vs-GPU parity tests.
    /// </summary>
    internal static WanAudioDiT CreateSynthetic(
        int dim = 256, int ffnDim = 512, int numHeads = 2, int numLayers = 2,
        int audioMidDim = 64, int audioTokens = 16, int inChannels = DefaultInChannels, int outChannels = DefaultOutChannels,
        int audioInFirst = 64, int audioInLatter = 96, int textDim = 128, int clipDim = 128,
        int seed = 7, MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        var rng = new Random(seed);
        float[] Rand(int n, float s = 0.03f)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s;
            return a;
        }
        LinearW Lin(int outC, int inC, float s = 0.03f) => new() { W = Rand(outC * inC, s), B = Rand(outC, 0.01f), OutC = outC, InC = inC };

        var blocks = new BlockW[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            blocks[i] = new BlockW
            {
                SelfQ = Lin(dim, dim), SelfK = Lin(dim, dim), SelfV = Lin(dim, dim), SelfO = Lin(dim, dim),
                SelfNormQ = OnesArray(dim), SelfNormK = OnesArray(dim),
                Norm3W = OnesArray(dim), Norm3B = new float[dim],
                CrossQ = Lin(dim, dim), CrossK = Lin(dim, dim), CrossV = Lin(dim, dim), CrossO = Lin(dim, dim),
                CrossKImg = Lin(dim, dim), CrossVImg = Lin(dim, dim),
                CrossKAudio = Lin(dim, dim), CrossVAudio = Lin(dim, dim),
                CrossNormQ = OnesArray(dim), CrossNormK = OnesArray(dim),
                CrossNormKImg = OnesArray(dim), CrossNormKAudio = OnesArray(dim),
                Ffn0 = Lin(ffnDim, dim), Ffn2 = Lin(dim, ffnDim),
                Modulation = Rand(6 * dim, 0.02f),
            };
        }

        return new WanAudioDiT(
            dim, ffnDim, numHeads, numLayers, inChannels, outChannels, audioTokens,
            Rand(dim * inChannels * PatchH * PatchW), Rand(dim, 0.01f),
            Lin(dim, textDim), Lin(dim, dim),
            Lin(dim, FreqDim), Lin(dim, dim), Lin(6 * dim, dim),
            OnesArray(clipDim), new float[clipDim], Lin(clipDim, clipDim), Lin(dim, clipDim),
            OnesArray(dim), new float[dim],
            Lin(audioMidDim, audioInFirst), Lin(audioMidDim, audioInLatter),
            Lin(audioMidDim, audioMidDim), Lin(audioTokens * dim, audioMidDim),
            OnesArray(dim), new float[dim],
            blocks,
            Rand(2 * dim, 0.02f), Lin(outChannels * PatchH * PatchW, dim),
            devicePreference);
    }

    public void ConfigureTeaCache(bool enabled, int totalSteps = 8, double relL1Thresh = 0.1, int numSkipStartSteps = 5)
    {
        _teaCacheEnabled = enabled;
        _teaCacheTotalSteps = Math.Max(1, totalSteps);
        _teaCacheThresh = relL1Thresh;
        _teaCacheSkipStart = numSkipStartSteps;
        ResetCaches();
    }

    public void ResetCaches()
    {
        _cachedTxtRef = null; _cachedTxtProj = null;
        _cachedImgRef = null; _cachedImgProj = null;
        _cachedAudioRef = null; _cachedAudioTokens = null;
        _audioTokensCache.Clear();
        _kvCacheValid = false;
        _mKvCacheValid = false;
        _teaCacheCallCount = 0;
        _teaCacheShouldCalc = true;
        _teaCacheAccumL1 = 0;
        _teaCachePrevMod = null;
        _teaCachePrevResCond = null;
        _teaCachePrevResUncond = null;
        TeaCacheSkipCount = 0;
    }

    /// <summary>
    /// Advances the TeaCache denoising step counter ONCE per denoising step (outside the cond/uncond CFG branches).
    /// </summary>
    public void AdvanceTeaCacheStep()
    {
        if (!_teaCacheEnabled) return;
        _teaCacheCallCount++;
        if (_teaCacheCallCount >= _teaCacheTotalSteps)
        {
            _teaCacheCallCount = 0;
            _teaCacheAccumL1 = 0;
            _teaCachePrevMod = null;
            _teaCachePrevResCond = null;
            _teaCachePrevResUncond = null;
        }
    }

    /// <summary>
    /// Converts raw <c>[videoLength, 5, 12, 768]</c> Wav2Vec2 windows into EchoMimicV3 <c>get_ai2v_audio</c>
    /// first-frame <c>[1, 5*12*768]</c> and latter-frame <c>[latentT-1, 8*12*768]</c> flattened arrays.
    /// </summary>
    public static (float[] FirstFrame, float[] LatterFrames) PackAi2vAudio(
        float[] audioWindows, int videoLength, int latentT, int layers = AudioLayers, int channels = AudioChannels)
    {
        const int window = AudioSeqLenFirst; // 5
        const int mid = window / 2;          // 2
        int feat = layers * channels;
        int winStride = window * feat;

        var first = new float[AudioSeqLenFirst * feat];
        Array.Copy(audioWindows, 0, first, 0, Math.Min(first.Length, audioWindows.Length));

        int latterCount = Math.Max(0, latentT - 1);
        var latter = new float[latterCount * AudioSeqLenLatter * feat];
        for (int g = 0; g < latterCount; g++)
        {
            int dstOff = g * AudioSeqLenLatter * feat;
            int f0 = 1 + g * 4;
            int f1 = f0 + 1;
            int f2 = f0 + 2;
            int f3 = f0 + 3;

            // Sub-frame 0: window [0..2] (3 tokens)
            for (int w = 0; w <= mid; w++)
            {
                Array.Copy(audioWindows, Math.Min(f0, videoLength - 1) * winStride + w * feat, latter, dstOff, feat);
                dstOff += feat;
            }
            // Sub-frame 1: window [2] (1 token)
            Array.Copy(audioWindows, Math.Min(f1, videoLength - 1) * winStride + mid * feat, latter, dstOff, feat);
            dstOff += feat;
            // Sub-frame 2: window [2] (1 token)
            Array.Copy(audioWindows, Math.Min(f2, videoLength - 1) * winStride + mid * feat, latter, dstOff, feat);
            dstOff += feat;
            // Sub-frame 3: window [2..4] (3 tokens)
            for (int w = mid; w < window; w++)
            {
                Array.Copy(audioWindows, Math.Min(f3, videoLength - 1) * winStride + w * feat, latter, dstOff, feat);
                dstOff += feat;
            }
        }
        return (first, latter);
    }

    /// <summary>
    /// Runs a single denoising forward pass predicting flow velocity <c>[latentT, outChannels, latentH, latentW]</c>.
    /// </summary>
    public float[] Forward(
        ReadOnlySpan<float> xNoisy,
        ReadOnlySpan<float> yCond,
        float timestep,
        float[] textEmbeds,
        int textSeqLen,
        float[] clipEmbeds,
        float[] audioFirst,
        float[] audioLatter,
        int latentT,
        int latentH,
        int latentW,
        float audioScale = 1.0f,
        bool isCondPass = true,
        int riflexK = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int tokenH = latentH / PatchH;
        int tokenW = latentW / PatchW;
        int spatialTokens = tokenH * tokenW;
        int totalTokens = latentT * spatialTokens;

        // 1. Patchify concat(x [16], y [20]) -> [totalTokens, Dim]
        var xTokens = PatchifyAndProject(xNoisy, yCond, latentT, latentH, latentW);

        // 2. Time embedding -> e [Dim], e0 [6 * Dim]
        var (timeE, timeE0) = ComputeTimeEmbedding(timestep);

        // 3. Cached projections for constant prompt & CLIP image embeddings
        bool txtChanged = !ReferenceEquals(_cachedTxtRef, textEmbeds);
        if (txtChanged)
        {
            _cachedTxtProj = ProjectText(textEmbeds, textSeqLen);
            _cachedTxtRef = textEmbeds;
            _kvCacheValid = false;
        _mKvCacheValid = false;
        }
        bool imgChanged = !ReferenceEquals(_cachedImgRef, clipEmbeds);
        if (imgChanged)
        {
            _cachedImgProj = ProjectClipImage(clipEmbeds, ClipSeqLen);
            _cachedImgRef = clipEmbeds;
            _kvCacheValid = false;
        _mKvCacheValid = false;
        }

        // 4. Audio projection -> [latentT, AudioTokenCount, Dim] (cached when uncond zeros or same cond audio passed)
        float[] audioTokens;
        if (ReferenceEquals(_cachedAudioRef, audioFirst) && _cachedAudioLatentT == latentT && _cachedAudioTokens != null)
        {
            audioTokens = _cachedAudioTokens;
        }
        else
        {
            audioTokens = ProjectAudio(audioFirst, audioLatter, latentT);
            _cachedAudioRef = audioFirst;
            _cachedAudioLatentT = latentT;
            _cachedAudioTokens = audioTokens;
        }

        // 5. 3D-RoPE (cached across steps)
        Ensure3DRoPE(latentT, tokenH, tokenW, riflexK);

        // 6. Execute TeaCache check + 30 transformer blocks on GPU (preferred) or CPU SIMD
        bool teaSkip = ShouldTeaCacheSkip(timeE0, isCondPass);
        float[]? outTokens;
        if (teaSkip)
        {
            float[]? prev = isCondPass ? _teaCachePrevResCond : _teaCachePrevResUncond;
            outTokens = new float[xTokens.Length];
            if (prev != null && prev.Length == xTokens.Length)
            {
                for (int i = 0; i < xTokens.Length; i++) outTokens[i] = xTokens[i] + prev[i];
                TeaCacheSkipCount++;
            }
            else
            {
                teaSkip = false;
            }
        }
        else
        {
            outTokens = null;
        }

        if (!teaSkip)
        {
            float[] oriX = _teaCacheEnabled ? (float[])xTokens.Clone() : Array.Empty<float>();
            if (_gpu != null && _gpuWeightsReady)
            {
                outTokens = ExecuteBlocksGpu(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, ClipSeqLen,
                    audioTokens, latentT, spatialTokens, audioScale);
            }
            else if (IsMetalAccelerated)
            {
                outTokens = ExecuteBlocksMetal(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, ClipSeqLen,
                    audioTokens, latentT, spatialTokens, audioScale);
            }
            else
            {
                outTokens = ExecuteBlocksCpu(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, ClipSeqLen,
                    audioTokens, latentT, spatialTokens, audioScale);
            }

            if (_teaCacheEnabled)
            {
                var res = new float[outTokens.Length];
                for (int i = 0; i < res.Length; i++) res[i] = outTokens[i] - oriX[i];
                if (isCondPass) _teaCachePrevResCond = res;
                else _teaCachePrevResUncond = res;
            }
        }

        // 7. Final Head + Unpatchify -> [latentT, OutChannels, latentH, latentW]
        return ApplyHeadAndUnpatchify(outTokens!, timeE, latentT, latentH, latentW);
    }

    /// <summary>
    /// Runs a single denoising forward pass with multiple spatially-masked audio conditioning tracks
    /// so distinct actors in the same wide shot only receive their own speaker's voice cross-attention.
    /// </summary>
    public float[] ForwardMultiSpeaker(
        ReadOnlySpan<float> xNoisy,
        ReadOnlySpan<float> yCond,
        float timestep,
        float[] textEmbeds,
        int textSeqLen,
        float[] clipEmbeds,
        IReadOnlyList<SpeakerAudioCondition> speakers,
        int latentT,
        int latentH,
        int latentW,
        float audioScale = 1.0f,
        bool isCondPass = true,
        int riflexK = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(speakers);
        if (speakers.Count == 0)
            throw new ArgumentException("At least one speaker audio condition is required.", nameof(speakers));

        int tokenH = latentH / PatchH;
        int tokenW = latentW / PatchW;
        int spatialTokens = tokenH * tokenW;

        var xTokens = PatchifyAndProject(xNoisy, yCond, latentT, latentH, latentW);
        var (timeE, timeE0) = ComputeTimeEmbedding(timestep);

        if (!ReferenceEquals(_cachedTxtRef, textEmbeds))
        {
            _cachedTxtProj = ProjectText(textEmbeds, textSeqLen);
            _cachedTxtRef = textEmbeds;
            _kvCacheValid = false;
        _mKvCacheValid = false;
        }
        if (!ReferenceEquals(_cachedImgRef, clipEmbeds))
        {
            _cachedImgProj = ProjectClipImage(clipEmbeds, ClipSeqLen);
            _cachedImgRef = clipEmbeds;
            _kvCacheValid = false;
        _mKvCacheValid = false;
        }

        var speakerAudioTokens = new float[speakers.Count][];
        var speakerMasks = new float[speakers.Count][];
        for (int s = 0; s < speakers.Count; s++)
        {
            var spk = speakers[s];
            if (spk.SpatialMask.Length != spatialTokens)
                throw new ArgumentException($"Speaker {s} SpatialMask length ({spk.SpatialMask.Length}) != spatialTokens ({spatialTokens}).", nameof(speakers));

            if (_audioTokensCache.TryGetValue(spk.AudioFirst, out var cached) && cached.LatentT == latentT)
            {
                speakerAudioTokens[s] = cached.Tokens;
            }
            else
            {
                float[] tok = ProjectAudio(spk.AudioFirst, spk.AudioLatter, latentT);
                _audioTokensCache[spk.AudioFirst] = (latentT, tok);
                speakerAudioTokens[s] = tok;
            }
            speakerMasks[s] = spk.SpatialMask;
        }

        Ensure3DRoPE(latentT, tokenH, tokenW, riflexK);

        bool teaSkip = ShouldTeaCacheSkip(timeE0, isCondPass);
        float[]? outTokens;
        if (teaSkip)
        {
            float[]? prev = isCondPass ? _teaCachePrevResCond : _teaCachePrevResUncond;
            outTokens = new float[xTokens.Length];
            if (prev != null && prev.Length == xTokens.Length)
            {
                for (int i = 0; i < xTokens.Length; i++) outTokens[i] = xTokens[i] + prev[i];
                TeaCacheSkipCount++;
            }
            else
            {
                teaSkip = false;
            }
        }
        else
        {
            outTokens = null;
        }

        if (!teaSkip)
        {
            float[] oriX = _teaCacheEnabled ? (float[])xTokens.Clone() : Array.Empty<float>();
            if (_gpu != null && _gpuWeightsReady)
            {
                outTokens = ExecuteBlocksGpuMultiSpeaker(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, ClipSeqLen,
                    speakerAudioTokens, speakerMasks, latentT, spatialTokens, audioScale);
            }
            else if (IsMetalAccelerated)
            {
                outTokens = ExecuteBlocksMetalMultiSpeaker(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, ClipSeqLen,
                    speakerAudioTokens, speakerMasks, latentT, spatialTokens, audioScale);
            }
            else
            {
                outTokens = ExecuteBlocksCpuMultiSpeaker(
                    xTokens, timeE0, _cachedTxtProj!, textSeqLen, _cachedImgProj!, ClipSeqLen,
                    speakerAudioTokens, speakerMasks, latentT, spatialTokens, audioScale);
            }

            if (_teaCacheEnabled)
            {
                var res = new float[outTokens.Length];
                for (int i = 0; i < res.Length; i++) res[i] = outTokens[i] - oriX[i];
                if (isCondPass) _teaCachePrevResCond = res;
                else _teaCachePrevResUncond = res;
            }
        }

        return ApplyHeadAndUnpatchify(outTokens!, timeE, latentT, latentH, latentW);
    }

    private bool ShouldTeaCacheSkip(float[] e0, bool isCondPass)
    {
        if (!_teaCacheEnabled) return false;
        if (!isCondPass) return !_teaCacheShouldCalc;

        if (_teaCacheCallCount < _teaCacheSkipStart ||
            _teaCacheCallCount >= _teaCacheTotalSteps - 1 ||
            _teaCachePrevMod == null)
        {
            _teaCacheShouldCalc = true;
            _teaCacheAccumL1 = 0;
            _teaCachePrevMod = (float[])e0.Clone();
            return false;
        }

        double diffSum = 0, prevSum = 0;
        for (int i = 0; i < e0.Length; i++)
        {
            diffSum += Math.Abs(e0[i] - _teaCachePrevMod[i]);
            prevSum += Math.Abs(_teaCachePrevMod[i]);
        }
        double relL1 = prevSum > 1e-12 ? diffSum / prevSum : 0.0;
        double rescaled = 0.0;
        for (int i = 0; i < TeaCacheCoeffs.Length; i++)
            rescaled = rescaled * relL1 + TeaCacheCoeffs[i];
        _teaCacheAccumL1 += Math.Max(0.0, rescaled);
        _teaCachePrevMod = (float[])e0.Clone();

        if (_teaCacheAccumL1 < _teaCacheThresh)
        {
            _teaCacheShouldCalc = false;
            return true;
        }
        _teaCacheShouldCalc = true;
        _teaCacheAccumL1 = 0;
        return false;
    }

    private float[] PatchifyAndProject(ReadOnlySpan<float> x, ReadOnlySpan<float> y, int latentT, int H, int W)
    {
        int tokenH = H / PatchH;
        int tokenW = W / PatchW;
        int totalTokens = latentT * tokenH * tokenW;
        int patchDim = InChannels * PatchH * PatchW;
        int xCh = OutChannels;         // 16
        int yCh = InChannels - xCh;    // 20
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

        var outTok = new float[totalTokens * Dim];
        fixed (float* pP = patches) fixed (float* pW = _patchEmbedW) fixed (float* pO = outTok)
            QuantKernels.SgemmNT(pP, pW, pO, totalTokens, Dim, patchDim);
        for (int t = 0; t < totalTokens; t++)
            for (int d = 0; d < Dim; d++)
                outTok[t * Dim + d] += _patchEmbedB[d];
        return outTok;
    }

    private (float[] TimeE, float[] TimeE0) ComputeTimeEmbedding(float timestep)
    {
        var raw = new float[FreqDim];
        int half = FreqDim / 2;
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Pow(10000.0, -(double)i / half);
            double arg = timestep * freq;
            raw[i] = (float)Math.Cos(arg);
            raw[half + i] = (float)Math.Sin(arg);
        }

        var h = LinearCpu(raw, 1, _timeEmbed0);
        for (int i = 0; i < h.Length; i++) h[i] = h[i] / (1.0f + MathF.Exp(-h[i])); // SiLU
        var e = LinearCpu(h, 1, _timeEmbed2);

        var siluE = new float[Dim];
        for (int i = 0; i < Dim; i++) siluE[i] = e[i] / (1.0f + MathF.Exp(-e[i]));
        var e0 = LinearCpu(siluE, 1, _timeProj1);
        return (e, e0);
    }

    private float[] ProjectText(float[] textEmbeds, int seqLen)
    {
        var h = LinearCpu(textEmbeds, seqLen, _textEmbed0);
        ApplyTanhGeluInPlace(h);
        return LinearCpu(h, seqLen, _textEmbed2);
    }

    private float[] ProjectClipImage(float[] clipEmbeds, int seqLen)
    {
        var x = ApplyLayerNormCopy(clipEmbeds, seqLen, _imgNorm0W.Length, _imgNorm0W, _imgNorm0B, 1e-5f);
        x = LinearCpu(x, seqLen, _imgLin1);
        ApplyExactGeluInPlace(x);
        x = LinearCpu(x, seqLen, _imgLin3);
        return ApplyLayerNormCopy(x, seqLen, Dim, _imgNorm4W, _imgNorm4B, 1e-5f);
    }

    private float[] ProjectAudio(float[] audioFirst, float[] audioLatter, int latentT)
    {
        var f1 = LinearCpu(audioFirst, 1, _audioProj1);
        for (int i = 0; i < f1.Length; i++) if (f1[i] < 0f) f1[i] = 0f;

        int latterT = Math.Max(0, latentT - 1);
        var c = new float[latentT * _audioProj1.OutC];
        Array.Copy(f1, 0, c, 0, _audioProj1.OutC);
        if (latterT > 0)
        {
            var l1 = LinearCpu(audioLatter, latterT, _audioProj1Vf);
            for (int i = 0; i < l1.Length; i++) if (l1[i] < 0f) l1[i] = 0f;
            Array.Copy(l1, 0, c, _audioProj1.OutC, l1.Length);
        }

        var h2 = LinearCpu(c, latentT, _audioProj2);
        for (int i = 0; i < h2.Length; i++) if (h2[i] < 0f) h2[i] = 0f;

        var ctx = LinearCpu(h2, latentT, _audioProj3); // [latentT * AudioTokenCount, Dim]
        return ApplyLayerNormCopy(ctx, latentT * AudioTokenCount, Dim, _audioNormW, _audioNormB, 1e-5f);
    }

    private void Ensure3DRoPE(int frames, int tokenH, int tokenW, int riflexK)
    {
        if (_ropeF == frames && _ropeH == tokenH && _ropeW == tokenW && _ropeRiflexK == riflexK) return;
        _ropeF = frames; _ropeH = tokenH; _ropeW = tokenW; _ropeRiflexK = riflexK;

        int halfD = HeadDim / 2;
        int wPairs = halfD / 3;
        int hPairs = halfD / 3;
        int tPairs = halfD - wPairs - hPairs; // Wan: 64 -> [22, 21, 21]

        int totalTokens = frames * tokenH * tokenW;
        _ropeCos = new float[totalTokens * halfD];
        _ropeSin = new float[totalTokens * halfD];

        var tFreqs = new double[tPairs];
        for (int k = 0; k < tPairs; k++)
            tFreqs[k] = 1.0 / Math.Pow(10000.0, (double)k / tPairs);
        if (riflexK >= 1 && riflexK <= tPairs)
            tFreqs[riflexK - 1] = 0.9 * 2.0 * Math.PI / Math.Max(1, frames);

        for (int f = 0; f < frames; f++)
        {
            for (int th = 0; th < tokenH; th++)
            {
                for (int tw = 0; tw < tokenW; tw++)
                {
                    int tok = f * (tokenH * tokenW) + th * tokenW + tw;
                    int bOff = tok * halfD;
                    for (int k = 0; k < tPairs; k++)
                    {
                        double ang = f * tFreqs[k];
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

    private float[] ExecuteBlocksCpu(
        float[] x, float[] timeE0,
        float[] txtProj, int txtLen,
        float[] imgProj, int imgLen,
        float[] audioTokens, int latentT, int spatialTokens,
        float audioScale)
    {
        int totalTokens = latentT * spatialTokens;
        var normBuf = new float[totalTokens * Dim];
        var mod = new float[6 * Dim];
        float scale = 1.0f / MathF.Sqrt(HeadDim);

        for (int bi = 0; bi < _blocks.Length; bi++)
        {
            var blk = _blocks[bi];
            for (int i = 0; i < mod.Length; i++) mod[i] = blk.Modulation[i] + timeE0[i];

            // 1. Self-Attention
            ApplyAdaLnCpu(x, normBuf, totalTokens, Dim, mod, 0, Dim);
            var q = LinearCpu(normBuf, totalTokens, blk.SelfQ);
            var k = LinearCpu(normBuf, totalTokens, blk.SelfK);
            var v = LinearCpu(normBuf, totalTokens, blk.SelfV);
            ApplyRmsNormInPlace(q, totalTokens, Dim, blk.SelfNormQ, 1e-6f);
            ApplyRmsNormInPlace(k, totalTokens, Dim, blk.SelfNormK, 1e-6f);
            Apply3DRoPEInPlace(q, totalTokens);
            Apply3DRoPEInPlace(k, totalTokens);
            var saOut = AttentionCpu(q, k, v, totalTokens, totalTokens, scale);
            var saProj = LinearCpu(saOut, totalTokens, blk.SelfO);
            for (int t = 0; t < totalTokens; t++)
                for (int d = 0; d < Dim; d++)
                    x[t * Dim + d] += saProj[t * Dim + d] * mod[2 * Dim + d];

            // 2. Unified I2V + Audio Cross-Attention
            ApplyLayerNormInto(x, normBuf, totalTokens, Dim, blk.Norm3W, blk.Norm3B, 1e-6f);
            var cq = LinearCpu(normBuf, totalTokens, blk.CrossQ);
            ApplyRmsNormInPlace(cq, totalTokens, Dim, blk.CrossNormQ, 1e-6f);

            var kt = LinearCpu(txtProj, txtLen, blk.CrossK);
            var vt = LinearCpu(txtProj, txtLen, blk.CrossV);
            ApplyRmsNormInPlace(kt, txtLen, Dim, blk.CrossNormK, 1e-6f);
            var xTxt = AttentionCpu(cq, kt, vt, totalTokens, txtLen, scale);

            var ki = LinearCpu(imgProj, imgLen, blk.CrossKImg);
            var vi = LinearCpu(imgProj, imgLen, blk.CrossVImg);
            ApplyRmsNormInPlace(ki, imgLen, Dim, blk.CrossNormKImg, 1e-6f);
            var xImg = AttentionCpu(cq, ki, vi, totalTokens, imgLen, scale);

            var ka = LinearCpu(audioTokens, latentT * AudioTokenCount, blk.CrossKAudio);
            var va = LinearCpu(audioTokens, latentT * AudioTokenCount, blk.CrossVAudio);
            ApplyRmsNormInPlace(ka, latentT * AudioTokenCount, Dim, blk.CrossNormKAudio, 1e-6f);

            var combined = new float[totalTokens * Dim];
            for (int i = 0; i < combined.Length; i++) combined[i] = xTxt[i] + xImg[i];

            for (int f = 0; f < latentT; f++)
            {
                var qF = new float[spatialTokens * Dim];
                var kaF = new float[AudioTokenCount * Dim];
                var vaF = new float[AudioTokenCount * Dim];
                Array.Copy(cq, f * spatialTokens * Dim, qF, 0, qF.Length);
                Array.Copy(ka, f * AudioTokenCount * Dim, kaF, 0, kaF.Length);
                Array.Copy(va, f * AudioTokenCount * Dim, vaF, 0, vaF.Length);
                var xaF = AttentionCpu(qF, kaF, vaF, spatialTokens, AudioTokenCount, scale);
                int dstOff = f * spatialTokens * Dim;
                for (int i = 0; i < xaF.Length; i++) combined[dstOff + i] += xaF[i] * audioScale;
            }

            var caProj = LinearCpu(combined, totalTokens, blk.CrossO);
            for (int i = 0; i < x.Length; i++) x[i] += caProj[i];

            // 3. FFN
            ApplyAdaLnCpu(x, normBuf, totalTokens, Dim, mod, 3 * Dim, 4 * Dim);
            var ffnMid = LinearCpu(normBuf, totalTokens, blk.Ffn0);
            ApplyExactGeluInPlace(ffnMid);
            var ffnOut = LinearCpu(ffnMid, totalTokens, blk.Ffn2);
            for (int t = 0; t < totalTokens; t++)
                for (int d = 0; d < Dim; d++)
                    x[t * Dim + d] += ffnOut[t * Dim + d] * mod[5 * Dim + d];
        }

        return x;
    }

    private float[] ExecuteBlocksCpuMultiSpeaker(
        float[] x, float[] timeE0,
        float[] txtProj, int txtLen,
        float[] imgProj, int imgLen,
        float[][] speakerAudioTokens, float[][] speakerMasks,
        int latentT, int spatialTokens,
        float audioScale)
    {
        int totalTokens = latentT * spatialTokens;
        var normBuf = new float[totalTokens * Dim];
        var mod = new float[6 * Dim];
        float scale = 1.0f / MathF.Sqrt(HeadDim);
        int audioTotalTok = latentT * AudioTokenCount;

        for (int bi = 0; bi < _blocks.Length; bi++)
        {
            var blk = _blocks[bi];
            for (int i = 0; i < mod.Length; i++) mod[i] = blk.Modulation[i] + timeE0[i];

            // 1. Self-Attention
            ApplyAdaLnCpu(x, normBuf, totalTokens, Dim, mod, 0, Dim);
            var q = LinearCpu(normBuf, totalTokens, blk.SelfQ);
            var k = LinearCpu(normBuf, totalTokens, blk.SelfK);
            var v = LinearCpu(normBuf, totalTokens, blk.SelfV);
            ApplyRmsNormInPlace(q, totalTokens, Dim, blk.SelfNormQ, 1e-6f);
            ApplyRmsNormInPlace(k, totalTokens, Dim, blk.SelfNormK, 1e-6f);
            Apply3DRoPEInPlace(q, totalTokens);
            Apply3DRoPEInPlace(k, totalTokens);
            var saOut = AttentionCpu(q, k, v, totalTokens, totalTokens, scale);
            var saProj = LinearCpu(saOut, totalTokens, blk.SelfO);
            for (int t = 0; t < totalTokens; t++)
                for (int d = 0; d < Dim; d++)
                    x[t * Dim + d] += saProj[t * Dim + d] * mod[2 * Dim + d];

            // 2. Unified I2V + Spatially-Masked Multi-Speaker Audio Cross-Attention
            ApplyLayerNormInto(x, normBuf, totalTokens, Dim, blk.Norm3W, blk.Norm3B, 1e-6f);
            var cq = LinearCpu(normBuf, totalTokens, blk.CrossQ);
            ApplyRmsNormInPlace(cq, totalTokens, Dim, blk.CrossNormQ, 1e-6f);

            var kt = LinearCpu(txtProj, txtLen, blk.CrossK);
            var vt = LinearCpu(txtProj, txtLen, blk.CrossV);
            ApplyRmsNormInPlace(kt, txtLen, Dim, blk.CrossNormK, 1e-6f);
            var xTxt = AttentionCpu(cq, kt, vt, totalTokens, txtLen, scale);

            var ki = LinearCpu(imgProj, imgLen, blk.CrossKImg);
            var vi = LinearCpu(imgProj, imgLen, blk.CrossVImg);
            ApplyRmsNormInPlace(ki, imgLen, Dim, blk.CrossNormKImg, 1e-6f);
            var xImg = AttentionCpu(cq, ki, vi, totalTokens, imgLen, scale);

            var combined = new float[totalTokens * Dim];
            for (int i = 0; i < combined.Length; i++) combined[i] = xTxt[i] + xImg[i];

            if (MathF.Abs(audioScale) > 1e-6f)
            {
                for (int s = 0; s < speakerAudioTokens.Length; s++)
                {
                    float[] spkAudio = speakerAudioTokens[s];
                    float[] mask = speakerMasks[s];

                    var ka = LinearCpu(spkAudio, audioTotalTok, blk.CrossKAudio);
                    var va = LinearCpu(spkAudio, audioTotalTok, blk.CrossVAudio);
                    ApplyRmsNormInPlace(ka, audioTotalTok, Dim, blk.CrossNormKAudio, 1e-6f);

                    for (int f = 0; f < latentT; f++)
                    {
                        var qF = new float[spatialTokens * Dim];
                        var kaF = new float[AudioTokenCount * Dim];
                        var vaF = new float[AudioTokenCount * Dim];
                        Array.Copy(cq, f * spatialTokens * Dim, qF, 0, qF.Length);
                        Array.Copy(ka, f * AudioTokenCount * Dim, kaF, 0, kaF.Length);
                        Array.Copy(va, f * AudioTokenCount * Dim, vaF, 0, vaF.Length);
                        var xaF = AttentionCpu(qF, kaF, vaF, spatialTokens, AudioTokenCount, scale);

                        int dstFrameOff = f * spatialTokens * Dim;
                        for (int p = 0; p < spatialTokens; p++)
                        {
                            float w = mask[p] * audioScale;
                            if (w == 0f) continue;
                            int pOff = p * Dim;
                            for (int d = 0; d < Dim; d++)
                                combined[dstFrameOff + pOff + d] += xaF[pOff + d] * w;
                        }
                    }
                }
            }

            var caProj = LinearCpu(combined, totalTokens, blk.CrossO);
            for (int i = 0; i < x.Length; i++) x[i] += caProj[i];

            // 3. FFN
            ApplyAdaLnCpu(x, normBuf, totalTokens, Dim, mod, 3 * Dim, 4 * Dim);
            var ffnMid = LinearCpu(normBuf, totalTokens, blk.Ffn0);
            ApplyExactGeluInPlace(ffnMid);
            var ffnOut = LinearCpu(ffnMid, totalTokens, blk.Ffn2);
            for (int t = 0; t < totalTokens; t++)
                for (int d = 0; d < Dim; d++)
                    x[t * Dim + d] += ffnOut[t * Dim + d] * mod[5 * Dim + d];
        }

        return x;
    }

    private float[] ApplyHeadAndUnpatchify(float[] x, float[] timeE, int latentT, int H, int W)
    {
        int tokenH = H / PatchH;
        int tokenW = W / PatchW;
        int totalTokens = latentT * tokenH * tokenW;
        var normBuf = new float[totalTokens * Dim];
        var mod = new float[2 * Dim];
        for (int i = 0; i < Dim; i++)
        {
            mod[i] = _headMod[i] + timeE[i];
            mod[Dim + i] = _headMod[Dim + i] + timeE[i];
        }
        ApplyAdaLnCpu(x, normBuf, totalTokens, Dim, mod, 0, Dim);
        var proj = LinearCpu(normBuf, totalTokens, _headLin);

        int hw = H * W;
        var outLat = new float[latentT * OutChannels * hw];
        for (int f = 0; f < latentT; f++)
        {
            for (int th = 0; th < tokenH; th++)
            {
                for (int tw = 0; tw < tokenW; tw++)
                {
                    int tokOff = (f * tokenH * tokenW + th * tokenW + tw) * _headLin.OutC;
                    int idx = 0;
                    for (int py = 0; py < PatchH; py++)
                    {
                        for (int px = 0; px < PatchW; px++)
                        {
                            for (int c = 0; c < OutChannels; c++)
                            {
                                // Match Wan unpatchify: [F, tH, tW, pH, pW, C] -> [F, C, H, W]
                                int dst = (f * OutChannels + c) * hw + (th * PatchH + py) * W + (tw * PatchW + px);
                                outLat[dst] = proj[tokOff + idx++];
                            }
                        }
                    }
                }
            }
        }
        return outLat;
    }

    private void Apply3DRoPEInPlace(float[] qk, int totalTokens)
    {
        int halfD = HeadDim / 2;
        Parallel.For(0, totalTokens, t =>
        {
            int rOff = t * halfD;
            for (int h = 0; h < NumHeads; h++)
            {
                int hOff = t * Dim + h * HeadDim;
                for (int p = 0; p < halfD; p++)
                {
                    float c = _ropeCos[rOff + p], s = _ropeSin[rOff + p];
                    float v0 = qk[hOff + 2 * p], v1 = qk[hOff + 2 * p + 1];
                    qk[hOff + 2 * p] = v0 * c - v1 * s;
                    qk[hOff + 2 * p + 1] = v0 * s + v1 * c;
                }
            }
        });
    }

    private float[] AttentionCpu(float[] q, float[] k, float[] v, int qLen, int kvLen, float scale)
    {
        var outBuf = new float[qLen * Dim];
        Parallel.For(0, NumHeads, h =>
        {
            int hOff = h * HeadDim;
            var scores = new float[kvLen];
            for (int i = 0; i < qLen; i++)
            {
                int qOff = i * Dim + hOff;
                float maxS = float.NegativeInfinity;
                for (int j = 0; j < kvLen; j++)
                {
                    int kOff = j * Dim + hOff;
                    float dot = 0f;
                    for (int d = 0; d < HeadDim; d++) dot += q[qOff + d] * k[kOff + d];
                    float s = dot * scale;
                    scores[j] = s;
                    if (s > maxS) maxS = s;
                }
                float sumExp = 0f;
                for (int j = 0; j < kvLen; j++) { float e = MathF.Exp(scores[j] - maxS); scores[j] = e; sumExp += e; }
                float inv = 1.0f / MathF.Max(sumExp, 1e-12f);
                int oOff = i * Dim + hOff;
                for (int j = 0; j < kvLen; j++)
                {
                    float w = scores[j] * inv;
                    int vOff = j * Dim + hOff;
                    for (int d = 0; d < HeadDim; d++)
                        outBuf[oOff + d] += w * v[vOff + d];
                }
            }
        });
        return outBuf;
    }

    private static float[] LinearCpu(float[] x, int m, LinearW lin)
    {
        var y = new float[m * lin.OutC];
        fixed (float* px = x) fixed (float* pw = lin.W) fixed (float* py = y)
            QuantKernels.SgemmNT(px, pw, py, m, lin.OutC, lin.InC);
        for (int t = 0; t < m; t++)
            for (int o = 0; o < lin.OutC; o++)
                y[t * lin.OutC + o] += lin.B[o];
        return y;
    }

    private static void ApplyAdaLnCpu(float[] src, float[] dst, int tokens, int dim, float[] mod, int shiftOff, int scaleOff)
    {
        Parallel.For(0, tokens, t =>
        {
            int off = t * dim;
            double sum = 0, sumSq = 0;
            for (int i = 0; i < dim; i++) { float v = src[off + i]; sum += v; sumSq += (double)v * v; }
            double mean = sum / dim;
            double var = Math.Max(0.0, sumSq / dim - mean * mean);
            float inv = 1.0f / MathF.Sqrt((float)var + 1e-6f);
            for (int i = 0; i < dim; i++)
                dst[off + i] = ((src[off + i] - (float)mean) * inv) * (1.0f + mod[scaleOff + i]) + mod[shiftOff + i];
        });
    }

    private static void ApplyLayerNormInto(float[] src, float[] dst, int tokens, int dim, float[] w, float[] b, float eps)
    {
        Parallel.For(0, tokens, t =>
        {
            int off = t * dim;
            double sum = 0, sumSq = 0;
            for (int i = 0; i < dim; i++) { float v = src[off + i]; sum += v; sumSq += (double)v * v; }
            double mean = sum / dim;
            double var = Math.Max(0.0, sumSq / dim - mean * mean);
            float inv = 1.0f / MathF.Sqrt((float)var + eps);
            for (int i = 0; i < dim; i++)
                dst[off + i] = ((src[off + i] - (float)mean) * inv) * w[i] + b[i];
        });
    }

    private static float[] ApplyLayerNormCopy(float[] src, int tokens, int dim, float[] w, float[] b, float eps)
    {
        var dst = new float[src.Length];
        ApplyLayerNormInto(src, dst, tokens, dim, w, b, eps);
        return dst;
    }

    private static void ApplyRmsNormInPlace(float[] buf, int tokens, int dim, float[] w, float eps)
    {
        Parallel.For(0, tokens, t =>
        {
            int off = t * dim;
            double sumSq = 0;
            for (int i = 0; i < dim; i++) { float v = buf[off + i]; sumSq += (double)v * v; }
            float inv = 1.0f / MathF.Sqrt((float)(sumSq / dim) + eps);
            for (int i = 0; i < dim; i++) buf[off + i] *= inv * w[i];
        });
    }

    private static void ApplyExactGeluInPlace(float[] buf)
    {
        for (int i = 0; i < buf.Length; i++)
        {
            float x = buf[i];
            float z = x * 0.70710678f;
            float ax = MathF.Abs(z);
            float t = 1.0f / (1.0f + 0.3275911f * ax);
            float erf = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * MathF.Exp(-ax * ax);
            if (z < 0f) erf = -erf;
            buf[i] = 0.5f * x * (1.0f + erf);
        }
    }

    private static void ApplyTanhGeluInPlace(float[] buf)
    {
        const float k = 0.7978845608f;
        for (int i = 0; i < buf.Length; i++)
        {
            float x = buf[i];
            buf[i] = 0.5f * x * (1.0f + MathF.Tanh(k * (x + 0.044715f * x * x * x)));
        }
    }

    private static float[] OnesArray(int n) { var a = new float[n]; Array.Fill(a, 1f); return a; }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        DisposeGpu();
        DisposeMetal();
    }
}
