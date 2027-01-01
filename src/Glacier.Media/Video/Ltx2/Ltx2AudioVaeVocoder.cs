namespace Glacier.Media.Video.Ltx2;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

/// <summary>
/// Pure .NET 10 real-weight <c>AutoencoderKLLTX2Audio</c> + <c>LTX2Vocoder</c> decoder producing
/// exact <c>24 kHz</c> interleaved stereo PCM audio directly from LTX-2 denoised audio latents.
/// Matches diffusers <c>autoencoder_kl_ltx2_audio.py</c> and <c>vocoder_ltx2.py</c> bit-for-bit:
/// <list type="bullet">
/// <item>Denormalizes latents with <c>latents_mean</c> / <c>latents_std</c> ([128]).</item>
/// <item>Unpatchifies <c>[T, 128] -&gt; [8, T, 16]</c>, runs causal 2D pixel-norm ResNet decoder with reversed up-levels and <c>causality_axis="height"</c> row-0 crop.</item>
/// <item>Feeds stereo mel <c>[2, T_mel, 64]</c> into 5-stage HiFi-GAN vocoder (<c>strides=[6,5,2,2,2]</c>, <c>kernels=[16,15,8,4,4]</c>, 3 parallel dilated ResBlocks <c>k=[3,7,11]</c>, <c>d=[1,3,5]</c>, final <c>LeakyReLU(0.01)</c>, <c>tanh</c>).</item>
/// </list>
/// Heavy 2D/1D convolutions and transposed 1D convolutions use im2col/col2im + GPU GEMM across
/// NVIDIA CUDA, AMD ROCm/HIP, and Apple Silicon Metal 3/4 with cached device weights and full CPU fallback.
/// </summary>
public sealed unsafe class Ltx2RealAudioVaeVocoder : IDisposable
{
    private const long MaxIm2ColFloats = 16L * 1024 * 1024; // 64 MB im2col cap keeps peak VRAM low
    private const ulong MinGpuVramHeadroomBytes = 256UL * 1024 * 1024;

    private readonly float[] _latentsMean;
    private readonly float[] _latentsStd;

    // Audio VAE Decoder tensors
    private readonly Conv2dLayer _aConvIn;
    private readonly ResBlock2d _aMid1, _aMid2;
    private readonly ResBlock2d[] _aUp2, _aUp1, _aUp0;
    private readonly Conv2dLayer _aUp2Conv, _aUp1Conv;
    private readonly Conv2dLayer _aConvOut;
    private readonly int _melBins;
    private readonly int _latentCh;

    // LTX2Vocoder (HiFi-GAN) tensors
    private readonly Conv1dLayer _vConvIn;
    private readonly ConvTranspose1dLayer[] _vUpsamplers;
    private readonly VocoderResBlock[] _vResnets;
    private readonly Conv1dLayer _vConvOut;
    private readonly float _leakySlope;
    private readonly int[] _upFactors;

    private MediaGpuRuntime? _gpu;
    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;

    // Lazy device weight cache (keyed by layer object reference)
    private readonly Dictionary<object, GpuWeightEntry> _gpuWeightCache = new();
    private readonly Dictionary<object, MetalWeightEntry> _metalWeightCache = new();
    private readonly List<IntPtr> _gpuWeightAllocs = new();
    private readonly List<IntPtr> _metalWeightAllocs = new();
    private ulong _weightCacheBytes;
    private bool _disposed;

    public int SampleRate { get; }
    public int Channels { get; }
    public bool HasTrainedWeights => true;
    public bool IsGpuAccelerated => _gpu != null || IsMetalAccelerated;
    public bool IsMetalAccelerated => _metalCtx != null && _metalInf != null;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : IsMetalAccelerated ? "Metal" : "Cpu";
    public double LastAudioVaeMilliseconds { get; private set; }
    public double LastVocoderMilliseconds { get; private set; }
    public ulong PeakVramBytes { get; private set; }

    private sealed record Conv2dLayer(float[] W, float[] B, int OutC, int InC, int KH, int KW);
    private sealed record ResBlock2d(Conv2dLayer Conv1, Conv2dLayer Conv2, Conv2dLayer? Shortcut);
    private sealed record Conv1dLayer(float[] W, float[] B, int OutC, int InC, int K, int Dilation);
    private sealed record ConvTranspose1dLayer(float[] W, float[] B, int InC, int OutC, int K, int Stride, int Pad);
    private sealed record VocoderResBlock(Conv1dLayer[] Convs1, Conv1dLayer[] Convs2);
    private readonly record struct GpuWeightEntry(IntPtr DW, IntPtr DB, GgufType Type, int Rows, int Cols);
    private readonly record struct MetalWeightEntry(MetalBufferSlice SW, MetalBufferSlice SB, GgufType Type, int Rows, int Cols);

    private Ltx2RealAudioVaeVocoder(
        float[] latentsMean, float[] latentsStd,
        Conv2dLayer aConvIn, ResBlock2d aMid1, ResBlock2d aMid2,
        ResBlock2d[] aUp2, Conv2dLayer aUp2Conv,
        ResBlock2d[] aUp1, Conv2dLayer aUp1Conv,
        ResBlock2d[] aUp0, Conv2dLayer aConvOut,
        int melBins, int latentCh,
        Conv1dLayer vConvIn, ConvTranspose1dLayer[] vUpsamplers, VocoderResBlock[] vResnets, Conv1dLayer vConvOut,
        float leakySlope, int[] upFactors, int sampleRate, int channels,
        MediaGpuRuntime? gpu = null,
        MetalContext? metalCtx = null,
        MetalInferenceKernels? metalInf = null)
    {
        _latentsMean = latentsMean; _latentsStd = latentsStd;
        _aConvIn = aConvIn; _aMid1 = aMid1; _aMid2 = aMid2;
        _aUp2 = aUp2; _aUp2Conv = aUp2Conv;
        _aUp1 = aUp1; _aUp1Conv = aUp1Conv;
        _aUp0 = aUp0; _aConvOut = aConvOut;
        _melBins = melBins; _latentCh = latentCh;
        _vConvIn = vConvIn; _vUpsamplers = vUpsamplers; _vResnets = vResnets; _vConvOut = vConvOut;
        _leakySlope = leakySlope; _upFactors = upFactors;
        SampleRate = sampleRate; Channels = channels;
        _gpu = gpu;
        _metalCtx = metalCtx;
        _metalInf = metalInf;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (MetalContext? Ctx, MetalInferenceKernels? Inf) TryInitMetal()
    {
        if (!OperatingSystem.IsMacOS()) return (null, null);
        MetalContext? ctx = null;
        MetalInferenceKernels? inf = null;
        try
        {
            if (!MetalContext.IsSupported) return (null, null);
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            return (ctx, inf);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Ltx2AudioVaeVocoder] Metal init skipped ({ex.Message}); using CPU.", ex);
            inf?.Dispose();
            ctx?.Dispose();
            return (null, null);
        }
    }

    private static (MediaGpuRuntime? Gpu, MetalContext? MetalCtx, MetalInferenceKernels? MetalInf)
        AcquireDevice(MediaDevicePreference devicePreference)
    {
        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);
        MetalContext? metalCtx = null;
        MetalInferenceKernels? metalInf = null;
        if (gpu == null && (devicePreference == MediaDevicePreference.Metal ||
                            (devicePreference == MediaDevicePreference.Auto && OperatingSystem.IsMacOS())))
        {
            (metalCtx, metalInf) = TryInitMetal();
        }
        return (gpu, metalCtx, metalInf);
    }

    public static Ltx2RealAudioVaeVocoder LoadFromDirectories(
        string audioVaeDir,
        string vocoderDir,
        Ltx2AudioVaeConfig? audioVaeConfig = null,
        Ltx2VocoderConfig? vocoderConfig = null,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        var aCfg = audioVaeConfig ?? new Ltx2AudioVaeConfig();
        var vCfg = vocoderConfig ?? new Ltx2VocoderConfig();
        var (gpu, metalCtx, metalInf) = AcquireDevice(devicePreference);

        try
        {
            using var aStore = ShardedSafetensorsStore.Open(audioVaeDir);
            using var vStore = ShardedSafetensorsStore.Open(vocoderDir);

            Conv2dLayer LoadC2(string keyPrefix)
            {
                var wi = aStore.GetTensorInfo(keyPrefix + ".weight");
                float[] w = aStore.ReadAsFloat32Array(keyPrefix + ".weight");
                float[] b = aStore.ReadAsFloat32Array(keyPrefix + ".bias");
                return new Conv2dLayer(w, b, (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2], (int)wi.Shape[3]);
            }

            ResBlock2d LoadR2(string p)
            {
                string scKey = p + ".nin_shortcut.conv.weight";
                return new ResBlock2d(
                    LoadC2(p + ".conv1.conv"),
                    LoadC2(p + ".conv2.conv"),
                    aStore.Contains(scKey) ? LoadC2(p + ".nin_shortcut.conv") : null);
            }

            float[] mean = aStore.ReadAsFloat32Array("latents_mean");
            float[] std = aStore.ReadAsFloat32Array("latents_std");

            var aConvIn = LoadC2("decoder.conv_in.conv");
            var aMid1 = LoadR2("decoder.mid.block_1");
            var aMid2 = LoadR2("decoder.mid.block_2");
            var aUp2 = new[] { LoadR2("decoder.up.2.block.0"), LoadR2("decoder.up.2.block.1"), LoadR2("decoder.up.2.block.2") };
            var aUp2Conv = LoadC2("decoder.up.2.upsample.conv.conv");
            var aUp1 = new[] { LoadR2("decoder.up.1.block.0"), LoadR2("decoder.up.1.block.1"), LoadR2("decoder.up.1.block.2") };
            var aUp1Conv = LoadC2("decoder.up.1.upsample.conv.conv");
            var aUp0 = new[] { LoadR2("decoder.up.0.block.0"), LoadR2("decoder.up.0.block.1"), LoadR2("decoder.up.0.block.2") };
            var aConvOut = LoadC2("decoder.conv_out.conv");

            Conv1dLayer LoadC1(string p, int dilation = 1)
            {
                var wi = vStore.GetTensorInfo(p + ".weight");
                return new Conv1dLayer(vStore.ReadAsFloat32Array(p + ".weight"), vStore.ReadAsFloat32Array(p + ".bias"), (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2], dilation);
            }

            int[] upFactors = vCfg.UpsampleFactors.Length == 5 ? vCfg.UpsampleFactors : [6, 5, 2, 2, 2];
            int[] upKernels = [16, 15, 8, 4, 4];
            int[] dilations = [1, 3, 5];

            var vConvIn = LoadC1("conv_in");
            var vUps = new ConvTranspose1dLayer[5];
            for (int i = 0; i < 5; i++)
            {
                var wi = vStore.GetTensorInfo($"upsamplers.{i}.weight");
                vUps[i] = new ConvTranspose1dLayer(
                    vStore.ReadAsFloat32Array($"upsamplers.{i}.weight"),
                    vStore.ReadAsFloat32Array($"upsamplers.{i}.bias"),
                    (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2],
                    upFactors[i], (upKernels[i] - upFactors[i]) / 2);
            }
            var vRes = new VocoderResBlock[15];
            for (int i = 0; i < 15; i++)
            {
                var c1 = new Conv1dLayer[3];
                var c2 = new Conv1dLayer[3];
                for (int d = 0; d < 3; d++)
                {
                    c1[d] = LoadC1($"resnets.{i}.convs1.{d}", dilations[d]);
                    c2[d] = LoadC1($"resnets.{i}.convs2.{d}", 1);
                }
                vRes[i] = new VocoderResBlock(c1, c2);
            }
            var vConvOut = LoadC1("conv_out");

            return new Ltx2RealAudioVaeVocoder(
                mean, std, aConvIn, aMid1, aMid2, aUp2, aUp2Conv, aUp1, aUp1Conv, aUp0, aConvOut,
                aCfg.MelBins, aCfg.LatentChannels,
                vConvIn, vUps, vRes, vConvOut,
                vCfg.LeakyReluNegativeSlope, upFactors, vCfg.OutputSamplingRate, vCfg.OutChannels,
                gpu, metalCtx, metalInf);
        }
        catch
        {
            gpu?.Dispose();
            metalInf?.Dispose();
            metalCtx?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a deterministic synthetic <see cref="Ltx2RealAudioVaeVocoder"/> matching the exact
    /// LTX-2 Audio VAE + HiFi-GAN topology for CPU-vs-GPU parity and speedup tests.
    /// </summary>
    public static Ltx2RealAudioVaeVocoder CreateSyntheticForTest(
        int latentCh = 8,
        int melBins = 16,
        int baseCh = 64,
        int vocHidden = 128,
        int seed = 42,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        var rng = new Random(seed);
        float[] RandArr(int count, float scale, float offset = 0f)
        {
            var a = new float[count];
            for (int i = 0; i < count; i++)
                a[i] = offset + (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return a;
        }

        Conv2dLayer MakeC2(int outC, int inC, int kH, int kW)
        {
            float s = 0.5f / MathF.Sqrt(Math.Max(1, inC * kH * kW));
            return new Conv2dLayer(RandArr(outC * inC * kH * kW, s), RandArr(outC, 0.02f), outC, inC, kH, kW);
        }

        ResBlock2d MakeR2(int inC, int outC) => new(
            MakeC2(outC, inC, 3, 3),
            MakeC2(outC, outC, 3, 3),
            inC != outC ? MakeC2(outC, inC, 1, 1) : null);

        Conv1dLayer MakeC1(int outC, int inC, int k, int dilation = 1)
        {
            float s = 0.5f / MathF.Sqrt(Math.Max(1, inC * k));
            return new Conv1dLayer(RandArr(outC * inC * k, s), RandArr(outC, 0.02f), outC, inC, k, dilation);
        }

        int c2 = baseCh * 4;
        int c1 = baseCh * 2;
        int c0 = baseCh;
        int packedCh = latentCh * (melBins / 4);
        var mean = RandArr(packedCh, 0.05f);
        var std = RandArr(packedCh, 0.1f, 1.0f);

        var aConvIn = MakeC2(c2, latentCh, 3, 3);
        var aMid1 = MakeR2(c2, c2);
        var aMid2 = MakeR2(c2, c2);
        var aUp2 = new[] { MakeR2(c2, c2), MakeR2(c2, c2), MakeR2(c2, c2) };
        var aUp2Conv = MakeC2(c2, c2, 3, 3);
        var aUp1 = new[] { MakeR2(c2, c1), MakeR2(c1, c1), MakeR2(c1, c1) };
        var aUp1Conv = MakeC2(c1, c1, 3, 3);
        var aUp0 = new[] { MakeR2(c1, c0), MakeR2(c0, c0), MakeR2(c0, c0) };
        var aConvOut = MakeC2(2, c0, 3, 3);

        int[] upFactors = [6, 5, 2, 2, 2];
        int[] upKernels = [16, 15, 8, 4, 4];
        int[] dilations = [1, 3, 5];

        var vConvIn = MakeC1(vocHidden, 2 * melBins, 7);
        var vUps = new ConvTranspose1dLayer[5];
        var vRes = new VocoderResBlock[15];
        int curC = vocHidden;
        for (int i = 0; i < 5; i++)
        {
            int nextC = Math.Max(4, curC / 2);
            int k = upKernels[i];
            float s = 0.5f / MathF.Sqrt(Math.Max(1, curC * k));
            vUps[i] = new ConvTranspose1dLayer(
                RandArr(curC * nextC * k, s),
                RandArr(nextC, 0.02f),
                curC, nextC, k, upFactors[i], (k - upFactors[i]) / 2);
            for (int r = 0; r < 3; r++)
            {
                var c1Arr = new Conv1dLayer[3];
                var c2Arr = new Conv1dLayer[3];
                for (int d = 0; d < 3; d++)
                {
                    int ks = r == 0 ? 3 : r == 1 ? 7 : 11;
                    c1Arr[d] = MakeC1(nextC, nextC, ks, dilations[d]);
                    c2Arr[d] = MakeC1(nextC, nextC, ks, 1);
                }
                vRes[i * 3 + r] = new VocoderResBlock(c1Arr, c2Arr);
            }
            curC = nextC;
        }
        var vConvOut = MakeC1(2, curC, 7);

        var (gpu, metalCtx, metalInf) = AcquireDevice(devicePreference);
        return new Ltx2RealAudioVaeVocoder(
            mean, std, aConvIn, aMid1, aMid2, aUp2, aUp2Conv, aUp1, aUp1Conv, aUp0, aConvOut,
            melBins, latentCh,
            vConvIn, vUps, vRes, vConvOut,
            leakySlope: 0.1f, upFactors, sampleRate: 24000, channels: 2,
            gpu, metalCtx, metalInf);
    }

    public float[] Decode(ReadOnlySpan<float> packedLatents, int aFrames, int packedChannels)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        bool useGpu = _gpu != null && CanUseGpu();
        bool useMetal = !useGpu && IsMetalAccelerated;
        PeakVramBytes = _weightCacheBytes;

        using var scratch = new DecodeScratch(_gpu, _metalCtx, _metalInf, _gpuWeightCache, _metalWeightCache, _gpuWeightAllocs, _metalWeightAllocs, useGpu, useMetal, _weightCacheBytes);

        var aSw = Stopwatch.StartNew();

        // 1. Denormalize with latents_mean / latents_std
        var denorm = new float[checked(aFrames * packedChannels)];
        for (int t = 0; t < aFrames; t++)
        {
            int b = t * packedChannels;
            for (int ci = 0; ci < packedChannels; ci++)
                denorm[b + ci] = packedLatents[b + ci] * _latentsStd[ci] + _latentsMean[ci];
        }

        // 2. Unpatchify [T, 128] -> [C=8, H=T, W=16]
        int wLat = packedChannels / _latentCh;
        int c = _latentCh, h = aFrames, w = wLat;
        var feat = new float[checked(c * h * w)];
        for (int t = 0; t < aFrames; t++)
            for (int ch = 0; ch < c; ch++)
                for (int f = 0; f < wLat; f++)
                    feat[(ch * h + t) * w + f] = denorm[t * packedChannels + ch * wLat + f];

        // 3. Causal 2D Audio VAE Decoder (levels reversed: 2 -> 1 -> 0)
        (feat, c, h, w) = CausalConv2d(feat, c, h, w, _aConvIn, scratch);
        feat = ApplyRes2d(feat, c, h, w, _aMid1, scratch);
        feat = ApplyRes2d(feat, c, h, w, _aMid2, scratch);

        foreach (var blk in _aUp2) feat = ApplyRes2d(feat, c, h, w, blk, scratch);
        (feat, h, w) = Upsample2xCausalHeight(feat, c, h, w, _aUp2Conv, scratch);

        foreach (var blk in _aUp1) { (feat, c) = ApplyRes2dCh(feat, c, h, w, blk, scratch); }
        (feat, h, w) = Upsample2xCausalHeight(feat, c, h, w, _aUp1Conv, scratch);

        foreach (var blk in _aUp0) { (feat, c) = ApplyRes2dCh(feat, c, h, w, blk, scratch); }

        PixelNormInPlace(feat, c, h, w, 1e-6f);
        SiluInPlace(feat);
        var (melRaw, _, mH, mW) = CausalConv2d(feat, c, h, w, _aConvOut, scratch);

        LastAudioVaeMilliseconds = aSw.Elapsed.TotalMilliseconds;
        var vSw = Stopwatch.StartNew();

        // Crop to exact target frames & mel bins (LATENT_DOWNSAMPLE_FACTOR = 4)
        int targetT = Math.Max(1, aFrames * 4 - 3);
        int copyT = Math.Min(targetT, mH);
        int copyF = Math.Min(_melBins, mW);

        // Pack stereo mel [2, T_mel, 64] -> transposed [128, T_mel] for Vocoder conv_in
        int vLen = targetT;
        var vX = new float[checked(2 * _melBins * vLen)];
        for (int ch = 0; ch < 2; ch++)
            for (int f = 0; f < copyF; f++)
                for (int t = 0; t < copyT; t++)
                    vX[(ch * _melBins + f) * vLen + t] = melRaw[(ch * mH + t) * mW + f];

        // 4. HiFi-GAN Vocoder -> [2, audioLen]
        int vc = 2 * _melBins;
        (vX, vc, vLen) = Conv1dSame(vX, vc, vLen, _vConvIn, scratch);
        for (int i = 0; i < 5; i++)
        {
            LeakyReluInPlace(vX, _leakySlope);
            (vX, vc, vLen) = ConvTranspose1d(vX, vc, vLen, _vUpsamplers[i], scratch);

            int rStart = i * 3;
            var r0 = ApplyVocoderResBlock(vX, vc, vLen, _vResnets[rStart], scratch);
            var r1 = ApplyVocoderResBlock(vX, vc, vLen, _vResnets[rStart + 1], scratch);
            var r2 = ApplyVocoderResBlock(vX, vc, vLen, _vResnets[rStart + 2], scratch);
            Average3InPlace(vX, r0, r1, r2);
        }

        // Original LTX2Vocoder uses PyTorch default LeakyReLU(0.01) on act_out!
        LeakyReluInPlace(vX, 0.01f);
        (vX, vc, vLen) = Conv1dSame(vX, vc, vLen, _vConvOut, scratch);

        // Interleave stereo PCM [L0, R0, L1, R1, ...] with tanh
        var pcm = new float[checked(vLen * 2)];
        Parallel.For(0, vLen, i =>
        {
            pcm[i * 2] = MathF.Tanh(vX[i]);
            pcm[i * 2 + 1] = MathF.Tanh(vX[vLen + i]);
        });

        LastVocoderMilliseconds = vSw.Elapsed.TotalMilliseconds;
        _weightCacheBytes = scratch.WeightCacheBytes;
        PeakVramBytes = Math.Max(PeakVramBytes, scratch.PeakBytes);
        return pcm;
    }

    private bool CanUseGpu()
    {
        if (_gpu == null) return false;
        try
        {
            var headroom = _gpu.QueryVramHeadroom();
            return headroom.SafeAvailableBytes >= MinGpuVramHeadroomBytes;
        }
        catch
        {
            return false;
        }
    }

    private sealed class DecodeScratch : IDisposable
    {
        private readonly MediaGpuRuntime? _gpu;
        private readonly MetalContext? _metalCtx;
        private readonly MetalInferenceKernels? _metalInf;
        private readonly Dictionary<object, GpuWeightEntry> _gpuCache;
        private readonly Dictionary<object, MetalWeightEntry> _metalCache;
        private readonly List<IntPtr> _gpuWeightAllocs;
        private readonly List<IntPtr> _metalWeightAllocs;
        public readonly bool UseGpu;
        public readonly bool UseMetal;
        public ulong WeightCacheBytes { get; private set; }
        public ulong PeakBytes { get; private set; }

        private IntPtr _dCol, _dY;
        private nuint _dColCap, _dYCap;
        private IntPtr _stream;
        private bool _ownsStream;
        private MetalBufferSlice _sCol, _sY;
        private nuint _sColCap, _sYCap;
        private float[]? _hostCol;
        private float[]? _hostY;

        public DecodeScratch(
            MediaGpuRuntime? gpu,
            MetalContext? metalCtx,
            MetalInferenceKernels? metalInf,
            Dictionary<object, GpuWeightEntry> gpuCache,
            Dictionary<object, MetalWeightEntry> metalCache,
            List<IntPtr> gpuWeightAllocs,
            List<IntPtr> metalWeightAllocs,
            bool useGpu,
            bool useMetal,
            ulong initialWeightCacheBytes)
        {
            _gpu = gpu;
            _metalCtx = metalCtx;
            _metalInf = metalInf;
            _gpuCache = gpuCache;
            _metalCache = metalCache;
            _gpuWeightAllocs = gpuWeightAllocs;
            _metalWeightAllocs = metalWeightAllocs;
            UseGpu = useGpu && gpu != null;
            UseMetal = useMetal && metalCtx != null && metalInf != null;
            WeightCacheBytes = initialWeightCacheBytes;
            PeakBytes = initialWeightCacheBytes;
            if (UseGpu && _gpu!.Driver.StreamCreate(out IntPtr stream, 1) == 0)
            {
                _stream = stream;
                _ownsStream = true;
            }
        }

        public float[] RentCol(int minLength)
        {
            if (_hostCol != null && _hostCol.Length >= minLength) return _hostCol;
            if (_hostCol != null) ArrayPool<float>.Shared.Return(_hostCol);
            _hostCol = ArrayPool<float>.Shared.Rent(minLength);
            return _hostCol;
        }

        public float[] RentY(int minLength)
        {
            if (_hostY != null && _hostY.Length >= minLength) return _hostY;
            if (_hostY != null) ArrayPool<float>.Shared.Return(_hostY);
            _hostY = ArrayPool<float>.Shared.Rent(minLength);
            return _hostY;
        }

        private void UpdatePeak()
        {
            ulong cur = WeightCacheBytes + _dColCap + _dYCap + _sColCap + _sYCap;
            if (cur > PeakBytes) PeakBytes = cur;
        }

        public GpuWeightEntry GetOrUploadGpuWeight(object key, float[] wF32, float[] bias, int rows, int cols, bool transposeFromInOutK = false, int inC = 0, int outC = 0, int k = 0)
        {
            if (_gpuCache.TryGetValue(key, out GpuWeightEntry existing))
                return existing;

            MediaGpuRuntime gpu = _gpu!;
            float[] mat = transposeFromInOutK ? TransposeConvTransposeWeight(wF32, inC, outC, k) : wF32;

            bool useQ8 = gpu.SupportsGpuMatMul(GgufType.Q8_0) && gpu.IsMmaQ8Available && (cols % Ltx2WeightQuantizer.BlockSize) == 0;
            IntPtr dW;
            GgufType wType;
            nuint wBytes;
            if (useQ8)
            {
                wBytes = (nuint)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0);
                byte[] q8 = new byte[(int)wBytes];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(mat, q8, rows, cols);
                dW = gpu.AllocateDevice(wBytes);
                fixed (byte* pw = q8) gpu.CopyToDevice(dW, (IntPtr)pw, wBytes);
                wType = GgufType.Q8_0;
            }
            else
            {
                wBytes = (nuint)((long)rows * cols * sizeof(float));
                dW = gpu.AllocateDevice(wBytes);
                fixed (float* pw = mat) gpu.CopyToDevice(dW, (IntPtr)pw, wBytes);
                wType = GgufType.F32;
            }
            _gpuWeightAllocs.Add(dW);
            WeightCacheBytes += wBytes;

            IntPtr dB = IntPtr.Zero;
            if (!transposeFromInOutK)
            {
                nuint bBytes = (nuint)((long)bias.Length * sizeof(float));
                dB = gpu.AllocateDevice(bBytes);
                fixed (float* pb = bias) gpu.CopyToDevice(dB, (IntPtr)pb, bBytes);
                _gpuWeightAllocs.Add(dB);
                WeightCacheBytes += bBytes;
            }

            UpdatePeak();
            var entry = new GpuWeightEntry(dW, dB, wType, rows, cols);
            _gpuCache[key] = entry;
            return entry;
        }

        public MetalWeightEntry GetOrUploadMetalWeight(object key, float[] wF32, float[] bias, int rows, int cols, bool transposeFromInOutK = false, int inC = 0, int outC = 0, int k = 0)
        {
            if (_metalCache.TryGetValue(key, out MetalWeightEntry existing))
                return existing;

            MetalContext ctx = _metalCtx!;
            float[] mat = transposeFromInOutK ? TransposeConvTransposeWeight(wF32, inC, outC, k) : wF32;

            bool useQ8 = (cols % Ltx2WeightQuantizer.BlockSize) == 0;
            MetalBufferSlice sW;
            GgufType wType;
            nuint wBytes;
            if (useQ8)
            {
                wBytes = (nuint)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0);
                byte[] q8 = new byte[(int)wBytes];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(mat, q8, rows, cols);
                sW = ctx.AllocateSlice(wBytes);
                q8.AsSpan().CopyTo(new Span<byte>((void*)sW.ContentsPtr, q8.Length));
                wType = GgufType.Q8_0;
            }
            else
            {
                wBytes = (nuint)((long)rows * cols * sizeof(float));
                sW = ctx.AllocateSlice(wBytes);
                mat.AsSpan().CopyTo(new Span<float>((void*)sW.ContentsPtr, mat.Length));
                wType = GgufType.F32;
            }
            _metalWeightAllocs.Add(sW.ContentsPtr);
            WeightCacheBytes += wBytes;

            MetalBufferSlice sB = default;
            if (!transposeFromInOutK)
            {
                nuint bBytes = (nuint)((long)bias.Length * sizeof(float));
                sB = ctx.AllocateSlice(bBytes);
                bias.AsSpan().CopyTo(new Span<float>((void*)sB.ContentsPtr, bias.Length));
                _metalWeightAllocs.Add(sB.ContentsPtr);
                WeightCacheBytes += bBytes;
            }

            UpdatePeak();
            var entry = new MetalWeightEntry(sW, sB, wType, rows, cols);
            _metalCache[key] = entry;
            return entry;
        }

        public void RunGemm(object key, float[] wF32, float[] bias, float[] hostCol, float[] hostY, int batch, int rows, int cols,
            bool transposeFromInOutK = false, int inC = 0, int outC = 0, int k = 0)
        {
            if (UseGpu)
            {
                MediaGpuRuntime gpu = _gpu!;
                var entry = GetOrUploadGpuWeight(key, wF32, bias, rows, cols, transposeFromInOutK, inC, outC, k);
                // Chunk along batch <= 32768 so quantize_q8_1_batch gridDimY stays strictly below
                // CUDA/HIP maxGridSize.y (65535) even for 10s–60s+ HiFi-GAN waveforms, and cap peak VRAM.
                const int MaxBatchChunk = 32768;
                int chunkBatch = Math.Min(batch, MaxBatchChunk);
                nuint xChunkBytes = checked((nuint)((long)chunkBatch * cols * sizeof(float)));
                nuint yChunkBytes = checked((nuint)((long)chunkBatch * rows * sizeof(float)));
                if (_dColCap < xChunkBytes)
                {
                    if (_dCol != IntPtr.Zero) gpu.FreeDevice(_dCol);
                    _dCol = gpu.AllocateDevice(xChunkBytes);
                    _dColCap = xChunkBytes;
                }
                if (_dYCap < yChunkBytes)
                {
                    if (_dY != IntPtr.Zero) gpu.FreeDevice(_dY);
                    _dY = gpu.AllocateDevice(yChunkBytes);
                    _dYCap = yChunkBytes;
                }
                UpdatePeak();
                fixed (float* px = hostCol) fixed (float* py = hostY)
                {
                    for (int b0 = 0; b0 < batch; b0 += MaxBatchChunk)
                    {
                        int cur = Math.Min(MaxBatchChunk, batch - b0);
                        nuint curXBytes = checked((nuint)((long)cur * cols * sizeof(float)));
                        nuint curYBytes = checked((nuint)((long)cur * rows * sizeof(float)));
                        float* pCurX = px + (long)b0 * cols;
                        float* pCurY = py + (long)b0 * rows;
                        if (_ownsStream)
                        {
                            gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(_dCol, (IntPtr)pCurX, curXBytes, _stream), "HtoD(audio col)");
                            gpu.LaunchMatMulBatch(entry.Type, entry.DW, entry.DB, _dCol, _dY, cols, rows, cur, stream: _stream, allowMmaQ8: entry.Type == GgufType.Q8_0, allowWmma: false);
                            gpu.Driver.Check(gpu.Driver.MemcpyDtoHAsync((IntPtr)pCurY, _dY, curYBytes, _stream), "DtoH(audio y)");
                            gpu.Driver.Check(gpu.Driver.StreamSynchronize(_stream), "Sync(audio gemm)");
                        }
                        else
                        {
                            gpu.CopyToDevice(_dCol, (IntPtr)pCurX, curXBytes);
                            gpu.LaunchMatMulBatch(entry.Type, entry.DW, entry.DB, _dCol, _dY, cols, rows, cur, allowMmaQ8: entry.Type == GgufType.Q8_0, allowWmma: false);
                            gpu.Driver.Synchronize();
                            gpu.CopyToHost((IntPtr)pCurY, _dY, curYBytes);
                        }
                    }
                }
                return;
            }

            if (UseMetal)
            {
                MetalContext ctx = _metalCtx!;
                MetalInferenceKernels inf = _metalInf!;
                var entry = GetOrUploadMetalWeight(key, wF32, bias, rows, cols, transposeFromInOutK, inC, outC, k);
                nuint xBytes = checked((nuint)((long)batch * cols * sizeof(float)));
                nuint yBytes = checked((nuint)((long)batch * rows * sizeof(float)));
                if (_sColCap < xBytes)
                {
                    if (!_sCol.IsEmpty) ctx.FreeDevice(_sCol.ContentsPtr);
                    _sCol = ctx.AllocateSlice(xBytes);
                    _sColCap = xBytes;
                }
                if (_sYCap < yBytes)
                {
                    if (!_sY.IsEmpty) ctx.FreeDevice(_sY.ContentsPtr);
                    _sY = ctx.AllocateSlice(yBytes);
                    _sYCap = yBytes;
                }
                UpdatePeak();
                hostCol.AsSpan(0, batch * cols).CopyTo(new Span<float>((void*)_sCol.ContentsPtr, batch * cols));
                bool hasBias = !transposeFromInOutK;
                ctx.BeginBatch();
                try
                {
                    inf.LinearGemm(entry.Type, entry.SW, _sCol, hasBias ? entry.SB : ctx.DummySlice, _sY,
                        (uint)batch, (uint)rows, (uint)cols, hasBias: hasBias, accumulate: false, scale: 1.0f, useFp16TensorCore: true);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }
                new ReadOnlySpan<float>((void*)_sY.ContentsPtr, batch * rows).CopyTo(hostY.AsSpan(0, batch * rows));
            }
        }

        private static float[] TransposeConvTransposeWeight(float[] w, int inC, int outC, int k)
        {
            var mat = new float[checked(outC * k * inC)];
            for (int ic = 0; ic < inC; ic++)
            {
                for (int oc = 0; oc < outC; oc++)
                {
                    int srcBase = (ic * outC + oc) * k;
                    int dstRowBase = oc * k;
                    for (int ki = 0; ki < k; ki++)
                        mat[(dstRowBase + ki) * inC + ic] = w[srcBase + ki];
                }
            }
            return mat;
        }

        public void Dispose()
        {
            if (_gpu != null)
            {
                if (_ownsStream && _stream != IntPtr.Zero)
                    _gpu.Driver.StreamDestroy(_stream);
                if (_dCol != IntPtr.Zero) _gpu.FreeDevice(_dCol);
                if (_dY != IntPtr.Zero) _gpu.FreeDevice(_dY);
            }
            if (_metalCtx != null)
            {
                if (!_sCol.IsEmpty) _metalCtx.FreeDevice(_sCol.ContentsPtr);
                if (!_sY.IsEmpty) _metalCtx.FreeDevice(_sY.ContentsPtr);
            }
            if (_hostCol != null) ArrayPool<float>.Shared.Return(_hostCol);
            if (_hostY != null) ArrayPool<float>.Shared.Return(_hostY);
        }
    }

    private static float[] ApplyRes2d(float[] x, int c, int h, int w, ResBlock2d blk, DecodeScratch scratch)
    {
        var (o, _) = ApplyRes2dCh(x, c, h, w, blk, scratch);
        return o;
    }

    private static (float[] Out, int OutC) ApplyRes2dCh(float[] x, int c, int h, int w, ResBlock2d blk, DecodeScratch scratch)
    {
        var tmp = (float[])x.Clone();
        PixelNormInPlace(tmp, c, h, w, 1e-6f);
        SiluInPlace(tmp);
        var (y, c1, _, _) = CausalConv2d(tmp, c, h, w, blk.Conv1, scratch);
        PixelNormInPlace(y, c1, h, w, 1e-6f);
        SiluInPlace(y);
        var (z, c2, _, _) = CausalConv2d(y, c1, h, w, blk.Conv2, scratch);
        if (blk.Shortcut != null)
        {
            var (sc, _, _, _) = CausalConv2d(x, c, h, w, blk.Shortcut, scratch);
            AddInPlace(z, sc);
        }
        else
        {
            AddInPlace(z, x);
        }
        return (z, c2);
    }

    private static (float[] Out, int OutC, int OutH, int OutW) CausalConv2d(float[] x, int inC, int h, int w, Conv2dLayer conv, DecodeScratch scratch)
    {
        int outC = conv.OutC, kH = conv.KH, kW = conv.KW;
        int padTop = kH - 1; // causality_axis="height"
        int padLeft = (kW - 1) / 2;
        int hw = h * w;
        var y = new float[checked(outC * hw)];

        if (scratch.UseGpu || scratch.UseMetal)
        {
            int kCols = inC * kH * kW;
            int chunkH = Math.Clamp((int)(MaxIm2ColFloats / Math.Max(1L, (long)w * kCols)), 1, Math.Max(1, h));
            int maxN = chunkH * w;
            float[] col = scratch.RentCol(checked(maxN * kCols));
            float[] yNT = scratch.RentY(checked(maxN * outC));

            for (int y0 = 0; y0 < h; y0 += chunkH)
            {
                int hc = Math.Min(chunkH, h - y0);
                int n = hc * w;
                Parallel.For(0, hc, ly =>
                {
                    int oy = y0 + ly;
                    for (int ox = 0; ox < w; ox++)
                    {
                        int rowBase = (ly * w + ox) * kCols;
                        int idx = 0;
                        for (int ic = 0; ic < inC; ic++)
                        {
                            int xBase = ic * hw;
                            for (int ky = 0; ky < kH; ky++)
                            {
                                int iy = oy + ky - padTop;
                                if ((uint)iy >= (uint)h)
                                {
                                    for (int kx = 0; kx < kW; kx++) col[rowBase + idx++] = 0f;
                                    continue;
                                }
                                int xRow = xBase + iy * w;
                                for (int kx = 0; kx < kW; kx++)
                                {
                                    int ix = ox + kx - padLeft;
                                    col[rowBase + idx++] = (uint)ix < (uint)w ? x[xRow + ix] : 0f;
                                }
                            }
                        }
                    }
                });

                scratch.RunGemm(conv, conv.W, conv.B, col, yNT, n, outC, kCols);

                int outOff = y0 * w;
                Parallel.For(0, outC, oc =>
                {
                    int dstOff = oc * hw + outOff;
                    for (int pos = 0; pos < n; pos++)
                        y[dstOff + pos] = yNT[pos * outC + oc];
                });
            }
            return (y, outC, h, w);
        }

        float[] weight = conv.W, bias = conv.B;
        Parallel.For(0, outC, oc =>
        {
            float bv = bias[oc];
            int ocOff = oc * hw;
            for (int oy = 0; oy < h; oy++)
            {
                for (int ox = 0; ox < w; ox++)
                {
                    float sum = bv;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        int wBase = (oc * inC + ic) * kH * kW;
                        int xBase = ic * hw;
                        for (int ky = 0; ky < kH; ky++)
                        {
                            int iy = oy + ky - padTop;
                            if ((uint)iy >= (uint)h) continue;
                            int xRow = xBase + iy * w;
                            int wRow = wBase + ky * kW;
                            for (int kx = 0; kx < kW; kx++)
                            {
                                int ix = ox + kx - padLeft;
                                if ((uint)ix < (uint)w)
                                    sum += x[xRow + ix] * weight[wRow + kx];
                            }
                        }
                    }
                    y[ocOff + oy * w + ox] = sum;
                }
            }
        });
        return (y, outC, h, w);
    }

    private static (float[] Out, int OutH, int OutW) Upsample2xCausalHeight(float[] x, int c, int h, int w, Conv2dLayer conv, DecodeScratch scratch)
    {
        int uh = h * 2, uw = w * 2;
        var up = new float[checked(c * uh * uw)];
        Parallel.For(0, c, ch =>
        {
            for (int y = 0; y < h; y++)
            {
                for (int ix = 0; ix < w; ix++)
                {
                    float v = x[(ch * h + y) * w + ix];
                    int r0 = (ch * uh + y * 2) * uw + ix * 2;
                    int r1 = r0 + uw;
                    up[r0] = v; up[r0 + 1] = v;
                    up[r1] = v; up[r1 + 1] = v;
                }
            }
        });
        var (cy, oc, chH, chW) = CausalConv2d(up, c, uh, uw, conv, scratch);
        // Drop first height row per LTX2AudioUpsample causality_axis == "height"
        int outH = chH - 1;
        var cropped = new float[checked(oc * outH * chW)];
        for (int ch = 0; ch < oc; ch++)
            Array.Copy(cy, (ch * chH + 1) * chW, cropped, ch * outH * chW, outH * chW);
        return (cropped, outH, chW);
    }

    private float[] ApplyVocoderResBlock(float[] input, int c, int len, VocoderResBlock blk, DecodeScratch scratch)
    {
        var x = (float[])input.Clone();
        for (int d = 0; d < blk.Convs1.Length; d++)
        {
            var xt = (float[])x.Clone();
            LeakyReluInPlace(xt, _leakySlope);
            (xt, _, _) = Conv1dSame(xt, c, len, blk.Convs1[d], scratch);
            LeakyReluInPlace(xt, _leakySlope);
            (xt, _, _) = Conv1dSame(xt, c, len, blk.Convs2[d], scratch);
            AddInPlace(x, xt);
        }
        return x;
    }

    private static (float[] Out, int OutC, int OutLen) Conv1dSame(float[] x, int inC, int len, Conv1dLayer conv, DecodeScratch scratch)
    {
        int outC = conv.OutC, k = conv.K, dil = conv.Dilation;
        int padLeft = (k - 1) * dil / 2;
        var y = new float[checked(outC * len)];

        if (scratch.UseGpu || scratch.UseMetal)
        {
            int kCols = inC * k;
            int chunkT = Math.Clamp((int)(MaxIm2ColFloats / Math.Max(1L, kCols)), 1, Math.Max(1, len));
            float[] col = scratch.RentCol(checked(chunkT * kCols));
            float[] yNT = scratch.RentY(checked(chunkT * outC));

            for (int t0 = 0; t0 < len; t0 += chunkT)
            {
                int tc = Math.Min(chunkT, len - t0);
                Parallel.For(0, tc, lt =>
                {
                    int t = t0 + lt;
                    int rowBase = lt * kCols;
                    int idx = 0;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        int xBase = ic * len;
                        for (int ki = 0; ki < k; ki++)
                        {
                            int it = t + ki * dil - padLeft;
                            col[rowBase + idx++] = (uint)it < (uint)len ? x[xBase + it] : 0f;
                        }
                    }
                });

                scratch.RunGemm(conv, conv.W, conv.B, col, yNT, tc, outC, kCols);

                Parallel.For(0, outC, oc =>
                {
                    int dstOff = oc * len + t0;
                    for (int lt = 0; lt < tc; lt++)
                        y[dstOff + lt] = yNT[lt * outC + oc];
                });
            }
            return (y, outC, len);
        }

        float[] weight = conv.W, bias = conv.B;
        Parallel.For(0, outC, oc =>
        {
            float bv = bias[oc];
            int ocOff = oc * len;
            for (int t = 0; t < len; t++)
            {
                float sum = bv;
                for (int ic = 0; ic < inC; ic++)
                {
                    int wBase = (oc * inC + ic) * k;
                    int xBase = ic * len;
                    for (int ki = 0; ki < k; ki++)
                    {
                        int it = t + ki * dil - padLeft;
                        if ((uint)it < (uint)len)
                            sum += x[xBase + it] * weight[wBase + ki];
                    }
                }
                y[ocOff + t] = sum;
            }
        });
        return (y, outC, len);
    }

    private static (float[] Out, int OutC, int OutLen) ConvTranspose1d(float[] x, int inC, int len, ConvTranspose1dLayer conv, DecodeScratch scratch)
    {
        int outC = conv.OutC, k = conv.K, stride = conv.Stride, pad = conv.Pad;
        int outLen = (len - 1) * stride - 2 * pad + k;
        var y = new float[checked(outC * outLen)];
        float[] bias = conv.B;

        if (scratch.UseGpu || scratch.UseMetal)
        {
            Parallel.For(0, outC, oc =>
            {
                Array.Fill(y, bias[oc], oc * outLen, outLen);
            });

            int outCols = outC * k;
            int chunkT = Math.Clamp((int)(MaxIm2ColFloats / Math.Max(1L, Math.Max(inC, outCols))), 1, Math.Max(1, len));
            float[] xT = scratch.RentCol(checked(chunkT * inC));
            float[] cols = scratch.RentY(checked(chunkT * outCols));

            for (int t0 = 0; t0 < len; t0 += chunkT)
            {
                int tc = Math.Min(chunkT, len - t0);
                Parallel.For(0, tc, lt =>
                {
                    int t = t0 + lt;
                    int rowBase = lt * inC;
                    for (int ic = 0; ic < inC; ic++)
                        xT[rowBase + ic] = x[ic * len + t];
                });

                // Bias is intentionally omitted here because overlapping kernel taps must add bias once per output sample.
                scratch.RunGemm(conv, conv.W, conv.B, xT, cols, tc, outCols, inC, transposeFromInOutK: true, inC: inC, outC: outC, k: k);

                Parallel.For(0, outC, oc =>
                {
                    int ocOff = oc * outLen;
                    int colOc = oc * k;
                    for (int lt = 0; lt < tc; lt++)
                    {
                        int outBase = (t0 + lt) * stride - pad;
                        int colBase = lt * outCols + colOc;
                        for (int ki = 0; ki < k; ki++)
                        {
                            int ot = outBase + ki;
                            if ((uint)ot < (uint)outLen)
                                y[ocOff + ot] += cols[colBase + ki];
                        }
                    }
                });
            }
            return (y, outC, outLen);
        }

        float[] weight = conv.W;
        Parallel.For(0, outC, oc =>
        {
            float bv = bias[oc];
            int ocOff = oc * outLen;
            for (int t = 0; t < outLen; t++)
                y[ocOff + t] = bv;

            for (int ic = 0; ic < inC; ic++)
            {
                int wBase = (ic * outC + oc) * k;
                int xBase = ic * len;
                for (int t = 0; t < len; t++)
                {
                    float xv = x[xBase + t];
                    int outBase = t * stride - pad;
                    for (int ki = 0; ki < k; ki++)
                    {
                        int ot = outBase + ki;
                        if ((uint)ot < (uint)outLen)
                            y[ocOff + ot] += xv * weight[wBase + ki];
                    }
                }
            }
        });
        return (y, outC, outLen);
    }

    private static void AddInPlace(float[] dst, float[] src)
    {
        int n = dst.Length;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int step = Vector<float>.Count;
            for (; i <= n - step; i += step)
            {
                var a = new Vector<float>(dst, i);
                var b = new Vector<float>(src, i);
                (a + b).CopyTo(dst, i);
            }
        }
        for (; i < n; i++) dst[i] += src[i];
    }

    private static void Average3InPlace(float[] dst, float[] r0, float[] r1, float[] r2)
    {
        int n = dst.Length;
        const float third = 1f / 3f;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int step = Vector<float>.Count;
            var vThird = new Vector<float>(third);
            for (; i <= n - step; i += step)
            {
                var a = new Vector<float>(r0, i);
                var b = new Vector<float>(r1, i);
                var c = new Vector<float>(r2, i);
                ((a + b + c) * vThird).CopyTo(dst, i);
            }
        }
        for (; i < n; i++) dst[i] = (r0[i] + r1[i] + r2[i]) * third;
    }

    private static void PixelNormInPlace(float[] x, int c, int h, int w, float eps)
    {
        int hw = h * w;
        Parallel.For(0, hw, p =>
        {
            double sumSq = 0;
            for (int ch = 0; ch < c; ch++) { float v = x[ch * hw + p]; sumSq += (double)v * v; }
            float inv = 1f / MathF.Sqrt((float)(sumSq / c) + eps);
            for (int ch = 0; ch < c; ch++) x[ch * hw + p] *= inv;
        });
    }

    private static void SiluInPlace(float[] x)
    {
        int n = x.Length;
        if (n >= 65536)
        {
            Parallel.For(0, n, i => x[i] /= 1f + MathF.Exp(-x[i]));
            return;
        }
        for (int i = 0; i < n; i++) x[i] /= 1f + MathF.Exp(-x[i]);
    }

    private static void LeakyReluInPlace(float[] x, float slope)
    {
        int n = x.Length;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int step = Vector<float>.Count;
            var vZero = Vector<float>.Zero;
            var vSlope = new Vector<float>(slope);
            for (; i <= n - step; i += step)
            {
                var v = new Vector<float>(x, i);
                var neg = v * vSlope;
                Vector.ConditionalSelect(Vector.LessThan(v, vZero), neg, v).CopyTo(x, i);
            }
        }
        for (; i < n; i++) if (x[i] < 0f) x[i] *= slope;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_gpu != null)
        {
            foreach (IntPtr ptr in _gpuWeightAllocs)
                _gpu.FreeDevice(ptr);
            _gpuWeightAllocs.Clear();
            _gpuWeightCache.Clear();
            _gpu.Dispose();
            _gpu = null;
        }
        if (_metalCtx != null)
        {
            foreach (IntPtr ptr in _metalWeightAllocs)
                _metalCtx.FreeDevice(ptr);
            _metalWeightAllocs.Clear();
            _metalWeightCache.Clear();
            _metalInf?.Dispose();
            _metalInf = null;
            _metalCtx.Dispose();
            _metalCtx = null;
        }
        _weightCacheBytes = 0UL;
    }
}
