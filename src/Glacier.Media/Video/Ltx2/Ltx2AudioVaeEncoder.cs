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
/// Pure .NET 10 Native AOT real-weight <c>AutoencoderKLLTX2Audio</c> encoder mapping raw mono/stereo PCM waveforms
/// directly into normalized LTX-2 audio latents <c>[targetAudioLatentFrames, 128]</c> for <c>t_audio = 0.0</c>
/// Audio-to-Video (A2V) lip-sync conditioning.
/// Matches Lightricks <c>ltx_core/model/audio_vae/ops.py</c> (<c>AudioProcessor</c>) and diffusers
/// <c>autoencoder_kl_ltx2_audio.py</c> bit-for-bit:
/// <list type="bullet">
/// <item>Anti-aliased resampling to <c>16 kHz</c> stereo, reflect-padded <c>center=True</c> <c>n_fft=1024</c> Hann STFT (<c>hop=160</c>, <c>power=1.0</c>).</item>
/// <item>Slaney-scale / Slaney-area-normalized 64-bin Mel filterbank (<c>f_min=0</c>, <c>f_max=8000</c>), <c>ln(max(mel, 1e-5))</c>.</item>
/// <item>Causal 2D pixel-norm ResNet encoder with <c>causality_axis="height"</c> asymmetric downsample pad <c>(left=0, right=1, top=2, bottom=0)</c>.</item>
/// <item>Takes <c>mu</c> half of <c>double_z</c> output (<c>[8, T, 16]</c>), patchifies to <c>[T, 128]</c>, and normalizes <c>(x - latents_mean) / latents_std</c>.</item>
/// </list>
/// Supports NVIDIA CUDA, AMD ROCm/HIP, and Apple Silicon Metal 3/4 with cached device weights and full CPU fallback.
/// </summary>
public sealed unsafe class Ltx2RealAudioVaeEncoder : IDisposable
{
    public const int DefaultSampleRate = 16000;
    public const int DefaultFftSize = 1024;
    public const int DefaultHopLength = 160;
    public const int DefaultMelBins = 64;
    public const int DefaultLatentChannels = 8;
    public const float MelLogClampMin = 1e-5f;

    private const long MaxIm2ColFloats = 16L * 1024 * 1024; // 64 MB im2col cap
    private const ulong MinGpuVramHeadroomBytes = 256UL * 1024 * 1024;
    private const float PixelNormEps = 1e-6f;

    private readonly float[] _latentsMean;
    private readonly float[] _latentsStd;

    // Encoder tensors (ch_mult = [1, 2, 4], num_res_blocks = 2)
    private readonly Conv2dLayer _convIn;
    private readonly ResBlock2d[] _down0;
    private readonly Conv2dLayer _down0Sample;
    private readonly ResBlock2d[] _down1;
    private readonly Conv2dLayer _down1Sample;
    private readonly ResBlock2d[] _down2;
    private readonly ResBlock2d _mid1;
    private readonly ResBlock2d _mid2;
    private readonly Conv2dLayer _convOut;

    private readonly int _melBins;
    private readonly int _latentCh;
    private readonly int _melHopLength;
    private readonly int _nFft;
    private readonly float[] _hannWindow;
    private readonly float[][] _melFilterbank; // [melBins][nFft/2 + 1]
    private readonly float[] _fftCos;
    private readonly float[] _fftSin;

    private MediaGpuRuntime? _gpu;
    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;

    private readonly Dictionary<object, GpuWeightEntry> _gpuWeightCache = new();
    private readonly Dictionary<object, MetalWeightEntry> _metalWeightCache = new();
    private readonly List<IntPtr> _gpuWeightAllocs = new();
    private readonly List<IntPtr> _metalWeightAllocs = new();
    private ulong _weightCacheBytes;
    private bool _disposed;

    public int SampleRate { get; }
    public int MelBins => _melBins;
    public int LatentChannels => _latentCh;
    public int PackedChannels { get; }
    public bool IsGpuAccelerated => _gpu != null || IsMetalAccelerated;
    public bool IsMetalAccelerated => _metalCtx != null && _metalInf != null;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : IsMetalAccelerated ? "Metal" : "Cpu";
    public double LastEncodeMilliseconds { get; private set; }
    public ulong PeakVramBytes { get; private set; }

    private sealed record Conv2dLayer(float[] W, float[] B, int OutC, int InC, int KH, int KW);
    private sealed record ResBlock2d(Conv2dLayer Conv1, Conv2dLayer Conv2, Conv2dLayer? Shortcut);
    private readonly record struct GpuWeightEntry(IntPtr DW, IntPtr DB, GgufType Type, int Rows, int Cols);
    private readonly record struct MetalWeightEntry(MetalBufferSlice SW, MetalBufferSlice SB, GgufType Type, int Rows, int Cols);

    private Ltx2RealAudioVaeEncoder(
        float[] latentsMean,
        float[] latentsStd,
        Conv2dLayer convIn,
        ResBlock2d[] down0, Conv2dLayer down0Sample,
        ResBlock2d[] down1, Conv2dLayer down1Sample,
        ResBlock2d[] down2,
        ResBlock2d mid1, ResBlock2d mid2,
        Conv2dLayer convOut,
        int sampleRate, int melBins, int latentCh, int melHopLength, int nFft,
        MediaGpuRuntime? gpu = null,
        MetalContext? metalCtx = null,
        MetalInferenceKernels? metalInf = null)
    {
        _latentsMean = latentsMean;
        _latentsStd = latentsStd;
        _convIn = convIn;
        _down0 = down0; _down0Sample = down0Sample;
        _down1 = down1; _down1Sample = down1Sample;
        _down2 = down2;
        _mid1 = mid1; _mid2 = mid2;
        _convOut = convOut;
        SampleRate = sampleRate;
        _melBins = melBins;
        _latentCh = latentCh;
        PackedChannels = latentCh * (melBins / 4);
        _melHopLength = melHopLength;
        _nFft = nFft;
        _hannWindow = BuildPeriodicHannWindow(nFft);
        _melFilterbank = BuildSlaneyMelFilterbank(sampleRate, nFft, melBins, 0.0, sampleRate / 2.0);
        (_fftCos, _fftSin) = BuildFftTwiddles(nFft);
        _gpu = gpu;
        _metalCtx = metalCtx;
        _metalInf = metalInf;
    }

    /// <summary>
    /// Attempts to load <see cref="Ltx2RealAudioVaeEncoder"/> from either an LTX-2 root model directory
    /// (containing <c>audio_vae/</c>) or directly from an <c>audio_vae/</c> directory.
    /// Returns <see langword="null"/> if the directory or required encoder tensors are missing.
    /// </summary>
    public static Ltx2RealAudioVaeEncoder? TryLoad(
        string modelDir,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        if (string.IsNullOrWhiteSpace(modelDir) || !Directory.Exists(modelDir))
            return null;

        string audioVaeDir = Directory.Exists(Path.Combine(modelDir, "audio_vae"))
            ? Path.Combine(modelDir, "audio_vae")
            : modelDir;

        if (!File.Exists(Path.Combine(audioVaeDir, "diffusion_pytorch_model.safetensors")) &&
            !File.Exists(Path.Combine(audioVaeDir, "model.safetensors")))
        {
            return null;
        }

        try
        {
            return LoadFromDirectory(audioVaeDir, devicePreference: devicePreference);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Ltx2AudioVaeEncoder] Failed to load from '{audioVaeDir}': {ex.Message}", ex);
            return null;
        }
    }

    /// <summary>
    /// Loads <see cref="Ltx2RealAudioVaeEncoder"/> from an LTX-2 <c>audio_vae/</c> directory.
    /// </summary>
    public static Ltx2RealAudioVaeEncoder LoadFromDirectory(
        string audioVaeDir,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        Ltx2AudioVaeConfig? config = null)
    {
        var cfg = config ?? new Ltx2AudioVaeConfig();
        var (gpu, metalCtx, metalInf) = AcquireDevice(devicePreference);
        try
        {
            using var store = ShardedSafetensorsStore.Open(audioVaeDir);
            if (!store.Contains("encoder.conv_in.conv.weight"))
                throw new InvalidDataException($"Audio VAE encoder weights ('encoder.conv_in.conv.weight') not found in '{audioVaeDir}'.");

            Conv2dLayer LoadC2(string keyPrefix)
            {
                var wi = store.GetTensorInfo(keyPrefix + ".weight");
                float[] w = store.ReadAsFloat32Array(keyPrefix + ".weight");
                float[] b = store.ReadAsFloat32Array(keyPrefix + ".bias");
                return new Conv2dLayer(w, b, (int)wi.Shape[0], (int)wi.Shape[1], (int)wi.Shape[2], (int)wi.Shape[3]);
            }

            ResBlock2d LoadR2(string p)
            {
                string scKey = p + ".nin_shortcut.conv.weight";
                return new ResBlock2d(
                    LoadC2(p + ".conv1.conv"),
                    LoadC2(p + ".conv2.conv"),
                    store.Contains(scKey) ? LoadC2(p + ".nin_shortcut.conv") : null);
            }

            float[] mean = store.ReadAsFloat32Array("latents_mean");
            float[] std = store.ReadAsFloat32Array("latents_std");

            var convIn = LoadC2("encoder.conv_in.conv");
            var down0 = new[] { LoadR2("encoder.down.0.block.0"), LoadR2("encoder.down.0.block.1") };
            var down0Sample = LoadC2("encoder.down.0.downsample.conv");
            var down1 = new[] { LoadR2("encoder.down.1.block.0"), LoadR2("encoder.down.1.block.1") };
            var down1Sample = LoadC2("encoder.down.1.downsample.conv");
            var down2 = new[] { LoadR2("encoder.down.2.block.0"), LoadR2("encoder.down.2.block.1") };
            var mid1 = LoadR2("encoder.mid.block_1");
            var mid2 = LoadR2("encoder.mid.block_2");
            var convOut = LoadC2("encoder.conv_out.conv");

            return new Ltx2RealAudioVaeEncoder(
                mean, std, convIn, down0, down0Sample, down1, down1Sample, down2, mid1, mid2, convOut,
                sampleRate: cfg.SampleRate > 0 ? cfg.SampleRate : DefaultSampleRate,
                melBins: cfg.MelBins > 0 ? cfg.MelBins : DefaultMelBins,
                latentCh: cfg.LatentChannels > 0 ? cfg.LatentChannels : DefaultLatentChannels,
                melHopLength: cfg.MelHopLength > 0 ? cfg.MelHopLength : DefaultHopLength,
                nFft: DefaultFftSize,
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
    /// Creates a deterministic synthetic <see cref="Ltx2RealAudioVaeEncoder"/> matching the exact
    /// LTX-2 <c>AutoencoderKLLTX2Audio</c> encoder topology for CPU-vs-GPU parity and unit tests.
    /// </summary>
    public static Ltx2RealAudioVaeEncoder CreateSyntheticForTest(
        int latentCh = 8,
        int melBins = 16,
        int baseCh = 32,
        int seed = 1337,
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

        int c0 = baseCh, c1 = baseCh * 2, c2 = baseCh * 4;
        int packedCh = latentCh * (melBins / 4);
        var mean = RandArr(packedCh, 0.05f);
        var std = RandArr(packedCh, 0.1f, 1.0f);

        var (gpu, metalCtx, metalInf) = AcquireDevice(devicePreference);
        return new Ltx2RealAudioVaeEncoder(
            mean, std,
            MakeC2(c0, 2, 3, 3),
            [MakeR2(c0, c0), MakeR2(c0, c0)], MakeC2(c0, c0, 3, 3),
            [MakeR2(c0, c1), MakeR2(c1, c1)], MakeC2(c1, c1, 3, 3),
            [MakeR2(c1, c2), MakeR2(c2, c2)],
            MakeR2(c2, c2), MakeR2(c2, c2),
            MakeC2(latentCh * 2, c2, 3, 3),
            DefaultSampleRate, melBins, latentCh, DefaultHopLength, DefaultFftSize,
            gpu, metalCtx, metalInf);
    }

    /// <summary>
    /// Encodes interleaved mono or stereo PCM audio into normalized LTX-2 audio latents
    /// of exact shape <c>[targetAudioLatentFrames, PackedChannels]</c> (<c>targetAudioLatentFrames * 128</c>).
    /// Shorter waveforms are zero-padded (silence); longer waveforms are trimmed cleanly.
    /// </summary>
    public float[] EncodeAudio(
        ReadOnlySpan<float> interleavedPcm,
        int sampleRate,
        int channels,
        int targetAudioLatentFrames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetAudioLatentFrames);

        var sw = Stopwatch.StartNew();

        int targetMelFrames = Math.Max(1, targetAudioLatentFrames * 4 - 3);
        int targetSamples = Math.Max(_melHopLength, (targetMelFrames - 1) * _melHopLength);

        // 1. Convert to stereo & resample to 16 kHz (pad with silence / trim to exact targetSamples)
        float[] stereo16k = PrepareStereoWaveform(interleavedPcm, sampleRate, channels, SampleRate, targetSamples);

        // 2. Compute exact log-mel spectrogram [2, targetMelFrames, melBins]
        float[] mel = ComputeStereoLogMelSpectrogram(stereo16k, targetSamples, targetMelFrames);

        // 3. Run AutoencoderKLLTX2Audio encoder -> normalized [targetAudioLatentFrames, PackedChannels]
        float[] latents = EncodeMelSpectrogram(mel, targetMelFrames, targetAudioLatentFrames);

        LastEncodeMilliseconds = sw.Elapsed.TotalMilliseconds;
        return latents;
    }

    /// <summary>
    /// Encodes a precomputed stereo log-mel spectrogram <c>[2, melFrames, MelBins]</c> into normalized
    /// LTX-2 audio latents <c>[targetAudioLatentFrames, PackedChannels]</c>.
    /// </summary>
    public float[] EncodeMelSpectrogram(ReadOnlySpan<float> mel, int melFrames, int targetAudioLatentFrames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(melFrames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetAudioLatentFrames);
        if (mel.Length < checked(2 * melFrames * _melBins))
            throw new ArgumentException($"Expected at least {2 * melFrames * _melBins} floats for stereo mel [2, {melFrames}, {_melBins}].", nameof(mel));

        bool useGpu = _gpu != null && CanUseGpu();
        bool useMetal = !useGpu && IsMetalAccelerated;
        PeakVramBytes = _weightCacheBytes;

        using var scratch = new EncodeScratch(_gpu, _metalCtx, _metalInf, _gpuWeightCache, _metalWeightCache, _gpuWeightAllocs, _metalWeightAllocs, useGpu, useMetal, _weightCacheBytes);

        int c = 2, h = melFrames, w = _melBins;
        var feat = new float[checked(c * h * w)];
        mel.Slice(0, feat.Length).CopyTo(feat);

        // Encoder forward: conv_in -> down.0 (ds) -> down.1 (ds) -> down.2 -> mid -> PixelNorm+SiLU -> conv_out
        (feat, c, h, w) = CausalConv2d(feat, c, h, w, _convIn, scratch);

        foreach (var blk in _down0) (feat, c) = ApplyRes2dCh(feat, c, h, w, blk, scratch);
        (feat, h, w) = Downsample2xCausalHeight(feat, c, h, w, _down0Sample, scratch);

        foreach (var blk in _down1) (feat, c) = ApplyRes2dCh(feat, c, h, w, blk, scratch);
        (feat, h, w) = Downsample2xCausalHeight(feat, c, h, w, _down1Sample, scratch);

        foreach (var blk in _down2) (feat, c) = ApplyRes2dCh(feat, c, h, w, blk, scratch);

        (feat, c) = ApplyRes2dCh(feat, c, h, w, _mid1, scratch);
        (feat, c) = ApplyRes2dCh(feat, c, h, w, _mid2, scratch);

        PixelNormInPlace(feat, c, h, w, PixelNormEps);
        SiluInPlace(feat);
        var (outRaw, outC, outH, outW) = CausalConv2d(feat, c, h, w, _convOut, scratch);

        if (outC < _latentCh)
            throw new InvalidDataException($"Encoder conv_out returned {outC} channels; expected at least {_latentCh}.");

        // Take mu half [latentCh, outH, outW], patchify [8, T, 16] -> [T, 128], normalize (x - mean) / std
        int wLat = PackedChannels / _latentCh;
        int copyT = Math.Min(targetAudioLatentFrames, outH);
        int copyF = Math.Min(wLat, outW);
        var result = new float[checked(targetAudioLatentFrames * PackedChannels)];

        for (int t = 0; t < copyT; t++)
        {
            int dstBase = t * PackedChannels;
            for (int ch = 0; ch < _latentCh; ch++)
            {
                int srcRow = (ch * outH + t) * outW;
                int chBase = ch * wLat;
                for (int f = 0; f < copyF; f++)
                {
                    int ci = chBase + f;
                    float std = _latentsStd[ci];
                    float invStd = MathF.Abs(std) > 1e-8f ? 1f / std : 1f;
                    result[dstBase + ci] = (outRaw[srcRow + f] - _latentsMean[ci]) * invStd;
                }
            }
        }

        // If outH < targetAudioLatentFrames, repeat the final latent frame cleanly (matching causal tail)
        if (copyT > 0 && copyT < targetAudioLatentFrames)
        {
            int lastOff = (copyT - 1) * PackedChannels;
            for (int t = copyT; t < targetAudioLatentFrames; t++)
                Array.Copy(result, lastOff, result, t * PackedChannels, PackedChannels);
        }

        _weightCacheBytes = scratch.WeightCacheBytes;
        PeakVramBytes = Math.Max(PeakVramBytes, scratch.PeakBytes);
        return result;
    }

    /// <summary>
    /// Converts mono/stereo interleaved PCM to exact stereo <c>[L0, R0, L1, R1, ...]</c> at <paramref name="targetSampleRate"/>
    /// with anti-aliased windowed-sinc low-pass filtering when downsampling, trimmed/zero-padded to <paramref name="targetFrames"/>.
    /// </summary>
    public static float[] PrepareStereoWaveform(
        ReadOnlySpan<float> interleavedPcm,
        int sampleRate,
        int channels,
        int targetSampleRate,
        int targetFrames)
    {
        var outStereo = new float[checked(targetFrames * 2)];
        if (interleavedPcm.IsEmpty || targetFrames <= 0)
            return outStereo;

        int srcFrames = interleavedPcm.Length / channels;
        if (srcFrames <= 0)
            return outStereo;

        if (sampleRate == targetSampleRate)
        {
            int copy = Math.Min(srcFrames, targetFrames);
            if (channels == 1)
            {
                for (int i = 0; i < copy; i++)
                {
                    float s = Math.Clamp(interleavedPcm[i], -1f, 1f);
                    outStereo[i * 2] = s;
                    outStereo[i * 2 + 1] = s;
                }
            }
            else
            {
                for (int i = 0; i < copy; i++)
                {
                    outStereo[i * 2] = Math.Clamp(interleavedPcm[i * channels], -1f, 1f);
                    outStereo[i * 2 + 1] = Math.Clamp(interleavedPcm[i * channels + 1], -1f, 1f);
                }
            }
            return outStereo;
        }

        // Anti-aliased resampling via Blackman-windowed sinc FIR when downsampling
        double ratio = (double)sampleRate / targetSampleRate;
        int halfTap = ratio > 1.0 ? Math.Clamp((int)Math.Ceiling(ratio * 8.0), 8, 48) : 0;
        double cutoff = ratio > 1.0 ? 0.90 / ratio : 0.0; // normalized to src Nyquist*2 (cycles/sample)

        // Pre-extract sanitized mono/stereo planar arrays once for cache-friendly inner loop
        var srcL = ArrayPool<float>.Shared.Rent(srcFrames);
        var srcR = ArrayPool<float>.Shared.Rent(srcFrames);
        try
        {
            if (channels == 1)
            {
                for (int i = 0; i < srcFrames; i++)
                {
                    float s = interleavedPcm[i];
                    if (!float.IsFinite(s)) s = 0f;
                    s = Math.Clamp(s, -1f, 1f);
                    srcL[i] = s;
                    srcR[i] = s;
                }
            }
            else
            {
                for (int i = 0; i < srcFrames; i++)
                {
                    float l = interleavedPcm[i * channels];
                    float r = interleavedPcm[i * channels + 1];
                    srcL[i] = float.IsFinite(l) ? Math.Clamp(l, -1f, 1f) : 0f;
                    srcR[i] = float.IsFinite(r) ? Math.Clamp(r, -1f, 1f) : 0f;
                }
            }

            if (halfTap > 0)
            {
                // Precompute normalized symmetric Blackman-windowed sinc kernel for downsampling
                int filtLen = halfTap * 2 + 1;
                var h = new float[filtLen];
                double sum = 0.0;
                for (int k = -halfTap; k <= halfTap; k++)
                {
                    double sinc = k == 0 ? 1.0 : Math.Sin(Math.PI * cutoff * k) / (Math.PI * cutoff * k);
                    double w = 0.42 - 0.5 * Math.Cos(2.0 * Math.PI * (k + halfTap) / (filtLen - 1))
                               + 0.08 * Math.Cos(4.0 * Math.PI * (k + halfTap) / (filtLen - 1));
                    double v = sinc * w;
                    h[k + halfTap] = (float)v;
                    sum += v;
                }
                float invSum = sum > 0.0 ? (float)(1.0 / sum) : 1f;
                for (int k = 0; k < filtLen; k++) h[k] *= invSum;

                var fL = ArrayPool<float>.Shared.Rent(srcFrames);
                var fR = ArrayPool<float>.Shared.Rent(srcFrames);
                try
                {
                    Parallel.For(0, srcFrames, i =>
                    {
                        float sl = 0f, sr = 0f;
                        int kStart = Math.Max(-halfTap, -i);
                        int kEnd = Math.Min(halfTap, srcFrames - 1 - i);
                        for (int k = kStart; k <= kEnd; k++)
                        {
                            float hk = h[k + halfTap];
                            sl += srcL[i + k] * hk;
                            sr += srcR[i + k] * hk;
                        }
                        fL[i] = sl;
                        fR[i] = sr;
                    });
                    ResampleLinearInto(fL, fR, srcFrames, ratio, outStereo, targetFrames);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(fL);
                    ArrayPool<float>.Shared.Return(fR);
                }
            }
            else
            {
                ResampleLinearInto(srcL, srcR, srcFrames, ratio, outStereo, targetFrames);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(srcL);
            ArrayPool<float>.Shared.Return(srcR);
        }
        return outStereo;
    }

    private static void ResampleLinearInto(float[] srcL, float[] srcR, int srcFrames, double ratio, float[] outStereo, int targetFrames)
    {
        for (int i = 0; i < targetFrames; i++)
        {
            double pos = i * ratio;
            int idx = (int)pos;
            if (idx >= srcFrames) break;
            float frac = (float)(pos - idx);
            int idx1 = idx + 1 < srcFrames ? idx + 1 : idx;
            outStereo[i * 2] = srcL[idx] + (srcL[idx1] - srcL[idx]) * frac;
            outStereo[i * 2 + 1] = srcR[idx] + (srcR[idx1] - srcR[idx]) * frac;
        }
    }

    /// <summary>
    /// Computes exact LTX-2 stereo log-mel spectrogram <c>[2, numFrames, MelBins]</c> matching
    /// <c>torchaudio.transforms.MelSpectrogram(n_fft=1024, win_length=1024, hop_length=160,
    /// f_min=0, f_max=sr/2, power=1.0, center=True, pad_mode="reflect", mel_scale="slaney", norm="slaney")</c>
    /// followed by <c>ln(max(mel, 1e-5))</c>.
    /// </summary>
    public float[] ComputeStereoLogMelSpectrogram(ReadOnlySpan<float> stereoInterleaved, int numSamples, int numFrames)
    {
        int nFft = _nFft;
        int half = nFft / 2;
        int bins = half + 1;
        int paddedLen = numSamples + nFft;
        var outMel = new float[checked(2 * numFrames * _melBins)];

        var padded = new float[2][];
        padded[0] = new float[paddedLen];
        padded[1] = new float[paddedLen];

        // Fill center + reflect pad on left and right matching PyTorch F.pad(mode="reflect")
        for (int ch = 0; ch < 2; ch++)
        {
            float[] dst = padded[ch];
            for (int i = 0; i < numSamples; i++)
                dst[half + i] = stereoInterleaved[i * 2 + ch];

            int maxRef = Math.Max(0, numSamples - 1);
            for (int i = 0; i < half; i++)
            {
                int li = Math.Min(maxRef, half - i);
                int ri = maxRef > 0 ? Math.Max(0, numSamples - 2 - (i % Math.Max(1, maxRef))) : 0;
                dst[i] = numSamples > 1 ? dst[half + li] : dst[half];
                dst[half + numSamples + i] = numSamples > 1 ? dst[half + ri] : dst[half];
            }
        }

        float[] hann = _hannWindow;
        float[][] fb = _melFilterbank;
        float[] cosT = _fftCos;
        float[] sinT = _fftSin;
        int melBins = _melBins;
        int hop = _melHopLength;

        Parallel.For(0, 2 * numFrames, job =>
        {
            int ch = job / numFrames;
            int frame = job % numFrames;
            float[] src = padded[ch];
            int start = frame * hop;
            var re = new float[nFft];
            var im = new float[nFft];
            for (int n = 0; n < nFft; n++)
            {
                int idx = start + n;
                re[n] = (uint)idx < (uint)paddedLen ? src[idx] * hann[n] : 0f;
            }
            FftInPlace(re, im, cosT, sinT);

            var mag = new float[bins];
            for (int k = 0; k < bins; k++)
                mag[k] = MathF.Sqrt(re[k] * re[k] + im[k] * im[k]);

            int dstBase = (ch * numFrames + frame) * melBins;
            for (int m = 0; m < melBins; m++)
            {
                float[] row = fb[m];
                float acc = 0f;
                for (int k = 0; k < bins; k++)
                    acc += row[k] * mag[k];
                outMel[dstBase + m] = MathF.Log(MathF.Max(acc, MelLogClampMin));
            }
        });

        return outMel;
    }

    private static float[] BuildPeriodicHannWindow(int nFft)
    {
        var w = new float[nFft];
        double scale = 2.0 * Math.PI / nFft; // periodic=True (matches torch.hann_window default)
        for (int i = 0; i < nFft; i++)
            w[i] = (float)(0.5 - 0.5 * Math.Cos(scale * i));
        return w;
    }

    private static float[][] BuildSlaneyMelFilterbank(int sampleRate, int nFft, int nMels, double fMin, double fMax)
    {
        int nFreqs = nFft / 2 + 1;
        static double HzToMelSlaney(double freq)
        {
            const double fSp = 200.0 / 3.0;
            double mels = freq / fSp;
            const double minLogHz = 1000.0;
            const double minLogMel = minLogHz / fSp;
            double logStep = Math.Log(6.4) / 27.0;
            if (freq >= minLogHz)
                mels = minLogMel + Math.Log(freq / minLogHz) / logStep;
            return mels;
        }
        static double MelToHzSlaney(double mels)
        {
            const double fSp = 200.0 / 3.0;
            double freq = fSp * mels;
            const double minLogHz = 1000.0;
            const double minLogMel = minLogHz / fSp;
            double logStep = Math.Log(6.4) / 27.0;
            if (mels >= minLogMel)
                freq = minLogHz * Math.Exp(logStep * (mels - minLogMel));
            return freq;
        }

        double mMin = HzToMelSlaney(fMin);
        double mMax = HzToMelSlaney(fMax);
        var mPts = new double[nMels + 2];
        var fPts = new double[nMels + 2];
        for (int i = 0; i < nMels + 2; i++)
        {
            mPts[i] = mMin + (mMax - mMin) * i / (nMels + 1);
            fPts[i] = MelToHzSlaney(mPts[i]);
        }

        var freqs = new double[nFreqs];
        for (int k = 0; k < nFreqs; k++)
            freqs[k] = (double)k * (sampleRate * 0.5) / (nFreqs - 1);

        var fb = new float[nMels][];
        for (int m = 0; m < nMels; m++)
        {
            var row = new float[nFreqs];
            double fLeft = fPts[m];
            double fCenter = fPts[m + 1];
            double fRight = fPts[m + 2];
            double upDen = fCenter - fLeft;
            double dnDen = fRight - fCenter;
            double enorm = 2.0 / Math.Max(1e-12, fRight - fLeft); // norm="slaney"
            for (int k = 0; k < nFreqs; k++)
            {
                double up = upDen > 0.0 ? (freqs[k] - fLeft) / upDen : 0.0;
                double dn = dnDen > 0.0 ? (fRight - freqs[k]) / dnDen : 0.0;
                double v = Math.Max(0.0, Math.Min(up, dn)) * enorm;
                row[k] = (float)v;
            }
            fb[m] = row;
        }
        return fb;
    }

    private static (float[] Cos, float[] Sin) BuildFftTwiddles(int n)
    {
        var cos = new float[n / 2];
        var sin = new float[n / 2];
        double scale = -2.0 * Math.PI / n;
        for (int i = 0; i < n / 2; i++)
        {
            cos[i] = (float)Math.Cos(scale * i);
            sin[i] = (float)Math.Sin(scale * i);
        }
        return (cos, sin);
    }

    private static void FftInPlace(float[] re, float[] im, float[] cosT, float[] sinT)
    {
        int n = re.Length;
        // Bit-reversal permutation
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }
        // Cooley-Tukey butterflies
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            int step = n / len;
            for (int i = 0; i < n; i += len)
            {
                for (int j = 0; j < half; j++)
                {
                    int tw = j * step;
                    float wr = cosT[tw];
                    float wi = sinT[tw];
                    int i0 = i + j;
                    int i1 = i0 + half;
                    float tr = wr * re[i1] - wi * im[i1];
                    float ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                }
            }
        }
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
            GlacierDiagnostics.LogWarning($"[Ltx2AudioVaeEncoder] Metal init skipped ({ex.Message}); using CPU.", ex);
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

    private bool CanUseGpu()
    {
        if (_gpu == null) return false;
        try
        {
            return _gpu.QueryVramHeadroom().SafeAvailableBytes >= MinGpuVramHeadroomBytes;
        }
        catch
        {
            return false;
        }
    }

    private sealed class EncodeScratch : IDisposable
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

        private IntPtr _dCol, _dY, _stream;
        private nuint _dColCap, _dYCap;
        private bool _ownsStream;
        private MetalBufferSlice _sCol, _sY;
        private nuint _sColCap, _sYCap;
        private float[]? _hostCol, _hostY;

        public EncodeScratch(
            MediaGpuRuntime? gpu, MetalContext? metalCtx, MetalInferenceKernels? metalInf,
            Dictionary<object, GpuWeightEntry> gpuCache, Dictionary<object, MetalWeightEntry> metalCache,
            List<IntPtr> gpuWeightAllocs, List<IntPtr> metalWeightAllocs,
            bool useGpu, bool useMetal, ulong initialWeightCacheBytes)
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

        private GpuWeightEntry GetOrUploadGpuWeight(object key, float[] wF32, float[] bias, int rows, int cols)
        {
            if (_gpuCache.TryGetValue(key, out GpuWeightEntry existing)) return existing;
            MediaGpuRuntime gpu = _gpu!;
            bool useQ8 = gpu.SupportsGpuMatMul(GgufType.Q8_0) && gpu.IsMmaQ8Available && (cols % Ltx2WeightQuantizer.BlockSize) == 0;
            IntPtr dW;
            GgufType wType;
            nuint wBytes;
            if (useQ8)
            {
                wBytes = (nuint)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0);
                byte[] q8 = new byte[(int)wBytes];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(wF32, q8, rows, cols);
                dW = gpu.AllocateDevice(wBytes);
                fixed (byte* pw = q8) gpu.CopyToDevice(dW, (IntPtr)pw, wBytes);
                wType = GgufType.Q8_0;
            }
            else
            {
                wBytes = (nuint)((long)rows * cols * sizeof(float));
                dW = gpu.AllocateDevice(wBytes);
                fixed (float* pw = wF32) gpu.CopyToDevice(dW, (IntPtr)pw, wBytes);
                wType = GgufType.F32;
            }
            _gpuWeightAllocs.Add(dW);
            WeightCacheBytes += wBytes;

            nuint bBytes = (nuint)((long)bias.Length * sizeof(float));
            IntPtr dB = gpu.AllocateDevice(bBytes);
            fixed (float* pb = bias) gpu.CopyToDevice(dB, (IntPtr)pb, bBytes);
            _gpuWeightAllocs.Add(dB);
            WeightCacheBytes += bBytes;

            UpdatePeak();
            var entry = new GpuWeightEntry(dW, dB, wType, rows, cols);
            _gpuCache[key] = entry;
            return entry;
        }

        private MetalWeightEntry GetOrUploadMetalWeight(object key, float[] wF32, float[] bias, int rows, int cols)
        {
            if (_metalCache.TryGetValue(key, out MetalWeightEntry existing)) return existing;
            MetalContext ctx = _metalCtx!;
            bool useQ8 = (cols % Ltx2WeightQuantizer.BlockSize) == 0;
            MetalBufferSlice sW;
            GgufType wType;
            nuint wBytes;
            if (useQ8)
            {
                wBytes = (nuint)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0);
                byte[] q8 = new byte[(int)wBytes];
                Ltx2WeightQuantizer.QuantizeFloatToQ8_0(wF32, q8, rows, cols);
                sW = ctx.AllocateSlice(wBytes);
                q8.AsSpan().CopyTo(new Span<byte>((void*)sW.ContentsPtr, q8.Length));
                wType = GgufType.Q8_0;
            }
            else
            {
                wBytes = (nuint)((long)rows * cols * sizeof(float));
                sW = ctx.AllocateSlice(wBytes);
                wF32.AsSpan().CopyTo(new Span<float>((void*)sW.ContentsPtr, wF32.Length));
                wType = GgufType.F32;
            }
            _metalWeightAllocs.Add(sW.ContentsPtr);
            WeightCacheBytes += wBytes;

            nuint bBytes = (nuint)((long)bias.Length * sizeof(float));
            MetalBufferSlice sB = ctx.AllocateSlice(bBytes);
            bias.AsSpan().CopyTo(new Span<float>((void*)sB.ContentsPtr, bias.Length));
            _metalWeightAllocs.Add(sB.ContentsPtr);
            WeightCacheBytes += bBytes;

            UpdatePeak();
            var entry = new MetalWeightEntry(sW, sB, wType, rows, cols);
            _metalCache[key] = entry;
            return entry;
        }

        public void RunGemm(object key, float[] wF32, float[] bias, float[] hostCol, float[] hostY, int batch, int rows, int cols)
        {
            if (UseGpu)
            {
                MediaGpuRuntime gpu = _gpu!;
                var entry = GetOrUploadGpuWeight(key, wF32, bias, rows, cols);
                const int MaxBatchChunk = 32768;
                int chunkBatch = Math.Min(batch, MaxBatchChunk);
                nuint xChunkBytes = checked((nuint)((long)chunkBatch * cols * sizeof(float)));
                nuint yChunkBytes = checked((nuint)((long)chunkBatch * rows * sizeof(float)));
                if (_dColCap < xChunkBytes) { if (_dCol != IntPtr.Zero) gpu.FreeDevice(_dCol); _dCol = gpu.AllocateDevice(xChunkBytes); _dColCap = xChunkBytes; }
                if (_dYCap < yChunkBytes) { if (_dY != IntPtr.Zero) gpu.FreeDevice(_dY); _dY = gpu.AllocateDevice(yChunkBytes); _dYCap = yChunkBytes; }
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
                            gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(_dCol, (IntPtr)pCurX, curXBytes, _stream), "HtoD(aud_enc col)");
                            gpu.LaunchMatMulBatch(entry.Type, entry.DW, entry.DB, _dCol, _dY, cols, rows, cur, stream: _stream, allowMmaQ8: entry.Type == GgufType.Q8_0, allowWmma: false);
                            gpu.Driver.Check(gpu.Driver.MemcpyDtoHAsync((IntPtr)pCurY, _dY, curYBytes, _stream), "DtoH(aud_enc y)");
                            gpu.Driver.Check(gpu.Driver.StreamSynchronize(_stream), "Sync(aud_enc gemm)");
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
                var entry = GetOrUploadMetalWeight(key, wF32, bias, rows, cols);
                nuint xBytes = checked((nuint)((long)batch * cols * sizeof(float)));
                nuint yBytes = checked((nuint)((long)batch * rows * sizeof(float)));
                if (_sColCap < xBytes) { if (!_sCol.IsEmpty) ctx.FreeDevice(_sCol.ContentsPtr); _sCol = ctx.AllocateSlice(xBytes); _sColCap = xBytes; }
                if (_sYCap < yBytes) { if (!_sY.IsEmpty) ctx.FreeDevice(_sY.ContentsPtr); _sY = ctx.AllocateSlice(yBytes); _sYCap = yBytes; }
                UpdatePeak();
                hostCol.AsSpan(0, batch * cols).CopyTo(new Span<float>((void*)_sCol.ContentsPtr, batch * cols));
                ctx.BeginBatch();
                try
                {
                    inf.LinearGemm(entry.Type, entry.SW, _sCol, entry.SB, _sY,
                        (uint)batch, (uint)rows, (uint)cols, hasBias: true, accumulate: false, scale: 1.0f, useFp16TensorCore: true);
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); throw; }
                new ReadOnlySpan<float>((void*)_sY.ContentsPtr, batch * rows).CopyTo(hostY.AsSpan(0, batch * rows));
            }
        }

        public void Dispose()
        {
            if (_gpu != null)
            {
                if (_ownsStream && _stream != IntPtr.Zero) _gpu.Driver.StreamDestroy(_stream);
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

    private static (float[] Out, int OutC) ApplyRes2dCh(float[] x, int c, int h, int w, ResBlock2d blk, EncodeScratch scratch)
    {
        var tmp = (float[])x.Clone();
        PixelNormInPlace(tmp, c, h, w, PixelNormEps);
        SiluInPlace(tmp);
        var (y, c1, _, _) = CausalConv2d(tmp, c, h, w, blk.Conv1, scratch);
        PixelNormInPlace(y, c1, h, w, PixelNormEps);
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

    /// <summary>
    /// Exact <c>LTX2AudioCausalConv2d</c> with <c>causality_axis="height"</c>:
    /// padding <c>(left, right, top, bottom) = ((kW-1)/2, (kW-1)/2, kH-1, 0)</c>.
    /// </summary>
    private static (float[] Out, int OutC, int OutH, int OutW) CausalConv2d(float[] x, int inC, int h, int w, Conv2dLayer conv, EncodeScratch scratch)
    {
        int outC = conv.OutC, kH = conv.KH, kW = conv.KW;
        int padTop = kH - 1;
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

    /// <summary>
    /// Exact <c>LTX2AudioDownsample</c> with <c>causality_axis="height"</c>:
    /// pad <c>(left=0, right=1, top=2, bottom=0)</c> then <c>Conv2d(k=3, stride=2, padding=0)</c>.
    /// </summary>
    private static (float[] Out, int OutH, int OutW) Downsample2xCausalHeight(float[] x, int inC, int h, int w, Conv2dLayer conv, EncodeScratch scratch)
    {
        int outC = conv.OutC, kH = conv.KH, kW = conv.KW;
        int outH = Math.Max(1, (h + 2 - kH) / 2 + 1);
        int outW = Math.Max(1, (w + 1 - kW) / 2 + 1);
        int hw = h * w;
        int outHw = outH * outW;
        var y = new float[checked(outC * outHw)];

        if (scratch.UseGpu || scratch.UseMetal)
        {
            int kCols = inC * kH * kW;
            int chunkH = Math.Clamp((int)(MaxIm2ColFloats / Math.Max(1L, (long)outW * kCols)), 1, Math.Max(1, outH));
            int maxN = chunkH * outW;
            float[] col = scratch.RentCol(checked(maxN * kCols));
            float[] yNT = scratch.RentY(checked(maxN * outC));

            for (int y0 = 0; y0 < outH; y0 += chunkH)
            {
                int hc = Math.Min(chunkH, outH - y0);
                int n = hc * outW;
                Parallel.For(0, hc, ly =>
                {
                    int oy = y0 + ly;
                    int iyBase = oy * 2 - 2; // top pad = 2
                    for (int ox = 0; ox < outW; ox++)
                    {
                        int ixBase = ox * 2; // left pad = 0, right pad = 1
                        int rowBase = (ly * outW + ox) * kCols;
                        int idx = 0;
                        for (int ic = 0; ic < inC; ic++)
                        {
                            int xBase = ic * hw;
                            for (int ky = 0; ky < kH; ky++)
                            {
                                int iy = iyBase + ky;
                                if ((uint)iy >= (uint)h)
                                {
                                    for (int kx = 0; kx < kW; kx++) col[rowBase + idx++] = 0f;
                                    continue;
                                }
                                int xRow = xBase + iy * w;
                                for (int kx = 0; kx < kW; kx++)
                                {
                                    int ix = ixBase + kx;
                                    col[rowBase + idx++] = (uint)ix < (uint)w ? x[xRow + ix] : 0f;
                                }
                            }
                        }
                    }
                });

                scratch.RunGemm(conv, conv.W, conv.B, col, yNT, n, outC, kCols);

                int outOff = y0 * outW;
                Parallel.For(0, outC, oc =>
                {
                    int dstOff = oc * outHw + outOff;
                    for (int pos = 0; pos < n; pos++)
                        y[dstOff + pos] = yNT[pos * outC + oc];
                });
            }
            return (y, outH, outW);
        }

        float[] weight = conv.W, bias = conv.B;
        Parallel.For(0, outC, oc =>
        {
            float bv = bias[oc];
            int ocOff = oc * outHw;
            for (int oy = 0; oy < outH; oy++)
            {
                int iyBase = oy * 2 - 2;
                for (int ox = 0; ox < outW; ox++)
                {
                    int ixBase = ox * 2;
                    float sum = bv;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        int wBase = (oc * inC + ic) * kH * kW;
                        int xBase = ic * hw;
                        for (int ky = 0; ky < kH; ky++)
                        {
                            int iy = iyBase + ky;
                            if ((uint)iy >= (uint)h) continue;
                            int xRow = xBase + iy * w;
                            int wRow = wBase + ky * kW;
                            for (int kx = 0; kx < kW; kx++)
                            {
                                int ix = ixBase + kx;
                                if ((uint)ix < (uint)w)
                                    sum += x[xRow + ix] * weight[wRow + kx];
                            }
                        }
                    }
                    y[ocOff + oy * outW + ox] = sum;
                }
            }
        });
        return (y, outH, outW);
    }

    private static void AddInPlace(float[] dst, float[] src)
    {
        int n = dst.Length;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int step = Vector<float>.Count;
            for (; i <= n - step; i += step)
                (new Vector<float>(dst, i) + new Vector<float>(src, i)).CopyTo(dst, i);
        }
        for (; i < n; i++) dst[i] += src[i];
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
        if (n >= 65536) { Parallel.For(0, n, i => x[i] /= 1f + MathF.Exp(-x[i])); return; }
        for (int i = 0; i < n; i++) x[i] /= 1f + MathF.Exp(-x[i]);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_gpu != null)
        {
            foreach (IntPtr ptr in _gpuWeightAllocs) _gpu.FreeDevice(ptr);
            _gpuWeightAllocs.Clear();
            _gpuWeightCache.Clear();
            _gpu.Dispose();
            _gpu = null;
        }
        if (_metalCtx != null)
        {
            foreach (IntPtr ptr in _metalWeightAllocs) _metalCtx.FreeDevice(ptr);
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
