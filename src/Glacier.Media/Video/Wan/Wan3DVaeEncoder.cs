namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Inference.Quant;

/// <summary>
/// Production Pure C# 3D Spatio-Temporal Causal Variational Autoencoder (VAE) Encoder for Wan 2.1 Video.
/// Loads the 86 official <c>encoder.*</c> + <c>conv1.*</c> tensors from <c>wan_2.1_vae.safetensors</c>
/// (BF16 / F16 / F32) and compresses RGB24 image or video frame sequences (<c>T = 1 + 4k</c>) into
/// normalized 16-channel Wan 2.1 DiT latents <c>[T_lat, 16, H/8, W/8]</c> (frame-major layout matching
/// <see cref="Wan3DVaeDecoder"/> and <see cref="WanDiT"/>) using causal feature caching, AVX-512/AVX2 SIMD,
/// <see cref="Glacier.Inference.Quant.QuantKernels.SgemmNT"/>, and pooled scratch buffers.
/// </summary>
public unsafe sealed partial class Wan3DVaeEncoder : IDisposable
{
    public const int LatentChannels = 16;
    public const int SpatialScaleFactor = 8;
    public const int TemporalScaleFactor = 4;

    private readonly SafetensorsFile _weights;
    private readonly bool _ownsWeights;
    private readonly Dictionary<string, float[]> _tensorCache = new(StringComparer.Ordinal);
    private bool _disposed;

    public Wan3DVaeEncoder(SafetensorsFile weights, bool ownsWeights = true)
        : this(weights, ownsWeights, MediaDevicePreference.Auto)
    {
    }

    public Wan3DVaeEncoder(SafetensorsFile weights, bool ownsWeights, MediaDevicePreference devicePreference)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _weights = weights;
        _ownsWeights = ownsWeights;
        InitializeGpuRuntime(devicePreference);
    }

    public static Wan3DVaeEncoder Open(string safetensorsPath)
        => Open(safetensorsPath, MediaDevicePreference.Auto);

    public static Wan3DVaeEncoder Open(string safetensorsPath, MediaDevicePreference devicePreference)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        var sf = SafetensorsFile.Open(safetensorsPath);
        try
        {
            return new Wan3DVaeEncoder(sf, ownsWeights: true, devicePreference);
        }
        catch
        {
            sf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Computes the exact 4D Wan 2.1 latent shape <c>(Channels=16, TemporalFrames=1+ceil((T-1)/4), H/8, W/8)</c>.
    /// </summary>
    public static (int Channels, int TemporalFrames, int LatentH, int LatentW) ComputeLatentShape(
        int numFrames, int height, int width)
    {
        if (numFrames < 1)
            throw new ArgumentOutOfRangeException(nameof(numFrames), "At least 1 video frame is required.");
        if (height <= 0 || height % SpatialScaleFactor != 0)
            throw new ArgumentException($"Height ({height}) must be positive and divisible by {SpatialScaleFactor}.", nameof(height));
        if (width <= 0 || width % SpatialScaleFactor != 0)
            throw new ArgumentException($"Width ({width}) must be positive and divisible by {SpatialScaleFactor}.", nameof(width));

        int temporalLatentFrames = numFrames == 1 ? 1 : 1 + ((numFrames - 1) + 3) / TemporalScaleFactor;
        return (LatentChannels, temporalLatentFrames, height / SpatialScaleFactor, width / SpatialScaleFactor);
    }

    /// <summary>
    /// Encodes a single 24-bit RGB image into normalized 16-channel Wan 2.1 spatial latents <c>[16, H/8, W/8]</c>.
    /// Ideal for true neural Image-to-Video (I2V) and First-Last-Frame (FLF2V) conditioning.
    /// </summary>
    public float[] EncodeImage(ReadOnlySpan<byte> rgbPixels, int width, int height)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int expectedBytes = checked(width * height * 3);
        if (rgbPixels.Length < expectedBytes)
            throw new ArgumentException($"RGB buffer length ({rgbPixels.Length}) < {expectedBytes}.", nameof(rgbPixels));

        var (_, _, latentH, latentW) = ComputeLatentShape(1, height, width);
        int planarLen = 3 * height * width;
        PooledFrame frame0 = new(planarLen);
        try
        {
            const float scale = 2.0f / 255.0f;
            MediaKernels.RgbToPlanarFloatChw(
                rgbPixels.Slice(0, expectedBytes), width, height, channels: 3,
                frame0.Data.AsSpan(0, planarLen),
                scaleR: scale, scaleG: scale, scaleB: scale,
                biasR: -1.0f, biasG: -1.0f, biasB: -1.0f);

            var cache = new EncoderCausalCache();
            var output = new float[LatentChannels * latentH * latentW];
            try
            {
                EncodeChunkInto([frame0], height, width, cache, firstChunk: true, output.AsSpan(), latentH, latentW);
            }
            finally
            {
                cache.Clear();
            }
            return output;
        }
        finally
        {
            frame0.Release();
        }
    }

    /// <summary>
    /// Encodes a sequence of 24-bit RGB video frames using Wan 2.1 causal temporal chunking
    /// (<c>1</c> initial frame followed by <c>4</c>-frame causal chunks) into normalized
    /// <c>[T_lat, 16, H/8, W/8]</c> latents ready for <see cref="WanDiT"/> or <see cref="Wan3DVaeDecoder"/>.
    /// </summary>
    public float[] EncodeVideo(IReadOnlyList<byte[]> rgbFrames, int width, int height)
        => EncodeVideo(rgbFrames, width, height, out _, out _, out _);

    /// <summary>
    /// Encodes a sequence of 24-bit RGB video frames into normalized <c>[T_lat, 16, H/8, W/8]</c> latents
    /// and reports the resulting temporal and spatial latent dimensions.
    /// </summary>
    public float[] EncodeVideo(
        IReadOnlyList<byte[]> rgbFrames,
        int width,
        int height,
        out int temporalLatentFrames,
        out int latentH,
        out int latentW)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(rgbFrames);

        var (_, tLat, lH, lW) = ComputeLatentShape(rgbFrames.Count, height, width);
        temporalLatentFrames = tLat;
        latentH = lH;
        latentW = lW;

        int expectedBytes = checked(width * height * 3);
        int planarLen = 3 * height * width;
        int latentFrameFloats = LatentChannels * latentH * latentW;
        float[] output = new float[checked(temporalLatentFrames * latentFrameFloats)];
        const float scale = 2.0f / 255.0f;

        var cache = new EncoderCausalCache();
        try
        {
            for (int chunkIdx = 0; chunkIdx < temporalLatentFrames; chunkIdx++)
            {
                bool firstChunk = (chunkIdx == 0);
                int chunkCount = firstChunk ? 1 : TemporalScaleFactor;
                var chunkInputs = new List<PooledFrame>(chunkCount);

                try
                {
                    for (int k = 0; k < chunkCount; k++)
                    {
                        int srcIdx = firstChunk ? 0 : Math.Min(1 + (chunkIdx - 1) * TemporalScaleFactor + k, rgbFrames.Count - 1);
                        byte[] srcRgb = rgbFrames[srcIdx];
                        if (srcRgb.Length < expectedBytes)
                            throw new ArgumentException($"Frame {srcIdx} buffer length ({srcRgb.Length}) < {expectedBytes}.", nameof(rgbFrames));

                        var pf = new PooledFrame(planarLen);
                        MediaKernels.RgbToPlanarFloatChw(
                            srcRgb.AsSpan(0, expectedBytes), width, height, channels: 3,
                            pf.Data.AsSpan(0, planarLen),
                            scaleR: scale, scaleG: scale, scaleB: scale,
                            biasR: -1.0f, biasG: -1.0f, biasB: -1.0f);
                        chunkInputs.Add(pf);
                    }

                    Span<float> dstSlice = output.AsSpan(chunkIdx * latentFrameFloats, latentFrameFloats);
                    EncodeChunkInto(chunkInputs, height, width, cache, firstChunk, dstSlice, latentH, latentW);
                }
                finally
                {
                    ReleaseFrames(chunkInputs);
                }
            }
        }
        finally
        {
            cache.Clear();
        }

        return output;
    }

    /// <summary>
    /// Encodes a sequence of planar FP32 frames <c>[3, H, W]</c> already scaled to <c>[-1, +1]</c>
    /// into normalized Wan 2.1 latents <c>[T_lat, 16, H/8, W/8]</c>.
    /// </summary>
    public float[] EncodePlanarVideo(
        IReadOnlyList<float[]> planarFrames,
        int width,
        int height,
        out int temporalLatentFrames,
        out int latentH,
        out int latentW)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(planarFrames);

        var (_, tLat, lH, lW) = ComputeLatentShape(planarFrames.Count, height, width);
        temporalLatentFrames = tLat;
        latentH = lH;
        latentW = lW;

        if (_gpu != null)
        {
            return EncodePlanarVideoGpu(planarFrames, width, height, temporalLatentFrames, latentH, latentW);
        }
        if (IsMetalAccelerated)
        {
            return EncodePlanarVideoMetal(planarFrames, width, height, temporalLatentFrames, latentH, latentW);
        }

        int planarLen = checked(3 * height * width);
        int latentFrameFloats = LatentChannels * latentH * latentW;
        float[] output = new float[checked(temporalLatentFrames * latentFrameFloats)];

        var cache = new EncoderCausalCache();
        try
        {
            for (int chunkIdx = 0; chunkIdx < temporalLatentFrames; chunkIdx++)
            {
                bool firstChunk = (chunkIdx == 0);
                int chunkCount = firstChunk ? 1 : TemporalScaleFactor;
                var chunkInputs = new List<PooledFrame>(chunkCount);

                try
                {
                    for (int k = 0; k < chunkCount; k++)
                    {
                        int srcIdx = firstChunk ? 0 : Math.Min(1 + (chunkIdx - 1) * TemporalScaleFactor + k, planarFrames.Count - 1);
                        float[] src = planarFrames[srcIdx];
                        if (src.Length < planarLen)
                            throw new ArgumentException($"Planar frame {srcIdx} length ({src.Length}) < {planarLen}.", nameof(planarFrames));

                        var pf = new PooledFrame(planarLen);
                        Array.Copy(src, 0, pf.Data, 0, planarLen);
                        chunkInputs.Add(pf);
                    }

                    Span<float> dstSlice = output.AsSpan(chunkIdx * latentFrameFloats, latentFrameFloats);
                    EncodeChunkInto(chunkInputs, height, width, cache, firstChunk, dstSlice, latentH, latentW);
                }
                finally
                {
                    ReleaseFrames(chunkInputs);
                }
            }
        }
        finally
        {
            cache.Clear();
        }

        return output;
    }

    private void EncodeChunkInto(
        List<PooledFrame> inputFrames,
        int height,
        int width,
        EncoderCausalCache cache,
        bool firstChunk,
        Span<float> normalizedLatentOut,
        int latentH,
        int latentW)
    {
        int curH = height;
        int curW = width;

        // 0. Initial 3D Causal Conv: encoder.conv1 (3 -> 96, 3x3x3)
        List<PooledFrame> frames = RunCausalConv3D(inputFrames, 3, 96, curH, curW, "encoder.conv1", cache);
        try
        {
            // Stage 0: 96 ch @ H x W
            frames = Replace(frames, RunResNetBlock(frames, 96, 96, curH, curW, "encoder.downsamples.0", cache));
            frames = Replace(frames, RunResNetBlock(frames, 96, 96, curH, curW, "encoder.downsamples.1", cache));
            // Resample2D: spatial 2x downsample (H/2 x W/2)
            frames = Replace(frames, RunDownsample2D(frames, 96, ref curH, ref curW, "encoder.downsamples.2"));

            // Stage 1: 96 -> 192 ch @ H/2 x W/2
            frames = Replace(frames, RunResNetBlockWithShortcut(frames, 96, 192, curH, curW, "encoder.downsamples.3", cache));
            frames = Replace(frames, RunResNetBlock(frames, 192, 192, curH, curW, "encoder.downsamples.4", cache));
            // Resample3D: spatial 2x (H/4 x W/4) + causal temporal stride-2 (4 -> 2 on chunk >= 1)
            frames = Replace(frames, RunDownsample3D(frames, 192, ref curH, ref curW, "encoder.downsamples.5", cache, firstChunk));

            // Stage 2: 192 -> 384 ch @ H/4 x W/4
            frames = Replace(frames, RunResNetBlockWithShortcut(frames, 192, 384, curH, curW, "encoder.downsamples.6", cache));
            frames = Replace(frames, RunResNetBlock(frames, 384, 384, curH, curW, "encoder.downsamples.7", cache));
            // Resample3D: spatial 2x (H/8 x W/8) + causal temporal stride-2 (2 -> 1 on chunk >= 1)
            frames = Replace(frames, RunDownsample3D(frames, 384, ref curH, ref curW, "encoder.downsamples.8", cache, firstChunk));

            // Stage 3: 384 ch @ H/8 x W/8 (1 frame per chunk)
            frames = Replace(frames, RunResNetBlock(frames, 384, 384, curH, curW, "encoder.downsamples.9", cache));
            frames = Replace(frames, RunResNetBlock(frames, 384, 384, curH, curW, "encoder.downsamples.10", cache));

            // Middle block: ResBlock -> Spatial Self-Attention -> ResBlock
            frames = Replace(frames, RunResNetBlock(frames, 384, 384, curH, curW, "encoder.middle.0", cache));
            frames = Replace(frames, RunSpatialAttention(frames, 384, curH, curW, "encoder.middle.1"));
            frames = Replace(frames, RunResNetBlock(frames, 384, 384, curH, curW, "encoder.middle.2", cache));

            // Head: encoder.head.0 (RMSNorm + SiLU) -> encoder.head.2 (CausalConv3D 384 -> 32)
            float[] headGamma = GetW("encoder.head.0.gamma");
            int spatial = curH * curW;
            var normedFrames = new List<PooledFrame>(frames.Count);
            try
            {
                for (int i = 0; i < frames.Count; i++)
                {
                    var normed = new PooledFrame(384 * spatial);
                    fixed (float* pSrc = frames[i].Data, pDst = normed.Data, pGamma = headGamma)
                    {
                        Wan3DVaeDecoder.WanRMSNorm(pSrc, pDst, pGamma, 384, spatial, applySilu: true);
                    }
                    normedFrames.Add(normed);
                }

                frames = Replace(frames, RunCausalConv3D(normedFrames, 384, 32, curH, curW, "encoder.head.2", cache));
            }
            finally
            {
                ReleaseFrames(normedFrames);
            }

            // Pre-quant 1x1x1 conv1 (32 -> 32): lower 16 channels = mu, upper 16 = logvar
            float[] conv1W = GetW("conv1.weight");
            float[] conv1B = GetW("conv1.bias");
            int outSpatial = latentH * latentW;

            var moments = new PooledFrame(32 * outSpatial);
            try
            {
                fixed (float* pSrc = frames[0].Data, pDst = moments.Data, pW = conv1W, pB = conv1B)
                {
                    Wan3DVaeDecoder.Conv2D_1x1(pSrc, pDst, pW, pB, 32, 32, outSpatial);
                }

                // Extract mu[0..15] and normalize into Wan 2.1 DiT latent space:
                // z[c] = (mu[c] - LatentsMean[c]) / LatentsStd[c]
                float[] muData = moments.Data;
                for (int c = 0; c < LatentChannels; c++)
                {
                    float mean = Wan3DVaeDecoder.LatentsMean[c];
                    float invStd = 1.0f / Wan3DVaeDecoder.LatentsStd[c];
                    int chOff = c * outSpatial;
                    for (int s = 0; s < outSpatial; s++)
                    {
                        normalizedLatentOut[chOff + s] = (muData[chOff + s] - mean) * invStd;
                    }
                }
            }
            finally
            {
                moments.Release();
            }
        }
        finally
        {
            ReleaseFrames(frames);
        }
    }

    private static List<PooledFrame> Replace(List<PooledFrame> previous, List<PooledFrame> next)
    {
        ReleaseFrames(previous);
        return next;
    }

    private static void ReleaseFrames(List<PooledFrame> frames)
    {
        for (int i = 0; i < frames.Count; i++)
        {
            frames[i].Release();
        }
    }

    private List<PooledFrame> RunCausalConv3D(
        List<PooledFrame> inputFrames,
        int inC,
        int outC,
        int H,
        int W,
        string prefix,
        EncoderCausalCache cache)
    {
        var (cachedT0, cachedT1) = cache.GetPastFrames(prefix);

        float[] weight = GetW($"{prefix}.weight");
        float[]? bias = TryGetW($"{prefix}.bias");
        int count = inputFrames.Count;
        int outLen = outC * H * W;
        var output = new List<PooledFrame>(count);

        try
        {
            for (int k = 0; k < count; k++)
            {
                float[]? t0 = k == 0 ? cachedT0?.Data : (k == 1 ? cachedT1?.Data : inputFrames[k - 2].Data);
                float[]? t1 = k == 0 ? cachedT1?.Data : inputFrames[k - 1].Data;
                float[] t2 = inputFrames[k].Data;

                var dst = new PooledFrame(outLen);
                fixed (float* pT0 = t0, pT1 = t1, pT2 = t2, pW = weight, pB = bias, pDst = dst.Data)
                {
                    Wan3DVaeDecoder.Conv3D_Causal(pT0, pT1, pT2, pDst, pW, pB, inC, outC, H, W);
                }
                output.Add(dst);
            }

            if (count == 1)
            {
                cache.Update(prefix, cachedT1, inputFrames[0]);
            }
            else
            {
                cache.Update(prefix, inputFrames[^2], inputFrames[^1]);
            }

            return output;
        }
        catch
        {
            ReleaseFrames(output);
            throw;
        }
    }

    private List<PooledFrame> RunResNetBlock(
        List<PooledFrame> inputFrames,
        int inC,
        int outC,
        int H,
        int W,
        string prefix,
        EncoderCausalCache cache)
    {
        int spatial = H * W;
        float[] norm1Gamma = GetW($"{prefix}.residual.0.gamma");
        float[] norm2Gamma = GetW($"{prefix}.residual.3.gamma");

        var norm1Frames = new List<PooledFrame>(inputFrames.Count);
        List<PooledFrame>? conv1Frames = null;
        var norm2Frames = new List<PooledFrame>(inputFrames.Count);

        try
        {
            for (int i = 0; i < inputFrames.Count; i++)
            {
                var norm1 = new PooledFrame(inC * spatial);
                fixed (float* pSrc = inputFrames[i].Data, pDst = norm1.Data, pGamma = norm1Gamma)
                {
                    Wan3DVaeDecoder.WanRMSNorm(pSrc, pDst, pGamma, inC, spatial, applySilu: true);
                }
                norm1Frames.Add(norm1);
            }

            conv1Frames = RunCausalConv3D(norm1Frames, inC, outC, H, W, $"{prefix}.residual.2", cache);
            ReleaseFrames(norm1Frames);
            norm1Frames.Clear();

            for (int i = 0; i < conv1Frames.Count; i++)
            {
                var norm2 = new PooledFrame(outC * spatial);
                fixed (float* pSrc = conv1Frames[i].Data, pDst = norm2.Data, pGamma = norm2Gamma)
                {
                    Wan3DVaeDecoder.WanRMSNorm(pSrc, pDst, pGamma, outC, spatial, applySilu: true);
                }
                norm2Frames.Add(norm2);
            }

            ReleaseFrames(conv1Frames);
            conv1Frames = null;

            List<PooledFrame> conv2Frames = RunCausalConv3D(norm2Frames, outC, outC, H, W, $"{prefix}.residual.6", cache);
            ReleaseFrames(norm2Frames);
            norm2Frames.Clear();

            for (int k = 0; k < conv2Frames.Count; k++)
            {
                fixed (float* pOut = conv2Frames[k].Data, pIn = inputFrames[k].Data)
                {
                    Wan3DVaeDecoder.AddInPlaceSimd(pOut, pIn, outC * spatial);
                }
            }

            return conv2Frames;
        }
        finally
        {
            ReleaseFrames(norm1Frames);
            if (conv1Frames != null) ReleaseFrames(conv1Frames);
            ReleaseFrames(norm2Frames);
        }
    }

    private List<PooledFrame> RunResNetBlockWithShortcut(
        List<PooledFrame> inputFrames,
        int inC,
        int outC,
        int H,
        int W,
        string prefix,
        EncoderCausalCache cache)
    {
        int spatial = H * W;
        float[] shortW = GetW($"{prefix}.shortcut.weight");
        float[]? shortB = TryGetW($"{prefix}.shortcut.bias");
        float[] norm1Gamma = GetW($"{prefix}.residual.0.gamma");
        float[] norm2Gamma = GetW($"{prefix}.residual.3.gamma");

        var shortcutFrames = new List<PooledFrame>(inputFrames.Count);
        var norm1Frames = new List<PooledFrame>(inputFrames.Count);
        List<PooledFrame>? conv1Frames = null;
        var norm2Frames = new List<PooledFrame>(inputFrames.Count);

        try
        {
            for (int i = 0; i < inputFrames.Count; i++)
            {
                var sc = new PooledFrame(outC * spatial);
                fixed (float* pSrc = inputFrames[i].Data, pDst = sc.Data, pW = shortW, pB = shortB)
                {
                    Wan3DVaeDecoder.Conv2D_1x1(pSrc, pDst, pW, pB, inC, outC, spatial);
                }
                shortcutFrames.Add(sc);

                var norm1 = new PooledFrame(inC * spatial);
                fixed (float* pSrc = inputFrames[i].Data, pDst = norm1.Data, pGamma = norm1Gamma)
                {
                    Wan3DVaeDecoder.WanRMSNorm(pSrc, pDst, pGamma, inC, spatial, applySilu: true);
                }
                norm1Frames.Add(norm1);
            }

            conv1Frames = RunCausalConv3D(norm1Frames, inC, outC, H, W, $"{prefix}.residual.2", cache);
            ReleaseFrames(norm1Frames);
            norm1Frames.Clear();

            for (int i = 0; i < conv1Frames.Count; i++)
            {
                var norm2 = new PooledFrame(outC * spatial);
                fixed (float* pSrc = conv1Frames[i].Data, pDst = norm2.Data, pGamma = norm2Gamma)
                {
                    Wan3DVaeDecoder.WanRMSNorm(pSrc, pDst, pGamma, outC, spatial, applySilu: true);
                }
                norm2Frames.Add(norm2);
            }

            ReleaseFrames(conv1Frames);
            conv1Frames = null;

            List<PooledFrame> conv2Frames = RunCausalConv3D(norm2Frames, outC, outC, H, W, $"{prefix}.residual.6", cache);
            ReleaseFrames(norm2Frames);
            norm2Frames.Clear();

            for (int k = 0; k < conv2Frames.Count; k++)
            {
                fixed (float* pOut = conv2Frames[k].Data, pSc = shortcutFrames[k].Data)
                {
                    Wan3DVaeDecoder.AddInPlaceSimd(pOut, pSc, outC * spatial);
                }
            }

            return conv2Frames;
        }
        finally
        {
            ReleaseFrames(shortcutFrames);
            ReleaseFrames(norm1Frames);
            if (conv1Frames != null) ReleaseFrames(conv1Frames);
            ReleaseFrames(norm2Frames);
        }
    }

    private List<PooledFrame> RunDownsample2D(
        List<PooledFrame> inputFrames,
        int channels,
        ref int H,
        ref int W,
        string prefix)
    {
        int outH = H / 2;
        int outW = W / 2;
        int outLen = channels * outH * outW;
        float[] convW = GetW($"{prefix}.resample.1.weight");
        float[]? convB = TryGetW($"{prefix}.resample.1.bias");

        var result = new List<PooledFrame>(inputFrames.Count);
        try
        {
            fixed (float* pW = convW, pB = convB)
            {
                for (int i = 0; i < inputFrames.Count; i++)
                {
                    var dst = new PooledFrame(outLen);
                    fixed (float* pSrc = inputFrames[i].Data, pDst = dst.Data)
                    {
                        Wan3DVaeDecoder.Conv2D_3x3_Stride2_AsymPad(pSrc, pDst, pW, pB, channels, channels, H, W);
                    }
                    result.Add(dst);
                }
            }

            H = outH;
            W = outW;
            return result;
        }
        catch
        {
            ReleaseFrames(result);
            throw;
        }
    }

    private List<PooledFrame> RunDownsample3D(
        List<PooledFrame> inputFrames,
        int channels,
        ref int H,
        ref int W,
        string prefix,
        EncoderCausalCache cache,
        bool firstChunk)
    {
        // Step 1: Asymmetric spatial 2x downsample on all temporal slices
        List<PooledFrame> spatialFrames = RunDownsample2D(inputFrames, channels, ref H, ref W, prefix);
        string timeKey = $"{prefix}.time_conv";

        // Step 2: Causal temporal stride-2 convolution (kernel_size=(3,1,1), stride=(2,1,1), pad=0)
        // Chunk 0 (1 frame): cache single frame and pass through without time_conv.
        // Chunk >= 1 (2 or 4 frames): prepend cached last frame -> stride-2 conv -> 1 or 2 frames, caching last frame.
        if (firstChunk)
        {
            cache.Update(timeKey, null, spatialFrames[^1]);
            return spatialFrames;
        }

        var (_, prevLastFrame) = cache.GetPastFrames(timeKey);
        float[] timeW = GetW($"{prefix}.time_conv.weight");
        float[]? timeB = TryGetW($"{prefix}.time_conv.bias");
        int outCount = spatialFrames.Count / 2;
        int outLen = channels * H * W;
        var outFrames = new List<PooledFrame>(outCount);

        try
        {
            fixed (float* pW = timeW, pB = timeB)
            {
                // Sequence is [prevLastFrame, spatialFrames[0], spatialFrames[1], ...] of length 1 + spatialFrames.Count
                for (int o = 0; o < outCount; o++)
                {
                    int startIdx = o * 2; // index in concatenated sequence [prev, s0, s1, ...]
                    float[]? f0 = startIdx == 0 ? prevLastFrame?.Data : spatialFrames[startIdx - 1].Data;
                    float[] f1 = spatialFrames[startIdx].Data;
                    float[] f2 = spatialFrames[startIdx + 1].Data;

                    var dst = new PooledFrame(outLen);
                    fixed (float* pT0 = f0, pT1 = f1, pT2 = f2, pDst = dst.Data)
                    {
                        Wan3DVaeDecoder.Conv1x1_3D_Causal(pT0, pT1, pT2, pDst, pW, pB, channels, channels, H, W);
                    }
                    outFrames.Add(dst);
                }
            }

            cache.Update(timeKey, null, spatialFrames[^1]);
            ReleaseFrames(spatialFrames);
            return outFrames;
        }
        catch
        {
            ReleaseFrames(spatialFrames);
            ReleaseFrames(outFrames);
            throw;
        }
    }

    private List<PooledFrame> RunSpatialAttention(List<PooledFrame> inputFrames, int channels, int H, int W, string prefix)
    {
        int spatial = H * W;
        float[] normGamma = GetW($"{prefix}.norm.gamma");
        float[] qkvW = GetW($"{prefix}.to_qkv.weight");
        float[]? qkvB = TryGetW($"{prefix}.to_qkv.bias");
        float[] projW = GetW($"{prefix}.proj.weight");
        float[]? projB = TryGetW($"{prefix}.proj.bias");
        float scale = 1.0f / MathF.Sqrt(channels);

        float[] normed = WanScratchPool.Rent(channels * spatial);
        float[] normTok = WanScratchPool.Rent(spatial * channels);
        float[] qkvTok = WanScratchPool.Rent(spatial * channels * 3);
        float[] attnTok = WanScratchPool.Rent(spatial * channels);
        float[] projTok = WanScratchPool.Rent(spatial * channels);

        var outputFrames = new List<PooledFrame>(inputFrames.Count);
        try
        {
            for (int f = 0; f < inputFrames.Count; f++)
            {
                float[] frameData = inputFrames[f].Data;

                // 1. RMSNorm
                fixed (float* pSrc = frameData, pNorm = normed, pGamma = normGamma)
                {
                    Wan3DVaeDecoder.WanRMSNorm(pSrc, pNorm, pGamma, channels, spatial, applySilu: false);
                }

                // 2. Single transpose [C, S] -> [S, C], then fused-bias SgemmNT for to_qkv -> [S, 3*C]
                int strideQkv = channels * 3;
                fixed (float* pNorm = normed, pNormTok = normTok, pQkvTok = qkvTok, pQkvW = qkvW, pQkvB = qkvB,
                              pAttnTok = attnTok, pProjTok = projTok, pProjW = projW, pProjB = projB)
                {
                    Wan3DVaeDecoder.TransposeChannelsToSpatial(pNorm, pNormTok, channels, spatial);
                    QuantKernels.SgemmNT(pNormTok, pQkvW, pQkvTok, spatial, strideQkv, channels, bias: pQkvB, accumulate: false);

                    // 3. Single-head spatial online softmax attention directly on token-major Q/K/V
                    nint qkvTokAddr = (nint)pQkvTok;
                    nint attnTokAddr = (nint)pAttnTok;

                    Parallel.For(0, spatial, i =>
                    {
                        float* pQi = (float*)qkvTokAddr + (long)i * strideQkv;
                        float* pQkvBase = (float*)qkvTokAddr;
                        float* pDstI = (float*)attnTokAddr + (long)i * channels;
                        new Span<float>(pDstI, channels).Clear();

                        float m = float.NegativeInfinity;
                        float l = 0f;

                        for (int j = 0; j < spatial; j++)
                        {
                            float* pTokJ = pQkvBase + (long)j * strideQkv;
                            float dot = DotSimd(pQi, pTokJ + channels, channels);

                            float s_j = dot * scale;
                            float m_new = MathF.Max(m, s_j);
                            float alpha = MathF.Exp(m - m_new);
                            float w_j = MathF.Exp(s_j - m_new);

                            ScaleAndAccumSimd(pDstI, pTokJ + channels * 2, alpha, w_j, channels);

                            l = l * alpha + w_j;
                            m = m_new;
                        }

                        if (l > 0f)
                        {
                            ScaleInPlaceSimd(pDstI, 1.0f / l, channels);
                        }
                    });

                    // 4. Fused-bias SgemmNT proj directly in token-major [S, C] -> transpose once to [C, S] + residual
                    QuantKernels.SgemmNT(pAttnTok, pProjW, pProjTok, spatial, channels, channels, bias: pProjB, accumulate: false);

                    var projOut = new PooledFrame(channels * spatial);
                    fixed (float* pDst = projOut.Data, pIn = frameData)
                    {
                        nint srcTokAddr = (nint)pProjTok;
                        nint dstAddr = (nint)pDst;
                        Parallel.For(0, spatial, i =>
                        {
                            float* srcI = (float*)srcTokAddr + (long)i * channels;
                            float* pDstCh = (float*)dstAddr;
                            for (int c = 0; c < channels; c++)
                            {
                                pDstCh[(long)c * spatial + i] = srcI[c];
                            }
                        });
                        Wan3DVaeDecoder.AddInPlaceSimd(pDst, pIn, channels * spatial);
                    }
                    outputFrames.Add(projOut);
                }
            }

            return outputFrames;
        }
        catch
        {
            ReleaseFrames(outputFrames);
            throw;
        }
        finally
        {
            WanScratchPool.Return(normed);
            WanScratchPool.Return(normTok);
            WanScratchPool.Return(qkvTok);
            WanScratchPool.Return(attnTok);
            WanScratchPool.Return(projTok);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotSimd(float* a, float* b, int len)
    {
        float sum = 0f;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i <= len - 16; i += 16)
                acc = Vector512.FusedMultiplyAdd(Vector512.Load(a + i), Vector512.Load(b + i), acc);
            sum = Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= len - 8; i += 8)
                acc = Vector256.FusedMultiplyAdd(Vector256.Load(a + i), Vector256.Load(b + i), acc);
            sum += Vector256.Sum(acc);
        }
        for (; i < len; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleAndAccumSimd(float* dst, float* val, float alpha, float weight, int len)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vAlpha = Vector512.Create(alpha);
            var vW = Vector512.Create(weight);
            for (; i <= len - 16; i += 16)
            {
                var d = Vector512.Load(dst + i) * vAlpha;
                Vector512.FusedMultiplyAdd(vW, Vector512.Load(val + i), d).Store(dst + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vAlpha = Vector256.Create(alpha);
            var vW = Vector256.Create(weight);
            for (; i <= len - 8; i += 8)
            {
                var d = Vector256.Load(dst + i) * vAlpha;
                Vector256.FusedMultiplyAdd(vW, Vector256.Load(val + i), d).Store(dst + i);
            }
        }
        for (; i < len; i++) dst[i] = dst[i] * alpha + weight * val[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleInPlaceSimd(float* dst, float scale, int len)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vS = Vector512.Create(scale);
            for (; i <= len - 16; i += 16) (Vector512.Load(dst + i) * vS).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vS = Vector256.Create(scale);
            for (; i <= len - 8; i += 8) (Vector256.Load(dst + i) * vS).Store(dst + i);
        }
        for (; i < len; i++) dst[i] *= scale;
    }

    private float[] GetW(string name)
    {
        if (_tensorCache.TryGetValue(name, out var arr)) return arr;
        var loaded = LoadTensorFloats(_weights, name);
        _tensorCache[name] = loaded;
        return loaded;
    }

    private float[]? TryGetW(string name)
    {
        if (_tensorCache.TryGetValue(name, out var arr)) return arr;
        if (!_weights.ContainsTensor(name)) return null;
        var loaded = LoadTensorFloats(_weights, name);
        _tensorCache[name] = loaded;
        return loaded;
    }

    private static float[] LoadTensorFloats(SafetensorsFile sf, string name)
    {
        if (!sf.Tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Tensor '{name}' not found in Safetensors file.");

        if (info.ElementCount > int.MaxValue)
            throw new InvalidDataException($"Tensor '{name}' element count {info.ElementCount} exceeds supported limit.");
        int count = (int)info.ElementCount;
        ulong elemBytes = info.Dtype switch
        {
            "BF16" or "F16" => 2UL,
            "F32" => 4UL,
            _ => throw new NotSupportedException($"Unsupported tensor dtype: {info.Dtype}")
        };
        if ((ulong)info.ByteSize < (ulong)count * elemBytes)
            throw new InvalidDataException($"Tensor '{name}' byte size ({info.ByteSize}) is smaller than required ({(ulong)count * elemBytes}).");
        float[] result = new float[count];
        byte* ptr = sf.GetTensorPointer(name);

        if (info.Dtype == "BF16")
        {
            ushort* uPtr = (ushort*)ptr;
            for (int i = 0; i < count; i++)
            {
                result[i] = BitConverter.UInt32BitsToSingle((uint)uPtr[i] << 16);
            }
        }
        else if (info.Dtype == "F16")
        {
            Half* hPtr = (Half*)ptr;
            for (int i = 0; i < count; i++)
            {
                result[i] = (float)hPtr[i];
            }
        }
        else if (info.Dtype == "F32")
        {
            float* fPtr = (float*)ptr;
            for (int i = 0; i < count; i++)
            {
                result[i] = fPtr[i];
            }
        }
        else
        {
            throw new NotSupportedException($"Unsupported tensor dtype: {info.Dtype}");
        }

        return result;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            DisposeGpuResources();
            DisposeMetal();
            _tensorCache.Clear();
            if (_ownsWeights)
            {
                _weights.Dispose();
            }
        }
    }

    private sealed class PooledFrame
    {
        public float[] Data { get; private set; }
        public int Length { get; }
        private int _refCount = 1;

        public PooledFrame(int length)
        {
            Length = length;
            Data = WanScratchPool.Rent(length);
        }

        public PooledFrame Retain()
        {
            _refCount++;
            return this;
        }

        public void Release()
        {
            if (_refCount <= 0) return;
            _refCount--;
            if (_refCount == 0 && Data.Length > 0)
            {
                WanScratchPool.Return(Data);
                Data = Array.Empty<float>();
            }
        }
    }

    private sealed class EncoderCausalCache
    {
        private readonly Dictionary<string, (PooledFrame? T0, PooledFrame? T1)> _slots = new(StringComparer.Ordinal);

        public (PooledFrame? T0, PooledFrame? T1) GetPastFrames(string prefix)
            => _slots.TryGetValue(prefix, out var pair) ? pair : (null, null);

        public void Update(string prefix, PooledFrame? t0, PooledFrame? t1)
        {
            t0?.Retain();
            t1?.Retain();
            if (_slots.TryGetValue(prefix, out var old))
            {
                old.T0?.Release();
                old.T1?.Release();
            }
            _slots[prefix] = (t0, t1);
        }

        public void Clear()
        {
            foreach (var pair in _slots.Values)
            {
                pair.T0?.Release();
                pair.T1?.Release();
            }
            _slots.Clear();
        }
    }
}
