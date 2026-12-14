namespace Glacier.Media.Image.Flux;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;

/// <summary>
/// Production Pure C# Neural Variational Autoencoder (VAE) Decoder for FLUX.1.
/// Reconstructs photorealistic RGB images from 16-channel latent fields using
/// the official 244-tensor convolutional ResNet + Self-Attention network (ae.safetensors).
/// Supports NVIDIA CUDA, AMD ROCm/HIP (<see cref="MediaGpuRuntime"/>), seamless
/// <see cref="SpatialTileBlender"/> FP32 raised-cosine tiled decoding, and AVX-512 CPU fallback.
/// </summary>
public unsafe sealed partial class FluxVaeDecoder : IDisposable
{
    private readonly SafetensorsFile _weights;
    private bool _disposed;

    private readonly MediaGpuRuntime? _gpu;
    private readonly IntPtr _fnVaeScaleLatents;
    private readonly IntPtr _fnConv2d3x3;
    private readonly IntPtr _fnConv2d1x1;
    private readonly IntPtr _fnGroupNormSilu;
    private readonly IntPtr _fnUpsample2x;
    private readonly IntPtr _fnTensorAdd;
    private readonly IntPtr _fnVaeSpatialAttn;
    private readonly IntPtr _fnVaeClampRgb;
    private readonly Dictionary<string, IntPtr> _gpuWeights = new(StringComparer.Ordinal);

    private IntPtr _dBufA;
    private IntPtr _dBufB;
    private IntPtr _dNorm1Buf;
    private IntPtr _dConv1Buf;
    private IntPtr _dNorm2Buf;
    private IntPtr _dLatents;
    private IntPtr _dRgbDevice;
    private nuint _allocatedLargeActivationBytes;
    private nuint _allocatedMidActivationBytes;
    private nuint _allocatedLatentBytes;
    private nuint _allocatedRgbBytes;

    // Latent scaling constants from Black Forest Labs FLUX.1 specification:
    // z = (latent / 0.3611) + 0.1159
    public const float ScaleFactor = 0.3611f;
    public const float ShiftFactor = 0.1159f;

    public bool IsGpuAccelerated => _gpu != null;
    public string? GpuDeviceName => _gpu?.DeviceName;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : "Cpu";

    public FluxVaeDecoder(SafetensorsFile weights, bool enableGpu = true)
        : this(weights, enableGpu ? MediaDevicePreference.Auto : MediaDevicePreference.Cpu)
    {
    }

    public FluxVaeDecoder(SafetensorsFile weights, MediaDevicePreference devicePreference)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _weights = weights;

        if (devicePreference != MediaDevicePreference.Cpu)
        {
            MediaGpuRuntime? runtime = MediaGpuRuntime.TryAcquire(devicePreference);
            if (runtime != null)
            {
                try
                {
                    _gpu = runtime;
                    _fnVaeScaleLatents = _gpu.GetFunction("vae_scale_latents");
                    _fnConv2d3x3 = _gpu.GetFunction("conv2d_3x3");
                    _fnConv2d1x1 = _gpu.GetFunction("conv2d_1x1");
                    _fnGroupNormSilu = _gpu.GetFunction("group_norm_silu");
                    _fnUpsample2x = _gpu.GetFunction("upsample2x_nearest");
                    _fnTensorAdd = _gpu.GetFunction("tensor_add");
                    _fnVaeSpatialAttn = _gpu.GetFunction("vae_spatial_attention");
                    _fnVaeClampRgb = _gpu.GetFunction("vae_clamp_rgb");
                    GlacierDiagnostics.LogInformation(
                        $"[FLUX VAE] Initialized Neural VAE {_gpu.ActiveBackend} backend on {_gpu.DeviceName} ({_gpu.ArchString}).");
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning(
                        $"[FLUX VAE] GPU init skipped [{ex.GetType().Name}]: {ex.Message}, falling back to CPU SIMD.", ex);
                    _gpu?.Dispose();
                    _gpu = null;
                }
            }
        }
    }

    public static FluxVaeDecoder Open(string safetensorsPath, bool enableGpu = true)
        => Open(safetensorsPath, enableGpu ? MediaDevicePreference.Auto : MediaDevicePreference.Cpu);

    public static FluxVaeDecoder Open(string safetensorsPath, MediaDevicePreference devicePreference)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        var sf = SafetensorsFile.Open(safetensorsPath);
        try
        {
            return new FluxVaeDecoder(sf, devicePreference);
        }
        catch
        {
            sf.Dispose();
            throw;
        }
    }

    private float* GetWeight(string name)
    {
        if (!_weights.Tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Tensor '{name}' not found in Safetensors file.");
        if (!string.Equals(info.Dtype, "F32", StringComparison.Ordinal))
            throw new NotSupportedException($"FluxVaeDecoder requires F32 Safetensors weights, but tensor '{name}' has dtype '{info.Dtype}'.");
        return (float*)_weights.GetTensorPointer(name);
    }

    private bool HasTensor(string name) => _weights.ContainsTensor(name);

    private IntPtr GetGpuWeight(string name, int floatCount)
    {
        if (_gpu == null) return IntPtr.Zero;
        if (_gpuWeights.TryGetValue(name, out var d)) return d;
        nuint bytes = (nuint)((long)floatCount * sizeof(float));
        IntPtr dMem = _gpu.AllocateDevice(bytes);
        _gpu.CopyToDevice(dMem, (IntPtr)GetWeight(name), bytes);
        _gpuWeights[name] = dMem;
        return dMem;
    }

    private void EnsureGpuBuffers(int latentH, int latentW)
    {
        int targetH = latentH * 8;
        int targetW = latentW * 8;

        // Exact worst-case buffer requirements across the FLUX.1 decoder pyramid:
        // - _dBufA, _dBufB, _dNorm1Buf: peak at up.1 2x upsample + up.0.block.0 norm1 -> 256 * targetH * targetW floats
        // - _dConv1Buf, _dNorm2Buf: peak at up.0 ResNet blocks (128 * targetH * targetW) and up.2 (512 * (targetH/4)*(targetW/4))
        // - _dLatents: 16 * latentH * latentW floats
        // - _dRgbDevice: targetH * targetW * 3 bytes
        nuint largeBytes = (nuint)(256L * targetH * targetW * sizeof(float));
        nuint midBytes = (nuint)(128L * targetH * targetW * sizeof(float));
        nuint latentBytes = (nuint)(16L * latentH * latentW * sizeof(float));
        nuint rgbBytes = (nuint)((long)targetH * targetW * 3L);

        if (_dBufA == IntPtr.Zero || _allocatedLargeActivationBytes < largeBytes)
        {
            if (_dBufA != IntPtr.Zero) { _gpu!.FreeDevice(_dBufA); _dBufA = IntPtr.Zero; }
            if (_dBufB != IntPtr.Zero) { _gpu!.FreeDevice(_dBufB); _dBufB = IntPtr.Zero; }
            if (_dNorm1Buf != IntPtr.Zero) { _gpu!.FreeDevice(_dNorm1Buf); _dNorm1Buf = IntPtr.Zero; }

            _dBufA = _gpu!.AllocateDevice(largeBytes);
            _dBufB = _gpu!.AllocateDevice(largeBytes);
            _dNorm1Buf = _gpu!.AllocateDevice(largeBytes);
            _allocatedLargeActivationBytes = largeBytes;
        }

        if (_dConv1Buf == IntPtr.Zero || _allocatedMidActivationBytes < midBytes)
        {
            if (_dConv1Buf != IntPtr.Zero) { _gpu!.FreeDevice(_dConv1Buf); _dConv1Buf = IntPtr.Zero; }
            if (_dNorm2Buf != IntPtr.Zero) { _gpu!.FreeDevice(_dNorm2Buf); _dNorm2Buf = IntPtr.Zero; }

            _dConv1Buf = _gpu!.AllocateDevice(midBytes);
            _dNorm2Buf = _gpu!.AllocateDevice(midBytes);
            _allocatedMidActivationBytes = midBytes;
        }

        if (_dLatents == IntPtr.Zero || _allocatedLatentBytes < latentBytes)
        {
            if (_dLatents != IntPtr.Zero) { _gpu!.FreeDevice(_dLatents); _dLatents = IntPtr.Zero; }
            _dLatents = _gpu!.AllocateDevice(latentBytes);
            _allocatedLatentBytes = latentBytes;
        }

        if (_dRgbDevice == IntPtr.Zero || _allocatedRgbBytes < rgbBytes)
        {
            if (_dRgbDevice != IntPtr.Zero) { _gpu!.FreeDevice(_dRgbDevice); _dRgbDevice = IntPtr.Zero; }
            _dRgbDevice = _gpu!.AllocateDevice(rgbBytes);
            _allocatedRgbBytes = rgbBytes;
        }
    }

    private void FreeGpuBuffers()
    {
        if (_gpu != null)
        {
            if (_dBufA != IntPtr.Zero) { _gpu.FreeDevice(_dBufA); _dBufA = IntPtr.Zero; }
            if (_dBufB != IntPtr.Zero) { _gpu.FreeDevice(_dBufB); _dBufB = IntPtr.Zero; }
            if (_dNorm1Buf != IntPtr.Zero) { _gpu.FreeDevice(_dNorm1Buf); _dNorm1Buf = IntPtr.Zero; }
            if (_dConv1Buf != IntPtr.Zero) { _gpu.FreeDevice(_dConv1Buf); _dConv1Buf = IntPtr.Zero; }
            if (_dNorm2Buf != IntPtr.Zero) { _gpu.FreeDevice(_dNorm2Buf); _dNorm2Buf = IntPtr.Zero; }
            if (_dLatents != IntPtr.Zero) { _gpu.FreeDevice(_dLatents); _dLatents = IntPtr.Zero; }
            if (_dRgbDevice != IntPtr.Zero) { _gpu.FreeDevice(_dRgbDevice); _dRgbDevice = IntPtr.Zero; }
        }
        _allocatedLargeActivationBytes = 0;
        _allocatedMidActivationBytes = 0;
        _allocatedLatentBytes = 0;
        _allocatedRgbBytes = 0;
    }

    private void LaunchConv3x3(IntPtr dSrc, IntPtr dDst, int inC, int outC, int h, int w, IntPtr dW, IntPtr dB)
    {
        uint gridX = (uint)((w + 15) / 16);
        uint gridY = (uint)((h + 15) / 16);
        uint gridZ = (uint)outC;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dW;
        pArgs[3] = &dB;
        pArgs[4] = &inC;
        pArgs[5] = &outC;
        pArgs[6] = &h;
        pArgs[7] = &w;

        _gpu!.LaunchKernel(
            _fnConv2d3x3, gridX, gridY, gridZ, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(conv2d_3x3)");
    }

    private void LaunchConv1x1(IntPtr dSrc, IntPtr dDst, int inC, int outC, int spatial, IntPtr dW, IntPtr dB)
    {
        uint gridX = (uint)((spatial + 15) / 16);
        uint gridY = (uint)((outC + 15) / 16);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dW;
        pArgs[3] = &dB;
        pArgs[4] = &inC;
        pArgs[5] = &outC;
        pArgs[6] = &spatial;

        _gpu!.LaunchKernel(
            _fnConv2d1x1, gridX, gridY, 1, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(conv2d_1x1)");
    }

    private void LaunchGroupNormSilu(IntPtr dSrc, IntPtr dDst, int channels, int spatial, int groups, IntPtr dW, IntPtr dB, bool applySilu)
    {
        uint gridX = (uint)groups;
        int siluFlag = applySilu ? 1 : 0;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dW;
        pArgs[3] = &dB;
        pArgs[4] = &channels;
        pArgs[5] = &spatial;
        pArgs[6] = &groups;
        pArgs[7] = &siluFlag;

        _gpu!.LaunchKernel(
            _fnGroupNormSilu, gridX, 1, 1, 256, 1, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(group_norm_silu)");
    }

    private void LaunchUpsample2x(IntPtr dSrc, IntPtr dDst, int channels, int inH, int inW)
    {
        int outW = inW * 2;
        int outH = inH * 2;
        uint gridX = (uint)((outW + 15) / 16);
        uint gridY = (uint)((outH + 15) / 16);
        uint gridZ = (uint)channels;

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &channels;
        pArgs[3] = &inH;
        pArgs[4] = &inW;

        _gpu!.LaunchKernel(
            _fnUpsample2x, gridX, gridY, gridZ, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(upsample2x_nearest)");
    }

    private void LaunchTensorAdd(IntPtr dTarget, IntPtr dSource, int count)
    {
        uint gridX = (uint)((count + 255) / 256);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dTarget;
        pArgs[1] = &dSource;
        pArgs[2] = &count;

        _gpu!.LaunchKernel(
            _fnTensorAdd, gridX, 1, 1, 256, 1, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(tensor_add)");
    }

    private void LaunchVaeSpatialAttention(IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int spatial, int channels)
    {
        uint gridX = (uint)spatial;
        float scale = 1.0f / MathF.Sqrt(channels);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dQ;
        pArgs[1] = &dK;
        pArgs[2] = &dV;
        pArgs[3] = &dOut;
        pArgs[4] = &spatial;
        pArgs[5] = &channels;
        pArgs[6] = &scale;

        _gpu!.LaunchKernel(
            _fnVaeSpatialAttn, gridX, 1, 1, 128, 1, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(vae_spatial_attention)");
    }

    private void LaunchVaeClampRgb(IntPtr dPlanarFloat, IntPtr dPackedRgb, int h, int w)
    {
        uint gridX = (uint)((w + 15) / 16);
        uint gridY = (uint)((h + 15) / 16);

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dPlanarFloat;
        pArgs[1] = &dPackedRgb;
        pArgs[2] = &h;
        pArgs[3] = &w;

        _gpu!.LaunchKernel(
            _fnVaeClampRgb, gridX, gridY, 1, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(vae_clamp_rgb)");
    }

    /// <summary>
    /// Decodes a 16-channel latent field into full-resolution 24-bit RGB pixel buffer.
    /// Input: [16, latentH, latentW]
    /// Output: [latentH * 8, latentW * 8, 3] in RGB bytes
    /// </summary>
    public void Decode(ReadOnlySpan<float> latents, int latentH, int latentW, Span<byte> outputRgb)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int targetH = latentH * 8;
        int targetW = latentW * 8;
        int requiredBytes = targetH * targetW * 3;
        if (outputRgb.Length < requiredBytes)
            throw new ArgumentException($"Output buffer too small: {outputRgb.Length} < {requiredBytes}");

        if (_gpu != null)
        {
            // For resolutions larger than 64x64 latent (> 512x512 image), use FP32 raised-cosine Tiled VAE Decoding.
            if (latentH > 64 || latentW > 64)
            {
                try
                {
                    DecodeTiledGpu(latents, latentH, latentW, outputRgb, maxTileLatent: 64, minOverlapLatent: 8);
                    return;
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogWarning(
                        $"[FLUX VAE] Tiled GPU decode encountered [{ex.GetType().Name}]: {ex.Message}. Falling back to single-shot GPU / CPU.", ex);
                }
            }

            try
            {
                DecodeGpu(latents, latentH, latentW, outputRgb);
                return;
            }
            catch (Exception ex)
            {
                GlacierDiagnostics.LogWarning(
                    $"[FLUX VAE] GPU decode encountered [{ex.GetType().Name}]: {ex.Message}. Falling back to CPU SIMD.", ex);
            }
        }

        DecodeCpu(latents, latentH, latentW, outputRgb);
    }

    /// <summary>
    /// Explicitly runs FP32 raised-cosine spatial tiled VAE decoding on GPU (or falls back to CPU if GPU is disabled).
    /// Useful for memory-constrained GPUs or direct tiled-vs-untiled parity verification.
    /// </summary>
    public void DecodeTiled(
        ReadOnlySpan<float> latents,
        int latentH,
        int latentW,
        Span<byte> outputRgb,
        int maxTileLatent = 64,
        int minOverlapLatent = 8)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int targetH = latentH * 8;
        int targetW = latentW * 8;
        int requiredBytes = targetH * targetW * 3;
        if (outputRgb.Length < requiredBytes)
            throw new ArgumentException($"Output buffer too small: {outputRgb.Length} < {requiredBytes}");

        if (_gpu != null)
        {
            DecodeTiledGpu(latents, latentH, latentW, outputRgb, maxTileLatent, minOverlapLatent);
            return;
        }

        DecodeCpu(latents, latentH, latentW, outputRgb);
    }

    private void DecodeTiledGpu(
        ReadOnlySpan<float> latents,
        int latentH,
        int latentW,
        Span<byte> outputRgb,
        int maxTileLatent,
        int minOverlapLatent)
    {
        int targetH = latentH * 8;
        int targetW = latentW * 8;

        TileSlice[] ySlices = SpatialTileBlender.ComputeTileSlices(latentH, maxTileLatent, minOverlapLatent);
        TileSlice[] xSlices = SpatialTileBlender.ComputeTileSlices(latentW, maxTileLatent, minOverlapLatent);
        int totalTiles = ySlices.Length * xSlices.Length;

        GlacierDiagnostics.LogInformation(
            $"[FLUX VAE] Tiled FP32 VAE Decoding active on {_gpu!.ActiveBackend}: {xSlices.Length}x{ySlices.Length} ({totalTiles} tiles) for {targetW}x{targetH} canvas...");

        float[] canvasPlanarAccum = new float[3 * targetH * targetW];
        float[] canvasWeightAccum = new float[targetH * targetW];

        int tileIdx = 0;
        var sw = Stopwatch.StartNew();

        for (int yi = 0; yi < ySlices.Length; yi++)
        {
            TileSlice ys = ySlices[yi];
            for (int xi = 0; xi < xSlices.Length; xi++)
            {
                TileSlice xs = xSlices[xi];
                tileIdx++;
                var tileSw = Stopwatch.StartNew();

                int sliceH = ys.Length;
                int sliceW = xs.Length;
                float[] subLatent = new float[16 * sliceH * sliceW];

                for (int c = 0; c < 16; c++)
                {
                    int srcChan = c * latentH * latentW;
                    int dstChan = c * sliceH * sliceW;
                    for (int y = 0; y < sliceH; y++)
                    {
                        int srcOffset = srcChan + (ys.Start + y) * latentW + xs.Start;
                        int dstOffset = dstChan + y * sliceW;
                        latents.Slice(srcOffset, sliceW).CopyTo(subLatent.AsSpan(dstOffset, sliceW));
                    }
                }

                int tilePixelH = sliceH * 8;
                int tilePixelW = sliceW * 8;
                float[] tilePlanarFloat = new float[3 * tilePixelH * tilePixelW];

                DecodeGpuPlanarFloat(subLatent, sliceH, sliceW, tilePlanarFloat);
                tileSw.Stop();

                SpatialTileBlender.AccumulatePlanarFloatTile(
                    tilePlanarRgb: tilePlanarFloat,
                    tileY: ys.Start * 8,
                    tileX: xs.Start * 8,
                    tileH: tilePixelH,
                    tileW: tilePixelW,
                    overlapTop: ys.OverlapStart * 8,
                    overlapBottom: ys.OverlapEnd * 8,
                    overlapLeft: xs.OverlapStart * 8,
                    overlapRight: xs.OverlapEnd * 8,
                    canvasPlanarRgbAccum: canvasPlanarAccum,
                    canvasWeightAccum: canvasWeightAccum,
                    canvasH: targetH,
                    canvasW: targetW);

                GlacierDiagnostics.LogInformation(
                    $"   -> VAE Tile {tileIdx}/{totalTiles} ({tilePixelW}x{tilePixelH}) decoded in {tileSw.ElapsedMilliseconds} ms");
            }
        }
        sw.Stop();

        SpatialTileBlender.FinalizePlanarFloatToRgb24(canvasPlanarAccum, canvasWeightAccum, outputRgb, targetH, targetW);
        GlacierDiagnostics.LogInformation(
            $"[FLUX VAE] Tiled FP32 VAE decode complete: {totalTiles} tiles in {sw.ElapsedMilliseconds} ms");
    }

    private IntPtr RunDecoderForwardGpu(ReadOnlySpan<float> latents, int latentH, int latentW)
    {
        _gpu!.MakeCurrent();
        EnsureGpuBuffers(latentH, latentW);

        // 1. Copy latents to GPU & scale/shift
        int latentCount = 16 * latentH * latentW;
        fixed (float* pLat = latents)
        {
            _gpu.CopyToDevice(_dLatents, (IntPtr)pLat, (nuint)((long)latentCount * sizeof(float)));
        }

        uint scaleGrid = (uint)((latentCount + 255) / 256);
        IntPtr dLat = _dLatents;
        void** pScaleArgs = stackalloc void*[3];
        pScaleArgs[0] = &dLat;
        pScaleArgs[1] = &dLat;
        pScaleArgs[2] = &latentCount;
        _gpu.LaunchKernel(
            _fnVaeScaleLatents, scaleGrid, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pScaleArgs,
            "LaunchKernel(vae_scale_latents)");

        int curH = latentH;
        int curW = latentW;

        // 2. decoder.conv_in (16 -> 512, 3x3)
        IntPtr dConvInW = GetGpuWeight("decoder.conv_in.weight", 512 * 16 * 9);
        IntPtr dConvInB = GetGpuWeight("decoder.conv_in.bias", 512);
        LaunchConv3x3(_dLatents, _dBufA, 16, 512, curH, curW, dConvInW, dConvInB);

        // 3. decoder.mid.block_1 (ResNet 512 -> 512)
        ResNetBlockGpu(_dBufA, _dBufB, 512, 512, curH, curW, "decoder.mid.block_1");

        // 4. decoder.mid.attn_1 (Self-Attention 512)
        SelfAttentionGpu(_dBufB, _dBufA, 512, curH, curW, "decoder.mid.attn_1");

        // 5. decoder.mid.block_2 (ResNet 512 -> 512)
        ResNetBlockGpu(_dBufA, _dBufB, 512, 512, curH, curW, "decoder.mid.block_2");

        // 6. Up-blocks: up.3, up.2, up.1, up.0
        IntPtr currentD = _dBufB;
        currentD = RunUpStageGpu(currentD, 512, 512, ref curH, ref curW, "decoder.up.3", hasUpsample: true);
        currentD = RunUpStageGpu(currentD, 512, 512, ref curH, ref curW, "decoder.up.2", hasUpsample: true);
        currentD = RunUpStageGpu(currentD, 512, 256, ref curH, ref curW, "decoder.up.1", hasUpsample: true);
        currentD = RunUpStageGpu(currentD, 256, 128, ref curH, ref curW, "decoder.up.0", hasUpsample: false);

        // 7. decoder.norm_out (128) + SiLU
        IntPtr nextD = (currentD == _dBufA) ? _dBufB : _dBufA;
        IntPtr dNormOutW = GetGpuWeight("decoder.norm_out.weight", 128);
        IntPtr dNormOutB = GetGpuWeight("decoder.norm_out.bias", 128);
        LaunchGroupNormSilu(currentD, nextD, 128, curH * curW, 32, dNormOutW, dNormOutB, applySilu: true);

        // 8. decoder.conv_out (128 -> 3, 3x3)
        IntPtr dConvOutW = GetGpuWeight("decoder.conv_out.weight", 3 * 128 * 9);
        IntPtr dConvOutB = GetGpuWeight("decoder.conv_out.bias", 3);
        IntPtr dFinalRgb = (nextD == _dBufA) ? _dBufB : _dBufA;
        LaunchConv3x3(nextD, dFinalRgb, 128, 3, curH, curW, dConvOutW, dConvOutB);

        return dFinalRgb;
    }

    private void DecodeGpu(ReadOnlySpan<float> latents, int latentH, int latentW, Span<byte> outputRgb)
    {
        int targetH = latentH * 8;
        int targetW = latentW * 8;
        IntPtr dFinalRgb = RunDecoderForwardGpu(latents, latentH, latentW);

        // Clamp to 24-bit sRGB bytes
        LaunchVaeClampRgb(dFinalRgb, _dRgbDevice, targetH, targetW);

        _gpu!.Synchronize();
        fixed (byte* pOut = outputRgb)
        {
            _gpu.CopyToHost((IntPtr)pOut, _dRgbDevice, (nuint)((long)targetH * targetW * 3L));
        }
    }

    private void DecodeGpuPlanarFloat(ReadOnlySpan<float> latents, int latentH, int latentW, Span<float> outputPlanarRgb)
    {
        int targetH = latentH * 8;
        int targetW = latentW * 8;
        IntPtr dFinalRgb = RunDecoderForwardGpu(latents, latentH, latentW);

        _gpu!.Synchronize();
        fixed (float* pOut = outputPlanarRgb)
        {
            _gpu.CopyToHost((IntPtr)pOut, dFinalRgb, (nuint)(3L * targetH * targetW * sizeof(float)));
        }
    }

    private void ResNetBlockGpu(IntPtr dSrc, IntPtr dDst, int inC, int outC, int h, int w, string prefix)
    {
        int spatial = h * w;

        // 1. norm1 (GroupNorm 32, inC) + silu
        IntPtr dNorm1W = GetGpuWeight($"{prefix}.norm1.weight", inC);
        IntPtr dNorm1B = GetGpuWeight($"{prefix}.norm1.bias", inC);
        LaunchGroupNormSilu(dSrc, _dNorm1Buf, inC, spatial, 32, dNorm1W, dNorm1B, applySilu: true);

        // 2. conv1 (inC -> outC, 3x3)
        IntPtr dConv1W = GetGpuWeight($"{prefix}.conv1.weight", inC * outC * 9);
        IntPtr dConv1B = GetGpuWeight($"{prefix}.conv1.bias", outC);
        LaunchConv3x3(_dNorm1Buf, _dConv1Buf, inC, outC, h, w, dConv1W, dConv1B);

        // 3. norm2 (GroupNorm 32, outC) + silu
        IntPtr dNorm2W = GetGpuWeight($"{prefix}.norm2.weight", outC);
        IntPtr dNorm2B = GetGpuWeight($"{prefix}.norm2.bias", outC);
        LaunchGroupNormSilu(_dConv1Buf, _dNorm2Buf, outC, spatial, 32, dNorm2W, dNorm2B, applySilu: true);

        // 4. conv2 (outC -> outC, 3x3) into dDst
        IntPtr dConv2W = GetGpuWeight($"{prefix}.conv2.weight", outC * outC * 9);
        IntPtr dConv2B = GetGpuWeight($"{prefix}.conv2.bias", outC);
        LaunchConv3x3(_dNorm2Buf, dDst, outC, outC, h, w, dConv2W, dConv2B);

        // 5. Residual addition
        if (inC != outC && HasTensor($"{prefix}.nin_shortcut.weight"))
        {
            IntPtr dShortW = GetGpuWeight($"{prefix}.nin_shortcut.weight", inC * outC);
            IntPtr dShortB = GetGpuWeight($"{prefix}.nin_shortcut.bias", outC);
            LaunchConv1x1(dSrc, _dNorm1Buf, inC, outC, spatial, dShortW, dShortB);
            LaunchTensorAdd(dDst, _dNorm1Buf, outC * spatial);
        }
        else
        {
            LaunchTensorAdd(dDst, dSrc, outC * spatial);
        }
    }

    private void SelfAttentionGpu(IntPtr dSrc, IntPtr dDst, int channels, int h, int w, string prefix)
    {
        int spatial = h * w;

        // 1. Norm
        IntPtr dNormW = GetGpuWeight($"{prefix}.norm.weight", channels);
        IntPtr dNormB = GetGpuWeight($"{prefix}.norm.bias", channels);
        LaunchGroupNormSilu(dSrc, _dNorm1Buf, channels, spatial, 32, dNormW, dNormB, applySilu: false);

        // 2. Q, K, V (1x1 Conv)
        IntPtr dQW = GetGpuWeight($"{prefix}.q.weight", channels * channels);
        IntPtr dQB = GetGpuWeight($"{prefix}.q.bias", channels);
        IntPtr dKW = GetGpuWeight($"{prefix}.k.weight", channels * channels);
        IntPtr dKB = GetGpuWeight($"{prefix}.k.bias", channels);
        IntPtr dVW = GetGpuWeight($"{prefix}.v.weight", channels * channels);
        IntPtr dVB = GetGpuWeight($"{prefix}.v.bias", channels);

        IntPtr dQ = _dConv1Buf;
        IntPtr dK = _dNorm2Buf;
        IntPtr dV = _dBufA == dSrc ? _dBufB : _dBufA;

        LaunchConv1x1(_dNorm1Buf, dQ, channels, channels, spatial, dQW, dQB);
        LaunchConv1x1(_dNorm1Buf, dK, channels, channels, spatial, dKW, dKB);
        LaunchConv1x1(_dNorm1Buf, dV, channels, channels, spatial, dVW, dVB);

        // 3. Spatial Attention
        LaunchVaeSpatialAttention(dQ, dK, dV, _dNorm1Buf, spatial, channels);

        // 4. proj_out (1x1 Conv)
        IntPtr dProjW = GetGpuWeight($"{prefix}.proj_out.weight", channels * channels);
        IntPtr dProjB = GetGpuWeight($"{prefix}.proj_out.bias", channels);
        LaunchConv1x1(_dNorm1Buf, dDst, channels, channels, spatial, dProjW, dProjB);

        // 5. Residual addition
        LaunchTensorAdd(dDst, dSrc, channels * spatial);
    }

    private IntPtr RunUpStageGpu(IntPtr curD, int inC, int outC, ref int h, ref int w, string prefix, bool hasUpsample)
    {
        int curC = inC;
        IntPtr currentFeat = curD;

        for (int b = 0; b < 3; b++)
        {
            string blockPrefix = $"{prefix}.block.{b}";
            int bOutC = outC;
            int bInC = (b == 0) ? curC : outC;

            IntPtr nextD = (currentFeat == _dBufA) ? _dBufB : _dBufA;
            ResNetBlockGpu(currentFeat, nextD, bInC, bOutC, h, w, blockPrefix);

            currentFeat = nextD;
            curC = bOutC;
        }

        if (hasUpsample)
        {
            int newH = h * 2;
            int newW = w * 2;
            IntPtr upsampledD = (currentFeat == _dBufA) ? _dBufB : _dBufA;

            LaunchUpsample2x(currentFeat, upsampledD, curC, h, w);

            IntPtr convOutD = (upsampledD == _dBufA) ? _dBufB : _dBufA;
            IntPtr dUpW = GetGpuWeight($"{prefix}.upsample.conv.weight", curC * curC * 9);
            IntPtr dUpB = GetGpuWeight($"{prefix}.upsample.conv.bias", curC);

            LaunchConv3x3(upsampledD, convOutD, curC, curC, newH, newW, dUpW, dUpB);

            h = newH;
            w = newW;
            return convOutD;
        }

        return currentFeat;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_gpu != null)
            {
                FreeGpuBuffers();
                foreach (var kvp in _gpuWeights)
                {
                    if (kvp.Value != IntPtr.Zero) _gpu.FreeDevice(kvp.Value);
                }
                _gpuWeights.Clear();
                _gpu.Dispose();
            }
            _weights.Dispose();
        }
    }
}
