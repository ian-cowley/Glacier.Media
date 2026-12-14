namespace Glacier.Media.Audio.Vocoders;

using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Glacier.Inference.Format;
using Glacier.Inference.Quant;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Configuration parameters for <see cref="VocosVocoder"/> (Siuzdak, ICLR 2024:
/// ConvNeXt1D Fourier-domain neural vocoder with iSTFT synthesis head).
/// </summary>
public sealed class VocosConfig
{
    public int InputChannels { get; set; } = 100;
    public int Dim { get; set; } = 512;
    public int IntermediateDim { get; set; } = 1536;
    public int NumLayers { get; set; } = 8;
    public int KernelSize { get; set; } = 7;
    public int NFft { get; set; } = 1024;
    public int HopLength { get; set; } = 256;
    public int SampleRate { get; set; } = 24000;
    public float LayerNormEps { get; set; } = 1e-6f;
    public float MaxMagnitude { get; set; } = 100.0f;
    public bool AllowHalfPrecisionWeights { get; set; } = true;

    public int FftBins => NFft / 2 + 1;

    /// <summary>
    /// Official <c>charactr/vocos-mel-24khz</c> configuration (100 mels, 512 dim, 8 ConvNeXt blocks, 1024 n_fft, 256 hop).
    /// </summary>
    public static VocosConfig CreateMel24kHz() => new();

    /// <summary>
    /// Infers exact <see cref="VocosConfig"/> dimensions directly from a SafeTensors checkpoint.
    /// </summary>
    public static VocosConfig FromSafetensors(SafetensorsFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        var cfg = new VocosConfig();

        if (file.Tensors.TryGetValue("backbone.embed.weight", out var embedInfo) && embedInfo.Shape.Length >= 3)
        {
            cfg.Dim = checked((int)embedInfo.Shape[0]);
            cfg.InputChannels = checked((int)embedInfo.Shape[1]);
            cfg.KernelSize = checked((int)embedInfo.Shape[2]);
        }

        if (file.Tensors.TryGetValue("backbone.convnext.0.pwconv1.weight", out var pw1) && pw1.Shape.Length >= 2)
        {
            cfg.IntermediateDim = checked((int)pw1.Shape[0]);
            cfg.Dim = checked((int)pw1.Shape[1]);
        }

        int layers = 0;
        while (file.ContainsTensor($"backbone.convnext.{layers}.dwconv.weight"))
            layers++;
        if (layers > 0) cfg.NumLayers = layers;

        if (file.Tensors.TryGetValue("head.out.weight", out var headInfo) && headInfo.Shape.Length >= 2)
        {
            int outDim = checked((int)headInfo.Shape[0]);
            // outDim = nFft + 2 = 2 * (nFft/2 + 1)
            cfg.NFft = Math.Max(2, outDim - 2);
            cfg.HopLength = Math.Max(1, cfg.NFft / 4);
        }

        return cfg;
    }
}

/// <summary>
/// Pure-C# Native AOT Vocos neural vocoder (ICLR 2024): ConvNeXt1D backbone operating in contiguous
/// frame-major layout with AVX-512/AVX2 depthwise 1D convolutions, <see cref="QuantKernels.SgemmNT"/>
/// pointwise MLPs, pooled <see cref="AudioScratchPool"/> buffers, and <see cref="StftProcessor"/> iSTFT synthesis.
/// Supports SafeTensors <c>F32</c>, <c>F16</c>, and <c>BF16</c> checkpoints.
/// </summary>
public sealed unsafe class VocosVocoder : IDisposable
{
    private sealed class ConvNeXtBlock
    {
        // Depthwise weights transposed at load time to [KernelSize, Dim] for contiguous AVX-512 accumulation
        public required float[] DwWeightKMajor;
        public required float[] DwBias;
        public required float[] NormWeight;
        public required float[] NormBias;
        public required float[] Pw1Weight; // [IntermediateDim, Dim]
        public required float[] Pw1Bias;   // [IntermediateDim]
        public required float[] Pw2Weight; // [Dim, IntermediateDim]
        public required float[] Pw2Bias;   // [Dim]
        public required float[]? Gamma;    // Optional layer scale [Dim]
        public required int KernelSize;
    }

    private readonly VocosConfig _config;
    private readonly StftProcessor _stft;

    private readonly float[] _embedWeight; // [Dim, InputChannels, EmbedKernel]
    private readonly float[] _embedBias;   // [Dim]
    private readonly int _embedKernel;
    private readonly float[] _embedNormW;  // [Dim]
    private readonly float[] _embedNormB;  // [Dim]

    private readonly ConvNeXtBlock[] _blocks;

    private readonly float[] _finalNormW;  // [Dim]
    private readonly float[] _finalNormB;  // [Dim]
    private readonly float[] _headWeight;  // [NFft + 2, Dim]
    private readonly float[] _headBias;    // [NFft + 2]

    private bool _disposed;

    public VocosConfig Config => _config;
    public int SampleRate => _config.SampleRate;
    public int InputChannels => _config.InputChannels;
    public int HopLength => _config.HopLength;
    public int NFft => _config.NFft;

    public VocosVocoder(string safetensorsPath, VocosConfig? config = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        if (!File.Exists(safetensorsPath))
            throw new FileNotFoundException($"Vocos SafeTensors weights not found: {safetensorsPath}", safetensorsPath);

        using var file = SafetensorsFile.Open(safetensorsPath);
        _config = config ?? VocosConfig.FromSafetensors(file);
        bool allowHalf = _config.AllowHalfPrecisionWeights;

        _embedWeight = KittenSafetensorsLoader.LoadFloatArray(file, "backbone.embed.weight", allowHalfPrecision: allowHalf);
        _embedBias = KittenSafetensorsLoader.LoadFloatArray(file, "backbone.embed.bias", allowHalfPrecision: allowHalf);
        var embedShape = file.Tensors["backbone.embed.weight"].Shape;
        _embedKernel = embedShape.Length >= 3 ? checked((int)embedShape[2]) : _config.KernelSize;

        _embedNormW = KittenSafetensorsLoader.LoadFloatArray(file, "backbone.norm.weight", allowHalfPrecision: allowHalf);
        _embedNormB = KittenSafetensorsLoader.LoadFloatArray(file, "backbone.norm.bias", allowHalfPrecision: allowHalf);

        int dim = _config.Dim;
        _blocks = new ConvNeXtBlock[_config.NumLayers];
        for (int i = 0; i < _config.NumLayers; i++)
        {
            string pfx = $"backbone.convnext.{i}";
            float[] dwRaw = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.dwconv.weight", allowHalfPrecision: allowHalf);
            var dwShape = file.Tensors[$"{pfx}.dwconv.weight"].Shape;
            int k = dwShape.Length >= 3 ? checked((int)dwShape[2]) : _config.KernelSize;

            // Transpose [Dim, 1, K] -> [K, Dim] once so hot depthwise convolution is pure contiguous AVX-512 FMA
            float[] dwKMajor = new float[k * dim];
            for (int c = 0; c < dim; c++)
            {
                for (int ki = 0; ki < k; ki++)
                    dwKMajor[ki * dim + c] = dwRaw[c * k + ki];
            }

            float[]? gamma = file.ContainsTensor($"{pfx}.gamma")
                ? KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.gamma", expectedElementCount: dim, allowHalfPrecision: allowHalf)
                : null;

            _blocks[i] = new ConvNeXtBlock
            {
                DwWeightKMajor = dwKMajor,
                DwBias = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.dwconv.bias", expectedElementCount: dim, allowHalfPrecision: allowHalf),
                NormWeight = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.norm.weight", expectedElementCount: dim, allowHalfPrecision: allowHalf),
                NormBias = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.norm.bias", expectedElementCount: dim, allowHalfPrecision: allowHalf),
                Pw1Weight = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.pwconv1.weight", allowHalfPrecision: allowHalf),
                Pw1Bias = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.pwconv1.bias", allowHalfPrecision: allowHalf),
                Pw2Weight = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.pwconv2.weight", allowHalfPrecision: allowHalf),
                Pw2Bias = KittenSafetensorsLoader.LoadFloatArray(file, $"{pfx}.pwconv2.bias", allowHalfPrecision: allowHalf),
                Gamma = gamma,
                KernelSize = k
            };
        }

        _finalNormW = KittenSafetensorsLoader.LoadFloatArray(file, "backbone.final_layer_norm.weight", expectedElementCount: dim, allowHalfPrecision: allowHalf);
        _finalNormB = KittenSafetensorsLoader.LoadFloatArray(file, "backbone.final_layer_norm.bias", expectedElementCount: dim, allowHalfPrecision: allowHalf);
        _headWeight = KittenSafetensorsLoader.LoadFloatArray(file, "head.out.weight", allowHalfPrecision: allowHalf);
        _headBias = KittenSafetensorsLoader.LoadFloatArray(file, "head.out.bias", allowHalfPrecision: allowHalf);

        _stft = new StftProcessor(_config.NFft, _config.HopLength, _config.NFft, centerPad: true, periodicHann: true);
    }

    /// <summary>
    /// Synthesizes a mono PCM waveform from a channel-first mel spectrogram <c>[InputChannels, numFrames]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] Synthesize(ReadOnlySpan<float> melChannelFirst, int numFrames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (numFrames <= 0) return Array.Empty<float>();
        if (melChannelFirst.Length < checked(_config.InputChannels * numFrames))
            throw new ArgumentException($"Mel input length ({melChannelFirst.Length}) < InputChannels ({_config.InputChannels}) * numFrames ({numFrames}).", nameof(melChannelFirst));

        int dim = _config.Dim;
        int interDim = _config.IntermediateDim;
        int nBins = _config.FftBins;
        int headOutDim = nBins * 2;
        float eps = _config.LayerNormEps;

        // 1. Stem Conv1D: [InputChannels, T] -> [Dim, T], then transpose once to frame-major [T, Dim]
        using var stemChBuf = AudioScratchPool.Rent(dim * numFrames);
        KittenTensorOps.Conv1D(
            melChannelFirst,
            _embedWeight,
            _embedBias,
            stemChBuf.Span,
            _config.InputChannels,
            dim,
            numFrames,
            _embedKernel,
            padding: _embedKernel / 2);

        using var xBuf = AudioScratchPool.Rent(numFrames * dim);
        using var dwBuf = AudioScratchPool.Rent(numFrames * dim);
        using var midBuf = AudioScratchPool.Rent(numFrames * interDim);
        using var pw2Buf = AudioScratchPool.Rent(numFrames * dim);

        Span<float> x = xBuf.Span;
        TransposeChannelToFrameMajor(stemChBuf.ReadOnlySpan, x, dim, numFrames);

        // Stem LayerNorm over Dim
        KittenTensorOps.LayerNorm(x, _embedNormW, _embedNormB, x, numFrames, dim, eps);

        // 2. ConvNeXt1D backbone entirely in contiguous frame-major [T, Dim] layout (zero intermediate transposes!)
        Span<float> dw = dwBuf.Span;
        Span<float> mid = midBuf.Span;
        Span<float> pw2 = pw2Buf.Span;

        for (int b = 0; b < _blocks.Length; b++)
        {
            var blk = _blocks[b];
            DepthwiseConv1DFrameMajor(x, blk.DwWeightKMajor, blk.DwBias, dw, numFrames, dim, blk.KernelSize);
            KittenTensorOps.LayerNorm(dw, blk.NormWeight, blk.NormBias, dw, numFrames, dim, eps);

            // Pointwise MLP: Dim -> IntermediateDim (GELU) -> Dim via cache-blocked SgemmNT
            KittenTensorOps.BatchLinear(dw, blk.Pw1Weight, blk.Pw1Bias, mid, numFrames, dim, interDim);
            SimdAudioMath.GeluInPlace(mid);
            KittenTensorOps.BatchLinear(mid, blk.Pw2Weight, blk.Pw2Bias, pw2, numFrames, interDim, dim);

            AddResidualWithOptionalGamma(x, pw2, blk.Gamma, numFrames, dim);
        }

        // 3. Final LayerNorm + ISTFT Head linear projection: [T, Dim] -> [T, 2 * FftBins]
        KittenTensorOps.LayerNorm(x, _finalNormW, _finalNormB, x, numFrames, dim, eps);

        using var headOutBuf = AudioScratchPool.Rent(numFrames * headOutDim);
        KittenTensorOps.BatchLinear(x, _headWeight, _headBias, headOutBuf.Span, numFrames, dim, headOutDim);

        // 4. Magnitude/Phase -> Complex spectrum [T, FftBins]
        using var specRealBuf = AudioScratchPool.Rent(numFrames * nBins);
        using var specImagBuf = AudioScratchPool.Rent(numFrames * nBins);
        Span<float> headOut = headOutBuf.Span;
        Span<float> specReal = specRealBuf.Span;
        Span<float> specImag = specImagBuf.Span;
        float maxMag = _config.MaxMagnitude;

        for (int t = 0; t < numFrames; t++)
        {
            int srcBase = t * headOutDim;
            int dstBase = t * nBins;
            for (int k = 0; k < nBins; k++)
            {
                float logMag = Math.Clamp(headOut[srcBase + k], -20.0f, 10.0f);
                float mag = MathF.Min(MathF.Exp(logMag), maxMag);
                float phase = headOut[srcBase + nBins + k];
                (float sinP, float cosP) = MathF.SinCos(phase);
                specReal[dstBase + k] = mag * cosP;
                specImag[dstBase + k] = mag * sinP;
            }
        }

        // 5. Overlap-add Inverse STFT via StftProcessor -> bounded finite PCM waveform
        int expectedLen = Math.Max(_config.HopLength, (numFrames - 1) * _config.HopLength);
        float[] waveform = _stft.Inverse(specReal, specImag, numFrames, expectedLength: expectedLen);
        ClampSanitizeWaveform(waveform);
        return waveform;
    }

    /// <summary>
    /// Synthesizes a mono PCM waveform from a frame-major mel spectrogram <c>[numFrames, InputChannels]</c>.
    /// </summary>
    public float[] SynthesizeFrameMajor(ReadOnlySpan<float> melFrameMajor, int numFrames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (numFrames <= 0) return Array.Empty<float>();
        int ch = _config.InputChannels;
        if (melFrameMajor.Length < checked(ch * numFrames))
            throw new ArgumentException($"Mel input length ({melFrameMajor.Length}) < numFrames ({numFrames}) * InputChannels ({ch}).", nameof(melFrameMajor));

        using var chFirst = AudioScratchPool.Rent(ch * numFrames);
        Span<float> dst = chFirst.Span;
        for (int t = 0; t < numFrames; t++)
        {
            int srcRow = t * ch;
            for (int c = 0; c < ch; c++)
                dst[c * numFrames + t] = melFrameMajor[srcRow + c];
        }
        return Synthesize(dst, numFrames);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposeChannelToFrameMajor(ReadOnlySpan<float> srcChFirst, Span<float> dstFrameMajor, int channels, int frames)
    {
        const int Block = 16;
        fixed (float* pSrc = srcChFirst, pDst = dstFrameMajor)
        {
            for (int t0 = 0; t0 < frames; t0 += Block)
            {
                int tMax = Math.Min(t0 + Block, frames);
                for (int c0 = 0; c0 < channels; c0 += Block)
                {
                    int cMax = Math.Min(c0 + Block, channels);
                    for (int t = t0; t < tMax; t++)
                    {
                        float* dstRow = pDst + (nint)t * channels;
                        for (int c = c0; c < cMax; c++)
                            dstRow[c] = pSrc[(nint)c * frames + t];
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DepthwiseConv1DFrameMajor(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weightKMajor,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int frames,
        int dim,
        int kernelSize)
    {
        int pad = kernelSize / 2;
        fixed (float* pIn = input, pW = weightKMajor, pB = bias, pOut = output)
        {
            for (int t = 0; t < frames; t++)
            {
                float* dstRow = pOut + (nint)t * dim;
                Buffer.MemoryCopy(pB, dstRow, (long)dim * sizeof(float), (long)dim * sizeof(float));

                for (int k = 0; k < kernelSize; k++)
                {
                    int srcT = t + k - pad;
                    if ((uint)srcT >= (uint)frames) continue;

                    float* srcRow = pIn + (nint)srcT * dim;
                    float* wRow = pW + (nint)k * dim;

                    int c = 0;
                    if (Vector512.IsHardwareAccelerated && dim >= 16)
                    {
                        for (; c <= dim - 16; c += 16)
                        {
                            var acc = Vector512.FusedMultiplyAdd(
                                Vector512.Load(srcRow + c),
                                Vector512.Load(wRow + c),
                                Vector512.Load(dstRow + c));
                            acc.Store(dstRow + c);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated && c <= dim - 8)
                    {
                        for (; c <= dim - 8; c += 8)
                        {
                            var acc = Vector256.FusedMultiplyAdd(
                                Vector256.Load(srcRow + c),
                                Vector256.Load(wRow + c),
                                Vector256.Load(dstRow + c));
                            acc.Store(dstRow + c);
                        }
                    }
                    for (; c < dim; c++)
                        dstRow[c] += srcRow[c] * wRow[c];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddResidualWithOptionalGamma(
        Span<float> x,
        ReadOnlySpan<float> delta,
        float[]? gamma,
        int frames,
        int dim)
    {
        if (gamma == null)
        {
            SimdAudioMath.AddInPlace(x, delta);
            return;
        }

        fixed (float* pX = x, pD = delta, pG = gamma)
        {
            for (int t = 0; t < frames; t++)
            {
                float* xRow = pX + (nint)t * dim;
                float* dRow = pD + (nint)t * dim;
                int c = 0;
                if (Vector512.IsHardwareAccelerated && dim >= 16)
                {
                    for (; c <= dim - 16; c += 16)
                        Vector512.FusedMultiplyAdd(Vector512.Load(dRow + c), Vector512.Load(pG + c), Vector512.Load(xRow + c)).Store(xRow + c);
                }
                if (Vector256.IsHardwareAccelerated && c <= dim - 8)
                {
                    for (; c <= dim - 8; c += 8)
                        Vector256.FusedMultiplyAdd(Vector256.Load(dRow + c), Vector256.Load(pG + c), Vector256.Load(xRow + c)).Store(xRow + c);
                }
                for (; c < dim; c++)
                    xRow[c] += dRow[c] * pG[c];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ClampSanitizeWaveform(Span<float> waveform)
    {
        for (int i = 0; i < waveform.Length; i++)
        {
            float v = waveform[i];
            if (!float.IsFinite(v)) waveform[i] = 0.0f;
            else if (v > 1.0f) waveform[i] = 1.0f;
            else if (v < -1.0f) waveform[i] = -1.0f;
        }
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
