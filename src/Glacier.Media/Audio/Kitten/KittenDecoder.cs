namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Generic;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Unified StyleTTS 2 / KittenTTS / Kokoro-82M Decoder and iSTFTNet HiFi-GAN Generator module.
/// Converts acoustic features, pitch (F0), noise energy (N), and voice style into 24 kHz PCM waveform
/// with shape-driven topology, zero-LOH pooled scratch buffers, and AVX-512/AVX2 vectorized Snake activation.
/// </summary>
public sealed class KittenDecoder
{
    private readonly float[] _asrResWeight; // [AsrResCh, AsrInCh, 1]
    private readonly float[] _asrResBias;   // [AsrResCh]
    private readonly int _asrInCh;
    private readonly int _asrResCh;
    private readonly int _styleHalf;

    private readonly float[] _f0ConvWeight; // [1, 1, 3]
    private readonly float[] _f0ConvBias;   // [1]

    private readonly float[] _nConvWeight;  // [1, 1, 3]
    private readonly float[] _nConvBias;    // [1]

    private readonly EncodeBlock _encode;
    private readonly DecodeBlock[] _decodeBlocks;
    private readonly Generator _generator;

    public KittenDecoder(SafetensorsFile file, KittenConfig config)
    {
        bool allowHalf = config.AllowHalfPrecisionWeights;

        _asrResWeight = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, "decoder.asr_res.0", allowHalf);
        _asrResBias = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.asr_res.0.bias", allowHalfPrecision: allowHalf);
        var asrShape = KittenSafetensorsLoader.GetWeightShape(file, "decoder.asr_res.0");
        _asrResCh = checked((int)asrShape[0]);
        _asrInCh = checked((int)asrShape[1]);

        _f0ConvWeight = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, "decoder.F0_conv", allowHalf);
        _f0ConvBias = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.F0_conv.bias", allowHalfPrecision: allowHalf);

        _nConvWeight = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, "decoder.N_conv", allowHalf);
        _nConvBias = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.N_conv.bias", allowHalfPrecision: allowHalf);

        var encNormShape = KittenSafetensorsLoader.GetWeightShape(file, "decoder.encode.norm1.fc");
        _styleHalf = checked((int)encNormShape[1]);

        _encode = new EncodeBlock(file, "decoder.encode", _styleHalf, allowHalf);

        var decList = new List<DecodeBlock>();
        for (int i = 0; i < 16; i++)
        {
            string prefix = $"decoder.decode.{i}";
            if (!file.ContainsTensor($"{prefix}.conv1.weight") && !file.ContainsTensor($"{prefix}.conv1.weight_v"))
                break;
            bool isUpsample = file.ContainsTensor($"{prefix}.pool.weight") || file.ContainsTensor($"{prefix}.pool.weight_v");
            decList.Add(new DecodeBlock(file, prefix, _styleHalf, isUpsample, allowHalf));
        }

        if (decList.Count == 0)
            throw new KeyNotFoundException("No 'decoder.decode.0' blocks found in Safetensors file.");
        _decodeBlocks = decList.ToArray();

        _generator = new Generator(file, config, _styleHalf, allowHalf);
    }

    /// <summary>
    /// Executes Decoder and iSTFTNet Generator pipeline, returning 24 kHz float audio samples.
    /// </summary>
    public float[] Forward(
        ReadOnlySpan<float> sharedLstmOut, // [AsrInCh, T]
        ReadOnlySpan<float> asrFeatures,   // [AsrInCh, T]
        ReadOnlySpan<float> f0,            // [1, 2T]
        ReadOnlySpan<float> nAmp,          // [1, 2T]
        ReadOnlySpan<float> style,         // [2 * StyleHalf]
        float energyScale = 1.0f)
    {
        var styleHalf = style.Slice(0, _styleHalf);
        int t2 = f0.Length;
        int t = t2 / 2;
        if (t == 0) return Array.Empty<float>();

        using var asrBuf = AudioScratchPool.Rent(_asrResCh * t);
        KittenTensorOps.Conv1D(asrFeatures, _asrResWeight, _asrResBias, asrBuf.Span, _asrInCh, _asrResCh, t, 1, padding: 0);

        using var f0DownBuf = AudioScratchPool.Rent(t);
        KittenTensorOps.Conv1D(f0, _f0ConvWeight, _f0ConvBias, f0DownBuf.Span, 1, 1, t2, 3, padding: 1, stride: 2);

        using var nDownBuf = AudioScratchPool.Rent(t);
        KittenTensorOps.Conv1D(nAmp, _nConvWeight, _nConvBias, nDownBuf.Span, 1, 1, t2, 3, padding: 1, stride: 2);

        int tAligned = Math.Min(t, Math.Min(f0DownBuf.Length, nDownBuf.Length));
        int encInCh = _asrInCh + 2;

        using var encInBuf = AudioScratchPool.Rent(encInCh * tAligned);
        Span<float> encIn = encInBuf.Span;
        Span<float> f0Down = f0DownBuf.Span;
        Span<float> nDown = nDownBuf.Span;
        for (int i = 0; i < tAligned; i++)
        {
            for (int c = 0; c < _asrInCh; c++) encIn[c * tAligned + i] = sharedLstmOut[c * t + i];
            encIn[_asrInCh * tAligned + i] = f0Down[i];
            encIn[(_asrInCh + 1) * tAligned + i] = nDown[i];
        }

        // EncodeBlock output pooled
        int curCh = _encode.OutChannels;
        int curT = tAligned;
        using var hInitBuf = AudioScratchPool.Rent(curCh * curT);
        _encode.Forward(encIn, styleHalf, hInitBuf.Span, curT);

        // Ping-pong decode buffers across decode blocks (last block upsamples curT -> 2 * curT)
        int maxDecodeCh = curCh;
        int maxDecodeT = curT;
        for (int b = 0; b < _decodeBlocks.Length; b++)
        {
            if (_decodeBlocks[b].OutChannels > maxDecodeCh) maxDecodeCh = _decodeBlocks[b].OutChannels;
            if (_decodeBlocks[b].IsUpsample) maxDecodeT *= 2;
        }

        using var hBufA = AudioScratchPool.Rent(maxDecodeCh * maxDecodeT);
        using var hBufB = AudioScratchPool.Rent(maxDecodeCh * maxDecodeT);
        hInitBuf.ReadOnlySpan.CopyTo(hBufA.Span.Slice(0, curCh * curT));

        bool useA = true;
        Span<float> asrSpan = asrBuf.Span;

        for (int b = 0; b < _decodeBlocks.Length; b++)
        {
            var blk = _decodeBlocks[b];
            ReadOnlySpan<float> hCur = (useA ? hBufA.ReadOnlySpan : hBufB.ReadOnlySpan).Slice(0, curCh * curT);

            int decInCh = curCh + _asrResCh + 2;
            using var decInBuf = AudioScratchPool.Rent(decInCh * curT);
            Span<float> decIn = decInBuf.Span;
            for (int i = 0; i < curT; i++)
            {
                int asrIdx = Math.Min(i, tAligned - 1);
                for (int c = 0; c < curCh; c++) decIn[c * curT + i] = hCur[c * curT + i];
                for (int c = 0; c < _asrResCh; c++) decIn[(curCh + c) * curT + i] = asrSpan[c * tAligned + asrIdx];
                decIn[(curCh + _asrResCh) * curT + i] = f0Down[asrIdx];
                decIn[(curCh + _asrResCh + 1) * curT + i] = nDown[asrIdx];
            }

            int nextT = blk.IsUpsample ? curT * 2 : curT;
            int nextCh = blk.OutChannels;
            Span<float> hNext = (useA ? hBufB.Span : hBufA.Span).Slice(0, nextCh * nextT);
            blk.Forward(decIn, styleHalf, hNext, curT);

            curCh = nextCh;
            curT = nextT;
            useA = !useA;
        }

        ReadOnlySpan<float> hFinal = (useA ? hBufA.ReadOnlySpan : hBufB.ReadOnlySpan).Slice(0, curCh * curT);
        using var f0GenBuf = AudioScratchPool.Rent(curT);
        KittenPredictor.NearestUpsample1D(f0, f0GenBuf.Span, 1, t2, curT);

        return _generator.Forward(hFinal, f0GenBuf.ReadOnlySpan, styleHalf, curT, energyScale);
    }

    private sealed class EncodeBlock
    {
        public int InChannels { get; }
        public int OutChannels { get; }

        private readonly float[] _conv1x1W;
        private readonly KittenPredictor.AdaInLayer _norm1;
        private readonly float[] _conv1W;
        private readonly float[] _conv1B;
        private readonly KittenPredictor.AdaInLayer _norm2;
        private readonly float[] _conv2W;
        private readonly float[] _conv2B;

        public EncodeBlock(SafetensorsFile file, string prefix, int styleHalf, bool allowHalf)
        {
            var c1Shape = KittenSafetensorsLoader.GetWeightShape(file, $"{prefix}.conv1");
            OutChannels = checked((int)c1Shape[0]);
            InChannels = checked((int)c1Shape[1]);

            _conv1x1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.conv1x1", allowHalf);
            _norm1 = new KittenPredictor.AdaInLayer(file, $"{prefix}.norm1", styleHalf, InChannels, allowHalf);
            _conv1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.conv1", allowHalf);
            _conv1B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.conv1.bias", allowHalfPrecision: allowHalf);
            _norm2 = new KittenPredictor.AdaInLayer(file, $"{prefix}.norm2", styleHalf, OutChannels, allowHalf);
            _conv2W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.conv2", allowHalf);
            _conv2B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.conv2.bias", allowHalfPrecision: allowHalf);
        }

        public void Forward(ReadOnlySpan<float> input, ReadOnlySpan<float> styleHalf, Span<float> output, int t)
        {
            float invSqrt2 = 1.0f / MathF.Sqrt(2.0f);

            using var skipBuf = AudioScratchPool.Rent(OutChannels * t);
            using var n1Buf = AudioScratchPool.Rent(InChannels * t);
            using var c1Buf = AudioScratchPool.Rent(OutChannels * t);
            using var n2Buf = AudioScratchPool.Rent(OutChannels * t);

            KittenTensorOps.Conv1D(input, _conv1x1W, ReadOnlySpan<float>.Empty, skipBuf.Span, InChannels, OutChannels, t, 1, padding: 0);

            _norm1.Forward(input, styleHalf, n1Buf.Span, InChannels, t);
            KittenTensorOps.LeakyRelu(n1Buf.Span, 0.2f);
            KittenTensorOps.Conv1D(n1Buf.ReadOnlySpan, _conv1W, _conv1B, c1Buf.Span, InChannels, OutChannels, t, 3, padding: 1);

            _norm2.Forward(c1Buf.ReadOnlySpan, styleHalf, n2Buf.Span, OutChannels, t);
            KittenTensorOps.LeakyRelu(n2Buf.Span, 0.2f);
            KittenTensorOps.Conv1D(n2Buf.ReadOnlySpan, _conv2W, _conv2B, c1Buf.Span, OutChannels, OutChannels, t, 3, padding: 1);

            SimdAudioMath.AddScaled(skipBuf.ReadOnlySpan, c1Buf.ReadOnlySpan, output, invSqrt2);
        }
    }

    private sealed class DecodeBlock
    {
        public int InChannels { get; }
        public int OutChannels { get; }
        public bool IsUpsample { get; }

        private readonly float[] _conv1x1W;
        private readonly KittenPredictor.AdaInLayer _norm1;
        private readonly float[] _conv1W;
        private readonly float[] _conv1B;
        private readonly KittenPredictor.AdaInLayer _norm2;
        private readonly float[] _conv2W;
        private readonly float[] _conv2B;
        private readonly float[]? _poolW;
        private readonly float[]? _poolB;

        public DecodeBlock(SafetensorsFile file, string prefix, int styleHalf, bool isUpsample, bool allowHalf)
        {
            IsUpsample = isUpsample;
            var c1Shape = KittenSafetensorsLoader.GetWeightShape(file, $"{prefix}.conv1");
            OutChannels = checked((int)c1Shape[0]);
            InChannels = checked((int)c1Shape[1]);

            _conv1x1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.conv1x1", allowHalf);
            _norm1 = new KittenPredictor.AdaInLayer(file, $"{prefix}.norm1", styleHalf, InChannels, allowHalf);
            _conv1W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.conv1", allowHalf);
            _conv1B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.conv1.bias", allowHalfPrecision: allowHalf);
            _norm2 = new KittenPredictor.AdaInLayer(file, $"{prefix}.norm2", styleHalf, OutChannels, allowHalf);
            _conv2W = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.conv2", allowHalf);
            _conv2B = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.conv2.bias", allowHalfPrecision: allowHalf);

            if (isUpsample)
            {
                _poolW = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.pool", allowHalf);
                _poolB = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.pool.bias", allowHalfPrecision: allowHalf);
            }
        }

        public void Forward(ReadOnlySpan<float> input, ReadOnlySpan<float> styleHalf, Span<float> output, int t)
        {
            float invSqrt2 = 1.0f / MathF.Sqrt(2.0f);

            if (IsUpsample)
            {
                int t2 = t * 2;
                using var xUpBuf = AudioScratchPool.Rent(InChannels * t2);
                using var skipBuf = AudioScratchPool.Rent(OutChannels * t2);
                using var n1Buf = AudioScratchPool.Rent(InChannels * t);
                using var c1Buf = AudioScratchPool.Rent(OutChannels * t2);
                using var n2Buf = AudioScratchPool.Rent(OutChannels * t2);

                KittenPredictor.NearestUpsample1D(input, xUpBuf.Span, InChannels, t, t2);
                KittenTensorOps.Conv1D(xUpBuf.ReadOnlySpan, _conv1x1W, ReadOnlySpan<float>.Empty, skipBuf.Span, InChannels, OutChannels, t2, 1, padding: 0);

                _norm1.Forward(input, styleHalf, n1Buf.Span, InChannels, t);
                KittenTensorOps.LeakyRelu(n1Buf.Span, 0.2f);
                KittenPredictor.DepthwiseConvTranspose1D(n1Buf.ReadOnlySpan, _poolW!, _poolB!, xUpBuf.Span, InChannels, t, stride: 2, padding: 1, outputPadding: 1, kernelSize: 3);

                KittenTensorOps.Conv1D(xUpBuf.ReadOnlySpan, _conv1W, _conv1B, c1Buf.Span, InChannels, OutChannels, t2, 3, padding: 1);
                _norm2.Forward(c1Buf.ReadOnlySpan, styleHalf, n2Buf.Span, OutChannels, t2);
                KittenTensorOps.LeakyRelu(n2Buf.Span, 0.2f);
                KittenTensorOps.Conv1D(n2Buf.ReadOnlySpan, _conv2W, _conv2B, c1Buf.Span, OutChannels, OutChannels, t2, 3, padding: 1);

                SimdAudioMath.AddScaled(skipBuf.ReadOnlySpan, c1Buf.ReadOnlySpan, output, invSqrt2);
            }
            else
            {
                using var skipBuf = AudioScratchPool.Rent(OutChannels * t);
                using var n1Buf = AudioScratchPool.Rent(InChannels * t);
                using var c1Buf = AudioScratchPool.Rent(OutChannels * t);
                using var n2Buf = AudioScratchPool.Rent(OutChannels * t);

                KittenTensorOps.Conv1D(input, _conv1x1W, ReadOnlySpan<float>.Empty, skipBuf.Span, InChannels, OutChannels, t, 1, padding: 0);
                _norm1.Forward(input, styleHalf, n1Buf.Span, InChannels, t);
                KittenTensorOps.LeakyRelu(n1Buf.Span, 0.2f);
                KittenTensorOps.Conv1D(n1Buf.ReadOnlySpan, _conv1W, _conv1B, c1Buf.Span, InChannels, OutChannels, t, 3, padding: 1);
                _norm2.Forward(c1Buf.ReadOnlySpan, styleHalf, n2Buf.Span, OutChannels, t);
                KittenTensorOps.LeakyRelu(n2Buf.Span, 0.2f);
                KittenTensorOps.Conv1D(n2Buf.ReadOnlySpan, _conv2W, _conv2B, c1Buf.Span, OutChannels, OutChannels, t, 3, padding: 1);

                SimdAudioMath.AddScaled(skipBuf.ReadOnlySpan, c1Buf.ReadOnlySpan, output, invSqrt2);
            }
        }
    }

    private sealed class Generator
    {
        private sealed class UpsampleStage
        {
            public required int InCh;
            public required int OutCh;
            public required int KernelSize;
            public required int Stride;
            public required int Padding;
            public required float[] UpsW;
            public required float[] UpsB;
            public required float[] NoiseConvW;
            public required float[] NoiseConvB;
            public required int NoiseConvK;
            public required int NoiseConvStride;
            public required int NoiseConvPad;
            public required AdaInResBlock NoiseRes;
            public required AdaInResBlock[] ResBlocks;
        }

        private readonly UpsampleStage[] _stages;
        private readonly float[] _convPostW;
        private readonly float[] _convPostB;
        private readonly int _postInCh;
        private readonly int _postOutCh;
        private readonly int _postKernel;

        private readonly float[] _mSourceW; // [1, HarmonicCount]
        private readonly float[] _mSourceB; // [1]
        private readonly int _harmonicCount;

        private readonly float[] _stftFwdReal; // [StftBins, 1, IstftNFft]
        private readonly float[] _stftFwdImag;
        private readonly float[] _stftBwdReal;
        private readonly float[] _stftBwdImag;
        private readonly int _stftBins;
        private readonly int _istftNFft;
        private readonly int _istftHop;
        private readonly int _sampleRate;

        public Generator(SafetensorsFile file, KittenConfig cfg, int styleHalf, bool allowHalf)
        {
            _sampleRate = cfg.SampleRate;
            _istftHop = cfg.IstftHopSize > 0 ? cfg.IstftHopSize : 5;

            // Load STFT filterbank first to infer n_fft & stftBins (or synthesize Hann DFT filterbank for PyTorch Kokoro checkpoints)
            if (file.ContainsTensor("decoder.generator.stft.weight_forward_real"))
            {
                _stftFwdReal = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.generator.stft.weight_forward_real", allowHalfPrecision: allowHalf);
                _stftFwdImag = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.generator.stft.weight_forward_imag", allowHalfPrecision: allowHalf);
                _stftBwdReal = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.generator.stft.weight_backward_real", allowHalfPrecision: allowHalf);
                _stftBwdImag = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.generator.stft.weight_backward_imag", allowHalfPrecision: allowHalf);
                var stftShape = file.Tensors["decoder.generator.stft.weight_forward_real"].Shape;
                _stftBins = checked((int)stftShape[0]);
                _istftNFft = checked((int)stftShape[2]);
            }
            else
            {
                _istftNFft = cfg.IstftNFft > 0 ? cfg.IstftNFft : 20;
                _stftBins = _istftNFft / 2 + 1;
                BuildDefaultStftFilterbanks(_istftNFft, _stftBins, out _stftFwdReal, out _stftFwdImag, out _stftBwdReal, out _stftBwdImag);
            }

            _mSourceW = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, "decoder.generator.m_source.l_linear", allowHalf);
            _mSourceB = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.generator.m_source.l_linear.bias", allowHalfPrecision: allowHalf);
            _harmonicCount = _mSourceW.Length;

            _convPostW = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, "decoder.generator.conv_post", allowHalf);
            _convPostB = KittenSafetensorsLoader.LoadFloatArray(file, "decoder.generator.conv_post.bias", allowHalfPrecision: allowHalf);
            var postShape = KittenSafetensorsLoader.GetWeightShape(file, "decoder.generator.conv_post");
            _postOutCh = checked((int)postShape[0]);
            _postInCh = checked((int)postShape[1]);
            _postKernel = checked((int)postShape[2]);

            // Auto-count upsample stages and resblocks
            int numStages = 0;
            while (file.ContainsTensor($"decoder.generator.ups.{numStages}.weight") || file.ContainsTensor($"decoder.generator.ups.{numStages}.weight_v"))
                numStages++;
            if (numStages == 0)
                throw new KeyNotFoundException("No 'decoder.generator.ups.0' tensors found in Safetensors file.");

            int totalResBlocks = 0;
            while (file.ContainsTensor($"decoder.generator.resblocks.{totalResBlocks}.convs1.0.weight")
                || file.ContainsTensor($"decoder.generator.resblocks.{totalResBlocks}.convs1.0.weight_v"))
            {
                totalResBlocks++;
            }
            int resPerStage = Math.Max(1, totalResBlocks / numStages);

            _stages = new UpsampleStage[numStages];
            for (int s = 0; s < numStages; s++)
            {
                var upsShape = KittenSafetensorsLoader.GetWeightShape(file, $"decoder.generator.ups.{s}");
                int inCh = checked((int)upsShape[0]);
                int outCh = checked((int)upsShape[1]);
                int kSize = checked((int)upsShape[2]);
                int stride = s < cfg.GeneratorUpsampleRates.Length ? cfg.GeneratorUpsampleRates[s] : Math.Max(1, kSize / 2);
                int pad = (kSize - stride) / 2;

                var ncShape = KittenSafetensorsLoader.GetWeightShape(file, $"decoder.generator.noise_convs.{s}");
                int ncK = checked((int)ncShape[2]);
                int ncStride = 1;
                for (int later = s + 1; later < numStages; later++)
                {
                    int laterStride = later < cfg.GeneratorUpsampleRates.Length
                        ? cfg.GeneratorUpsampleRates[later]
                        : Math.Max(1, checked((int)KittenSafetensorsLoader.GetWeightShape(file, $"decoder.generator.ups.{later}")[2]) / 2);
                    ncStride *= laterStride;
                }
                int ncPad = ncK > 1 ? (ncK - ncStride) / 2 : 0;

                var nrShape = KittenSafetensorsLoader.GetWeightShape(file, $"decoder.generator.noise_res.{s}.convs1.0");
                int nrK = checked((int)nrShape[2]);

                var rbs = new AdaInResBlock[resPerStage];
                for (int r = 0; r < resPerStage; r++)
                {
                    int rbIdx = s * resPerStage + r;
                    var rbShape = KittenSafetensorsLoader.GetWeightShape(file, $"decoder.generator.resblocks.{rbIdx}.convs1.0");
                    int rbK = checked((int)rbShape[2]);
                    int[] dils = r < cfg.ResBlockDilations.Length ? cfg.ResBlockDilations[r] : [1, 3, 5];
                    rbs[r] = new AdaInResBlock(file, $"decoder.generator.resblocks.{rbIdx}", outCh, rbK, styleHalf, dils, allowHalf);
                }

                _stages[s] = new UpsampleStage
                {
                    InCh = inCh,
                    OutCh = outCh,
                    KernelSize = kSize,
                    Stride = stride,
                    Padding = pad,
                    UpsW = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"decoder.generator.ups.{s}", allowHalf),
                    UpsB = KittenSafetensorsLoader.LoadFloatArray(file, $"decoder.generator.ups.{s}.bias", allowHalfPrecision: allowHalf),
                    NoiseConvW = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"decoder.generator.noise_convs.{s}", allowHalf),
                    NoiseConvB = KittenSafetensorsLoader.LoadFloatArray(file, $"decoder.generator.noise_convs.{s}.bias", allowHalfPrecision: allowHalf),
                    NoiseConvK = ncK,
                    NoiseConvStride = ncStride,
                    NoiseConvPad = ncPad,
                    NoiseRes = new AdaInResBlock(file, $"decoder.generator.noise_res.{s}", outCh, nrK, styleHalf, [1, 3, 5], allowHalf),
                    ResBlocks = rbs
                };
            }
        }

        public float[] Forward(ReadOnlySpan<float> x, ReadOnlySpan<float> f0, ReadOnlySpan<float> styleHalf, int t, float energyScale)
        {
            int totalUpsample = _istftHop;
            for (int s = 0; s < _stages.Length; s++) totalUpsample *= _stages[s].Stride;

            // 1. Harmonic Source at audio rate
            int harmonicAudioT = t * totalUpsample;
            using var f0AudioBuf = AudioScratchPool.Rent(harmonicAudioT);
            KittenPredictor.NearestUpsample1D(f0, f0AudioBuf.Span, 1, t, harmonicAudioT);

            using var harmonicSrcBuf = AudioScratchPool.Rent(harmonicAudioT);
            ComputeHarmonicSource(f0AudioBuf.ReadOnlySpan, harmonicSrcBuf.Span, _sampleRate);

            // 2. Forward STFT analysis on harmonic source -> [2 * stftBins, tStft]
            int padHalf = _istftNFft / 2;
            int tStft = (harmonicAudioT + 2 * padHalf - _istftNFft) / _istftHop + 1;
            int stftCh = _stftBins * 2;
            using var noiseStftBuf = AudioScratchPool.Rent(stftCh * tStft);
            StftForwardAnalysis(harmonicSrcBuf.ReadOnlySpan, noiseStftBuf.Span, tStft);

            // 3. Multi-stage upsampling + noise injection + parallel AdaIN Snake ResBlocks (all pooled!)
            int curCh = _stages[0].InCh;
            int curT = t;
            using var curBufInit = AudioScratchPool.Rent(curCh * curT);
            x.Slice(0, curCh * curT).CopyTo(curBufInit.Span);

            // Track maximum stage buffer size across all stages for reuse
            int maxStageElems = curCh * curT;
            int simT = curT;
            for (int s = 0; s < _stages.Length; s++)
            {
                simT = (simT - 1) * _stages[s].Stride + _stages[s].KernelSize - 2 * _stages[s].Padding;
                int paddedT = (s == _stages.Length - 1) ? simT + 1 : simT;
                maxStageElems = Math.Max(maxStageElems, _stages[s].OutCh * paddedT);
            }

            using var stageBufA = AudioScratchPool.Rent(maxStageElems);
            using var stageBufB = AudioScratchPool.Rent(maxStageElems);
            curBufInit.ReadOnlySpan.CopyTo(stageBufA.Span.Slice(0, curCh * curT));
            bool activeIsA = true;

            for (int s = 0; s < _stages.Length; s++)
            {
                var st = _stages[s];
                Span<float> hIn = (activeIsA ? stageBufA.Span : stageBufB.Span).Slice(0, curCh * curT);
                KittenTensorOps.LeakyRelu(hIn, 0.1f);

                // Upsample transposed conv
                int tUps = (curT - 1) * st.Stride + st.KernelSize - 2 * st.Padding;
                Span<float> upsDst = (activeIsA ? stageBufB.Span : stageBufA.Span).Slice(0, st.OutCh * tUps);
                KittenTensorOps.ConvTranspose1D(hIn, st.UpsW, st.UpsB, upsDst, st.InCh, st.OutCh, curT, st.KernelSize, stride: st.Stride, padding: st.Padding);

                int nextT = tUps;
                Span<float> stageTensor;
                if (s == _stages.Length - 1)
                {
                    // Reflect-pad 1 sample at start of time dimension on final stage (pads=[1, 0])
                    nextT = tUps + 1;
                    stageTensor = (activeIsA ? stageBufA.Span : stageBufB.Span).Slice(0, st.OutCh * nextT);
                    for (int c = 0; c < st.OutCh; c++)
                    {
                        int srcOff = c * tUps;
                        int dstOff = c * nextT;
                        stageTensor[dstOff] = tUps >= 2 ? upsDst[srcOff + 1] : upsDst[srcOff];
                        upsDst.Slice(srcOff, tUps).CopyTo(stageTensor.Slice(dstOff + 1, tUps));
                    }
                }
                else
                {
                    stageTensor = upsDst;
                    activeIsA = !activeIsA;
                }

                // Scoped noise branch so its large pooled buffers return immediately for ResBlock reuse
                {
                    int tNoise = (tStft + 2 * st.NoiseConvPad - st.NoiseConvK) / st.NoiseConvStride + 1;
                    using var noiseConvBuf = AudioScratchPool.Rent(st.OutCh * tNoise);
                    using var noiseResBuf = AudioScratchPool.Rent(st.OutCh * tNoise);
                    KittenTensorOps.Conv1D(noiseStftBuf.ReadOnlySpan, st.NoiseConvW, st.NoiseConvB, noiseConvBuf.Span, stftCh, st.OutCh, tStft, st.NoiseConvK, padding: st.NoiseConvPad, stride: st.NoiseConvStride);
                    st.NoiseRes.Forward(noiseConvBuf.ReadOnlySpan, styleHalf, noiseResBuf.Span, tNoise);
                    AddMatchedNoise(stageTensor, noiseResBuf.ReadOnlySpan, st.OutCh, nextT, tNoise);
                }

                // Parallel AdaIN Snake ResBlocks averaged (reusing returned noise buffers from pool)
                {
                    int elems = st.OutCh * nextT;
                    using var rbAccBuf = AudioScratchPool.Rent(elems);
                    using var rbTmpBuf = AudioScratchPool.Rent(elems);
                    Span<float> acc = rbAccBuf.Span;
                    Span<float> tmp = rbTmpBuf.Span;
                    st.ResBlocks[0].Forward(stageTensor, styleHalf, acc, nextT);
                    for (int r = 1; r < st.ResBlocks.Length; r++)
                    {
                        st.ResBlocks[r].Forward(stageTensor, styleHalf, tmp, nextT);
                        SimdAudioMath.AddInPlace(acc, tmp);
                    }
                    float invNumRb = 1.0f / st.ResBlocks.Length;
                    for (int i = 0; i < elems; i++) stageTensor[i] = acc[i] * invNumRb;
                }

                curCh = st.OutCh;
                curT = nextT;
            }

            // 4. Post Conv -> iSTFT channels
            Span<float> hFinal = (activeIsA ? stageBufA.Span : stageBufB.Span).Slice(0, curCh * curT);
            KittenTensorOps.LeakyRelu(hFinal, 0.01f);

            using var stftOutBuf = AudioScratchPool.Rent(_postOutCh * curT);
            KittenTensorOps.Conv1D(hFinal, _convPostW, _convPostB, stftOutBuf.Span, _postInCh, _postOutCh, curT, _postKernel, padding: _postKernel / 2);

            // 5. STFT Inverse Synthesis -> 24 kHz audio
            float[] rawWaveform = StftInverseSynthesis(stftOutBuf.ReadOnlySpan, curT);

            if (MathF.Abs(energyScale - 1.0f) > 1e-4f)
            {
                for (int i = 0; i < rawWaveform.Length; i++) rawWaveform[i] *= energyScale;
            }

            // 6. Vectorized Tanh clamp + 10ms fade-out
            SimdAudioMath.TanhInPlace(rawWaveform);

            int fadeLen = Math.Min(240, rawWaveform.Length);
            for (int i = 0; i < fadeLen; i++)
            {
                int idx = rawWaveform.Length - fadeLen + i;
                float fade = 0.5f * (1.0f + MathF.Cos(MathF.PI * (i + 1) / fadeLen));
                rawWaveform[idx] *= fade;
            }

            return rawWaveform;
        }

        private static void AddMatchedNoise(Span<float> dst, ReadOnlySpan<float> src, int channels, int dstT, int srcT)
        {
            int copyT = Math.Min(dstT, srcT);
            for (int c = 0; c < channels; c++)
            {
                SimdAudioMath.AddInPlace(dst.Slice(c * dstT, copyT), src.Slice(c * srcT, copyT));
            }
        }

        private void ComputeHarmonicSource(ReadOnlySpan<float> f0, Span<float> outSignal, int sampleRate)
        {
            int t = f0.Length;
            int numHarmonics = _harmonicCount;
            float scale = 2.0f * MathF.PI / sampleRate;

            using var harmBuf = AudioScratchPool.Rent(numHarmonics * t);
            Span<float> harmonicsSin = harmBuf.Span;

            for (int h = 0; h < numHarmonics; h++)
            {
                float k = h + 1;
                float acc = 0.0f;
                int off = h * t;
                for (int ti = 0; ti < t; ti++)
                {
                    acc += f0[ti] * k * scale;
                    harmonicsSin[off + ti] = MathF.Sin(acc) * 0.1f;
                }
            }

            float b = _mSourceB[0];
            for (int ti = 0; ti < t; ti++)
            {
                if (f0[ti] <= 10.0f)
                {
                    outSignal[ti] = 0.0f;
                    continue;
                }
                float sum = b;
                for (int h = 0; h < numHarmonics; h++)
                    sum += harmonicsSin[h * t + ti] * _mSourceW[h];
                outSignal[ti] = sum;
            }
            SimdAudioMath.TanhInPlace(outSignal);
        }

        private void StftForwardAnalysis(ReadOnlySpan<float> audio, Span<float> output, int outT)
        {
            int t = audio.Length;
            int padLen = _istftNFft / 2;
            int paddedT = t + 2 * padLen;

            using var paddedBuf = AudioScratchPool.Rent(paddedT);
            Span<float> padded = paddedBuf.Span;

            float firstVal = audio[0];
            float lastVal = audio[t - 1];
            padded.Slice(0, padLen).Fill(firstVal);
            audio.CopyTo(padded.Slice(padLen, t));
            padded.Slice(padLen + t, padLen).Fill(lastVal);

            using var realBuf = AudioScratchPool.Rent(_stftBins * outT);
            using var imagBuf = AudioScratchPool.Rent(_stftBins * outT);
            Span<float> real = realBuf.Span;
            Span<float> imag = imagBuf.Span;

            KittenTensorOps.Conv1D(padded, _stftFwdReal, ReadOnlySpan<float>.Empty, real, 1, _stftBins, paddedT, _istftNFft, padding: 0, stride: _istftHop);
            KittenTensorOps.Conv1D(padded, _stftFwdImag, ReadOnlySpan<float>.Empty, imag, 1, _stftBins, paddedT, _istftNFft, padding: 0, stride: _istftHop);

            for (int c = 0; c < _stftBins; c++)
            {
                int rOff = c * outT;
                int phaseOff = (_stftBins + c) * outT;
                for (int ti = 0; ti < outT; ti++)
                {
                    float r = real[rOff + ti];
                    float im = imag[rOff + ti];
                    output[rOff + ti] = MathF.Sqrt(r * r + im * im + 1e-7f);
                    output[phaseOff + ti] = MathF.Atan2(im, r);
                }
            }
        }

        private float[] StftInverseSynthesis(ReadOnlySpan<float> stftIn, int tStft)
        {
            using var realPartBuf = AudioScratchPool.Rent(_stftBins * tStft);
            using var imagPartBuf = AudioScratchPool.Rent(_stftBins * tStft);
            Span<float> realPart = realPartBuf.Span;
            Span<float> imagPart = imagPartBuf.Span;

            for (int c = 0; c < _stftBins; c++)
            {
                int logAmpOff = c * tStft;
                int phaseOff = (_stftBins + c) * tStft;
                for (int ti = 0; ti < tStft; ti++)
                {
                    float amp = MathF.Exp(stftIn[logAmpOff + ti]);
                    float phase1 = MathF.Sin(stftIn[phaseOff + ti]);
                    realPart[logAmpOff + ti] = amp * MathF.Cos(phase1);
                    imagPart[logAmpOff + ti] = amp * MathF.Sin(phase1);
                }
            }

            int outAudioT = (tStft - 1) * _istftHop + _istftNFft;
            using var wvRealBuf = AudioScratchPool.Rent(outAudioT);
            using var wvImagBuf = AudioScratchPool.Rent(outAudioT);

            KittenTensorOps.ConvTranspose1D(realPart, _stftBwdReal, ReadOnlySpan<float>.Empty, wvRealBuf.Span, _stftBins, 1, tStft, _istftNFft, stride: _istftHop, padding: 0);
            KittenTensorOps.ConvTranspose1D(imagPart, _stftBwdImag, ReadOnlySpan<float>.Empty, wvImagBuf.Span, _stftBins, 1, tStft, _istftNFft, stride: _istftHop, padding: 0);

            int padHalf = _istftNFft / 2;
            int trimStart = Math.Min(padHalf, outAudioT);
            int trimEnd = Math.Max(trimStart, outAudioT - padHalf);
            int finalLen = trimEnd - trimStart;

            float[] waveform = new float[finalLen];
            Span<float> wvReal = wvRealBuf.Span;
            Span<float> wvImag = wvImagBuf.Span;
            for (int i = 0; i < finalLen; i++)
                waveform[i] = wvReal[trimStart + i] - wvImag[trimStart + i];

            return waveform;
        }

        private static void BuildDefaultStftFilterbanks(
            int nFft,
            int bins,
            out float[] fwdReal,
            out float[] fwdImag,
            out float[] bwdReal,
            out float[] bwdImag)
        {
            fwdReal = new float[bins * nFft];
            fwdImag = new float[bins * nFft];
            bwdReal = new float[bins * nFft];
            bwdImag = new float[bins * nFft];
            float[] win = StftProcessor.BuildHannWindow(nFft, periodic: true);

            for (int k = 0; k < bins; k++)
            {
                float invScale = (k == 0 || k == bins - 1) ? 1.0f / nFft : 2.0f / nFft;
                for (int n = 0; n < nFft; n++)
                {
                    double angle = 2.0 * Math.PI * k * n / nFft;
                    float c = (float)Math.Cos(angle);
                    float s = (float)Math.Sin(angle);
                    int idx = k * nFft + n;
                    fwdReal[idx] = c * win[n];
                    fwdImag[idx] = -s * win[n];
                    bwdReal[idx] = c * win[n] * invScale;
                    bwdImag[idx] = s * win[n] * invScale;
                }
            }
        }
    }

    /// <summary>
    /// HiFi-GAN AdaIN ResBlock with AVX-512/AVX2 vectorized Snake activation and zero-LOH pooled scratch buffers.
    /// </summary>
    private sealed class AdaInResBlock
    {
        private readonly KittenPredictor.AdaInLayer[] _adain1;
        private readonly KittenPredictor.AdaInLayer[] _adain2;
        private readonly float[][] _alpha1;
        private readonly float[][] _alpha2;
        private readonly float[][] _convs1W;
        private readonly float[][] _convs1B;
        private readonly float[][] _convs2W;
        private readonly float[][] _convs2B;
        private readonly int[] _dilations;
        private readonly int _channels;
        private readonly int _kernel;

        public AdaInResBlock(SafetensorsFile file, string prefix, int channels, int kernel, int styleHalf, int[] dilations, bool allowHalf)
        {
            _channels = channels;
            _kernel = kernel;
            _dilations = dilations;
            int nBranches = dilations.Length;

            _adain1 = new KittenPredictor.AdaInLayer[nBranches];
            _adain2 = new KittenPredictor.AdaInLayer[nBranches];
            _alpha1 = new float[nBranches][];
            _alpha2 = new float[nBranches][];
            _convs1W = new float[nBranches][];
            _convs1B = new float[nBranches][];
            _convs2W = new float[nBranches][];
            _convs2B = new float[nBranches][];

            for (int j = 0; j < nBranches; j++)
            {
                _adain1[j] = new KittenPredictor.AdaInLayer(file, $"{prefix}.adain1.{j}", styleHalf, channels, allowHalf);
                _adain2[j] = new KittenPredictor.AdaInLayer(file, $"{prefix}.adain2.{j}", styleHalf, channels, allowHalf);
                _alpha1[j] = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.alpha1.{j}", allowHalfPrecision: allowHalf);
                _alpha2[j] = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.alpha2.{j}", allowHalfPrecision: allowHalf);
                _convs1W[j] = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.convs1.{j}", allowHalf);
                _convs1B[j] = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.convs1.{j}.bias", allowHalfPrecision: allowHalf);
                _convs2W[j] = KittenSafetensorsLoader.LoadWeightOrFusedWeightNorm(file, $"{prefix}.convs2.{j}", allowHalf);
                _convs2B[j] = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.convs2.{j}.bias", allowHalfPrecision: allowHalf);
            }
        }

        public void Forward(ReadOnlySpan<float> input, ReadOnlySpan<float> styleHalf, Span<float> output, int t)
        {
            int elems = _channels * t;
            input.Slice(0, elems).CopyTo(output.Slice(0, elems));

            using var hBuf = AudioScratchPool.Rent(elems);
            using var convOutBuf = AudioScratchPool.Rent(elems);
            Span<float> h = hBuf.Span;
            Span<float> convOut = convOutBuf.Span;

            for (int j = 0; j < _dilations.Length; j++)
            {
                int dil = _dilations[j];
                int pad1 = dil * (_kernel - 1) / 2;
                int pad2 = (_kernel - 1) / 2;

                _adain1[j].Forward(output, styleHalf, h, _channels, t);
                SimdAudioMath.SnakeInPlace(h, _alpha1[j], _channels, t);
                KittenTensorOps.Conv1D(h, _convs1W[j], _convs1B[j], convOut, _channels, _channels, t, _kernel, padding: pad1, stride: 1, dilation: dil);

                _adain2[j].Forward(convOut, styleHalf, h, _channels, t);
                SimdAudioMath.SnakeInPlace(h, _alpha2[j], _channels, t);
                KittenTensorOps.Conv1D(h, _convs2W[j], _convs2B[j], convOut, _channels, _channels, t, _kernel, padding: pad2, stride: 1, dilation: 1);

                SimdAudioMath.AddInPlace(output, convOut);
            }
        }
    }
}
