namespace Glacier.Media.Tests;

#pragma warning disable GLACIER_EXP001

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Media.Audio;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Kitten;
using Glacier.Media.Audio.Streaming;
using Glacier.Media.Audio.Vad;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Comprehensive deterministic verification & benchmark suite for Track 1D Audio R&amp;D upgrades:
/// - AVX-512/AVX2 SimdAudioMath, SgemmNT BatchLinear, im2col Conv1D, polyphase ConvTranspose1D, fused AdaIN
/// - Exact Whisper MelSpectrogram (N_FFT=400 Bluestein, 200-sample reflect pad -&gt; 3000 frames, Slaney scale/norm)
/// - StftProcessor perfect reconstruction &amp; AudioResampler spectral fidelity
/// - Unified StyleTTS2 / Kokoro-82M v1.0 (F32/F16, WeightNorm fusion, PyTorch LSTM, [510,1,D] voices, streaming OLA)
/// - Silero VAD v5/v6 (zero-alloc per chunk), SpectralVadEngine, SpeechEndpointDetector, AudioRingBuffer, Barge-In
/// - P0/P1 fixes (AudioPlayer pin safety, OpenAiWhisperClient loopback + rich result, VoicePipeline neural routing)
/// - Real local kitten-nano.safetensors end-to-end RTF &amp; GC-allocation telemetry.
/// </summary>
public sealed class AudioUpgradeTests
{
    private readonly ITestOutputHelper _output;

    public AudioUpgradeTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // ════════════════════════════════════════════════════════════════════════
    // 1. SIMD Math, SgemmNT Tensor Ops, STFT, Whisper Mel, Resampler & WAV
    // ════════════════════════════════════════════════════════════════════════

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(33)]
    [InlineData(257)]
    [InlineData(1025)]
    public void SimdAudioMath_Transcendentals_MatchScalarOracleWithinTolerance(int n)
    {
        var rng = new Random(1337 + n);
        float[] srcSin = new float[n];
        float[] srcExp = new float[n];
        float[] tanhBuf = new float[n];
        float[] geluBuf = new float[n];
        float[] softBuf = new float[n];
        float[] softOracle = new float[n];

        for (int i = 0; i < n; i++)
        {
            srcSin[i] = (float)(rng.NextDouble() * 40.0 - 20.0);
            srcExp[i] = (float)(rng.NextDouble() * 16.0 - 8.0);
            tanhBuf[i] = (float)(rng.NextDouble() * 12.0 - 6.0);
            geluBuf[i] = (float)(rng.NextDouble() * 8.0 - 4.0);
            float sv = (float)(rng.NextDouble() * 10.0 - 5.0);
            softBuf[i] = sv;
            softOracle[i] = sv;
        }

        float[] sinOut = new float[n];
        float[] expOut = new float[n];
        SimdAudioMath.Sin(srcSin, sinOut);
        SimdAudioMath.Exp(srcExp, expOut);

        float[] tanhExpected = new float[n];
        float[] geluExpected = new float[n];
        for (int i = 0; i < n; i++)
        {
            tanhExpected[i] = MathF.Tanh(tanhBuf[i]);
            geluExpected[i] = KittenTensorOps.Gelu(geluBuf[i]);
        }

        SimdAudioMath.TanhInPlace(tanhBuf);
        SimdAudioMath.GeluInPlace(geluBuf);
        SimdAudioMath.SoftmaxInPlace(softBuf);

        // Scalar softmax oracle
        float sMax = softOracle[0];
        for (int i = 1; i < n; i++) if (softOracle[i] > sMax) sMax = softOracle[i];
        float sSum = 0f;
        for (int i = 0; i < n; i++) { softOracle[i] = MathF.Exp(softOracle[i] - sMax); sSum += softOracle[i]; }
        for (int i = 0; i < n; i++) softOracle[i] /= sSum;

        for (int i = 0; i < n; i++)
        {
            Assert.True(MathF.Abs(sinOut[i] - MathF.Sin(srcSin[i])) < 1e-5f, $"Sin err at {i}");
            float expRef = MathF.Exp(srcExp[i]);
            Assert.True(MathF.Abs(expOut[i] - expRef) / MathF.Max(1.0f, expRef) < 1e-5f, $"Exp rel err at {i}");
            Assert.True(MathF.Abs(tanhBuf[i] - tanhExpected[i]) < 1e-5f, $"Tanh err at {i}");
            Assert.True(MathF.Abs(geluBuf[i] - geluExpected[i]) < 1e-5f, $"Gelu err at {i}");
            Assert.True(MathF.Abs(softBuf[i] - softOracle[i]) < 1e-5f, $"Softmax err at {i}");
        }
    }

    [Fact]
    public void SimdAudioMath_SnakeInPlace_MatchesScalarOracle()
    {
        const int channels = 32;
        const int time = 513;
        var rng = new Random(4242);
        float[] xSimd = new float[channels * time];
        float[] xScalar = new float[channels * time];
        float[] alpha = new float[channels];

        for (int c = 0; c < channels; c++) alpha[c] = (float)(0.2 + rng.NextDouble() * 4.0);
        for (int i = 0; i < xSimd.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 6.0 - 3.0);
            xSimd[i] = v;
            xScalar[i] = v;
        }

        SimdAudioMath.SnakeInPlace(xSimd, alpha, channels, time);

        float maxErr = 0f;
        for (int c = 0; c < channels; c++)
        {
            float a = alpha[c];
            float invA = 1.0f / a;
            for (int t = 0; t < time; t++)
            {
                int idx = c * time + t;
                float s = MathF.Sin(a * xScalar[idx]);
                float expected = xScalar[idx] + (s * s) * invA;
                float err = MathF.Abs(xSimd[idx] - expected);
                if (err > maxErr) maxErr = err;
            }
        }

        Assert.True(maxErr < 1e-5f, $"Snake max abs error too high: {maxErr}");
    }

    [Fact]
    public void KittenTensorOps_SgemmBatchLinear_Im2ColConv1D_PolyphaseConvTranspose1D_AndFusedAdaIN_MatchOracles()
    {
        var rng = new Random(2026);

        // 1. BatchLinear via SgemmNT (triggering large GEMM threshold)
        int seq = 33, inF = 128, outF = 65;
        float[] x = RandomArray(rng, seq * inF);
        float[] w = RandomArray(rng, outF * inF, 0.2f);
        float[] b = RandomArray(rng, outF, 0.1f);
        float[] yActual = new float[seq * outF];
        KittenTensorOps.BatchLinear(x, w, b, yActual, seq, inF, outF);

        for (int s = 0; s < seq; s++)
        {
            for (int o = 0; o < outF; o++)
            {
                float acc = b[o];
                for (int k = 0; k < inF; k++) acc += x[s * inF + k] * w[o * inF + k];
                Assert.True(MathF.Abs(yActual[s * outF + o] - acc) < 1e-3f);
            }
        }

        // 2. Conv1D im2col + SgemmNT (triggering >= 262_144 MAC threshold with dilation=3)
        int cIn = 32, cOut = 24, len = 129, kSize = 3, dil = 3, pad = 3;
        float[] convIn = RandomArray(rng, cIn * len);
        float[] convW = RandomArray(rng, cOut * cIn * kSize, 0.2f);
        float[] convB = RandomArray(rng, cOut, 0.1f);
        float[] convOut = new float[cOut * len];
        KittenTensorOps.Conv1D(convIn, convW, convB, convOut, cIn, cOut, len, kSize, padding: pad, stride: 1, dilation: dil);

        for (int oc = 0; oc < cOut; oc++)
        {
            for (int t = 0; t < len; t += 7)
            {
                float acc = convB[oc];
                for (int ic = 0; ic < cIn; ic++)
                {
                    for (int k = 0; k < kSize; k++)
                    {
                        int idx = t - pad + k * dil;
                        if ((uint)idx < (uint)len)
                            acc += convIn[ic * len + idx] * convW[(oc * cIn + ic) * kSize + k];
                    }
                }
                Assert.True(MathF.Abs(convOut[oc * len + t] - acc) < 1e-3f, $"Conv1D GEMM mismatch at ({oc},{t})");
            }
        }

        // 3. ConvTranspose1D polyphase GEMM (triggering >= 524_288 MAC threshold)
        int ctIn = 32, ctOut = 24, ctLen = 64, ctK = 12, ctS = 6, ctP = 3;
        int ctOutLen = (ctLen - 1) * ctS + ctK - 2 * ctP;
        float[] ctX = RandomArray(rng, ctIn * ctLen);
        float[] ctW = RandomArray(rng, ctIn * ctOut * ctK, 0.2f);
        float[] ctB = RandomArray(rng, ctOut, 0.1f);
        float[] ctActual = new float[ctOut * ctOutLen];
        KittenTensorOps.ConvTranspose1D(ctX, ctW, ctB, ctActual, ctIn, ctOut, ctLen, ctK, ctS, ctP);

        float[] ctOracle = new float[ctOut * ctOutLen];
        for (int oc = 0; oc < ctOut; oc++)
        {
            for (int t = 0; t < ctOutLen; t++) ctOracle[oc * ctOutLen + t] = ctB[oc];
            for (int ic = 0; ic < ctIn; ic++)
            {
                for (int i = 0; i < ctLen; i++)
                {
                    float xv = ctX[ic * ctLen + i];
                    int baseOut = i * ctS - ctP;
                    for (int k = 0; k < ctK; k++)
                    {
                        int oIdx = baseOut + k;
                        if ((uint)oIdx < (uint)ctOutLen)
                            ctOracle[oc * ctOutLen + oIdx] += xv * ctW[(ic * ctOut + oc) * ctK + k];
                    }
                }
            }
        }

        for (int i = 0; i < ctOracle.Length; i++)
            Assert.True(MathF.Abs(ctActual[i] - ctOracle[i]) < 1e-3f, $"ConvTranspose1D GEMM mismatch at {i}");

        // 4. Fused AdaINWithAffine vs 3-pass scalar
        int aCh = 16, aT = 64;
        float[] aIn = RandomArray(rng, aCh * aT);
        float[] styleProj = RandomArray(rng, 2 * aCh);
        float[] nw = RandomArray(rng, aCh, 1.5f);
        float[] nb = RandomArray(rng, aCh, 0.5f);
        float[] aFused = new float[aCh * aT];
        KittenTensorOps.AdaINWithAffine(aIn, styleProj, nw, nb, aFused, aCh, aT);

        float[] aThreePass = new float[aCh * aT];
        KittenTensorOps.InstanceNorm(aIn, aThreePass, aCh, aT);
        for (int c = 0; c < aCh; c++)
        {
            float g = styleProj[c] + 1.0f;
            float beta = styleProj[aCh + c];
            for (int t = 0; t < aT; t++)
            {
                int idx = c * aT + t;
                aThreePass[idx] = (aThreePass[idx] * nw[c] + nb[c]) * g + beta;
                Assert.True(MathF.Abs(aFused[idx] - aThreePass[idx]) < 1e-4f, $"Fused AdaIN mismatch at {idx}");
            }
        }
    }

    [Theory]
    [InlineData(400, 160)] // OpenAI Whisper exact non-power-of-2 Bluestein FFT
    [InlineData(512, 128)] // Power-of-2 half-size Real-FFT (75% overlap)
    [InlineData(256, 128)] // Power-of-2 (50% overlap)
    public void StftProcessor_MatchesDftOracleAndPerfectlyReconstructs(int nFft, int hop)
    {
        var stft = new StftProcessor(nFft, hop, nFft, centerPad: true, periodicHann: true);

        // 1. Verify single-frame Real-FFT matches exact scalar DFT
        float[] frame = new float[nFft];
        for (int n = 0; n < nFft; n++)
            frame[n] = MathF.Sin(2f * MathF.PI * 7f * n / nFft) + 0.4f * MathF.Cos(2f * MathF.PI * 19f * n / nFft);

        float[] rOut = new float[stft.FftBins];
        float[] iOut = new float[stft.FftBins];
        stft.ComputeRealFft(frame, rOut, iOut);

        for (int k = 0; k < stft.FftBins; k += Math.Max(1, stft.FftBins / 25))
        {
            double re = 0, im = 0;
            for (int n = 0; n < nFft; n++)
            {
                double ang = -2.0 * Math.PI * k * n / nFft;
                re += frame[n] * Math.Cos(ang);
                im += frame[n] * Math.Sin(ang);
            }
            Assert.True(Math.Abs(rOut[k] - re) < 1e-3, $"Real FFT mismatch at bin {k} (N={nFft}): {rOut[k]} vs {re}");
            Assert.True(Math.Abs(iOut[k] - im) < 1e-3, $"Imag FFT mismatch at bin {k} (N={nFft}): {iOut[k]} vs {im}");
        }

        // 2. Perfect reconstruction: iSTFT(STFT(x)) == x
        int sigLen = 2048;
        float[] signal = new float[sigLen];
        for (int i = 0; i < sigLen; i++)
            signal[i] = 0.6f * MathF.Sin(2f * MathF.PI * 440f * i / 16000f) + 0.3f * MathF.Sin(2f * MathF.PI * 1200f * i / 16000f);

        int nFrames = stft.GetFrameCount(sigLen);
        float[] specR = new float[nFrames * stft.FftBins];
        float[] specI = new float[nFrames * stft.FftBins];
        int written = stft.Forward(signal, specR, specI);
        Assert.Equal(nFrames, written);

        float[] recon = stft.Inverse(specR, specI, nFrames, expectedLength: sigLen);
        Assert.Equal(sigLen, recon.Length);

        double mse = 0.0;
        for (int i = nFft; i < sigLen - nFft; i++)
        {
            double diff = recon[i] - signal[i];
            mse += diff * diff;
        }
        mse /= (sigLen - 2 * nFft);
        Assert.True(mse < 1e-6, $"STFT->iSTFT MSE too high for N={nFft}, hop={hop}: {mse}");
    }

    [Theory]
    [InlineData(80)]
    [InlineData(128)]
    public void MelSpectrogram_CreateWhisper_ProducesExact3000FramesAndAccurateSlaneyFrequencyPeak(int nMels)
    {
        using var whisperMel = MelSpectrogram.CreateWhisper(nMels);
        Assert.Equal(400, whisperMel.NFft);
        Assert.Equal(160, whisperMel.HopLength);
        Assert.Equal(400, whisperMel.WinLength);
        Assert.Equal(MelScale.Slaney, whisperMel.Scale);
        Assert.True(whisperMel.CenterPad);
        Assert.True(whisperMel.DropLastFrame);
        Assert.Equal(1e-10f, whisperMel.LogFloor);

        // OpenAI Whisper 30s audio (480,000 samples @ 16kHz) MUST produce exactly 3,000 frames!
        Assert.Equal(3000, whisperMel.GetFrameCount(480_000));

        // 1s of 1000 Hz tone -> verify peak mel bin sits at Slaney mel bin for 1000 Hz
        int sr = 16000;
        float[] tone = new float[sr];
        for (int i = 0; i < sr; i++)
            tone[i] = MathF.Sin(2f * MathF.PI * 1000f * i / sr) * 0.8f;

        int frames = whisperMel.GetFrameCount(tone.Length);
        Assert.Equal(100, frames);
        float[] melOut = new float[nMels * frames];
        whisperMel.Process(tone, melOut);

        int midFrame = frames / 2;
        int peakBin = 0;
        float peakVal = float.MinValue;
        for (int m = 0; m < nMels; m++)
        {
            float v = melOut[m * frames + midFrame];
            Assert.False(float.IsNaN(v) || float.IsInfinity(v));
            if (v > peakVal) { peakVal = v; peakBin = m; }
        }

        // At 1000 Hz on Slaney scale (0..8000 Hz -> 0..45.25 mel, 1000 Hz = 15.0 mel -> ~33% of mel axis)
        int expectedBin = (int)Math.Round((15.0 / (15.0 + Math.Log(8.0) / (Math.Log(6.4) / 27.0))) * (nMels + 1)) - 1;
        Assert.InRange(peakBin, expectedBin - 2, expectedBin + 2);

        // Non-16kHz sample rate must auto-bind fMax = sr/2 without throwing
        using var mel8k = new MelSpectrogram(sampleRate: 8000, nMels: 40);
        Assert.Equal(4000.0f, mel8k.FMax);
        Assert.Throws<ArgumentOutOfRangeException>(() => new MelSpectrogram(sampleRate: 16000, nMels: 80, nFft: 1));
    }

    [Theory]
    [InlineData(48000, 16000)]
    [InlineData(24000, 16000)]
    [InlineData(16000, 24000)]
    public void AudioResampler_PreservesSineWaveFrequencyAndAmplitude(int srcRate, int dstRate)
    {
        float freqHz = 1000.0f;
        float[] input = new float[srcRate / 2]; // 0.5 s
        for (int i = 0; i < input.Length; i++)
            input[i] = MathF.Sin(2f * MathF.PI * freqHz * i / srcRate) * 0.75f;

        float[] resampled = AudioResampler.Resample(input, srcRate, dstRate);
        int expectedLen = (int)Math.Round((double)input.Length * dstRate / srcRate);
        Assert.InRange(resampled.Length, expectedLen - 2, expectedLen + 2);

        // Compare interior samples against ideal reference sine wave (skipping filter edge transients)
        int margin = 64;
        double sigPower = 0.0, errPower = 0.0;
        for (int i = margin; i < resampled.Length - margin; i++)
        {
            double ideal = Math.Sin(2.0 * Math.PI * freqHz * i / dstRate) * 0.75;
            double err = resampled[i] - ideal;
            sigPower += ideal * ideal;
            errPower += err * err;
        }
        double snrDb = 10.0 * Math.Log10(sigPower / Math.Max(errPower, 1e-12));
        Assert.True(snrDb > 35.0, $"Resampler {srcRate}->{dstRate} SNR too low: {snrDb:F1} dB");
    }

    [Fact]
    public void WavWriter_StreamingBufferWriter_AndInterleavedStereo_RoundTripCleanly()
    {
        // 1. Streamed WAV with open-ended header + WriteChunkedPcm16
        float[] samples = new float[1024];
        for (int i = 0; i < samples.Length; i++)
            samples[i] = MathF.Sin(2f * MathF.PI * 440f * i / 24000f) * 0.6f;

        using var ms = new MemoryStream();
        WavWriter.WriteWavHeader(ms, sampleRate: 24000, channels: 1, bitsPerSample: 16, audioFormat: 1, dataChunkSize: -1);
        var bufWriter = new ArrayBufferWriter<byte>();
        WavWriter.WriteChunkedPcm16(bufWriter, samples.AsSpan(0, 512));
        WavWriter.WriteChunkedPcm16(bufWriter, samples.AsSpan(512, 512));
        ms.Write(bufWriter.WrittenSpan);

        float[] decoded = WavWriter.ReadMonoFloat(ms.ToArray(), out int sr);
        Assert.Equal(24000, sr);
        Assert.Equal(samples.Length, decoded.Length);
        for (int i = 0; i < samples.Length; i++)
            Assert.InRange(MathF.Abs(samples[i] - decoded[i]), 0f, 2e-4f);

        // 2. Interleaved stereo (L=+0.5, R=-0.1 -> mono avg = +0.2)
        float[] interleaved = [0.5f, -0.1f, 0.8f, 0.2f];
        byte[] stereoWav = WavWriter.ToInterleavedPcm16Bytes(interleaved, sampleRate: 16000, channels: 2);
        float[] downmixed = WavWriter.ReadMonoFloat(stereoWav, out int stereoSr);
        Assert.Equal(16000, stereoSr);
        Assert.Equal(2, downmixed.Length);
        Assert.InRange(downmixed[0], 0.19f, 0.21f);
        Assert.InRange(downmixed[1], 0.49f, 0.51f);
    }

    // ════════════════════════════════════════════════════════════════════════
    // 2. Unified StyleTTS2 / Kokoro-82M v1.0, WeightNorm, F16, Chunking & Real Nano
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void KittenTextPreprocess_ExpandsCurrenciesDecimalsOrdinalsYearsAndAbbreviations()
    {
        string normalized = KittenTextPreprocess.Normalize("Dr. Smith paid $3.50 on the 21st of May 2026 for 1000 items (pi is 3.14).");
        Assert.Contains("doctor", normalized, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("three dollars and fifty cents", normalized, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("twenty-first", normalized, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("twenty twenty-six", normalized, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("one thousand", normalized, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("three point one four", normalized, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task TextChunker_SplitsLongDocumentUnder512Tokens_CrossfadesSmoothly_AndAccumulatesTokenStream()
    {
        var sb = new StringBuilder();
        for (int i = 0; i < 60; i++)
            sb.Append("Glacier Media synthesizes crisp neural audio streams in pure C# with zero native dependencies. ");

        var chunks = TextChunker.SplitIntoChunks(sb.ToString(), maxPhonemes: 400);
        Assert.True(chunks.Count >= 5, $"Expected >= 5 chunks, got {chunks.Count}");
        foreach (string c in chunks)
        {
            int[] ids = KittenPhonemeMap.Map(KittenPhonemizer.Phonemize(c));
            Assert.True(ids.Length <= 420, $"Chunk exceeded safe ALBERT budget: {ids.Length} tokens");
        }

        // Verify cosine-squared OLA crossfade smoothness at seam between two continuous waveforms
        float[] a = new float[4800];
        float[] b = new float[4800];
        for (int i = 0; i < 4800; i++)
        {
            a[i] = 0.5f * MathF.Sin(2f * MathF.PI * 220f * i / 24000f);
            b[i] = 0.5f * MathF.Sin(2f * MathF.PI * 220f * i / 24000f + 1.2f);
        }

        float[] joined = TextChunker.ConcatenateWithCrossfade([a, b], sampleRate: 24000, crossfadeMs: 20.0f);
        int seamStart = a.Length - 480;
        float maxStepAtSeam = 0f;
        for (int i = seamStart; i < a.Length + 10; i++)
        {
            float step = MathF.Abs(joined[i] - joined[i - 1]);
            if (step > maxStepAtSeam) maxStepAtSeam = step;
        }
        Assert.True(maxStepAtSeam < 0.08f, $"Crossfade seam click detected: max first-diff = {maxStepAtSeam}");

        // Streaming LLM token accumulator
        static async IAsyncEnumerable<string> MockLlmTokens()
        {
            string[] toks = ["Hello ", "world, ", "this ", "is ", "the ", "first ", "sentence. ", "Now ", "here ", "comes ", "sentence ", "two!"];
            foreach (var t in toks)
            {
                await Task.Yield();
                yield return t;
            }
        }

        var emittedClauses = new List<string>();
        await foreach (string clause in TextChunker.AccumulateStreamAsync(MockLlmTokens(), minClauseChars: 16))
            emittedClauses.Add(clause);

        Assert.Equal(2, emittedClauses.Count);
        Assert.Contains("first sentence.", emittedClauses[0]);
        Assert.Contains("sentence two!", emittedClauses[1]);
    }

    [Theory]
    [InlineData("F32", false)]
    [InlineData("F16", true)]
    public async Task UnifiedKokoroAndKittenEngine_RunsFullEndToEndSyntheticModel_WithWeightNormF16VoiceBlendAndStreaming(
        string dtype,
        bool useWeightNormAndPyTorchLstm)
    {
        string modelPath = Path.Combine(Path.GetTempPath(), $"glacier_kokoro_synth_{dtype}_{Guid.NewGuid():N}.safetensors");
        string voicesPath = Path.Combine(Path.GetTempPath(), $"glacier_kokoro_voices_{dtype}_{Guid.NewGuid():N}.safetensors");
        try
        {
            var cfg = WriteSyntheticStyleTts2Model(modelPath, voicesPath, dtype, useWeightNormAndPyTorchLstm);

            using var kokoro = new KokoroTtsEngine(modelPath, voicesPath, cfg);
            Assert.True(kokoro.IsNeural);
            Assert.True(kokoro.SupportsModelWeights);
            Assert.Contains("af_bella", kokoro.AvailableVoices);
            Assert.Contains("af_heart", kokoro.AvailableVoices);

            // Verify OS file handles were released immediately after construction
            using (var exclusive = new FileStream(modelPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                Assert.True(exclusive.Length > 0);

            // Batch synthesis with voice blending + F0 pitch scaling + energy scaling
            float[] blendedAudio = kokoro.Synthesize("Hello world. Second clause here!", new TtsSynthesisOptions
            {
                Voice = "af_bella",
                Speed = 1.0f,
                PitchScale = 1.15f,
                EnergyScale = 0.95f,
                VoiceBlend = [("af_bella", 0.6f), ("af_heart", 0.4f)],
                MaxChunkPhonemes = 32,
                CrossfadeMs = 15.0f
            });

            Assert.NotEmpty(blendedAudio);
            Assert.All(blendedAudio, s => Assert.True(!float.IsNaN(s) && !float.IsInfinity(s) && MathF.Abs(s) <= 1.0f));

            // Streaming synthesis yields multiple chunks
            int streamChunks = 0;
            int streamSamples = 0;
            await foreach (ReadOnlyMemory<float> chunk in kokoro.SynthesizeStreamAsync(
                "First sentence for streaming. Second sentence follows right after!",
                new TtsSynthesisOptions { Voice = "af_bella", MaxChunkPhonemes = 28 }))
            {
                Assert.False(chunk.IsEmpty);
                streamChunks++;
                streamSamples += chunk.Length;
            }
            Assert.True(streamChunks >= 2, $"Expected >= 2 streamed audio chunks, got {streamChunks}");
            Assert.True(streamSamples > 0);

            // Post-dispose throws ObjectDisposedException cleanly
            kokoro.Dispose();
            Assert.Throws<ObjectDisposedException>(() => kokoro.Synthesize("after dispose"));
        }
        finally
        {
            if (File.Exists(modelPath)) File.Delete(modelPath);
            if (File.Exists(voicesPath)) File.Delete(voicesPath);
        }
    }

    [Fact]
    public async Task KittenTtsEngine_RealLocalWeights_BenchmarkRtfAndGcAllocations()
    {
        string? dir = FindLocalKittenDir();
        if (dir == null)
        {
            _output.WriteLine("Skipping real Kitten-Nano benchmark: local kitten-nano.safetensors not found.");
            return;
        }

        string modelPath = Path.Combine(dir, "kitten-nano.safetensors");
        string voicesPath = Path.Combine(dir, "kitten-voices.safetensors");
        string? cfgPath = File.Exists(Path.Combine(dir, "config.json")) ? Path.Combine(dir, "config.json") : null;

        using var engine = new KittenTtsEngine(modelPath, voicesPath, cfgPath);
        Assert.True(engine.IsNeural);
        Assert.Contains("bella", engine.AvailableVoices);

        // Warmup JIT & both small/large AudioScratchPool buckets on a distinct full-length passage
        float[] warmup = engine.Synthesize(
            "Warming up the neural speech synthesizer pool with a complete two-sentence passage. Ready for benchmarking!",
            "bella");
        Assert.NotEmpty(warmup);

        // Timed steady-state synthesis + allocation check (do NOT call GC.Collect here, which evicts ArrayPool<float>.Shared)
        string phrase = "The quick brown fox jumps over the lazy dog. Pure C# SIMD audio runs blazingly fast!";
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        var sw = Stopwatch.StartNew();
        float[] audio = engine.Synthesize(phrase, "bella");
        sw.Stop();
        long allocBytes = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        double audioSec = (double)audio.Length / engine.SampleRate;
        double rtf = (sw.Elapsed.TotalSeconds) / Math.Max(audioSec, 1e-6);
        double realtimeX = audioSec / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);

        double sumSq = 0.0;
        for (int i = 0; i < audio.Length; i++)
        {
            Assert.True(!float.IsNaN(audio[i]) && !float.IsInfinity(audio[i]) && MathF.Abs(audio[i]) <= 1.0f);
            sumSq += audio[i] * audio[i];
        }
        double rms = Math.Sqrt(sumSq / audio.Length);
        Assert.True(rms > 0.01, $"Real Kitten-Nano output unexpectedly silent (RMS={rms:F5})");

        // Measure streaming TTFA vs total synthesis
        var swStream = Stopwatch.StartNew();
        double ttfaMs = -1;
        int streamedChunks = 0;
        await foreach (ReadOnlyMemory<float> chunk in engine.SynthesizeStreamAsync(phrase, new TtsSynthesisOptions { Voice = "bella", MaxChunkPhonemes = 64 }))
        {
            if (ttfaMs < 0) ttfaMs = swStream.Elapsed.TotalMilliseconds;
            streamedChunks++;
        }
        swStream.Stop();

        _output.WriteLine(
            $"[Kitten-Nano Real Benchmark] Audio={audioSec:F2}s ({audio.Length} samples), Elapsed={sw.Elapsed.TotalMilliseconds:F1}ms, " +
            $"RTF={rtf:F3} ({realtimeX:F2}x RT), ThreadAlloc={allocBytes / 1024.0:F1} KB, RMS={rms:F4}, " +
            $"StreamTTFA={ttfaMs:F1}ms across {streamedChunks} chunks (total={swStream.Elapsed.TotalMilliseconds:F1}ms)");

        Assert.True(streamedChunks >= 2);
        // Verify LOH churn was slashed well below the pre-optimization 40+ MB/utterance baseline
        Assert.True(allocBytes < 12 * 1024 * 1024, $"Expected pooled allocations < 12 MB, got {allocBytes / (1024.0 * 1024.0):F2} MB");
    }

    // ════════════════════════════════════════════════════════════════════════
    // 3. Silero VAD v5/v6, Spectral VAD, Endpointing, RingBuffer & Barge-In
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void SileroVadEngine_SyntheticV5Safetensors_IsDeterministicStatefulAndZeroAllocPerChunk()
    {
        string vadPath = Path.Combine(Path.GetTempPath(), $"glacier_silero_v5_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSyntheticSileroV5Safetensors(vadPath);

            using var vad = new SileroVadEngine(vadPath);
            Assert.True(vad.IsNeural);
            Assert.Equal(16000, vad.SampleRate);
            Assert.Equal(512, vad.ChunkSamples);

            float[] chunk = new float[512];
            for (int i = 0; i < 512; i++) chunk[i] = MathF.Sin(2f * MathF.PI * 300f * i / 16000f) * 0.4f;

            // Run 10 sequential chunks and record probabilities
            float[] run1 = new float[10];
            for (int c = 0; c < 10; c++)
            {
                run1[c] = vad.ProcessChunk(chunk);
                Assert.InRange(run1[c], 0.0f, 1.0f);
            }

            // Reset() must restore bit-exact initial state
            vad.Reset();
            for (int c = 0; c < 10; c++)
                Assert.Equal(run1[c], vad.ProcessChunk(chunk));

            // Verify zero heap allocations on hot ProcessChunk call
            long allocBefore = GC.GetAllocatedBytesForCurrentThread();
            for (int c = 0; c < 20; c++)
                _ = vad.ProcessChunk(chunk);
            long allocDelta = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
            Assert.Equal(0L, allocDelta);
        }
        finally
        {
            if (File.Exists(vadPath)) File.Delete(vadPath);
        }
    }

    [Fact]
    public void SpectralVadAndEndpointDetector_DetectsHarmonicSpeechRejectsNoiseAndCapturesPreRoll()
    {
        using var vad = new SpectralVadEngine(sampleRate: 16000, chunkSamples: 512);
        using var endpoint = new SpeechEndpointDetector(vad, new SpeechEndpointOptions
        {
            SpeechStartThreshold = 0.45f,
            SpeechEndThreshold = 0.30f,
            MinSpeechChunks = 3,
            HangoverSilenceChunks = 8,
            PreRollMs = 300,
            BargeInMinChunks = 2
        });

        var rng = new Random(99);
        float[] chunk = new float[512];

        // 1. Feed 30 chunks (~960 ms) of low stationary white noise -> zero false positives
        int noiseTriggers = 0;
        for (int f = 0; f < 30; f++)
        {
            for (int i = 0; i < 512; i++) chunk[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.008f;
            var res = endpoint.ProcessChunk(chunk);
            if (res.IsSpeechActive) noiseTriggers++;
        }
        Assert.Equal(0, noiseTriggers);

        // 2. Feed 20 chunks (~640 ms) of harmonic voiced speech-like formants (160 Hz + 500 Hz + 1500 Hz)
        bool sawSpeechStart = false;
        bool sawBargeIn = false;
        for (int f = 0; f < 20; f++)
        {
            int baseIdx = f * 512;
            for (int i = 0; i < 512; i++)
            {
                float t = (baseIdx + i) / 16000.0f;
                chunk[i] = 0.35f * MathF.Sin(2f * MathF.PI * 160f * t)
                         + 0.30f * MathF.Sin(2f * MathF.PI * 520f * t)
                         + 0.20f * MathF.Sin(2f * MathF.PI * 1450f * t);
            }
            var res = endpoint.ProcessChunk(chunk);
            if (res.SpeechStarted) sawSpeechStart = true;
            if (res.BargeInTriggered) sawBargeIn = true;
        }
        Assert.True(sawSpeechStart, "Endpoint detector failed to detect harmonic speech onset.");
        Assert.True(sawBargeIn, "Endpoint detector failed to emit barge-in signal.");

        // 3. Feed trailing silence until utterance finalizes
        float[]? utterance = null;
        for (int f = 0; f < 20 && utterance == null; f++)
        {
            Array.Clear(chunk);
            var res = endpoint.ProcessChunk(chunk);
            utterance = res.CompletedUtterance;
        }

        Assert.NotNull(utterance);
        // Must include 300ms pre-roll (~4800 samples) + ~640ms speech (~10240) + hangover
        Assert.True(utterance!.Length >= 12000, $"Expected pre-roll + speech utterance >= 12000 samples, got {utterance.Length}");
    }

    [Fact]
    public async Task AudioRingBuffer_ConcurrentProducerConsumer_PreservesExactSampleOrder()
    {
        const int totalSamples = 200_000;
        var ring = new AudioRingBuffer(4096);
        float[] received = new float[totalSamples];

        Task producer = Task.Run(() =>
        {
            float[] block = new float[257];
            int sent = 0;
            while (sent < totalSamples)
            {
                int count = Math.Min(block.Length, totalSamples - sent);
                for (int i = 0; i < count; i++) block[i] = sent + i;
                int offset = 0;
                while (offset < count)
                {
                    int w = ring.Write(block.AsSpan(offset, count - offset));
                    if (w > 0) offset += w;
                    else Thread.SpinWait(10);
                }
                sent += count;
            }
        });

        Task consumer = Task.Run(() =>
        {
            float[] block = new float[193];
            int got = 0;
            while (got < totalSamples)
            {
                int r = ring.Read(block.AsSpan(0, Math.Min(block.Length, totalSamples - got)));
                if (r > 0)
                {
                    block.AsSpan(0, r).CopyTo(received.AsSpan(got, r));
                    got += r;
                }
                else
                {
                    Thread.SpinWait(10);
                }
            }
        });

        await Task.WhenAll(producer, consumer);
        Assert.Equal(0L, ring.DroppedSamples);
        for (int i = 0; i < totalSamples; i++)
            Assert.Equal((float)i, received[i]);

        // Verify WriteOrDrop explicitly counts overflow samples when buffer is full
        float[] overflow = new float[ring.Capacity + 123];
        int written = ring.WriteOrDrop(overflow);
        Assert.Equal(ring.Capacity, written);
        Assert.Equal(123L, ring.DroppedSamples);
    }

    [Fact]
    public async Task StreamingVoiceSession_TriggersInstantBargeInAndCancelsActiveLlmAndTts()
    {
        using var mockVad = new ScriptedVad(chunkSamples: 512);
        using var endpoint = new SpeechEndpointDetector(mockVad, new SpeechEndpointOptions
        {
            MinSpeechChunks = 2,
            HangoverSilenceChunks = 2,
            BargeInMinChunks = 2
        });
        using var mockStt = new MockRecognizer("tell me a long story");
        using var tts = new ProceduralFormantTtsEngine();
        using var sink = new RecordingOutputSink(tts.SampleRate);

        var llmWaitingForNextToken = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var llmCanceled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        async IAsyncEnumerable<string> SlowLlmStream(string prompt, [EnumeratorCancellation] CancellationToken ct)
        {
            yield return "Once upon a time in Glacier. ";
            // Runs after the first clause has been synthesized & written to the output sink
            llmWaitingForNextToken.TrySetResult();
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(10), ct);
            }
            catch (OperationCanceledException)
            {
                llmCanceled.TrySetResult();
                throw;
            }
            yield return "This should never be spoken.";
        }

        using var session = new StreamingVoiceSession(endpoint, mockStt, tts, sink, SlowLlmStream);
        int bargeInEvents = 0;
        session.OnBargeIn += () => Interlocked.Increment(ref bargeInEvents);

        // Start turn directly and wait until clause 1 has been spoken and LLM stream is actively generating clause 2
        _ = session.RunUtteranceAsync(new float[1600]);
        await llmWaitingForNextToken.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(sink.SamplesWritten > 0, "Expected first clause audio to reach output sink before barge-in.");
        Assert.Equal(0, sink.StopCount);

        // Now simulate user speaking over assistant -> 2 consecutive high-probability VAD chunks trigger barge-in
        var sw = Stopwatch.StartNew();
        mockVad.NextProbability = 0.95f;
        session.PushAudioChunk(new float[512]);
        session.PushAudioChunk(new float[512]);

        await llmCanceled.Task.WaitAsync(TimeSpan.FromSeconds(2));
        sw.Stop();
        await session.WaitForCurrentTurnAsync();

        Assert.Equal(1, session.BargeInCount);
        Assert.Equal(1, bargeInEvents);
        Assert.Equal(1, sink.StopCount);
        Assert.True(sw.ElapsedMilliseconds < 250, $"Barge-in cancellation took too long: {sw.ElapsedMilliseconds} ms");
    }

    // ════════════════════════════════════════════════════════════════════════
    // 4. P0/P1 Fixes: AudioPlayer, OpenAiWhisperClient, VoicePipeline, AOT DTOs
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public async Task OpenAiWhisperClient_DetailedResultLoopbackCheckAndAotDtos()
    {
        Assert.True(OpenAiWhisperClient.IsLoopbackUri("http://127.0.0.1:52625"));
        Assert.True(OpenAiWhisperClient.IsLoopbackUri("http://localhost:8000/v1"));
        Assert.True(OpenAiWhisperClient.IsLoopbackUri("http://[::1]:9000"));
        Assert.False(OpenAiWhisperClient.IsLoopbackUri("https://api.openai.com"));

        using var handler = new DelegateHttpHandler((_, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(
                """{"text":"Hello detailed","language":"en","duration":1.25,"segments":[{"id":0,"start":0.0,"end":1.25,"text":"Hello detailed"}],"words":[{"word":"Hello","start":0.0,"end":0.5},{"word":"detailed","start":0.6,"end":1.25}]}""",
                Encoding.UTF8,
                "application/json")
        }));
        using var http = new HttpClient(handler);
        using var client = new OpenAiWhisperClient("http://127.0.0.1:52625", "whisper-large-v3-turbo", httpClient: http);
        using var engine = new WhisperEngine(client, ownsClient: false);

        TranscriptionResult detailed = await engine.TranscribeDetailedAsync(new float[1600], 16000);
        Assert.Equal("Hello detailed", detailed.Text);
        Assert.Equal("en", detailed.Language);
        Assert.Equal(1.25, detailed.DurationSeconds);
        Assert.NotNull(detailed.Segments);
        Assert.Single(detailed.Segments!);
        Assert.NotNull(detailed.Words);
        Assert.Equal(2, detailed.Words!.Count);

        // Native AOT OpenAI Audio JSON DTO round-trip
        var speechReq = new OpenAiSpeechRequest { Model = "kokoro-82m", Input = "Hi", Voice = "af_bella", ResponseFormat = "pcm", Speed = 1.1f };
        string json = JsonSerializer.Serialize(speechReq, OpenAiAudioJsonContext.Default.OpenAiSpeechRequest);
        var roundTrip = JsonSerializer.Deserialize(json, OpenAiAudioJsonContext.Default.OpenAiSpeechRequest);
        Assert.NotNull(roundTrip);
        Assert.Equal("kokoro-82m", roundTrip!.Model);
        Assert.Equal("pcm", roundTrip.ResponseFormat);

        // AudioPlayer stop + WaveOutAudioSink lifecycle safety (never crashes / leaks)
        AudioPlayer.Stop();
        Assert.False(AudioPlayer.HasPinnedAsyncBuffer);
        using var sink = AudioPlayer.CreateOutputSink(24000);
        sink.Stop();
    }

    [Fact]
    public async Task VoicePipeline_ConversationalTurnAsync_UsesLoadedNeuralTts()
    {
        string modelPath = Path.Combine(Path.GetTempPath(), $"glacier_vp_model_{Guid.NewGuid():N}.safetensors");
        string voicesPath = Path.Combine(Path.GetTempPath(), $"glacier_vp_voices_{Guid.NewGuid():N}.safetensors");
        try
        {
            var cfg = WriteSyntheticStyleTts2Model(modelPath, voicesPath, "F32", useWeightNormAndPyTorchLstm: false);
            using var neuralTts = new KittenTtsEngine(modelPath, voicesPath, cfg);
            using var handler = new DelegateHttpHandler((_, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("""{"text":"ping"}""", Encoding.UTF8, "application/json")
            }));
            using var http = new HttpClient(handler);
            using var whisperClient = new OpenAiWhisperClient("http://127.0.0.1:52625", httpClient: http);
            using var pipeline = new VoicePipeline(whisperClient, tts: null, kittenTts: neuralTts);

            Assert.True(pipeline.IsNeuralSynthesis);
            Assert.Same(neuralTts, pipeline.ActiveSynthesizer);

            var turn = await pipeline.ConversationalTurnAsync(new float[800], _ => "Pong.", KokoroVoice.AfBella);
            float[] directNeural = neuralTts.Synthesize("Pong.", "bella", speed: 1.0f);

            Assert.Equal("ping", turn.TranscribedText);
            Assert.Equal(directNeural.Length, turn.ResponseAudio.Length);
            Assert.Equal(directNeural, turn.ResponseAudio);
        }
        finally
        {
            if (File.Exists(modelPath)) File.Delete(modelPath);
            if (File.Exists(voicesPath)) File.Delete(voicesPath);
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    // Synthetic Safetensors Builders & Test Helpers
    // ════════════════════════════════════════════════════════════════════════

    private static float[] RandomArray(Random rng, int count, float scale = 1.0f)
    {
        float[] a = new float[count];
        for (int i = 0; i < count; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        return a;
    }

    private static string? FindLocalKittenDir()
    {
        string baseDir = AppContext.BaseDirectory;
        string cwd = Directory.GetCurrentDirectory();
        string[] candidates =
        [
            Path.Combine(baseDir, "models", "kitten"),
            Path.Combine(baseDir, "..", "..", "..", "..", "..", "Glacier.Inference", "models", "kitten"),
            Path.Combine(baseDir, "..", "..", "..", "..", "..", "..", "Glacier.Inference", "models", "kitten"),
            Path.Combine(cwd, "Glacier.Inference", "models", "kitten"),
            Path.Combine(cwd, "..", "Glacier.Inference", "models", "kitten"),
            Path.Combine(cwd, "models", "kitten")
        ];
        foreach (var c in candidates)
        {
            string full = Path.GetFullPath(c);
            if (File.Exists(Path.Combine(full, "kitten-nano.safetensors")) &&
                File.Exists(Path.Combine(full, "kitten-voices.safetensors")))
                return full;
        }
        return null;
    }

    private static KittenConfig WriteSyntheticStyleTts2Model(
        string modelPath,
        string voicesPath,
        string dtype,
        bool useWeightNormAndPyTorchLstm)
    {
        const int vocab = 178;
        const int bertEmbed = 16;
        const int bertHidden = 32;
        const int bertFfn = 64;
        const int maxPos = 64;
        const int hidden = 16;
        const int lstmH = 8;
        const int styleHalf = 16;
        const int styleDim = 32;
        const int asrCh = 8;
        const int decDim = 32;
        const int stftNFft = 8;
        const int stftHop = 2;
        const int stftBins = stftNFft / 2 + 1; // 5
        const int postCh = stftBins * 2;        // 10
        const int harmonics = 4;

        var cfg = new KittenConfig
        {
            Variant = "kokoro-82m",
            NToken = vocab,
            BertEmbedDim = bertEmbed,
            BertHiddenDim = bertHidden,
            BertFfnDim = bertFfn,
            BertNHeads = 2,
            BertNumLayers = 2,
            BertMaxPos = maxPos,
            HiddenDim = hidden,
            StyleDim = styleDim,
            LstmHidden = lstmH,
            TextEncoderCnnLayers = 3,
            PredictorLstmChainBlocks = 3,
            PredictorConvDim = hidden,
            AsrResChannels = asrCh,
            DecoderDim = decDim,
            DecodeBlockCount = 2,
            GeneratorChannels = [decDim, 16, 8],
            GeneratorUpsampleRates = [4, 2],
            GeneratorUpsampleKernels = [8, 4],
            ResBlockKernels = [3, 5],
            ResBlockDilations = [[1, 3], [1, 3]],
            IstftNFft = stftNFft,
            IstftHopSize = stftHop,
            NHarmonics = stftBins,
            HarmonicCount = harmonics,
            PostConvChannels = postCh,
            SampleRate = 24000,
            MaxDuration = 8,
            AllowHalfPrecisionWeights = dtype != "F32"
        };

        var tensors = new List<(string Name, int[] Shape)>();

        void AddWeight(string prefix, int[] shape)
        {
            if (useWeightNormAndPyTorchLstm)
            {
                tensors.Add(($"{prefix}.weight_g", [shape[0]]));
                tensors.Add(($"{prefix}.weight_v", shape));
            }
            else
            {
                tensors.Add(($"{prefix}.weight", shape));
            }
        }

        void AddLstm(string prefix, int inDim, int hDim)
        {
            if (useWeightNormAndPyTorchLstm)
            {
                tensors.Add(($"{prefix}.weight_ih_l0", [4 * hDim, inDim]));
                tensors.Add(($"{prefix}.weight_hh_l0", [4 * hDim, hDim]));
                tensors.Add(($"{prefix}.bias_ih_l0", [4 * hDim]));
                tensors.Add(($"{prefix}.bias_hh_l0", [4 * hDim]));
                tensors.Add(($"{prefix}.weight_ih_l0_reverse", [4 * hDim, inDim]));
                tensors.Add(($"{prefix}.weight_hh_l0_reverse", [4 * hDim, hDim]));
                tensors.Add(($"{prefix}.bias_ih_l0_reverse", [4 * hDim]));
                tensors.Add(($"{prefix}.bias_hh_l0_reverse", [4 * hDim]));
            }
            else
            {
                tensors.Add(($"{prefix}.W", [2, 4 * hDim, inDim]));
                tensors.Add(($"{prefix}.R", [2, 4 * hDim, hDim]));
                tensors.Add(($"{prefix}.B", [2, 8 * hDim]));
            }
        }

        void AddAdaIn(string prefix, int ch, bool includeNorm = true)
        {
            AddWeight($"{prefix}.fc", [2 * ch, styleHalf]);
            tensors.Add(($"{prefix}.fc.bias", [2 * ch]));
            if (includeNorm)
            {
                tensors.Add(($"{prefix}.norm.weight", [ch]));
                tensors.Add(($"{prefix}.norm.bias", [ch]));
            }
        }

        // ALBERT
        string albertP = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
        tensors.Add(("bert.embeddings.word_embeddings.weight", [vocab, bertEmbed]));
        tensors.Add(("bert.embeddings.token_type_embeddings.weight", [2, bertEmbed]));
        tensors.Add(("bert.embeddings.position_embeddings.weight", [maxPos, bertEmbed]));
        tensors.Add(("bert.embeddings.LayerNorm.weight", [bertEmbed]));
        tensors.Add(("bert.embeddings.LayerNorm.bias", [bertEmbed]));
        tensors.Add(("bert.encoder.embedding_hidden_mapping_in.weight", [bertHidden, bertEmbed]));
        tensors.Add(("bert.encoder.embedding_hidden_mapping_in.bias", [bertHidden]));
        tensors.Add((albertP + "attention.query.weight", [bertHidden, bertHidden]));
        tensors.Add((albertP + "attention.query.bias", [bertHidden]));
        tensors.Add((albertP + "attention.key.weight", [bertHidden, bertHidden]));
        tensors.Add((albertP + "attention.key.bias", [bertHidden]));
        tensors.Add((albertP + "attention.value.weight", [bertHidden, bertHidden]));
        tensors.Add((albertP + "attention.value.bias", [bertHidden]));
        tensors.Add((albertP + "attention.dense.weight", [bertHidden, bertHidden]));
        tensors.Add((albertP + "attention.dense.bias", [bertHidden]));
        tensors.Add((albertP + "attention.LayerNorm.weight", [bertHidden]));
        tensors.Add((albertP + "attention.LayerNorm.bias", [bertHidden]));
        tensors.Add((albertP + "ffn.weight", [bertFfn, bertHidden]));
        tensors.Add((albertP + "ffn.bias", [bertFfn]));
        tensors.Add((albertP + "ffn_output.weight", [bertHidden, bertFfn]));
        tensors.Add((albertP + "ffn_output.bias", [bertHidden]));
        tensors.Add((albertP + "full_layer_layer_norm.weight", [bertHidden]));
        tensors.Add((albertP + "full_layer_layer_norm.bias", [bertHidden]));
        tensors.Add(("bert_encoder.weight", [hidden, bertHidden]));
        tensors.Add(("bert_encoder.bias", [hidden]));

        // TextEncoder (3 CNN layers + 3 AdaIN LSTM blocks)
        tensors.Add(("text_encoder.embedding.weight", [vocab, hidden]));
        for (int i = 0; i < 3; i++)
        {
            AddWeight($"text_encoder.cnn.{i}.0", [hidden, hidden, 5]);
            tensors.Add(($"text_encoder.cnn.{i}.0.bias", [hidden]));
            tensors.Add(($"text_encoder.cnn.{i}.1.gamma", [hidden]));
            tensors.Add(($"text_encoder.cnn.{i}.1.beta", [hidden]));
        }
        AddLstm(useWeightNormAndPyTorchLstm ? "text_encoder.lstm" : "predictor.text_encoder.lstm", hidden, lstmH);
        for (int p = 0; p < 3; p++)
        {
            AddLstm($"predictor.text_encoder.lstms.{p * 2}", hidden + styleHalf, lstmH);
            tensors.Add(($"predictor.text_encoder.lstms.{p * 2 + 1}.fc.weight", [2 * hidden, styleHalf]));
            tensors.Add(($"predictor.text_encoder.lstms.{p * 2 + 1}.fc.bias", [2 * hidden]));
        }

        // Predictor
        AddLstm("predictor.lstm", hidden + styleHalf, lstmH);
        AddWeight("predictor.duration_proj.linear_layer", [cfg.MaxDuration, hidden]);
        tensors.Add(("predictor.duration_proj.linear_layer.bias", [cfg.MaxDuration]));
        AddLstm(useWeightNormAndPyTorchLstm ? "predictor.shared" : "shared.lstm", hidden + styleHalf, lstmH);

        foreach (var (br, proj) in new[] { ("predictor.F0", "predictor.F0_proj"), ("predictor.N", "predictor.N_proj") })
        {
            int chLow = hidden / 2;
            AddAdaIn($"{br}.0.norm1", hidden);
            AddWeight($"{br}.0.conv1", [hidden, hidden, 3]); tensors.Add(($"{br}.0.conv1.bias", [hidden]));
            AddAdaIn($"{br}.0.norm2", hidden, includeNorm: false);
            AddWeight($"{br}.0.conv2", [hidden, hidden, 3]); tensors.Add(($"{br}.0.conv2.bias", [hidden]));

            AddWeight($"{br}.1.conv1x1", [chLow, hidden, 1]);
            AddAdaIn($"{br}.1.norm1", hidden, includeNorm: false);
            AddWeight($"{br}.1.pool", [hidden, 1, 3]); tensors.Add(($"{br}.1.pool.bias", [hidden]));
            AddWeight($"{br}.1.conv1", [chLow, hidden, 3]); tensors.Add(($"{br}.1.conv1.bias", [chLow]));
            AddAdaIn($"{br}.1.norm2", chLow);
            AddWeight($"{br}.1.conv2", [chLow, chLow, 3]); tensors.Add(($"{br}.1.conv2.bias", [chLow]));

            AddAdaIn($"{br}.2.norm1", chLow);
            AddWeight($"{br}.2.conv1", [chLow, chLow, 3]); tensors.Add(($"{br}.2.conv1.bias", [chLow]));
            AddAdaIn($"{br}.2.norm2", chLow);
            AddWeight($"{br}.2.conv2", [chLow, chLow, 3]); tensors.Add(($"{br}.2.conv2.bias", [chLow]));

            AddWeight(proj, [1, chLow, 1]); tensors.Add(($"{proj}.bias", [1]));
        }

        // Decoder
        AddWeight("decoder.asr_res.0", [asrCh, hidden, 1]); tensors.Add(("decoder.asr_res.0.bias", [asrCh]));
        AddWeight("decoder.F0_conv", [1, 1, 3]); tensors.Add(("decoder.F0_conv.bias", [1]));
        AddWeight("decoder.N_conv", [1, 1, 3]); tensors.Add(("decoder.N_conv.bias", [1]));

        int encIn = hidden + 2;
        AddWeight("decoder.encode.conv1x1", [decDim, encIn, 1]);
        AddAdaIn("decoder.encode.norm1", encIn);
        AddWeight("decoder.encode.conv1", [decDim, encIn, 3]); tensors.Add(("decoder.encode.conv1.bias", [decDim]));
        AddAdaIn("decoder.encode.norm2", decDim);
        AddWeight("decoder.encode.conv2", [decDim, decDim, 3]); tensors.Add(("decoder.encode.conv2.bias", [decDim]));

        int decIn = decDim + asrCh + 2;
        for (int d = 0; d < 2; d++)
        {
            string dp = $"decoder.decode.{d}";
            AddWeight($"{dp}.conv1x1", [decDim, decIn, 1]);
            AddAdaIn($"{dp}.norm1", decIn);
            AddWeight($"{dp}.conv1", [decDim, decIn, 3]); tensors.Add(($"{dp}.conv1.bias", [decDim]));
            AddAdaIn($"{dp}.norm2", decDim);
            AddWeight($"{dp}.conv2", [decDim, decDim, 3]); tensors.Add(($"{dp}.conv2.bias", [decDim]));
            if (d == 1)
            {
                AddWeight($"{dp}.pool", [decIn, 1, 3]); tensors.Add(($"{dp}.pool.bias", [decIn]));
            }
        }

        // Generator (2 stages: 32->16 s=4 k=8, 16->8 s=2 k=4; 2 resblocks/stage k=3,5)
        AddWeight("decoder.generator.ups.0", [decDim, 16, 8]); tensors.Add(("decoder.generator.ups.0.bias", [16]));
        AddWeight("decoder.generator.ups.1", [16, 8, 4]); tensors.Add(("decoder.generator.ups.1.bias", [8]));
        AddWeight("decoder.generator.noise_convs.0", [16, postCh, 4]); tensors.Add(("decoder.generator.noise_convs.0.bias", [16]));
        AddWeight("decoder.generator.noise_convs.1", [8, postCh, 1]); tensors.Add(("decoder.generator.noise_convs.1.bias", [8]));

        void AddResBlock(string prefix, int ch, int k, int branches)
        {
            for (int j = 0; j < branches; j++)
            {
                AddAdaIn($"{prefix}.adain1.{j}", ch);
                AddAdaIn($"{prefix}.adain2.{j}", ch);
                tensors.Add(($"{prefix}.alpha1.{j}", [1, ch, 1]));
                tensors.Add(($"{prefix}.alpha2.{j}", [1, ch, 1]));
                AddWeight($"{prefix}.convs1.{j}", [ch, ch, k]); tensors.Add(($"{prefix}.convs1.{j}.bias", [ch]));
                AddWeight($"{prefix}.convs2.{j}", [ch, ch, k]); tensors.Add(($"{prefix}.convs2.{j}.bias", [ch]));
            }
        }

        AddResBlock("decoder.generator.noise_res.0", 16, 3, 3);
        AddResBlock("decoder.generator.noise_res.1", 8, 5, 3);
        AddResBlock("decoder.generator.resblocks.0", 16, 3, 2);
        AddResBlock("decoder.generator.resblocks.1", 16, 5, 2);
        AddResBlock("decoder.generator.resblocks.2", 8, 3, 2);
        AddResBlock("decoder.generator.resblocks.3", 8, 5, 2);

        AddWeight("decoder.generator.conv_post", [postCh, 8, 3]); tensors.Add(("decoder.generator.conv_post.bias", [postCh]));
        AddWeight("decoder.generator.m_source.l_linear", [1, harmonics]); tensors.Add(("decoder.generator.m_source.l_linear.bias", [1]));

        if (!useWeightNormAndPyTorchLstm)
        {
            tensors.Add(("decoder.generator.stft.weight_forward_real", [stftBins, 1, stftNFft]));
            tensors.Add(("decoder.generator.stft.weight_forward_imag", [stftBins, 1, stftNFft]));
            tensors.Add(("decoder.generator.stft.weight_backward_real", [stftBins, 1, stftNFft]));
            tensors.Add(("decoder.generator.stft.weight_backward_imag", [stftBins, 1, stftNFft]));
        }

        WriteSyntheticSafetensorsFile(modelPath, tensors, dtype, seed: 777);

        // Voices file in Kokoro [510, 1, styleDim] format
        WriteSyntheticSafetensorsFile(
            voicesPath,
            [("af_bella", [510, 1, styleDim]), ("af_heart", [510, 1, styleDim]), ("bella", [400, styleDim])],
            dtype,
            seed: 888);

        return cfg;
    }

    private static void WriteSyntheticSileroV5Safetensors(string path)
    {
        var specs = new List<(string Name, int[] Shape)>
        {
            ("stft.forward_basis_buffer", [258, 1, 256]),
            ("encoder.0.reparam_conv.weight", [128, 129, 3]),
            ("encoder.0.reparam_conv.bias", [128]),
            ("encoder.1.reparam_conv.weight", [64, 128, 3]),
            ("encoder.1.reparam_conv.bias", [64]),
            ("encoder.2.reparam_conv.weight", [64, 64, 3]),
            ("encoder.2.reparam_conv.bias", [64]),
            ("encoder.3.reparam_conv.weight", [128, 64, 3]),
            ("encoder.3.reparam_conv.bias", [128]),
            ("decoder.rnn.weight_ih", [512, 128]),
            ("decoder.rnn.weight_hh", [512, 128]),
            ("decoder.rnn.bias_ih", [512]),
            ("decoder.rnn.bias_hh", [512]),
            ("decoder.decoder.2.weight", [1, 128, 1]),
            ("decoder.decoder.2.bias", [1])
        };

        WriteSyntheticSafetensorsFile(path, specs, "F32", seed: 1234);
    }

    private static void WriteSyntheticSafetensorsFile(string path, List<(string Name, int[] Shape)> specs, string dtype, int seed)
    {
        int elemBytes = dtype == "F32" ? 4 : 2;
        ulong offset = 0;
        var sb = new StringBuilder("{");
        var counts = new List<int>(specs.Count);

        for (int i = 0; i < specs.Count; i++)
        {
            if (i > 0) sb.Append(',');
            ulong elems = 1;
            foreach (int d in specs[i].Shape) elems *= (ulong)d;
            ulong bytes = elems * (ulong)elemBytes;
            counts.Add(checked((int)elems));

            sb.Append(JsonSerializer.Serialize(specs[i].Name));
            sb.Append(':');
            sb.Append($$"""{"dtype":"{{dtype}}","shape":[{{string.Join(',', specs[i].Shape)}}],"data_offsets":[{{offset}},{{offset + bytes}}]}""");
            offset += bytes;
        }
        sb.Append('}');

        byte[] headerBytes = Encoding.UTF8.GetBytes(sb.ToString());
        var rng = new Random(seed);

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);
        bw.Write((ulong)headerBytes.Length);
        bw.Write(headerBytes);

        for (int t = 0; t < specs.Count; t++)
        {
            bool isPositiveScale = specs[t].Name.Contains("alpha", StringComparison.Ordinal)
                                || specs[t].Name.EndsWith(".weight_g", StringComparison.Ordinal);
            int n = counts[t];
            for (int i = 0; i < n; i++)
            {
                float val = isPositiveScale
                    ? (float)(0.5 + rng.NextDouble() * 0.5)
                    : (float)(rng.NextDouble() * 0.08 - 0.04);

                if (dtype == "F32")
                {
                    bw.Write(val);
                }
                else if (dtype == "F16")
                {
                    bw.Write(BitConverter.HalfToUInt16Bits((Half)val));
                }
                else
                {
                    bw.Write((ushort)(BitConverter.SingleToUInt32Bits(val) >> 16));
                }
            }
        }
    }

    private sealed class ScriptedVad : IVoiceActivityDetector
    {
        public int SampleRate => 16000;
        public int ChunkSamples { get; }
        public bool IsNeural => false;
        public float NextProbability { get; set; }

        public ScriptedVad(int chunkSamples) => ChunkSamples = chunkSamples;
        public float ProcessChunk(ReadOnlySpan<float> pcmChunk) => NextProbability;
        public void Reset() => NextProbability = 0f;
        public void Dispose() { }
    }

    private sealed class MockRecognizer : ISpeechRecognizer
    {
        private readonly string _text;
        public int SampleRate => 16000;
        public bool SupportsLocalDecoding => true;
        public string ActiveBackend => "Mock";
        public MockRecognizer(string text) => _text = text;

        public Task<string> TranscribeAsync(ReadOnlyMemory<float> audio, int sampleRate, string? language = null, CancellationToken cancellationToken = default)
            => Task.FromResult(_text);

        public Task<TranscriptionResult> TranscribeDetailedAsync(ReadOnlyMemory<float> audio, int sampleRate, string? language = null, CancellationToken cancellationToken = default)
            => Task.FromResult(new TranscriptionResult(_text, language ?? "en"));

        public void Dispose() { }
    }

    private sealed class RecordingOutputSink : IAudioOutputSink
    {
        private int _stopCount;
        private int _samplesWritten;
        public int SampleRate { get; }
        public int StopCount => Volatile.Read(ref _stopCount);
        public int SamplesWritten => Volatile.Read(ref _samplesWritten);

        public RecordingOutputSink(int sampleRate) => SampleRate = sampleRate;

        public ValueTask WriteAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Interlocked.Add(ref _samplesWritten, samples.Length);
            return ValueTask.CompletedTask;
        }

        public void Stop() => Interlocked.Increment(ref _stopCount);
        public void Dispose() { }
    }

    private sealed class DelegateHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> _fn;
        public DelegateHttpHandler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> fn) => _fn = fn;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) => _fn(request, cancellationToken);
    }
}
