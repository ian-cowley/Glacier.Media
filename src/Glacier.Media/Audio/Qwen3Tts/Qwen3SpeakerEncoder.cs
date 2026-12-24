namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.IO;
using System.Security.Cryptography;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Pure-C# .NET 10 NativeAOT <c>ECAPA-TDNN</c> speaker encoder for <c>Qwen3-TTS-12Hz-1.7B-Base</c>.
/// Extracts a 2048-dim speaker identity vector from a 3–15 s reference WAV using exact
/// librosa Slaney-normalized 128-bin log-mel spectrograms (<c>n_fft=1024, hop=256, sr=24000</c>).
/// </summary>
public sealed unsafe class Qwen3SpeakerEncoder
{
    public const int SampleRate = 24000;
    public const int NumMels = 128;
    public const int NFft = 1024;
    public const int HopSize = 256;
    public const int WinSize = 1024;
    public const int MaxReferenceSamples = SampleRate * 15;
    private const int MaxCacheEntries = 32;

    private readonly float[] _b0W;
    private readonly float[] _b0B;
    private readonly SeRes2Block[] _seRes2Blocks;
    private readonly float[] _mfaW;
    private readonly float[] _mfaB;
    private readonly float[] _aspTdnnW;
    private readonly float[] _aspTdnnB;
    private readonly float[] _aspConvW;
    private readonly float[] _aspConvB;
    private readonly float[] _fcW;
    private readonly float[] _fcB;

    private readonly float[] _hannWindow;
    private readonly float[] _melBasis; // [128, 513]
    private readonly int _encDim;
    private readonly int _hiddenCh;
    private readonly int _mfaCh;
    private readonly int _aspAttnCh;
    private readonly ConcurrentDictionary<string, float[]> _embeddingCache = new(StringComparer.Ordinal);

    public int EmbeddingDim => _encDim;

    private sealed class SeRes2Block
    {
        public required float[] Tdnn1W;
        public required float[] Tdnn1B;
        public required float[][] Res2W;
        public required float[][] Res2B;
        public required float[] Tdnn2W;
        public required float[] Tdnn2B;
        public required float[] Se1W;
        public required float[] Se1B;
        public required float[] Se2W;
        public required float[] Se2B;
        public required int Dilation;
        public required int Scale;
    }

    public static bool HasSpeakerEncoder(SafetensorsFile file)
        => file.ContainsTensor("speaker_encoder.blocks.0.conv.weight");

    internal Qwen3SpeakerEncoder(Qwen3WeightContext weights, int expectedEncDim = 2048)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _b0W = weights.ReadFloatArray("speaker_encoder.blocks.0.conv.weight");
        _b0B = weights.ReadFloatArray("speaker_encoder.blocks.0.conv.bias");
        _hiddenCh = _b0B.Length;

        int[] dilations = [2, 3, 4];
        _seRes2Blocks = new SeRes2Block[3];
        for (int b = 1; b <= 3; b++)
        {
            string p = $"speaker_encoder.blocks.{b}";
            const int Scale = 8;
            var res2W = new float[Scale - 1][];
            var res2B = new float[Scale - 1][];
            for (int r = 0; r < Scale - 1; r++)
            {
                res2W[r] = weights.ReadFloatArray($"{p}.res2net_block.blocks.{r}.conv.weight");
                res2B[r] = weights.ReadFloatArray($"{p}.res2net_block.blocks.{r}.conv.bias");
            }
            _seRes2Blocks[b - 1] = new SeRes2Block
            {
                Tdnn1W = weights.ReadFloatArray($"{p}.tdnn1.conv.weight"),
                Tdnn1B = weights.ReadFloatArray($"{p}.tdnn1.conv.bias"),
                Res2W = res2W,
                Res2B = res2B,
                Tdnn2W = weights.ReadFloatArray($"{p}.tdnn2.conv.weight"),
                Tdnn2B = weights.ReadFloatArray($"{p}.tdnn2.conv.bias"),
                Se1W = weights.ReadFloatArray($"{p}.se_block.conv1.weight"),
                Se1B = weights.ReadFloatArray($"{p}.se_block.conv1.bias"),
                Se2W = weights.ReadFloatArray($"{p}.se_block.conv2.weight"),
                Se2B = weights.ReadFloatArray($"{p}.se_block.conv2.bias"),
                Dilation = dilations[b - 1],
                Scale = Scale
            };
        }

        _mfaW = weights.ReadFloatArray("speaker_encoder.mfa.conv.weight");
        _mfaB = weights.ReadFloatArray("speaker_encoder.mfa.conv.bias");
        _mfaCh = _mfaB.Length;

        _aspTdnnW = weights.ReadFloatArray("speaker_encoder.asp.tdnn.conv.weight");
        _aspTdnnB = weights.ReadFloatArray("speaker_encoder.asp.tdnn.conv.bias");
        _aspAttnCh = _aspTdnnB.Length;
        _aspConvW = weights.ReadFloatArray("speaker_encoder.asp.conv.weight");
        _aspConvB = weights.ReadFloatArray("speaker_encoder.asp.conv.bias");

        _fcW = weights.ReadFloatArray("speaker_encoder.fc.weight");
        _fcB = weights.ReadFloatArray("speaker_encoder.fc.bias");
        _encDim = _fcB.Length > 0 ? _fcB.Length : expectedEncDim;

        _hannWindow = BuildPeriodicHannWindow(WinSize);
        _melBasis = BuildSlaneyMelFilterbank(SampleRate, NFft, NumMels, fMin: 0.0, fMax: 12000.0);
    }

    public float[] ExtractEmbeddingFromWavCached(ReadOnlySpan<byte> wavBytes)
    {
        string key = Convert.ToHexString(SHA256.HashData(wavBytes));
        if (_embeddingCache.TryGetValue(key, out float[]? cached))
            return cached;

        float[] pcm24k = LoadWavTo24kMono(wavBytes);
        float[] emb = ExtractEmbedding(pcm24k);

        if (_embeddingCache.Count >= MaxCacheEntries)
            _embeddingCache.Clear();
        _embeddingCache[key] = emb;
        return emb;
    }

    public float[] ExtractEmbedding(ReadOnlySpan<float> pcm24k)
    {
        if (pcm24k.Length < NFft)
            throw new ArgumentException($"Reference audio too short ({pcm24k.Length} samples < {NFft}).", nameof(pcm24k));

        float[] mel = ComputeMelSpectrogram(pcm24k, out int T);
        return ForwardFromMel(mel, T);
    }

    internal float[] ForwardFromMel(float[] mel, int T)
    {
        // blocks.0: TDNN (128 -> 512, k=5, d=1, reflect) + ReLU
        float[] h = ReflectConv1d(mel, _b0W, _b0B, NumMels, _hiddenCh, T, kernelSize: 5, dilation: 1);
        ReluInPlace(h);

        // blocks.1..3: SE-Res2Net blocks + MFA concat
        var mfaInput = new float[checked(3 * _hiddenCh * T)];
        for (int i = 0; i < 3; i++)
        {
            SeRes2Block blk = _seRes2Blocks[i];
            float[] res = h;

            float[] x = ReflectConv1d(h, blk.Tdnn1W, blk.Tdnn1B, _hiddenCh, _hiddenCh, T, kernelSize: 1, dilation: 1);
            ReluInPlace(x);

            // Res2Net block (scale = 8)
            int chPart = _hiddenCh / blk.Scale;
            var r2Out = new float[x.Length];
            var prevOut = new float[chPart * T];
            var partIn = new float[chPart * T];

            // Chunk 0 passes straight through
            Array.Copy(x, 0, r2Out, 0, chPart * T);
            for (int c = 1; c < blk.Scale; c++)
            {
                Array.Copy(x, c * chPart * T, partIn, 0, chPart * T);
                if (c >= 2)
                {
                    for (int k = 0; k < partIn.Length; k++)
                        partIn[k] += prevOut[k];
                }
                float[] convPart = ReflectConv1d(partIn, blk.Res2W[c - 1], blk.Res2B[c - 1], chPart, chPart, T, kernelSize: 3, dilation: blk.Dilation);
                ReluInPlace(convPart);
                Array.Copy(convPart, 0, r2Out, c * chPart * T, chPart * T);
                Array.Copy(convPart, 0, prevOut, 0, chPart * T);
            }

            x = ReflectConv1d(r2Out, blk.Tdnn2W, blk.Tdnn2B, _hiddenCh, _hiddenCh, T, kernelSize: 1, dilation: 1);
            ReluInPlace(x);

            // Squeeze-Excitation block
            var mean = new float[_hiddenCh];
            for (int c = 0; c < _hiddenCh; c++)
            {
                int off = c * T;
                double s = 0.0;
                for (int t = 0; t < T; t++)
                    s += x[off + t];
                mean[c] = (float)(s / T);
            }

            int seMid = blk.Se1B.Length;
            var seH = new float[seMid];
            KittenTensorOps.Linear(mean, blk.Se1W, blk.Se1B, seH, _hiddenCh, seMid);
            ReluInPlace(seH);

            var seGate = new float[_hiddenCh];
            KittenTensorOps.Linear(seH, blk.Se2W, blk.Se2B, seGate, seMid, _hiddenCh);
            for (int c = 0; c < _hiddenCh; c++)
            {
                float g = 1.0f / (1.0f + MathF.Exp(-seGate[c]));
                int off = c * T;
                for (int t = 0; t < T; t++)
                    x[off + t] = x[off + t] * g + res[off + t];
            }

            h = x;
            Array.Copy(h, 0, mfaInput, i * _hiddenCh * T, _hiddenCh * T);
        }

        // MFA: Conv1x1 (1536 -> 1536) + ReLU
        float[] mfa = ReflectConv1d(mfaInput, _mfaW, _mfaB, _mfaCh, _mfaCh, T, kernelSize: 1, dilation: 1);
        ReluInPlace(mfa);

        // Attentive Statistics Pooling (ASP)
        var gMean = new float[_mfaCh];
        var gStd = new float[_mfaCh];
        for (int c = 0; c < _mfaCh; c++)
        {
            int off = c * T;
            double sum = 0.0;
            for (int t = 0; t < T; t++)
                sum += mfa[off + t];
            float m = (float)(sum / T);
            double vSum = 0.0;
            for (int t = 0; t < T; t++)
            {
                double d = mfa[off + t] - m;
                vSum += d * d;
            }
            gMean[c] = m;
            gStd[c] = MathF.Sqrt(MathF.Max((float)(vSum / T), 1e-12f));
        }

        // Cat [mfa, mean, std] -> [3 * mfaCh, T]
        var aspIn = new float[checked(3 * _mfaCh * T)];
        Array.Copy(mfa, 0, aspIn, 0, _mfaCh * T);
        for (int c = 0; c < _mfaCh; c++)
        {
            float m = gMean[c];
            float sd = gStd[c];
            int mOff = (_mfaCh + c) * T;
            int sOff = (2 * _mfaCh + c) * T;
            for (int t = 0; t < T; t++)
            {
                aspIn[mOff + t] = m;
                aspIn[sOff + t] = sd;
            }
        }

        // asp.tdnn (TimeDelayNetBlock = Conv1x1 + ReLU) -> Tanh -> asp.conv (Conv1x1)
        float[] attn = ReflectConv1d(aspIn, _aspTdnnW, _aspTdnnB, 3 * _mfaCh, _aspAttnCh, T, kernelSize: 1, dilation: 1);
        for (int i = 0; i < attn.Length; i++)
            attn[i] = MathF.Tanh(MathF.Max(0f, attn[i]));
        attn = ReflectConv1d(attn, _aspConvW, _aspConvB, _aspAttnCh, _mfaCh, T, kernelSize: 1, dilation: 1);

        // Softmax over time per channel + weighted mean/std
        var pooled = new float[2 * _mfaCh];
        Parallel.For(0, _mfaCh, c =>
        {
            int off = c * T;
            float maxVal = float.NegativeInfinity;
            for (int t = 0; t < T; t++)
            {
                if (attn[off + t] > maxVal) maxVal = attn[off + t];
            }
            double sumE = 0.0;
            for (int t = 0; t < T; t++)
            {
                float e = MathF.Exp(attn[off + t] - maxVal);
                attn[off + t] = e;
                sumE += e;
            }
            float inv = (float)(1.0 / Math.Max(sumE, 1e-12));
            double wm = 0.0;
            for (int t = 0; t < T; t++)
            {
                float w = attn[off + t] * inv;
                attn[off + t] = w;
                wm += w * mfa[off + t];
            }
            double wv = 0.0;
            for (int t = 0; t < T; t++)
            {
                double d = mfa[off + t] - wm;
                wv += attn[off + t] * d * d;
            }
            pooled[c] = (float)wm;
            pooled[_mfaCh + c] = MathF.Sqrt(MathF.Max((float)wv, 1e-12f));
        });

        // Final linear projection: [3072] -> [2048]
        var embedding = new float[_encDim];
        KittenTensorOps.Linear(pooled, _fcW, _fcB, embedding, 2 * _mfaCh, _encDim);
        return embedding;
    }

    public float[] ComputeMelSpectrogram(ReadOnlySpan<float> pcm24k, out int numFrames)
    {
        int pad = (NFft - HopSize) / 2; // 384
        int paddedLen = pcm24k.Length + 2 * pad;
        var padded = new float[paddedLen];

        // Exact torch F.pad(..., (pad, pad), mode="reflect")
        for (int i = 0; i < pad; i++)
        {
            int srcL = Math.Min(pcm24k.Length - 1, pad - i);
            padded[i] = pcm24k[srcL];
            int srcR = Math.Max(0, pcm24k.Length - 2 - i);
            padded[pad + pcm24k.Length + i] = pcm24k[srcR];
        }
        pcm24k.CopyTo(padded.AsSpan(pad, pcm24k.Length));

        numFrames = (paddedLen - NFft) / HopSize + 1;
        const int Bins = NFft / 2 + 1; // 513
        var mel = new float[checked(NumMels * numFrames)];
        int T = numFrames;

        Parallel.For(0, T, frame =>
        {
            int start = frame * HopSize;
            float[] re = new float[NFft];
            float[] im = new float[NFft];
            for (int n = 0; n < NFft; n++)
                re[n] = padded[start + n] * _hannWindow[n];

            Radix2Fft(re, im);

            float[] mag = new float[Bins];
            for (int k = 0; k < Bins; k++)
                mag[k] = MathF.Sqrt(re[k] * re[k] + im[k] * im[k] + 1e-9f);

            for (int m = 0; m < NumMels; m++)
            {
                int row = m * Bins;
                float sum = 0f;
                for (int k = 0; k < Bins; k++)
                    sum += _melBasis[row + k] * mag[k];
                mel[m * T + frame] = MathF.Log(MathF.Max(sum, 1e-5f));
            }
        });

        return mel;
    }

    public static float[] LoadWavTo24kMono(ReadOnlySpan<byte> wavBytes)
    {
        if (wavBytes.Length < 44 ||
            wavBytes[0] != (byte)'R' || wavBytes[1] != (byte)'I' || wavBytes[2] != (byte)'F' || wavBytes[3] != (byte)'F' ||
            wavBytes[8] != (byte)'W' || wavBytes[9] != (byte)'A' || wavBytes[10] != (byte)'V' || wavBytes[11] != (byte)'E')
        {
            throw new InvalidDataException("Invalid RIFF/WAVE header in reference audio.");
        }

        int pos = 12;
        ushort audioFormat = 0;
        ushort channels = 0;
        int sampleRate = 0;
        ushort bitsPerSample = 0;
        ReadOnlySpan<byte> dataSpan = default;

        while (pos + 8 <= wavBytes.Length)
        {
            uint chunkId = BinaryPrimitives.ReadUInt32LittleEndian(wavBytes.Slice(pos, 4));
            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(wavBytes.Slice(pos + 4, 4));
            int bodyStart = pos + 8;
            if (bodyStart + chunkSize > wavBytes.Length)
                chunkSize = (uint)(wavBytes.Length - bodyStart);

            if (chunkId == 0x20746D66u && chunkSize >= 16) // "fmt "
            {
                audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(wavBytes.Slice(bodyStart, 2));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(wavBytes.Slice(bodyStart + 2, 2));
                sampleRate = (int)BinaryPrimitives.ReadUInt32LittleEndian(wavBytes.Slice(bodyStart + 4, 4));
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(wavBytes.Slice(bodyStart + 14, 2));
            }
            else if (chunkId == 0x61746164u) // "data"
            {
                dataSpan = wavBytes.Slice(bodyStart, (int)chunkSize);
            }

            pos = bodyStart + (int)chunkSize + ((chunkSize & 1) != 0 ? 1 : 0);
        }

        if (channels == 0 || sampleRate <= 0 || dataSpan.IsEmpty)
            throw new InvalidDataException("WAV file missing valid fmt or data chunk.");

        int bytesPerSample = bitsPerSample / 8;
        int frameBytes = channels * bytesPerSample;
        int numFrames = frameBytes > 0 ? dataSpan.Length / frameBytes : 0;
        var mono = new float[numFrames];

        for (int f = 0; f < numFrames; f++)
        {
            double sum = 0.0;
            int fOff = f * frameBytes;
            for (int c = 0; c < channels; c++)
            {
                int sOff = fOff + c * bytesPerSample;
                float v = (audioFormat, bitsPerSample) switch
                {
                    (1, 16) => BinaryPrimitives.ReadInt16LittleEndian(dataSpan.Slice(sOff, 2)) / 32768.0f,
                    (1, 24) => (((sbyte)dataSpan[sOff + 2] << 16) | (dataSpan[sOff + 1] << 8) | dataSpan[sOff]) / 8388608.0f,
                    (3, 32) => BinaryPrimitives.ReadSingleLittleEndian(dataSpan.Slice(sOff, 4)),
                    _ => throw new NotSupportedException($"Unsupported WAV format={audioFormat}, bits={bitsPerSample}.")
                };
                sum += v;
            }
            mono[f] = Math.Clamp((float)(sum / channels), -1.0f, 1.0f);
        }

        if (sampleRate != SampleRate)
        {
            int dstLen = (int)Math.Round((double)mono.Length * SampleRate / sampleRate);
            var resampled = new float[Math.Min(dstLen, MaxReferenceSamples)];
            double ratio = (double)(mono.Length - 1) / Math.Max(1, dstLen - 1);
            for (int i = 0; i < resampled.Length; i++)
            {
                double srcPos = i * ratio;
                int i0 = (int)srcPos;
                int i1 = Math.Min(i0 + 1, mono.Length - 1);
                float frac = (float)(srcPos - i0);
                resampled[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
            }
            return resampled;
        }

        if (mono.Length > MaxReferenceSamples)
        {
            var trimmed = new float[MaxReferenceSamples];
            Array.Copy(mono, 0, trimmed, 0, MaxReferenceSamples);
            return trimmed;
        }
        return mono;
    }

    private static float[] ReflectConv1d(
        float[] input,
        float[] weight,
        float[] bias,
        int inCh,
        int outCh,
        int T,
        int kernelSize,
        int dilation)
    {
        var output = new float[checked(outCh * T)];
        if (kernelSize == 1)
        {
            KittenTensorOps.Conv1D(input, weight, bias, output, inCh, outCh, T, kernelSize: 1, padding: 0, stride: 1, dilation: 1);
            return output;
        }

        int pad = ((kernelSize - 1) * dilation) / 2;
        int paddedLen = T + 2 * pad;
        var padded = new float[checked(inCh * paddedLen)];
        for (int c = 0; c < inCh; c++)
        {
            int srcOff = c * T;
            int dstOff = c * paddedLen;
            for (int i = 0; i < pad; i++)
            {
                int lIdx = T > 1 ? (pad - i) % (2 * (T - 1)) : 0;
                if (lIdx >= T) lIdx = 2 * (T - 1) - lIdx;
                padded[dstOff + i] = input[srcOff + Math.Clamp(lIdx, 0, T - 1)];

                int rIdx = T > 1 ? (T - 2 - i) : 0;
                if (rIdx < 0) rIdx = Math.Abs(rIdx) % (2 * Math.Max(1, T - 1));
                if (rIdx >= T) rIdx = 2 * (T - 1) - rIdx;
                padded[dstOff + pad + T + i] = input[srcOff + Math.Clamp(rIdx, 0, T - 1)];
            }
            Array.Copy(input, srcOff, padded, dstOff + pad, T);
        }

        KittenTensorOps.Conv1D(padded, weight, bias, output, inCh, outCh, paddedLen, kernelSize, padding: 0, stride: 1, dilation: dilation);
        return output;
    }

    private static void ReluInPlace(float[] data)
    {
        for (int i = 0; i < data.Length; i++)
            if (data[i] < 0f) data[i] = 0f;
    }

    private static float[] BuildPeriodicHannWindow(int n)
    {
        var w = new float[n];
        for (int i = 0; i < n; i++)
            w[i] = (float)(0.5 * (1.0 - Math.Cos(2.0 * Math.PI * i / n)));
        return w;
    }

    // Exact librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk=False, norm='slaney').
    private static float[] BuildSlaneyMelFilterbank(int sr, int nFft, int nMels, double fMin, double fMax)
    {
        const double FSp = 200.0 / 3.0;
        const double MinLogHz = 1000.0;
        const double MinLogMel = MinLogHz / FSp; // 15.0
        double logStep = Math.Log(6.4) / 27.0;

        double HzToMel(double hz) => hz < MinLogHz ? hz / FSp : MinLogMel + Math.Log(hz / MinLogHz) / logStep;
        double MelToHz(double mel) => mel < MinLogMel ? mel * FSp : MinLogHz * Math.Exp((mel - MinLogMel) * logStep);

        double melMin = HzToMel(fMin);
        double melMax = HzToMel(fMax);
        var melF = new double[nMels + 2];
        for (int i = 0; i < melF.Length; i++)
            melF[i] = MelToHz(melMin + (melMax - melMin) * i / (nMels + 1));

        int bins = nFft / 2 + 1;
        var fftFreqs = new double[bins];
        for (int k = 0; k < bins; k++)
            fftFreqs[k] = k * ((double)sr / nFft);

        var weights = new float[nMels * bins];
        for (int m = 0; m < nMels; m++)
        {
            double f0 = melF[m];
            double f1 = melF[m + 1];
            double f2 = melF[m + 2];
            double enorm = 2.0 / Math.Max(f2 - f0, 1e-12);
            double dLow = Math.Max(f1 - f0, 1e-12);
            double dHigh = Math.Max(f2 - f1, 1e-12);
            int row = m * bins;
            for (int k = 0; k < bins; k++)
            {
                double f = fftFreqs[k];
                double lower = (f - f0) / dLow;
                double upper = (f2 - f) / dHigh;
                double val = Math.Max(0.0, Math.Min(lower, upper)) * enorm;
                weights[row + k] = (float)val;
            }
        }
        return weights;
    }

    private static void Radix2Fft(float[] re, float[] im)
    {
        int n = re.Length;
        // Bit-reversal permutation
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1)
                j ^= bit;
            j ^= bit;
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }

        for (int len = 2; len <= n; len <<= 1)
        {
            double ang = -2.0 * Math.PI / len;
            double wlenRe = Math.Cos(ang);
            double wlenIm = Math.Sin(ang);
            int half = len >> 1;
            for (int i = 0; i < n; i += len)
            {
                double wRe = 1.0, wIm = 0.0;
                for (int j = 0; j < half; j++)
                {
                    int u = i + j;
                    int v = u + half;
                    double vRe = re[v] * wRe - im[v] * wIm;
                    double vIm = re[v] * wIm + im[v] * wRe;
                    float uRe = re[u];
                    float uIm = im[u];
                    re[u] = (float)(uRe + vRe);
                    im[u] = (float)(uIm + vIm);
                    re[v] = (float)(uRe - vRe);
                    im[v] = (float)(uIm - vIm);
                    double nextRe = wRe * wlenRe - wIm * wlenIm;
                    wIm = wRe * wlenIm + wIm * wlenRe;
                    wRe = nextRe;
                }
            }
        }
    }
}
