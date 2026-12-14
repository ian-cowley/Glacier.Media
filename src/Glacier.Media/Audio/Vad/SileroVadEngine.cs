namespace Glacier.Media.Audio.Vad;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Pure C# Native AOT implementation of the Silero VAD v5/v6 streaming neural architecture (~309K parameters).
/// Executes 32 ms 16 kHz chunks (512 samples + 64-sample context + 64-sample right reflect-pad) through:
/// STFT Conv1d (<c>[258, 1, 256]</c>, s=128) -&gt; magnitude (<c>[129, 4]</c>) -&gt; 4x Conv1d+ReLU encoder
/// (<c>129-&gt;128-&gt;64(s2)-&gt;64(s2)-&gt;128</c>) -&gt; stateful unidirectional LSTM(128) -&gt; ReLU -&gt; Conv1d(128-&gt;1) -&gt; Sigmoid,
/// with zero heap allocations per chunk after initialization.
/// </summary>
public sealed unsafe class SileroVadEngine : IVoiceActivityDetector
{
    public const int DefaultSampleRate = 16000;
    public const int DefaultChunkSamples = 512; // 32 ms @ 16 kHz
    public const int ContextSamples = 64;
    private const int PaddedInputSamples = ContextSamples + DefaultChunkSamples + ContextSamples; // 640
    private const int StftOutChannels = 258;
    private const int StftBins = 129;
    private const int StftFrames = 4;
    private const int LstmDim = 128;

    private readonly float[] _stftBasis; // [258, 1, 256]
    private readonly float[] _enc0W;     // [128, 129, 3]
    private readonly float[] _enc0B;     // [128]
    private readonly float[] _enc1W;     // [64, 128, 3]
    private readonly float[] _enc1B;     // [64]
    private readonly float[] _enc2W;     // [64, 64, 3]
    private readonly float[] _enc2B;     // [64]
    private readonly float[] _enc3W;     // [128, 64, 3]
    private readonly float[] _enc3B;     // [128]

    private readonly float[] _lstmWih;   // [512, 128] (PyTorch i,f,c,o gate order)
    private readonly float[] _lstmWhh;   // [512, 128]
    private readonly float[] _lstmBias;  // [512] (bias_ih + bias_hh)

    private readonly float[] _outW;      // [1, 128, 1]
    private readonly float[] _outB;      // [1]

    // Recurrent state & preallocated zero-GC scratch buffers
    private readonly float[] _context = new float[ContextSamples];
    private readonly float[] _hState = new float[LstmDim];
    private readonly float[] _cState = new float[LstmDim];

    private readonly float[] _paddedBuf = new float[PaddedInputSamples];
    private readonly float[] _stftOut = new float[StftOutChannels * StftFrames];
    private readonly float[] _magBuf = new float[StftBins * StftFrames];
    private readonly float[] _enc0Out = new float[128 * 4];
    private readonly float[] _enc1Out = new float[64 * 2];
    private readonly float[] _enc2Out = new float[64 * 1];
    private readonly float[] _enc3Out = new float[128 * 1];
    private readonly float[] _gatesBuf = new float[4 * LstmDim];
    private readonly float[] _reluH = new float[LstmDim];
    private bool _disposed;

    public int SampleRate => DefaultSampleRate;
    public int ChunkSamples => DefaultChunkSamples;
    public bool IsNeural => true;

    /// <summary>
    /// Loads Silero VAD v5/v6 weights from a Safetensors file and immediately releases the file handle.
    /// </summary>
    public SileroVadEngine(string modelPath, bool allowHalfPrecision = true)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Silero VAD Safetensors model not found: {modelPath}", modelPath);

        using var sf = SafetensorsFile.Open(modelPath);

        _stftBasis = LoadFirstAvailable(sf, ["stft.forward_basis_buffer", "stft.conv.weight"], StftOutChannels * 256, allowHalfPrecision);

        _enc0W = LoadFirstAvailable(sf, ["encoder.0.reparam_conv.weight", "encoder.0.weight"], 128 * 129 * 3, allowHalfPrecision);
        _enc0B = LoadFirstAvailable(sf, ["encoder.0.reparam_conv.bias", "encoder.0.bias"], 128, allowHalfPrecision);
        _enc1W = LoadFirstAvailable(sf, ["encoder.1.reparam_conv.weight", "encoder.1.weight"], 64 * 128 * 3, allowHalfPrecision);
        _enc1B = LoadFirstAvailable(sf, ["encoder.1.reparam_conv.bias", "encoder.1.bias"], 64, allowHalfPrecision);
        _enc2W = LoadFirstAvailable(sf, ["encoder.2.reparam_conv.weight", "encoder.2.weight"], 64 * 64 * 3, allowHalfPrecision);
        _enc2B = LoadFirstAvailable(sf, ["encoder.2.reparam_conv.bias", "encoder.2.bias"], 64, allowHalfPrecision);
        _enc3W = LoadFirstAvailable(sf, ["encoder.3.reparam_conv.weight", "encoder.3.weight"], 128 * 64 * 3, allowHalfPrecision);
        _enc3B = LoadFirstAvailable(sf, ["encoder.3.reparam_conv.bias", "encoder.3.bias"], 128, allowHalfPrecision);

        _lstmWih = LoadFirstAvailable(sf, ["decoder.rnn.weight_ih", "decoder.lstm.weight_ih_l0"], 4 * LstmDim * LstmDim, allowHalfPrecision);
        _lstmWhh = LoadFirstAvailable(sf, ["decoder.rnn.weight_hh", "decoder.lstm.weight_hh_l0"], 4 * LstmDim * LstmDim, allowHalfPrecision);

        float[] bIh = LoadFirstAvailable(sf, ["decoder.rnn.bias_ih", "decoder.lstm.bias_ih_l0"], 4 * LstmDim, allowHalfPrecision);
        float[] bHh = LoadFirstAvailable(sf, ["decoder.rnn.bias_hh", "decoder.lstm.bias_hh_l0"], 4 * LstmDim, allowHalfPrecision);
        _lstmBias = new float[4 * LstmDim];
        for (int i = 0; i < _lstmBias.Length; i++)
            _lstmBias[i] = bIh[i] + bHh[i];

        _outW = LoadFirstAvailable(sf, ["decoder.decoder.2.weight", "decoder.output.weight"], 128, allowHalfPrecision);
        _outB = LoadFirstAvailable(sf, ["decoder.decoder.2.bias", "decoder.output.bias"], 1, allowHalfPrecision);
    }

    /// <inheritdoc />
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float ProcessChunk(ReadOnlySpan<float> pcmChunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (pcmChunk.Length != DefaultChunkSamples)
            throw new ArgumentException($"SileroVadEngine requires exactly {DefaultChunkSamples} samples (32 ms @ 16 kHz), got {pcmChunk.Length}.", nameof(pcmChunk));

        // 1. Assemble [64 context | 512 chunk | 64 right reflect-pad] = 640 samples
        _context.AsSpan().CopyTo(_paddedBuf.AsSpan(0, ContextSamples));
        pcmChunk.CopyTo(_paddedBuf.AsSpan(ContextSamples, DefaultChunkSamples));
        for (int i = 0; i < ContextSamples; i++)
        {
            // Right reflection around index 575 (last sample of chunk)
            _paddedBuf[ContextSamples + DefaultChunkSamples + i] = _paddedBuf[ContextSamples + DefaultChunkSamples - 2 - i];
        }
        // Update rolling 64-sample context tail
        pcmChunk.Slice(DefaultChunkSamples - ContextSamples, ContextSamples).CopyTo(_context);

        // 2. STFT Conv1d: [1, 640] -> [258, 4] (k=256, stride=128, pad=0) -> magnitude [129, 4]
        Conv1DSingleThread(_paddedBuf, _stftBasis, ReadOnlySpan<float>.Empty, _stftOut, 1, StftOutChannels, PaddedInputSamples, 256, padding: 0, stride: 128);

        for (int c = 0; c < StftBins; c++)
        {
            int rOff = c * StftFrames;
            int iOff = (StftBins + c) * StftFrames;
            for (int t = 0; t < StftFrames; t++)
            {
                float r = _stftOut[rOff + t];
                float im = _stftOut[iOff + t];
                _magBuf[rOff + t] = MathF.Sqrt(r * r + im * im);
            }
        }

        // 3. 4-layer Conv1d + ReLU encoder
        Conv1DSingleThread(_magBuf, _enc0W, _enc0B, _enc0Out, 129, 128, 4, 3, padding: 1, stride: 1);
        ReluInPlace(_enc0Out);

        Conv1DSingleThread(_enc0Out, _enc1W, _enc1B, _enc1Out, 128, 64, 4, 3, padding: 1, stride: 2);
        ReluInPlace(_enc1Out);

        Conv1DSingleThread(_enc1Out, _enc2W, _enc2B, _enc2Out, 64, 64, 2, 3, padding: 1, stride: 2);
        ReluInPlace(_enc2Out);

        Conv1DSingleThread(_enc2Out, _enc3W, _enc3B, _enc3Out, 64, 128, 1, 3, padding: 1, stride: 1);
        ReluInPlace(_enc3Out);

        // 4. Stateful LSTM(128, 128) step (PyTorch gate order: i, f, g, o)
        fixed (float* pX = _enc3Out, pH = _hState, pWih = _lstmWih, pWhh = _lstmWhh, pB = _lstmBias, pGates = _gatesBuf)
        {
            KittenTensorOps.LinearPtr(pX, pWih, pB, pGates, LstmDim, 4 * LstmDim);

            // Add W_hh * h_prev into gates
            for (int r = 0; r < 4 * LstmDim; r++)
                pGates[r] += KittenTensorOps.DotPtr(pH, pWhh + (nint)r * LstmDim, LstmDim);
        }

        for (int j = 0; j < LstmDim; j++)
        {
            float iGate = KittenTensorOps.Sigmoid(_gatesBuf[j]);
            float fGate = KittenTensorOps.Sigmoid(_gatesBuf[LstmDim + j]);
            float gGate = MathF.Tanh(_gatesBuf[2 * LstmDim + j]);
            float oGate = KittenTensorOps.Sigmoid(_gatesBuf[3 * LstmDim + j]);

            float cNew = fGate * _cState[j] + iGate * gGate;
            float hNew = oGate * MathF.Tanh(cNew);

            _cState[j] = cNew;
            _hState[j] = hNew;
            _reluH[j] = hNew > 0.0f ? hNew : 0.0f;
        }

        // 5. Decoder 1x1 projection + Sigmoid
        float logit = _outB[0] + KittenTensorOps.Dot(_reluH, _outW);
        return KittenTensorOps.Sigmoid(logit);
    }

    public void Reset()
    {
        Array.Clear(_context);
        Array.Clear(_hState);
        Array.Clear(_cState);
    }

    public void Dispose()
    {
        _disposed = true;
    }

    private static float[] LoadFirstAvailable(SafetensorsFile sf, string[] candidates, int expectedElements, bool allowHalf)
    {
        for (int i = 0; i < candidates.Length; i++)
        {
            if (sf.ContainsTensor(candidates[i]))
                return KittenSafetensorsLoader.LoadFloatArray(sf, candidates[i], expectedElements, allowHalf);
        }
        throw new KeyNotFoundException($"Silero VAD tensor not found (checked: {string.Join(", ", candidates)}).");
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Conv1DSingleThread(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int inCh,
        int outCh,
        int length,
        int kernelSize,
        int padding,
        int stride)
    {
        int outLen = (length + 2 * padding - kernelSize) / stride + 1;
        fixed (float* pIn = input, pW = weight, pB = bias, pOut = output)
        {
            float* bPtr = bias.IsEmpty ? null : pB;
            for (int oc = 0; oc < outCh; oc++)
            {
                float b = bPtr != null ? bPtr[oc] : 0.0f;
                float* outRow = pOut + (nint)oc * outLen;
                for (int t = 0; t < outLen; t++)
                {
                    float sum = b;
                    int inStart = t * stride - padding;
                    if (inStart >= 0 && inStart + kernelSize <= length)
                    {
                        for (int ic = 0; ic < inCh; ic++)
                            sum += KittenTensorOps.DotPtr(pIn + (nint)ic * length + inStart, pW + (nint)(oc * inCh + ic) * kernelSize, kernelSize);
                    }
                    else
                    {
                        for (int ic = 0; ic < inCh; ic++)
                        {
                            float* srcCh = pIn + (nint)ic * length;
                            float* wRow = pW + (nint)(oc * inCh + ic) * kernelSize;
                            for (int k = 0; k < kernelSize; k++)
                            {
                                int idx = inStart + k;
                                if ((uint)idx < (uint)length) sum += srcCh[idx] * wRow[k];
                            }
                        }
                    }
                    outRow[t] = sum;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ReluInPlace(Span<float> data)
    {
        for (int i = 0; i < data.Length; i++)
            if (data[i] < 0.0f) data[i] = 0.0f;
    }
}
