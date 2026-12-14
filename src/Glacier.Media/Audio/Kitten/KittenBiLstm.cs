namespace Glacier.Media.Audio.Kitten;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Format;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// High-performance bidirectional LSTM module for KittenTTS and Kokoro-82M text encoder and predictor.
/// Supports both ONNX/Candle (<c>W/R/B</c>, gate order <c>i,o,f,c</c>) and PyTorch (<c>weight_ih_l0 / weight_hh_l0</c>,
/// gate order <c>i,f,c,o</c> reordered at load time) layouts, plus AVX-512/AVX2 vectorized gate activations.
/// </summary>
public sealed class KittenBiLstm
{
    private readonly float[] _wFwd; // [4*H * I] in normalized [i, o, f, c] gate order
    private readonly float[] _rFwd; // [4*H * H]
    private readonly float[] _bFwd; // [4*H] combined (W_bias + R_bias)

    private readonly float[] _wBwd; // [4*H * I]
    private readonly float[] _rBwd; // [4*H * H]
    private readonly float[] _bBwd; // [4*H] combined

    public int HiddenSize { get; }
    public int InputSize { get; }

    /// <summary>
    /// Loads a bidirectional LSTM in ONNX/Candle <c>W/R/B</c> format (strict F32 by default).
    /// </summary>
    public KittenBiLstm(
        SafetensorsFile file,
        string wName,
        string rName,
        string bName,
        int inputSize,
        int hiddenSize,
        bool allowHalfPrecision = false)
    {
        HiddenSize = hiddenSize;
        InputSize = inputSize;
        int h4 = 4 * hiddenSize;

        _wFwd = new float[h4 * inputSize];
        _wBwd = new float[h4 * inputSize];
        _rFwd = new float[h4 * hiddenSize];
        _rBwd = new float[h4 * hiddenSize];
        _bFwd = new float[h4];
        _bBwd = new float[h4];

        float[] wAll = KittenSafetensorsLoader.LoadFloatArray(file, wName, expectedElementCount: 2 * h4 * inputSize, allowHalfPrecision);
        float[] rAll = KittenSafetensorsLoader.LoadFloatArray(file, rName, expectedElementCount: 2 * h4 * hiddenSize, allowHalfPrecision);
        float[] bAll = KittenSafetensorsLoader.LoadFloatArray(file, bName, expectedElementCount: 2 * 8 * hiddenSize, allowHalfPrecision);

        wAll.AsSpan(0, _wFwd.Length).CopyTo(_wFwd);
        wAll.AsSpan(_wFwd.Length, _wBwd.Length).CopyTo(_wBwd);
        rAll.AsSpan(0, _rFwd.Length).CopyTo(_rFwd);
        rAll.AsSpan(_rFwd.Length, _rBwd.Length).CopyTo(_rBwd);

        for (int i = 0; i < h4; i++)
        {
            _bFwd[i] = bAll[i] + bAll[h4 + i];
            _bBwd[i] = bAll[8 * hiddenSize + i] + bAll[8 * hiddenSize + h4 + i];
        }
    }

    private KittenBiLstm(
        int inputSize,
        int hiddenSize,
        float[] wFwd,
        float[] rFwd,
        float[] bFwd,
        float[] wBwd,
        float[] rBwd,
        float[] bBwd)
    {
        InputSize = inputSize;
        HiddenSize = hiddenSize;
        _wFwd = wFwd;
        _rFwd = rFwd;
        _bFwd = bFwd;
        _wBwd = wBwd;
        _rBwd = rBwd;
        _bBwd = bBwd;
    }

    /// <summary>
    /// Auto-loads a bidirectional LSTM from either ONNX (<c>{prefix}.W/.R/.B</c>) or PyTorch
    /// (<c>{prefix}.weight_ih_l0/.weight_hh_l0/.bias_ih_l0/.bias_hh_l0</c> + <c>_reverse</c>) Safetensors conventions.
    /// </summary>
    internal static KittenBiLstm LoadAuto(
        SafetensorsFile file,
        string prefix,
        int inputSize,
        int hiddenSize,
        bool allowHalfPrecision = false)
    {
        if (file.ContainsTensor($"{prefix}.W"))
        {
            return new KittenBiLstm(file, $"{prefix}.W", $"{prefix}.R", $"{prefix}.B", inputSize, hiddenSize, allowHalfPrecision);
        }

        if (file.ContainsTensor($"{prefix}.weight_ih_l0"))
        {
            int h = hiddenSize;
            int h4 = 4 * h;
            float[] wIhF = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.weight_ih_l0", h4 * inputSize, allowHalfPrecision);
            float[] wHhF = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.weight_hh_l0", h4 * h, allowHalfPrecision);
            float[] bIhF = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.bias_ih_l0", h4, allowHalfPrecision);
            float[] bHhF = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.bias_hh_l0", h4, allowHalfPrecision);

            float[] wIhB = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.weight_ih_l0_reverse", h4 * inputSize, allowHalfPrecision);
            float[] wHhB = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.weight_hh_l0_reverse", h4 * h, allowHalfPrecision);
            float[] bIhB = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.bias_ih_l0_reverse", h4, allowHalfPrecision);
            float[] bHhB = KittenSafetensorsLoader.LoadFloatArray(file, $"{prefix}.bias_hh_l0_reverse", h4, allowHalfPrecision);

            float[] bSumF = new float[h4];
            float[] bSumB = new float[h4];
            for (int i = 0; i < h4; i++)
            {
                bSumF[i] = bIhF[i] + bHhF[i];
                bSumB[i] = bIhB[i] + bHhB[i];
            }

            // Reorder PyTorch [i, f, c, o] -> normalized [i, o, f, c]
            return new KittenBiLstm(
                inputSize,
                hiddenSize,
                ReorderPyTorchGatesMatrix(wIhF, h, inputSize),
                ReorderPyTorchGatesMatrix(wHhF, h, h),
                ReorderPyTorchGatesVector(bSumF, h),
                ReorderPyTorchGatesMatrix(wIhB, h, inputSize),
                ReorderPyTorchGatesMatrix(wHhB, h, h),
                ReorderPyTorchGatesVector(bSumB, h));
        }

        throw new KeyNotFoundException($"LSTM weights not found under prefix '{prefix}' (checked ONNX .W/.R/.B and PyTorch .weight_ih_l0).");
    }

    private static float[] ReorderPyTorchGatesMatrix(float[] srcIfco, int h, int cols)
    {
        float[] dstIofc = new float[4 * h * cols];
        int block = h * cols;
        // PyTorch: 0=i, 1=f, 2=c, 3=o  ->  Normalized: 0=i, 1=o, 2=f, 3=c
        srcIfco.AsSpan(0 * block, block).CopyTo(dstIofc.AsSpan(0 * block, block)); // i -> 0
        srcIfco.AsSpan(3 * block, block).CopyTo(dstIofc.AsSpan(1 * block, block)); // o -> 1
        srcIfco.AsSpan(1 * block, block).CopyTo(dstIofc.AsSpan(2 * block, block)); // f -> 2
        srcIfco.AsSpan(2 * block, block).CopyTo(dstIofc.AsSpan(3 * block, block)); // c -> 3
        return dstIofc;
    }

    private static float[] ReorderPyTorchGatesVector(float[] srcIfco, int h)
    {
        float[] dstIofc = new float[4 * h];
        srcIfco.AsSpan(0 * h, h).CopyTo(dstIofc.AsSpan(0 * h, h)); // i -> 0
        srcIfco.AsSpan(3 * h, h).CopyTo(dstIofc.AsSpan(1 * h, h)); // o -> 1
        srcIfco.AsSpan(1 * h, h).CopyTo(dstIofc.AsSpan(2 * h, h)); // f -> 2
        srcIfco.AsSpan(2 * h, h).CopyTo(dstIofc.AsSpan(3 * h, h)); // c -> 3
        return dstIofc;
    }

    /// <summary>
    /// Executes bidirectional LSTM forward pass: <c>input [seqLen, inputSize] -> output [seqLen, 2 * hiddenSize]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public unsafe void Forward(ReadOnlySpan<float> input, Span<float> output, int seqLen)
    {
        if (seqLen <= 0) return;

        int h = HiddenSize;
        int h4 = 4 * h;
        int outDim = 2 * h;
        int dirElems = seqLen * h;
        int projElems = seqLen * h4;

        using var fwdOutputs = AudioScratchPool.Rent(dirElems);
        using var bwdOutputs = AudioScratchPool.Rent(dirElems);
        using var fwdProj = AudioScratchPool.Rent(projElems);
        using var bwdProj = AudioScratchPool.Rent(projElems);

        // Precompute input-to-gate projections X * W^T + B across all timesteps via SgemmNT
        KittenTensorOps.BatchLinear(input, _wFwd, _bFwd, fwdProj.Span, seqLen, InputSize, h4);
        KittenTensorOps.BatchLinear(input, _wBwd, _bBwd, bwdProj.Span, seqLen, InputSize, h4);

        fixed (float* pRf = _rFwd, pRb = _rBwd)
        fixed (float* pFwdProj = fwdProj.RawArray, pBwdProj = bwdProj.RawArray)
        fixed (float* pFwdOut = fwdOutputs.RawArray, pBwdOut = bwdOutputs.RawArray)
        {
            if (dirElems >= 4_096)
            {
                float* rf = pRf, rb = pRb;
                float* fp = pFwdProj, bp = pBwdProj;
                float* fo = pFwdOut, bo = pBwdOut;

                Parallel.Invoke(
                    () => RunDirectionRecurrent(rf, fp, fo, seqLen, h, reverse: false),
                    () => RunDirectionRecurrent(rb, bp, bo, seqLen, h, reverse: true));
            }
            else
            {
                RunDirectionRecurrent(pRf, pFwdProj, pFwdOut, seqLen, h, reverse: false);
                RunDirectionRecurrent(pRb, pBwdProj, pBwdOut, seqLen, h, reverse: true);
            }

            fixed (float* pOut = output)
            {
                long copyBytes = (long)h * sizeof(float);
                for (int t = 0; t < seqLen; t++)
                {
                    float* dst = pOut + (nint)t * outDim;
                    Buffer.MemoryCopy(pFwdOut + (nint)t * h, dst, copyBytes, copyBytes);
                    Buffer.MemoryCopy(pBwdOut + (nint)t * h, dst + h, copyBytes, copyBytes);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void RunDirectionRecurrent(
        float* rPtr,
        float* precomputedProj,
        float* outPtr,
        int seqLen,
        int h,
        bool reverse)
    {
        int h4 = 4 * h;
        const int StackLimit = 2048;
        float[]? rentedH = h > StackLimit ? ArrayPool<float>.Shared.Rent(h * 2 + h4) : null;
        try
        {
            Span<float> stackBuf = rentedH == null ? stackalloc float[h * 2 + h4] : Span<float>.Empty;
            fixed (float* pRented = rentedH)
            {
                float* pWork = pRented != null ? pRented : (float*)Unsafe.AsPointer(ref stackBuf[0]);
                float* pHidden = pWork;
                float* pCell = pWork + h;
                float* pGates = pWork + 2 * h;
                new Span<float>(pWork, 2 * h).Clear();

                for (int step = 0; step < seqLen; step++)
                {
                    int t = reverse ? (seqLen - 1 - step) : step;
                    float* pPre = precomputedProj + (nint)t * h4;

                    // gates = hidden * R^T + (xt * W^T + B)
                    KittenTensorOps.LinearPtr(pHidden, rPtr, pPre, pGates, h, h4);

                    // Gate order: i (0..h), o (h..2h), f (2h..3h), c (3h..4h)
                    float* pOutT = outPtr + (nint)t * h;
                    int j = 0;
                    if (Vector512.IsHardwareAccelerated && h >= 16)
                    {
                        for (; j <= h - 16; j += 16)
                        {
                            var iGate = SimdAudioMath.FastSigmoid512(Vector512.Load(pGates + j));
                            var oGate = SimdAudioMath.FastSigmoid512(Vector512.Load(pGates + h + j));
                            var fGate = SimdAudioMath.FastSigmoid512(Vector512.Load(pGates + 2 * h + j));
                            var gGate = SimdAudioMath.FastTanh512(Vector512.Load(pGates + 3 * h + j));

                            var cNew = Vector512.FusedMultiplyAdd(fGate, Vector512.Load(pCell + j), iGate * gGate);
                            var hNew = oGate * SimdAudioMath.FastTanh512(cNew);

                            cNew.Store(pCell + j);
                            hNew.Store(pHidden + j);
                            hNew.Store(pOutT + j);
                        }
                    }
                    else if (Vector256.IsHardwareAccelerated && h >= 8)
                    {
                        for (; j <= h - 8; j += 8)
                        {
                            var iGate = SimdAudioMath.FastSigmoid256(Vector256.Load(pGates + j));
                            var oGate = SimdAudioMath.FastSigmoid256(Vector256.Load(pGates + h + j));
                            var fGate = SimdAudioMath.FastSigmoid256(Vector256.Load(pGates + 2 * h + j));
                            var gGate = SimdAudioMath.FastTanh256(Vector256.Load(pGates + 3 * h + j));

                            var cNew = Vector256.FusedMultiplyAdd(fGate, Vector256.Load(pCell + j), iGate * gGate);
                            var hNew = oGate * SimdAudioMath.FastTanh256(cNew);

                            cNew.Store(pCell + j);
                            hNew.Store(pHidden + j);
                            hNew.Store(pOutT + j);
                        }
                    }
                    for (; j < h; j++)
                    {
                        float iGate = KittenTensorOps.Sigmoid(pGates[j]);
                        float oGate = KittenTensorOps.Sigmoid(pGates[h + j]);
                        float fGate = KittenTensorOps.Sigmoid(pGates[2 * h + j]);
                        float gGate = MathF.Tanh(pGates[3 * h + j]);

                        float cNew = fGate * pCell[j] + iGate * gGate;
                        float hNew = oGate * MathF.Tanh(cNew);

                        pCell[j] = cNew;
                        pHidden[j] = hNew;
                        pOutT[j] = hNew;
                    }
                }
            }
        }
        finally
        {
            if (rentedH != null) ArrayPool<float>.Shared.Return(rentedH);
        }
    }
}
