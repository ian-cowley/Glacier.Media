namespace Glacier.Media.Audio.Kitten;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Format;

/// <summary>
/// High-performance bidirectional LSTM module for KittenTTS text encoder and predictor.
/// Weights follow ONNX layout: W [2, 4*H, I], R [2, 4*H, H], B [2, 8*H].
/// Gate ordering: i (input), o (output), f (forget), c (cell).
/// </summary>
public sealed class KittenBiLstm
{
    private readonly float[] _wFwd; // [4*H * I]
    private readonly float[] _rFwd; // [4*H * H]
    private readonly float[] _bFwd; // [4*H] combined (W_bias + R_bias)

    private readonly float[] _wBwd; // [4*H * I]
    private readonly float[] _rBwd; // [4*H * H]
    private readonly float[] _bBwd; // [4*H] combined

    public int HiddenSize { get; }
    public int InputSize { get; }

    public KittenBiLstm(
        SafetensorsFile file,
        string wName,
        string rName,
        string bName,
        int inputSize,
        int hiddenSize)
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

        unsafe
        {
            float* pW = KittenSafetensorsLoader.ValidateAndGetFloat32Pointer(file, wName, out _, out _, expectedElementCount: 2 * h4 * inputSize);
            float* pR = KittenSafetensorsLoader.ValidateAndGetFloat32Pointer(file, rName, out _, out _, expectedElementCount: 2 * h4 * hiddenSize);
            float* pB = KittenSafetensorsLoader.ValidateAndGetFloat32Pointer(file, bName, out _, out _, expectedElementCount: 2 * 8 * hiddenSize);

            fixed (float* pWf = _wFwd, pWb = _wBwd)
            {
                Buffer.MemoryCopy(pW, pWf, (long)_wFwd.Length * sizeof(float), (long)_wFwd.Length * sizeof(float));
                Buffer.MemoryCopy(pW + h4 * inputSize, pWb, (long)_wBwd.Length * sizeof(float), (long)_wBwd.Length * sizeof(float));
            }

            fixed (float* pRf = _rFwd, pRb = _rBwd)
            {
                Buffer.MemoryCopy(pR, pRf, (long)_rFwd.Length * sizeof(float), (long)_rFwd.Length * sizeof(float));
                Buffer.MemoryCopy(pR + h4 * hiddenSize, pRb, (long)_rBwd.Length * sizeof(float), (long)_rBwd.Length * sizeof(float));
            }

            // Combine input bias and recurrent bias: B [2, 8*H] -> first 4*H is W_bias, second 4*H is R_bias
            for (int i = 0; i < h4; i++)
            {
                _bFwd[i] = pB[i] + pB[h4 + i];
                _bBwd[i] = pB[8 * hiddenSize + i] + pB[8 * hiddenSize + h4 + i];
            }
        }
    }

    /// <summary>
    /// Executes bidirectional LSTM forward pass.
    /// input: [seqLen, inputSize]
    /// output: [seqLen, 2 * hiddenSize]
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

        float[] fwdOutputs = ArrayPool<float>.Shared.Rent(dirElems);
        float[] bwdOutputs = ArrayPool<float>.Shared.Rent(dirElems);
        float[] fwdProj = ArrayPool<float>.Shared.Rent(projElems);
        float[] bwdProj = ArrayPool<float>.Shared.Rent(projElems);

        try
        {
            // Precompute input-to-gate projections X * W^T + B across all timesteps via batched tiled SIMD GEMM
            KittenTensorOps.BatchLinear(input, _wFwd, _bFwd, fwdProj.AsSpan(0, projElems), seqLen, InputSize, h4);
            KittenTensorOps.BatchLinear(input, _wBwd, _bBwd, bwdProj.AsSpan(0, projElems), seqLen, InputSize, h4);

            fixed (float* pRf = _rFwd, pRb = _rBwd)
            fixed (float* pFwdProj = fwdProj, pBwdProj = bwdProj)
            fixed (float* pFwdOut = fwdOutputs, pBwdOut = bwdOutputs)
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

                // Concatenate forward and backward outputs [seqLen, 2*H]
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
        finally
        {
            ArrayPool<float>.Shared.Return(fwdOutputs);
            ArrayPool<float>.Shared.Return(bwdOutputs);
            ArrayPool<float>.Shared.Return(fwdProj);
            ArrayPool<float>.Shared.Return(bwdProj);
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

                    // ONNX gate order: i (0..h), o (h..2h), f (2h..3h), c (3h..4h)
                    float* pOutT = outPtr + (nint)t * h;
                    for (int j = 0; j < h; j++)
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
