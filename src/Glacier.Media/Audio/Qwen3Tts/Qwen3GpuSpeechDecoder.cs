namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;

/// <summary>
/// Cross-vendor CUDA &amp; AMD ROCm/HIP FP16 Tensor-Core/WMMA execution backend for
/// <c>Qwen3SpeechDecoder</c> stages <c>decoder.0..6</c>.
/// Keeps all intermediate activations 100% resident on GPU and supports zero-redundancy
/// stateful causal streaming via <see cref="GpuStreamState"/>.
/// </summary>
internal sealed unsafe class Qwen3GpuSpeechDecoder : IDisposable
{
    private const ulong MinGpuVramHeadroomBytes = 512_000_000UL;
    private const long MaxTileBytes = 24L * 1024L * 1024L;

    internal sealed class GpuStreamState : IDisposable
    {
        private readonly MediaGpuRuntime _gpu;
        public readonly IntPtr DecInHist;
        public readonly int DecInHistElems;
        public readonly IntPtr[,] ResConv1Hist;
        public readonly int[,] ResConv1HistElems;
        public readonly IntPtr[] TransTails;
        public readonly int[] TransTailElems;
        public readonly IntPtr DecOutHist;
        public readonly int DecOutHistElems;
        private bool _disposed;

        internal GpuStreamState(
            MediaGpuRuntime gpu,
            int decInHistElems,
            int[,] resConv1HistElems,
            int[] transTailElems,
            int decOutHistElems)
        {
            _gpu = gpu;
            DecInHistElems = decInHistElems;
            DecInHist = AllocZero(decInHistElems);
            ResConv1HistElems = resConv1HistElems;
            ResConv1Hist = new IntPtr[resConv1HistElems.GetLength(0), resConv1HistElems.GetLength(1)];
            for (int b = 0; b < resConv1HistElems.GetLength(0); b++)
                for (int r = 0; r < resConv1HistElems.GetLength(1); r++)
                    ResConv1Hist[b, r] = AllocZero(resConv1HistElems[b, r]);

            TransTailElems = transTailElems;
            TransTails = new IntPtr[transTailElems.Length];
            for (int b = 0; b < transTailElems.Length; b++)
                TransTails[b] = AllocZero(transTailElems[b]);

            DecOutHistElems = decOutHistElems;
            DecOutHist = AllocZero(decOutHistElems);
        }

        private IntPtr AllocZero(int floatCount)
        {
            if (floatCount <= 0) return IntPtr.Zero;
            nuint bytes = checked((nuint)((long)floatCount * sizeof(float)));
            IntPtr p = _gpu.AllocateDevice(bytes);
            _gpu.Driver.MakeCurrent();
            _gpu.Driver.Check(_gpu.Driver.MemsetD8(p, 0, bytes), "MemsetD8(stream_state)");
            return p;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (DecInHist != IntPtr.Zero) _gpu.FreeDevice(DecInHist);
            for (int b = 0; b < ResConv1Hist.GetLength(0); b++)
                for (int r = 0; r < ResConv1Hist.GetLength(1); r++)
                    if (ResConv1Hist[b, r] != IntPtr.Zero) _gpu.FreeDevice(ResConv1Hist[b, r]);
            for (int b = 0; b < TransTails.Length; b++)
                if (TransTails[b] != IntPtr.Zero) _gpu.FreeDevice(TransTails[b]);
            if (DecOutHist != IntPtr.Zero) _gpu.FreeDevice(DecOutHist);
        }
    }

    internal readonly struct GpuConvDesc
    {
        public readonly IntPtr DWeightF16;
        public readonly IntPtr DBias;
        public readonly int InCh;
        public readonly int OutCh;
        public readonly int Kernel;
        public readonly int Dilation;

        public GpuConvDesc(IntPtr dW, IntPtr dB, int inCh, int outCh, int kernel, int dilation)
        {
            DWeightF16 = dW; DBias = dB; InCh = inCh; OutCh = outCh; Kernel = kernel; Dilation = dilation;
        }
    }

    internal readonly struct GpuTransConvDesc
    {
        public readonly IntPtr DWeightPackedF16;
        public readonly IntPtr DBias;
        public readonly int InCh;
        public readonly int OutCh;
        public readonly int Kernel;
        public readonly int Stride;

        public GpuTransConvDesc(IntPtr dW, IntPtr dB, int inCh, int outCh, int kernel, int stride)
        {
            DWeightPackedF16 = dW; DBias = dB; InCh = inCh; OutCh = outCh; Kernel = kernel; Stride = stride;
        }
    }

    internal readonly struct GpuSnakeDesc
    {
        public readonly IntPtr DExpAlpha;
        public readonly IntPtr DInvExpBeta;
        public readonly int Channels;

        public GpuSnakeDesc(IntPtr dExpA, IntPtr dInvB, int channels)
        {
            DExpAlpha = dExpA; DInvExpBeta = dInvB; Channels = channels;
        }
    }

    internal sealed class GpuResUnitDesc
    {
        public required GpuSnakeDesc Act1;
        public required GpuConvDesc Conv1;
        public required GpuSnakeDesc Act2;
        public required GpuConvDesc Conv2;
    }

    internal sealed class GpuBlockDesc
    {
        public required GpuSnakeDesc Snake;
        public required GpuTransConvDesc TransConv;
        public required GpuResUnitDesc[] ResUnits;
    }

    private readonly MediaGpuRuntime _gpu;
    private readonly List<IntPtr> _weightAllocs = new();
    private readonly IntPtr _fnSnake;
    private readonly IntPtr _fnIm2Col;
    private readonly IntPtr _fnTransTcCt;
    private readonly IntPtr _fnCol2ImTrans;
    private readonly IntPtr _fnUpdateHist;
    private readonly IntPtr _fnGemmAsync;
    private readonly IntPtr _fnGemmWmma;
    private readonly bool _useAsyncMma;

    private readonly GpuConvDesc _decInConv;
    private readonly GpuBlockDesc[] _blocks;
    private readonly GpuSnakeDesc _decOutSnake;
    private readonly GpuConvDesc _decOutConv;
    private readonly int _finalDim;

    // Reusable device scratch buffers (grown on demand, freed in Dispose)
    private IntPtr _dBufA;
    private nuint _dBufABytes;
    private IntPtr _dBufB;
    private nuint _dBufBBytes;
    private IntPtr _dResTmp1;
    private nuint _dResTmp1Bytes;
    private IntPtr _dResTmp2;
    private nuint _dResTmp2Bytes;
    private IntPtr _dColF16;
    private nuint _dColF16Bytes;
    private IntPtr _dGemmOut;
    private nuint _dGemmOutBytes;
    private IntPtr _dHistTmp;
    private nuint _dHistTmpBytes;
    private IntPtr _dTailTmpA;
    private nuint _dTailTmpABytes;
    private IntPtr _dTailTmpB;
    private nuint _dTailTmpBBytes;
    private IntPtr _dWavOut;
    private nuint _dWavOutBytes;
    private bool _disposed;

    public string ActiveBackend => _gpu.IsHip ? "Qwen3DecoderHipFp16" : "Qwen3DecoderCudaFp16";
    public string DeviceName => _gpu.DeviceName;

    private Qwen3GpuSpeechDecoder(
        MediaGpuRuntime gpu,
        IntPtr fnSnake, IntPtr fnIm2Col, IntPtr fnTransTcCt, IntPtr fnCol2ImTrans, IntPtr fnUpdateHist,
        IntPtr fnGemmAsync, IntPtr fnGemmWmma, bool useAsyncMma,
        GpuConvDesc decInConv, GpuBlockDesc[] blocks, GpuSnakeDesc decOutSnake, GpuConvDesc decOutConv,
        int finalDim, List<IntPtr> weightAllocs)
    {
        _gpu = gpu;
        _fnSnake = fnSnake;
        _fnIm2Col = fnIm2Col;
        _fnTransTcCt = fnTransTcCt;
        _fnCol2ImTrans = fnCol2ImTrans;
        _fnUpdateHist = fnUpdateHist;
        _fnGemmAsync = fnGemmAsync;
        _fnGemmWmma = fnGemmWmma;
        _useAsyncMma = useAsyncMma;
        _decInConv = decInConv;
        _blocks = blocks;
        _decOutSnake = decOutSnake;
        _decOutConv = decOutConv;
        _finalDim = finalDim;
        _weightAllocs = weightAllocs;
    }

    public static Qwen3GpuSpeechDecoder? TryCreate(
        MediaDevicePreference devicePreference,
        bool enableGpu,
        (float[] W, float[] B, int InCh, int OutCh, int Kernel, int Dilation) decIn,
        (float[] ExpA, float[] InvB, float[] TransWPacked, float[] TransB, int InCh, int OutCh, int Kernel, int Stride,
         (float[] A1E, float[] A1I, float[] C1W, float[] C1B, int Dilation, float[] A2E, float[] A2I, float[] C2W, float[] C2B)[] ResUnits)[] blocks,
        (float[] ExpA, float[] InvB) outSnake,
        (float[] W, float[] B, int InCh, int OutCh, int Kernel, int Dilation) decOut)
    {
        if (!enableGpu || devicePreference == MediaDevicePreference.Cpu)
            return null;
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_CPU"), "1", StringComparison.Ordinal))
            return null;
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_DECODER_CPU"), "1", StringComparison.Ordinal))
            return null;

        // Verify all GEMM K-dimensions are multiples of 32 (true for real Qwen3-TTS; skips tiny synthetic unit tests).
        if ((decIn.InCh * decIn.Kernel) % 32 != 0 || (decOut.InCh * decOut.Kernel) % 32 != 0)
            return null;
        foreach (var blk in blocks)
        {
            if (blk.InCh % 32 != 0 || blk.Kernel > 2 * blk.Stride)
                return null;
            foreach (var ru in blk.ResUnits)
            {
                if ((blk.OutCh * 7) % 32 != 0 || blk.OutCh % 32 != 0)
                    return null;
            }
        }

        MediaGpuRuntime? gpu = MediaGpuRuntime.TryAcquire(devicePreference);
        if (gpu == null)
            return null;

        var weightAllocs = new List<IntPtr>();
        try
        {
            var headroom = gpu.QueryVramHeadroom();
            if (headroom.SafeAvailableBytes < MinGpuVramHeadroomBytes)
            {
                GlacierDiagnostics.LogInformation(
                    $"[Qwen3Decoder] GPU {gpu.DeviceName} free VRAM {headroom.SafeAvailableBytes / (1024.0 * 1024.0):F0} MiB < " +
                    $"{MinGpuVramHeadroomBytes / (1024.0 * 1024.0):F0} MiB; using CPU SIMD.");
                gpu.Dispose();
                return null;
            }

            IntPtr fnSnake = gpu.TryGetFunction("qwen3_snake_beta_f32");
            IntPtr fnIm2Col = gpu.TryGetFunction("qwen3_causal_im2col_f16");
            IntPtr fnTransTcCt = gpu.TryGetFunction("qwen3_transpose_tc_to_ct_f32");
            IntPtr fnCol2ImTrans = gpu.TryGetFunction("qwen3_causal_col2im_transconv_f32");
            IntPtr fnUpdateHist = gpu.TryGetFunction("qwen3_update_causal_hist_f32");
            IntPtr fnGemmAsync = gpu.TryGetFunction("gemm_f16_mma_async");
            IntPtr fnGemmWmma = gpu.TryGetFunction("gemm_f16_wmma_64x64");

            bool useAsyncMma = !gpu.IsHip && fnGemmAsync != IntPtr.Zero && ParseCudaSm(gpu.ArchString) >= 80;
            bool hasGemm = useAsyncMma || fnGemmWmma != IntPtr.Zero;
            if (fnSnake == IntPtr.Zero || fnIm2Col == IntPtr.Zero || fnTransTcCt == IntPtr.Zero ||
                fnCol2ImTrans == IntPtr.Zero || fnUpdateHist == IntPtr.Zero || !hasGemm)
            {
                GlacierDiagnostics.LogWarning(
                    $"[Qwen3Decoder] Required audio decoder GPU kernels missing in {gpu.ActiveBackend} module ({gpu.ArchString}); using CPU SIMD.");
                gpu.Dispose();
                return null;
            }

            IntPtr UploadF16(float[] src)
            {
                var halfs = new Half[src.Length];
                for (int i = 0; i < src.Length; i++)
                    halfs[i] = (Half)Math.Clamp(src[i], -65504f, 65504f);
                nuint bytes = checked((nuint)((long)halfs.Length * sizeof(Half)));
                IntPtr p = gpu.AllocateDevice(bytes);
                weightAllocs.Add(p);
                fixed (Half* pH = halfs)
                    gpu.CopyToDevice(p, (IntPtr)pH, bytes);
                return p;
            }

            IntPtr UploadF32(float[] src)
            {
                nuint bytes = checked((nuint)((long)src.Length * sizeof(float)));
                IntPtr p = gpu.AllocateDevice(bytes);
                weightAllocs.Add(p);
                fixed (float* pF = src)
                    gpu.CopyToDevice(p, (IntPtr)pF, bytes);
                return p;
            }

            var dDecIn = new GpuConvDesc(UploadF16(decIn.W), UploadF32(decIn.B), decIn.InCh, decIn.OutCh, decIn.Kernel, decIn.Dilation);
            var dBlocks = new GpuBlockDesc[blocks.Length];
            for (int b = 0; b < blocks.Length; b++)
            {
                var sb = blocks[b];
                var dUnits = new GpuResUnitDesc[sb.ResUnits.Length];
                for (int r = 0; r < sb.ResUnits.Length; r++)
                {
                    var ru = sb.ResUnits[r];
                    dUnits[r] = new GpuResUnitDesc
                    {
                        Act1 = new GpuSnakeDesc(UploadF32(ru.A1E), UploadF32(ru.A1I), sb.OutCh),
                        Conv1 = new GpuConvDesc(UploadF16(ru.C1W), UploadF32(ru.C1B), sb.OutCh, sb.OutCh, 7, ru.Dilation),
                        Act2 = new GpuSnakeDesc(UploadF32(ru.A2E), UploadF32(ru.A2I), sb.OutCh),
                        Conv2 = new GpuConvDesc(UploadF16(ru.C2W), UploadF32(ru.C2B), sb.OutCh, sb.OutCh, 1, 1)
                    };
                }
                dBlocks[b] = new GpuBlockDesc
                {
                    Snake = new GpuSnakeDesc(UploadF32(sb.ExpA), UploadF32(sb.InvB), sb.InCh),
                    TransConv = new GpuTransConvDesc(UploadF16(sb.TransWPacked), UploadF32(sb.TransB), sb.InCh, sb.OutCh, sb.Kernel, sb.Stride),
                    ResUnits = dUnits
                };
            }
            var dOutSnake = new GpuSnakeDesc(UploadF32(outSnake.ExpA), UploadF32(outSnake.InvB), decOut.InCh);
            var dDecOut = new GpuConvDesc(UploadF16(decOut.W), UploadF32(decOut.B), decOut.InCh, decOut.OutCh, decOut.Kernel, decOut.Dilation);

            GlacierDiagnostics.LogInformation(
                $"[Qwen3Decoder] Using GPU FP16 decoder on {gpu.DeviceName} ({gpu.ActiveBackend} {gpu.ArchString}, AsyncMMA={useAsyncMma}).");
            return new Qwen3GpuSpeechDecoder(
                gpu, fnSnake, fnIm2Col, fnTransTcCt, fnCol2ImTrans, fnUpdateHist,
                fnGemmAsync, fnGemmWmma, useAsyncMma,
                dDecIn, dBlocks, dOutSnake, dDecOut, decOut.InCh, weightAllocs);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Qwen3Decoder] GPU init failed ({ex.Message}); using CPU SIMD.", ex);
            for (int i = 0; i < weightAllocs.Count; i++)
                gpu.FreeDevice(weightAllocs[i]);
            gpu.Dispose();
            return null;
        }
    }

    public GpuStreamState CreateStreamState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int decInHist = _decInConv.InCh * (_decInConv.Kernel - 1) * _decInConv.Dilation;
        int maxRes = 0;
        for (int b = 0; b < _blocks.Length; b++)
            if (_blocks[b].ResUnits.Length > maxRes) maxRes = _blocks[b].ResUnits.Length;
        var resHist = new int[_blocks.Length, maxRes];
        var tailElems = new int[_blocks.Length];
        for (int b = 0; b < _blocks.Length; b++)
        {
            var blk = _blocks[b];
            tailElems[b] = blk.TransConv.OutCh * Math.Max(0, blk.TransConv.Kernel - blk.TransConv.Stride);
            for (int r = 0; r < blk.ResUnits.Length; r++)
            {
                var c1 = blk.ResUnits[r].Conv1;
                resHist[b, r] = c1.InCh * (c1.Kernel - 1) * c1.Dilation;
            }
        }
        int decOutHist = _decOutConv.InCh * (_decOutConv.Kernel - 1) * _decOutConv.Dilation;
        return new GpuStreamState(_gpu, decInHist, resHist, tailElems, decOutHist);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] DecodeDecoderStages(float[] latent4T, int len4T, GpuStreamState? state = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (len4T <= 0)
            return [];

        _gpu.MakeCurrent();

        nuint inBytes = checked((nuint)((long)_decInConv.InCh * len4T * sizeof(float)));
        EnsureBuffer(ref _dBufA, ref _dBufABytes, inBytes);
        fixed (float* pLat = latent4T)
            _gpu.CopyToDevice(_dBufA, (IntPtr)pLat, inBytes);

        // decoder.0: [1024, len4T] -> [1536, len4T]
        int curLen = len4T;
        nuint dec0OutBytes = checked((nuint)((long)_decInConv.OutCh * curLen * sizeof(float)));
        EnsureBuffer(ref _dBufB, ref _dBufBBytes, dec0OutBytes);
        RunCausalConv1D(_dBufA, _dBufB, _decInConv, curLen, accumulate: false, clampAudio: false, state?.DecInHist ?? IntPtr.Zero);

        // Ping-pong active hidden buffer: curHidden = _dBufB, nextHidden = _dBufA
        IntPtr dCur = _dBufB;
        IntPtr dNext = _dBufA;
        bool curIsB = true;

        for (int b = 0; b < _blocks.Length; b++)
        {
            GpuBlockDesc blk = _blocks[b];
            LaunchSnake(dCur, dCur, blk.Snake, curLen);

            int nextLen = curLen * blk.TransConv.Stride;
            nuint nextBytes = checked((nuint)((long)blk.TransConv.OutCh * nextLen * sizeof(float)));
            if (curIsB)
            {
                EnsureBuffer(ref _dBufA, ref _dBufABytes, nextBytes);
                dNext = _dBufA;
            }
            else
            {
                EnsureBuffer(ref _dBufB, ref _dBufBBytes, nextBytes);
                dNext = _dBufB;
            }

            RunCausalConvTranspose1D(dCur, dNext, blk.TransConv, curLen, state?.TransTails[b] ?? IntPtr.Zero);
            curLen = nextLen;
            dCur = dNext;
            curIsB = !curIsB;

            EnsureBuffer(ref _dResTmp1, ref _dResTmp1Bytes, nextBytes);
            EnsureBuffer(ref _dResTmp2, ref _dResTmp2Bytes, nextBytes);

            for (int r = 0; r < blk.ResUnits.Length; r++)
            {
                GpuResUnitDesc ru = blk.ResUnits[r];
                LaunchSnake(_dResTmp1, dCur, ru.Act1, curLen);
                IntPtr resHist = state != null ? state.ResConv1Hist[b, r] : IntPtr.Zero;
                RunCausalConv1D(_dResTmp1, _dResTmp2, ru.Conv1, curLen, accumulate: false, clampAudio: false, resHist);
                LaunchSnake(_dResTmp2, _dResTmp2, ru.Act2, curLen);
                RunCausalConv1D(_dResTmp2, dCur, ru.Conv2, curLen, accumulate: true, clampAudio: false, IntPtr.Zero);
            }
        }

        // decoder.5: SnakeBeta(96) -> decoder.6: CausalConv1d(96 -> 1, k=7) + clamp[-1, 1]
        LaunchSnake(dCur, dCur, _decOutSnake, curLen);
        nuint wavBytes = checked((nuint)((long)curLen * sizeof(float)));
        EnsureBuffer(ref _dWavOut, ref _dWavOutBytes, wavBytes);
        RunCausalConv1D(dCur, _dWavOut, _decOutConv, curLen, accumulate: false, clampAudio: true, state?.DecOutHist ?? IntPtr.Zero);

        var wav = new float[curLen];
        fixed (float* pWav = wav)
            _gpu.CopyToHost((IntPtr)pWav, _dWavOut, wavBytes);
        return wav;
    }

    private void RunCausalConv1D(
        IntPtr dSrc,
        IntPtr dDst,
        in GpuConvDesc conv,
        int len,
        bool accumulate,
        bool clampAudio,
        IntPtr dHist)
    {
        int kDim = conv.InCh * conv.Kernel;
        int tileT = ComputeTileT(len, kDim, conv.OutCh);

        nuint colBytes = checked((nuint)((long)tileT * kDim * sizeof(Half)));
        nuint gemmBytes = checked((nuint)((long)tileT * conv.OutCh * sizeof(float)));
        EnsureBuffer(ref _dColF16, ref _dColF16Bytes, colBytes);
        EnsureBuffer(ref _dGemmOut, ref _dGemmOutBytes, gemmBytes);

        for (int t0 = 0; t0 < len; t0 += tileT)
        {
            int curT = Math.Min(tileT, len - t0);
            LaunchIm2ColF16(_dColF16, dSrc, dHist, conv.InCh, len, t0, curT, conv.Kernel, conv.Dilation);
            LaunchGemmF16(_dGemmOut, _dColF16, conv.DWeightF16, kDim, conv.OutCh, curT, conv.DBias);
            LaunchTransposeTcCt(dDst, _dGemmOut, conv.OutCh, len, t0, curT, accumulate ? 1 : 0, clampAudio ? 1 : 0);
        }

        if (dHist != IntPtr.Zero)
        {
            int padLeft = (conv.Kernel - 1) * conv.Dilation;
            if (padLeft > 0)
            {
                nuint hBytes = checked((nuint)((long)conv.InCh * padLeft * sizeof(float)));
                EnsureBuffer(ref _dHistTmp, ref _dHistTmpBytes, hBytes);
                LaunchUpdateHist(_dHistTmp, dHist, dSrc, conv.InCh, len, padLeft);
                _gpu.CopyDeviceToDevice(dHist, _dHistTmp, hBytes, "CopyCausalHist");
            }
        }
    }

    private void RunCausalConvTranspose1D(
        IntPtr dSrc,
        IntPtr dDst,
        in GpuTransConvDesc tc,
        int inLen,
        IntPtr dStateTail)
    {
        int nCols = tc.OutCh * tc.Kernel;
        int outLenTotal = inLen * tc.Stride;
        int tailLen = Math.Max(0, tc.Kernel - tc.Stride);
        int tileT = ComputeTileT(inLen, tc.InCh, nCols);

        nuint colBytes = checked((nuint)((long)tileT * tc.InCh * sizeof(Half)));
        nuint gemmBytes = checked((nuint)((long)tileT * nCols * sizeof(float)));
        EnsureBuffer(ref _dColF16, ref _dColF16Bytes, colBytes);
        EnsureBuffer(ref _dGemmOut, ref _dGemmOutBytes, gemmBytes);

        nuint tailBytes = tailLen > 0 ? checked((nuint)((long)tc.OutCh * tailLen * sizeof(float))) : 0;
        if (tailBytes > 0)
        {
            EnsureBuffer(ref _dTailTmpA, ref _dTailTmpABytes, tailBytes);
            EnsureBuffer(ref _dTailTmpB, ref _dTailTmpBBytes, tailBytes);
        }

        IntPtr tailA = _dTailTmpA;
        IntPtr tailB = _dTailTmpB;
        IntPtr lastWrittenTail = IntPtr.Zero;

        for (int t0 = 0; t0 < inLen; t0 += tileT)
        {
            int curT = Math.Min(tileT, inLen - t0);
            bool hasNext = t0 + curT < inLen;

            // K=1, D=1 im2col is an exact F32->FP16 planar-to-time-major transpose.
            LaunchIm2ColF16(_dColF16, dSrc, IntPtr.Zero, tc.InCh, inLen, t0, curT, kernelSize: 1, dilation: 1);
            LaunchGemmF16(_dGemmOut, _dColF16, tc.DWeightPackedF16, tc.InCh, nCols, curT, bias: IntPtr.Zero);

            IntPtr prevTail = t0 == 0 ? dStateTail : tailA;
            IntPtr nextTail = (tailBytes > 0 && (hasNext || dStateTail != IntPtr.Zero)) ? tailB : IntPtr.Zero;
            LaunchCol2ImTransConv(dDst, _dGemmOut, tc.DBias, prevTail, nextTail, tc.OutCh, curT, t0, outLenTotal, tc.Kernel, tc.Stride);

            if (nextTail != IntPtr.Zero)
            {
                lastWrittenTail = nextTail;
                (tailA, tailB) = (tailB, tailA);
            }
        }

        if (dStateTail != IntPtr.Zero && lastWrittenTail != IntPtr.Zero && tailBytes > 0)
            _gpu.CopyDeviceToDevice(dStateTail, lastWrittenTail, tailBytes, "CopyTransConvTail");
    }

    private static int ComputeTileT(int totalLen, int kDim, int outCols)
    {
        int maxByCol = (int)(MaxTileBytes / Math.Max(1L, (long)kDim * sizeof(Half)));
        int maxByOut = (int)(MaxTileBytes / Math.Max(1L, (long)outCols * sizeof(float)));
        // Keep tileT <= 32768 so gridDim.y stays strictly under the 65,535 CUDA/HIP/Metal Y-grid limit.
        int cap = Math.Min(32768, Math.Min(maxByCol, maxByOut));
        if (cap < 64) cap = 64;
        if (totalLen <= cap) return totalLen;
        return Math.Max(64, (cap / 64) * 64);
    }

    private void LaunchSnake(IntPtr dDst, IntPtr dSrc, in GpuSnakeDesc s, int length)
    {
        IntPtr dA = s.DExpAlpha, dB = s.DInvExpBeta;
        int ch = s.Channels, len = length;
        void** args = stackalloc void*[6];
        args[0] = &dDst; args[1] = &dSrc; args[2] = &dA; args[3] = &dB; args[4] = &ch; args[5] = &len;
        _gpu.LaunchKernel(_fnSnake, (uint)((len + 255) / 256), (uint)ch, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "qwen3_snake_beta_f32");
    }

    private void LaunchIm2ColF16(IntPtr dCol, IntPtr dSrc, IntPtr dHist, int inC, int totalLen, int tStart, int curT, int kernelSize, int dilation)
    {
        int kDim = inC * kernelSize;
        void** args = stackalloc void*[9];
        args[0] = &dCol; args[1] = &dSrc; args[2] = &dHist;
        args[3] = &inC; args[4] = &totalLen; args[5] = &tStart;
        args[6] = &curT; args[7] = &kernelSize; args[8] = &dilation;
        _gpu.LaunchKernel(_fnIm2Col, (uint)((kDim + 255) / 256), (uint)curT, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "qwen3_causal_im2col_f16");
    }

    private void LaunchGemmF16(IntPtr dY, IntPtr dX, IntPtr dW, int kCols, int mRows, int batchSize, IntPtr bias)
    {
        IntPtr residual = IntPtr.Zero;
        void** args = stackalloc void*[8];
        args[0] = &dY; args[1] = &dX; args[2] = &dW;
        args[3] = &kCols; args[4] = &mRows; args[5] = &batchSize;
        args[6] = &bias; args[7] = &residual;
        if (_useAsyncMma)
        {
            _gpu.LaunchKernel(
                _fnGemmAsync,
                (uint)((mRows + 127) / 128), (uint)((batchSize + 127) / 128), 1,
                256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "gemm_f16_mma_async");
        }
        else
        {
            _gpu.LaunchKernel(
                _fnGemmWmma,
                (uint)((mRows + 63) / 64), (uint)((batchSize + 63) / 64), 1,
                128, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "gemm_f16_wmma_64x64");
        }
    }

    private void LaunchTransposeTcCt(IntPtr dDst, IntPtr dSrcTc, int outC, int totalOutLen, int tStart, int curT, int accumulate, int clampAudio)
    {
        void** args = stackalloc void*[8];
        args[0] = &dDst; args[1] = &dSrcTc; args[2] = &outC; args[3] = &totalOutLen;
        args[4] = &tStart; args[5] = &curT; args[6] = &accumulate; args[7] = &clampAudio;
        _gpu.LaunchKernel(_fnTransTcCt, (uint)((curT + 255) / 256), (uint)outC, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "qwen3_transpose_tc_to_ct_f32");
    }

    private void LaunchCol2ImTransConv(
        IntPtr dDst, IntPtr dSrcTile, IntPtr dBias, IntPtr dPrevTail, IntPtr dNextTail,
        int outC, int curInT, int tileGlobalInStart, int outLenTotal, int kernelSize, int stride)
    {
        int work = Math.Max(curInT * stride, Math.Max(0, kernelSize - stride));
        void** args = stackalloc void*[11];
        args[0] = &dDst; args[1] = &dSrcTile; args[2] = &dBias;
        args[3] = &dPrevTail; args[4] = &dNextTail;
        args[5] = &outC; args[6] = &curInT; args[7] = &tileGlobalInStart;
        args[8] = &outLenTotal; args[9] = &kernelSize; args[10] = &stride;
        _gpu.LaunchKernel(_fnCol2ImTrans, (uint)((work + 255) / 256), (uint)outC, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "qwen3_causal_col2im_transconv_f32");
    }

    private void LaunchUpdateHist(IntPtr dHistOut, IntPtr dHistIn, IntPtr dSrcPlanar, int channels, int srcLen, int padLeft)
    {
        void** args = stackalloc void*[6];
        args[0] = &dHistOut; args[1] = &dHistIn; args[2] = &dSrcPlanar;
        args[3] = &channels; args[4] = &srcLen; args[5] = &padLeft;
        _gpu.LaunchKernel(_fnUpdateHist, (uint)((padLeft + 255) / 256), (uint)channels, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)args, "qwen3_update_causal_hist_f32");
    }

    private void EnsureBuffer(ref IntPtr ptr, ref nuint capacity, nuint required)
    {
        if (required <= capacity && ptr != IntPtr.Zero)
            return;
        if (ptr != IntPtr.Zero)
            _gpu.FreeDevice(ptr);
        nuint alloc = Math.Max(required, (nuint)(1024UL * 1024UL));
        ptr = _gpu.AllocateDevice(alloc);
        capacity = alloc;
    }

    private static int ParseCudaSm(string arch)
    {
        if (string.IsNullOrEmpty(arch)) return 0;
        if (arch.StartsWith("sm_", StringComparison.OrdinalIgnoreCase) && int.TryParse(arch.AsSpan(3), out int sm))
            return sm;
        return 0;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_dBufA != IntPtr.Zero) _gpu.FreeDevice(_dBufA);
        if (_dBufB != IntPtr.Zero) _gpu.FreeDevice(_dBufB);
        if (_dResTmp1 != IntPtr.Zero) _gpu.FreeDevice(_dResTmp1);
        if (_dResTmp2 != IntPtr.Zero) _gpu.FreeDevice(_dResTmp2);
        if (_dColF16 != IntPtr.Zero) _gpu.FreeDevice(_dColF16);
        if (_dGemmOut != IntPtr.Zero) _gpu.FreeDevice(_dGemmOut);
        if (_dHistTmp != IntPtr.Zero) _gpu.FreeDevice(_dHistTmp);
        if (_dTailTmpA != IntPtr.Zero) _gpu.FreeDevice(_dTailTmpA);
        if (_dTailTmpB != IntPtr.Zero) _gpu.FreeDevice(_dTailTmpB);
        if (_dWavOut != IntPtr.Zero) _gpu.FreeDevice(_dWavOut);
        for (int i = 0; i < _weightAllocs.Count; i++)
            _gpu.FreeDevice(_weightAllocs[i]);
        _weightAllocs.Clear();
        _gpu.Dispose();
    }
}
