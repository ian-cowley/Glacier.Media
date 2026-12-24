namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gpu;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 zero-copy UMA backend for <c>Qwen3SpeechDecoder</c> stages <c>decoder.0..6</c>.
/// Pre-transposes weights to <c>[K, N]</c> FP16 in <c>MTLResourceStorageModeShared</c> slabs to reuse
/// <see cref="MetalInferenceKernels.GemmFp16Simdgroup"/> (<c>simdgroup_matrix&lt;half, 8, 8&gt;</c>) and encodes the
/// full decoder pass in a single <c>MTLCommandBuffer</c>.
/// </summary>
internal sealed unsafe class Qwen3MetalSpeechDecoder : IDisposable
{
    private const string MslSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct SnakeParams { uint channels; uint length; };
        struct Im2ColParams { uint inC; uint totalLen; uint tStart; uint curT; uint kernelSize; uint dilation; uint hasHist; };
        struct TransposeParams { uint outC; uint totalOutLen; uint tStart; uint curT; uint hasBias; uint accumulate; uint clampAudio; };
        struct Col2ImParams { uint outC; uint curInT; uint tileGlobalInStart; uint outLenTotal; uint kernelSize; uint stride; uint hasPrevTail; uint writeNextTail; };
        struct HistParams { uint channels; uint srcLen; uint padLeft; uint hasHistIn; };

        kernel void qwen3_snake_beta_f32(
            device float* dst [[buffer(0)]],
            device const float* src [[buffer(1)]],
            device const float* expAlpha [[buffer(2)]],
            device const float* invExpBeta [[buffer(3)]],
            constant SnakeParams& p [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint t = gid.x;
            uint c = gid.y;
            if (t >= p.length || c >= p.channels) return;
            ulong idx = ulong(c) * p.length + t;
            float x = src[idx];
            float s = sin(x * expAlpha[c]);
            dst[idx] = fma(invExpBeta[c], s * s, x);
        }

        kernel void qwen3_causal_im2col_f16(
            device half* dstCol [[buffer(0)]],
            device const float* srcPlanar [[buffer(1)]],
            device const float* histPlanar [[buffer(2)]],
            constant Im2ColParams& p [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint kDim = p.inC * p.kernelSize;
            uint col = gid.x;
            uint ti = gid.y;
            if (col >= kDim || ti >= p.curT) return;

            uint ic = col / p.kernelSize;
            uint k = col - ic * p.kernelSize;
            int padLeft = int((p.kernelSize - 1u) * p.dilation);
            int srcPos = int(p.tStart + ti) - padLeft + int(k * p.dilation);

            float val = 0.0f;
            if (srcPos >= 0) {
                if (srcPos < int(p.totalLen)) {
                    val = srcPlanar[ulong(ic) * p.totalLen + uint(srcPos)];
                }
            } else if (p.hasHist != 0u) {
                int hIdx = padLeft + srcPos;
                if (hIdx >= 0 && hIdx < padLeft) {
                    val = histPlanar[ulong(ic) * uint(padLeft) + uint(hIdx)];
                }
            }
            dstCol[ulong(ti) * kDim + col] = half(clamp(val, -65504.0f, 65504.0f));
        }

        kernel void qwen3_transpose_tc_to_ct_f32(
            device float* dstPlanar [[buffer(0)]],
            device const float* srcTc [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            constant TransposeParams& p [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint ti = gid.x;
            uint oc = gid.y;
            if (ti >= p.curT || oc >= p.outC) return;

            float v = srcTc[ulong(ti) * p.outC + oc];
            if (p.hasBias != 0u) v += bias[oc];
            ulong dstIdx = ulong(oc) * p.totalOutLen + (p.tStart + ti);
            if (p.accumulate != 0u) v += dstPlanar[dstIdx];
            if (p.clampAudio != 0u) v = clamp(v, -1.0f, 1.0f);
            dstPlanar[dstIdx] = v;
        }

        kernel void qwen3_causal_col2im_transconv_f32(
            device float* dstPlanar [[buffer(0)]],
            device const float* srcTile [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device const float* prevTail [[buffer(3)]],
            device float* nextTailOut [[buffer(4)]],
            constant Col2ImParams& p [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint pos = gid.x;
            uint oc = gid.y;
            if (oc >= p.outC) return;

            uint tileOutLen = p.curInT * p.stride;
            uint tailLen = p.kernelSize - p.stride;
            uint nCols = p.outC * p.kernelSize;
            uint ocColBase = oc * p.kernelSize;

            if (pos < tileOutLen) {
                uint ti = pos / p.stride;
                uint r = pos - ti * p.stride;
                float sum = bias[oc] + srcTile[ulong(ti) * nCols + ocColBase + r];
                if (r < tailLen) {
                    if (ti > 0u) {
                        sum += srcTile[ulong(ti - 1u) * nCols + ocColBase + r + p.stride];
                    } else if (p.hasPrevTail != 0u) {
                        sum += prevTail[ulong(oc) * tailLen + r];
                    }
                }
                uint dstT = p.tileGlobalInStart * p.stride + pos;
                if (dstT < p.outLenTotal) {
                    dstPlanar[ulong(oc) * p.outLenTotal + dstT] = sum;
                }
            }

            if (p.writeNextTail != 0u && pos < tailLen) {
                nextTailOut[ulong(oc) * tailLen + pos] = srcTile[ulong(p.curInT - 1u) * nCols + ocColBase + p.stride + pos];
            }
        }

        kernel void qwen3_update_causal_hist_f32(
            device float* histOut [[buffer(0)]],
            device const float* histIn [[buffer(1)]],
            device const float* srcPlanar [[buffer(2)]],
            constant HistParams& p [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint pos = gid.x;
            uint c = gid.y;
            if (pos >= p.padLeft || c >= p.channels) return;

            uint vIdx = p.srcLen + pos;
            float val = 0.0f;
            if (vIdx < p.padLeft) {
                if (p.hasHistIn != 0u) val = histIn[ulong(c) * p.padLeft + vIdx];
            } else {
                val = srcPlanar[ulong(c) * p.srcLen + (vIdx - p.padLeft)];
            }
            histOut[ulong(c) * p.padLeft + pos] = val;
        }
        """;

    [StructLayout(LayoutKind.Sequential)] private readonly record struct SnakeParams(uint Channels, uint Length);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Im2ColParams(uint InC, uint TotalLen, uint TStart, uint CurT, uint KernelSize, uint Dilation, uint HasHist);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct TransposeParams(uint OutC, uint TotalOutLen, uint TStart, uint CurT, uint HasBias, uint Accumulate, uint ClampAudio);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Col2ImParams(uint OutC, uint CurInT, uint TileGlobalInStart, uint OutLenTotal, uint KernelSize, uint Stride, uint HasPrevTail, uint WriteNextTail);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct HistParams(uint Channels, uint SrcLen, uint PadLeft, uint HasHistIn);

    internal sealed class MetalStreamState : IDisposable
    {
        private readonly MetalContext _ctx;
        public readonly MetalBufferSlice DecInHist;
        public readonly MetalBufferSlice[,] ResConv1Hist;
        public readonly MetalBufferSlice[] TransTails;
        public readonly MetalBufferSlice DecOutHist;
        private bool _disposed;

        internal MetalStreamState(MetalContext ctx, int decInElems, int[,] resElems, int[] tailElems, int decOutElems)
        {
            _ctx = ctx;
            DecInHist = AllocZero(decInElems);
            ResConv1Hist = new MetalBufferSlice[resElems.GetLength(0), resElems.GetLength(1)];
            for (int b = 0; b < resElems.GetLength(0); b++)
                for (int r = 0; r < resElems.GetLength(1); r++)
                    ResConv1Hist[b, r] = AllocZero(resElems[b, r]);
            TransTails = new MetalBufferSlice[tailElems.Length];
            for (int b = 0; b < tailElems.Length; b++)
                TransTails[b] = AllocZero(tailElems[b]);
            DecOutHist = AllocZero(decOutElems);
        }

        private MetalBufferSlice AllocZero(int floatCount)
        {
            if (floatCount <= 0) return _ctx.DummySlice;
            nuint bytes = checked((nuint)((long)floatCount * sizeof(float)));
            MetalBufferSlice s = _ctx.AllocateSlice(bytes);
            NativeMemory.Clear((void*)s.ContentsPtr, bytes);
            return s;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!DecInHist.IsEmpty && DecInHist.MtlBuffer != _ctx.DummyBufferHandle) _ctx.FreeDevice(DecInHist.ContentsPtr);
            for (int b = 0; b < ResConv1Hist.GetLength(0); b++)
                for (int r = 0; r < ResConv1Hist.GetLength(1); r++)
                    if (!ResConv1Hist[b, r].IsEmpty && ResConv1Hist[b, r].MtlBuffer != _ctx.DummyBufferHandle)
                        _ctx.FreeDevice(ResConv1Hist[b, r].ContentsPtr);
            for (int b = 0; b < TransTails.Length; b++)
                if (!TransTails[b].IsEmpty && TransTails[b].MtlBuffer != _ctx.DummyBufferHandle)
                    _ctx.FreeDevice(TransTails[b].ContentsPtr);
            if (!DecOutHist.IsEmpty && DecOutHist.MtlBuffer != _ctx.DummyBufferHandle) _ctx.FreeDevice(DecOutHist.ContentsPtr);
        }
    }

    private readonly struct ConvDesc(MetalBufferSlice wKnF16, MetalBufferSlice bF32, int inCh, int outCh, int kernel, int dilation)
    {
        public readonly MetalBufferSlice WKnF16 = wKnF16;
        public readonly MetalBufferSlice BF32 = bF32;
        public readonly int InCh = inCh;
        public readonly int OutCh = outCh;
        public readonly int Kernel = kernel;
        public readonly int Dilation = dilation;
    }

    private readonly struct TransConvDesc(MetalBufferSlice wKnF16, MetalBufferSlice bF32, int inCh, int outCh, int kernel, int stride)
    {
        public readonly MetalBufferSlice WKnF16 = wKnF16;
        public readonly MetalBufferSlice BF32 = bF32;
        public readonly int InCh = inCh;
        public readonly int OutCh = outCh;
        public readonly int Kernel = kernel;
        public readonly int Stride = stride;
    }

    private readonly struct SnakeDesc(MetalBufferSlice expA, MetalBufferSlice invB, int channels)
    {
        public readonly MetalBufferSlice ExpA = expA;
        public readonly MetalBufferSlice InvB = invB;
        public readonly int Channels = channels;
    }

    private sealed class ResUnitDesc
    {
        public required SnakeDesc Act1;
        public required ConvDesc Conv1;
        public required SnakeDesc Act2;
        public required ConvDesc Conv2;
    }

    private sealed class BlockDesc
    {
        public required SnakeDesc Snake;
        public required TransConvDesc TransConv;
        public required ResUnitDesc[] ResUnits;
    }

    private const long MaxTileBytes = 24L * 1024L * 1024L;
    private readonly MetalContext _ctx;
    private readonly bool _ownsContext;
    private readonly MetalInferenceKernels _kernels;
    private readonly bool _ownsKernels;
    private readonly IntPtr _library;
    private readonly IntPtr _psoSnake;
    private readonly IntPtr _psoIm2Col;
    private readonly IntPtr _psoTransTcCt;
    private readonly IntPtr _psoCol2ImTrans;
    private readonly IntPtr _psoUpdateHist;
    private readonly List<MetalBufferSlice> _slabs = new();
    private nuint _slabCursor;

    private readonly ConvDesc _decInConv;
    private readonly BlockDesc[] _blocks;
    private readonly SnakeDesc _decOutSnake;
    private readonly ConvDesc _decOutConv;

    private MetalBufferSlice _sBufA, _sBufB, _sRes1, _sRes2, _sColF16, _sGemm, _sHistTmp, _sTailA, _sTailB, _sWav;
    private bool _disposed;

    public string ActiveBackend => "Qwen3DecoderMetalFp16";

    private Qwen3MetalSpeechDecoder(
        MetalContext ctx, bool ownsCtx,
        MetalInferenceKernels kernels, bool ownsKernels,
        IntPtr library, IntPtr psoSnake, IntPtr psoIm2Col, IntPtr psoTransTcCt, IntPtr psoCol2ImTrans, IntPtr psoUpdateHist,
        List<MetalBufferSlice> slabs,
        ConvDesc decIn, BlockDesc[] blocks, SnakeDesc outSnake, ConvDesc decOut)
    {
        _ctx = ctx; _ownsContext = ownsCtx;
        _kernels = kernels; _ownsKernels = ownsKernels;
        _library = library;
        _psoSnake = psoSnake; _psoIm2Col = psoIm2Col; _psoTransTcCt = psoTransTcCt;
        _psoCol2ImTrans = psoCol2ImTrans; _psoUpdateHist = psoUpdateHist;
        _slabs = slabs;
        _decInConv = decIn; _blocks = blocks; _decOutSnake = outSnake; _decOutConv = decOut;
    }

    public static Qwen3MetalSpeechDecoder? TryCreate(
        MediaDevicePreference devicePreference,
        bool enableGpu,
        MetalContext? sharedCtx,
        MetalInferenceKernels? sharedKernels,
        (float[] W, float[] B, int InCh, int OutCh, int Kernel, int Dilation) decIn,
        (float[] ExpA, float[] InvB, float[] TransWPacked, float[] TransB, int InCh, int OutCh, int Kernel, int Stride,
         (float[] A1E, float[] A1I, float[] C1W, float[] C1B, int Dilation, float[] A2E, float[] A2I, float[] C2W, float[] C2B)[] ResUnits)[] blocks,
        (float[] ExpA, float[] InvB) outSnake,
        (float[] W, float[] B, int InCh, int OutCh, int Kernel, int Dilation) decOut)
    {
        if (!OperatingSystem.IsMacOS() || !enableGpu || devicePreference == MediaDevicePreference.Cpu)
            return null;
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_CPU"), "1", StringComparison.Ordinal))
            return null;
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_DECODER_CPU"), "1", StringComparison.Ordinal))
            return null;

        foreach (var blk in blocks)
            if (blk.Kernel > 2 * blk.Stride) return null;

        bool ownsCtx = sharedCtx == null;
        bool ownsKernels = sharedKernels == null;
        MetalContext? ctx = sharedCtx;
        MetalInferenceKernels? kernels = sharedKernels;
        IntPtr lib = IntPtr.Zero;
        var slabs = new List<MetalBufferSlice>();
        nuint cursor = 0;

        try
        {
            if (ctx == null)
            {
                if (!MetalContext.IsSupported) return null;
                ctx = new MetalContext(0);
            }
            kernels ??= new MetalInferenceKernels(ctx);

            lib = ctx.CompileLibrary(MslSource);
            IntPtr psoSnake = ctx.CreatePipeline(lib, "qwen3_snake_beta_f32", out _, out _);
            IntPtr psoIm2Col = ctx.CreatePipeline(lib, "qwen3_causal_im2col_f16", out _, out _);
            IntPtr psoTrans = ctx.CreatePipeline(lib, "qwen3_transpose_tc_to_ct_f32", out _, out _);
            IntPtr psoCol2Im = ctx.CreatePipeline(lib, "qwen3_causal_col2im_transconv_f32", out _, out _);
            IntPtr psoHist = ctx.CreatePipeline(lib, "qwen3_update_causal_hist_f32", out _, out _);

            MetalBufferSlice AllocSlab(nuint bytes)
            {
                nuint aligned = (bytes + (nuint)63) & ~(nuint)63;
                if (slabs.Count == 0 || cursor + aligned > slabs[^1].ByteLength)
                {
                    nuint slabSize = Math.Max(aligned, (nuint)(256UL * 1024UL * 1024UL));
                    slabs.Add(ctx.AllocateSlice(slabSize));
                    cursor = 0;
                }
                var s = slabs[^1].SubSlice(cursor, aligned);
                cursor += aligned;
                return s;
            }

            // Pre-transpose W[N, K] -> W_KN[K, N] in FP16 for gemm_f16_simdgroup_f32 (A[M,K] * B[K,N]).
            MetalBufferSlice UploadTransposedF16(float[] wNk, int nRows, int kCols)
            {
                nuint bytes = checked((nuint)((long)kCols * nRows * sizeof(Half)));
                var s = AllocSlab(bytes);
                Half* dst = (Half*)s.ContentsPtr;
                for (int r = 0; r < nRows; r++)
                {
                    int srcBase = r * kCols;
                    for (int k = 0; k < kCols; k++)
                        dst[(nint)k * nRows + r] = (Half)Math.Clamp(wNk[srcBase + k], -65504f, 65504f);
                }
                return s;
            }

            MetalBufferSlice UploadF32(float[] src)
            {
                nuint bytes = checked((nuint)((long)src.Length * sizeof(float)));
                var s = AllocSlab(bytes);
                fixed (float* p = src)
                    Buffer.MemoryCopy(p, (void*)s.ContentsPtr, bytes, bytes);
                return s;
            }

            var dDecIn = new ConvDesc(UploadTransposedF16(decIn.W, decIn.OutCh, decIn.InCh * decIn.Kernel), UploadF32(decIn.B), decIn.InCh, decIn.OutCh, decIn.Kernel, decIn.Dilation);
            var dBlocks = new BlockDesc[blocks.Length];
            for (int b = 0; b < blocks.Length; b++)
            {
                var sb = blocks[b];
                var dUnits = new ResUnitDesc[sb.ResUnits.Length];
                for (int r = 0; r < sb.ResUnits.Length; r++)
                {
                    var ru = sb.ResUnits[r];
                    dUnits[r] = new ResUnitDesc
                    {
                        Act1 = new SnakeDesc(UploadF32(ru.A1E), UploadF32(ru.A1I), sb.OutCh),
                        Conv1 = new ConvDesc(UploadTransposedF16(ru.C1W, sb.OutCh, sb.OutCh * 7), UploadF32(ru.C1B), sb.OutCh, sb.OutCh, 7, ru.Dilation),
                        Act2 = new SnakeDesc(UploadF32(ru.A2E), UploadF32(ru.A2I), sb.OutCh),
                        Conv2 = new ConvDesc(UploadTransposedF16(ru.C2W, sb.OutCh, sb.OutCh), UploadF32(ru.C2B), sb.OutCh, sb.OutCh, 1, 1)
                    };
                }
                dBlocks[b] = new BlockDesc
                {
                    Snake = new SnakeDesc(UploadF32(sb.ExpA), UploadF32(sb.InvB), sb.InCh),
                    TransConv = new TransConvDesc(UploadTransposedF16(sb.TransWPacked, sb.OutCh * sb.Kernel, sb.InCh), UploadF32(sb.TransB), sb.InCh, sb.OutCh, sb.Kernel, sb.Stride),
                    ResUnits = dUnits
                };
            }
            var dOutSnake = new SnakeDesc(UploadF32(outSnake.ExpA), UploadF32(outSnake.InvB), decOut.InCh);
            var dDecOut = new ConvDesc(UploadTransposedF16(decOut.W, decOut.OutCh, decOut.InCh * decOut.Kernel), UploadF32(decOut.B), decOut.InCh, decOut.OutCh, decOut.Kernel, decOut.Dilation);

            var inst = new Qwen3MetalSpeechDecoder(ctx, ownsCtx, kernels, ownsKernels, lib, psoSnake, psoIm2Col, psoTrans, psoCol2Im, psoHist, slabs, dDecIn, dBlocks, dOutSnake, dDecOut);
            inst._slabCursor = cursor;
            GlacierDiagnostics.LogInformation($"[Qwen3Decoder] Using Apple Metal FP16 simdgroup_matrix decoder on {ctx.DeviceName}.");
            return inst;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Qwen3Decoder] Metal init skipped ({ex.Message}); using CPU SIMD.", ex);
            if (ctx != null)
            {
                for (int i = 0; i < slabs.Count; i++) ctx.FreeDevice(slabs[i].ContentsPtr);
                if (lib != IntPtr.Zero) MetalDriver.ReleaseObject(lib);
                if (ownsKernels && kernels != null) kernels.Dispose();
                if (ownsCtx) ctx.Dispose();
            }
            return null;
        }
    }

    public MetalStreamState CreateStreamState()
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
                resHist[b, r] = blk.ResUnits[r].Conv1.InCh * (blk.ResUnits[r].Conv1.Kernel - 1) * blk.ResUnits[r].Conv1.Dilation;
        }
        int decOutHist = _decOutConv.InCh * (_decOutConv.Kernel - 1) * _decOutConv.Dilation;
        return new MetalStreamState(_ctx, decInHist, resHist, tailElems, decOutHist);
    }

    private void PreallocateScratch(int len4T)
    {
        int curLen = len4T;
        nuint maxAct = checked((nuint)((long)_decInConv.InCh * curLen * sizeof(float)));
        nuint maxRes = 0;
        nuint maxCol = 0;
        nuint maxGemm = 0;
        nuint maxHist = 0;
        nuint maxTail = 0;

        void AccountConv(in ConvDesc c, int len, bool trackHist)
        {
            int kDim = c.InCh * c.Kernel;
            int tileT = ComputeTileT(len, kDim, c.OutCh);
            nuint col = checked((nuint)((long)tileT * kDim * sizeof(Half)));
            nuint gemm = checked((nuint)((long)tileT * c.OutCh * sizeof(float)));
            if (col > maxCol) maxCol = col;
            if (gemm > maxGemm) maxGemm = gemm;
            if (trackHist)
            {
                int padLeft = (c.Kernel - 1) * c.Dilation;
                if (padLeft > 0)
                {
                    nuint h = checked((nuint)((long)c.InCh * padLeft * sizeof(float)));
                    if (h > maxHist) maxHist = h;
                }
            }
        }

        AccountConv(_decInConv, curLen, trackHist: true);
        nuint dec0Out = checked((nuint)((long)_decInConv.OutCh * curLen * sizeof(float)));
        if (dec0Out > maxAct) maxAct = dec0Out;

        for (int b = 0; b < _blocks.Length; b++)
        {
            var blk = _blocks[b];
            var tc = blk.TransConv;
            int nCols = tc.OutCh * tc.Kernel;
            int tileT = ComputeTileT(curLen, tc.InCh, nCols);
            nuint col = checked((nuint)((long)tileT * tc.InCh * sizeof(Half)));
            nuint gemm = checked((nuint)((long)tileT * nCols * sizeof(float)));
            if (col > maxCol) maxCol = col;
            if (gemm > maxGemm) maxGemm = gemm;
            int tailLen = Math.Max(0, tc.Kernel - tc.Stride);
            if (tailLen > 0)
            {
                nuint tb = checked((nuint)((long)tc.OutCh * tailLen * sizeof(float)));
                if (tb > maxTail) maxTail = tb;
                if (tb > maxHist) maxHist = tb;
            }

            curLen *= tc.Stride;
            nuint nextBytes = checked((nuint)((long)tc.OutCh * curLen * sizeof(float)));
            if (nextBytes > maxAct) maxAct = nextBytes;
            if (nextBytes > maxRes) maxRes = nextBytes;

            for (int r = 0; r < blk.ResUnits.Length; r++)
            {
                var ru = blk.ResUnits[r];
                AccountConv(ru.Conv1, curLen, trackHist: true);
                AccountConv(ru.Conv2, curLen, trackHist: false);
            }
        }

        AccountConv(_decOutConv, curLen, trackHist: true);
        nuint wavBytes = checked((nuint)((long)curLen * sizeof(float)));

        EnsureSlice(ref _sBufA, maxAct);
        EnsureSlice(ref _sBufB, maxAct);
        if (maxRes > 0) { EnsureSlice(ref _sRes1, maxRes); EnsureSlice(ref _sRes2, maxRes); }
        if (maxCol > 0) EnsureSlice(ref _sColF16, maxCol);
        if (maxGemm > 0) EnsureSlice(ref _sGemm, maxGemm);
        if (maxHist > 0) EnsureSlice(ref _sHistTmp, maxHist);
        if (maxTail > 0) { EnsureSlice(ref _sTailA, maxTail); EnsureSlice(ref _sTailB, maxTail); }
        EnsureSlice(ref _sWav, wavBytes);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] DecodeDecoderStages(float[] latent4T, int len4T, MetalStreamState? state = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (len4T <= 0) return [];

        // Pre-allocate/grow all Metal shared buffers BEFORE opening the command batch so
        // FreeDevice never triggers an unexpected EndBatchAndWait mid-encoding.
        PreallocateScratch(len4T);

        nuint inBytes = checked((nuint)((long)_decInConv.InCh * len4T * sizeof(float)));
        fixed (float* pLat = latent4T)
            Buffer.MemoryCopy(pLat, (void*)_sBufA.ContentsPtr, inBytes, inBytes);

        int curLen = len4T;

        _ctx.BeginBatch();
        try
        {
            EncodeCausalConv1D(_sBufA, _sBufB, _decInConv, curLen, accumulate: false, clampAudio: false, state?.DecInHist ?? _ctx.DummySlice, hasHist: state != null);
            MetalBufferSlice sCur = _sBufB;
            bool curIsB = true;

            for (int b = 0; b < _blocks.Length; b++)
            {
                var blk = _blocks[b];
                EncodeSnake(sCur, sCur, blk.Snake, curLen);

                int nextLen = curLen * blk.TransConv.Stride;
                MetalBufferSlice sNext = curIsB ? _sBufA : _sBufB;

                EncodeTransConv(sCur, sNext, blk.TransConv, curLen, state?.TransTails[b] ?? _ctx.DummySlice, hasState: state != null);
                curLen = nextLen;
                sCur = sNext;
                curIsB = !curIsB;

                for (int r = 0; r < blk.ResUnits.Length; r++)
                {
                    var ru = blk.ResUnits[r];
                    EncodeSnake(_sRes1, sCur, ru.Act1, curLen);
                    EncodeCausalConv1D(_sRes1, _sRes2, ru.Conv1, curLen, accumulate: false, clampAudio: false, state != null ? state.ResConv1Hist[b, r] : _ctx.DummySlice, hasHist: state != null);
                    EncodeSnake(_sRes2, _sRes2, ru.Act2, curLen);
                    EncodeCausalConv1D(_sRes2, sCur, ru.Conv2, curLen, accumulate: true, clampAudio: false, _ctx.DummySlice, hasHist: false);
                }
            }

            EncodeSnake(sCur, sCur, _decOutSnake, curLen);
            EncodeCausalConv1D(sCur, _sWav, _decOutConv, curLen, accumulate: false, clampAudio: true, state?.DecOutHist ?? _ctx.DummySlice, hasHist: state != null);
            _ctx.EndBatchAndWait();
        }
        catch
        {
            _ctx.CancelBatch();
            throw;
        }

        var wav = new float[curLen];
        fixed (float* pWav = wav)
            Buffer.MemoryCopy((void*)_sWav.ContentsPtr, pWav, checked((nuint)((long)curLen * sizeof(float))), checked((nuint)((long)curLen * sizeof(float))));
        return wav;
    }

    private void EncodeCausalConv1D(MetalBufferSlice src, MetalBufferSlice dst, in ConvDesc c, int len, bool accumulate, bool clampAudio, MetalBufferSlice hist, bool hasHist)
    {
        int kDim = c.InCh * c.Kernel;
        int tileT = ComputeTileT(len, kDim, c.OutCh);

        for (int t0 = 0; t0 < len; t0 += tileT)
        {
            int curT = Math.Min(tileT, len - t0);
            var ip = new Im2ColParams((uint)c.InCh, (uint)len, (uint)t0, (uint)curT, (uint)c.Kernel, (uint)c.Dilation, hasHist ? 1u : 0u);
            Span<(IntPtr, nuint, nuint)> ib = [_sColF16.Bind(0), src.Bind(1), hist.Bind(2)];
            _ctx.DispatchCompute(_psoIm2Col, MetalSize.Create2D((uint)((kDim + 15) / 16), (uint)((curT + 15) / 16)), MetalSize.Create2D(16, 16), ib, AsBytes(ref ip), 3);

            _kernels.GemmFp16Simdgroup(_sColF16.ContentsPtr, c.WKnF16.ContentsPtr, _sGemm.ContentsPtr, (uint)curT, (uint)c.OutCh, (uint)kDim);

            var tp = new TransposeParams((uint)c.OutCh, (uint)len, (uint)t0, (uint)curT, 1u, accumulate ? 1u : 0u, clampAudio ? 1u : 0u);
            Span<(IntPtr, nuint, nuint)> tb = [dst.Bind(0), _sGemm.Bind(1), c.BF32.Bind(2)];
            _ctx.DispatchCompute(_psoTransTcCt, MetalSize.Create2D((uint)((curT + 31) / 32), (uint)((c.OutCh + 7) / 8)), MetalSize.Create2D(32, 8), tb, AsBytes(ref tp), 3);
        }

        if (hasHist)
        {
            int padLeft = (c.Kernel - 1) * c.Dilation;
            if (padLeft > 0)
            {
                var hp = new HistParams((uint)c.InCh, (uint)len, (uint)padLeft, 1u);
                Span<(IntPtr, nuint, nuint)> hb = [_sHistTmp.Bind(0), hist.Bind(1), src.Bind(2)];
                _ctx.DispatchCompute(_psoUpdateHist, MetalSize.Create2D((uint)((padLeft + 31) / 32), (uint)((c.InCh + 7) / 8)), MetalSize.Create2D(32, 8), hb, AsBytes(ref hp), 3);
                // Copy _sHistTmp back into hist via a second 1D/2D copy through update kernel with srcLen=0
                var cp = new HistParams((uint)c.InCh, 0u, (uint)padLeft, 1u);
                Span<(IntPtr, nuint, nuint)> cb = [hist.Bind(0), _sHistTmp.Bind(1), src.Bind(2)];
                _ctx.DispatchCompute(_psoUpdateHist, MetalSize.Create2D((uint)((padLeft + 31) / 32), (uint)((c.InCh + 7) / 8)), MetalSize.Create2D(32, 8), cb, AsBytes(ref cp), 3);
            }
        }
    }

    private void EncodeTransConv(MetalBufferSlice src, MetalBufferSlice dst, in TransConvDesc tc, int inLen, MetalBufferSlice stateTail, bool hasState)
    {
        int nCols = tc.OutCh * tc.Kernel;
        int outLenTotal = inLen * tc.Stride;
        int tailLen = Math.Max(0, tc.Kernel - tc.Stride);
        int tileT = ComputeTileT(inLen, tc.InCh, nCols);

        MetalBufferSlice tailA = _sTailA;
        MetalBufferSlice tailB = _sTailB;
        MetalBufferSlice lastTail = _ctx.DummySlice;

        for (int t0 = 0; t0 < inLen; t0 += tileT)
        {
            int curT = Math.Min(tileT, inLen - t0);
            bool hasNext = t0 + curT < inLen;
            var ip = new Im2ColParams((uint)tc.InCh, (uint)inLen, (uint)t0, (uint)curT, 1u, 1u, 0u);
            Span<(IntPtr, nuint, nuint)> ib = [_sColF16.Bind(0), src.Bind(1), _ctx.DummySlice.Bind(2)];
            _ctx.DispatchCompute(_psoIm2Col, MetalSize.Create2D((uint)((tc.InCh + 15) / 16), (uint)((curT + 15) / 16)), MetalSize.Create2D(16, 16), ib, AsBytes(ref ip), 3);

            _kernels.GemmFp16Simdgroup(_sColF16.ContentsPtr, tc.WKnF16.ContentsPtr, _sGemm.ContentsPtr, (uint)curT, (uint)nCols, (uint)tc.InCh);

            bool hasPrev = t0 == 0 ? hasState : true;
            bool writeNext = tailLen > 0 && (hasNext || hasState);
            MetalBufferSlice prev = t0 == 0 ? stateTail : tailA;
            MetalBufferSlice next = writeNext ? tailB : _ctx.DummySlice;
            var cp = new Col2ImParams((uint)tc.OutCh, (uint)curT, (uint)t0, (uint)outLenTotal, (uint)tc.Kernel, (uint)tc.Stride, hasPrev ? 1u : 0u, writeNext ? 1u : 0u);
            uint work = (uint)Math.Max(curT * tc.Stride, tailLen);
            Span<(IntPtr, nuint, nuint)> cb = [dst.Bind(0), _sGemm.Bind(1), tc.BF32.Bind(2), prev.Bind(3), next.Bind(4)];
            _ctx.DispatchCompute(_psoCol2ImTrans, MetalSize.Create2D((work + 31u) / 32u, (uint)((tc.OutCh + 7) / 8)), MetalSize.Create2D(32, 8), cb, AsBytes(ref cp), 5);

            if (writeNext) { lastTail = next; (tailA, tailB) = (tailB, tailA); }
        }

        if (hasState && tailLen > 0 && lastTail.MtlBuffer != _ctx.DummyBufferHandle)
        {
            var cp = new HistParams((uint)tc.OutCh, 0u, (uint)tailLen, 1u);
            Span<(IntPtr, nuint, nuint)> cb = [stateTail.Bind(0), lastTail.Bind(1), src.Bind(2)];
            _ctx.DispatchCompute(_psoUpdateHist, MetalSize.Create2D((uint)((tailLen + 31) / 32), (uint)((tc.OutCh + 7) / 8)), MetalSize.Create2D(32, 8), cb, AsBytes(ref cp), 3);
        }
    }

    private void EncodeSnake(MetalBufferSlice dst, MetalBufferSlice src, in SnakeDesc s, int length)
    {
        var p = new SnakeParams((uint)s.Channels, (uint)length);
        Span<(IntPtr, nuint, nuint)> b = [dst.Bind(0), src.Bind(1), s.ExpA.Bind(2), s.InvB.Bind(3)];
        _ctx.DispatchCompute(_psoSnake, MetalSize.Create2D((uint)((length + 31) / 32), (uint)((s.Channels + 7) / 8)), MetalSize.Create2D(32, 8), b, AsBytes(ref p), 4);
    }

    private static int ComputeTileT(int totalLen, int kDim, int outCols)
    {
        int maxByCol = (int)(MaxTileBytes / Math.Max(1L, (long)kDim * sizeof(Half)));
        int maxByOut = (int)(MaxTileBytes / Math.Max(1L, (long)outCols * sizeof(float)));
        int cap = Math.Max(64, Math.Min(32768, Math.Min(maxByCol, maxByOut)));
        return totalLen <= cap ? totalLen : Math.Max(64, (cap / 64) * 64);
    }

    private void EnsureSlice(ref MetalBufferSlice slice, nuint required)
    {
        if (!slice.IsEmpty && slice.ByteLength >= required) return;
        if (!slice.IsEmpty) _ctx.FreeDevice(slice.ContentsPtr);
        slice = _ctx.AllocateSlice(Math.Max(required, (nuint)(1024UL * 1024UL)));
    }

    private static ReadOnlySpan<byte> AsBytes<T>(ref T value) where T : unmanaged
        => MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref value, 1));

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _ = _slabCursor;
        foreach (var s in new[] { _sBufA, _sBufB, _sRes1, _sRes2, _sColF16, _sGemm, _sHistTmp, _sTailA, _sTailB, _sWav })
            if (!s.IsEmpty) _ctx.FreeDevice(s.ContentsPtr);
        for (int i = 0; i < _slabs.Count; i++) _ctx.FreeDevice(_slabs[i].ContentsPtr);
        _slabs.Clear();
        MetalDriver.ReleaseObject(_psoSnake);
        MetalDriver.ReleaseObject(_psoIm2Col);
        MetalDriver.ReleaseObject(_psoTransTcCt);
        MetalDriver.ReleaseObject(_psoCol2ImTrans);
        MetalDriver.ReleaseObject(_psoUpdateHist);
        MetalDriver.ReleaseObject(_library);
        if (_ownsKernels) _kernels.Dispose();
        if (_ownsContext) _ctx.Dispose();
    }
}
