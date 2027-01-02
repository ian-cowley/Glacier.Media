namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gpu;

public unsafe sealed partial class Wan3DVaeEncoder
{
    private MetalContext? _metalCtx;
    private WanMetalKernels? _metalWan;
    private readonly Dictionary<string, MetalBufferSlice> _mWeights = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (MetalBufferSlice W0, MetalBufferSlice W1, MetalBufferSlice W2)> _mTapF16 = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (MetalBufferSlice W0, MetalBufferSlice W1, MetalBufferSlice W2)> _mTimeF32 = new(StringComparer.Ordinal);

    private bool IsMetalAccelerated => _metalCtx != null && _metalWan != null;

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void TryInitMetal(MediaDevicePreference pref)
    {
        if (!OperatingSystem.IsMacOS()) return;
        if (pref is MediaDevicePreference.Cpu or MediaDevicePreference.Cuda or MediaDevicePreference.Hip) return;

        MetalContext? ctx = null;
        WanMetalKernels? wan = null;
        try
        {
            if (!MetalContext.IsSupported) return;
            ctx = new MetalContext(0);
            wan = new WanMetalKernels(ctx);
            _metalCtx = ctx;
            _metalWan = wan;
            GlacierDiagnostics.LogInformation(
                $"[Wan3DVaeEncoder] Initialized Apple Metal UMA on {ctx.DeviceName} ({ctx.ArchString}; {ctx.GetMemoryTelemetrySummary()}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Wan3DVaeEncoder] Metal init skipped [{ex.GetType().Name}]: {ex.Message}; falling back to CPU SIMD.", ex);
            wan?.Dispose(); ctx?.Dispose();
        }
    }

    private void DisposeMetal()
    {
        if (_metalCtx != null)
        {
            _metalCtx.Synchronize();
            foreach (var s in _mWeights.Values)
                if (!s.IsEmpty) _metalCtx.FreeDevice(s.ContentsPtr);
            _mWeights.Clear();
            foreach (var t in _mTapF16.Values)
            {
                if (!t.W0.IsEmpty) _metalCtx.FreeDevice(t.W0.ContentsPtr);
                if (!t.W1.IsEmpty) _metalCtx.FreeDevice(t.W1.ContentsPtr);
                if (!t.W2.IsEmpty) _metalCtx.FreeDevice(t.W2.ContentsPtr);
            }
            _mTapF16.Clear();
            foreach (var t in _mTimeF32.Values)
            {
                if (!t.W0.IsEmpty) _metalCtx.FreeDevice(t.W0.ContentsPtr);
                if (!t.W1.IsEmpty) _metalCtx.FreeDevice(t.W1.ContentsPtr);
                if (!t.W2.IsEmpty) _metalCtx.FreeDevice(t.W2.ContentsPtr);
            }
            _mTimeF32.Clear();
        }
        _metalWan?.Dispose(); _metalWan = null;
        _metalCtx?.Dispose(); _metalCtx = null;
    }

    private MetalBufferSlice GetMetalW(string name)
    {
        if (_mWeights.TryGetValue(name, out var s)) return s;
        float[] data = LoadTensorFloats(_weights, name);
        s = _metalCtx!.AllocateSlice((nuint)((long)data.Length * sizeof(float)));
        data.AsSpan().CopyTo(new Span<float>((void*)s.ContentsPtr, data.Length));
        _mWeights[name] = s;
        return s;
    }

    private MetalBufferSlice TryGetMetalW(string name)
    {
        if (_mWeights.TryGetValue(name, out var s)) return s;
        if (!_weights.ContainsTensor(name)) return default;
        return GetMetalW(name);
    }

    private (MetalBufferSlice W0, MetalBufferSlice W1, MetalBufferSlice W2) GetMetalTapF16(string name, int outC, int inC)
    {
        if (_mTapF16.TryGetValue(name, out var cached)) return cached;
        float[] raw = LoadTensorFloats(_weights, name);
        int tapStride = checked(outC * inC);
        int sliceLen = checked(9 * tapStride);
        var w0 = new ushort[sliceLen];
        var w1 = new ushort[sliceLen];
        var w2 = new ushort[sliceLen];
        Parallel.For(0, outC, oc =>
        {
            for (int ic = 0; ic < inC; ic++)
            {
                int pairIdx = oc * inC + ic;
                int srcBase = pairIdx * 27;
                for (int tap = 0; tap < 9; tap++)
                {
                    int dstIdx = tap * tapStride + pairIdx;
                    w0[dstIdx] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(raw[srcBase + tap], -65504f, 65504f));
                    w1[dstIdx] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(raw[srcBase + 9 + tap], -65504f, 65504f));
                    w2[dstIdx] = BitConverter.HalfToUInt16Bits((Half)Math.Clamp(raw[srcBase + 18 + tap], -65504f, 65504f));
                }
            }
        });
        nuint bytes = (nuint)((long)sliceLen * sizeof(ushort));
        var d0 = _metalCtx!.AllocateSlice(bytes);
        var d1 = _metalCtx.AllocateSlice(bytes);
        var d2 = _metalCtx.AllocateSlice(bytes);
        w0.AsSpan().CopyTo(new Span<ushort>((void*)d0.ContentsPtr, sliceLen));
        w1.AsSpan().CopyTo(new Span<ushort>((void*)d1.ContentsPtr, sliceLen));
        w2.AsSpan().CopyTo(new Span<ushort>((void*)d2.ContentsPtr, sliceLen));
        var tuple = (d0, d1, d2);
        _mTapF16[name] = tuple;
        return tuple;
    }

    private (MetalBufferSlice W0, MetalBufferSlice W1, MetalBufferSlice W2) GetMetalTimeConvF32(string name, int outC, int inC)
    {
        if (_mTimeF32.TryGetValue(name, out var cached)) return cached;
        float[] raw = LoadTensorFloats(_weights, name);
        int sliceLen = checked(outC * inC);
        var w0 = new float[sliceLen];
        var w1 = new float[sliceLen];
        var w2 = new float[sliceLen];
        for (int p = 0; p < sliceLen; p++)
        {
            w0[p] = raw[p * 3 + 0];
            w1[p] = raw[p * 3 + 1];
            w2[p] = raw[p * 3 + 2];
        }
        nuint bytes = (nuint)((long)sliceLen * sizeof(float));
        var d0 = _metalCtx!.AllocateSlice(bytes);
        var d1 = _metalCtx.AllocateSlice(bytes);
        var d2 = _metalCtx.AllocateSlice(bytes);
        w0.AsSpan().CopyTo(new Span<float>((void*)d0.ContentsPtr, sliceLen));
        w1.AsSpan().CopyTo(new Span<float>((void*)d1.ContentsPtr, sliceLen));
        w2.AsSpan().CopyTo(new Span<float>((void*)d2.ContentsPtr, sliceLen));
        var tuple = (d0, d1, d2);
        _mTimeF32[name] = tuple;
        return tuple;
    }

    private sealed class MetalCausalCache
    {
        private readonly MetalContext _ctx;
        private readonly Dictionary<string, (MetalBufferSlice T0, MetalBufferSlice T1)> _slots = new(StringComparer.Ordinal);
        public MetalCausalCache(MetalContext ctx) => _ctx = ctx;

        public (MetalBufferSlice T0, MetalBufferSlice T1) Get(string prefix)
            => _slots.TryGetValue(prefix, out var p) ? p : (default, default);

        public void Update(string prefix, MetalBufferSlice t0, MetalBufferSlice t1)
        {
            MetalBufferSlice Clone(MetalBufferSlice src)
            {
                if (src.IsEmpty) return default;
                var dst = _ctx.AllocateSlice(src.ByteLength);
                Buffer.MemoryCopy((void*)src.ContentsPtr, (void*)dst.ContentsPtr, src.ByteLength, src.ByteLength);
                return dst;
            }
            var n0 = Clone(t0);
            var n1 = Clone(t1);
            if (_slots.TryGetValue(prefix, out var old))
            {
                if (!old.T0.IsEmpty) _ctx.FreeDevice(old.T0.ContentsPtr);
                if (!old.T1.IsEmpty) _ctx.FreeDevice(old.T1.ContentsPtr);
            }
            _slots[prefix] = (n0, n1);
        }

        public void Clear()
        {
            foreach (var p in _slots.Values)
            {
                if (!p.T0.IsEmpty) _ctx.FreeDevice(p.T0.ContentsPtr);
                if (!p.T1.IsEmpty) _ctx.FreeDevice(p.T1.ContentsPtr);
            }
            _slots.Clear();
        }
    }

    private float[] EncodePlanarVideoMetal(
        IReadOnlyList<float[]> planarFrames,
        int width,
        int height,
        int temporalLatentFrames,
        int latentH,
        int latentW)
    {
        MetalContext ctx = _metalCtx!;
        WanMetalKernels wan = _metalWan!;
        int planarLen = checked(3 * height * width);
        int outSpatial = latentH * latentW;
        int latentFrameFloats = LatentChannels * outSpatial;
        float[] output = new float[checked(temporalLatentFrames * latentFrameFloats)];
        var cache = new MetalCausalCache(ctx);

        MetalBufferSlice AllocF32(int count) => ctx.AllocateSlice((nuint)((long)count * sizeof(float)));
        MetalBufferSlice AllocF16(int count) => ctx.AllocateSlice((nuint)((long)count * sizeof(ushort)));
        void Free(ref MetalBufferSlice s) { if (!s.IsEmpty) { ctx.FreeDevice(s.ContentsPtr); s = default; } }
        void FreeList(List<MetalBufferSlice> list) { for (int i = 0; i < list.Count; i++) { var s = list[i]; Free(ref s); } list.Clear(); }

        List<MetalBufferSlice> RunConv3D(List<MetalBufferSlice> inputs, int inC, int outC, int h, int w, string prefix)
        {
            var (ct0, ct1) = cache.Get(prefix);
            var (w0, w1, w2) = GetMetalTapF16($"{prefix}.weight", outC, inC);
            var bias = TryGetMetalW($"{prefix}.bias");
            int spatial = h * w;
            var convNhwc = AllocF32(outC * spatial);
            var h16Cache = new Dictionary<IntPtr, MetalBufferSlice>();
            MetalBufferSlice ToNhwcF16(MetalBufferSlice frame)
            {
                if (h16Cache.TryGetValue(frame.ContentsPtr, out var ex)) return ex;
                var hBuf = AllocF16(inC * spatial);
                wan.NchwF32ToNhwcF16(frame, hBuf, inC, spatial);
                h16Cache[frame.ContentsPtr] = hBuf;
                return hBuf;
            }
            var outs = new List<MetalBufferSlice>(inputs.Count);
            ctx.BeginBatch();
            try
            {
                for (int k = 0; k < inputs.Count; k++)
                {
                    MetalBufferSlice t0 = k == 0 ? ct0 : (k == 1 ? ct1 : inputs[k - 2]);
                    MetalBufferSlice t1 = k == 0 ? ct1 : inputs[k - 1];
                    MetalBufferSlice t2 = inputs[k];
                    bool acc = false;
                    if (!t0.IsEmpty) { wan.Conv3dTapNhwcF16(ToNhwcF16(t0), convNhwc, w0, bias, inC, outC, h, w, !bias.IsEmpty, false); acc = true; }
                    if (!t1.IsEmpty) { wan.Conv3dTapNhwcF16(ToNhwcF16(t1), convNhwc, w1, bias, inC, outC, h, w, !acc && !bias.IsEmpty, acc); acc = true; }
                    wan.Conv3dTapNhwcF16(ToNhwcF16(t2), convNhwc, w2, bias, inC, outC, h, w, !acc && !bias.IsEmpty, acc);
                    var dst = AllocF32(outC * spatial);
                    wan.NhwcF32ToNchwF32(convNhwc, dst, outC, spatial);
                    outs.Add(dst);
                }
                ctx.EndBatchAndWait();
            }
            catch
            {
                ctx.CancelBatch();
                FreeList(outs);
                throw;
            }
            finally
            {
                Free(ref convNhwc);
                foreach (var kv in h16Cache.Values) { var s = kv; Free(ref s); }
            }
            if (inputs.Count == 1) cache.Update(prefix, ct1, inputs[0]);
            else cache.Update(prefix, inputs[^2], inputs[^1]);
            return outs;
        }

        List<MetalBufferSlice> RunResBlock(List<MetalBufferSlice> inputs, int inC, int outC, int h, int w, string prefix, bool hasShortcut)
        {
            int sp = h * w;
            var g1 = GetMetalW($"{prefix}.residual.0.gamma");
            var n1 = new List<MetalBufferSlice>(inputs.Count);
            ctx.BeginBatch();
            try
            {
                foreach (var f in inputs) { var d = AllocF32(inC * sp); wan.VaeRmsNormSilu(f, d, g1, inC, sp, true); n1.Add(d); }
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); FreeList(n1); throw; }

            var c1 = RunConv3D(n1, inC, outC, h, w, $"{prefix}.residual.2");
            FreeList(n1);

            var g2 = GetMetalW($"{prefix}.residual.3.gamma");
            var n2 = new List<MetalBufferSlice>(c1.Count);
            ctx.BeginBatch();
            try
            {
                foreach (var f in c1) { var d = AllocF32(outC * sp); wan.VaeRmsNormSilu(f, d, g2, outC, sp, true); n2.Add(d); }
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); FreeList(n2); FreeList(c1); throw; }
            FreeList(c1);

            var c2 = RunConv3D(n2, outC, outC, h, w, $"{prefix}.residual.6");
            FreeList(n2);

            MetalBufferSlice scW = hasShortcut ? GetMetalW($"{prefix}.shortcut.weight") : default;
            MetalBufferSlice scB = hasShortcut ? TryGetMetalW($"{prefix}.shortcut.bias") : default;
            MetalBufferSlice tmp = hasShortcut ? AllocF32(outC * sp) : default;
            ctx.BeginBatch();
            try
            {
                for (int i = 0; i < c2.Count; i++)
                {
                    if (hasShortcut)
                    {
                        wan.Conv2d1x1(inputs[i], tmp, scW, scB, inC, outC, sp, !scB.IsEmpty);
                        wan.VecAdd(c2[i], tmp, outC * sp);
                    }
                    else
                    {
                        wan.VecAdd(c2[i], inputs[i], outC * sp);
                    }
                }
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); FreeList(c2); throw; }
            finally { if (hasShortcut) Free(ref tmp); }
            return c2;
        }

        List<MetalBufferSlice> RunDown2D(List<MetalBufferSlice> inputs, int c, ref int h, ref int w, string prefix)
        {
            var cw = GetMetalW($"{prefix}.resample.1.weight");
            var cb = TryGetMetalW($"{prefix}.resample.1.bias");
            int outH = h / 2, outW = w / 2;
            var outs = new List<MetalBufferSlice>(inputs.Count);
            ctx.BeginBatch();
            try
            {
                foreach (var f in inputs)
                {
                    var d = AllocF32(c * outH * outW);
                    wan.Conv2d3x3Stride2AsymPad(f, d, cw, cb, c, c, h, w, !cb.IsEmpty);
                    outs.Add(d);
                }
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); FreeList(outs); throw; }
            h = outH; w = outW;
            return outs;
        }

        List<MetalBufferSlice> RunDown3D(List<MetalBufferSlice> inputs, int c, ref int h, ref int w, string prefix, bool firstChunk)
        {
            var spFrames = RunDown2D(inputs, c, ref h, ref w, prefix);
            string timeKey = $"{prefix}.time_conv";
            if (firstChunk)
            {
                cache.Update(timeKey, default, spFrames[^1]);
                return spFrames;
            }
            var (_, prevLast) = cache.Get(timeKey);
            var (tw0, tw1, tw2) = GetMetalTimeConvF32($"{timeKey}.weight", c, c);
            var tb = TryGetMetalW($"{timeKey}.bias");
            int outCount = spFrames.Count / 2;
            int sp = h * w;
            int elems = c * sp;
            var outs = new List<MetalBufferSlice>(outCount);
            var accTmp = AllocF32(elems);
            ctx.BeginBatch();
            try
            {
                for (int o = 0; o < outCount; o++)
                {
                    int startIdx = o * 2;
                    MetalBufferSlice f0 = startIdx == 0 ? prevLast : spFrames[startIdx - 1];
                    MetalBufferSlice f1 = spFrames[startIdx];
                    MetalBufferSlice f2 = spFrames[startIdx + 1];
                    var dst = AllocF32(elems);
                    bool acc = false;
                    if (!f0.IsEmpty) { wan.Conv2d1x1(f0, dst, tw0, tb, c, c, sp, !tb.IsEmpty); acc = true; }
                    if (!acc) { wan.Conv2d1x1(f1, dst, tw1, tb, c, c, sp, !tb.IsEmpty); acc = true; }
                    else { wan.Conv2d1x1(f1, accTmp, tw1, default, c, c, sp, false); wan.VecAdd(dst, accTmp, elems); }
                    wan.Conv2d1x1(f2, accTmp, tw2, default, c, c, sp, false); wan.VecAdd(dst, accTmp, elems);
                    outs.Add(dst);
                }
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); FreeList(outs); FreeList(spFrames); throw; }
            finally { Free(ref accTmp); }
            cache.Update(timeKey, default, spFrames[^1]);
            FreeList(spFrames);
            return outs;
        }

        List<MetalBufferSlice> RunAttn(List<MetalBufferSlice> inputs, int c, int h, int w, string prefix)
        {
            int sp = h * w;
            var g = GetMetalW($"{prefix}.norm.gamma");
            var qkvW = GetMetalW($"{prefix}.to_qkv.weight");
            var qkvB = GetMetalW($"{prefix}.to_qkv.bias");
            var projW = GetMetalW($"{prefix}.proj.weight");
            var projB = GetMetalW($"{prefix}.proj.bias");
            var outs = new List<MetalBufferSlice>(inputs.Count);
            var nBuf = AllocF32(c * sp);
            var qkvBuf = AllocF32(3 * c * sp);
            var attnBuf = AllocF32(c * sp);
            ctx.BeginBatch();
            try
            {
                foreach (var f in inputs)
                {
                    wan.VaeRmsNormSilu(f, nBuf, g, c, sp, false);
                    wan.Conv2d1x1(nBuf, qkvBuf, qkvW, qkvB, c, 3 * c, sp, true);
                    nuint planeB = (nuint)((long)c * sp * sizeof(float));
                    wan.VaeSpatialAttentionFast(qkvBuf.SubSlice(0, planeB), qkvBuf.SubSlice(planeB, planeB), qkvBuf.SubSlice(2 * planeB, planeB), attnBuf, sp, c);
                    var dst = AllocF32(c * sp);
                    wan.Conv2d1x1(attnBuf, dst, projW, projB, c, c, sp, true);
                    wan.VecAdd(dst, f, c * sp);
                    outs.Add(dst);
                }
                ctx.EndBatchAndWait();
                return outs;
            }
            catch { ctx.CancelBatch(); FreeList(outs); throw; }
            finally { Free(ref nBuf); Free(ref qkvBuf); Free(ref attnBuf); }
        }

        try
        {
            // Each stage commits & waits its own short Metal command buffer (watchdog-safe, zero UMA races!)
            for (int chunkIdx = 0; chunkIdx < temporalLatentFrames; chunkIdx++)
            {
                bool firstChunk = chunkIdx == 0;
                int chunkCount = firstChunk ? 1 : TemporalScaleFactor;
                var inputs = new List<MetalBufferSlice>(chunkCount);
                for (int k = 0; k < chunkCount; k++)
                {
                    int srcIdx = firstChunk ? 0 : Math.Min(1 + (chunkIdx - 1) * TemporalScaleFactor + k, planarFrames.Count - 1);
                    var buf = AllocF32(planarLen);
                    planarFrames[srcIdx].AsSpan(0, planarLen).CopyTo(new Span<float>((void*)buf.ContentsPtr, planarLen));
                    inputs.Add(buf);
                }

                int curH = height, curW = width;
                var frames = RunConv3D(inputs, 3, 96, curH, curW, "encoder.conv1");
                FreeList(inputs);

                var next = RunResBlock(frames, 96, 96, curH, curW, "encoder.downsamples.0", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 96, 96, curH, curW, "encoder.downsamples.1", false); FreeList(frames); frames = next;
                next = RunDown2D(frames, 96, ref curH, ref curW, "encoder.downsamples.2"); FreeList(frames); frames = next;

                next = RunResBlock(frames, 96, 192, curH, curW, "encoder.downsamples.3", true); FreeList(frames); frames = next;
                next = RunResBlock(frames, 192, 192, curH, curW, "encoder.downsamples.4", false); FreeList(frames); frames = next;
                next = RunDown3D(frames, 192, ref curH, ref curW, "encoder.downsamples.5", firstChunk); FreeList(frames); frames = next;

                next = RunResBlock(frames, 192, 384, curH, curW, "encoder.downsamples.6", true); FreeList(frames); frames = next;
                next = RunResBlock(frames, 384, 384, curH, curW, "encoder.downsamples.7", false); FreeList(frames); frames = next;
                next = RunDown3D(frames, 384, ref curH, ref curW, "encoder.downsamples.8", firstChunk); FreeList(frames); frames = next;

                next = RunResBlock(frames, 384, 384, curH, curW, "encoder.downsamples.9", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 384, 384, curH, curW, "encoder.downsamples.10", false); FreeList(frames); frames = next;

                next = RunResBlock(frames, 384, 384, curH, curW, "encoder.middle.0", false); FreeList(frames); frames = next;
                next = RunAttn(frames, 384, curH, curW, "encoder.middle.1"); FreeList(frames); frames = next;
                next = RunResBlock(frames, 384, 384, curH, curW, "encoder.middle.2", false); FreeList(frames); frames = next;

                var headG = GetMetalW("encoder.head.0.gamma");
                int sp = curH * curW;
                var normed = new List<MetalBufferSlice>(frames.Count);
                ctx.BeginBatch();
                try
                {
                    foreach (var f in frames) { var d = AllocF32(384 * sp); wan.VaeRmsNormSilu(f, d, headG, 384, sp, true); normed.Add(d); }
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); FreeList(normed); FreeList(frames); throw; }
                FreeList(frames);

                var hOut = RunConv3D(normed, 384, 32, curH, curW, "encoder.head.2");
                FreeList(normed);

                var c1W = GetMetalW("conv1.weight");
                var c1B = GetMetalW("conv1.bias");
                var moments = AllocF32(32 * outSpatial);
                ctx.BeginBatch();
                try { wan.Conv2d1x1(hOut[0], moments, c1W, c1B, 32, 32, outSpatial, true); ctx.EndBatchAndWait(); }
                catch { ctx.CancelBatch(); Free(ref moments); FreeList(hOut); throw; }
                FreeList(hOut);

                var mSpan = new Span<float>((void*)moments.ContentsPtr, 32 * outSpatial);
                int dstBase = chunkIdx * latentFrameFloats;
                for (int c = 0; c < LatentChannels; c++)
                {
                    float mean = Wan3DVaeDecoder.LatentsMean[c];
                    float invStd = 1.0f / Wan3DVaeDecoder.LatentsStd[c];
                    int chOff = c * outSpatial;
                    for (int s = 0; s < outSpatial; s++)
                        output[dstBase + chOff + s] = (mSpan[chOff + s] - mean) * invStd;
                }
                Free(ref moments);
            }
            return output;
        }
        finally { cache.Clear(); }
    }
}
