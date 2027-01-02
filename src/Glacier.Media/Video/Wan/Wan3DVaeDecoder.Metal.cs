namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gpu;

public unsafe sealed partial class Wan3DVaeDecoder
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
                $"[Wan3DVaeDecoder] Initialized Apple Metal UMA on {ctx.DeviceName} ({ctx.ArchString}; {ctx.GetMemoryTelemetrySummary()}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Wan3DVaeDecoder] Metal init skipped [{ex.GetType().Name}]: {ex.Message}; falling back to CPU SIMD.", ex);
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

        public void MarkTimeConvRep(string prefix)
        {
            if (_slots.TryGetValue(prefix, out var old))
            {
                if (!old.T0.IsEmpty) _ctx.FreeDevice(old.T0.ContentsPtr);
                if (!old.T1.IsEmpty) _ctx.FreeDevice(old.T1.ContentsPtr);
            }
            _slots[prefix] = (default, default);
        }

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

    private List<byte[]> DecodeVideoMetal(
        ReadOnlySpan<float> spatioTemporalLatents,
        int temporalLatentFrames,
        int targetFrames,
        int latentH,
        int latentW)
    {
        var (freeBytes, _) = _metalCtx!.GetMemoryInfo();
        int maxTile = freeBytes < (3UL << 30) ? 32 : 64;
        if (latentH > maxTile || latentW > maxTile)
        {
            return DecodeVideoMetalTiled(spatioTemporalLatents, temporalLatentFrames, targetFrames, latentH, latentW, maxTile, Math.Min(8, maxTile / 4));
        }

        float[] z = DenormalizeLatents(spatioTemporalLatents, temporalLatentFrames, latentH, latentW);
        var planar = DecodeMetalCore(z, temporalLatentFrames, latentH, latentW);
        int outH = latentH * 8, outW = latentW * 8;
        int outCount = Math.Min(targetFrames > 0 ? targetFrames : planar.Count, planar.Count);
        var result = new List<byte[]>(outCount);
        for (int i = 0; i < outCount; i++)
        {
            var rgb = new byte[outH * outW * 3];
            var p = planar[i];
            int hw = outH * outW;
            for (int s = 0; s < hw; s++)
            {
                rgb[s * 3 + 0] = (byte)(Math.Clamp((p[s] + 1f) * 127.5f, 0f, 255f) + 0.5f);
                rgb[s * 3 + 1] = (byte)(Math.Clamp((p[hw + s] + 1f) * 127.5f, 0f, 255f) + 0.5f);
                rgb[s * 3 + 2] = (byte)(Math.Clamp((p[2 * hw + s] + 1f) * 127.5f, 0f, 255f) + 0.5f);
            }
            result.Add(rgb);
        }
        return result;
    }

    private List<byte[]> DecodeVideoMetalTiled(
        ReadOnlySpan<float> spatioTemporalLatents,
        int temporalLatentFrames,
        int targetFrames,
        int latentH,
        int latentW,
        int maxTileLatent,
        int minOverlapLatent)
    {
        int outH = latentH * 8, outW = latentW * 8;
        int expectedFrames = 1 + Math.Max(0, temporalLatentFrames - 1) * 4;
        int outCount = targetFrames > 0 ? Math.Min(targetFrames, expectedFrames) : expectedFrames;
        var accum = new float[outCount][];
        var weights = new float[outH * outW];
        for (int i = 0; i < outCount; i++) accum[i] = new float[3 * outH * outW];

        int stride = Math.Max(1, maxTileLatent - minOverlapLatent);
        for (int y0 = 0; y0 < latentH; y0 += stride)
        {
            int th = Math.Min(maxTileLatent, latentH - y0);
            if (y0 + th > latentH) y0 = latentH - th;
            for (int x0 = 0; x0 < latentW; x0 += stride)
            {
                int tw = Math.Min(maxTileLatent, latentW - x0);
                if (x0 + tw > latentW) x0 = latentW - tw;

                var tileLat = new float[temporalLatentFrames * 16 * th * tw];
                for (int f = 0; f < temporalLatentFrames; f++)
                {
                    for (int c = 0; c < 16; c++)
                    {
                        for (int dy = 0; dy < th; dy++)
                        {
                            int srcOff = ((f * 16 + c) * latentH + (y0 + dy)) * latentW + x0;
                            int dstOff = ((f * 16 + c) * th + dy) * tw;
                            spatioTemporalLatents.Slice(srcOff, tw).CopyTo(tileLat.AsSpan(dstOff, tw));
                        }
                    }
                }

                float[] z = DenormalizeLatents(tileLat, temporalLatentFrames, th, tw);
                var tilePlanar = DecodeMetalCore(z, temporalLatentFrames, th, tw);
                int py0 = y0 * 8, px0 = x0 * 8, ph = th * 8, pw = tw * 8;
                int ov = Math.Max(8, minOverlapLatent * 8);
                for (int dy = 0; dy < ph; dy++)
                {
                    float wy = 1f;
                    if (y0 > 0 && dy < ov) wy = MathF.Min(wy, 0.5f - 0.5f * MathF.Cos(MathF.PI * (dy + 0.5f) / ov));
                    if (y0 + th < latentH && dy >= ph - ov) wy = MathF.Min(wy, 0.5f - 0.5f * MathF.Cos(MathF.PI * (ph - dy - 0.5f) / ov));
                    for (int dx = 0; dx < pw; dx++)
                    {
                        float wx = 1f;
                        if (x0 > 0 && dx < ov) wx = MathF.Min(wx, 0.5f - 0.5f * MathF.Cos(MathF.PI * (dx + 0.5f) / ov));
                        if (x0 + tw < latentW && dx >= pw - ov) wx = MathF.Min(wx, 0.5f - 0.5f * MathF.Cos(MathF.PI * (pw - dx - 0.5f) / ov));
                        float w = wx * wy;
                        int gIdx = (py0 + dy) * outW + (px0 + dx);
                        weights[gIdx] += w;
                        int lIdx = dy * pw + dx;
                        for (int f = 0; f < outCount; f++)
                        {
                            accum[f][gIdx] += tilePlanar[f][lIdx] * w;
                            accum[f][outH * outW + gIdx] += tilePlanar[f][ph * pw + lIdx] * w;
                            accum[f][2 * outH * outW + gIdx] += tilePlanar[f][2 * ph * pw + lIdx] * w;
                        }
                    }
                }
                if (x0 + tw >= latentW) break;
            }
            if (y0 + th >= latentH) break;
        }

        int hw = outH * outW;
        var result = new List<byte[]>(outCount);
        for (int f = 0; f < outCount; f++)
        {
            var rgb = new byte[hw * 3];
            for (int s = 0; s < hw; s++)
            {
                float inv = weights[s] > 1e-6f ? 1f / weights[s] : 1f;
                rgb[s * 3 + 0] = (byte)(Math.Clamp((accum[f][s] * inv + 1f) * 127.5f, 0f, 255f) + 0.5f);
                rgb[s * 3 + 1] = (byte)(Math.Clamp((accum[f][hw + s] * inv + 1f) * 127.5f, 0f, 255f) + 0.5f);
                rgb[s * 3 + 2] = (byte)(Math.Clamp((accum[f][2 * hw + s] * inv + 1f) * 127.5f, 0f, 255f) + 0.5f);
            }
            result.Add(rgb);
        }
        return result;
    }

    private List<float[]> DecodeMetalCore(float[] z, int temporalLatentFrames, int latentH, int latentW)
    {
        MetalContext ctx = _metalCtx!;
        WanMetalKernels wan = _metalWan!;
        var cache = new MetalCausalCache(ctx);
        var framesOut = new List<float[]>();
        int spatialLat = latentH * latentW;
        int frameLatElems = 16 * spatialLat;
        var conv2W = GetMetalW("conv2.weight");
        var conv2B = GetMetalW("conv2.bias");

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

        List<MetalBufferSlice> RunResample3D(List<MetalBufferSlice> inputs, int inC, int outC, ref int h, ref int w, string prefix, bool firstChunk)
        {
            List<MetalBufferSlice> tempFrames;
            if (!firstChunk)
            {
                var (ct0, ct1) = cache.Get(prefix);
                var (tw0, tw1, tw2) = GetMetalTimeConvF32($"{prefix}.time_conv.weight", inC * 2, inC);
                var tb = TryGetMetalW($"{prefix}.time_conv.bias");
                var expanded = new List<MetalBufferSlice>(inputs.Count * 2);
                int sp0 = h * w;
                int outElems = inC * 2 * sp0;
                var full = AllocF32(outElems);
                var accTmp = AllocF32(outElems);
                try
                {
                    for (int k = 0; k < inputs.Count; k++)
                    {
                        MetalBufferSlice t0 = k == 0 ? ct0 : (k == 1 ? ct1 : inputs[k - 2]);
                        MetalBufferSlice t1 = k == 0 ? ct1 : inputs[k - 1];
                        MetalBufferSlice t2 = inputs[k];
                        ctx.BeginBatch();
                        try
                        {
                            bool acc = false;
                            if (!t0.IsEmpty) { wan.Conv2d1x1(t0, full, tw0, tb, inC, inC * 2, sp0, !tb.IsEmpty); acc = true; }
                            if (!t1.IsEmpty)
                            {
                                if (!acc) { wan.Conv2d1x1(t1, full, tw1, tb, inC, inC * 2, sp0, !tb.IsEmpty); acc = true; }
                                else { wan.Conv2d1x1(t1, accTmp, tw1, default, inC, inC * 2, sp0, false); wan.VecAdd(full, accTmp, outElems); }
                            }
                            if (!acc) { wan.Conv2d1x1(t2, full, tw2, tb, inC, inC * 2, sp0, !tb.IsEmpty); }
                            else { wan.Conv2d1x1(t2, accTmp, tw2, default, inC, inC * 2, sp0, false); wan.VecAdd(full, accTmp, outElems); }
                            ctx.EndBatchAndWait();
                        }
                        catch { ctx.CancelBatch(); throw; }

                        var fA = AllocF32(inC * sp0);
                        var fB = AllocF32(inC * sp0);
                        Buffer.MemoryCopy((void*)full.ContentsPtr, (void*)fA.ContentsPtr, (long)inC * sp0 * 4, (long)inC * sp0 * 4);
                        Buffer.MemoryCopy((void*)((float*)full.ContentsPtr + inC * sp0), (void*)fB.ContentsPtr, (long)inC * sp0 * 4, (long)inC * sp0 * 4);
                        expanded.Add(fA); expanded.Add(fB);
                    }
                }
                catch { FreeList(expanded); throw; }
                finally { Free(ref accTmp); Free(ref full); }

                if (inputs.Count == 1) cache.Update(prefix, ct1, inputs[0]);
                else cache.Update(prefix, inputs[^2], inputs[^1]);
                tempFrames = expanded;
            }
            else
            {
                cache.MarkTimeConvRep(prefix);
                tempFrames = new List<MetalBufferSlice>(inputs.Count);
                foreach (var f in inputs) { var c = AllocF32((int)(f.ByteLength / 4)); Buffer.MemoryCopy((void*)f.ContentsPtr, (void*)c.ContentsPtr, f.ByteLength, f.ByteLength); tempFrames.Add(c); }
            }

            var cw = GetMetalW($"{prefix}.resample.1.weight");
            var cb = TryGetMetalW($"{prefix}.resample.1.bias");
            int newH = h * 2, newW = w * 2;
            var outs = new List<MetalBufferSlice>(tempFrames.Count);
            var up = AllocF32(inC * newH * newW);
            ctx.BeginBatch();
            try
            {
                foreach (var f in tempFrames)
                {
                    var dst = AllocF32(outC * newH * newW);
                    wan.Upsample2xNearest(f, up, inC, h, w);
                    wan.Conv2d3x3(up, dst, cw, cb, inC, outC, newH, newW, !cb.IsEmpty);
                    outs.Add(dst);
                }
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); FreeList(outs); throw; }
            finally { Free(ref up); FreeList(tempFrames); }
            h = newH; w = newW;
            return outs;
        }

        try
        {
            // Each stage commits & waits its own short Metal command buffer (watchdog-safe, zero UMA races!)
            for (int f = 0; f < temporalLatentFrames; f++)
            {
                var latIn = AllocF32(frameLatElems);
                z.AsSpan(f * frameLatElems, frameLatElems).CopyTo(new Span<float>((void*)latIn.ContentsPtr, frameLatElems));
                var postQ = AllocF32(frameLatElems);
                ctx.BeginBatch();
                try { wan.Conv2d1x1(latIn, postQ, conv2W, conv2B, 16, 16, spatialLat, true); ctx.EndBatchAndWait(); }
                catch { ctx.CancelBatch(); Free(ref postQ); throw; }
                finally { Free(ref latIn); }

                int curH = latentH, curW = latentW, curC = 384;
                var frames = RunConv3D([postQ], 16, 384, curH, curW, "decoder.conv1");
                Free(ref postQ);

                var next = RunResBlock(frames, 384, 384, curH, curW, "decoder.middle.0", false); FreeList(frames); frames = next;
                next = RunAttn(frames, 384, curH, curW, "decoder.middle.1"); FreeList(frames); frames = next;
                next = RunResBlock(frames, 384, 384, curH, curW, "decoder.middle.2", false); FreeList(frames); frames = next;

                next = RunResBlock(frames, 384, 384, curH, curW, "decoder.upsamples.0", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 384, 384, curH, curW, "decoder.upsamples.1", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 384, 384, curH, curW, "decoder.upsamples.2", false); FreeList(frames); frames = next;
                next = RunResample3D(frames, 384, 192, ref curH, ref curW, "decoder.upsamples.3", f == 0); FreeList(frames); frames = next; curC = 192;

                next = RunResBlock(frames, 192, 384, curH, curW, "decoder.upsamples.4", true); FreeList(frames); frames = next; curC = 384;
                next = RunResBlock(frames, 384, 384, curH, curW, "decoder.upsamples.5", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 384, 384, curH, curW, "decoder.upsamples.6", false); FreeList(frames); frames = next;
                next = RunResample3D(frames, 384, 192, ref curH, ref curW, "decoder.upsamples.7", f == 0); FreeList(frames); frames = next; curC = 192;

                next = RunResBlock(frames, 192, 192, curH, curW, "decoder.upsamples.8", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 192, 192, curH, curW, "decoder.upsamples.9", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 192, 192, curH, curW, "decoder.upsamples.10", false); FreeList(frames); frames = next;

                // Upsampler 11: spatial 2x nearest + conv2d 192 -> 96
                var u11W = GetMetalW("decoder.upsamples.11.resample.1.weight");
                var u11B = TryGetMetalW("decoder.upsamples.11.resample.1.bias");
                int nH = curH * 2, nW = curW * 2;
                var up11 = AllocF32(192 * nH * nW);
                next = new List<MetalBufferSlice>(frames.Count);
                ctx.BeginBatch();
                try
                {
                    foreach (var fr in frames)
                    {
                        var dst = AllocF32(96 * nH * nW);
                        wan.Upsample2xNearest(fr, up11, 192, curH, curW);
                        wan.Conv2d3x3(up11, dst, u11W, u11B, 192, 96, nH, nW, !u11B.IsEmpty);
                        next.Add(dst);
                    }
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); FreeList(next); FreeList(frames); throw; }
                finally { Free(ref up11); }
                FreeList(frames); frames = next; curH = nH; curW = nW; curC = 96;

                next = RunResBlock(frames, 96, 96, curH, curW, "decoder.upsamples.12", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 96, 96, curH, curW, "decoder.upsamples.13", false); FreeList(frames); frames = next;
                next = RunResBlock(frames, 96, 96, curH, curW, "decoder.upsamples.14", false); FreeList(frames); frames = next;

                var hg = GetMetalW("decoder.head.0.gamma");
                int sp = curH * curW;
                var normed = new List<MetalBufferSlice>(frames.Count);
                ctx.BeginBatch();
                try
                {
                    foreach (var fr in frames) { var d = AllocF32(curC * sp); wan.VaeRmsNormSilu(fr, d, hg, curC, sp, true); normed.Add(d); }
                    ctx.EndBatchAndWait();
                }
                catch { ctx.CancelBatch(); FreeList(normed); FreeList(frames); throw; }
                FreeList(frames);

                var rgbs = RunConv3D(normed, 96, 3, curH, curW, "decoder.head.2");
                FreeList(normed);

                foreach (var rf in rgbs)
                {
                    var arr = new float[3 * sp];
                    new Span<float>((void*)rf.ContentsPtr, arr.Length).CopyTo(arr);
                    framesOut.Add(arr);
                }
                FreeList(rgbs);
            }
            return framesOut;
        }
        finally { cache.Clear(); }
    }
}
