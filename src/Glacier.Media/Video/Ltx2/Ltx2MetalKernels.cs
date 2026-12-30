namespace Glacier.Media.Video.Ltx2;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Gpu;

/// <summary>
/// Runtime-compiled Apple Silicon Metal 3/4 MSL kernel suite for native .NET 10 LTX-2
/// (AdaLN, GELU, gated residual, vec_add, head-banded split RoPE, tiled FlashAttention &lt;= 16 KiB TG mem,
/// and GPU Video VAE im2col / scatter / per-channel RMSNorm+SiLU).
/// Zero Apple dylibs are touched on Windows or Linux.
/// </summary>
internal sealed unsafe class Ltx2MetalKernels : IDisposable
{
    private const string MslSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        struct ElemParams { uint count; };
        struct AdaLnParams { uint num_tokens; uint dim; };
        struct ResGatedParams { uint total; uint dim; };
        struct RopeParams { uint num_tokens; uint n_heads; uint head_dim; };
        struct AttnParams { uint n_heads; uint head_dim; uint q_len; uint kv_len; float scale; };
        struct Im2ColParams { uint in_c; uint t; uint h; uint w; uint t0; uint tc; uint causal; uint reflect_pad; };
        struct ScatterParams { uint out_c; uint total_n; uint out_off_t; uint n; };
        struct NormSiluParams { uint c; uint n; float eps; uint apply_silu; };

        kernel void vec_add_f32(
            device float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            constant ElemParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) a[gid] += b[gid];
        }

        kernel void flux_gelu_f32(
            device float* x [[buffer(0)]],
            constant ElemParams& p [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) {
                float v = x[gid];
                // Exact tanh approximation (Metal lacks erff() in all MSL versions)
                float t = tanh(0.7978845608f * (v + 0.044715f * v * v * v));
                x[gid] = 0.5f * v * (1.0f + t);
            }
        }

        kernel void flux_residual_gated_f32(
            device float* residual [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device const float* gate [[buffer(2)]],
            constant ResGatedParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.total) {
                residual[gid] += x[gid] * gate[gid % p.dim];
            }
        }

        kernel void flux_adaln_f32(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const float* shift [[buffer(2)]],
            device const float* scale [[buffer(3)]],
            constant AdaLnParams& p [[buffer(4)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint base = tok * p.dim;
            float sum = 0.0f;
            float sum_sq = 0.0f;
            for (uint i = tid; i < p.dim; i += tcount) {
                float v = src[base + i];
                sum += v;
                sum_sq += v * v;
            }
            sum = simd_sum(sum);
            sum_sq = simd_sum(sum_sq);
            threadgroup float s_sum[4];
            threadgroup float s_sq[4];
            uint sg = tid >> 5;
            uint lane = tid & 31;
            if (lane == 0) {
                s_sum[sg] = sum;
                s_sq[sg] = sum_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
            float tot_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
            float mean = tot / float(p.dim);
            float var = max(0.0f, (tot_sq / float(p.dim)) - mean * mean);
            float inv = rsqrt(var + 1e-6f);
            for (uint i = tid; i < p.dim; i += tcount) {
                dst[base + i] = ((src[base + i] - mean) * inv) * (1.0f + scale[i]) + shift[i];
            }
        }

        kernel void rope_split_headband_f32(
            device float* qk [[buffer(0)]],
            device const float* rcos [[buffer(1)]],
            device const float* rsin [[buffer(2)]],
            constant RopeParams& p [[buffer(3)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint2 tid2 [[thread_position_in_threadgroup]],
            uint2 tcount2 [[threads_per_threadgroup]])
        {
            uint tok = tg.x;
            uint h = tg.y;
            uint tid = tid2.x;
            uint tcount = tcount2.x;
            if (tok >= p.num_tokens || h >= p.n_heads) return;
            uint half_d = p.head_dim >> 1;
            uint base = (tok * p.n_heads + h) * p.head_dim;
            uint cb = (tok * p.n_heads + h) * half_d;
            for (uint i = tid; i < half_d; i += tcount) {
                float x0 = qk[base + i];
                float x1 = qk[base + half_d + i];
                float c = rcos[cb + i];
                float s = rsin[cb + i];
                qk[base + i] = x0 * c - x1 * s;
                qk[base + half_d + i] = x1 * c + x0 * s;
            }
        }

        // Tiled FlashAttention for both self (q_len == kv_len) and cross attention.
        // Bc=8, head_dim<=128 => K_tile (4 KiB) + V_tile (4 KiB) = 8 KiB TG mem (well under 32 KiB M-series cap!).
        kernel void attention_flash_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint2 tid2 [[thread_position_in_threadgroup]])
        {
            constexpr uint BR = 32;
            constexpr uint BC = 8;
            constexpr uint MAX_D = 128;

            uint h = tg.x;
            uint q_base = tg.y * BR;
            uint tid = tid2.x;
            if (h >= p.n_heads || q_base >= p.q_len) return;

            uint row_in_tile = tid >> 2;  // 0..31
            uint sub_lane = tid & 3;      // 0..3
            uint qi = q_base + row_in_tile;
            bool valid_q = qi < p.q_len;
            uint hd = min(p.head_dim, MAX_D);
            uint stride_row = p.n_heads * p.head_dim;

            threadgroup float sK[BC * MAX_D]; // 4 KiB
            threadgroup float sV[BC * MAX_D]; // 4 KiB

            float q_reg[32];
            float acc[32];
            for (uint i = 0; i < 32; i++) {
                uint d = sub_lane + (i << 2);
                q_reg[i] = (valid_q && d < hd) ? Q[qi * stride_row + h * p.head_dim + d] : 0.0f;
                acc[i] = 0.0f;
            }
            float m_i = -INFINITY;
            float l_i = 0.0f;

            for (uint k0 = 0; k0 < p.kv_len; k0 += BC) {
                uint k_cnt = min(BC, p.kv_len - k0);
                uint total_elems = k_cnt * hd;
                for (uint idx = tid; idx < total_elems; idx += 128) {
                    uint kr = idx / hd;
                    uint kd = idx - kr * hd;
                    uint g_off = (k0 + kr) * stride_row + h * p.head_dim + kd;
                    sK[kr * MAX_D + kd] = K[g_off];
                    sV[kr * MAX_D + kd] = V[g_off];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (valid_q) {
                    for (uint kr = 0; kr < k_cnt; kr++) {
                        float dot = 0.0f;
                        for (uint i = 0; i < 32; i++) {
                            uint d = sub_lane + (i << 2);
                            if (d < hd) dot += q_reg[i] * sK[kr * MAX_D + d];
                        }
                        dot += simd_shuffle_xor(dot, 2);
                        dot += simd_shuffle_xor(dot, 1);
                        float score = dot * p.scale;

                        float m_new = max(m_i, score);
                        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
                        float w_j = exp(score - m_new);
                        l_i = l_i * alpha + w_j;
                        m_i = m_new;
                        for (uint i = 0; i < 32; i++) {
                            uint d = sub_lane + (i << 2);
                            if (d < hd) acc[i] = acc[i] * alpha + w_j * sV[kr * MAX_D + d];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (valid_q) {
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                for (uint i = 0; i < 32; i++) {
                    uint d = sub_lane + (i << 2);
                    if (d < hd) O[qi * stride_row + h * p.head_dim + d] = acc[i] * inv_l;
                }
            }
        }

        static inline int reflect_idx(int idx, int size) {
            if (size <= 1) return 0;
            if (idx < 0) return min(size - 1, -idx);
            if (idx >= size) return max(0, 2 * (size - 1) - idx);
            return idx;
        }

        kernel void conv3d_im2col_f32(
            device const float* x [[buffer(0)]],
            device float* col [[buffer(1)]],
            constant Im2ColParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            ulong hw = ulong(p.h) * p.w;
            ulong total_n = ulong(p.t) * hw;
            ulong k_cols = ulong(p.in_c) * 27;
            ulong total = ulong(p.tc) * hw * k_cols;
            if (ulong(gid) >= total) return;

            ulong pos = ulong(gid) / k_cols;
            ulong k = ulong(gid) - pos * k_cols;
            uint lt = uint(pos / hw);
            ulong rem = pos - ulong(lt) * hw;
            int yi = int(rem / p.w);
            int xi = int(rem - ulong(yi) * p.w);

            uint ic = uint(k / 27);
            uint tap = uint(k - ulong(ic) * 27);
            int kt = int(tap / 9) - 1;
            int rem_tap = int(tap % 9);
            int ky = (rem_tap / 3) - 1;
            int kx = (rem_tap % 3) - 1;

            int ti = int(p.t0 + lt);
            int it = (p.causal != 0) ? max(0, ti + kt - 1) : clamp(ti + kt, 0, int(p.t) - 1);
            int iy = yi + ky;
            int ix = xi + kx;
            if (p.reflect_pad != 0) {
                iy = reflect_idx(iy, int(p.h));
                ix = reflect_idx(ix, int(p.w));
                col[gid] = x[ulong(ic) * total_n + ulong(it) * hw + ulong(iy) * p.w + uint(ix)];
            } else if (iy < 0 || iy >= int(p.h) || ix < 0 || ix >= int(p.w)) {
                col[gid] = 0.0f;
            } else {
                col[gid] = x[ulong(ic) * total_n + ulong(it) * hw + ulong(iy) * p.w + uint(ix)];
            }
        }

        kernel void conv3d_scatter_ch_first_f32(
            device const float* y_nt [[buffer(0)]],
            device float* y_ch [[buffer(1)]],
            constant ScatterParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            ulong total = ulong(p.n) * p.out_c;
            if (ulong(gid) >= total) return;
            ulong pos = ulong(gid) / p.out_c;
            uint oc = uint(ulong(gid) - pos * p.out_c);
            y_ch[ulong(oc) * p.total_n + p.out_off_t + pos] = y_nt[gid];
        }

        kernel void per_channel_rmsnorm_silu_f32(
            device float* x [[buffer(0)]],
            constant NormSiluParams& p [[buffer(1)]],
            uint pos [[thread_position_in_grid]])
        {
            if (pos >= p.n) return;
            float sum_sq = 0.0f;
            for (uint ch = 0; ch < p.c; ch++) {
                float v = x[ulong(ch) * p.n + pos];
                sum_sq += v * v;
            }
            float inv = rsqrt((sum_sq / float(p.c)) + p.eps);
            if (p.apply_silu != 0) {
                for (uint ch = 0; ch < p.c; ch++) {
                    ulong off = ulong(ch) * p.n + pos;
                    float v = x[off] * inv;
                    x[off] = v / (1.0f + exp(-v));
                }
            } else {
                for (uint ch = 0; ch < p.c; ch++) {
                    x[ulong(ch) * p.n + pos] *= inv;
                }
            }
        }
        """;

    [StructLayout(LayoutKind.Sequential)] private readonly struct ElemParams(uint count) { public readonly uint Count = count; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct AdaLnParams(uint numTokens, uint dim) { public readonly uint NumTokens = numTokens; public readonly uint Dim = dim; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct ResGatedParams(uint total, uint dim) { public readonly uint Total = total; public readonly uint Dim = dim; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct RopeParams(uint numTokens, uint nHeads, uint headDim) { public readonly uint NumTokens = numTokens; public readonly uint NHeads = nHeads; public readonly uint HeadDim = headDim; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct AttnParams(uint nHeads, uint headDim, uint qLen, uint kvLen, float scale) { public readonly uint NHeads = nHeads; public readonly uint HeadDim = headDim; public readonly uint QLen = qLen; public readonly uint KvLen = kvLen; public readonly float Scale = scale; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Im2ColParams(uint inC, uint t, uint h, uint w, uint t0, uint tc, uint causal, uint reflectPad) { public readonly uint InC = inC; public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; public readonly uint T0 = t0; public readonly uint Tc = tc; public readonly uint Causal = causal; public readonly uint ReflectPad = reflectPad; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct ScatterParams(uint outC, uint totalN, uint outOffT, uint n) { public readonly uint OutC = outC; public readonly uint TotalN = totalN; public readonly uint OutOffT = outOffT; public readonly uint N = n; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct NormSiluParams(uint c, uint n, float eps, uint applySilu) { public readonly uint C = c; public readonly uint N = n; public readonly float Eps = eps; public readonly uint ApplySilu = applySilu; }

    private readonly MetalContext _ctx;
    private readonly IntPtr _library;
    private readonly IntPtr _psoVecAdd;
    private readonly IntPtr _psoGelu;
    private readonly IntPtr _psoResGated;
    private readonly IntPtr _psoAdaLn;
    private readonly IntPtr _psoRope;
    private readonly IntPtr _psoAttnFlash;
    private readonly IntPtr _psoIm2Col;
    private readonly IntPtr _psoScatter;
    private readonly IntPtr _psoNormSilu;
    private bool _disposed;

    public Ltx2MetalKernels(MetalContext ctx)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        _ctx = ctx;
        _library = ctx.CompileLibrary(MslSource);
        _psoVecAdd = ctx.CreatePipeline(_library, "vec_add_f32", out _, out _);
        _psoGelu = ctx.CreatePipeline(_library, "flux_gelu_f32", out _, out _);
        _psoResGated = ctx.CreatePipeline(_library, "flux_residual_gated_f32", out _, out _);
        _psoAdaLn = ctx.CreatePipeline(_library, "flux_adaln_f32", out _, out _);
        _psoRope = ctx.CreatePipeline(_library, "rope_split_headband_f32", out _, out _);
        _psoAttnFlash = ctx.CreatePipeline(_library, "attention_flash_f32", out _, out _);
        _psoIm2Col = ctx.CreatePipeline(_library, "conv3d_im2col_f32", out _, out _);
        _psoScatter = ctx.CreatePipeline(_library, "conv3d_scatter_ch_first_f32", out _, out _);
        _psoNormSilu = ctx.CreatePipeline(_library, "per_channel_rmsnorm_silu_f32", out _, out _);
    }

    public void VecAdd(MetalBufferSlice a, MetalBufferSlice b, int count)
    {
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> binds = [a.Bind(0), b.Bind(1)];
        _ctx.DispatchCompute(_psoVecAdd, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
    }

    public void Gelu(MetalBufferSlice x, int count)
    {
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> binds = [x.Bind(0)];
        _ctx.DispatchCompute(_psoGelu, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 1);
    }

    public void ResidualGated(MetalBufferSlice residual, MetalBufferSlice x, MetalBufferSlice gate, int total, int dim)
    {
        var p = new ResGatedParams((uint)total, (uint)dim);
        Span<(IntPtr, nuint, nuint)> binds = [residual.Bind(0), x.Bind(1), gate.Bind(2)];
        _ctx.DispatchCompute(_psoResGated, MetalSize.Create1D((uint)((total + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 3);
    }

    public void AdaLn(MetalBufferSlice src, MetalBufferSlice dst, MetalBufferSlice shift, MetalBufferSlice scale, int tokens, int dim)
    {
        var p = new AdaLnParams((uint)tokens, (uint)dim);
        Span<(IntPtr, nuint, nuint)> binds = [src.Bind(0), dst.Bind(1), shift.Bind(2), scale.Bind(3)];
        _ctx.DispatchCompute(_psoAdaLn, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), binds, AsBytes(ref p), 4);
    }

    public void RopeSplitHeadBand(MetalBufferSlice qk, MetalBufferSlice cos, MetalBufferSlice sin, int tokens, int heads, int headDim)
    {
        var p = new RopeParams((uint)tokens, (uint)heads, (uint)headDim);
        Span<(IntPtr, nuint, nuint)> binds = [qk.Bind(0), cos.Bind(1), sin.Bind(2)];
        uint tpg = (uint)Math.Clamp(headDim / 2, 1, 128);
        _ctx.DispatchCompute(_psoRope, MetalSize.Create2D((uint)tokens, (uint)heads), MetalSize.Create1D(tpg), binds, AsBytes(ref p), 3);
    }

    public void AttentionFlash(MetalBufferSlice q, MetalBufferSlice k, MetalBufferSlice v, MetalBufferSlice o, int nHeads, int headDim, int qLen, int kvLen, float scale)
    {
        var p = new AttnParams((uint)nHeads, (uint)headDim, (uint)qLen, (uint)kvLen, scale);
        Span<(IntPtr, nuint, nuint)> binds = [q.Bind(0), k.Bind(1), v.Bind(2), o.Bind(3)];
        _ctx.DispatchCompute(_psoAttnFlash, MetalSize.Create2D((uint)nHeads, (uint)((qLen + 31) / 32)), MetalSize.Create1D(128), binds, AsBytes(ref p), 4);
    }

    public void Conv3dIm2Col(MetalBufferSlice x, MetalBufferSlice col, int inC, int t, int h, int w, int t0, int tc, bool causal, bool reflectPad)
    {
        var p = new Im2ColParams((uint)inC, (uint)t, (uint)h, (uint)w, (uint)t0, (uint)tc, causal ? 1u : 0u, reflectPad ? 1u : 0u);
        long total = (long)tc * h * w * inC * 27;
        Span<(IntPtr, nuint, nuint)> binds = [x.Bind(0), col.Bind(1)];
        _ctx.DispatchCompute(_psoIm2Col, MetalSize.Create1D((uint)((total + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
    }

    public void Conv3dScatter(MetalBufferSlice yNT, MetalBufferSlice yCh, int outC, int totalN, int outOffT, int n)
    {
        var p = new ScatterParams((uint)outC, (uint)totalN, (uint)outOffT, (uint)n);
        long total = (long)n * outC;
        Span<(IntPtr, nuint, nuint)> binds = [yNT.Bind(0), yCh.Bind(1)];
        _ctx.DispatchCompute(_psoScatter, MetalSize.Create1D((uint)((total + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
    }

    public void PerChannelRmsNormSilu(MetalBufferSlice x, int c, int n, float eps, bool applySilu)
    {
        var p = new NormSiluParams((uint)c, (uint)n, eps, applySilu ? 1u : 0u);
        Span<(IntPtr, nuint, nuint)> binds = [x.Bind(0)];
        _ctx.DispatchCompute(_psoNormSilu, MetalSize.Create1D((uint)((n + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ReadOnlySpan<byte> AsBytes<T>(ref T value) where T : unmanaged =>
        MemoryMarshal.AsBytes(MemoryMarshal.CreateSpan(ref value, 1));

    public void Dispose()
    {
        if (_disposed || !OperatingSystem.IsMacOS()) return;
        _disposed = true;
        MetalDriver.ReleaseObject(_psoVecAdd);
        MetalDriver.ReleaseObject(_psoGelu);
        MetalDriver.ReleaseObject(_psoResGated);
        MetalDriver.ReleaseObject(_psoAdaLn);
        MetalDriver.ReleaseObject(_psoRope);
        MetalDriver.ReleaseObject(_psoAttnFlash);
        MetalDriver.ReleaseObject(_psoIm2Col);
        MetalDriver.ReleaseObject(_psoScatter);
        MetalDriver.ReleaseObject(_psoNormSilu);
        MetalDriver.ReleaseObject(_library);
    }
}
