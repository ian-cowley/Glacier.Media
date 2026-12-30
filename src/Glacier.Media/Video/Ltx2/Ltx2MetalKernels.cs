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
        struct RmsRopeParams { uint num_tokens; uint n_heads; uint head_dim; float eps; };
        struct AttnParams { uint n_heads; uint head_dim; uint q_len; uint kv_len; float scale; };
        struct Im2ColParams { uint in_c; uint t; uint h; uint w; uint t0; uint tc; uint causal; uint reflect_pad; };
        struct ScatterParams { uint out_c; uint total_n; uint out_off_t; uint n; };
        struct NormSiluParams { uint c; uint n; float eps; uint apply_silu; };
        struct Up3dParams { uint out_c; uint in_c; uint t; uint h; uint w; };
        struct UnpatchParams { uint t; uint h; uint w; uint p; uint pt; };
        struct Rep0Params { uint in_c; uint t; uint hw; uint pad_t; };
        struct Down3dParams { uint conv_c; uint in_c; uint target_out_c; uint t; uint h; uint w; uint st; uint sy; uint sx; };
        struct GemmaNormParams { uint rows; uint dim; float eps; };
        struct GemmaAttnParams { uint seq_len; uint n_heads_q; uint n_heads_kv; uint head_dim; float scale; uint window; };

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
        // Bc=16, half sK/sV (head_dim<=128) => 4 KiB + 4 KiB = 8 KiB TG mem (well under 32 KiB M-series cap!),
        // float4 register dot/acc + exp2 fast math.
        kernel void attention_flash_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            constexpr uint BR = 32;
            constexpr uint BC = 16;
            constexpr uint MAX_D = 128;
            constexpr float LOG2E = 1.4426950408889634f;

            uint h = tg.x;
            uint q_base = tg.y * BR;
            if (h >= p.n_heads || q_base >= p.q_len) return;

            uint row_in_tile = tid >> 2;  // 0..31
            uint sub_lane = tid & 3;      // 0..3
            uint qi = q_base + row_in_tile;
            bool valid_q = qi < p.q_len;
            uint hd = min(p.head_dim, MAX_D);
            uint stride_row = p.n_heads * p.head_dim;

            threadgroup half sK[BC * MAX_D]; // 4 KiB
            threadgroup half sV[BC * MAX_D]; // 4 KiB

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
                    sK[kr * MAX_D + kd] = half(K[g_off]);
                    sV[kr * MAX_D + kd] = half(V[g_off]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (valid_q) {
                    float scale_log2 = p.scale * LOG2E;
                    for (uint kr = 0; kr < k_cnt; kr++) {
                        float dot = 0.0f;
                        threadgroup const half* kp = &sK[kr * MAX_D];
                        threadgroup const half* vp = &sV[kr * MAX_D];
                        for (uint i = 0; i < 32; i++) {
                            uint d = sub_lane + (i << 2);
                            if (d < hd) dot = fma(q_reg[i], float(kp[d]), dot);
                        }
                        dot += simd_shuffle_xor(dot, 2);
                        dot += simd_shuffle_xor(dot, 1);
                        float score = dot * scale_log2;

                        float m_new = max(m_i, score);
                        float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
                        float w_j = exp2(score - m_new);
                        l_i = l_i * alpha + w_j;
                        m_i = m_new;
                        for (uint i = 0; i < 32; i++) {
                            uint d = sub_lane + (i << 2);
                            if (d < hd) acc[i] = fma(w_j, float(vp[d]), acc[i] * alpha);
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

        kernel void rmsnorm_rope_split_headband_f32(
            device float* qk [[buffer(0)]],
            device const float* weight [[buffer(1)]],
            device const float* rcos [[buffer(2)]],
            device const float* rsin [[buffer(3)]],
            constant RmsRopeParams& p [[buffer(4)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint dim = p.n_heads * p.head_dim;
            uint tok_base = tok * dim;
            float sum_sq = 0.0f;
            for (uint i = tid; i < dim; i += tcount) {
                float v = qk[tok_base + i];
                sum_sq = fma(v, v, sum_sq);
            }
            sum_sq = simd_sum(sum_sq);
            threadgroup float s_sum[4];
            if ((tid & 31u) == 0u) s_sum[tid >> 5] = sum_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
            float inv = rsqrt((tot / float(dim)) + p.eps);

            uint half_d = p.head_dim >> 1;
            uint total_pairs = p.n_heads * half_d;
            for (uint pair_i = tid; pair_i < total_pairs; pair_i += tcount) {
                uint h = pair_i / half_d;
                uint i = pair_i - h * half_d;
                uint base = tok_base + h * p.head_dim;
                uint wb = h * p.head_dim;
                uint cb = (tok * p.n_heads + h) * half_d;
                float x0 = qk[base + i] * inv * weight[wb + i];
                float x1 = qk[base + half_d + i] * inv * weight[wb + half_d + i];
                float c = rcos[cb + i];
                float s = rsin[cb + i];
                qk[base + i] = x0 * c - x1 * s;
                qk[base + half_d + i] = x1 * c + x0 * s;
            }
        }

        kernel void rope_split_f32(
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
            uint cb = tok * half_d;
            for (uint i = tid; i < half_d; i += tcount) {
                float x0 = qk[base + i];
                float x1 = qk[base + half_d + i];
                float c = rcos[cb + i];
                float s = rsin[cb + i];
                qk[base + i] = x0 * c - x1 * s;
                qk[base + half_d + i] = x1 * c + x0 * s;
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

        kernel void vae_upsample3d_residual_f32(
            device const float* cy [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device float* out [[buffer(2)]],
            constant Up3dParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]])
        {
            uint out_t = 2u * p.t - 1u;
            uint out_h = 2u * p.h;
            uint out_w = 2u * p.w;
            ulong total = ulong(p.out_c) * out_t * out_h * out_w;
            if (ulong(gid) >= total) return;
            uint ox = gid % out_w;
            ulong tmp = gid / out_w;
            uint oy = uint(tmp % out_h);
            tmp /= out_h;
            uint ot = uint(tmp % out_t);
            uint oc = uint(tmp / out_t);
            uint full_t = ot + 1u;
            uint ti = full_t >> 1, dt = full_t & 1u;
            uint yi = oy >> 1, dy = oy & 1u;
            uint xi = ox >> 1, dx = ox & 1u;
            uint res_groups = p.in_c >> 3;
            uint src_res_c = oc % res_groups;
            uint conv_ch = (((oc * 2u + dt) * 2u + dy) * 2u) + dx;
            uint res_ch = (((src_res_c * 2u + dt) * 2u + dy) * 2u) + dx;
            ulong in_off = (ulong(ti) * p.h + yi) * p.w + xi;
            ulong in_stride = ulong(p.t) * p.h * p.w;
            out[gid] = cy[ulong(conv_ch) * in_stride + in_off] + x[ulong(res_ch) * in_stride + in_off];
        }

        kernel void vae_unpatchify_rgb24_f32(
            device const float* feat [[buffer(0)]],
            device uchar* dst_rgb [[buffer(1)]],
            constant UnpatchParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            uint out_h = p.h * p.p;
            uint out_w = p.w * p.p;
            ulong total_px = ulong(p.t * p.pt) * out_h * out_w;
            if (ulong(gid) >= total_px) return;
            uint ox = gid % out_w;
            ulong tmp = gid / out_w;
            uint oy = uint(tmp % out_h);
            uint of = uint(tmp / out_h);
            uint xi = ox / p.p, px = ox - xi * p.p;
            uint yi = oy / p.p, py = oy - yi * p.p;
            uint ti = of / p.pt, pti = of - ti * p.pt;
            ulong stride = ulong(p.t) * p.h * p.w;
            ulong pos = (ulong(ti) * p.h + yi) * p.w + xi;
            ulong dst = ulong(gid) * 3ul;
            for (uint oc = 0; oc < 3u; oc++) {
                uint src_ch = (((oc * p.pt) + pti) * p.p + px) * p.p + py;
                float u = clamp(feat[ulong(src_ch) * stride + pos] * 0.5f + 0.5f, 0.0f, 1.0f);
                dst_rgb[dst + oc] = uchar(clamp(int(rint(u * 255.0f)), 0, 255));
            }
        }

        kernel void vae_replicate_first_frame_f32(
            device const float* x [[buffer(0)]],
            device float* xp [[buffer(1)]],
            constant Rep0Params& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            uint pt = p.t + p.pad_t;
            ulong total = ulong(p.in_c) * pt * p.hw;
            if (ulong(gid) >= total) return;
            uint s = gid % p.hw;
            ulong tmp = gid / p.hw;
            uint ti = uint(tmp % pt);
            uint ch = uint(tmp / pt);
            int src_t = max(0, int(ti) - int(p.pad_t));
            xp[gid] = x[(ulong(ch) * p.t + uint(src_t)) * p.hw + s];
        }

        kernel void vae_downsample3d_residual_f32(
            device const float* cx [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device float* out [[buffer(2)]],
            constant Down3dParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]])
        {
            uint pad_t = p.st - 1u;
            uint pt = p.t + pad_t;
            uint out_t = pt / p.st, out_h = p.h / p.sy, out_w = p.w / p.sx;
            ulong total = ulong(p.target_out_c) * out_t * out_h * out_w;
            if (ulong(gid) >= total) return;
            uint xi = gid % out_w;
            ulong tmp = gid / out_w;
            uint yi = uint(tmp % out_h);
            tmp /= out_h;
            uint ti = uint(tmp % out_t);
            uint oc = uint(tmp / out_t);
            uint stride_prod = p.st * p.sy * p.sx;
            uint group_size = (p.in_c * stride_prod) / p.target_out_c;
            uint conv_ic = oc / stride_prod;
            uint rem = oc - conv_ic * stride_prod;
            uint dt = rem / (p.sy * p.sx);
            uint rem2 = rem - dt * (p.sy * p.sx);
            uint dy = rem2 / p.sx, dx = rem2 - dy * p.sx;
            ulong pad_n = ulong(pt) * p.h * p.w;
            ulong src_n = ulong(p.t) * p.h * p.w;
            float cv = (conv_ic < p.conv_c) ? cx[ulong(conv_ic) * pad_n + (ulong(ti * p.st + dt) * p.h + (yi * p.sy + dy)) * p.w + (xi * p.sx + dx)] : 0.0f;
            float res_sum = 0.0f;
            uint res_start = oc * group_size;
            for (uint g = 0; g < group_size; g++) {
                uint r_idx = res_start + g;
                uint r_ic = r_idx / stride_prod;
                uint r_rem = r_idx - r_ic * stride_prod;
                uint r_dt = r_rem / (p.sy * p.sx);
                uint r_rem2 = r_rem - r_dt * (p.sy * p.sx);
                uint r_dy = r_rem2 / p.sx, r_dx = r_rem2 - r_dy * p.sx;
                int src_t = max(0, int(ti * p.st + r_dt) - int(pad_t));
                res_sum += x[ulong(r_ic) * src_n + (ulong(src_t) * p.h + (yi * p.sy + r_dy)) * p.w + (xi * p.sx + r_dx)];
            }
            out[gid] = cv + (res_sum / float(group_size));
        }

        kernel void gemma_rmsnorm_f32(
            device const float* src [[buffer(0)]],
            device const float* weight [[buffer(1)]],
            device float* dst [[buffer(2)]],
            constant GemmaNormParams& p [[buffer(3)]],
            uint r [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (r >= p.rows) return;
            uint base = r * p.dim;
            float sum_sq = 0.0f;
            for (uint i = tid; i < p.dim; i += tcount) {
                float v = src[base + i];
                sum_sq = fma(v, v, sum_sq);
            }
            sum_sq = simd_sum(sum_sq);
            threadgroup float s_sum[8];
            if (tid < 8u) s_sum[tid] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 31u) == 0u && (tid >> 5) < 8u) s_sum[tid >> 5] = sum_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint w = 0; w < 8u; w++) tot += s_sum[w];
            float inv = rsqrt((tot / float(p.dim)) + p.eps);
            for (uint i = tid; i < p.dim; i += tcount) {
                dst[base + i] = src[base + i] * inv * (1.0f + weight[i]);
            }
        }

        kernel void gemma_gelu_mul_f32(
            device float* gate [[buffer(0)]],
            device const float* up [[buffer(1)]],
            constant ElemParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= p.count) return;
            float g = gate[gid];
            float gelu = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
            gate[gid] = gelu * up[gid];
        }

        kernel void gemma_causal_gqa_attn_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device const int* mask [[buffer(3)]],
            device float* O [[buffer(4)]],
            constant GemmaAttnParams& p [[buffer(5)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            uint h = tg.x;
            uint tq = tg.y;
            if (h >= p.n_heads_q || tq >= p.seq_len) return;
            uint ratio = p.n_heads_q / p.n_heads_kv;
            uint kv_h = h / ratio;
            ulong q_base = (ulong(tq) * p.n_heads_q + h) * p.head_dim;

            float q0 = (tid < p.head_dim) ? Q[q_base + tid] : 0.0f;
            float q1 = (tid + 128u < p.head_dim) ? Q[q_base + tid + 128u] : 0.0f;
            float a0 = 0.0f, a1 = 0.0f;
            float m = -INFINITY, l = 0.0f;
            uint tk_start = (tq + 1u > p.window) ? (tq + 1u - p.window) : 0u;
            threadgroup float s_dot[4];

            for (uint tk = tk_start; tk <= tq; tk++) {
                if (mask[tk] == 0) continue;
                ulong kv_base = (ulong(tk) * p.n_heads_kv + kv_h) * p.head_dim;
                float dot = 0.0f;
                if (tid < p.head_dim) dot = fma(q0, K[kv_base + tid], dot);
                if (tid + 128u < p.head_dim) dot = fma(q1, K[kv_base + tid + 128u], dot);
                dot = simd_sum(dot);
                if ((tid & 31u) == 0u) s_dot[tid >> 5] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * p.scale;
                float m_new = max(m, score);
                float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
                float w_j = exp(score - m_new);
                l = l * alpha + w_j;
                m = m_new;
                if (tid < p.head_dim) a0 = fma(w_j, V[kv_base + tid], a0 * alpha);
                if (tid + 128u < p.head_dim) a1 = fma(w_j, V[kv_base + tid + 128u], a1 * alpha);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            if (tid < p.head_dim) O[q_base + tid] = a0 * inv_l;
            if (tid + 128u < p.head_dim) O[q_base + tid + 128u] = a1 * inv_l;
        }
        """;

    [StructLayout(LayoutKind.Sequential)] private readonly struct ElemParams(uint count) { public readonly uint Count = count; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct AdaLnParams(uint numTokens, uint dim) { public readonly uint NumTokens = numTokens; public readonly uint Dim = dim; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct ResGatedParams(uint total, uint dim) { public readonly uint Total = total; public readonly uint Dim = dim; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct RopeParams(uint numTokens, uint nHeads, uint headDim) { public readonly uint NumTokens = numTokens; public readonly uint NHeads = nHeads; public readonly uint HeadDim = headDim; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct RmsRopeParams(uint numTokens, uint nHeads, uint headDim, float eps) { public readonly uint NumTokens = numTokens; public readonly uint NHeads = nHeads; public readonly uint HeadDim = headDim; public readonly float Eps = eps; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct AttnParams(uint nHeads, uint headDim, uint qLen, uint kvLen, float scale) { public readonly uint NHeads = nHeads; public readonly uint HeadDim = headDim; public readonly uint QLen = qLen; public readonly uint KvLen = kvLen; public readonly float Scale = scale; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Im2ColParams(uint inC, uint t, uint h, uint w, uint t0, uint tc, uint causal, uint reflectPad) { public readonly uint InC = inC; public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; public readonly uint T0 = t0; public readonly uint Tc = tc; public readonly uint Causal = causal; public readonly uint ReflectPad = reflectPad; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct ScatterParams(uint outC, uint totalN, uint outOffT, uint n) { public readonly uint OutC = outC; public readonly uint TotalN = totalN; public readonly uint OutOffT = outOffT; public readonly uint N = n; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct NormSiluParams(uint c, uint n, float eps, uint applySilu) { public readonly uint C = c; public readonly uint N = n; public readonly float Eps = eps; public readonly uint ApplySilu = applySilu; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Up3dParams(uint outC, uint inC, uint t, uint h, uint w) { public readonly uint OutC = outC; public readonly uint InC = inC; public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct UnpatchParams(uint t, uint h, uint w, uint p, uint pt) { public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; public readonly uint P = p; public readonly uint Pt = pt; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Rep0Params(uint inC, uint t, uint hw, uint padT) { public readonly uint InC = inC; public readonly uint T = t; public readonly uint Hw = hw; public readonly uint PadT = padT; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Down3dParams(uint convC, uint inC, uint targetOutC, uint t, uint h, uint w, uint st, uint sy, uint sx) { public readonly uint ConvC = convC; public readonly uint InC = inC; public readonly uint TargetOutC = targetOutC; public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; public readonly uint St = st; public readonly uint Sy = sy; public readonly uint Sx = sx; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct GemmaNormParams(uint rows, uint dim, float eps) { public readonly uint Rows = rows; public readonly uint Dim = dim; public readonly float Eps = eps; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct GemmaAttnParams(uint seqLen, uint nHeadsQ, uint nHeadsKv, uint headDim, float scale, uint window) { public readonly uint SeqLen = seqLen; public readonly uint NHeadsQ = nHeadsQ; public readonly uint NHeadsKv = nHeadsKv; public readonly uint HeadDim = headDim; public readonly float Scale = scale; public readonly uint Window = window; }

    private readonly MetalContext _ctx;
    private readonly IntPtr _library;
    private readonly IntPtr _psoVecAdd;
    private readonly IntPtr _psoGelu;
    private readonly IntPtr _psoResGated;
    private readonly IntPtr _psoAdaLn;
    private readonly IntPtr _psoRope;
    private readonly IntPtr _psoRopeSplit;
    private readonly IntPtr _psoRmsRope;
    private readonly IntPtr _psoAttnFlash;
    private readonly IntPtr _psoIm2Col;
    private readonly IntPtr _psoScatter;
    private readonly IntPtr _psoNormSilu;
    private readonly IntPtr _psoUp3d;
    private readonly IntPtr _psoUnpatch;
    private readonly IntPtr _psoRep0;
    private readonly IntPtr _psoDown3d;
    private readonly IntPtr _psoGemmaNorm;
    private readonly IntPtr _psoGemmaGeluMul;
    private readonly IntPtr _psoGemmaAttn;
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
        _psoRopeSplit = ctx.CreatePipeline(_library, "rope_split_f32", out _, out _);
        _psoRmsRope = ctx.CreatePipeline(_library, "rmsnorm_rope_split_headband_f32", out _, out _);
        _psoAttnFlash = ctx.CreatePipeline(_library, "attention_flash_f32", out _, out _);
        _psoIm2Col = ctx.CreatePipeline(_library, "conv3d_im2col_f32", out _, out _);
        _psoScatter = ctx.CreatePipeline(_library, "conv3d_scatter_ch_first_f32", out _, out _);
        _psoNormSilu = ctx.CreatePipeline(_library, "per_channel_rmsnorm_silu_f32", out _, out _);
        _psoUp3d = ctx.CreatePipeline(_library, "vae_upsample3d_residual_f32", out _, out _);
        _psoUnpatch = ctx.CreatePipeline(_library, "vae_unpatchify_rgb24_f32", out _, out _);
        _psoRep0 = ctx.CreatePipeline(_library, "vae_replicate_first_frame_f32", out _, out _);
        _psoDown3d = ctx.CreatePipeline(_library, "vae_downsample3d_residual_f32", out _, out _);
        _psoGemmaNorm = ctx.CreatePipeline(_library, "gemma_rmsnorm_f32", out _, out _);
        _psoGemmaGeluMul = ctx.CreatePipeline(_library, "gemma_gelu_mul_f32", out _, out _);
        _psoGemmaAttn = ctx.CreatePipeline(_library, "gemma_causal_gqa_attn_f32", out _, out _);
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

    public void RmsNormRopeSplitHeadBand(MetalBufferSlice qk, MetalBufferSlice weight, MetalBufferSlice cos, MetalBufferSlice sin, int tokens, int heads, int headDim, float eps)
    {
        var p = new RmsRopeParams((uint)tokens, (uint)heads, (uint)headDim, eps);
        Span<(IntPtr, nuint, nuint)> binds = [qk.Bind(0), weight.Bind(1), cos.Bind(2), sin.Bind(3)];
        _ctx.DispatchCompute(_psoRmsRope, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), binds, AsBytes(ref p), 4);
    }

    public void RopeSplit(MetalBufferSlice qk, MetalBufferSlice cos, MetalBufferSlice sin, int tokens, int heads, int headDim)
    {
        var p = new RopeParams((uint)tokens, (uint)heads, (uint)headDim);
        Span<(IntPtr, nuint, nuint)> binds = [qk.Bind(0), cos.Bind(1), sin.Bind(2)];
        uint tpg = (uint)Math.Clamp(headDim / 2, 1, 128);
        _ctx.DispatchCompute(_psoRopeSplit, MetalSize.Create2D((uint)tokens, (uint)heads), MetalSize.Create1D(tpg), binds, AsBytes(ref p), 3);
    }

    public void Upsample3dResidual(MetalBufferSlice cy, MetalBufferSlice x, MetalBufferSlice outBuf, int outC, int inC, int t, int h, int w)
    {
        var p = new Up3dParams((uint)outC, (uint)inC, (uint)t, (uint)h, (uint)w);
        long total = (long)outC * (2 * t - 1) * (2 * h) * (2 * w);
        Span<(IntPtr, nuint, nuint)> binds = [cy.Bind(0), x.Bind(1), outBuf.Bind(2)];
        _ctx.DispatchCompute(_psoUp3d, MetalSize.Create1D((uint)((total + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 3);
    }

    public void UnpatchifyRgb24(MetalBufferSlice feat, MetalBufferSlice dstRgb, int t, int h, int w, int patchSize, int patchSizeT)
    {
        var p = new UnpatchParams((uint)t, (uint)h, (uint)w, (uint)patchSize, (uint)patchSizeT);
        long totalPx = (long)t * patchSizeT * h * patchSize * w * patchSize;
        Span<(IntPtr, nuint, nuint)> binds = [feat.Bind(0), dstRgb.Bind(1)];
        _ctx.DispatchCompute(_psoUnpatch, MetalSize.Create1D((uint)((totalPx + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
    }

    public void ReplicateFirstFrame(MetalBufferSlice x, MetalBufferSlice xp, int inC, int t, int hw, int padT)
    {
        var p = new Rep0Params((uint)inC, (uint)t, (uint)hw, (uint)padT);
        long total = (long)inC * (t + padT) * hw;
        Span<(IntPtr, nuint, nuint)> binds = [x.Bind(0), xp.Bind(1)];
        _ctx.DispatchCompute(_psoRep0, MetalSize.Create1D((uint)((total + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
    }

    public void Downsample3dResidual(MetalBufferSlice cx, MetalBufferSlice x, MetalBufferSlice outBuf, int convC, int inC, int targetOutC, int t, int h, int w, int st, int sy, int sx)
    {
        var p = new Down3dParams((uint)convC, (uint)inC, (uint)targetOutC, (uint)t, (uint)h, (uint)w, (uint)st, (uint)sy, (uint)sx);
        int outT = (t + st - 1) / st, outH = h / sy, outW = w / sx;
        long total = (long)targetOutC * outT * outH * outW;
        Span<(IntPtr, nuint, nuint)> binds = [cx.Bind(0), x.Bind(1), outBuf.Bind(2)];
        _ctx.DispatchCompute(_psoDown3d, MetalSize.Create1D((uint)((total + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 3);
    }

    public void GemmaRmsNorm(MetalBufferSlice src, MetalBufferSlice weight, MetalBufferSlice dst, int rows, int dim, float eps)
    {
        var p = new GemmaNormParams((uint)rows, (uint)dim, eps);
        Span<(IntPtr, nuint, nuint)> binds = [src.Bind(0), weight.Bind(1), dst.Bind(2)];
        _ctx.DispatchCompute(_psoGemmaNorm, MetalSize.Create1D((uint)rows), MetalSize.Create1D(256), binds, AsBytes(ref p), 3);
    }

    public void GemmaGeluMul(MetalBufferSlice gate, MetalBufferSlice up, int count)
    {
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> binds = [gate.Bind(0), up.Bind(1)];
        _ctx.DispatchCompute(_psoGemmaGeluMul, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
    }

    public void GemmaCausalGqaAttn(MetalBufferSlice q, MetalBufferSlice k, MetalBufferSlice v, MetalBufferSlice mask, MetalBufferSlice outBuf, int seqLen, int nHeadsQ, int nHeadsKv, int headDim, float scale, int window)
    {
        var p = new GemmaAttnParams((uint)seqLen, (uint)nHeadsQ, (uint)nHeadsKv, (uint)headDim, scale, (uint)window);
        Span<(IntPtr, nuint, nuint)> binds = [q.Bind(0), k.Bind(1), v.Bind(2), mask.Bind(3), outBuf.Bind(4)];
        _ctx.DispatchCompute(_psoGemmaAttn, MetalSize.Create2D((uint)nHeadsQ, (uint)seqLen), MetalSize.Create1D(128), binds, AsBytes(ref p), 5);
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
        MetalDriver.ReleaseObject(_psoRopeSplit);
        MetalDriver.ReleaseObject(_psoRmsRope);
        MetalDriver.ReleaseObject(_psoAttnFlash);
        MetalDriver.ReleaseObject(_psoIm2Col);
        MetalDriver.ReleaseObject(_psoScatter);
        MetalDriver.ReleaseObject(_psoNormSilu);
        MetalDriver.ReleaseObject(_psoUp3d);
        MetalDriver.ReleaseObject(_psoUnpatch);
        MetalDriver.ReleaseObject(_psoRep0);
        MetalDriver.ReleaseObject(_psoDown3d);
        MetalDriver.ReleaseObject(_psoGemmaNorm);
        MetalDriver.ReleaseObject(_psoGemmaGeluMul);
        MetalDriver.ReleaseObject(_psoGemmaAttn);
        MetalDriver.ReleaseObject(_library);
    }
}
