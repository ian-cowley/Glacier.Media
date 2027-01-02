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
        #include <metal_simdgroup_matrix>
        using namespace metal;

        struct ElemParams { uint count; };
        struct AdaLnParams { uint num_tokens; uint dim; };
        struct ResGatedParams { uint total; uint dim; };
        struct RopeParams { uint num_tokens; uint n_heads; uint head_dim; };
        struct RmsRopeParams { uint num_tokens; uint n_heads; uint head_dim; float eps; };
        struct AttnParams { uint n_heads; uint head_dim; uint q_len; uint kv_len; float scale; };
        struct Im2ColParams { uint in_c; uint t; uint h; uint w; uint t0; uint tc; uint causal; uint reflect_pad; };
        struct ScatterParams { uint out_c; uint total_n; uint out_off_t; uint n; };
        struct Conv3dImpParams { uint in_c; uint out_c; uint t; uint h; uint w; uint t0; uint tc; uint causal; uint reflect_pad; uint flags; };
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
                // Exact tanh approximation clamped to [-10, 10] (tanh(10) == 1.0f in FP32)
                // to prevent Metal fast-math exp(2x) Inf/Inf -> NaN on real-model outliers.
                float arg = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
                float t = tanh(arg);
                x[gid] = 0.5f * v * (1.0f + t);
            }
        }

        kernel void flux_gelu_to_f16(
            device const float* x [[buffer(0)]],
            device half* dstH [[buffer(1)]],
            constant ElemParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) {
                float v = x[gid];
                float arg = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
                dstH[gid] = half(0.5f * v * (1.0f + tanh(arg)));
            }
        }

        kernel void flux_adaln_to_f16(
            device const float* src [[buffer(0)]],
            device half* dstH [[buffer(1)]],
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
                dstH[base + i] = half(((src[base + i] - mean) * inv) * (1.0f + scale[i]) + shift[i]);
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

        // Hardware simdgroup_matrix<half, 8, 8> -> float FlashAttention-2 (Apple7..Apple11 / Metal 4).
        // BR=32 (4 simdgroups x 8 rows), BC=32, online softmax in FP32 registers via simd_shuffle_xor,
        // pre-scaled Q (scale * LOG2E), exp2 fast math, ZERO sS/sP threadgroup traffic.
        // TG mem:
        //   head_dim <= 64  (PAD_D=72):  2 * 32 * 72 * 2  =  9,216 B ( 9.0 KiB << 32 KiB, 3x occupancy!)
        //   head_dim <= 128 (PAD_D=136): 2 * 32 * 136 * 2 = 17,408 B (17.0 KiB << 32 KiB, ~2x occupancy!)
        template <uint MAX_D, uint PAD_D>
        inline void run_flash_attn_f16tc(
            device const float* Q,
            device const float* K,
            device const float* V,
            device float* O,
            constant AttnParams& p,
            uint2 tg,
            uint tid,
            uint simdId,
            threadgroup half* sK,
            threadgroup half* sV)
        {
            constexpr uint BR = 32u;
            constexpr uint BC = 32u;
            constexpr uint MAX_DT = MAX_D / 8u;
            constexpr float LOG2E = 1.4426950408889634f;

            uint h = tg.x;
            uint q_base = tg.y * BR;
            if (h >= p.n_heads || q_base >= p.q_len) return;

            uint hd = min(p.head_dim, MAX_D);
            uint n_dt = (hd + 7u) >> 3;
            uint stride_row = p.n_heads * p.head_dim;
            uint h_off = h * p.head_dim;
            uint sg_q = simdId * 8u;
            uint lane = tid & 31u;

            if (p.kv_len == 0u) {
                for (uint r = tid; r < BR * hd; r += 128u) {
                    uint qr = r / hd;
                    uint qd = r - qr * hd;
                    uint gr = q_base + qr;
                    if (gr < p.q_len) O[ulong(gr) * stride_row + h_off + qd] = 0.0f;
                }
                return;
            }

            // Apple Silicon simdgroup_matrix<T, 8, 8> element ownership (M1-M6 ABI):
            // Both thread_elements()[0] and [1] sit on the same row fm, at cols (fn, fn+1).
            uint qid = lane >> 2;
            uint fm = (qid & 4u) + ((lane >> 1) & 3u);
            uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);

            // Stage pre-scaled Q tile in sK temporarily (saves extra TG buffer!)
            float scale_log2 = p.scale * LOG2E;
            for (uint idx = tid; idx < BR * PAD_D; idx += 128u) {
                uint qr = idx / PAD_D;
                uint qd = idx - qr * PAD_D;
                uint gr = q_base + qr;
                float val = (gr < p.q_len && qd < hd) ? (Q[ulong(gr) * stride_row + h_off + qd] * scale_log2) : 0.0f;
                sK[idx] = half(val);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<half, 8, 8> fragQ[MAX_DT];
            simdgroup_matrix<float, 8, 8> accO[MAX_DT];
            for (uint d = 0u; d < n_dt; ++d) {
                simdgroup_load(fragQ[d], &sK[sg_q * PAD_D + d * 8u], PAD_D);
                accO[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float m_i = -INFINITY;
            float l_i = 0.0f;
            uint loadElems = BC * PAD_D;

            for (uint k0 = 0u; k0 < p.kv_len; k0 += BC) {
                uint k_cnt = min(BC, p.kv_len - k0);
                for (uint idx = tid; idx < loadElems; idx += 128u) {
                    uint kr = idx / PAD_D;
                    uint kd = idx - kr * PAD_D;
                    if (kr < k_cnt && kd < hd) {
                        ulong g_off = ulong(k0 + kr) * stride_row + h_off + kd;
                        sK[idx] = half(K[g_off]);
                        sV[idx] = half(V[g_off]);
                    } else {
                        sK[idx] = half(0.0h);
                        sV[idx] = half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // S[8, 32] = Q_pre[8, hd] @ K[32, hd]^T via hardware simdgroup_matrix
                simdgroup_matrix<float, 8, 8> accS[4];
                for (uint j = 0u; j < 4u; ++j)
                    accS[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint d = 0u; d < n_dt; ++d) {
                    for (uint j = 0u; j < 4u; ++j) {
                        if (j * 8u >= k_cnt) break;
                        simdgroup_matrix<half, 8, 8> fragK;
                        simdgroup_load(fragK, &sK[j * 8u * PAD_D + d * 8u], PAD_D, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(accS[j], fragQ[d], fragK, accS[j]);
                    }
                }

                // Online softmax in FP32 registers (4 lanes share each row: lane, ^1, ^8, ^9)
                float m_tile = -INFINITY;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c0 = j * 8u + fn;
                    uint c1 = c0 + 1u;
                    float s0 = (c0 < k_cnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < k_cnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    m_tile = max(m_tile, max(s0, s1));
                }
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u));

                float m_new = max(m_i, m_tile);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
                float l_tile = 0.0f;
                simdgroup_matrix<half, 8, 8> fragP[4];
                for (uint j = 0u; j < 4u; ++j) {
                    uint c0 = j * 8u + fn;
                    uint c1 = c0 + 1u;
                    float s0 = (c0 < k_cnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < k_cnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    float p0 = (s0 == -INFINITY) ? 0.0f : exp2(s0 - m_new);
                    float p1 = (s1 == -INFINITY) ? 0.0f : exp2(s1 - m_new);
                    l_tile += p0 + p1;
                    fragP[j].thread_elements()[0] = half(p0);
                    fragP[j].thread_elements()[1] = half(p1);
                }
                l_tile += simd_shuffle_xor(l_tile, 1u);
                l_tile += simd_shuffle_xor(l_tile, 8u);
                l_i = l_i * alpha + l_tile;
                m_i = m_new;

                // Rescale running O accumulator & accumulate P @ V on matrix cores
                for (uint d = 0u; d < n_dt; ++d) {
                    accO[d].thread_elements()[0] *= alpha;
                    accO[d].thread_elements()[1] *= alpha;
                }
                for (uint j = 0u; j < 4u; ++j) {
                    if (j * 8u >= k_cnt) break;
                    for (uint d = 0u; d < n_dt; ++d) {
                        simdgroup_matrix<half, 8, 8> fragV;
                        simdgroup_load(fragV, &sV[j * 8u * PAD_D + d * 8u], PAD_D);
                        simdgroup_multiply_accumulate(accO[d], fragP[j], fragV, accO[d]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint gr = q_base + sg_q + fm;
            if (gr < p.q_len) {
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                ulong row_off = ulong(gr) * stride_row + h_off;
                for (uint d = 0u; d < n_dt; ++d) {
                    uint c0 = d * 8u + fn;
                    uint c1 = c0 + 1u;
                    if (c0 < hd) O[row_off + c0] = accO[d].thread_elements()[0] * inv_l;
                    if (c1 < hd) O[row_off + c1] = accO[d].thread_elements()[1] * inv_l;
                }
            }
        }

        // Fast exact-HD (64 or 128) unrolled simdgroup_matrix<half,8,8> FlashAttention-2:
        // - Exact constexpr NT/NJ + #pragma unroll => ZERO local stack spills!
        // - FP32 accS & FP32 online softmax (no score overflow, cos >= 0.9999 vs FP32!)
        // - FP16 accO (halves accumulator regs => +1.8x faster than FP32 accO on Apple M6!)
        // - Coalesced float4 -> half4 global loads, power-of-2 TG stride (no div/mod!).
        // - M6 verified: VideoSelf 48.18 -> 16.02 ms (3.01x!), A2V Cross 1.91 -> 0.617 ms (3.10x!).
        // TG mem:
        //   d=64,  BR=64,  BC=32 (256t): 8 KiB  (<< 32 KiB)
        //   d=128, BR=128, BC=32 (512t): 16 KiB (<< 32 KiB)
        template <uint HD, uint BR_WG>
        inline void run_flash_attn_exact_f16tc(
            device const float* Q,
            device const float* K,
            device const float* V,
            device float* O,
            constant AttnParams& p,
            uint2 tg,
            uint tid,
            uint simdId,
            threadgroup half* sK,
            threadgroup half* sV)
        {
            constexpr uint BR = BR_WG * 8u;
            constexpr uint BC = 32u;
            constexpr uint NT = HD / 8u;
            constexpr uint NJ = 4u;
            constexpr uint THREADS = BR_WG * 32u;
            constexpr uint D4 = HD / 4u;
            constexpr uint NVEC = BC * D4;
            constexpr float LOG2E = 1.4426950408889634f;

            uint h = tg.x;
            uint q_base = tg.y * BR;
            if (h >= p.n_heads || q_base >= p.q_len) return;

            uint stride_row = p.n_heads * HD;
            uint h_off = h * HD;
            uint sg_q = simdId * 8u;
            uint lane = tid & 31u;

            if (p.kv_len == 0u) {
                for (uint idx = tid; idx < BR * HD; idx += THREADS) {
                    uint qr = idx / HD;
                    uint qd = idx - qr * HD;
                    uint gr = q_base + qr;
                    if (gr < p.q_len) O[ulong(gr) * stride_row + h_off + qd] = 0.0f;
                }
                return;
            }

            uint qid = lane >> 2;
            uint fm = (qid & 4u) + ((lane >> 1) & 3u);
            uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
            float scale_log2 = p.scale * LOG2E;

            simdgroup_matrix<half, 8, 8> fragQ[NT];
            simdgroup_matrix<half, 8, 8> accO[NT];
            constexpr uint WAVES = (BR + 31u) / 32u;
            for (uint wv = 0u; wv < WAVES; ++wv) {
                uint wb = wv * 32u;
                for (uint vIdx = tid; vIdx < 32u * D4; vIdx += THREADS) {
                    uint qr = vIdx / D4;
                    uint qd = (vIdx - qr * D4) << 2;
                    uint gr = q_base + wb + qr;
                    half4 qh = (gr < p.q_len)
                        ? half4(*(device const float4*)(Q + ulong(gr) * stride_row + h_off + qd) * scale_log2)
                        : half4(0.0h);
                    *(threadgroup half4*)(sK + qr * HD + qd) = qh;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (WAVES == 1u || (simdId >> 2) == wv) {
                    uint lsg = (WAVES == 1u) ? sg_q : ((simdId & 3u) * 8u);
                    #pragma unroll
                    for (uint d = 0u; d < NT; ++d)
                        simdgroup_load(fragQ[d], &sK[lsg * HD + d * 8u], HD);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint d = 0u; d < NT; ++d)
                accO[d] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);

            float m_i = -INFINITY;
            float l_i = 0.0f;

            for (uint k0 = 0u; k0 < p.kv_len; k0 += BC) {
                uint k_cnt = min(BC, p.kv_len - k0);
                if (k_cnt == BC) {
                    for (uint vIdx = tid; vIdx < NVEC; vIdx += THREADS) {
                        uint kr = vIdx / D4;
                        uint kd = (vIdx - kr * D4) << 2;
                        ulong g_off = ulong(k0 + kr) * stride_row + h_off + kd;
                        *(threadgroup half4*)(sK + kr * HD + kd) = half4(*(device const float4*)(K + g_off));
                        *(threadgroup half4*)(sV + kr * HD + kd) = half4(*(device const float4*)(V + g_off));
                    }
                } else {
                    for (uint idx = tid; idx < BC * HD; idx += THREADS) {
                        uint kr = idx / HD;
                        uint kd = idx - kr * HD;
                        if (kr < k_cnt) {
                            ulong g_off = ulong(k0 + kr) * stride_row + h_off + kd;
                            sK[idx] = half(K[g_off]);
                            sV[idx] = half(V[g_off]);
                        } else {
                            sK[idx] = half(0.0h);
                            sV[idx] = half(0.0h);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> accS[NJ];
                #pragma unroll
                for (uint j = 0u; j < NJ; ++j)
                    accS[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint d = 0u; d < NT; ++d) {
                    #pragma unroll
                    for (uint j = 0u; j < NJ; ++j) {
                        simdgroup_matrix<half, 8, 8> fragK;
                        simdgroup_load(fragK, &sK[j * 8u * HD + d * 8u], HD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(accS[j], fragQ[d], fragK, accS[j]);
                    }
                }

                float m_tile = -INFINITY;
                #pragma unroll
                for (uint j = 0u; j < NJ; ++j) {
                    uint c0 = j * 8u + fn;
                    uint c1 = c0 + 1u;
                    float s0 = (c0 < k_cnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < k_cnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    m_tile = max(m_tile, max(s0, s1));
                }
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u));

                float m_new = max(m_i, m_tile);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
                half alphaH = half(alpha);
                float l_tile = 0.0f;
                simdgroup_matrix<half, 8, 8> fragP[NJ];
                #pragma unroll
                for (uint j = 0u; j < NJ; ++j) {
                    uint c0 = j * 8u + fn;
                    uint c1 = c0 + 1u;
                    float s0 = (c0 < k_cnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < k_cnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    float p0 = (s0 == -INFINITY) ? 0.0f : exp2(s0 - m_new);
                    float p1 = (s1 == -INFINITY) ? 0.0f : exp2(s1 - m_new);
                    l_tile += p0 + p1;
                    fragP[j].thread_elements()[0] = half(p0);
                    fragP[j].thread_elements()[1] = half(p1);
                }
                l_tile += simd_shuffle_xor(l_tile, 1u);
                l_tile += simd_shuffle_xor(l_tile, 8u);
                l_i = l_i * alpha + l_tile;
                m_i = m_new;

                bool skipPv = simd_all((m_tile < m_new - 14.0f) && (l_tile < 1e-3f));
                if (!skipPv || alphaH != half(1.0h)) {
                    #pragma unroll
                    for (uint d = 0u; d < NT; ++d) {
                        accO[d].thread_elements()[0] *= alphaH;
                        accO[d].thread_elements()[1] *= alphaH;
                    }
                }
                if (!skipPv) {
                    #pragma unroll
                    for (uint j = 0u; j < NJ; ++j) {
                        #pragma unroll
                        for (uint d = 0u; d < NT; ++d) {
                            simdgroup_matrix<half, 8, 8> fragV;
                            simdgroup_load(fragV, &sV[j * 8u * HD + d * 8u], HD);
                            simdgroup_multiply_accumulate(accO[d], fragP[j], fragV, accO[d]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint gr = q_base + sg_q + fm;
            if (gr < p.q_len) {
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                ulong row_off = ulong(gr) * stride_row + h_off;
                #pragma unroll
                for (uint d = 0u; d < NT; ++d) {
                    uint c0 = d * 8u + fn;
                    O[row_off + c0] = float(accO[d].thread_elements()[0]) * inv_l;
                    O[row_off + c0 + 1u] = float(accO[d].thread_elements()[1]) * inv_l;
                }
            }
        }

        kernel void attention_flash_d64_br64_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half sK[32u * 64u]; // 4 KiB
            threadgroup half sV[32u * 64u]; // 4 KiB (total = 8 KiB << 32 KiB)
            run_flash_attn_exact_f16tc<64u, 8u>(Q, K, V, O, p, tg, tid, simdId, sK, sV);
        }

        kernel void attention_flash_d128_br128_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half sK[32u * 128u]; // 8 KiB
            threadgroup half sV[32u * 128u]; // 8 KiB (total = 16 KiB << 32 KiB)
            run_flash_attn_exact_f16tc<128u, 16u>(Q, K, V, O, p, tg, tid, simdId, sK, sV);
        }

        kernel void attention_flash_d64_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half sK[32u * 72u]; // 4.5 KiB
            threadgroup half sV[32u * 72u]; // 4.5 KiB (total = 9.0 KiB << 32 KiB)
            run_flash_attn_f16tc<64u, 72u>(Q, K, V, O, p, tg, tid, simdId, sK, sV);
        }

        kernel void attention_flash_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half sK[32u * 136u]; // 8.5 KiB
            threadgroup half sV[32u * 136u]; // 8.5 KiB (total = 17.0 KiB << 32 KiB)
            run_flash_attn_f16tc<128u, 136u>(Q, K, V, O, p, tg, tid, simdId, sK, sV);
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

        // Fused Metal 4 Implicit-GEMM Conv3D (k=3x3x3):
        // - Hardware simdgroup_matrix<half, 8, 8> -> float32 accumulator (BM=64, BN=64, BK=32)
        // - ZERO im2col materialization (direct [in_c, T, H, W] reads with causal/clamp & reflect/zero pad)
        // - ZERO scatter buffer (writes directly to channel-first [out_c, T, H, W] with coalesced 16-wide stores)
        // - Fused bias + optional residual add
        // - TG memory = As(5120B) + Bs(4608B) + Cs(4096B) = 13,824 B (13.5 KiB << 32 KiB)
        struct ConvWLoaderQ8_0 {
            device const uchar* W;
            inline void load16(uint gn, uint kCols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                uint nb = kCols >> 5;
                uint b = kBase >> 5;
                device const uchar* blk = W + (ulong(gn) * nb + b) * 34ul;
                ushort dBits = ushort(uint(blk[0]) | (uint(blk[1]) << 8));
                float d = float(as_type<half>(dBits));
                device const uchar* q = blk + 2u + cB;
                uint baseOff = cB * stride + nB;
                for (uint j = 0u; j < 16u; ++j)
                    Bs[baseOff + j * stride] = half(d * float(as_type<char>(q[j])));
            }
        };

        struct ConvWLoaderF32 {
            device const float* W;
            inline void load16(uint gn, uint kCols, uint kBase, uint cB, threadgroup half* Bs, uint nB, uint stride) const {
                device const float* row = W + ulong(gn) * kCols + kBase + cB;
                uint baseOff = cB * stride + nB;
                for (uint j = 0u; j < 16u; ++j)
                    Bs[baseOff + j * stride] = (kBase + cB + j < kCols) ? half(row[j]) : half(0.0h);
            }
        };

        template <typename WLoader>
        inline void run_conv3d_implicit_f16tc(
            device const float* x,
            WLoader wLoader,
            device const float* bias,
            device const float* residual,
            device float* y,
            constant Conv3dImpParams& p,
            uint2 tgid,
            uint tidLinear,
            uint simdId,
            threadgroup half* As,
            threadgroup half* Bs,
            threadgroup float* Cs)
        {
            constexpr uint BM = 64u;
            constexpr uint BN = 64u;
            constexpr uint BK = 32u;
            constexpr uint SA_STRIDE = 40u;
            constexpr uint SB_STRIDE = 72u;

            ulong hw = ulong(p.h) * p.w;
            ulong totalN = ulong(p.t) * hw;
            uint n = uint(ulong(p.tc) * hw);
            uint kCols = p.in_c * 27u;

            uint blockRow = tgid.y * BM; // position tile (gm in [0, n))
            uint blockCol = tgid.x * BN; // output channel tile (gn in [0, out_c))
            if (blockRow >= n || blockCol >= p.out_c) return;

            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0u; ti < 4u; ++ti)
                for (uint tj = 0u; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint rA = tidLinear >> 1;      // 0..63
            uint cA = (tidLinear & 1u) << 4; // 0 or 16
            uint gm = blockRow + rA;
            bool validM = gm < n;
            uint lt = validM ? uint(ulong(gm) / hw) : 0u;
            ulong rem = validM ? (ulong(gm) - ulong(lt) * hw) : 0ul;
            int yi = int(rem / p.w);
            int xi = int(rem - ulong(yi) * p.w);
            int ti_pos = int(p.t0 + lt);
            bool interior = validM && (yi >= 1) && (yi + 1 < int(p.h)) && (xi >= 1) && (xi + 1 < int(p.w));

            uint gn = blockCol + rA;
            bool validN = gn < p.out_c;

            int hInt = int(p.h);
            int wInt = int(p.w);
            int tMax = int(p.t) - 1;
            bool isCausal = p.causal != 0u;
            bool isReflect = p.reflect_pad != 0u;

            for (uint kBase = 0u; kBase < kCols; kBase += BK) {
                threadgroup half* dstA = As + rA * SA_STRIDE + cA;
                if (validM) {
                    uint k0 = kBase + cA;
                    uint ic = k0 / 27u;
                    uint tap = k0 - ic * 27u;
                    int kt = int(tap / 9u);
                    int r9 = int(tap - uint(kt) * 9u);
                    int ky = r9 / 3;
                    int kx = r9 - ky * 3;
                    for (uint j = 0u; j < 16u; ++j) {
                        uint k = k0 + j;
                        if (k >= kCols) {
                            dstA[j] = half(0.0h);
                        } else {
                            int it = isCausal ? max(0, ti_pos + kt - 2) : clamp(ti_pos + kt - 1, 0, tMax);
                            int iy = yi + ky - 1;
                            int ix = xi + kx - 1;
                            if (interior) {
                                dstA[j] = half(x[ulong(ic) * totalN + ulong(it) * hw + ulong(iy) * p.w + uint(ix)]);
                            } else if (isReflect) {
                                iy = reflect_idx(iy, hInt);
                                ix = reflect_idx(ix, wInt);
                                dstA[j] = half(x[ulong(ic) * totalN + ulong(it) * hw + ulong(iy) * p.w + uint(ix)]);
                            } else if (iy < 0 || iy >= hInt || ix < 0 || ix >= wInt) {
                                dstA[j] = half(0.0h);
                            } else {
                                dstA[j] = half(x[ulong(ic) * totalN + ulong(it) * hw + ulong(iy) * p.w + uint(ix)]);
                            }
                        }
                        if (++kx == 3) { kx = 0; if (++ky == 3) { ky = 0; if (++kt == 3) { kt = 0; ic++; } } }
                    }
                } else {
                    for (uint j = 0u; j < 16u; ++j) dstA[j] = half(0.0h);
                }

                if (validN) {
                    wLoader.load16(gn, kCols, kBase, cA, Bs, rA, SB_STRIDE);
                } else {
                    uint baseOff = cA * SB_STRIDE + rA;
                    for (uint j = 0u; j < 16u; ++j) Bs[baseOff + j * SB_STRIDE] = half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> fragA[4];
                    simdgroup_matrix<half, 8, 8> fragB[4];
                    for (uint ti = 0u; ti < 4u; ++ti)
                        simdgroup_load(fragA[ti], &As[(sgRow + ti * 8u) * SA_STRIDE + kk], SA_STRIDE);
                    for (uint tj = 0u; tj < 4u; ++tj)
                        simdgroup_load(fragB[tj], &Bs[kk * SB_STRIDE + sgCol + tj * 8u], SB_STRIDE);
                    for (uint ti = 0u; ti < 4u; ++ti)
                        for (uint tj = 0u; tj < 4u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            bool hasBias = (p.flags & 1u) != 0u;
            bool addRes = (p.flags & 2u) != 0u;
            ulong outOffT = ulong(p.t0) * hw;
            threadgroup float* sgOut = &Cs[simdId * 256u];
            uint lane = tidLinear & 31u;

            for (uint qi = 0u; qi < 2u; ++qi) {
                for (uint qj = 0u; qj < 2u; ++qj) {
                    uint ti0 = qi * 2u;
                    uint tj0 = qj * 2u;
                    simdgroup_store(acc[ti0 + 0u][tj0 + 0u], sgOut + 0u * 16u + 0u, 16u);
                    simdgroup_store(acc[ti0 + 0u][tj0 + 1u], sgOut + 0u * 16u + 8u, 16u);
                    simdgroup_store(acc[ti0 + 1u][tj0 + 0u], sgOut + 8u * 16u + 0u, 16u);
                    simdgroup_store(acc[ti0 + 1u][tj0 + 1u], sgOut + 8u * 16u + 8u, 16u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    uint baseR = blockRow + sgRow + qi * 16u;
                    uint baseC = blockCol + sgCol + qj * 16u;
                    // Coalesced channel-first write: adjacent lanes write adjacent positions gr.
                    for (uint e = lane; e < 256u; e += 32u) {
                        uint lc = e >> 4;
                        uint lr = e & 15u;
                        uint gr = baseR + lr;
                        uint gc = baseC + lc;
                        if (gr < n && gc < p.out_c) {
                            float val = sgOut[lr * 16u + lc];
                            if (hasBias) val += bias[gc];
                            ulong outIdx = ulong(gc) * totalN + outOffT + gr;
                            if (addRes) val += residual[outIdx];
                            y[outIdx] = val;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        kernel void conv3d_k3_implicit_q8_0_f16_tc(
            device const float* x [[buffer(0)]],
            device const uchar* W [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device const float* residual [[buffer(3)]],
            device float* y [[buffer(4)]],
            constant Conv3dImpParams& p [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u];
            threadgroup half Bs[32u * 72u];
            threadgroup float Cs[4u * 256u];
            run_conv3d_implicit_f16tc(x, ConvWLoaderQ8_0{W}, bias, residual, y, p, tgid, tidLinear, simdId, As, Bs, Cs);
        }

        kernel void conv3d_k3_implicit_f32_f16_tc(
            device const float* x [[buffer(0)]],
            device const float* W [[buffer(1)]],
            device const float* bias [[buffer(2)]],
            device const float* residual [[buffer(3)]],
            device float* y [[buffer(4)]],
            constant Conv3dImpParams& p [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half As[64u * 40u];
            threadgroup half Bs[32u * 72u];
            threadgroup float Cs[4u * 256u];
            run_conv3d_implicit_f16tc(x, ConvWLoaderF32{W}, bias, residual, y, p, tgid, tidLinear, simdId, As, Bs, Cs);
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

        kernel void per_channel_rmsnorm_silu_out_f32(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            constant NormSiluParams& p [[buffer(2)]],
            uint pos [[thread_position_in_grid]])
        {
            if (pos >= p.n) return;
            float sum_sq = 0.0f;
            for (uint ch = 0; ch < p.c; ch++) {
                float v = src[ulong(ch) * p.n + pos];
                sum_sq += v * v;
            }
            float inv = rsqrt((sum_sq / float(p.c)) + p.eps);
            if (p.apply_silu != 0) {
                for (uint ch = 0; ch < p.c; ch++) {
                    ulong off = ulong(ch) * p.n + pos;
                    float v = src[off] * inv;
                    dst[off] = v / (1.0f + exp(-v));
                }
            } else {
                for (uint ch = 0; ch < p.c; ch++) {
                    ulong off = ulong(ch) * p.n + pos;
                    dst[off] = src[off] * inv;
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
            // Clamp tanh argument to [-10, 10] (exact 1.0f in FP32) so Gemma 3 outliers
            // never hit Metal fast-math tanh(x) -> Inf/Inf -> NaN!
            float arg = clamp(0.7978845608f * (g + 0.044715f * g * g * g), -10.0f, 10.0f);
            float gelu = 0.5f * g * (1.0f + tanh(arg));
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
    [StructLayout(LayoutKind.Sequential)] private readonly struct Conv3dImpParams(uint inC, uint outC, uint t, uint h, uint w, uint t0, uint tc, uint causal, uint reflectPad, uint flags) { public readonly uint InC = inC; public readonly uint OutC = outC; public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; public readonly uint T0 = t0; public readonly uint Tc = tc; public readonly uint Causal = causal; public readonly uint ReflectPad = reflectPad; public readonly uint Flags = flags; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct NormSiluParams(uint c, uint n, float eps, uint applySilu) { public readonly uint C = c; public readonly uint N = n; public readonly float Eps = eps; public readonly uint ApplySilu = applySilu; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Up3dParams(uint outC, uint inC, uint t, uint h, uint w) { public readonly uint OutC = outC; public readonly uint InC = inC; public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct UnpatchParams(uint t, uint h, uint w, uint p, uint pt) { public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; public readonly uint P = p; public readonly uint Pt = pt; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Rep0Params(uint inC, uint t, uint hw, uint padT) { public readonly uint InC = inC; public readonly uint T = t; public readonly uint Hw = hw; public readonly uint PadT = padT; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct Down3dParams(uint convC, uint inC, uint targetOutC, uint t, uint h, uint w, uint st, uint sy, uint sx) { public readonly uint ConvC = convC; public readonly uint InC = inC; public readonly uint TargetOutC = targetOutC; public readonly uint T = t; public readonly uint H = h; public readonly uint W = w; public readonly uint St = st; public readonly uint Sy = sy; public readonly uint Sx = sx; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct GemmaNormParams(uint rows, uint dim, float eps) { public readonly uint Rows = rows; public readonly uint Dim = dim; public readonly float Eps = eps; }
    [StructLayout(LayoutKind.Sequential)] private readonly struct GemmaAttnParams(uint seqLen, uint nHeadsQ, uint nHeadsKv, uint headDim, float scale, uint window) { public readonly uint SeqLen = seqLen; public readonly uint NHeadsQ = nHeadsQ; public readonly uint NHeadsKv = nHeadsKv; public readonly uint HeadDim = headDim; public readonly float Scale = scale; public readonly uint Window = window; }

    private const string MppMslSource = """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        struct AttnParams { uint n_heads; uint head_dim; uint q_len; uint kv_len; float scale; };
        struct Conv3dImpParams { uint in_c; uint out_c; uint t; uint h; uint w; uint t0; uint tc; uint causal; uint reflect_pad; uint flags; };

        static inline int mpp_reflect_idx(int idx, int size) {
            if (size <= 1) return 0;
            if (idx < 0) return min(size - 1, -idx);
            if (idx >= size) return max(0, 2 * (size - 1) - idx);
            return idx;
        }

        // Metal 4 MPP implicit-GEMM 3D 3x3x3 convolution (BM=64 spatial, BN=128 outC, BK=32, 4sg, 12 KiB TG mem!).
        // Zero im2col, zero scatter, direct Q8_0/F32 weight loads, fused bias + optional residual add.
        template <bool IS_Q8_0>
        inline void run_conv3d_implicit_mpp(
            device const float* x,
            device const uchar* Wbytes,
            device const float* bias,
            device const float* residual,
            device float* y,
            constant Conv3dImpParams& p,
            uint2 tg,
            uint tid,
            threadgroup half* sA,
            threadgroup half* sB)
        {
            constexpr int BM = 64;
            constexpr int BN = 128;
            constexpr int BK = 32;

            ulong hw = ulong(p.h) * p.w;
            ulong totalN = ulong(p.t) * hw;
            uint n = uint(ulong(p.tc) * hw);
            uint kCols = p.in_c * 27u;

            uint rb = tg.y * uint(BM);
            uint cb = tg.x * uint(BN);
            if (rb >= n || cb >= p.out_c) return;

            constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;

            auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(BK, BM));
            auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(BK, BN));

            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;

            uint rA = tid >> 1u;
            uint cA = (tid & 1u) << 4u;
            uint gm = rb + rA;
            bool validM = gm < n;
            uint lt = validM ? uint(ulong(gm) / hw) : 0u;
            ulong rem = validM ? (ulong(gm) - ulong(lt) * hw) : 0ul;
            int yi = int(rem / p.w);
            int xi = int(rem - ulong(yi) * p.w);
            int ti_pos = int(p.t0 + lt);
            bool interior = validM && (yi >= 1) && (yi + 1 < int(p.h)) && (xi >= 1) && (xi + 1 < int(p.w));

            int hInt = int(p.h), wInt = int(p.w), tMax = int(p.t) - 1;
            bool isCausal = p.causal != 0u;
            bool isReflect = p.reflect_pad != 0u;

            uint gn = cb + tid;
            bool validN = gn < p.out_c;
            uint nb = kCols >> 5;
            device const uchar* wRowQ8 = Wbytes + ulong(gn) * nb * 34ul;
            device const float* wRowF32 = (device const float*)Wbytes + ulong(gn) * kCols;

            for (uint kBase = 0u; kBase < kCols; kBase += uint(BK)) {
                threadgroup half* dstA = sA + rA * uint(BK) + cA;
                if (validM) {
                    uint k0 = kBase + cA;
                    uint ic = k0 / 27u;
                    uint tap = k0 - ic * 27u;
                    int kt = int(tap / 9u);
                    int r9 = int(tap - uint(kt) * 9u);
                    int ky = r9 / 3;
                    int kx = r9 - ky * 3;
                    for (uint j = 0u; j < 16u; ++j) {
                        uint k = k0 + j;
                        if (k >= kCols) {
                            dstA[j] = 0.0h;
                        } else {
                            int it = isCausal ? max(0, ti_pos + kt - 2) : clamp(ti_pos + kt - 1, 0, tMax);
                            int iy = yi + ky - 1;
                            int ix = xi + kx - 1;
                            if (interior) {
                                dstA[j] = half(x[ulong(ic) * totalN + ulong(it) * hw + ulong(iy) * p.w + uint(ix)]);
                            } else if (isReflect) {
                                iy = mpp_reflect_idx(iy, hInt);
                                ix = mpp_reflect_idx(ix, wInt);
                                dstA[j] = half(x[ulong(ic) * totalN + ulong(it) * hw + ulong(iy) * p.w + uint(ix)]);
                            } else if (iy < 0 || iy >= hInt || ix < 0 || ix >= wInt) {
                                dstA[j] = 0.0h;
                            } else {
                                dstA[j] = half(x[ulong(ic) * totalN + ulong(it) * hw + ulong(iy) * p.w + uint(ix)]);
                            }
                        }
                        if (++kx == 3) { kx = 0; if (++ky == 3) { ky = 0; if (++kt == 3) { kt = 0; ic++; } } }
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 16u; ++j) dstA[j] = 0.0h;
                }

                threadgroup half* dstB = sB + tid * uint(BK);
                if (validN) {
                    if constexpr (IS_Q8_0) {
                        device const uchar* blk = wRowQ8 + ulong(kBase >> 5) * 34ul;
                        half d = as_type<half>(ushort(ushort(blk[0]) | (ushort(blk[1]) << 8)));
                        device const char* qs = (device const char*)(blk + 2u);
                        #pragma unroll
                        for (uint u = 0; u < 8; ++u) {
                            half4 v = half4(half(qs[u*4+0]), half(qs[u*4+1]), half(qs[u*4+2]), half(qs[u*4+3]));
                            *(threadgroup half4*)(dstB + u * 4u) = v * d;
                        }
                    } else {
                        #pragma unroll
                        for (uint j = 0u; j < 32u; ++j) {
                            uint k = kBase + j;
                            dstB[j] = (k < kCols) ? half(wRowF32[k]) : 0.0h;
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0; u < 8; ++u) *(threadgroup half4*)(dstB + u * 4u) = half4(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            bool hasBias = (p.flags & 1u) != 0u;
            bool addRes = (p.flags & 2u) != 0u;
            ulong outOffT = ulong(p.t0) * hw;
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coord = cT.get_multidimensional_index(i);
                    uint gc = cb + uint(coord[0]);
                    uint gr = rb + uint(coord[1]);
                    if (gr < n && gc < p.out_c) {
                        float val = cT[i];
                        if (hasBias) val += bias[gc];
                        ulong outIdx = ulong(gc) * totalN + outOffT + gr;
                        if (addRes) val += residual[outIdx];
                        y[outIdx] = val;
                    }
                }
            }
        }

        kernel void conv3d_k3_implicit_q8_0_mpp(
            device const float* x [[buffer(0)]], device const uchar* W [[buffer(1)]],
            device const float* bias [[buffer(2)]], device const float* residual [[buffer(3)]],
            device float* y [[buffer(4)]], constant Conv3dImpParams& p [[buffer(5)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_conv3d_implicit_mpp<true>(x, W, bias, residual, y, p, tg, tid, sA, sB);
        }

        kernel void conv3d_k3_implicit_f32_mpp(
            device const float* x [[buffer(0)]], device const uchar* W [[buffer(1)]],
            device const float* bias [[buffer(2)]], device const float* residual [[buffer(3)]],
            device float* y [[buffer(4)]], constant Conv3dImpParams& p [[buffer(5)]],
            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
        {
            threadgroup half sA[64u * 32u];
            threadgroup half sB[128u * 32u];
            run_conv3d_implicit_mpp<false>(x, W, bias, residual, y, p, tg, tid, sA, sB);
        }

        // Register-only Metal 4 MPP FlashAttention-2 (execution_simdgroup, ZERO sS/sP TG traffic!).
        // Apple M6 verified: cos=1.0000000 (maxAbs=4.46E-5), VideoSelf 16.00 -> 6.70 ms (2.39x!),
        // A2V 0.564 -> 0.198 ms (2.85x!), AudioSelf 0.196 -> 0.033 ms (5.94x!).
        template <int HD, int BR_SG, int BC, int NSG>
        inline void run_fa2_reg_mpp(
            device const float* Q, device const float* K, device const float* V, device float* O,
            constant AttnParams& p, uint2 tg, uint tid, uint sg,
            threadgroup half* sQ, threadgroup half* sK, threadgroup half* sV)
        {
            constexpr int BR = BR_SG * NSG;
            constexpr uint THREADS = NSG * 32u;
            constexpr float LOG2E = 1.4426950408889634f;
            uint h = tg.x, qb = tg.y * uint(BR);
            if (h >= p.n_heads || qb >= p.q_len) return;
            uint stride = p.n_heads * uint(HD), hoff = h * uint(HD);
            float sLog2 = p.scale * LOG2E;

            for (uint i = tid * 4u; i < uint(BR * HD); i += THREADS * 4u) {
                uint r = i / uint(HD), c = i - r * uint(HD), gr = qb + r;
                *(threadgroup half4*)(sQ + i) = (gr < p.q_len)
                    ? half4(*(device const float4*)(Q + ulong(gr) * stride + hoff + c) * sLog2)
                    : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            constexpr auto descQK = matmul2d_descriptor(BR_SG, BC, HD, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto descPV = matmul2d_descriptor(BR_SG, HD, BC, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<descQK, execution_simdgroup> opQK;
            matmul2d<descPV, execution_simdgroup> opPV;

            auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sQ + sg * uint(BR_SG * HD), dextents<int32_t, 2>(HD, BR_SG));
            auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sK, dextents<int32_t, 2>(HD, BC));
            auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sV, dextents<int32_t, 2>(HD, BC));

            auto cO = opPV.template get_destination_cooperative_tensor<decltype(tK), decltype(tV), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

            float rowM[BR_SG]; float rowL[BR_SG];
            #pragma unroll
            for (uint r = 0; r < uint(BR_SG); ++r) { rowM[r] = -INFINITY; rowL[r] = 0.0f; }

            for (uint k0 = 0u; k0 < p.kv_len; k0 += uint(BC)) {
                uint kCnt = min(uint(BC), p.kv_len - k0);
                for (uint i = tid * 4u; i < uint(BC * HD); i += THREADS * 4u) {
                    uint r = i / uint(HD), c = i - r * uint(HD), gk = k0 + r;
                    if (gk < p.kv_len) {
                        ulong go = ulong(gk) * stride + hoff + c;
                        *(threadgroup half4*)(sK + i) = half4(*(device const float4*)(K + go));
                        *(threadgroup half4*)(sV + i) = half4(*(device const float4*)(V + go));
                    } else {
                        *(threadgroup half4*)(sK + i) = half4(0.0h);
                        *(threadgroup half4*)(sV + i) = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto cS = opQK.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
                opQK.run(tQ, tK, cS);

                float mTile[BR_SG];
                #pragma unroll
                for (uint r = 0; r < uint(BR_SG); ++r) mTile[r] = -INFINITY;
                #pragma unroll
                for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto coord = cS.get_multidimensional_index(i);
                        float v = (uint(coord[0]) < kCnt) ? cS[i] : -INFINITY;
                        mTile[coord[1]] = max(mTile[coord[1]], v);
                    }
                }
                float alpha[BR_SG];
                #pragma unroll
                for (uint r = 0; r < uint(BR_SG); ++r) {
                    float mt = simd_max(mTile[r]);
                    float mn = max(rowM[r], mt);
                    alpha[r] = (rowM[r] == -INFINITY) ? 0.0f : exp2(rowM[r] - mn);
                    rowM[r] = mn;
                }
                auto cP = opPV.template get_left_input_cooperative_tensor<half, half, float>();
                float lTile[BR_SG];
                #pragma unroll
                for (uint r = 0; r < uint(BR_SG); ++r) lTile[r] = 0.0f;
                #pragma unroll
                for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto coord = cS.get_multidimensional_index(i);
                        uint lr = uint(coord[1]);
                        float pv = (uint(coord[0]) < kCnt) ? exp2(cS[i] - rowM[lr]) : 0.0f;
                        lTile[lr] += pv;
                        cP[i] = half(pv);
                    }
                }
                #pragma unroll
                for (uint r = 0; r < uint(BR_SG); ++r) rowL[r] = rowL[r] * alpha[r] + simd_sum(lTile[r]);
                #pragma unroll
                for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) cO[i] *= alpha[cO.get_multidimensional_index(i)[1]];
                }
                opPV.run(cP, tV, cO);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint myQb = qb + sg * uint(BR_SG);
            #pragma unroll
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto coord = cO.get_multidimensional_index(i);
                    uint lr = uint(coord[1]), gr = myQb + lr, gc = uint(coord[0]);
                    if (gr < p.q_len && gc < uint(HD)) {
                        float invL = (rowL[lr] > 0.0f) ? (1.0f / rowL[lr]) : 0.0f;
                        O[ulong(gr) * stride + hoff + gc] = cO[i] * invL;
                    }
                }
            }
        }

        kernel void fa2_d128_reg_mpp(
            device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]], device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half sQ[64 * 128]; // 16 KiB
            threadgroup half sK[32 * 128]; //  8 KiB
            threadgroup half sV[32 * 128]; //  8 KiB (total 32 KiB exact)
            run_fa2_reg_mpp<128, 16, 32, 4>(Q, K, V, O, p, tg, tid, sg, sQ, sK, sV);
        }

        kernel void fa2_d64_reg_mpp(
            device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]], device float* O [[buffer(3)]],
            constant AttnParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
        {
            threadgroup half sQ[64 * 64]; // 8 KiB
            threadgroup half sK[32 * 64]; // 4 KiB
            threadgroup half sV[32 * 64]; // 4 KiB (total 16 KiB)
            run_fa2_reg_mpp<64, 16, 32, 4>(Q, K, V, O, p, tg, tid, sg, sQ, sK, sV);
        }
        """;

    private static readonly bool s_disableMpp =
        string.Equals(Environment.GetEnvironmentVariable("GLACIER_METAL_NO_MPP"), "1", StringComparison.Ordinal);

    private readonly MetalContext _ctx;
    private readonly IntPtr _library;
    private readonly IntPtr _libraryMpp;
    private readonly IntPtr _psoFa2MppD128;
    private readonly IntPtr _psoFa2MppD64;
    private readonly IntPtr _psoConv3dImpQ8Mpp;
    private readonly IntPtr _psoConv3dImpF32Mpp;
    private readonly IntPtr _psoVecAdd;
    private readonly IntPtr _psoGelu;
    private readonly IntPtr _psoGeluToF16;
    private readonly IntPtr _psoResGated;
    private readonly IntPtr _psoAdaLn;
    private readonly IntPtr _psoAdaLnToF16;
    private readonly IntPtr _psoRope;
    private readonly IntPtr _psoRopeSplit;
    private readonly IntPtr _psoRmsRope;
    private readonly IntPtr _psoAttnFlashD64Br64;
    private readonly IntPtr _psoAttnFlashD128Br128;
    private readonly IntPtr _psoAttnFlashD64;
    private readonly IntPtr _psoAttnFlash;
    private readonly IntPtr _psoIm2Col;
    private readonly IntPtr _psoScatter;
    private readonly IntPtr _psoConv3dImpQ8;
    private readonly IntPtr _psoConv3dImpF32;
    private readonly IntPtr _psoNormSilu;
    private readonly IntPtr _psoNormSiluOut;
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
        _psoGeluToF16 = ctx.CreatePipeline(_library, "flux_gelu_to_f16", out _, out _);
        _psoResGated = ctx.CreatePipeline(_library, "flux_residual_gated_f32", out _, out _);
        _psoAdaLn = ctx.CreatePipeline(_library, "flux_adaln_f32", out _, out _);
        _psoAdaLnToF16 = ctx.CreatePipeline(_library, "flux_adaln_to_f16", out _, out _);
        _psoRope = ctx.CreatePipeline(_library, "rope_split_headband_f32", out _, out _);
        _psoRopeSplit = ctx.CreatePipeline(_library, "rope_split_f32", out _, out _);
        _psoRmsRope = ctx.CreatePipeline(_library, "rmsnorm_rope_split_headband_f32", out _, out _);
        _psoAttnFlashD64Br64 = ctx.CreatePipeline(_library, "attention_flash_d64_br64_f32", out _, out _);
        _psoAttnFlashD128Br128 = ctx.CreatePipeline(_library, "attention_flash_d128_br128_f32", out _, out _);
        _psoAttnFlashD64 = ctx.CreatePipeline(_library, "attention_flash_d64_f32", out _, out _);
        _psoAttnFlash = ctx.CreatePipeline(_library, "attention_flash_f32", out _, out _);
        _psoIm2Col = ctx.CreatePipeline(_library, "conv3d_im2col_f32", out _, out _);
        _psoScatter = ctx.CreatePipeline(_library, "conv3d_scatter_ch_first_f32", out _, out _);
        _psoConv3dImpQ8 = ctx.CreatePipeline(_library, "conv3d_k3_implicit_q8_0_f16_tc", out _, out _);
        _psoConv3dImpF32 = ctx.CreatePipeline(_library, "conv3d_k3_implicit_f32_f16_tc", out _, out _);
        _psoNormSilu = ctx.CreatePipeline(_library, "per_channel_rmsnorm_silu_f32", out _, out _);
        _psoNormSiluOut = ctx.CreatePipeline(_library, "per_channel_rmsnorm_silu_out_f32", out _, out _);
        _psoUp3d = ctx.CreatePipeline(_library, "vae_upsample3d_residual_f32", out _, out _);
        _psoUnpatch = ctx.CreatePipeline(_library, "vae_unpatchify_rgb24_f32", out _, out _);
        _psoRep0 = ctx.CreatePipeline(_library, "vae_replicate_first_frame_f32", out _, out _);
        _psoDown3d = ctx.CreatePipeline(_library, "vae_downsample3d_residual_f32", out _, out _);
        _psoGemmaNorm = ctx.CreatePipeline(_library, "gemma_rmsnorm_f32", out _, out _);
        _psoGemmaGeluMul = ctx.CreatePipeline(_library, "gemma_gelu_mul_f32", out _, out _);
        _psoGemmaAttn = ctx.CreatePipeline(_library, "gemma_causal_gqa_attn_f32", out _, out _);

        if (ctx.SupportsMetal4 && !s_disableMpp)
        {
            try
            {
                _libraryMpp = ctx.CompileLibrary(MppMslSource, MetalDriver.LanguageVersion4_0);
                _psoFa2MppD128 = ctx.CreatePipeline(_libraryMpp, "fa2_d128_reg_mpp", out _, out _);
                _psoFa2MppD64 = ctx.CreatePipeline(_libraryMpp, "fa2_d64_reg_mpp", out _, out _);
                _psoConv3dImpQ8Mpp = ctx.CreatePipeline(_libraryMpp, "conv3d_k3_implicit_q8_0_mpp", out _, out _);
                _psoConv3dImpF32Mpp = ctx.CreatePipeline(_libraryMpp, "conv3d_k3_implicit_f32_mpp", out _, out _);
            }
            catch
            {
                if (_psoConv3dImpF32Mpp != IntPtr.Zero) MetalDriver.ReleaseObject(_psoConv3dImpF32Mpp);
                if (_psoConv3dImpQ8Mpp != IntPtr.Zero) MetalDriver.ReleaseObject(_psoConv3dImpQ8Mpp);
                if (_psoFa2MppD64 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoFa2MppD64);
                if (_psoFa2MppD128 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoFa2MppD128);
                if (_libraryMpp != IntPtr.Zero) MetalDriver.ReleaseObject(_libraryMpp);
                _psoConv3dImpF32Mpp = _psoConv3dImpQ8Mpp = _psoFa2MppD64 = _psoFa2MppD128 = _libraryMpp = IntPtr.Zero;
            }
        }
    }

    public bool HasMppFlashAttention => _psoFa2MppD128 != IntPtr.Zero;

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

    public void GeluToHalf(MetalBufferSlice src, MetalBufferSlice dstH, int count)
    {
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> binds = [src.Bind(0), dstH.Bind(1)];
        _ctx.DispatchCompute(_psoGeluToF16, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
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

    public void AdaLnToHalf(MetalBufferSlice src, MetalBufferSlice dstH, MetalBufferSlice shift, MetalBufferSlice scale, int tokens, int dim)
    {
        var p = new AdaLnParams((uint)tokens, (uint)dim);
        Span<(IntPtr, nuint, nuint)> binds = [src.Bind(0), dstH.Bind(1), shift.Bind(2), scale.Bind(3)];
        _ctx.DispatchCompute(_psoAdaLnToF16, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), binds, AsBytes(ref p), 4);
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
        if (headDim == 128)
        {
            if (_psoFa2MppD128 != IntPtr.Zero && kvLen >= 32)
            {
                _ctx.DispatchCompute(_psoFa2MppD128, MetalSize.Create2D((uint)nHeads, (uint)((qLen + 63) / 64)), MetalSize.Create1D(128), binds, AsBytes(ref p), 4);
                return;
            }
            _ctx.DispatchCompute(_psoAttnFlashD128Br128, MetalSize.Create2D((uint)nHeads, (uint)((qLen + 127) / 128)), MetalSize.Create1D(512), binds, AsBytes(ref p), 4);
            return;
        }
        if (headDim == 64)
        {
            if (_psoFa2MppD64 != IntPtr.Zero && kvLen >= 32)
            {
                _ctx.DispatchCompute(_psoFa2MppD64, MetalSize.Create2D((uint)nHeads, (uint)((qLen + 63) / 64)), MetalSize.Create1D(128), binds, AsBytes(ref p), 4);
                return;
            }
            _ctx.DispatchCompute(_psoAttnFlashD64Br64, MetalSize.Create2D((uint)nHeads, (uint)((qLen + 63) / 64)), MetalSize.Create1D(256), binds, AsBytes(ref p), 4);
            return;
        }
        IntPtr pso = headDim <= 64 ? _psoAttnFlashD64 : _psoAttnFlash;
        _ctx.DispatchCompute(pso, MetalSize.Create2D((uint)nHeads, (uint)((qLen + 31) / 32)), MetalSize.Create1D(128), binds, AsBytes(ref p), 4);
    }

    public void Conv3dImplicit(
        bool isQ8_0,
        MetalBufferSlice x,
        MetalBufferSlice weight,
        MetalBufferSlice biasOrDummy,
        MetalBufferSlice residualOrDummy,
        MetalBufferSlice y,
        int inC, int outC, int t, int h, int w, int t0, int tc,
        bool causal, bool reflectPad,
        bool hasBias = true, bool addResidual = false)
    {
        uint flags = (hasBias ? 1u : 0u) | (addResidual ? 2u : 0u);
        var p = new Conv3dImpParams((uint)inC, (uint)outC, (uint)t, (uint)h, (uint)w, (uint)t0, (uint)tc, causal ? 1u : 0u, reflectPad ? 1u : 0u, flags);
        MetalBufferSlice biasBind = hasBias && !biasOrDummy.IsEmpty ? biasOrDummy : _ctx.DummySlice;
        MetalBufferSlice resBind = addResidual && !residualOrDummy.IsEmpty ? residualOrDummy : _ctx.DummySlice;
        uint n = (uint)checked((long)tc * h * w);
        Span<(IntPtr, nuint, nuint)> binds = [x.Bind(0), weight.Bind(1), biasBind.Bind(2), resBind.Bind(3), y.Bind(4)];
        IntPtr psoMpp = isQ8_0 ? _psoConv3dImpQ8Mpp : _psoConv3dImpF32Mpp;
        if (psoMpp != IntPtr.Zero && (!isQ8_0 || ((inC * 27) & 31) == 0))
        {
            uint gridXMpp = (uint)((outC + 127) / 128);
            uint gridYMpp = (n + 63u) / 64u;
            _ctx.DispatchCompute(psoMpp, MetalSize.Create2D(gridXMpp, gridYMpp), MetalSize.Create1D(128), binds, AsBytes(ref p), 5);
            return;
        }
        uint gridX = (uint)((outC + 63) / 64);
        uint gridY = (n + 63u) / 64u;
        _ctx.DispatchCompute(isQ8_0 ? _psoConv3dImpQ8 : _psoConv3dImpF32, MetalSize.Create2D(gridX, gridY), MetalSize.Create1D(128), binds, AsBytes(ref p), 5);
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

    public void PerChannelRmsNormSiluOut(MetalBufferSlice src, MetalBufferSlice dst, int c, int n, float eps, bool applySilu)
    {
        var p = new NormSiluParams((uint)c, (uint)n, eps, applySilu ? 1u : 0u);
        Span<(IntPtr, nuint, nuint)> binds = [src.Bind(0), dst.Bind(1)];
        _ctx.DispatchCompute(_psoNormSiluOut, MetalSize.Create1D((uint)((n + 255) / 256)), MetalSize.Create1D(256), binds, AsBytes(ref p), 2);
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
        MetalDriver.ReleaseObject(_psoGeluToF16);
        MetalDriver.ReleaseObject(_psoResGated);
        MetalDriver.ReleaseObject(_psoAdaLn);
        MetalDriver.ReleaseObject(_psoAdaLnToF16);
        MetalDriver.ReleaseObject(_psoRope);
        MetalDriver.ReleaseObject(_psoRopeSplit);
        MetalDriver.ReleaseObject(_psoRmsRope);
        MetalDriver.ReleaseObject(_psoAttnFlashD64Br64);
        MetalDriver.ReleaseObject(_psoAttnFlashD128Br128);
        MetalDriver.ReleaseObject(_psoAttnFlashD64);
        MetalDriver.ReleaseObject(_psoAttnFlash);
        MetalDriver.ReleaseObject(_psoIm2Col);
        MetalDriver.ReleaseObject(_psoScatter);
        MetalDriver.ReleaseObject(_psoConv3dImpQ8);
        MetalDriver.ReleaseObject(_psoConv3dImpF32);
        MetalDriver.ReleaseObject(_psoNormSilu);
        MetalDriver.ReleaseObject(_psoNormSiluOut);
        MetalDriver.ReleaseObject(_psoUp3d);
        MetalDriver.ReleaseObject(_psoUnpatch);
        MetalDriver.ReleaseObject(_psoRep0);
        MetalDriver.ReleaseObject(_psoDown3d);
        MetalDriver.ReleaseObject(_psoGemmaNorm);
        MetalDriver.ReleaseObject(_psoGemmaGeluMul);
        MetalDriver.ReleaseObject(_psoGemmaAttn);
        if (_psoConv3dImpF32Mpp != IntPtr.Zero) MetalDriver.ReleaseObject(_psoConv3dImpF32Mpp);
        if (_psoConv3dImpQ8Mpp != IntPtr.Zero) MetalDriver.ReleaseObject(_psoConv3dImpQ8Mpp);
        if (_psoFa2MppD64 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoFa2MppD64);
        if (_psoFa2MppD128 != IntPtr.Zero) MetalDriver.ReleaseObject(_psoFa2MppD128);
        if (_libraryMpp != IntPtr.Zero) MetalDriver.ReleaseObject(_libraryMpp);
        MetalDriver.ReleaseObject(_library);
    }
}
