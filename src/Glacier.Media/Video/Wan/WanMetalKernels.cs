namespace Glacier.Media.Video.Wan;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Inference.Gpu;

/// <summary>
/// Runtime-compiled Apple Silicon Metal 3/4 MSL kernel suite for native .NET 10 Wan 2.1
/// (<see cref="WanInfiniteTalkDiT"/>, <see cref="WanAudioDiT"/>, <see cref="Wan3DVaeDecoder"/>,
/// and <see cref="Wan3DVaeEncoder"/>). All threadgroup allocations stay strictly &lt;= 32 KiB.
/// Zero Apple dylibs are loaded on Windows or Linux.
/// </summary>
internal sealed unsafe class WanMetalKernels : IDisposable
{
    private const string MslSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        struct ElemParams { uint count; };
        struct NormParams { uint num_tokens; uint dim; float eps; };
        struct ResGatedParams { uint total; uint dim; };
        struct Rope3dParams { uint num_tokens; uint n_heads; uint head_dim; float eps; };
        struct Rope1dParams { uint num_tokens; uint n_heads; uint head_dim; uint pos_len; float base_theta; };
        struct RefMapParams { uint total_tokens; uint ref_len; uint n_heads; uint head_dim; uint class_num; float scale; };
        struct LRoPEParams { uint seq_len; float h1_min; float h1_max; float h2_min; float h2_max; float bak_pos; };
        struct SpargeMeanParams { uint n_heads; uint seq_len; uint head_dim; uint block_size; };
        struct SpargeMaskParams { uint n_heads; uint n_q_blk; uint n_k_blk; uint words_per_row; uint head_dim; float scale; float tau; int local_radius; };
        struct AttnBiParams { uint n_heads; uint head_dim; uint seq_len; float scale; uint use_mask; uint n_k_blk; uint words_per_row; };
        struct AttnCrossParams { uint n_heads; uint head_dim; uint q_len; uint kv_len; uint num_batches; float scale; };
        struct Conv2d3Params { uint in_c; uint out_c; uint h; uint w; uint has_bias; };
        struct Conv2d1Params { uint in_c; uint out_c; uint spatial; uint has_bias; };
        struct RmsSiluParams { uint c; uint spatial; uint apply_silu; };
        struct SpatialAttnParams { uint spatial; uint channels; float scale; };
        struct UpsampleParams { uint c; uint in_h; uint in_w; };
        struct ClampRgbParams { uint h; uint w; };
        struct LayoutParams { uint c; uint spatial; };
        struct Conv3dTapParams { uint in_c; uint out_c; uint h; uint w; uint flags; };

        kernel void wan_zero_f32(
            device float* dst [[buffer(0)]],
            constant ElemParams& p [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) dst[gid] = 0.0f;
        }

        kernel void wan_vec_add_f32(
            device float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            constant ElemParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) a[gid] += b[gid];
        }

        kernel void wan_f32_to_f16(
            device const float* src [[buffer(0)]],
            device half* dst [[buffer(1)]],
            constant ElemParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) dst[gid] = half(clamp(src[gid], -65504.0f, 65504.0f));
        }

        kernel void wan_gelu_f32(
            device float* x [[buffer(0)]],
            constant ElemParams& p [[buffer(1)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) {
                float v = x[gid];
                float arg = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
                x[gid] = 0.5f * v * (1.0f + tanh(arg));
            }
        }

        kernel void wan_gelu_to_f16(
            device const float* x [[buffer(0)]],
            device half* dstH [[buffer(1)]],
            constant ElemParams& p [[buffer(2)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.count) {
                float v = x[gid];
                float arg = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
                dstH[gid] = half(clamp(0.5f * v * (1.0f + tanh(arg)), -65504.0f, 65504.0f));
            }
        }

        kernel void wan_residual_gated_f32(
            device float* residual [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device const float* gate [[buffer(2)]],
            constant ResGatedParams& p [[buffer(3)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid < p.total)
                residual[gid] += x[gid] * gate[gid % p.dim];
        }

        kernel void wan_adaln_f32(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const float* shift [[buffer(2)]],
            device const float* scale [[buffer(3)]],
            constant NormParams& p [[buffer(4)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint base = tok * p.dim;
            float sum = 0.0f, sq = 0.0f;
            for (uint i = tid; i < p.dim; i += tcount) {
                float v = src[base + i];
                sum += v; sq += v * v;
            }
            sum = simd_sum(sum); sq = simd_sum(sq);
            threadgroup float s0[4]; threadgroup float s1[4];
            uint sg = tid >> 5, lane = tid & 31;
            if (lane == 0) { s0[sg] = sum; s1[sg] = sq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = s0[0] + s0[1] + s0[2] + s0[3];
            float totSq = s1[0] + s1[1] + s1[2] + s1[3];
            float mean = tot / float(p.dim);
            float inv = rsqrt(max(0.0f, (totSq / float(p.dim)) - mean * mean) + p.eps);
            for (uint i = tid; i < p.dim; i += tcount)
                dst[base + i] = ((src[base + i] - mean) * inv) * (1.0f + scale[i]) + shift[i];
        }

        kernel void wan_adaln_to_f16(
            device const float* src [[buffer(0)]],
            device half* dstH [[buffer(1)]],
            device const float* shift [[buffer(2)]],
            device const float* scale [[buffer(3)]],
            constant NormParams& p [[buffer(4)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint base = tok * p.dim;
            float sum = 0.0f, sq = 0.0f;
            for (uint i = tid; i < p.dim; i += tcount) {
                float v = src[base + i];
                sum += v; sq += v * v;
            }
            sum = simd_sum(sum); sq = simd_sum(sq);
            threadgroup float s0[4]; threadgroup float s1[4];
            uint sg = tid >> 5, lane = tid & 31;
            if (lane == 0) { s0[sg] = sum; s1[sg] = sq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = s0[0] + s0[1] + s0[2] + s0[3];
            float totSq = s1[0] + s1[1] + s1[2] + s1[3];
            float mean = tot / float(p.dim);
            float inv = rsqrt(max(0.0f, (totSq / float(p.dim)) - mean * mean) + p.eps);
            for (uint i = tid; i < p.dim; i += tcount) {
                float y = ((src[base + i] - mean) * inv) * (1.0f + scale[i]) + shift[i];
                dstH[base + i] = half(clamp(y, -65504.0f, 65504.0f));
            }
        }

        kernel void wan_layer_norm_affine_f32(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const float* w [[buffer(2)]],
            device const float* b [[buffer(3)]],
            constant NormParams& p [[buffer(4)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint base = tok * p.dim;
            float sum = 0.0f, sq = 0.0f;
            for (uint i = tid; i < p.dim; i += tcount) {
                float v = src[base + i];
                sum += v; sq += v * v;
            }
            sum = simd_sum(sum); sq = simd_sum(sq);
            threadgroup float s0[4]; threadgroup float s1[4];
            uint sg = tid >> 5, lane = tid & 31;
            if (lane == 0) { s0[sg] = sum; s1[sg] = sq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = s0[0] + s0[1] + s0[2] + s0[3];
            float totSq = s1[0] + s1[1] + s1[2] + s1[3];
            float mean = tot / float(p.dim);
            float inv = rsqrt(max(0.0f, (totSq / float(p.dim)) - mean * mean) + p.eps);
            for (uint i = tid; i < p.dim; i += tcount)
                dst[base + i] = ((src[base + i] - mean) * inv) * w[i] + b[i];
        }

        kernel void wan_rms_norm_f32(
            device float* data [[buffer(0)]],
            device const float* weight [[buffer(1)]],
            constant NormParams& p [[buffer(2)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint base = tok * p.dim;
            float sq = 0.0f;
            for (uint i = tid; i < p.dim; i += tcount) {
                float v = data[base + i];
                sq += v * v;
            }
            sq = simd_sum(sq);
            threadgroup float s1[4];
            uint sg = tid >> 5, lane = tid & 31;
            if (lane == 0) s1[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float totSq = s1[0] + s1[1] + s1[2] + s1[3];
            float inv = rsqrt(totSq / float(p.dim) + p.eps);
            for (uint i = tid; i < p.dim; i += tcount)
                data[base + i] = data[base + i] * inv * weight[i];
        }

        // Fused token-level RMSNorm (across dim = n_heads * head_dim) + Wan 3D interleaved RoPE -> FP16
        kernel void wan_rmsnorm_rope3d_f16(
            device const float* src [[buffer(0)]],
            device const float* weight [[buffer(1)]],
            device const float* rcos [[buffer(2)]],
            device const float* rsin [[buffer(3)]],
            device half* dstH [[buffer(4)]],
            constant Rope3dParams& p [[buffer(5)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint dim = p.n_heads * p.head_dim;
            uint base = tok * dim;
            float sq = 0.0f;
            for (uint i = tid; i < dim; i += tcount) {
                float v = src[base + i];
                sq += v * v;
            }
            sq = simd_sum(sq);
            threadgroup float s1[4];
            uint sg = tid >> 5, lane = tid & 31;
            if (lane == 0) s1[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float totSq = s1[0] + s1[1] + s1[2] + s1[3];
            float inv = rsqrt(totSq / float(dim) + p.eps);

            uint halfD = p.head_dim >> 1;
            uint pairs = p.n_heads * halfD;
            uint cOff = tok * halfD;
            for (uint idx = tid; idx < pairs; idx += tcount) {
                uint h = idx / halfD;
                uint pr = idx - h * halfD;
                uint d0 = h * p.head_dim + (pr << 1);
                float x0 = src[base + d0] * inv * weight[d0];
                float x1 = src[base + d0 + 1u] * inv * weight[d0 + 1u];
                float c = rcos[cOff + pr];
                float s = rsin[cOff + pr];
                dstH[base + d0] = half(clamp(x0 * c - x1 * s, -65504.0f, 65504.0f));
                dstH[base + d0 + 1u] = half(clamp(x0 * s + x1 * c, -65504.0f, 65504.0f));
            }
        }

        kernel void wan_rmsnorm_rope3d_f32(
            device const float* src [[buffer(0)]],
            device const float* weight [[buffer(1)]],
            device const float* rcos [[buffer(2)]],
            device const float* rsin [[buffer(3)]],
            device float* dst [[buffer(4)]],
            constant Rope3dParams& p [[buffer(5)]],
            uint tok [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (tok >= p.num_tokens) return;
            uint dim = p.n_heads * p.head_dim;
            uint base = tok * dim;
            float sq = 0.0f;
            for (uint i = tid; i < dim; i += tcount) {
                float v = src[base + i];
                sq += v * v;
            }
            sq = simd_sum(sq);
            threadgroup float s1[4];
            uint sg = tid >> 5, lane = tid & 31;
            if (lane == 0) s1[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float totSq = s1[0] + s1[1] + s1[2] + s1[3];
            float inv = rsqrt(totSq / float(dim) + p.eps);

            uint halfD = p.head_dim >> 1;
            uint pairs = p.n_heads * halfD;
            uint cOff = tok * halfD;
            for (uint idx = tid; idx < pairs; idx += tcount) {
                uint h = idx / halfD;
                uint pr = idx - h * halfD;
                uint d0 = h * p.head_dim + (pr << 1);
                float x0 = src[base + d0] * inv * weight[d0];
                float x1 = src[base + d0 + 1u] * inv * weight[d0 + 1u];
                float c = rcos[cOff + pr];
                float s = rsin[cOff + pr];
                dst[base + d0] = x0 * c - x1 * s;
                dst[base + d0 + 1u] = x0 * s + x1 * c;
            }
        }

        // Exact match to Apply1DRoPEInPlace (interleaved adjacent pairs, baseTheta = 10000.0)
        kernel void wan_rope_1d_positions_f32(
            device float* data [[buffer(0)]],
            device const float* pos [[buffer(1)]],
            constant Rope1dParams& p [[buffer(2)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint2 tcount2 [[threads_per_threadgroup]])
        {
            uint t = tg.x;
            uint h = tg.y;
            uint tcount = tcount2.x;
            if (t >= p.num_tokens || h >= p.n_heads) return;
            uint halfD = p.head_dim >> 1;
            float pv = pos[t % p.pos_len];
            uint baseOff = (t * p.n_heads + h) * p.head_dim;
            for (uint j = tid; j < halfD; j += tcount) {
                float invFreq = pow(p.base_theta, -(2.0f * float(j)) / float(p.head_dim));
                float ang = pv * invFreq;
                float c = cos(ang), s = sin(ang);
                uint idx = baseOff + (j << 1);
                float x0 = data[idx], x1 = data[idx + 1u];
                data[idx] = x0 * c - x1 * s;
                data[idx + 1u] = x1 * c + x0 * s;
            }
        }

        // Online-softmax InfiniteTalk reference attention map [classNum, totalTokens]
        kernel void wan_ref_attn_map_f16(
            device const half* Q [[buffer(0)]],
            device const half* K [[buffer(1)]],
            device const float* refMasks [[buffer(2)]],
            device const float* invSums [[buffer(3)]],
            device float* outMap [[buffer(4)]],
            constant RefMapParams& p [[buffer(5)]],
            uint qt [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (qt >= p.total_tokens) return;
            uint dim = p.n_heads * p.head_dim;
            float invH = 1.0f / float(p.n_heads);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

            for (uint h = 0u; h < p.n_heads; ++h) {
                uint qOff = qt * dim + h * p.head_dim;
                float m = -INFINITY;
                float l = 0.0f;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;

                for (uint r = tid; r < p.ref_len; r += tcount) {
                    uint kOff = r * dim + h * p.head_dim;
                    float dot = 0.0f;
                    for (uint d = 0u; d < p.head_dim; ++d)
                        dot += float(Q[qOff + d]) * float(K[kOff + d]);
                    float s = dot * p.scale;
                    float mNew = max(m, s);
                    float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
                    float e = exp(s - mNew);
                    l = l * alpha + e;
                    c0 = c0 * alpha + e * refMasks[r];
                    if (p.class_num > 1u) c1 = c1 * alpha + e * refMasks[p.ref_len + r];
                    if (p.class_num > 2u) c2 = c2 * alpha + e * refMasks[2u * p.ref_len + r];
                    m = mNew;
                }

                threadgroup float sM[4];
                threadgroup float sL[4];
                threadgroup float sC0[4];
                threadgroup float sC1[4];
                threadgroup float sC2[4];
                float mLocal = simd_max(m);
                uint sg = tid >> 5, lane = tid & 31;
                if (lane == 0) sM[sg] = mLocal;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float gMax = max(max(sM[0], sM[1]), max(sM[2], sM[3]));
                float w = (m == -INFINITY) ? 0.0f : exp(m - gMax);
                float lW = simd_sum(l * w);
                float c0W = simd_sum(c0 * w);
                float c1W = simd_sum(c1 * w);
                float c2W = simd_sum(c2 * w);
                if (lane == 0) { sL[sg] = lW; sC0[sg] = c0W; sC1[sg] = c1W; sC2[sg] = c2W; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float gL = sL[0] + sL[1] + sL[2] + sL[3];
                    float invE = gL > 0.0f ? (1.0f / gL) : 0.0f;
                    acc0 += (sC0[0] + sC0[1] + sC0[2] + sC0[3]) * invE * invSums[0] * invH;
                    if (p.class_num > 1u) acc1 += (sC1[0] + sC1[1] + sC1[2] + sC1[3]) * invE * invSums[1] * invH;
                    if (p.class_num > 2u) acc2 += (sC2[0] + sC2[1] + sC2[2] + sC2[3]) * invE * invSums[2] * invH;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                outMap[qt] = acc0;
                if (p.class_num > 1u) outMap[p.total_tokens + qt] = acc1;
                if (p.class_num > 2u) outMap[2u * p.total_tokens + qt] = acc2;
            }
        }

        // Single-TG in-UMA L-RoPE position calculation matching ComputeLRoPEPositionsCpu
        kernel void wan_lrope_pos_from_map(
            device const float* attnMap [[buffer(0)]],
            device float* outPos [[buffer(1)]],
            constant LRoPEParams& p [[buffer(2)]],
            uint tid [[thread_index_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            float mn0 = INFINITY, mx0 = -INFINITY;
            float mn1 = INFINITY, mx1 = -INFINITY;
            for (uint i = tid; i < p.seq_len; i += tcount) {
                float v0 = attnMap[i];
                float v1 = attnMap[p.seq_len + i];
                mn0 = min(mn0, v0); mx0 = max(mx0, v0);
                mn1 = min(mn1, v1); mx1 = max(mx1, v1);
            }
            mn0 = simd_min(mn0); mx0 = simd_max(mx0);
            mn1 = simd_min(mn1); mx1 = simd_max(mx1);
            threadgroup float sMn0[8], sMx0[8], sMn1[8], sMx1[8];
            uint sg = tid >> 5, lane = tid & 31;
            uint nSg = (tcount + 31u) >> 5;
            if (lane == 0) { sMn0[sg] = mn0; sMx0[sg] = mx0; sMn1[sg] = mn1; sMx1[sg] = mx1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                for (uint k = 1u; k < nSg; ++k) {
                    sMn0[0] = min(sMn0[0], sMn0[k]); sMx0[0] = max(sMx0[0], sMx0[k]);
                    sMn1[0] = min(sMn1[0], sMn1[k]); sMx1[0] = max(sMx1[0], sMx1[k]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gMin0 = sMn0[0], gMin1 = sMn1[0];
            float inv0 = (p.h1_max - p.h1_min) / (sMx0[0] - gMin0 + 1e-8f);
            float inv1 = (p.h2_max - p.h2_min) / (sMx1[0] - gMin1 + 1e-8f);
            for (uint i = tid; i < p.seq_len; i += tcount) {
                float m0 = attnMap[i];
                float m1 = attnMap[p.seq_len + i];
                float m2 = attnMap[2u * p.seq_len + i];
                uint best = 0u; float bv = m0;
                if (m1 > bv) { best = 1u; bv = m1; }
                if (m2 > bv) { best = 2u; }
                outPos[i] = (best == 0u) ? ((m0 - gMin0) * inv0 + p.h1_min)
                          : (best == 1u) ? ((m1 - gMin1) * inv1 + p.h2_min)
                          : p.bak_pos;
            }
        }

        // SpargeAttn tile means [n_heads, n_blk, head_dim]
        kernel void wan_sparge_block_means_f16(
            device const half* X [[buffer(0)]],
            device float* means [[buffer(1)]],
            constant SpargeMeanParams& p [[buffer(2)]],
            uint3 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            uint blk = tg.x, h = tg.y;
            uint start = blk * p.block_size;
            uint end = min(start + p.block_size, p.seq_len);
            if (start >= p.seq_len || h >= p.n_heads) return;
            float inv = 1.0f / float(end - start);
            uint stride = p.n_heads * p.head_dim;
            uint nBlk = (p.seq_len + p.block_size - 1u) / p.block_size;
            uint outBase = (h * nBlk + blk) * p.head_dim;
            for (uint d = tid; d < p.head_dim; d += 128u) {
                float s = 0.0f;
                for (uint t = start; t < end; ++t)
                    s += float(X[ulong(t) * stride + h * p.head_dim + d]);
                means[outBase + d] = s * inv;
            }
        }

        // Single-pass SpargeAttn tile mask builder (threadgroup float sScores[1024] = 4 KiB)
        kernel void wan_sparge_build_tile_mask_f32(
            device const float* qMeans [[buffer(0)]],
            device const float* kMeans [[buffer(1)]],
            device uint* mask [[buffer(2)]],
            constant SpargeMaskParams& p [[buffer(3)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]])
        {
            uint qb = tg.x, h = tg.y;
            if (qb >= p.n_q_blk || h >= p.n_heads) return;
            threadgroup float sScores[1024];
            device const float* qm = qMeans + (h * p.n_q_blk + qb) * p.head_dim;
            device const float* kmBase = kMeans + h * p.n_k_blk * p.head_dim;
            uint cap = min(p.n_k_blk, 1024u);

            float mx = -INFINITY;
            for (uint kb = tid; kb < cap; kb += 128u) {
                device const float* km = kmBase + kb * p.head_dim;
                float dot = 0.0f;
                for (uint d = 0u; d < p.head_dim; ++d) dot += qm[d] * km[d];
                float sc = dot * p.scale;
                sScores[kb] = sc;
                mx = max(mx, sc);
            }
            mx = simd_max(mx);
            threadgroup float sMx[4];
            uint sg = tid >> 5, lane = tid & 31;
            if (lane == 0) sMx[sg] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gMx = max(max(sMx[0], sMx[1]), max(sMx[2], sMx[3]));
            float thresh = gMx - p.tau;

            uint outRow = (h * p.n_q_blk + qb) * p.words_per_row;
            for (uint w = tid; w < p.words_per_row; w += 128u) {
                uint bits = 0u;
                uint kBase = w << 5;
                for (uint b = 0u; b < 32u; ++b) {
                    uint kb = kBase + b;
                    if (kb >= p.n_k_blk) break;
                    bool keep = (abs(int(kb) - int(qb)) <= p.local_radius) || (kb >= 1024u) || (sScores[kb] >= thresh);
                    if (keep) bits |= (1u << b);
                }
                mask[outRow + w] = bits;
            }
        }

        // Bidirectional FlashAttention-2 (FP16 Q/K/V -> FP32 O, simdgroup_matrix<half, 8, 8>, BR=32, BC=32)
        // TG memory: 2 * 32 * 136 * 2 = 17,408 B (17.0 KiB << 32 KiB)
        // Supports warp PV-skip and optional SpargeAttn tile mask.
        kernel void wan_attn_bi_flash_f16(
            device const half* Q [[buffer(0)]],
            device const half* K [[buffer(1)]],
            device const half* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            device const uint* spargeMask [[buffer(4)]],
            constant AttnBiParams& p [[buffer(5)]],
            uint2 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            constexpr uint BR = 32u, BC = 32u, MAX_D = 128u, PAD_D = 136u, MAX_DT = 16u;
            constexpr float LOG2E = 1.4426950408889634f;
            threadgroup half sK[BC * PAD_D];
            threadgroup half sV[BC * PAD_D];

            uint h = tg.x;
            uint qBlk = tg.y;
            uint qBase = qBlk * BR;
            if (h >= p.n_heads || qBase >= p.seq_len) return;

            uint hd = min(p.head_dim, MAX_D);
            uint nDt = (hd + 7u) >> 3;
            uint strideRow = p.n_heads * p.head_dim;
            uint hOff = h * p.head_dim;
            uint sgQ = simdId * 8u;
            uint lane = tid & 31u;
            uint qid = lane >> 2;
            uint fm = (qid & 4u) + ((lane >> 1) & 3u);
            uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);

            float scaleLog2 = p.scale * LOG2E;
            for (uint idx = tid; idx < BR * PAD_D; idx += 128u) {
                uint qr = idx / PAD_D;
                uint qd = idx - qr * PAD_D;
                uint gr = qBase + qr;
                float val = (gr < p.seq_len && qd < hd) ? (float(Q[ulong(gr) * strideRow + hOff + qd]) * scaleLog2) : 0.0f;
                sK[idx] = half(val);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<half, 8, 8> fragQ[MAX_DT];
            simdgroup_matrix<float, 8, 8> accO[MAX_DT];
            for (uint d = 0u; d < nDt; ++d) {
                simdgroup_load(fragQ[d], &sK[sgQ * PAD_D + d * 8u], PAD_D);
                accO[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mI = -INFINITY, lI = 0.0f;
            uint loadElems = BC * PAD_D;
            uint maskRow = (h * ((p.seq_len + BR - 1u) / BR) + qBlk) * p.words_per_row;

            for (uint kb = 0u; kb < p.n_k_blk; ++kb) {
                if (p.use_mask != 0u) {
                    uint w = spargeMask[maskRow + (kb >> 5)];
                    if ((w & (1u << (kb & 31u))) == 0u) continue;
                }
                uint k0 = kb * BC;
                uint kCnt = min(BC, p.seq_len - k0);
                for (uint idx = tid; idx < loadElems; idx += 128u) {
                    uint kr = idx / PAD_D;
                    uint kd = idx - kr * PAD_D;
                    if (kr < kCnt && kd < hd) {
                        ulong gOff = ulong(k0 + kr) * strideRow + hOff + kd;
                        sK[idx] = K[gOff];
                        sV[idx] = V[gOff];
                    } else {
                        sK[idx] = half(0.0h);
                        sV[idx] = half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> accS[4];
                for (uint j = 0u; j < 4u; ++j)
                    accS[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint d = 0u; d < nDt; ++d) {
                    for (uint j = 0u; j < 4u; ++j) {
                        if (j * 8u >= kCnt) break;
                        simdgroup_matrix<half, 8, 8> fragK;
                        simdgroup_load(fragK, &sK[j * 8u * PAD_D + d * 8u], PAD_D, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(accS[j], fragQ[d], fragK, accS[j]);
                    }
                }

                float mTile = -INFINITY;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c0 = j * 8u + fn, c1 = c0 + 1u;
                    float s0 = (c0 < kCnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < kCnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    mTile = max(mTile, max(s0, s1));
                }
                mTile = max(mTile, simd_shuffle_xor(mTile, 1u));
                mTile = max(mTile, simd_shuffle_xor(mTile, 8u));

                float mNew = max(mI, mTile);
                float alpha = (mI == -INFINITY) ? 0.0f : exp2(mI - mNew);
                float lTile = 0.0f;
                simdgroup_matrix<half, 8, 8> fragP[4];
                for (uint j = 0u; j < 4u; ++j) {
                    uint c0 = j * 8u + fn, c1 = c0 + 1u;
                    float s0 = (c0 < kCnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < kCnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    float p0 = (s0 == -INFINITY) ? 0.0f : exp2(s0 - mNew);
                    float p1 = (s1 == -INFINITY) ? 0.0f : exp2(s1 - mNew);
                    lTile += p0 + p1;
                    fragP[j].thread_elements()[0] = half(p0);
                    fragP[j].thread_elements()[1] = half(p1);
                }
                lTile += simd_shuffle_xor(lTile, 1u);
                lTile += simd_shuffle_xor(lTile, 8u);
                lI = lI * alpha + lTile;
                mI = mNew;

                bool skipPv = simd_all((mTile < mNew - 14.0f) && (lTile < 1e-3f));
                if (!skipPv || alpha != 1.0f) {
                    for (uint d = 0u; d < nDt; ++d) {
                        accO[d].thread_elements()[0] *= alpha;
                        accO[d].thread_elements()[1] *= alpha;
                    }
                }
                if (!skipPv) {
                    for (uint j = 0u; j < 4u; ++j) {
                        if (j * 8u >= kCnt) break;
                        for (uint d = 0u; d < nDt; ++d) {
                            simdgroup_matrix<half, 8, 8> fragV;
                            simdgroup_load(fragV, &sV[j * 8u * PAD_D + d * 8u], PAD_D);
                            simdgroup_multiply_accumulate(accO[d], fragP[j], fragV, accO[d]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint gr = qBase + sgQ + fm;
            if (gr < p.seq_len) {
                float invL = (lI > 0.0f) ? (1.0f / lI) : 0.0f;
                ulong rowOff = ulong(gr) * strideRow + hOff;
                for (uint d = 0u; d < nDt; ++d) {
                    uint c0 = d * 8u + fn, c1 = c0 + 1u;
                    if (c0 < hd) O[rowOff + c0] = accO[d].thread_elements()[0] * invL;
                    if (c1 < hd) O[rowOff + c1] = accO[d].thread_elements()[1] * invL;
                }
            }
        }

        // Batched Cross-Attention (numBatches=1 text/CLIP, numBatches=N_t per-frame audio)
        kernel void wan_attn_cross_flash_f16(
            device const half* Q [[buffer(0)]],
            device const half* K [[buffer(1)]],
            device const half* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant AttnCrossParams& p [[buffer(4)]],
            uint3 tg [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            constexpr uint BR = 32u, BC = 32u, MAX_D = 128u, PAD_D = 136u, MAX_DT = 16u;
            constexpr float LOG2E = 1.4426950408889634f;
            threadgroup half sK[BC * PAD_D];
            threadgroup half sV[BC * PAD_D];

            uint h = tg.x;
            uint qBase = tg.y * BR;
            uint batch = tg.z;
            if (h >= p.n_heads || qBase >= p.q_len || batch >= p.num_batches) return;

            uint hd = min(p.head_dim, MAX_D);
            uint nDt = (hd + 7u) >> 3;
            uint strideRow = p.n_heads * p.head_dim;
            uint hOff = h * p.head_dim;
            ulong qBatchOff = ulong(batch) * p.q_len * strideRow;
            ulong kvBatchOff = ulong(batch) * p.kv_len * strideRow;
            uint sgQ = simdId * 8u;
            uint lane = tid & 31u;
            uint qid = lane >> 2;
            uint fm = (qid & 4u) + ((lane >> 1) & 3u);
            uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);

            float scaleLog2 = p.scale * LOG2E;
            for (uint idx = tid; idx < BR * PAD_D; idx += 128u) {
                uint qr = idx / PAD_D;
                uint qd = idx - qr * PAD_D;
                uint gr = qBase + qr;
                float val = (gr < p.q_len && qd < hd) ? (float(Q[qBatchOff + ulong(gr) * strideRow + hOff + qd]) * scaleLog2) : 0.0f;
                sK[idx] = half(val);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<half, 8, 8> fragQ[MAX_DT];
            simdgroup_matrix<float, 8, 8> accO[MAX_DT];
            for (uint d = 0u; d < nDt; ++d) {
                simdgroup_load(fragQ[d], &sK[sgQ * PAD_D + d * 8u], PAD_D);
                accO[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float mI = -INFINITY, lI = 0.0f;
            uint loadElems = BC * PAD_D;

            for (uint k0 = 0u; k0 < p.kv_len; k0 += BC) {
                uint kCnt = min(BC, p.kv_len - k0);
                for (uint idx = tid; idx < loadElems; idx += 128u) {
                    uint kr = idx / PAD_D;
                    uint kd = idx - kr * PAD_D;
                    if (kr < kCnt && kd < hd) {
                        ulong gOff = kvBatchOff + ulong(k0 + kr) * strideRow + hOff + kd;
                        sK[idx] = K[gOff];
                        sV[idx] = V[gOff];
                    } else {
                        sK[idx] = half(0.0h);
                        sV[idx] = half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> accS[4];
                for (uint j = 0u; j < 4u; ++j)
                    accS[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint d = 0u; d < nDt; ++d) {
                    for (uint j = 0u; j < 4u; ++j) {
                        if (j * 8u >= kCnt) break;
                        simdgroup_matrix<half, 8, 8> fragK;
                        simdgroup_load(fragK, &sK[j * 8u * PAD_D + d * 8u], PAD_D, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(accS[j], fragQ[d], fragK, accS[j]);
                    }
                }

                float mTile = -INFINITY;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c0 = j * 8u + fn, c1 = c0 + 1u;
                    float s0 = (c0 < kCnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < kCnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    mTile = max(mTile, max(s0, s1));
                }
                mTile = max(mTile, simd_shuffle_xor(mTile, 1u));
                mTile = max(mTile, simd_shuffle_xor(mTile, 8u));

                float mNew = max(mI, mTile);
                float alpha = (mI == -INFINITY) ? 0.0f : exp2(mI - mNew);
                float lTile = 0.0f;
                simdgroup_matrix<half, 8, 8> fragP[4];
                for (uint j = 0u; j < 4u; ++j) {
                    uint c0 = j * 8u + fn, c1 = c0 + 1u;
                    float s0 = (c0 < kCnt) ? accS[j].thread_elements()[0] : -INFINITY;
                    float s1 = (c1 < kCnt) ? accS[j].thread_elements()[1] : -INFINITY;
                    float p0 = (s0 == -INFINITY) ? 0.0f : exp2(s0 - mNew);
                    float p1 = (s1 == -INFINITY) ? 0.0f : exp2(s1 - mNew);
                    lTile += p0 + p1;
                    fragP[j].thread_elements()[0] = half(p0);
                    fragP[j].thread_elements()[1] = half(p1);
                }
                lTile += simd_shuffle_xor(lTile, 1u);
                lTile += simd_shuffle_xor(lTile, 8u);
                lI = lI * alpha + lTile;
                mI = mNew;

                for (uint d = 0u; d < nDt; ++d) {
                    accO[d].thread_elements()[0] *= alpha;
                    accO[d].thread_elements()[1] *= alpha;
                }
                for (uint j = 0u; j < 4u; ++j) {
                    if (j * 8u >= kCnt) break;
                    for (uint d = 0u; d < nDt; ++d) {
                        simdgroup_matrix<half, 8, 8> fragV;
                        simdgroup_load(fragV, &sV[j * 8u * PAD_D + d * 8u], PAD_D);
                        simdgroup_multiply_accumulate(accO[d], fragP[j], fragV, accO[d]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint gr = qBase + sgQ + fm;
            if (gr < p.q_len) {
                float invL = (lI > 0.0f) ? (1.0f / lI) : 0.0f;
                ulong rowOff = qBatchOff + ulong(gr) * strideRow + hOff;
                for (uint d = 0u; d < nDt; ++d) {
                    uint c0 = d * 8u + fn, c1 = c0 + 1u;
                    if (c0 < hd) O[rowOff + c0] = accO[d].thread_elements()[0] * invL;
                    if (c1 < hd) O[rowOff + c1] = accO[d].thread_elements()[1] * invL;
                }
            }
        }

        // =========================================================================
        // Wan 3D VAE Kernels (Decoder + Encoder)
        // =========================================================================
        kernel void wan_rmsnorm_silu(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const float* gamma [[buffer(2)]],
            constant RmsSiluParams& p [[buffer(3)]],
            uint s [[thread_position_in_grid]])
        {
            if (s >= p.spatial) return;
            float sq = 0.0f;
            for (uint c = 0u; c < p.c; ++c) {
                float v = src[ulong(c) * p.spatial + s];
                sq += v * v;
            }
            float inv = rsqrt(sq / float(p.c) + 1e-12f);
            for (uint c = 0u; c < p.c; ++c) {
                ulong idx = ulong(c) * p.spatial + s;
                float y = src[idx] * inv * gamma[c];
                if (p.apply_silu != 0u) y = y / (1.0f + exp(-clamp(y, -30.0f, 30.0f)));
                dst[idx] = y;
            }
        }

        // Fast tiled spatial self-attention for Wan VAE (channels <= 384, CHW layout)
        // TG memory: 16 * 384 * 2 = 12,288 B (12 KiB << 32 KiB)
        kernel void wan_spatial_attention_fast(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device float* O [[buffer(3)]],
            constant SpatialAttnParams& p [[buffer(4)]],
            uint qi [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]])
        {
            if (qi >= p.spatial) return;
            uint C = min(p.channels, 384u);
            float qVal[3];
            uint qIdx0 = tid;
            for (uint k = 0u; k < 3u; ++k) {
                uint c = qIdx0 + k * 128u;
                qVal[k] = (c < C) ? Q[ulong(c) * p.spatial + qi] * p.scale : 0.0f;
            }

            float m = -INFINITY, l = 0.0f;
            float acc[3] = { 0.0f, 0.0f, 0.0f };
            threadgroup float sgDot[4];

            for (uint kj = 0u; kj < p.spatial; ++kj) {
                float dot = 0.0f;
                for (uint k = 0u; k < 3u; ++k) {
                    uint c = qIdx0 + k * 128u;
                    if (c < C) dot += qVal[k] * K[ulong(c) * p.spatial + kj];
                }
                dot = simd_sum(dot);
                uint sg = tid >> 5, lane = tid & 31;
                if (lane == 0) sgDot[sg] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float score = sgDot[0] + sgDot[1] + sgDot[2] + sgDot[3];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float mNew = max(m, score);
                float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
                float e = exp(score - mNew);
                l = l * alpha + e;
                for (uint k = 0u; k < 3u; ++k) {
                    uint c = qIdx0 + k * 128u;
                    if (c < C) acc[k] = acc[k] * alpha + e * V[ulong(c) * p.spatial + kj];
                }
                m = mNew;
            }
            (void)tcount;
            float invL = l > 0.0f ? (1.0f / l) : 0.0f;
            for (uint k = 0u; k < 3u; ++k) {
                uint c = qIdx0 + k * 128u;
                if (c < C) O[ulong(c) * p.spatial + qi] = acc[k] * invL;
            }
        }

        kernel void conv2d_3x3(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const float* W [[buffer(2)]],
            device const float* B [[buffer(3)]],
            constant Conv2d3Params& p [[buffer(4)]],
            uint3 gid [[thread_position_in_grid]])
        {
            uint ox = gid.x, oy = gid.y, oc = gid.z;
            if (ox >= p.w || oy >= p.h || oc >= p.out_c) return;
            float sum = (p.has_bias != 0u) ? B[oc] : 0.0f;
            uint spatial = p.h * p.w;
            for (uint ic = 0u; ic < p.in_c; ++ic) {
                device const float* inPlane = src + ulong(ic) * spatial;
                device const float* wPlane = W + ulong(oc * p.in_c + ic) * 9ul;
                for (int ky = -1; ky <= 1; ++ky) {
                    int iy = int(oy) + ky;
                    if (iy < 0 || iy >= int(p.h)) continue;
                    for (int kx = -1; kx <= 1; ++kx) {
                        int ix = int(ox) + kx;
                        if (ix < 0 || ix >= int(p.w)) continue;
                        sum += inPlane[uint(iy) * p.w + uint(ix)] * wPlane[(ky + 1) * 3 + (kx + 1)];
                    }
                }
            }
            dst[ulong(oc) * spatial + oy * p.w + ox] = sum;
        }

        kernel void conv2d_1x1(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const float* W [[buffer(2)]],
            device const float* B [[buffer(3)]],
            constant Conv2d1Params& p [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint s = gid.x, oc = gid.y;
            if (s >= p.spatial || oc >= p.out_c) return;
            float sum = (p.has_bias != 0u) ? B[oc] : 0.0f;
            device const float* wRow = W + ulong(oc) * p.in_c;
            for (uint ic = 0u; ic < p.in_c; ++ic)
                sum += src[ulong(ic) * p.spatial + s] * wRow[ic];
            dst[ulong(oc) * p.spatial + s] = sum;
        }

        // Stride-2 3x3 Conv2D with asymmetric right/bottom zero-padding (0, 1, 0, 1) matching Wan3DVaeEncoder
        kernel void conv2d_3x3_stride2_asympad(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const float* W [[buffer(2)]],
            device const float* B [[buffer(3)]],
            constant Conv2d3Params& p [[buffer(4)]],
            uint3 gid [[thread_position_in_grid]])
        {
            uint outW = p.w >> 1, outH = p.h >> 1;
            uint ox = gid.x, oy = gid.y, oc = gid.z;
            if (ox >= outW || oy >= outH || oc >= p.out_c) return;
            float sum = (p.has_bias != 0u) ? B[oc] : 0.0f;
            uint inSp = p.h * p.w;
            uint outSp = outH * outW;
            uint baseX = ox << 1, baseY = oy << 1;
            for (uint ic = 0u; ic < p.in_c; ++ic) {
                device const float* inPlane = src + ulong(ic) * inSp;
                device const float* wPlane = W + ulong(oc * p.in_c + ic) * 9ul;
                for (uint ky = 0u; ky < 3u; ++ky) {
                    uint iy = baseY + ky;
                    if (iy >= p.h) continue;
                    for (uint kx = 0u; kx < 3u; ++kx) {
                        uint ix = baseX + kx;
                        if (ix >= p.w) continue;
                        sum += inPlane[iy * p.w + ix] * wPlane[ky * 3u + kx];
                    }
                }
            }
            dst[ulong(oc) * outSp + oy * outW + ox] = sum;
        }

        kernel void upsample2x_nearest(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            constant UpsampleParams& p [[buffer(2)]],
            uint3 gid [[thread_position_in_grid]])
        {
            uint outW = p.in_w << 1, outH = p.in_h << 1;
            uint ox = gid.x, oy = gid.y, c = gid.z;
            if (ox >= outW || oy >= outH || c >= p.c) return;
            dst[ulong(c) * outH * outW + oy * outW + ox] =
                src[ulong(c) * p.in_h * p.in_w + (oy >> 1) * p.in_w + (ox >> 1)];
        }

        kernel void vae_clamp_rgb(
            device const float* src [[buffer(0)]],
            device uchar* dstRgb [[buffer(1)]],
            constant ClampRgbParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint x = gid.x, y = gid.y;
            if (x >= p.w || y >= p.h) return;
            uint s = y * p.w + x;
            uint hw = p.h * p.w;
            for (uint c = 0u; c < 3u; ++c) {
                float v = clamp((src[ulong(c) * hw + s] + 1.0f) * 127.5f, 0.0f, 255.0f);
                dstRgb[s * 3u + c] = uchar(v + 0.5f);
            }
        }

        kernel void nchw_f32_to_nhwc_f16(
            device const float* src [[buffer(0)]],
            device half* dst [[buffer(1)]],
            constant LayoutParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint c = gid.x, s = gid.y;
            if (c >= p.c || s >= p.spatial) return;
            dst[ulong(s) * p.c + c] = half(clamp(src[ulong(c) * p.spatial + s], -65504.0f, 65504.0f));
        }

        kernel void nhwc_f32_to_nchw_f32(
            device const float* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            constant LayoutParams& p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            uint c = gid.x, s = gid.y;
            if (c >= p.c || s >= p.spatial) return;
            dst[ulong(c) * p.spatial + s] = src[ulong(s) * p.c + c];
        }

        // Causal Conv3D tap kernel (NHWC FP16 input & tap weight [9, outC, inC] -> NHWC FP32 output)
        // flags: bit 0 = hasBias, bit 1 = accumulate
        kernel void conv3d_tap_nhwc_f16(
            device const half* src [[buffer(0)]],
            device float* dst [[buffer(1)]],
            device const half* wTap [[buffer(2)]],
            device const float* bias [[buffer(3)]],
            constant Conv3dTapParams& p [[buffer(4)]],
            uint3 gid [[thread_position_in_grid]])
        {
            uint oc = gid.x, ox = gid.y, oy = gid.z;
            if (oc >= p.out_c || ox >= p.w || oy >= p.h) return;
            float sum = ((p.flags & 1u) != 0u) ? bias[oc] : 0.0f;
            uint tapStride = p.out_c * p.in_c;
            for (int ky = -1; ky <= 1; ++ky) {
                int iy = int(oy) + ky;
                if (iy < 0 || iy >= int(p.h)) continue;
                for (int kx = -1; kx <= 1; ++kx) {
                    int ix = int(ox) + kx;
                    if (ix < 0 || ix >= int(p.w)) continue;
                    uint tap = uint((ky + 1) * 3 + (kx + 1));
                    device const half* xPtr = src + ulong(uint(iy) * p.w + uint(ix)) * p.in_c;
                    device const half* wPtr = wTap + ulong(tap) * tapStride + ulong(oc) * p.in_c;
                    for (uint ic = 0u; ic < p.in_c; ++ic)
                        sum += float(xPtr[ic]) * float(wPtr[ic]);
                }
            }
            ulong outIdx = ulong(oy * p.w + ox) * p.out_c + oc;
            if ((p.flags & 2u) != 0u) dst[outIdx] += sum;
            else dst[outIdx] = sum;
        }
        """;

    private readonly MetalContext _ctx;
    private readonly IntPtr _library;
    private readonly IntPtr _psoZero;
    private readonly IntPtr _psoVecAdd;
    private readonly IntPtr _psoF32ToF16;
    private readonly IntPtr _psoGelu;
    private readonly IntPtr _psoGeluToF16;
    private readonly IntPtr _psoResGated;
    private readonly IntPtr _psoAdaLn;
    private readonly IntPtr _psoAdaLnToF16;
    private readonly IntPtr _psoLayerNorm;
    private readonly IntPtr _psoRmsNorm;
    private readonly IntPtr _psoRmsRope3dF16;
    private readonly IntPtr _psoRmsRope3dF32;
    private readonly IntPtr _psoRope1d;
    private readonly IntPtr _psoRefAttnMap;
    private readonly IntPtr _psoLRoPEPos;
    private readonly IntPtr _psoSpargeMeans;
    private readonly IntPtr _psoSpargeMask;
    private readonly IntPtr _psoAttnBiF16;
    private readonly IntPtr _psoAttnCrossF16;
    private readonly IntPtr _psoRmsNormSilu;
    private readonly IntPtr _psoSpatialAttnFast;
    private readonly IntPtr _psoConv2d3x3;
    private readonly IntPtr _psoConv2d1x1;
    private readonly IntPtr _psoConv2d3x3S2;
    private readonly IntPtr _psoUpsample2x;
    private readonly IntPtr _psoClampRgb;
    private readonly IntPtr _psoNchwToNhwcF16;
    private readonly IntPtr _psoNhwcToNchwF32;
    private readonly IntPtr _psoConv3dTapF16;
    private bool _disposed;

    public WanMetalKernels(MetalContext ctx)
    {
        _ctx = ctx ?? throw new ArgumentNullException(nameof(ctx));
        _library = _ctx.CompileLibrary(MslSource);
        try
        {
            _psoZero = _ctx.CreatePipeline(_library, "wan_zero_f32", out _, out _);
            _psoVecAdd = _ctx.CreatePipeline(_library, "wan_vec_add_f32", out _, out _);
            _psoF32ToF16 = _ctx.CreatePipeline(_library, "wan_f32_to_f16", out _, out _);
            _psoGelu = _ctx.CreatePipeline(_library, "wan_gelu_f32", out _, out _);
            _psoGeluToF16 = _ctx.CreatePipeline(_library, "wan_gelu_to_f16", out _, out _);
            _psoResGated = _ctx.CreatePipeline(_library, "wan_residual_gated_f32", out _, out _);
            _psoAdaLn = _ctx.CreatePipeline(_library, "wan_adaln_f32", out _, out _);
            _psoAdaLnToF16 = _ctx.CreatePipeline(_library, "wan_adaln_to_f16", out _, out _);
            _psoLayerNorm = _ctx.CreatePipeline(_library, "wan_layer_norm_affine_f32", out _, out _);
            _psoRmsNorm = _ctx.CreatePipeline(_library, "wan_rms_norm_f32", out _, out _);
            _psoRmsRope3dF16 = _ctx.CreatePipeline(_library, "wan_rmsnorm_rope3d_f16", out _, out _);
            _psoRmsRope3dF32 = _ctx.CreatePipeline(_library, "wan_rmsnorm_rope3d_f32", out _, out _);
            _psoRope1d = _ctx.CreatePipeline(_library, "wan_rope_1d_positions_f32", out _, out _);
            _psoRefAttnMap = _ctx.CreatePipeline(_library, "wan_ref_attn_map_f16", out _, out _);
            _psoLRoPEPos = _ctx.CreatePipeline(_library, "wan_lrope_pos_from_map", out _, out _);
            _psoSpargeMeans = _ctx.CreatePipeline(_library, "wan_sparge_block_means_f16", out _, out _);
            _psoSpargeMask = _ctx.CreatePipeline(_library, "wan_sparge_build_tile_mask_f32", out _, out _);
            _psoAttnBiF16 = _ctx.CreatePipeline(_library, "wan_attn_bi_flash_f16", out _, out _);
            _psoAttnCrossF16 = _ctx.CreatePipeline(_library, "wan_attn_cross_flash_f16", out _, out _);
            _psoRmsNormSilu = _ctx.CreatePipeline(_library, "wan_rmsnorm_silu", out _, out _);
            _psoSpatialAttnFast = _ctx.CreatePipeline(_library, "wan_spatial_attention_fast", out _, out _);
            _psoConv2d3x3 = _ctx.CreatePipeline(_library, "conv2d_3x3", out _, out _);
            _psoConv2d1x1 = _ctx.CreatePipeline(_library, "conv2d_1x1", out _, out _);
            _psoConv2d3x3S2 = _ctx.CreatePipeline(_library, "conv2d_3x3_stride2_asympad", out _, out _);
            _psoUpsample2x = _ctx.CreatePipeline(_library, "upsample2x_nearest", out _, out _);
            _psoClampRgb = _ctx.CreatePipeline(_library, "vae_clamp_rgb", out _, out _);
            _psoNchwToNhwcF16 = _ctx.CreatePipeline(_library, "nchw_f32_to_nhwc_f16", out _, out _);
            _psoNhwcToNchwF32 = _ctx.CreatePipeline(_library, "nhwc_f32_to_nchw_f32", out _, out _);
            _psoConv3dTapF16 = _ctx.CreatePipeline(_library, "conv3d_tap_nhwc_f16", out _, out _);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public void Zero(MetalBufferSlice dst, int count)
    {
        if (count <= 0) return;
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> b = [dst.Bind(0)];
        _ctx.DispatchCompute(_psoZero, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), b, AsBytes(ref p), 1);
    }

    public void VecAdd(MetalBufferSlice a, MetalBufferSlice bBuf, int count)
    {
        if (count <= 0) return;
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> b = [a.Bind(0), bBuf.Bind(1)];
        _ctx.DispatchCompute(_psoVecAdd, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), b, AsBytes(ref p), 2);
    }

    public void FloatToHalf(MetalBufferSlice src, MetalBufferSlice dst, int count)
    {
        if (count <= 0) return;
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1)];
        _ctx.DispatchCompute(_psoF32ToF16, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), b, AsBytes(ref p), 2);
    }

    public void Gelu(MetalBufferSlice x, int count)
    {
        if (count <= 0) return;
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> b = [x.Bind(0)];
        _ctx.DispatchCompute(_psoGelu, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), b, AsBytes(ref p), 1);
    }

    public void GeluToHalf(MetalBufferSlice x, MetalBufferSlice dstH, int count)
    {
        if (count <= 0) return;
        var p = new ElemParams((uint)count);
        Span<(IntPtr, nuint, nuint)> b = [x.Bind(0), dstH.Bind(1)];
        _ctx.DispatchCompute(_psoGeluToF16, MetalSize.Create1D((uint)((count + 255) / 256)), MetalSize.Create1D(256), b, AsBytes(ref p), 2);
    }

    public void ResidualGated(MetalBufferSlice residual, MetalBufferSlice x, MetalBufferSlice gate, int total, int dim)
    {
        if (total <= 0) return;
        var p = new ResGatedParams((uint)total, (uint)dim);
        Span<(IntPtr, nuint, nuint)> b = [residual.Bind(0), x.Bind(1), gate.Bind(2)];
        _ctx.DispatchCompute(_psoResGated, MetalSize.Create1D((uint)((total + 255) / 256)), MetalSize.Create1D(256), b, AsBytes(ref p), 3);
    }

    public void AdaLn(MetalBufferSlice src, MetalBufferSlice dst, MetalBufferSlice shift, MetalBufferSlice scale, int tokens, int dim, float eps = 1e-6f)
    {
        var p = new NormParams((uint)tokens, (uint)dim, eps);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1), shift.Bind(2), scale.Bind(3)];
        _ctx.DispatchCompute(_psoAdaLn, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), b, AsBytes(ref p), 4);
    }

    public void AdaLnToHalf(MetalBufferSlice src, MetalBufferSlice dstH, MetalBufferSlice shift, MetalBufferSlice scale, int tokens, int dim, float eps = 1e-6f)
    {
        var p = new NormParams((uint)tokens, (uint)dim, eps);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dstH.Bind(1), shift.Bind(2), scale.Bind(3)];
        _ctx.DispatchCompute(_psoAdaLnToF16, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), b, AsBytes(ref p), 4);
    }

    public void LayerNormAffine(MetalBufferSlice src, MetalBufferSlice dst, MetalBufferSlice w, MetalBufferSlice bias, int tokens, int dim, float eps = 1e-6f)
    {
        var p = new NormParams((uint)tokens, (uint)dim, eps);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1), w.Bind(2), bias.Bind(3)];
        _ctx.DispatchCompute(_psoLayerNorm, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), b, AsBytes(ref p), 4);
    }

    public void RmsNorm(MetalBufferSlice data, MetalBufferSlice weight, int tokens, int dim, float eps = 1e-6f)
    {
        var p = new NormParams((uint)tokens, (uint)dim, eps);
        Span<(IntPtr, nuint, nuint)> b = [data.Bind(0), weight.Bind(1)];
        _ctx.DispatchCompute(_psoRmsNorm, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), b, AsBytes(ref p), 2);
    }

    public void RmsNormRope3DF16(MetalBufferSlice src, MetalBufferSlice weight, MetalBufferSlice rcos, MetalBufferSlice rsin, MetalBufferSlice dstH, int tokens, int nHeads, int headDim, float eps = 1e-6f)
    {
        var p = new Rope3dParams((uint)tokens, (uint)nHeads, (uint)headDim, eps);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), weight.Bind(1), rcos.Bind(2), rsin.Bind(3), dstH.Bind(4)];
        _ctx.DispatchCompute(_psoRmsRope3dF16, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), b, AsBytes(ref p), 5);
    }

    public void RmsNormRope3DF32(MetalBufferSlice src, MetalBufferSlice weight, MetalBufferSlice rcos, MetalBufferSlice rsin, MetalBufferSlice dst, int tokens, int nHeads, int headDim, float eps = 1e-6f)
    {
        var p = new Rope3dParams((uint)tokens, (uint)nHeads, (uint)headDim, eps);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), weight.Bind(1), rcos.Bind(2), rsin.Bind(3), dst.Bind(4)];
        _ctx.DispatchCompute(_psoRmsRope3dF32, MetalSize.Create1D((uint)tokens), MetalSize.Create1D(128), b, AsBytes(ref p), 5);
    }

    public void Rope1DPositions(MetalBufferSlice data, MetalBufferSlice pos, int tokens, int nHeads, int headDim, int posLen, float baseTheta = 10000.0f)
    {
        var p = new Rope1dParams((uint)tokens, (uint)nHeads, (uint)headDim, (uint)posLen, baseTheta);
        Span<(IntPtr, nuint, nuint)> b = [data.Bind(0), pos.Bind(1)];
        uint tpg = (uint)Math.Clamp(headDim / 2, 1, 128);
        _ctx.DispatchCompute(_psoRope1d, MetalSize.Create2D((uint)tokens, (uint)nHeads), MetalSize.Create1D(tpg), b, AsBytes(ref p), 2);
    }

    public void RefAttnMapF16(MetalBufferSlice q16, MetalBufferSlice k16, MetalBufferSlice refMasks, MetalBufferSlice invSums, MetalBufferSlice outMap, int totalTokens, int refLen, int nHeads, int headDim, int classNum, float scale)
    {
        var p = new RefMapParams((uint)totalTokens, (uint)refLen, (uint)nHeads, (uint)headDim, (uint)classNum, scale);
        Span<(IntPtr, nuint, nuint)> b = [q16.Bind(0), k16.Bind(1), refMasks.Bind(2), invSums.Bind(3), outMap.Bind(4)];
        _ctx.DispatchCompute(_psoRefAttnMap, MetalSize.Create1D((uint)totalTokens), MetalSize.Create1D(128), b, AsBytes(ref p), 5);
    }

    public void LRoPEPosFromMap(MetalBufferSlice attnMap, MetalBufferSlice outPos, int seqLen, float h1Min, float h1Max, float h2Min, float h2Max, float bakPos)
    {
        var p = new LRoPEParams((uint)seqLen, h1Min, h1Max, h2Min, h2Max, bakPos);
        Span<(IntPtr, nuint, nuint)> b = [attnMap.Bind(0), outPos.Bind(1)];
        _ctx.DispatchCompute(_psoLRoPEPos, MetalSize.Create1D(1), MetalSize.Create1D(256), b, AsBytes(ref p), 2);
    }

    public void SpargeBlockMeansF16(MetalBufferSlice x16, MetalBufferSlice means, int nHeads, int seqLen, int headDim, int blockSize = 32)
    {
        uint nBlk = (uint)((seqLen + blockSize - 1) / blockSize);
        var p = new SpargeMeanParams((uint)nHeads, (uint)seqLen, (uint)headDim, (uint)blockSize);
        Span<(IntPtr, nuint, nuint)> b = [x16.Bind(0), means.Bind(1)];
        _ctx.DispatchCompute(_psoSpargeMeans, MetalSize.Create2D(nBlk, (uint)nHeads), MetalSize.Create1D(128), b, AsBytes(ref p), 2);
    }

    public void SpargeBuildTileMask(MetalBufferSlice qMeans, MetalBufferSlice kMeans, MetalBufferSlice mask, int nHeads, int nQBlk, int nKBlk, int headDim, float scale, float tau = 5.0f, int localRadius = 2)
    {
        uint wpr = (uint)((nKBlk + 31) >> 5);
        var p = new SpargeMaskParams((uint)nHeads, (uint)nQBlk, (uint)nKBlk, wpr, (uint)headDim, scale, tau, localRadius);
        Span<(IntPtr, nuint, nuint)> b = [qMeans.Bind(0), kMeans.Bind(1), mask.Bind(2)];
        _ctx.DispatchCompute(_psoSpargeMask, MetalSize.Create2D((uint)nQBlk, (uint)nHeads), MetalSize.Create1D(128), b, AsBytes(ref p), 3);
    }

    public void AttentionBiFlashF16(MetalBufferSlice q16, MetalBufferSlice k16, MetalBufferSlice v16, MetalBufferSlice oF32, int nHeads, int headDim, int seqLen, float scale, MetalBufferSlice spargeMask = default)
    {
        bool useMask = !spargeMask.IsEmpty;
        uint nQBlk = (uint)((seqLen + 31) / 32);
        uint nKBlk = nQBlk;
        uint wpr = (nKBlk + 31u) >> 5;
        var p = new AttnBiParams((uint)nHeads, (uint)headDim, (uint)seqLen, scale, useMask ? 1u : 0u, nKBlk, wpr);
        MetalBufferSlice maskBind = useMask ? spargeMask : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [q16.Bind(0), k16.Bind(1), v16.Bind(2), oF32.Bind(3), maskBind.Bind(4)];
        _ctx.DispatchCompute(_psoAttnBiF16, MetalSize.Create2D((uint)nHeads, nQBlk), MetalSize.Create1D(128), b, AsBytes(ref p), 5);
    }

    public void AttentionCrossFlashF16(MetalBufferSlice q16, MetalBufferSlice k16, MetalBufferSlice v16, MetalBufferSlice oF32, int nHeads, int headDim, int qLen, int kvLen, int numBatches, float scale)
    {
        var p = new AttnCrossParams((uint)nHeads, (uint)headDim, (uint)qLen, (uint)kvLen, (uint)numBatches, scale);
        Span<(IntPtr, nuint, nuint)> b = [q16.Bind(0), k16.Bind(1), v16.Bind(2), oF32.Bind(3)];
        uint nQBlk = (uint)((qLen + 31) / 32);
        _ctx.DispatchCompute(_psoAttnCrossF16, new MetalSize((uint)nHeads, nQBlk, (uint)numBatches), MetalSize.Create1D(128), b, AsBytes(ref p), 4);
    }

    // ---- Wan 3D VAE ----
    public void VaeRmsNormSilu(MetalBufferSlice src, MetalBufferSlice dst, MetalBufferSlice gamma, int c, int spatial, bool applySilu)
    {
        var p = new RmsSiluParams((uint)c, (uint)spatial, applySilu ? 1u : 0u);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1), gamma.Bind(2)];
        _ctx.DispatchCompute(_psoRmsNormSilu, MetalSize.Create1D((uint)((spatial + 127) / 128)), MetalSize.Create1D(128), b, AsBytes(ref p), 3);
    }

    public void VaeSpatialAttentionFast(MetalBufferSlice q, MetalBufferSlice k, MetalBufferSlice v, MetalBufferSlice o, int spatial, int channels)
    {
        var p = new SpatialAttnParams((uint)spatial, (uint)channels, 1.0f / MathF.Sqrt(channels));
        Span<(IntPtr, nuint, nuint)> b = [q.Bind(0), k.Bind(1), v.Bind(2), o.Bind(3)];
        _ctx.DispatchCompute(_psoSpatialAttnFast, MetalSize.Create1D((uint)spatial), MetalSize.Create1D(128), b, AsBytes(ref p), 4);
    }

    public void Conv2d3x3(MetalBufferSlice src, MetalBufferSlice dst, MetalBufferSlice w, MetalBufferSlice bias, int inC, int outC, int h, int width, bool hasBias)
    {
        var p = new Conv2d3Params((uint)inC, (uint)outC, (uint)h, (uint)width, hasBias ? 1u : 0u);
        MetalBufferSlice bBind = hasBias && !bias.IsEmpty ? bias : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1), w.Bind(2), bBind.Bind(3)];
        _ctx.DispatchCompute(_psoConv2d3x3, new MetalSize((uint)((width + 15) / 16), (uint)((h + 15) / 16), (uint)outC), new MetalSize(16, 16, 1), b, AsBytes(ref p), 4);
    }

    public void Conv2d1x1(MetalBufferSlice src, MetalBufferSlice dst, MetalBufferSlice w, MetalBufferSlice bias, int inC, int outC, int spatial, bool hasBias)
    {
        var p = new Conv2d1Params((uint)inC, (uint)outC, (uint)spatial, hasBias ? 1u : 0u);
        MetalBufferSlice bBind = hasBias && !bias.IsEmpty ? bias : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1), w.Bind(2), bBind.Bind(3)];
        _ctx.DispatchCompute(_psoConv2d1x1, MetalSize.Create2D((uint)((spatial + 15) / 16), (uint)((outC + 15) / 16)), new MetalSize(16, 16, 1), b, AsBytes(ref p), 4);
    }

    public void Conv2d3x3Stride2AsymPad(MetalBufferSlice src, MetalBufferSlice dst, MetalBufferSlice w, MetalBufferSlice bias, int inC, int outC, int h, int width, bool hasBias)
    {
        int outH = h / 2, outW = width / 2;
        var p = new Conv2d3Params((uint)inC, (uint)outC, (uint)h, (uint)width, hasBias ? 1u : 0u);
        MetalBufferSlice bBind = hasBias && !bias.IsEmpty ? bias : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1), w.Bind(2), bBind.Bind(3)];
        _ctx.DispatchCompute(_psoConv2d3x3S2, new MetalSize((uint)((outW + 15) / 16), (uint)((outH + 15) / 16), (uint)outC), new MetalSize(16, 16, 1), b, AsBytes(ref p), 4);
    }

    public void Upsample2xNearest(MetalBufferSlice src, MetalBufferSlice dst, int c, int inH, int inW)
    {
        var p = new UpsampleParams((uint)c, (uint)inH, (uint)inW);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1)];
        int outH = inH * 2, outW = inW * 2;
        _ctx.DispatchCompute(_psoUpsample2x, new MetalSize((uint)((outW + 15) / 16), (uint)((outH + 15) / 16), (uint)c), new MetalSize(16, 16, 1), b, AsBytes(ref p), 2);
    }

    public void ClampRgb(MetalBufferSlice srcPlanar, MetalBufferSlice dstRgb, int h, int w)
    {
        var p = new ClampRgbParams((uint)h, (uint)w);
        Span<(IntPtr, nuint, nuint)> b = [srcPlanar.Bind(0), dstRgb.Bind(1)];
        _ctx.DispatchCompute(_psoClampRgb, MetalSize.Create2D((uint)((w + 15) / 16), (uint)((h + 15) / 16)), new MetalSize(16, 16, 1), b, AsBytes(ref p), 2);
    }

    public void NchwF32ToNhwcF16(MetalBufferSlice src, MetalBufferSlice dst, int c, int spatial)
    {
        var p = new LayoutParams((uint)c, (uint)spatial);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1)];
        _ctx.DispatchCompute(_psoNchwToNhwcF16, MetalSize.Create2D((uint)((c + 15) / 16), (uint)((spatial + 15) / 16)), new MetalSize(16, 16, 1), b, AsBytes(ref p), 2);
    }

    public void NhwcF32ToNchwF32(MetalBufferSlice src, MetalBufferSlice dst, int c, int spatial)
    {
        var p = new LayoutParams((uint)c, (uint)spatial);
        Span<(IntPtr, nuint, nuint)> b = [src.Bind(0), dst.Bind(1)];
        _ctx.DispatchCompute(_psoNhwcToNchwF32, MetalSize.Create2D((uint)((c + 15) / 16), (uint)((spatial + 15) / 16)), new MetalSize(16, 16, 1), b, AsBytes(ref p), 2);
    }

    public void Conv3dTapNhwcF16(MetalBufferSlice srcNhwcF16, MetalBufferSlice dstNhwcF32, MetalBufferSlice wTapF16, MetalBufferSlice biasF32, int inC, int outC, int h, int w, bool hasBias, bool accumulate)
    {
        uint flags = (hasBias ? 1u : 0u) | (accumulate ? 2u : 0u);
        var p = new Conv3dTapParams((uint)inC, (uint)outC, (uint)h, (uint)w, flags);
        MetalBufferSlice bBind = hasBias && !biasF32.IsEmpty ? biasF32 : _ctx.DummySlice;
        Span<(IntPtr, nuint, nuint)> b = [srcNhwcF16.Bind(0), dstNhwcF32.Bind(1), wTapF16.Bind(2), bBind.Bind(3)];
        _ctx.DispatchCompute(_psoConv3dTapF16, new MetalSize((uint)((outC + 15) / 16), (uint)((w + 3) / 4), (uint)((h + 3) / 4)), new MetalSize(16, 4, 4), b, AsBytes(ref p), 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ReadOnlySpan<byte> AsBytes<T>(ref T value) where T : unmanaged =>
        MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref value, 1));

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        static void Rel(IntPtr h) { if (h != IntPtr.Zero) MetalDriver.ReleaseObject(h); }
        Rel(_psoConv3dTapF16); Rel(_psoNhwcToNchwF32); Rel(_psoNchwToNhwcF16); Rel(_psoClampRgb);
        Rel(_psoUpsample2x); Rel(_psoConv2d3x3S2); Rel(_psoConv2d1x1); Rel(_psoConv2d3x3); Rel(_psoSpatialAttnFast); Rel(_psoRmsNormSilu);
        Rel(_psoAttnCrossF16); Rel(_psoAttnBiF16); Rel(_psoSpargeMask); Rel(_psoSpargeMeans);
        Rel(_psoLRoPEPos); Rel(_psoRefAttnMap); Rel(_psoRope1d); Rel(_psoRmsRope3dF32); Rel(_psoRmsRope3dF16);
        Rel(_psoRmsNorm); Rel(_psoLayerNorm); Rel(_psoAdaLnToF16); Rel(_psoAdaLn);
        Rel(_psoResGated); Rel(_psoGeluToF16); Rel(_psoGelu); Rel(_psoF32ToF16); Rel(_psoVecAdd); Rel(_psoZero);
        Rel(_library);
    }

    [StructLayout(LayoutKind.Sequential)] private readonly record struct ElemParams(uint Count);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct NormParams(uint NumTokens, uint Dim, float Eps);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct ResGatedParams(uint Total, uint Dim);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Rope3dParams(uint NumTokens, uint NHeads, uint HeadDim, float Eps);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Rope1dParams(uint NumTokens, uint NHeads, uint HeadDim, uint PosLen, float BaseTheta);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct RefMapParams(uint TotalTokens, uint RefLen, uint NHeads, uint HeadDim, uint ClassNum, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct LRoPEParams(uint SeqLen, float H1Min, float H1Max, float H2Min, float H2Max, float BakPos);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct SpargeMeanParams(uint NHeads, uint SeqLen, uint HeadDim, uint BlockSize);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct SpargeMaskParams(uint NHeads, uint NQBlk, uint NKBlk, uint WordsPerRow, uint HeadDim, float Scale, float Tau, int LocalRadius);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct AttnBiParams(uint NHeads, uint HeadDim, uint SeqLen, float Scale, uint UseMask, uint NKBlk, uint WordsPerRow);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct AttnCrossParams(uint NHeads, uint HeadDim, uint QLen, uint KvLen, uint NumBatches, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Conv2d3Params(uint InC, uint OutC, uint H, uint W, uint HasBias);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Conv2d1Params(uint InC, uint OutC, uint Spatial, uint HasBias);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct RmsSiluParams(uint C, uint Spatial, uint ApplySilu);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct SpatialAttnParams(uint Spatial, uint Channels, float Scale);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct UpsampleParams(uint C, uint InH, uint InW);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct ClampRgbParams(uint H, uint W);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct LayoutParams(uint C, uint Spatial);
    [StructLayout(LayoutKind.Sequential)] private readonly record struct Conv3dTapParams(uint InC, uint OutC, uint H, uint W, uint Flags);
}
