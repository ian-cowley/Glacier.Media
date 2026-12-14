namespace Glacier.Media.Image;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Classifier-Free Guidance variants supported across Flow-Matching / Rectified Flow pipelines
/// (FLUX, SD3.5, Wan 2.1).
/// </summary>
public enum FlowGuidanceMode
{
    /// <summary>Standard Classifier-Free Guidance: v = v_u + w * (v_c - v_u).</summary>
    StandardCfg = 0,
    /// <summary>CFG-Zero* (Fan et al., 2025): zero-init early steps + optimal projection scalar s*.</summary>
    CfgZeroStar = 1,
    /// <summary>Adaptive Projected Guidance (Sadat et al., ICLR 2025): parallel attenuation + norm cap + reverse momentum.</summary>
    AdaptiveProjectedGuidance = 2
}

/// <summary>
/// Configuration for <see cref="FlowGuidanceMode.CfgZeroStar"/>.
/// </summary>
public readonly record struct CfgZeroStarOptions(
    int ZeroInitSteps = 1,
    float Epsilon = 1e-8f)
{
    public static CfgZeroStarOptions Default => new(ZeroInitSteps: 1, Epsilon: 1e-8f);
}

/// <summary>
/// Configuration for <see cref="FlowGuidanceMode.AdaptiveProjectedGuidance"/>.
/// </summary>
public readonly record struct ApgOptions(
    float ParallelScaleEta = 0.0f,
    float NormThresholdTau = 2.5f,
    float MomentumGamma = -0.5f,
    float Epsilon = 1e-8f)
{
    public static ApgOptions Default => new(ParallelScaleEta: 0.0f, NormThresholdTau: 2.5f, MomentumGamma: -0.5f, Epsilon: 1e-8f);
}

/// <summary>
/// Reusable zero-allocation reverse-momentum state buffer for Adaptive Projected Guidance (APG).
/// </summary>
public sealed class ApgMomentumState
{
    private readonly float[] _buffer;
    private bool _initialized;

    public int Length => _buffer.Length;
    public bool IsInitialized => _initialized;
    public Span<float> Buffer => _buffer;

    public ApgMomentumState(int length)
    {
        if (length <= 0) throw new ArgumentOutOfRangeException(nameof(length));
        _buffer = new float[length];
    }

    public void Reset()
    {
        Array.Clear(_buffer);
        _initialized = false;
    }

    internal void MarkInitialized() => _initialized = true;
}

/// <summary>
/// SIMD-accelerated (AVX-512 / AVX2) guidance operators for Flow-Matching / Rectified Flow models:
/// Standard CFG, CFG-Zero* (Fan et al., 2025), and Adaptive Projected Guidance / APG (Sadat et al., 2025).
/// Shared across FLUX image and Wan 2.1 video DiT pipelines with zero per-step heap allocations.
/// </summary>
public static class FlowGuidance
{
    /// <summary>
    /// Returns true if CFG-Zero* zero-init should skip evaluating the DiT on this initial step.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool ShouldZeroInitStep(int stepIndex, int zeroInitSteps)
        => stepIndex >= 0 && stepIndex < zeroInitSteps;

    /// <summary>
    /// Standard Classifier-Free Guidance: <c>output = uncondVel + guidanceScale * (condVel - uncondVel)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyStandardCfg(
        ReadOnlySpan<float> condVel,
        ReadOnlySpan<float> uncondVel,
        float guidanceScale,
        Span<float> output)
    {
        int len = ValidateAndGetLength(condVel, uncondVel, output);
        if (len == 0) return;

        float wUncond = 1.0f - guidanceScale;
        FlowMatchingScheduler.LinearCombine2(
            condVel.Slice(0, len), guidanceScale,
            uncondVel.Slice(0, len), wUncond,
            output.Slice(0, len));
    }

    /// <summary>
    /// Computes the CFG-Zero* closed-form optimal projection scalar:
    /// <c>s* = dot(v_cond, v_uncond) / (||v_uncond||_2^2 + eps)</c>
    /// using SIMD-vectorized double-precision accumulation for numerical stability on large latent tensors.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float ComputeOptimalScale(
        ReadOnlySpan<float> condVel,
        ReadOnlySpan<float> uncondVel,
        float eps = 1e-8f)
    {
        int len = Math.Min(condVel.Length, uncondVel.Length);
        if (len <= 0) return 1.0f;

        ComputeDotAndNormSq(condVel.Slice(0, len), uncondVel.Slice(0, len), out double dot, out double uncondNormSq);
        return (float)(dot / (uncondNormSq + eps));
    }

    /// <summary>
    /// Applies CFG-Zero* (Fan et al., 2025):
    /// On steps <c>stepIndex &lt; zeroInitSteps</c>, zeroes <paramref name="output"/> to eliminate early-step ODE drift.
    /// Thereafter computes <c>s* = dot(v_c, v_u) / (||v_u||^2 + eps)</c> and writes
    /// <c>output = s* * v_u + guidanceScale * (v_c - s* * v_u)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyCfgZeroStar(
        ReadOnlySpan<float> condVel,
        ReadOnlySpan<float> uncondVel,
        float guidanceScale,
        int stepIndex,
        Span<float> output,
        out float appliedScale,
        CfgZeroStarOptions? options = null)
    {
        var opt = options ?? CfgZeroStarOptions.Default;
        int len = ValidateAndGetLength(condVel, uncondVel, output);
        if (len == 0)
        {
            appliedScale = 0f;
            return;
        }

        if (ShouldZeroInitStep(stepIndex, opt.ZeroInitSteps))
        {
            output.Slice(0, len).Clear();
            appliedScale = 0f;
            return;
        }

        float eps = opt.Epsilon > 0f ? opt.Epsilon : 1e-8f;
        float sStar = ComputeOptimalScale(condVel.Slice(0, len), uncondVel.Slice(0, len), eps);
        appliedScale = sStar;

        // v_guided = s* * v_u + w * (v_c - s* * v_u) = w * v_c + (1 - w) * s* * v_u
        float wUncond = (1.0f - guidanceScale) * sStar;
        FlowMatchingScheduler.LinearCombine2(
            condVel.Slice(0, len), guidanceScale,
            uncondVel.Slice(0, len), wUncond,
            output.Slice(0, len));
    }

    /// <summary>
    /// Applies Adaptive Projected Guidance (APG; Sadat et al., ICLR 2025):
    /// 1. Guidance update <c>d = v_c - v_u</c>, optionally smoothed with reverse momentum <c>g_t = d + gamma * g_{t-1}</c>.
    /// 2. Orthogonal projection relative to <c>v_c</c>:
    ///    <c>g_parallel = (dot(g_t, v_c) / (||v_c||^2 + eps)) * v_c</c>, <c>g_perp = g_t - g_parallel</c>.
    /// 3. Recombine <c>g_apg = eta * g_parallel + g_perp</c>.
    /// 4. Optional norm cap: <c>g_apg *= min(1, tau / ||g_apg||_2)</c>.
    /// 5. Final guided velocity: <c>output = v_c + (guidanceScale - 1) * g_apg</c>.
    /// Note: setting <c>eta = 1, tau = +Inf, gamma = 0</c> collapses algebraically to Standard CFG.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyAdaptiveProjectedGuidance(
        ReadOnlySpan<float> condVel,
        ReadOnlySpan<float> uncondVel,
        float guidanceScale,
        Span<float> output,
        ApgOptions? options = null,
        ApgMomentumState? momentumState = null)
    {
        var opt = options ?? ApgOptions.Default;
        int len = ValidateAndGetLength(condVel, uncondVel, output);
        if (len == 0) return;

        float eta = opt.ParallelScaleEta;
        float tau = opt.NormThresholdTau;
        float gamma = opt.MomentumGamma;
        float eps = opt.Epsilon > 0f ? opt.Epsilon : 1e-8f;

        ReadOnlySpan<float> vc = condVel.Slice(0, len);
        ReadOnlySpan<float> vu = uncondVel.Slice(0, len);
        Span<float> dst = output.Slice(0, len);

        if (momentumState != null && momentumState.Length < len)
            throw new ArgumentException($"ApgMomentumState length ({momentumState.Length}) < velocity length ({len}).", nameof(momentumState));

        // Step 1: Compute g_t into dst (and update momentum buffer if supplied),
        // while simultaneously computing dot(g_t, v_c) and ||v_c||^2 in one fused pass.
        double dotGc;
        double normSqVc;
        if (momentumState != null)
        {
            Span<float> mom = momentumState.Buffer.Slice(0, len);
            float effectiveGamma = momentumState.IsInitialized ? gamma : 0.0f;
            ComputeDiffWithMomentumAndDot(vc, vu, mom, effectiveGamma, dst, out dotGc, out normSqVc);
            momentumState.MarkInitialized();
        }
        else
        {
            ComputeDiffAndDot(vc, vu, dst, out dotGc, out normSqVc);
        }

        // Step 2 & 3: g_apg = g_t + (eta - 1) * proj * v_c
        // where proj = dot(g_t, v_c) / (||v_c||^2 + eps)
        // Compute g_apg into dst while accumulating ||g_apg||^2 in the same fused pass.
        float projScale = normSqVc > 0.0 ? (float)((eta - 1.0) * (dotGc / (normSqVc + eps))) : 0.0f;
        double apgNormSq = ApplyParallelAdjustmentAndNormSq(dst, vc, projScale);

        // Step 4 & 5: Optional norm threshold tau, then output = v_c + (w - 1) * scale * g_apg
        float clampFactor = 1.0f;
        if (tau > 0.0f && float.IsFinite(tau) && apgNormSq > 0.0)
        {
            double apgNorm = Math.Sqrt(apgNormSq);
            if (apgNorm > tau)
            {
                clampFactor = (float)(tau / apgNorm);
            }
        }

        float deltaWeight = (guidanceScale - 1.0f) * clampFactor;
        ApplyFinalApgCombine(vc, dst, deltaWeight);
    }

    private static int ValidateAndGetLength(ReadOnlySpan<float> condVel, ReadOnlySpan<float> uncondVel, Span<float> output)
    {
        if (condVel.Length != uncondVel.Length)
            throw new ArgumentException($"condVel length ({condVel.Length}) must equal uncondVel length ({uncondVel.Length}).");
        if (output.Length < condVel.Length)
            throw new ArgumentException($"output length ({output.Length}) < velocity length ({condVel.Length}).", nameof(output));
        return condVel.Length;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeDotAndNormSq(ReadOnlySpan<float> a, ReadOnlySpan<float> b, out double dot, out double normSqB)
    {
        int len = a.Length;
        ref float pa = ref MemoryMarshal.GetReference(a);
        ref float pb = ref MemoryMarshal.GetReference(b);

        double accDot = 0.0;
        double accNorm = 0.0;
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vDotLo = Vector512<double>.Zero;
            var vDotHi = Vector512<double>.Zero;
            var vNormLo = Vector512<double>.Zero;
            var vNormHi = Vector512<double>.Zero;

            for (; i <= len - 16; i += 16)
            {
                var va = Vector512.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector512.LoadUnsafe(ref pb, (nuint)i);
                var (vaLo, vaHi) = Vector512.Widen(va);
                var (vbLo, vbHi) = Vector512.Widen(vb);
                vDotLo = Vector512.FusedMultiplyAdd(vaLo, vbLo, vDotLo);
                vDotHi = Vector512.FusedMultiplyAdd(vaHi, vbHi, vDotHi);
                vNormLo = Vector512.FusedMultiplyAdd(vbLo, vbLo, vNormLo);
                vNormHi = Vector512.FusedMultiplyAdd(vbHi, vbHi, vNormHi);
            }

            accDot += Vector512.Sum(vDotLo + vDotHi);
            accNorm += Vector512.Sum(vNormLo + vNormHi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vDotLo = Vector256<double>.Zero;
            var vDotHi = Vector256<double>.Zero;
            var vNormLo = Vector256<double>.Zero;
            var vNormHi = Vector256<double>.Zero;

            for (; i <= len - 8; i += 8)
            {
                var va = Vector256.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector256.LoadUnsafe(ref pb, (nuint)i);
                var (vaLo, vaHi) = Vector256.Widen(va);
                var (vbLo, vbHi) = Vector256.Widen(vb);
                vDotLo = Vector256.FusedMultiplyAdd(vaLo, vbLo, vDotLo);
                vDotHi = Vector256.FusedMultiplyAdd(vaHi, vbHi, vDotHi);
                vNormLo = Vector256.FusedMultiplyAdd(vbLo, vbLo, vNormLo);
                vNormHi = Vector256.FusedMultiplyAdd(vbHi, vbHi, vNormHi);
            }

            accDot += Vector256.Sum(vDotLo + vDotHi);
            accNorm += Vector256.Sum(vNormLo + vNormHi);
        }
        for (; i < len; i++)
        {
            double fa = Unsafe.Add(ref pa, i);
            double fb = Unsafe.Add(ref pb, i);
            accDot += fa * fb;
            accNorm += fb * fb;
        }

        dot = accDot;
        normSqB = accNorm;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeDiffAndDot(
        ReadOnlySpan<float> vc,
        ReadOnlySpan<float> vu,
        Span<float> dstG,
        out double dotGc,
        out double normSqVc)
    {
        int len = vc.Length;
        ref float pc = ref MemoryMarshal.GetReference(vc);
        ref float pu = ref MemoryMarshal.GetReference(vu);
        ref float pg = ref MemoryMarshal.GetReference(dstG);

        double accDot = 0.0;
        double accNorm = 0.0;
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vDotLo = Vector512<double>.Zero;
            var vDotHi = Vector512<double>.Zero;
            var vNormLo = Vector512<double>.Zero;
            var vNormHi = Vector512<double>.Zero;
            for (; i <= len - 16; i += 16)
            {
                var c = Vector512.LoadUnsafe(ref pc, (nuint)i);
                var u = Vector512.LoadUnsafe(ref pu, (nuint)i);
                var g = c - u;
                g.StoreUnsafe(ref pg, (nuint)i);
                var (gLo, gHi) = Vector512.Widen(g);
                var (cLo, cHi) = Vector512.Widen(c);
                vDotLo = Vector512.FusedMultiplyAdd(gLo, cLo, vDotLo);
                vDotHi = Vector512.FusedMultiplyAdd(gHi, cHi, vDotHi);
                vNormLo = Vector512.FusedMultiplyAdd(cLo, cLo, vNormLo);
                vNormHi = Vector512.FusedMultiplyAdd(cHi, cHi, vNormHi);
            }
            accDot += Vector512.Sum(vDotLo + vDotHi);
            accNorm += Vector512.Sum(vNormLo + vNormHi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vDotLo = Vector256<double>.Zero;
            var vDotHi = Vector256<double>.Zero;
            var vNormLo = Vector256<double>.Zero;
            var vNormHi = Vector256<double>.Zero;
            for (; i <= len - 8; i += 8)
            {
                var c = Vector256.LoadUnsafe(ref pc, (nuint)i);
                var u = Vector256.LoadUnsafe(ref pu, (nuint)i);
                var g = c - u;
                g.StoreUnsafe(ref pg, (nuint)i);
                var (gLo, gHi) = Vector256.Widen(g);
                var (cLo, cHi) = Vector256.Widen(c);
                vDotLo = Vector256.FusedMultiplyAdd(gLo, cLo, vDotLo);
                vDotHi = Vector256.FusedMultiplyAdd(gHi, cHi, vDotHi);
                vNormLo = Vector256.FusedMultiplyAdd(cLo, cLo, vNormLo);
                vNormHi = Vector256.FusedMultiplyAdd(cHi, cHi, vNormHi);
            }
            accDot += Vector256.Sum(vDotLo + vDotHi);
            accNorm += Vector256.Sum(vNormLo + vNormHi);
        }
        for (; i < len; i++)
        {
            float c = Unsafe.Add(ref pc, i);
            float g = c - Unsafe.Add(ref pu, i);
            Unsafe.Add(ref pg, i) = g;
            accDot += (double)g * c;
            accNorm += (double)c * c;
        }

        dotGc = accDot;
        normSqVc = accNorm;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeDiffWithMomentumAndDot(
        ReadOnlySpan<float> vc,
        ReadOnlySpan<float> vu,
        Span<float> mom,
        float gamma,
        Span<float> dstG,
        out double dotGc,
        out double normSqVc)
    {
        int len = vc.Length;
        ref float pc = ref MemoryMarshal.GetReference(vc);
        ref float pu = ref MemoryMarshal.GetReference(vu);
        ref float pm = ref MemoryMarshal.GetReference(mom);
        ref float pg = ref MemoryMarshal.GetReference(dstG);

        double accDot = 0.0;
        double accNorm = 0.0;
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vGamma = Vector512.Create(gamma);
            var vDotLo = Vector512<double>.Zero;
            var vDotHi = Vector512<double>.Zero;
            var vNormLo = Vector512<double>.Zero;
            var vNormHi = Vector512<double>.Zero;
            for (; i <= len - 16; i += 16)
            {
                var c = Vector512.LoadUnsafe(ref pc, (nuint)i);
                var u = Vector512.LoadUnsafe(ref pu, (nuint)i);
                var m = Vector512.LoadUnsafe(ref pm, (nuint)i);
                var g = Vector512.FusedMultiplyAdd(vGamma, m, c - u);
                g.StoreUnsafe(ref pm, (nuint)i);
                g.StoreUnsafe(ref pg, (nuint)i);
                var (gLo, gHi) = Vector512.Widen(g);
                var (cLo, cHi) = Vector512.Widen(c);
                vDotLo = Vector512.FusedMultiplyAdd(gLo, cLo, vDotLo);
                vDotHi = Vector512.FusedMultiplyAdd(gHi, cHi, vDotHi);
                vNormLo = Vector512.FusedMultiplyAdd(cLo, cLo, vNormLo);
                vNormHi = Vector512.FusedMultiplyAdd(cHi, cHi, vNormHi);
            }
            accDot += Vector512.Sum(vDotLo + vDotHi);
            accNorm += Vector512.Sum(vNormLo + vNormHi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vGamma = Vector256.Create(gamma);
            var vDotLo = Vector256<double>.Zero;
            var vDotHi = Vector256<double>.Zero;
            var vNormLo = Vector256<double>.Zero;
            var vNormHi = Vector256<double>.Zero;
            for (; i <= len - 8; i += 8)
            {
                var c = Vector256.LoadUnsafe(ref pc, (nuint)i);
                var u = Vector256.LoadUnsafe(ref pu, (nuint)i);
                var m = Vector256.LoadUnsafe(ref pm, (nuint)i);
                var g = Vector256.FusedMultiplyAdd(vGamma, m, c - u);
                g.StoreUnsafe(ref pm, (nuint)i);
                g.StoreUnsafe(ref pg, (nuint)i);
                var (gLo, gHi) = Vector256.Widen(g);
                var (cLo, cHi) = Vector256.Widen(c);
                vDotLo = Vector256.FusedMultiplyAdd(gLo, cLo, vDotLo);
                vDotHi = Vector256.FusedMultiplyAdd(gHi, cHi, vDotHi);
                vNormLo = Vector256.FusedMultiplyAdd(cLo, cLo, vNormLo);
                vNormHi = Vector256.FusedMultiplyAdd(cHi, cHi, vNormHi);
            }
            accDot += Vector256.Sum(vDotLo + vDotHi);
            accNorm += Vector256.Sum(vNormLo + vNormHi);
        }
        for (; i < len; i++)
        {
            float c = Unsafe.Add(ref pc, i);
            float g = (c - Unsafe.Add(ref pu, i)) + gamma * Unsafe.Add(ref pm, i);
            Unsafe.Add(ref pm, i) = g;
            Unsafe.Add(ref pg, i) = g;
            accDot += (double)g * c;
            accNorm += (double)c * c;
        }

        dotGc = accDot;
        normSqVc = accNorm;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static double ApplyParallelAdjustmentAndNormSq(Span<float> g, ReadOnlySpan<float> vc, float projScale)
    {
        int len = g.Length;
        ref float pg = ref MemoryMarshal.GetReference(g);
        ref float pc = ref MemoryMarshal.GetReference(vc);

        double accNormSq = 0.0;
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vScale = Vector512.Create(projScale);
            var vNormLo = Vector512<double>.Zero;
            var vNormHi = Vector512<double>.Zero;
            for (; i <= len - 16; i += 16)
            {
                var vg = Vector512.LoadUnsafe(ref pg, (nuint)i);
                var c = Vector512.LoadUnsafe(ref pc, (nuint)i);
                var adj = Vector512.FusedMultiplyAdd(vScale, c, vg);
                adj.StoreUnsafe(ref pg, (nuint)i);
                var (aLo, aHi) = Vector512.Widen(adj);
                vNormLo = Vector512.FusedMultiplyAdd(aLo, aLo, vNormLo);
                vNormHi = Vector512.FusedMultiplyAdd(aHi, aHi, vNormHi);
            }
            accNormSq += Vector512.Sum(vNormLo + vNormHi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vScale = Vector256.Create(projScale);
            var vNormLo = Vector256<double>.Zero;
            var vNormHi = Vector256<double>.Zero;
            for (; i <= len - 8; i += 8)
            {
                var vg = Vector256.LoadUnsafe(ref pg, (nuint)i);
                var c = Vector256.LoadUnsafe(ref pc, (nuint)i);
                var adj = Vector256.FusedMultiplyAdd(vScale, c, vg);
                adj.StoreUnsafe(ref pg, (nuint)i);
                var (aLo, aHi) = Vector256.Widen(adj);
                vNormLo = Vector256.FusedMultiplyAdd(aLo, aLo, vNormLo);
                vNormHi = Vector256.FusedMultiplyAdd(aHi, aHi, vNormHi);
            }
            accNormSq += Vector256.Sum(vNormLo + vNormHi);
        }
        for (; i < len; i++)
        {
            float adj = Unsafe.Add(ref pg, i) + projScale * Unsafe.Add(ref pc, i);
            Unsafe.Add(ref pg, i) = adj;
            accNormSq += (double)adj * adj;
        }

        return accNormSq;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyFinalApgCombine(ReadOnlySpan<float> vc, Span<float> dstG, float deltaWeight)
    {
        int len = dstG.Length;
        ref float pc = ref MemoryMarshal.GetReference(vc);
        ref float pd = ref MemoryMarshal.GetReference(dstG);

        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vw = Vector512.Create(deltaWeight);
            for (; i <= len - 16; i += 16)
            {
                var c = Vector512.LoadUnsafe(ref pc, (nuint)i);
                var d = Vector512.LoadUnsafe(ref pd, (nuint)i);
                Vector512.FusedMultiplyAdd(vw, d, c).StoreUnsafe(ref pd, (nuint)i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vw = Vector256.Create(deltaWeight);
            for (; i <= len - 8; i += 8)
            {
                var c = Vector256.LoadUnsafe(ref pc, (nuint)i);
                var d = Vector256.LoadUnsafe(ref pd, (nuint)i);
                Vector256.FusedMultiplyAdd(vw, d, c).StoreUnsafe(ref pd, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            Unsafe.Add(ref pd, i) = Unsafe.Add(ref pc, i) + deltaWeight * Unsafe.Add(ref pd, i);
        }
    }
}
