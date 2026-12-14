namespace Glacier.Media.Image;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Supported numerical ODE integration schemes for Rectified Flow / Flow Matching trajectories.
/// </summary>
public enum FlowSolverKind
{
    /// <summary>1st-order explicit Euler (1 NFE/step).</summary>
    Euler = 0,
    /// <summary>2nd-order explicit Heun predictor-corrector (2 NFE/step).</summary>
    Heun = 1,
    /// <summary>2nd-order explicit Midpoint RK2 (2 NFE/step).</summary>
    Midpoint = 2,
    /// <summary>2nd-order multistep DPM-Solver++ 2M adapted for Rectified Flow velocity ODEs (1 NFE/step).</summary>
    DpmSolverPlusPlus2M = 3,
    /// <summary>Unified Predictor-Corrector 2M/3rd-order Lagrange velocity ODE solver (1 NFE/step).</summary>
    UniPc2M = 4
}

/// <summary>
/// Flow Matching (Rectified Flow) ODE Scheduler.
/// Solves the reverse probability flow trajectory from Gaussian noise (t=1.0) to data (t=0.0)
/// using SIMD-accelerated Euler, Heun (RK2), Midpoint (RK2), DPM-Solver++ 2M, and UniPC-2M stepping,
/// with FLUX resolution-dependent dynamic mu time-shifting and RF-Inversion/SDEdit/Inpainting helpers.
/// </summary>
public sealed class FlowMatchingScheduler
{
    public const int DefaultFluxBaseSeqLen = 256;
    public const int DefaultFluxMaxSeqLen = 4096;
    public const float DefaultFluxBaseShift = 0.5f;
    public const float DefaultFluxMaxShift = 1.15f;

    private readonly int _numSteps;
    private readonly float _timeShift;
    private readonly float _mu;
    private readonly bool _useExponentialShift;
    private readonly float[] _timesteps;

    public int NumSteps => _numSteps;
    public float TimeShift => _timeShift;
    public float Mu => _mu;
    public bool UsesDynamicExponentialShift => _useExponentialShift;
    public ReadOnlySpan<float> Timesteps => _timesteps;

    public FlowMatchingScheduler(int numSteps = 4, float timeShift = 1.0f)
    {
        if (numSteps < 1) throw new ArgumentOutOfRangeException(nameof(numSteps), "Steps must be >= 1");
        if (!float.IsFinite(timeShift) || timeShift <= 0f)
            throw new ArgumentOutOfRangeException(nameof(timeShift), "timeShift must be finite and positive.");

        _numSteps = numSteps;
        _timeShift = timeShift;
        _mu = MathF.Log(timeShift);
        _useExponentialShift = false;
        _timesteps = new float[numSteps + 1];

        // Unified FlowMatchEulerDiscreteScheduler formulation across all timeShift values (Wan 2.1 / Flux / SD3)
        for (int i = 0; i <= numSteps; i++)
        {
            float s = 1.0f - (float)i / numSteps;
            _timesteps[i] = ApplyTimeShift(s, _timeShift);
        }
    }

    private FlowMatchingScheduler(float[] timesteps, float timeShift, float mu, bool useExponentialShift)
    {
        _timesteps = timesteps;
        _numSteps = timesteps.Length - 1;
        _timeShift = timeShift;
        _mu = mu;
        _useExponentialShift = useExponentialShift;
    }

    /// <summary>
    /// Creates a scheduler using FLUX.1-dev / FLUX.2 resolution-dependent dynamic exponential time-shifting.
    /// </summary>
    public static FlowMatchingScheduler CreateFluxDynamic(
        int numSteps,
        int width,
        int height,
        float baseShift = DefaultFluxBaseShift,
        float maxShift = DefaultFluxMaxShift,
        int baseSeqLen = DefaultFluxBaseSeqLen,
        int maxSeqLen = DefaultFluxMaxSeqLen,
        float sigmaPower = 1.0f)
    {
        if (numSteps < 1) throw new ArgumentOutOfRangeException(nameof(numSteps), "Steps must be >= 1");
        if (width < 16 || height < 16) throw new ArgumentOutOfRangeException(nameof(width), "Width and height must be >= 16.");
        if (!float.IsFinite(sigmaPower) || sigmaPower <= 0f)
            throw new ArgumentOutOfRangeException(nameof(sigmaPower), "sigmaPower must be finite and positive.");

        float mu = ComputeFluxTimeShiftMu(width, height, baseShift, maxShift, baseSeqLen, maxSeqLen);
        var timesteps = new float[numSteps + 1];
        for (int i = 0; i <= numSteps; i++)
        {
            float t = 1.0f - (float)i / numSteps;
            timesteps[i] = ApplyFluxExponentialTimeShift(t, mu, sigmaPower);
        }

        return new FlowMatchingScheduler(timesteps, MathF.Exp(mu), mu, useExponentialShift: true);
    }

    /// <summary>
    /// Creates a scheduler from an explicit custom sigma/timestep trajectory (descending for generation,
    /// ascending for RF-Inversion).
    /// </summary>
    public static FlowMatchingScheduler CreateWithTimesteps(ReadOnlySpan<float> timesteps, float timeShift = 1.0f)
    {
        if (timesteps.Length < 2)
            throw new ArgumentException("At least 2 timestep endpoints (1 step) are required.", nameof(timesteps));

        float[] copy = timesteps.ToArray();
        return new FlowMatchingScheduler(copy, timeShift, MathF.Log(MathF.Max(timeShift, 1e-6f)), useExponentialShift: false);
    }

    /// <summary>
    /// Builds an ascending forward-ODE timestep schedule [0.0 -&gt; 1.0] for deterministic ReFlow / RF-Inversion.
    /// </summary>
    public static float[] BuildInversionTimesteps(int numSteps, float timeShift = 1.0f)
    {
        if (numSteps < 1) throw new ArgumentOutOfRangeException(nameof(numSteps), "Steps must be >= 1");
        if (!float.IsFinite(timeShift) || timeShift <= 0f)
            throw new ArgumentOutOfRangeException(nameof(timeShift), "timeShift must be finite and positive.");

        var forward = new float[numSteps + 1];
        for (int i = 0; i <= numSteps; i++)
        {
            float s = (float)i / numSteps;
            forward[i] = ApplyTimeShift(s, timeShift);
        }
        return forward;
    }

    /// <summary>
    /// Returns a sliced sub-schedule starting from the SDEdit Img2Img strength in (0, 1].
    /// A strength of 1.0 returns the full schedule; 0.5 starts midway along the trajectory.
    /// </summary>
    public ReadOnlySpan<float> SliceForStrength(float strength)
    {
        if (!float.IsFinite(strength) || strength <= 0f || strength > 1f)
            throw new ArgumentOutOfRangeException(nameof(strength), "Strength must be in (0, 1].");

        int effectiveSteps = Math.Clamp((int)MathF.Round(_numSteps * strength), 1, _numSteps);
        int startIndex = _numSteps - effectiveSteps;
        return _timesteps.AsSpan(startIndex);
    }

    /// <summary>
    /// Computes FLUX.1-dev / FLUX.2 dynamic resolution shift parameter <c>mu</c> from image pixel dimensions:
    /// <c>imageSeqLen = (width / 16) * (height / 16)</c>, <c>mu = m * imageSeqLen + b</c>.
    /// Matches Hugging Face Diffusers <c>calculate_shift</c> (256x256 -&gt; 0.50, 512x512 -&gt; 0.63, 1024x1024 -&gt; 1.15).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ComputeFluxTimeShiftMu(
        int width,
        int height,
        float baseShift = DefaultFluxBaseShift,
        float maxShift = DefaultFluxMaxShift,
        int baseSeqLen = DefaultFluxBaseSeqLen,
        int maxSeqLen = DefaultFluxMaxSeqLen)
    {
        if (width < 16) throw new ArgumentOutOfRangeException(nameof(width), "Width must be >= 16.");
        if (height < 16) throw new ArgumentOutOfRangeException(nameof(height), "Height must be >= 16.");

        int imageSeqLen = (width / 16) * (height / 16);
        return ComputeFluxTimeShiftMuForTokens(imageSeqLen, baseShift, maxShift, baseSeqLen, maxSeqLen);
    }

    /// <summary>
    /// Computes FLUX dynamic time-shift <c>mu</c> directly from the packed image token sequence length.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ComputeFluxTimeShiftMuForTokens(
        int imageSeqLen,
        float baseShift = DefaultFluxBaseShift,
        float maxShift = DefaultFluxMaxShift,
        int baseSeqLen = DefaultFluxBaseSeqLen,
        int maxSeqLen = DefaultFluxMaxSeqLen)
    {
        if (imageSeqLen <= 0) throw new ArgumentOutOfRangeException(nameof(imageSeqLen), "imageSeqLen must be positive.");
        if (maxSeqLen <= baseSeqLen) throw new ArgumentException("maxSeqLen must be > baseSeqLen.", nameof(maxSeqLen));

        float m = (maxShift - baseShift) / (maxSeqLen - baseSeqLen);
        float b = baseShift - m * baseSeqLen;
        return imageSeqLen * m + b;
    }

    /// <summary>
    /// Applies FLUX exponential time-shifting:
    /// <c>t_shifted = exp(mu) / (exp(mu) + (1 / t - 1)^sigma)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ApplyFluxExponentialTimeShift(float t, float mu, float sigma = 1.0f)
    {
        if (t <= 0.0f) return 0.0f;
        if (t >= 1.0f) return 1.0f;

        float expMu = MathF.Exp(mu);
        if (MathF.Abs(sigma - 1.0f) < 1e-6f)
        {
            return (expMu * t) / (1.0f + (expMu - 1.0f) * t);
        }

        float odds = (1.0f / t) - 1.0f;
        return expMu / (expMu + MathF.Pow(odds, sigma));
    }

    /// <summary>
    /// Computes the Flux/SD3/Wan rational resolution-dependent time-shift function:
    /// <c>t_shifted = (shift * t) / (1 + (shift - 1) * t)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ApplyTimeShift(float t, float shift)
    {
        if (MathF.Abs(shift - 1.0f) < 1e-5f) return t;
        return (shift * t) / (1.0f + (shift - 1.0f) * t);
    }

    /// <summary>
    /// Executes a single first-order SIMD-accelerated Euler integration step along the predicted velocity field:
    /// <c>x_{t + dt} = x_t + dt * v_theta(x_t, t)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Step(
        Span<float> latents,
        ReadOnlySpan<float> velocity,
        float currentT,
        float nextT)
    {
        float dt = nextT - currentT; // Negative during reverse denoising since currentT > nextT
        int len = Math.Min(latents.Length, velocity.Length);
        AxpyInPlace(latents.Slice(0, len), velocity.Slice(0, len), dt);
    }

    /// <summary>
    /// Heun (2nd-order RK2) predictor stage: <c>predictedLatents = latents + (nextT - currentT) * v0</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void StepHeunPredict(
        ReadOnlySpan<float> latents,
        ReadOnlySpan<float> v0,
        float currentT,
        float nextT,
        Span<float> predictedLatents)
    {
        float dt = nextT - currentT;
        int len = Math.Min(latents.Length, Math.Min(v0.Length, predictedLatents.Length));
        LinearCombine2(latents.Slice(0, len), 1.0f, v0.Slice(0, len), dt, predictedLatents.Slice(0, len));
    }

    /// <summary>
    /// Heun (2nd-order RK2) corrector stage: <c>latents += 0.5 * (nextT - currentT) * (v0 + v1)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void StepHeunCorrect(
        Span<float> latents,
        ReadOnlySpan<float> v0,
        ReadOnlySpan<float> v1,
        float currentT,
        float nextT)
    {
        float halfDt = 0.5f * (nextT - currentT);
        int len = Math.Min(latents.Length, Math.Min(v0.Length, v1.Length));
        AddWeighted2InPlace(latents.Slice(0, len), v0.Slice(0, len), halfDt, v1.Slice(0, len), halfDt);
    }

    /// <summary>
    /// Midpoint (2nd-order RK2) predictor stage: <c>midLatents = latents + 0.5 * (nextT - currentT) * v0</c>.
    /// Evaluate model velocity at <c>tMid = 0.5 * (currentT + nextT)</c>, then call <see cref="StepMidpointCorrect"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void StepMidpointPredict(
        ReadOnlySpan<float> latents,
        ReadOnlySpan<float> v0,
        float currentT,
        float nextT,
        Span<float> midLatents)
    {
        float halfDt = 0.5f * (nextT - currentT);
        int len = Math.Min(latents.Length, Math.Min(v0.Length, midLatents.Length));
        LinearCombine2(latents.Slice(0, len), 1.0f, v0.Slice(0, len), halfDt, midLatents.Slice(0, len));
    }

    /// <summary>
    /// Midpoint (2nd-order RK2) final stage: <c>latents += (nextT - currentT) * vMid</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void StepMidpointCorrect(
        Span<float> latents,
        ReadOnlySpan<float> vMid,
        float currentT,
        float nextT)
    {
        Step(latents, vMid, currentT, nextT);
    }

    /// <summary>
    /// Executes a single 1-NFE/step 2nd-order multistep DPM-Solver++ 2M step adapted for Rectified Flow velocity ODEs:
    /// <c>x_{i+1} = x_i + h_i * ((1 + r/2) * v_i - (r/2) * v_{i-1})</c>, where <c>r = h_i / h_{i-1}</c>.
    /// Handles arbitrary non-uniform mu-shifted timestep grids.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void StepDpmSolverPlusPlus2M(
        Span<float> latents,
        ReadOnlySpan<float> currentVelocity,
        ReadOnlySpan<float> previousVelocity,
        float prevT,
        float currentT,
        float nextT)
    {
        float h = nextT - currentT;
        float hPrev = currentT - prevT;
        int len = Math.Min(latents.Length, Math.Min(currentVelocity.Length, previousVelocity.Length));

        if (MathF.Abs(hPrev) < 1e-8f)
        {
            AxpyInPlace(latents.Slice(0, len), currentVelocity.Slice(0, len), h);
            return;
        }

        float r = h / hPrev;
        float cCurr = h * (1.0f + 0.5f * r);
        float cPrev = -0.5f * h * r;
        AddWeighted2InPlace(latents.Slice(0, len), currentVelocity.Slice(0, len), cCurr, previousVelocity.Slice(0, len), cPrev);
    }

    /// <summary>
    /// Computes the rectified-flow linear interpolation noise state:
    /// <c>x_t = (1 - t) * cleanLatents + t * noise</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AddFlowNoise(
        ReadOnlySpan<float> cleanLatents,
        ReadOnlySpan<float> noise,
        float t,
        Span<float> noisyOut)
    {
        int len = Math.Min(cleanLatents.Length, Math.Min(noise.Length, noisyOut.Length));
        LinearCombine2(cleanLatents.Slice(0, len), 1.0f - t, noise.Slice(0, len), t, noisyOut.Slice(0, len));
    }

    /// <summary>
    /// Computes the controlled RF-Inversion (Rout et al., ICLR 2025) velocity field:
    /// <c>v_inv = v_model + eta * ((targetNoise - x_t) / max(1 - t, minDenom) - v_model)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ComputeRfInversionVelocity(
        ReadOnlySpan<float> latents,
        ReadOnlySpan<float> modelVelocity,
        ReadOnlySpan<float> targetNoise,
        float currentT,
        float eta,
        Span<float> outputVelocity,
        float minDenom = 1e-4f)
    {
        int len = Math.Min(latents.Length, Math.Min(modelVelocity.Length, Math.Min(targetNoise.Length, outputVelocity.Length)));
        if (len <= 0) return;

        float denom = MathF.Max(1.0f - currentT, minDenom);
        float alpha = eta / denom;
        float oneMinusEta = 1.0f - eta;

        ref float pLat = ref MemoryMarshal.GetReference(latents);
        ref float pMod = ref MemoryMarshal.GetReference(modelVelocity);
        ref float pNoise = ref MemoryMarshal.GetReference(targetNoise);
        ref float pOut = ref MemoryMarshal.GetReference(outputVelocity);

        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vAlpha = Vector512.Create(alpha);
            var vOneMinusEta = Vector512.Create(oneMinusEta);
            for (; i <= len - 16; i += 16)
            {
                var vx = Vector512.LoadUnsafe(ref pLat, (nuint)i);
                var vm = Vector512.LoadUnsafe(ref pMod, (nuint)i);
                var vn = Vector512.LoadUnsafe(ref pNoise, (nuint)i);
                var vRes = Vector512.FusedMultiplyAdd(vOneMinusEta, vm, (vn - vx) * vAlpha);
                vRes.StoreUnsafe(ref pOut, (nuint)i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vAlpha = Vector256.Create(alpha);
            var vOneMinusEta = Vector256.Create(oneMinusEta);
            for (; i <= len - 8; i += 8)
            {
                var vx = Vector256.LoadUnsafe(ref pLat, (nuint)i);
                var vm = Vector256.LoadUnsafe(ref pMod, (nuint)i);
                var vn = Vector256.LoadUnsafe(ref pNoise, (nuint)i);
                var vRes = Vector256.FusedMultiplyAdd(vOneMinusEta, vm, (vn - vx) * vAlpha);
                vRes.StoreUnsafe(ref pOut, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            float x = Unsafe.Add(ref pLat, i);
            float m = Unsafe.Add(ref pMod, i);
            float n = Unsafe.Add(ref pNoise, i);
            Unsafe.Add(ref pOut, i) = oneMinusEta * m + alpha * (n - x);
        }
    }

    /// <summary>
    /// Applies soft-mask latent compositing for Flow-Matching inpainting:
    /// <c>latents[c, p] = mask[p] * latents[c, p] + (1 - mask[p]) * ((1 - t) * knownClean[c, p] + t * noise[c, p])</c>.
    /// Mask values of 1.0 indicate generated/inpainted regions; 0.0 preserves the known source image.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ApplyInpaintMask(
        Span<float> latents,
        ReadOnlySpan<float> knownCleanLatents,
        ReadOnlySpan<float> noise,
        ReadOnlySpan<float> latentMask,
        int channels,
        int spatialCount,
        float t)
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (spatialCount <= 0) throw new ArgumentOutOfRangeException(nameof(spatialCount));

        int total = checked(channels * spatialCount);
        if (latents.Length < total) throw new ArgumentException("latents length too small.", nameof(latents));
        if (knownCleanLatents.Length < total) throw new ArgumentException("knownCleanLatents length too small.", nameof(knownCleanLatents));
        if (noise.Length < total) throw new ArgumentException("noise length too small.", nameof(noise));
        if (latentMask.Length < spatialCount) throw new ArgumentException("latentMask length too small.", nameof(latentMask));

        float oneMinusT = 1.0f - t;
        ref float pLat = ref MemoryMarshal.GetReference(latents);
        ref float pClean = ref MemoryMarshal.GetReference(knownCleanLatents);
        ref float pNoise = ref MemoryMarshal.GetReference(noise);
        ref float pMask = ref MemoryMarshal.GetReference(latentMask);

        for (int c = 0; c < channels; c++)
        {
            nuint chOff = (nuint)(c * spatialCount);
            int p = 0;
            if (Vector512.IsHardwareAccelerated && spatialCount >= 16)
            {
                var vT = Vector512.Create(t);
                var vOneMinusT = Vector512.Create(oneMinusT);
                var vOne = Vector512<float>.One;
                for (; p <= spatialCount - 16; p += 16)
                {
                    nuint idx = chOff + (nuint)p;
                    var m = Vector512.LoadUnsafe(ref pMask, (nuint)p);
                    var gen = Vector512.LoadUnsafe(ref pLat, idx);
                    var clean = Vector512.LoadUnsafe(ref pClean, idx);
                    var eps = Vector512.LoadUnsafe(ref pNoise, idx);
                    var knownNoisy = Vector512.FusedMultiplyAdd(vOneMinusT, clean, vT * eps);
                    var blended = Vector512.FusedMultiplyAdd(m, gen, (vOne - m) * knownNoisy);
                    blended.StoreUnsafe(ref pLat, idx);
                }
            }
            if (Vector256.IsHardwareAccelerated && p <= spatialCount - 8)
            {
                var vT = Vector256.Create(t);
                var vOneMinusT = Vector256.Create(oneMinusT);
                var vOne = Vector256<float>.One;
                for (; p <= spatialCount - 8; p += 8)
                {
                    nuint idx = chOff + (nuint)p;
                    var m = Vector256.LoadUnsafe(ref pMask, (nuint)p);
                    var gen = Vector256.LoadUnsafe(ref pLat, idx);
                    var clean = Vector256.LoadUnsafe(ref pClean, idx);
                    var eps = Vector256.LoadUnsafe(ref pNoise, idx);
                    var knownNoisy = Vector256.FusedMultiplyAdd(vOneMinusT, clean, vT * eps);
                    var blended = Vector256.FusedMultiplyAdd(m, gen, (vOne - m) * knownNoisy);
                    blended.StoreUnsafe(ref pLat, idx);
                }
            }
            for (; p < spatialCount; p++)
            {
                nuint idx = chOff + (nuint)p;
                float m = Unsafe.Add(ref pMask, p);
                float knownNoisy = oneMinusT * Unsafe.Add(ref pClean, idx) + t * Unsafe.Add(ref pNoise, idx);
                Unsafe.Add(ref pLat, idx) = m * Unsafe.Add(ref pLat, idx) + (1.0f - m) * knownNoisy;
            }
        }
    }

    /// <summary>
    /// Creates a reusable zero-allocation multistep solver state for <see cref="FlowSolverKind.DpmSolverPlusPlus2M"/>
    /// and <see cref="FlowSolverKind.UniPc2M"/> trajectories.
    /// </summary>
    public static FlowMultistepSolver CreateMultistepSolver(FlowSolverKind kind, int latentLength)
        => new(kind, latentLength);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AxpyInPlace(Span<float> y, ReadOnlySpan<float> x, float a)
    {
        int len = Math.Min(y.Length, x.Length);
        if (len <= 0) return;

        ref float py = ref MemoryMarshal.GetReference(y);
        ref float px = ref MemoryMarshal.GetReference(x);

        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var va = Vector512.Create(a);
            for (; i <= len - 16; i += 16)
            {
                var vy = Vector512.LoadUnsafe(ref py, (nuint)i);
                var vx = Vector512.LoadUnsafe(ref px, (nuint)i);
                Vector512.FusedMultiplyAdd(va, vx, vy).StoreUnsafe(ref py, (nuint)i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var va = Vector256.Create(a);
            for (; i <= len - 8; i += 8)
            {
                var vy = Vector256.LoadUnsafe(ref py, (nuint)i);
                var vx = Vector256.LoadUnsafe(ref px, (nuint)i);
                Vector256.FusedMultiplyAdd(va, vx, vy).StoreUnsafe(ref py, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            Unsafe.Add(ref py, i) += a * Unsafe.Add(ref px, i);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void LinearCombine2(
        ReadOnlySpan<float> a, float wa,
        ReadOnlySpan<float> b, float wb,
        Span<float> dst)
    {
        int len = dst.Length;
        if (len <= 0) return;

        ref float pa = ref MemoryMarshal.GetReference(a);
        ref float pb = ref MemoryMarshal.GetReference(b);
        ref float pd = ref MemoryMarshal.GetReference(dst);

        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vwa = Vector512.Create(wa);
            var vwb = Vector512.Create(wb);
            for (; i <= len - 16; i += 16)
            {
                var va = Vector512.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector512.LoadUnsafe(ref pb, (nuint)i);
                Vector512.FusedMultiplyAdd(vwa, va, vwb * vb).StoreUnsafe(ref pd, (nuint)i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vwa = Vector256.Create(wa);
            var vwb = Vector256.Create(wb);
            for (; i <= len - 8; i += 8)
            {
                var va = Vector256.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector256.LoadUnsafe(ref pb, (nuint)i);
                Vector256.FusedMultiplyAdd(vwa, va, vwb * vb).StoreUnsafe(ref pd, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            Unsafe.Add(ref pd, i) = wa * Unsafe.Add(ref pa, i) + wb * Unsafe.Add(ref pb, i);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AddWeighted2InPlace(
        Span<float> dst,
        ReadOnlySpan<float> a, float wa,
        ReadOnlySpan<float> b, float wb)
    {
        int len = dst.Length;
        if (len <= 0) return;

        ref float pd = ref MemoryMarshal.GetReference(dst);
        ref float pa = ref MemoryMarshal.GetReference(a);
        ref float pb = ref MemoryMarshal.GetReference(b);

        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vwa = Vector512.Create(wa);
            var vwb = Vector512.Create(wb);
            for (; i <= len - 16; i += 16)
            {
                var vd = Vector512.LoadUnsafe(ref pd, (nuint)i);
                var va = Vector512.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector512.LoadUnsafe(ref pb, (nuint)i);
                vd = Vector512.FusedMultiplyAdd(vwa, va, vd);
                vd = Vector512.FusedMultiplyAdd(vwb, vb, vd);
                vd.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vwa = Vector256.Create(wa);
            var vwb = Vector256.Create(wb);
            for (; i <= len - 8; i += 8)
            {
                var vd = Vector256.LoadUnsafe(ref pd, (nuint)i);
                var va = Vector256.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector256.LoadUnsafe(ref pb, (nuint)i);
                vd = Vector256.FusedMultiplyAdd(vwa, va, vd);
                vd = Vector256.FusedMultiplyAdd(vwb, vb, vd);
                vd.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            Unsafe.Add(ref pd, i) += wa * Unsafe.Add(ref pa, i) + wb * Unsafe.Add(ref pb, i);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void LinearCombineBaseAnd3(
        ReadOnlySpan<float> baseVec,
        ReadOnlySpan<float> v0, float w0,
        ReadOnlySpan<float> v1, float w1,
        ReadOnlySpan<float> v2, float w2,
        Span<float> dst)
    {
        int len = dst.Length;
        if (len <= 0) return;

        ref float pBase = ref MemoryMarshal.GetReference(baseVec);
        ref float p0 = ref MemoryMarshal.GetReference(v0);
        ref float p1 = ref MemoryMarshal.GetReference(v1);
        ref float p2 = ref MemoryMarshal.GetReference(v2);
        ref float pd = ref MemoryMarshal.GetReference(dst);

        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vw0 = Vector512.Create(w0);
            var vw1 = Vector512.Create(w1);
            var vw2 = Vector512.Create(w2);
            for (; i <= len - 16; i += 16)
            {
                var acc = Vector512.LoadUnsafe(ref pBase, (nuint)i);
                acc = Vector512.FusedMultiplyAdd(vw0, Vector512.LoadUnsafe(ref p0, (nuint)i), acc);
                acc = Vector512.FusedMultiplyAdd(vw1, Vector512.LoadUnsafe(ref p1, (nuint)i), acc);
                acc = Vector512.FusedMultiplyAdd(vw2, Vector512.LoadUnsafe(ref p2, (nuint)i), acc);
                acc.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vw0 = Vector256.Create(w0);
            var vw1 = Vector256.Create(w1);
            var vw2 = Vector256.Create(w2);
            for (; i <= len - 8; i += 8)
            {
                var acc = Vector256.LoadUnsafe(ref pBase, (nuint)i);
                acc = Vector256.FusedMultiplyAdd(vw0, Vector256.LoadUnsafe(ref p0, (nuint)i), acc);
                acc = Vector256.FusedMultiplyAdd(vw1, Vector256.LoadUnsafe(ref p1, (nuint)i), acc);
                acc = Vector256.FusedMultiplyAdd(vw2, Vector256.LoadUnsafe(ref p2, (nuint)i), acc);
                acc.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            Unsafe.Add(ref pd, i) = Unsafe.Add(ref pBase, i)
                + w0 * Unsafe.Add(ref p0, i)
                + w1 * Unsafe.Add(ref p1, i)
                + w2 * Unsafe.Add(ref p2, i);
        }
    }
}

/// <summary>
/// Reusable zero-allocation multistep solver state for 1-NFE/step Rectified Flow solvers
/// (<see cref="FlowSolverKind.Euler"/>, <see cref="FlowSolverKind.DpmSolverPlusPlus2M"/>,
/// and <see cref="FlowSolverKind.UniPc2M"/>).
/// Supports arbitrary non-uniform mu-shifted timestep grids.
/// </summary>
public sealed class FlowMultistepSolver
{
    private readonly FlowSolverKind _kind;
    private readonly int _length;
    private readonly float[] _vPrev1;
    private readonly float[] _vPrev2;
    private readonly float[] _lastCorrectedX;
    private float _tPrev1;
    private float _tPrev2;
    private int _historyCount;

    public FlowSolverKind Kind => _kind;
    public int Length => _length;
    public int StepCount => _historyCount;

    public FlowMultistepSolver(FlowSolverKind kind, int latentLength)
    {
        if (latentLength <= 0) throw new ArgumentOutOfRangeException(nameof(latentLength));
        if (kind is FlowSolverKind.Heun or FlowSolverKind.Midpoint)
            throw new ArgumentException($"Solver '{kind}' is a 2-stage Runge-Kutta method; use StepHeunPredict/Correct or StepMidpointPredict/Correct.", nameof(kind));

        _kind = kind;
        _length = latentLength;
        _vPrev1 = kind == FlowSolverKind.Euler ? Array.Empty<float>() : new float[latentLength];
        _vPrev2 = kind == FlowSolverKind.UniPc2M ? new float[latentLength] : Array.Empty<float>();
        _lastCorrectedX = kind == FlowSolverKind.UniPc2M ? new float[latentLength] : Array.Empty<float>();
    }

    public void Reset()
    {
        _historyCount = 0;
        _tPrev1 = 0f;
        _tPrev2 = 0f;
    }

    /// <summary>
    /// Advances <paramref name="latents"/> from <paramref name="currentT"/> to <paramref name="nextT"/>
    /// given the velocity evaluated at <paramref name="currentT"/> with zero heap allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Step(Span<float> latents, ReadOnlySpan<float> velocity, float currentT, float nextT)
    {
        if (latents.Length < _length) throw new ArgumentException("latents length < solver Length.", nameof(latents));
        if (velocity.Length < _length) throw new ArgumentException("velocity length < solver Length.", nameof(velocity));

        Span<float> x = latents.Slice(0, _length);
        ReadOnlySpan<float> v = velocity.Slice(0, _length);

        if (_kind == FlowSolverKind.Euler)
        {
            FlowMatchingScheduler.Step(x, v, currentT, nextT);
            _historyCount++;
            return;
        }

        if (_kind == FlowSolverKind.DpmSolverPlusPlus2M)
        {
            if (_historyCount == 0)
            {
                FlowMatchingScheduler.Step(x, v, currentT, nextT);
            }
            else
            {
                FlowMatchingScheduler.StepDpmSolverPlusPlus2M(x, v, _vPrev1, _tPrev1, currentT, nextT);
            }

            v.CopyTo(_vPrev1);
            _tPrev1 = currentT;
            _historyCount++;
            return;
        }

        // UniPC-2M (1 NFE/step):
        // Step 0: Euler predictor from x_0 -> x_1^(p); store x_0, v_0, t_0.
        // Step 1: AM2 (trapezoidal) corrector x_0 -> x_1^(c) using (v_0, v_1),
        //         then AB2 predictor x_1^(c) -> x_2^(p).
        // Step i >= 2: Exact non-uniform AM3 (3-point Lagrange) corrector x_{i-1}^(c) -> x_i^(c) using (v_{i-2}, v_{i-1}, v_i),
        //              then exact non-uniform AB3 (3-point Lagrange) predictor x_i^(c) -> x_{i+1}^(p).
        if (_historyCount == 0)
        {
            x.CopyTo(_lastCorrectedX);
            FlowMatchingScheduler.Step(x, v, currentT, nextT);
            v.CopyTo(_vPrev1);
            _tPrev1 = currentT;
            _historyCount = 1;
            return;
        }

        float hCurr = currentT - _tPrev1;
        float hNext = nextT - currentT;

        if (_historyCount == 1)
        {
            // Corrector: x_1^(c) = x_0 + 0.5 * hCurr * (v_0 + v_1)
            float halfH = 0.5f * hCurr;
            FlowMatchingScheduler.AddWeighted2InPlace(_lastCorrectedX, _vPrev1, halfH, v, halfH);

            // Predictor (AB2): x_2^(p) = x_1^(c) + hNext * ((1 + r/2) * v_1 - (r/2) * v_0)
            _lastCorrectedX.AsSpan().CopyTo(x);
            FlowMatchingScheduler.StepDpmSolverPlusPlus2M(x, v, _vPrev1, _tPrev1, currentT, nextT);

            _vPrev1.AsSpan().CopyTo(_vPrev2);
            _tPrev2 = _tPrev1;
            v.CopyTo(_vPrev1);
            _tPrev1 = currentT;
            _historyCount = 2;
            return;
        }

        // General step i >= 2 with non-uniform grid points (t_{i-2}, t_{i-1}, t_i) -> t_{i+1}
        double h = (double)currentT - _tPrev1;
        double hPrev = (double)_tPrev1 - _tPrev2;
        double hn = (double)nextT - currentT;
        double hSpan = h + hPrev;

        if (Math.Abs(h) < 1e-9 || Math.Abs(hPrev) < 1e-9 || Math.Abs(hSpan) < 1e-9)
        {
            _lastCorrectedX.AsSpan().CopyTo(x);
            FlowMatchingScheduler.Step(x, v, currentT, nextT);
            _vPrev1.AsSpan().CopyTo(_vPrev2);
            _tPrev2 = _tPrev1;
            v.CopyTo(_vPrev1);
            _tPrev1 = currentT;
            _historyCount++;
            return;
        }

        // Exact 3-point Lagrange (AM3) corrector on [t_{i-1}, t_i]:
        // integral = (h/2)*(v_{i-1} + v_i) - (h^3 / 6) * D_2
        // where D_2 = ((v_i - v_{i-1})/h - (v_{i-1} - v_{i-2})/hPrev) / (h + hPrev)
        double cD2Corr = -(h * h * h) / (6.0 * hSpan);
        float wCorr0 = (float)(0.5 * h + cD2Corr / h);
        float wCorr1 = (float)(0.5 * h - cD2Corr * (1.0 / h + 1.0 / hPrev));
        float wCorr2 = (float)(cD2Corr / hPrev);

        FlowMatchingScheduler.LinearCombineBaseAnd3(
            _lastCorrectedX,
            v, wCorr0,
            _vPrev1, wCorr1,
            _vPrev2, wCorr2,
            _lastCorrectedX);

        // Exact 3-point Lagrange (AB3) predictor on [t_i, t_{i+1}]:
        // integral = hn*v_i + (hn^2/2)*(v_i - v_{i-1})/h + (hn^3/3 + h*hn^2/2)*D_2
        double cD1Pred = (hn * hn) / (2.0 * h);
        double cD2Pred = (hn * hn * (hn / 3.0 + 0.5 * h)) / hSpan;
        float wPred0 = (float)(hn + cD1Pred + cD2Pred / h);
        float wPred1 = (float)(-cD1Pred - cD2Pred * (1.0 / h + 1.0 / hPrev));
        float wPred2 = (float)(cD2Pred / hPrev);

        FlowMatchingScheduler.LinearCombineBaseAnd3(
            _lastCorrectedX,
            v, wPred0,
            _vPrev1, wPred1,
            _vPrev2, wPred2,
            x);

        _vPrev1.AsSpan().CopyTo(_vPrev2);
        _tPrev2 = _tPrev1;
        v.CopyTo(_vPrev1);
        _tPrev1 = currentT;
        _historyCount++;
    }
}
