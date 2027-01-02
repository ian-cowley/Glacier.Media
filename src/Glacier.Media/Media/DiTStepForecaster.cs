namespace Glacier.Media;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Training-free Diffusion Transformer (DiT) step-acceleration strategies shared across
/// FLUX image and Wan 2.1 video backbones.
/// </summary>
public enum DiTForecastMode
{
    /// <summary>Exact full evaluation of every transformer block on every step.</summary>
    Disabled = 0,
    /// <summary>First-Block Cache (ParaAttention): skip blocks 1..N-1 when relative L1 drift &lt; threshold, reusing last residual.</summary>
    FirstBlockCache = 1,
    /// <summary>TeaCache (Liu et al., CVPR 2025): polynomial-rescaled accumulated L1 drift gating + residual reuse.</summary>
    TeaCache = 2,
    /// <summary>TaylorSeer-Lite (Liu et al., ICCV 2025): Order-1/Order-2 Newton divided-difference residual forecasting on non-uniform grids.</summary>
    TaylorSeer = 3,
    /// <summary>MagCache (NeurIPS 2025): magnitude-ratio drift gating for non-distilled trajectories (&gt;= 16 steps; strictly disabled on &lt;= 8-step distilled LoRA).</summary>
    MagCache = 4
}

/// <summary>
/// Calibrated TeaCache polynomial rescaling presets (<c>c4*x^4 + c3*x^3 + c2*x^2 + c1*x + c0</c>)
/// and threshold defaults for major DiT architectures.
/// </summary>
public readonly struct DiTForecastPreset
{
    public readonly string Name;
    public readonly float C4;
    public readonly float C3;
    public readonly float C2;
    public readonly float C1;
    public readonly float C0;
    public readonly float DefaultThreshold;

    public DiTForecastPreset(string name, float c4, float c3, float c2, float c1, float c0, float defaultThreshold)
    {
        Name = name;
        C4 = c4;
        C3 = c3;
        C2 = c2;
        C1 = c1;
        C0 = c0;
        DefaultThreshold = defaultThreshold;
    }

    /// <summary>FLUX.1 (dev / schnell) TeaCache polynomial preset (Liu et al., CVPR 2025).</summary>
    public static readonly DiTForecastPreset Flux1 = new(
        "FLUX.1",
        498.651651f, -283.781631f, 55.8554382f, -3.82021401f, 0.264230861f,
        defaultThreshold: 0.25f);

    /// <summary>Wan 2.1 T2V 1.3B timestep-embedding TeaCache polynomial preset.</summary>
    public static readonly DiTForecastPreset Wan21T2v1_3B = new(
        "Wan2.1-T2V-1.3B",
        2396.76752f, -1311.10545f, 201.331979f, -8.29855975f, 0.137887774f,
        defaultThreshold: 0.08f);

    /// <summary>Wan 2.1 T2V 1.3B modulated-input TeaCache polynomial preset.</summary>
    public static readonly DiTForecastPreset Wan21T2v1_3BModulated = new(
        "Wan2.1-T2V-1.3B-Mod",
        -112.343328f, 150.680483f, -51.5023303f, 6.24892431f, 0.0685022158f,
        defaultThreshold: 0.08f);

    /// <summary>Wan 2.1 T2V 14B TeaCache polynomial preset.</summary>
    public static readonly DiTForecastPreset Wan21T2v14B = new(
        "Wan2.1-T2V-14B",
        -5784.54975374f, 5449.50911966f, -1811.16591783f, 256.27178429f, -13.02252404f,
        defaultThreshold: 0.14f);

    /// <summary>Identity linear preset (P(d) = d) for First-Block Cache or uncalibrated backbones.</summary>
    public static readonly DiTForecastPreset Identity = new(
        "Identity",
        0f, 0f, 0f, 1f, 0f,
        defaultThreshold: 0.08f);

    /// <summary>
    /// Evaluates the 4th-order rescaling polynomial via Horner's method.
    /// Guards against high-order negative polynomial blow-up outside the fitted low-drift domain
    /// so large inter-step jumps always report at least their raw relative L1 drift.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Rescale(float relativeL1)
    {
        float x = relativeL1;
        if (x <= 0f) return 0f;
        float val = (((C4 * x + C3) * x + C2) * x + C1) * x + C0;
        if (x >= 0.5f)
            return MathF.Max(val, x);
        if (val <= 0f)
            return x > 0.05f ? x : 0f;
        return val;
    }
}

/// <summary>
/// Configuration options for <see cref="DiTStepForecaster"/>.
/// </summary>
public sealed class DiTStepForecasterOptions
{
    public DiTForecastMode Mode { get; init; } = DiTForecastMode.Disabled;
    public DiTForecastPreset Preset { get; init; } = DiTForecastPreset.Flux1;

    /// <summary>Relative L1 drift gate for FirstBlockCache (default 0.08) or TeaCache accumulated budget.</summary>
    public float Threshold { get; init; } = 0.08f;

    /// <summary>
    /// Derivative order for <see cref="DiTForecastMode.TaylorSeer"/> (0 = reuse, 1 = linear, 2 = quadratic Newton divided difference).
    /// </summary>
    public int TaylorOrder { get; init; } = 2;

    /// <summary>
    /// Optional fixed compute interval for <see cref="DiTForecastMode.TaylorSeer"/> when &gt; 1 (compute 1 full step every N steps).
    /// Set to 0 to gate TaylorSeer adaptively using <see cref="Threshold"/> / <see cref="Preset"/>.
    /// </summary>
    public int TaylorInterval { get; init; } = 0;

    /// <summary>Minimum number of initial full-compute warmup steps before any skipping is permitted.</summary>
    public int WarmupSteps { get; init; } = 1;

    /// <summary>Maximum consecutive skipped steps before forcing a fresh full-compute anchor.</summary>
    public int MaxConsecutiveSkips { get; init; } = 4;

    /// <summary>Number of independent CFG streams (1 for guidance-distilled FLUX; 2 for cond/uncond CFG Wan 2.1).</summary>
    public int StreamCount { get; init; } = 1;

    /// <summary>When true, always runs full evaluation on the final step (<c>stepIndex == totalSteps - 1</c>).</summary>
    public bool ForceFinalStepFull { get; init; } = true;
}

/// <summary>
/// Backbone-agnostic, zero-allocation steady-state Diffusion Transformer step accelerator implementing
/// First-Block Cache (FBCache), TeaCache (CVPR 2025), and TaylorSeer-Lite (ICCV 2025) with exact
/// Order-1 / Order-2 Newton divided-difference residual forecasting on arbitrary non-uniform mu-shifted grids.
/// Supports independent conditional and unconditional CFG streams.
/// </summary>
public sealed class DiTStepForecaster
{
    private const int MaxAnchors = 3; // Supports up to Order-2 Newton polynomial (3 anchors)
    /// <summary>Minimum denoising step count required before MagCache is allowed to skip blocks (never active on distilled &lt;= 8-step LoRA).</summary>
    public const int MinStepsForMagCache = 16;

    private sealed class StreamState
    {
        public float[] ProbeRef = Array.Empty<float>();
        public readonly float[][] ResidualAnchors = [Array.Empty<float>(), Array.Empty<float>(), Array.Empty<float>()];
        public readonly float[] AnchorTimesteps = new float[MaxAnchors];
        public int AnchorCount;
        public float AccumulatedDrift;
        public int ConsecutiveSkips;
        public int StepsSinceAnchor;
        public int CacheHits;
        public int FullEvaluations;
        public int TotalSteps;
        public float LastRelativeL1;
    }

    private readonly DiTStepForecasterOptions _options;
    private readonly StreamState[] _streams;
    private int _totalSteps;
    private int _probeLength;
    private int _residualLength;

    public DiTStepForecasterOptions Options => _options;
    public DiTForecastMode Mode => _options.Mode;
    public int StreamCount => _streams.Length;

    public int TotalSteps
    {
        get
        {
            int sum = 0;
            for (int i = 0; i < _streams.Length; i++) sum += _streams[i].TotalSteps;
            return sum;
        }
    }

    public int CacheHits
    {
        get
        {
            int sum = 0;
            for (int i = 0; i < _streams.Length; i++) sum += _streams[i].CacheHits;
            return sum;
        }
    }

    public int FullEvaluations
    {
        get
        {
            int sum = 0;
            for (int i = 0; i < _streams.Length; i++) sum += _streams[i].FullEvaluations;
            return sum;
        }
    }

    public float CacheHitRate => TotalSteps > 0 ? (float)CacheHits / TotalSteps : 0f;

    public DiTStepForecaster(DiTStepForecasterOptions? options = null)
    {
        _options = options ?? new DiTStepForecasterOptions();
        if (_options.StreamCount < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "StreamCount must be >= 1.");
        if (_options.TaylorOrder < 0 || _options.TaylorOrder > 2)
            throw new ArgumentOutOfRangeException(nameof(options), "TaylorOrder must be 0, 1, or 2.");
        if (_options.Threshold < 0f || !float.IsFinite(_options.Threshold))
            throw new ArgumentOutOfRangeException(nameof(options), "Threshold must be finite and non-negative.");

        _streams = new StreamState[_options.StreamCount];
        for (int i = 0; i < _streams.Length; i++)
        {
            _streams[i] = new StreamState();
        }
    }

    /// <summary>
    /// Prepares internal buffers once at the beginning of a denoising trajectory so steady-state steps
    /// incur zero heap allocations.
    /// </summary>
    public void BeginTrajectory(int totalSteps, int residualLength, int probeLength = -1)
    {
        if (totalSteps < 1) throw new ArgumentOutOfRangeException(nameof(totalSteps));
        if (residualLength <= 0) throw new ArgumentOutOfRangeException(nameof(residualLength));

        int actualProbeLen = probeLength > 0 ? probeLength : residualLength;
        _totalSteps = totalSteps;
        _residualLength = residualLength;
        _probeLength = actualProbeLen;

        int neededAnchors = _options.Mode == DiTForecastMode.TaylorSeer ? Math.Clamp(_options.TaylorOrder + 1, 1, MaxAnchors) : 1;

        for (int s = 0; s < _streams.Length; s++)
        {
            var st = _streams[s];
            st.AnchorCount = 0;
            st.AccumulatedDrift = 0f;
            st.ConsecutiveSkips = 0;
            st.StepsSinceAnchor = 0;
            st.CacheHits = 0;
            st.FullEvaluations = 0;
            st.TotalSteps = 0;
            st.LastRelativeL1 = 0f;

            if (_options.Mode == DiTForecastMode.Disabled)
                continue;

            if (st.ProbeRef.Length < actualProbeLen)
                st.ProbeRef = new float[actualProbeLen];

            for (int a = 0; a < neededAnchors; a++)
            {
                if (st.ResidualAnchors[a].Length < residualLength)
                    st.ResidualAnchors[a] = new float[residualLength];
            }
        }
    }

    /// <summary>
    /// Decides whether blocks <c>1..N-1</c> can be skipped on <paramref name="stepIndex"/> for the given CFG stream
    /// based on the probe feature (block-0 residual for FBCache/TaylorSeer, or modulated input for TeaCache).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool ShouldSkipRemainingBlocks(
        int stepIndex,
        float timestep,
        ReadOnlySpan<float> probeFeature,
        int streamId = 0)
    {
        StreamState st = GetStream(streamId);
        st.TotalSteps++;

        if (_options.Mode == DiTForecastMode.Disabled)
        {
            st.FullEvaluations++;
            return false;
        }

        // MagCache (NeurIPS 2025) safety guard: never skip steps on distilled <= 8-step LoRA runs.
        if (_options.Mode == DiTForecastMode.MagCache && _totalSteps < MinStepsForMagCache)
        {
            st.FullEvaluations++;
            return false;
        }

        if (probeFeature.Length < _probeLength)
            throw new ArgumentException($"probeFeature length ({probeFeature.Length}) < configured probeLength ({_probeLength}).", nameof(probeFeature));

        ReadOnlySpan<float> probe = probeFeature.Slice(0, _probeLength);

        int requiredWarmup = Math.Max(1, _options.WarmupSteps);
        if (_options.Mode == DiTForecastMode.TaylorSeer && _options.TaylorInterval > 1)
        {
            requiredWarmup = Math.Max(requiredWarmup, _options.TaylorOrder + 1);
        }

        bool isFirstOrWarmup = stepIndex < requiredWarmup || st.AnchorCount == 0;
        bool isLastForced = _options.ForceFinalStepFull && stepIndex >= _totalSteps - 1;

        if (isFirstOrWarmup || isLastForced)
        {
            probe.CopyTo(st.ProbeRef);
            st.AccumulatedDrift = 0f;
            st.ConsecutiveSkips = 0;
            st.StepsSinceAnchor = 0;
            st.LastRelativeL1 = 0f;
            st.FullEvaluations++;
            return false;
        }

        // Fixed-interval TaylorSeer schedule (compute every N steps, forecast N-1 steps between)
        if (_options.Mode == DiTForecastMode.TaylorSeer && _options.TaylorInterval > 1)
        {
            st.StepsSinceAnchor++;
            if (st.StepsSinceAnchor < _options.TaylorInterval && st.ConsecutiveSkips < _options.MaxConsecutiveSkips)
            {
                st.ConsecutiveSkips++;
                st.CacheHits++;
                return true;
            }

            probe.CopyTo(st.ProbeRef);
            st.AccumulatedDrift = 0f;
            st.ConsecutiveSkips = 0;
            st.StepsSinceAnchor = 0;
            st.FullEvaluations++;
            return false;
        }

        float relL1 = ComputeRelativeL1(probe, st.ProbeRef.AsSpan(0, _probeLength));
        st.LastRelativeL1 = relL1;

        bool canSkip;
        if (_options.Mode == DiTForecastMode.FirstBlockCache)
        {
            canSkip = relL1 < _options.Threshold && st.ConsecutiveSkips < _options.MaxConsecutiveSkips;
        }
        else if (_options.Mode == DiTForecastMode.MagCache)
        {
            // MagCache (NeurIPS 2025): magnitude-ratio deviation | ||probe_t||_2 / ||probe_{t-1}||_2 - 1 |
            double normCur = 0.0, normRef = 0.0;
            for (int i = 0; i < _probeLength; i++)
            {
                double a = probe[i];
                double b = st.ProbeRef[i];
                normCur += a * a;
                normRef += b * b;
            }
            float magRatio = normRef > 1e-16 ? (float)Math.Sqrt(normCur / normRef) : 1.0f;
            float magDrift = MathF.Abs(magRatio - 1.0f);
            st.AccumulatedDrift += magDrift;
            canSkip = st.AccumulatedDrift < _options.Threshold && st.ConsecutiveSkips < _options.MaxConsecutiveSkips;
        }
        else
        {
            // TeaCache or adaptive TaylorSeer: accumulate polynomial-rescaled drift
            float rescaled = _options.Preset.Rescale(relL1);
            st.AccumulatedDrift += rescaled;
            canSkip = st.AccumulatedDrift < _options.Threshold && st.ConsecutiveSkips < _options.MaxConsecutiveSkips;
        }

        if (canSkip)
        {
            st.ConsecutiveSkips++;
            st.StepsSinceAnchor++;
            st.CacheHits++;
            // For cumulative drift modes (TeaCache, adaptive TaylorSeer, MagCache), advance reference probe per step
            if (_options.Mode is DiTForecastMode.TeaCache or DiTForecastMode.TaylorSeer or DiTForecastMode.MagCache)
            {
                probe.CopyTo(st.ProbeRef);
            }
            return true;
        }

        probe.CopyTo(st.ProbeRef);
        st.AccumulatedDrift = 0f;
        st.ConsecutiveSkips = 0;
        st.StepsSinceAnchor = 0;
        st.FullEvaluations++;
        return false;
    }

    /// <summary>
    /// Records the macro block-stack residual (<c>h_final - h_after_block0</c>) after a full evaluation step.
    /// Shifts the divided-difference anchor ring buffer with zero allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void RecordFullResidual(float timestep, ReadOnlySpan<float> blockStackResidual, int streamId = 0)
    {
        if (_options.Mode == DiTForecastMode.Disabled) return;

        StreamState st = GetStream(streamId);
        if (blockStackResidual.Length < _residualLength)
            throw new ArgumentException($"blockStackResidual length ({blockStackResidual.Length}) < residualLength ({_residualLength}).", nameof(blockStackResidual));

        int maxKeep = _options.Mode == DiTForecastMode.TaylorSeer ? Math.Clamp(_options.TaylorOrder + 1, 1, MaxAnchors) : 1;

        if (maxKeep > 1)
        {
            // Rotate backing array references without copying payloads: [2] <- [1] <- [0] <- recycled [maxKeep-1]
            float[] recycled = st.ResidualAnchors[maxKeep - 1];
            for (int k = maxKeep - 1; k > 0; k--)
            {
                st.ResidualAnchors[k] = st.ResidualAnchors[k - 1];
                st.AnchorTimesteps[k] = st.AnchorTimesteps[k - 1];
            }
            st.ResidualAnchors[0] = recycled;
        }

        blockStackResidual.Slice(0, _residualLength).CopyTo(st.ResidualAnchors[0]);
        st.AnchorTimesteps[0] = timestep;
        if (st.AnchorCount < maxKeep)
            st.AnchorCount++;
    }

    /// <summary>
    /// Forecasts the macro block-stack residual at <paramref name="timestep"/> into <paramref name="outputResidual"/>:
    /// - Order 0 (FBCache/TeaCache or 1 anchor): exact reuse <c>R_0</c>.
    /// - Order 1 (2 anchors): linear Newton extrapolation on arbitrary non-uniform grids.
    /// - Order 2 (3 anchors): exact quadratic Newton divided-difference extrapolation in a single fused SIMD pass.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ForecastResidual(float timestep, Span<float> outputResidual, int streamId = 0)
    {
        StreamState st = GetStream(streamId);
        if (st.AnchorCount <= 0)
            throw new InvalidOperationException("Cannot forecast residual before at least one full evaluation anchor has been recorded.");
        if (outputResidual.Length < _residualLength)
            throw new ArgumentException($"outputResidual length ({outputResidual.Length}) < residualLength ({_residualLength}).", nameof(outputResidual));

        Span<float> dst = outputResidual.Slice(0, _residualLength);
        int effectiveOrder = _options.Mode == DiTForecastMode.TaylorSeer
            ? Math.Min(_options.TaylorOrder, st.AnchorCount - 1)
            : 0;

        ComputeNewtonWeights(st, timestep, effectiveOrder, out float w0, out float w1, out float w2);

        if (effectiveOrder == 0)
        {
            st.ResidualAnchors[0].AsSpan(0, _residualLength).CopyTo(dst);
            return;
        }

        if (effectiveOrder == 1)
        {
            Glacier.Media.Image.FlowMatchingScheduler.LinearCombine2(
                st.ResidualAnchors[0].AsSpan(0, _residualLength), w0,
                st.ResidualAnchors[1].AsSpan(0, _residualLength), w1,
                dst);
            return;
        }

        Combine3Weighted(
            st.ResidualAnchors[0].AsSpan(0, _residualLength), w0,
            st.ResidualAnchors[1].AsSpan(0, _residualLength), w1,
            st.ResidualAnchors[2].AsSpan(0, _residualLength), w2,
            dst);
    }

    /// <summary>
    /// Fused forecast + residual add: <c>finalOutput = block0Output + ForecastResidual(timestep)</c>
    /// in a single SIMD pass with zero temporary buffers.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ForecastAndAdd(ReadOnlySpan<float> block0Output, float timestep, Span<float> finalOutput, int streamId = 0)
    {
        StreamState st = GetStream(streamId);
        if (st.AnchorCount <= 0)
            throw new InvalidOperationException("Cannot forecast residual before at least one full evaluation anchor has been recorded.");
        if (block0Output.Length < _residualLength || finalOutput.Length < _residualLength)
            throw new ArgumentException("Span length < configured residualLength.");

        ReadOnlySpan<float> b0 = block0Output.Slice(0, _residualLength);
        Span<float> dst = finalOutput.Slice(0, _residualLength);

        int effectiveOrder = _options.Mode == DiTForecastMode.TaylorSeer
            ? Math.Min(_options.TaylorOrder, st.AnchorCount - 1)
            : 0;

        ComputeNewtonWeights(st, timestep, effectiveOrder, out float w0, out float w1, out float w2);

        if (effectiveOrder == 0)
        {
            Glacier.Media.Image.FlowMatchingScheduler.LinearCombine2(
                b0, 1.0f,
                st.ResidualAnchors[0].AsSpan(0, _residualLength), 1.0f,
                dst);
            return;
        }

        if (effectiveOrder == 1)
        {
            Glacier.Media.Image.FlowMatchingScheduler.LinearCombineBaseAnd3(
                b0,
                st.ResidualAnchors[0].AsSpan(0, _residualLength), w0,
                st.ResidualAnchors[1].AsSpan(0, _residualLength), w1,
                st.ResidualAnchors[0].AsSpan(0, _residualLength), 0.0f,
                dst);
            return;
        }

        Glacier.Media.Image.FlowMatchingScheduler.LinearCombineBaseAnd3(
            b0,
            st.ResidualAnchors[0].AsSpan(0, _residualLength), w0,
            st.ResidualAnchors[1].AsSpan(0, _residualLength), w1,
            st.ResidualAnchors[2].AsSpan(0, _residualLength), w2,
            dst);
    }

    /// <summary>
    /// Returns the last measured relative L1 drift for the specified stream.
    /// </summary>
    public float GetLastRelativeL1(int streamId = 0) => GetStream(streamId).LastRelativeL1;

    /// <summary>
    /// Computes relative L1 distance <c>||a - b||_1 / (||b||_1 + eps)</c> with AVX-512 / AVX2 acceleration.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float ComputeRelativeL1(ReadOnlySpan<float> current, ReadOnlySpan<float> reference, float eps = 1e-8f)
    {
        int len = Math.Min(current.Length, reference.Length);
        if (len <= 0) return 0f;

        ref float pa = ref MemoryMarshal.GetReference(current);
        ref float pb = ref MemoryMarshal.GetReference(reference);

        double diffSum = 0.0;
        double refSum = 0.0;
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vDiffLo = Vector512<double>.Zero;
            var vDiffHi = Vector512<double>.Zero;
            var vRefLo = Vector512<double>.Zero;
            var vRefHi = Vector512<double>.Zero;

            for (; i <= len - 16; i += 16)
            {
                var va = Vector512.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector512.LoadUnsafe(ref pb, (nuint)i);
                var ad = Vector512.Abs(va - vb);
                var ab = Vector512.Abs(vb);
                var (adLo, adHi) = Vector512.Widen(ad);
                var (abLo, abHi) = Vector512.Widen(ab);
                vDiffLo += adLo;
                vDiffHi += adHi;
                vRefLo += abLo;
                vRefHi += abHi;
            }
            diffSum += Vector512.Sum(vDiffLo + vDiffHi);
            refSum += Vector512.Sum(vRefLo + vRefHi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vDiffLo = Vector256<double>.Zero;
            var vDiffHi = Vector256<double>.Zero;
            var vRefLo = Vector256<double>.Zero;
            var vRefHi = Vector256<double>.Zero;

            for (; i <= len - 8; i += 8)
            {
                var va = Vector256.LoadUnsafe(ref pa, (nuint)i);
                var vb = Vector256.LoadUnsafe(ref pb, (nuint)i);
                var ad = Vector256.Abs(va - vb);
                var ab = Vector256.Abs(vb);
                var (adLo, adHi) = Vector256.Widen(ad);
                var (abLo, abHi) = Vector256.Widen(ab);
                vDiffLo += adLo;
                vDiffHi += adHi;
                vRefLo += abLo;
                vRefHi += abHi;
            }
            diffSum += Vector256.Sum(vDiffLo + vDiffHi);
            refSum += Vector256.Sum(vRefLo + vRefHi);
        }
        for (; i < len; i++)
        {
            float a = Unsafe.Add(ref pa, i);
            float b = Unsafe.Add(ref pb, i);
            diffSum += MathF.Abs(a - b);
            refSum += MathF.Abs(b);
        }

        return (float)(diffSum / (refSum + eps));
    }

    private StreamState GetStream(int streamId)
    {
        if ((uint)streamId >= (uint)_streams.Length)
            throw new ArgumentOutOfRangeException(nameof(streamId), $"streamId ({streamId}) must be in [0, {_streams.Length}).");
        return _streams[streamId];
    }

    /// <summary>
    /// Computes exact scalar weights (w0, w1, w2) for Newton divided-difference interpolation/extrapolation
    /// through anchor points (t0, R0), (t1, R1), (t2, R2) on arbitrary non-uniform grids.
    /// Exact to machine epsilon for any degree &lt;= order polynomial R(t).
    /// </summary>
    private static void ComputeNewtonWeights(
        StreamState st,
        float t,
        int order,
        out float w0,
        out float w1,
        out float w2)
    {
        if (order == 0)
        {
            w0 = 1f; w1 = 0f; w2 = 0f;
            return;
        }

        double t0 = st.AnchorTimesteps[0];
        double t1 = st.AnchorTimesteps[1];
        double dt01 = t0 - t1;
        if (Math.Abs(dt01) < 1e-9)
        {
            w0 = 1f; w1 = 0f; w2 = 0f;
            return;
        }

        double alpha = (t - t0) / dt01;
        if (order == 1)
        {
            w0 = (float)(1.0 + alpha);
            w1 = (float)(-alpha);
            w2 = 0f;
            return;
        }

        double t2 = st.AnchorTimesteps[2];
        double dt12 = t1 - t2;
        double dt02 = t0 - t2;
        if (Math.Abs(dt12) < 1e-9 || Math.Abs(dt02) < 1e-9)
        {
            w0 = (float)(1.0 + alpha);
            w1 = (float)(-alpha);
            w2 = 0f;
            return;
        }

        // P_2(t) = R0 + alpha*(R0 - R1) + beta*((R0 - R1)/dt01 - (R1 - R2)/dt12)
        // where beta = (t - t0)*(t - t1) / dt02
        double beta = ((t - t0) * (t - t1)) / dt02;
        w0 = (float)(1.0 + alpha + beta / dt01);
        w1 = (float)(-alpha - beta * (1.0 / dt01 + 1.0 / dt12));
        w2 = (float)(beta / dt12);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Combine3Weighted(
        ReadOnlySpan<float> r0, float w0,
        ReadOnlySpan<float> r1, float w1,
        ReadOnlySpan<float> r2, float w2,
        Span<float> dst)
    {
        int len = dst.Length;
        ref float p0 = ref MemoryMarshal.GetReference(r0);
        ref float p1 = ref MemoryMarshal.GetReference(r1);
        ref float p2 = ref MemoryMarshal.GetReference(r2);
        ref float pd = ref MemoryMarshal.GetReference(dst);

        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vw0 = Vector512.Create(w0);
            var vw1 = Vector512.Create(w1);
            var vw2 = Vector512.Create(w2);
            for (; i <= len - 16; i += 16)
            {
                var acc = vw0 * Vector512.LoadUnsafe(ref p0, (nuint)i);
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
                var acc = vw0 * Vector256.LoadUnsafe(ref p0, (nuint)i);
                acc = Vector256.FusedMultiplyAdd(vw1, Vector256.LoadUnsafe(ref p1, (nuint)i), acc);
                acc = Vector256.FusedMultiplyAdd(vw2, Vector256.LoadUnsafe(ref p2, (nuint)i), acc);
                acc.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        for (; i < len; i++)
        {
            Unsafe.Add(ref pd, i) = w0 * Unsafe.Add(ref p0, i)
                + w1 * Unsafe.Add(ref p1, i)
                + w2 * Unsafe.Add(ref p2, i);
        }
    }
}
