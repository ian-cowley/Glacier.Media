namespace Glacier.Media.Video.Ltx2;

using System;

/// <summary>
/// Rectified flow-matching noise schedule and Euler integrator matching Lightricks <c>LTX-2</c>
/// (<c>FlowMatchEulerDiscreteScheduler</c> + official 8-step distilled schedule).
/// </summary>
public static class Ltx2Scheduler
{
    /// <summary>Canonical Lightricks LTX-2 8-step distilled sigma schedule (terminal 0.0).</summary>
    public static readonly float[] Distilled8StepSigmas =
    [
        1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f
    ];

    /// <summary>Canonical Lightricks LTX-2 Stage-2 3-step high-resolution latent refinement schedule (terminal 0.0).</summary>
    public static readonly float[] DistilledStage2Sigmas =
    [
        0.909375f, 0.725f, 0.421875f, 0.0f
    ];

    /// <summary>
    /// Builds the official 3-step Stage-2 high-res refinement sigma schedule scaled by <paramref name="strength"/> in <c>(0, 1]</c>.
    /// </summary>
    public static float[] BuildStage2Sigmas(float strength = 1.0f)
    {
        float s = Math.Clamp(strength, 0.05f, 1.0f);
        var sigmas = new float[DistilledStage2Sigmas.Length];
        for (int i = 0; i < sigmas.Length - 1; i++)
            sigmas[i] = Math.Clamp(DistilledStage2Sigmas[i] * s, 1e-4f, 1.0f);
        sigmas[^1] = 0.0f;
        return sigmas;
    }

    /// <summary>
    /// Clamps video frame count to LTX-2's required <c>8 * k + 1</c> temporal latent grid.
    /// </summary>
    public static int ClampNumFrames(float durationSec, int fps = 24, int maxFrames = 121)
    {
        float d = Math.Max(0.5f, durationSec);
        int raw = Math.Clamp((int)MathF.Round(d * fps), 9, maxFrames);
        int k = Math.Max(1, (int)Math.Round((raw - 1) / 8.0));
        return Math.Min(maxFrames, k * 8 + 1);
    }

    /// <summary>
    /// Clamps spatial dimensions to valid LTX-2 multiples of <paramref name="alignment"/> (32 px default).
    /// </summary>
    public static int ClampDimension(int value, int minVal = 256, int maxVal = 1920, int alignment = 32)
    {
        int clamped = Math.Clamp(value, minVal, maxVal);
        return Math.Max(alignment, (clamped / alignment) * alignment);
    }

    /// <summary>
    /// Computes resolution-dependent exponential shift parameter <c>mu</c>.
    /// </summary>
    public static double ComputeDynamicMu(int seqLen, Ltx2SchedulerConfig cfg)
    {
        ArgumentNullException.ThrowIfNull(cfg);
        double denom = Math.Max(1, cfg.MaxImageSeqLen - cfg.BaseImageSeqLen);
        double m = (cfg.MaxShift - cfg.BaseShift) / denom;
        double b = cfg.BaseShift - m * cfg.BaseImageSeqLen;
        return m * seqLen + b;
    }

    /// <summary>
    /// Builds monotonically decreasing sigma trajectory of length <c>steps + 1</c> ending in <c>0.0f</c>.
    /// </summary>
    public static float[] BuildSigmas(
        int steps,
        int seqLen,
        Ltx2SchedulerConfig cfg,
        bool useDistilledSchedule = true)
    {
        ArgumentNullException.ThrowIfNull(cfg);
        int n = Math.Max(1, steps);

        if (useDistilledSchedule && n == 8)
            return (float[])Distilled8StepSigmas.Clone();

        var sigmas = new float[n + 1];
        double mu = cfg.UseDynamicShifting ? ComputeDynamicMu(seqLen, cfg) : Math.Log(Math.Max(1e-6, cfg.Shift));
        double expMu = Math.Exp(mu);

        for (int i = 0; i < n; i++)
        {
            double tLinear = 1.0 - (double)i / n;
            double shifted;
            if (string.Equals(cfg.TimeShiftType, "exponential", StringComparison.OrdinalIgnoreCase))
            {
                shifted = expMu / (expMu + Math.Pow(1.0 / Math.Max(1e-6, tLinear) - 1.0, 1.0));
            }
            else
            {
                shifted = cfg.Shift * tLinear / (1.0 + (cfg.Shift - 1.0) * tLinear);
            }

            if (cfg.ShiftTerminal > 0.0 && cfg.ShiftTerminal < 1.0)
            {
                double oneMinusZ = 1.0 - shifted;
                double scaleFactor = Math.Max(1e-6, (1.0 - cfg.ShiftTerminal) / Math.Max(1e-6, 1.0 - (i == n - 1 ? shifted : 0.0)));
                if (i == n - 1)
                {
                    shifted = 1.0 - oneMinusZ * scaleFactor;
                }
                else
                {
                    double t0 = 1.0 - (double)(n - 1) / n;
                    double lastRaw = string.Equals(cfg.TimeShiftType, "exponential", StringComparison.OrdinalIgnoreCase)
                        ? expMu / (expMu + (1.0 / Math.Max(1e-6, t0) - 1.0))
                        : cfg.Shift * t0 / (1.0 + (cfg.Shift - 1.0) * t0);
                    double sf = (1.0 - cfg.ShiftTerminal) / Math.Max(1e-6, 1.0 - lastRaw);
                    shifted = 1.0 - oneMinusZ * sf;
                }
            }

            sigmas[i] = (float)Math.Clamp(shifted, 1e-4, 1.0);
        }

        // Enforce strict monotonic decrease in float32
        for (int i = 1; i < n; i++)
        {
            if (sigmas[i] >= sigmas[i - 1])
                sigmas[i] = MathF.Max(1e-5f, sigmas[i - 1] * 0.999f);
        }
        sigmas[n] = 0.0f;
        return sigmas;
    }

    /// <summary>
    /// Advances rectified-flow state: <c>x_next = x + (sigmaNext - sigma) * velocity</c>.
    /// </summary>
    public static void EulerStep(Span<float> sample, ReadOnlySpan<float> velocity, float sigma, float sigmaNext)
    {
        if (sample.Length != velocity.Length)
            throw new ArgumentException("Sample and velocity lengths must match.");
        float dt = sigmaNext - sigma;
        for (int i = 0; i < sample.Length; i++)
            sample[i] += dt * velocity[i];
    }
}
