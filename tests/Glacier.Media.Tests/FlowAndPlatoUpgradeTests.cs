namespace Glacier.Media.Tests;

using System;
using System.Diagnostics;
using System.IO;
using Glacier.Media;
using Glacier.Media.Image;
using Glacier.Media.Video;
using Xunit;
using Xunit.Abstractions;

public sealed class FlowAndPlatoUpgradeTests
{
    private readonly ITestOutputHelper _output;

    public FlowAndPlatoUpgradeTests(ITestOutputHelper output)
    {
        _output = output;
    }

    #region 1. FlowMatchingScheduler (Dynamic mu-Shift, High-Order Solvers, RF-Inversion & Inpainting)

    [Fact]
    public void FlowMatchingScheduler_FluxDynamicMuShift_MatchesDiffusersReferenceAndMonotonicity()
    {
        // Packed image tokens = (W/16) * (H/16):
        // 256x256 -> 256 tokens -> mu = 0.50
        // 512x512 -> 1024 tokens -> mu = 0.50 + (1024 - 256) * (0.65 / 3840) = 0.63
        // 1024x1024 -> 4096 tokens -> mu = 1.15
        Assert.Equal(0.50f, FlowMatchingScheduler.ComputeFluxTimeShiftMu(256, 256), precision: 5);
        Assert.Equal(0.63f, FlowMatchingScheduler.ComputeFluxTimeShiftMu(512, 512), precision: 4);
        Assert.Equal(1.15f, FlowMatchingScheduler.ComputeFluxTimeShiftMu(1024, 1024), precision: 5);

        var lowRes = FlowMatchingScheduler.CreateFluxDynamic(20, 256, 256);
        var highRes = FlowMatchingScheduler.CreateFluxDynamic(20, 1024, 1024);

        Assert.True(highRes.UsesDynamicExponentialShift);
        Assert.Equal(1.0f, highRes.Timesteps[0], precision: 6);
        Assert.Equal(0.0f, highRes.Timesteps[^1], precision: 6);

        for (int i = 0; i < highRes.NumSteps; i++)
        {
            Assert.True(highRes.Timesteps[i] > highRes.Timesteps[i + 1]);
            if (i > 0)
            {
                // Higher resolution pushes interior timesteps higher (more steps at high noise)
                Assert.True(highRes.Timesteps[i] > lowRes.Timesteps[i]);
            }
        }

        // Verify general sigmaPower != 1.0 formula directly
        float t = 0.5f;
        float mu = 0.8f;
        float shifted = FlowMatchingScheduler.ApplyFluxExponentialTimeShift(t, mu, sigma: 2.0f);
        float expected = MathF.Exp(mu) / (MathF.Exp(mu) + MathF.Pow((1.0f / t) - 1.0f, 2.0f));
        Assert.Equal(expected, shifted, precision: 6);

        // Verify SDEdit strength slicing
        var halfSlice = highRes.SliceForStrength(0.5f);
        Assert.Equal(11, halfSlice.Length);
        Assert.Equal(0.0f, halfSlice[^1], precision: 6);
    }

    [Fact]
    public void FlowMatchingScheduler_HigherOrderSolvers_AchieveTheoreticalConvergenceOrders()
    {
        // Analytic ODE: dx/dt = -a * x + cos(omega * t) on t in [1 -> 0]
        // Exact solution for x(1) = x1:
        // x(t) = exp(-a*(t - 1)) * (x1 - P(1)) + P(t)
        // where P(t) = (a*cos(omega*t) + omega*sin(omega*t)) / (a^2 + omega^2)
        const int dim = 37; // Odd length to exercise AVX-512 + AVX2 + scalar tails
        const float a = 0.75f;
        const float omega = 2.4f;

        static float Particular(float t, float freq, float decay)
            => (decay * MathF.Cos(freq * t) + freq * MathF.Sin(freq * t)) / (decay * decay + freq * freq);

        float[] xInit = new float[dim];
        float[] xExact0 = new float[dim];
        for (int i = 0; i < dim; i++)
        {
            float freq = omega + i * 0.03f;
            float decay = a + (i % 5) * 0.05f;
            xInit[i] = MathF.Sin(i * 0.4f + 0.5f);
            float p1 = Particular(1.0f, freq, decay);
            float p0 = Particular(0.0f, freq, decay);
            xExact0[i] = MathF.Exp(decay) * (xInit[i] - p1) + p0;
        }

        void EvalVelocity(ReadOnlySpan<float> x, float t, Span<float> v)
        {
            for (int i = 0; i < dim; i++)
            {
                float freq = omega + i * 0.03f;
                float decay = a + (i % 5) * 0.05f;
                v[i] = -decay * x[i] + MathF.Cos(freq * t);
            }
        }

        double RunSolver(FlowSolverKind kind, int steps, bool dynamicShift)
        {
            var sched = dynamicShift
                ? FlowMatchingScheduler.CreateFluxDynamic(steps, 1024, 1024)
                : new FlowMatchingScheduler(steps, timeShift: 1.0f);
            var ts = sched.Timesteps;

            float[] x = (float[])xInit.Clone();
            float[] v0 = new float[dim];
            float[] v1 = new float[dim];
            float[] tmp = new float[dim];

            if (kind is FlowSolverKind.Euler or FlowSolverKind.DpmSolverPlusPlus2M or FlowSolverKind.UniPc2M)
            {
                var solver = FlowMatchingScheduler.CreateMultistepSolver(kind, dim);
                for (int s = 0; s < steps; s++)
                {
                    EvalVelocity(x, ts[s], v0);
                    solver.Step(x, v0, ts[s], ts[s + 1]);
                }
            }
            else if (kind == FlowSolverKind.Heun)
            {
                for (int s = 0; s < steps; s++)
                {
                    EvalVelocity(x, ts[s], v0);
                    FlowMatchingScheduler.StepHeunPredict(x, v0, ts[s], ts[s + 1], tmp);
                    EvalVelocity(tmp, ts[s + 1], v1);
                    FlowMatchingScheduler.StepHeunCorrect(x, v0, v1, ts[s], ts[s + 1]);
                }
            }
            else if (kind == FlowSolverKind.Midpoint)
            {
                for (int s = 0; s < steps; s++)
                {
                    EvalVelocity(x, ts[s], v0);
                    FlowMatchingScheduler.StepMidpointPredict(x, v0, ts[s], ts[s + 1], tmp);
                    float tMid = 0.5f * (ts[s] + ts[s + 1]);
                    EvalVelocity(tmp, tMid, v1);
                    FlowMatchingScheduler.StepMidpointCorrect(x, v1, ts[s], ts[s + 1]);
                }
            }

            double maxErr = 0.0;
            for (int i = 0; i < dim; i++)
                maxErr = Math.Max(maxErr, Math.Abs(x[i] - xExact0[i]));
            return maxErr;
        }

        double eEuler16 = RunSolver(FlowSolverKind.Euler, 16, false);
        double eEuler32 = RunSolver(FlowSolverKind.Euler, 32, false);
        double slopeEuler = Math.Log2(eEuler16 / eEuler32);

        double eHeun16 = RunSolver(FlowSolverKind.Heun, 16, false);
        double eHeun32 = RunSolver(FlowSolverKind.Heun, 32, false);
        double slopeHeun = Math.Log2(eHeun16 / eHeun32);

        double eMid16 = RunSolver(FlowSolverKind.Midpoint, 16, false);
        double eMid32 = RunSolver(FlowSolverKind.Midpoint, 32, false);
        double slopeMid = Math.Log2(eMid16 / eMid32);

        double eDpm16 = RunSolver(FlowSolverKind.DpmSolverPlusPlus2M, 16, false);
        double eDpm32 = RunSolver(FlowSolverKind.DpmSolverPlusPlus2M, 32, false);
        double slopeDpm = Math.Log2(eDpm16 / eDpm32);

        double eUni16 = RunSolver(FlowSolverKind.UniPc2M, 16, false);
        double eUni32 = RunSolver(FlowSolverKind.UniPc2M, 32, false);
        double slopeUni = Math.Log2(eUni16 / eUni32);

        _output.WriteLine($"[ODE ORDERS] Euler={slopeEuler:F2} (err32={eEuler32:E2}), Heun={slopeHeun:F2} (err32={eHeun32:E2}), Mid={slopeMid:F2} (err32={eMid32:E2}), DPM2M={slopeDpm:F2} (err32={eDpm32:E2}), UniPC2M={slopeUni:F2} (err32={eUni32:E2})");

        Assert.True(slopeEuler > 0.85, $"Euler order expected ~1.0, got {slopeEuler:F2}");
        Assert.True(slopeHeun > 1.85, $"Heun order expected ~2.0, got {slopeHeun:F2}");
        Assert.True(slopeMid > 1.85, $"Midpoint order expected ~2.0, got {slopeMid:F2}");
        Assert.True(slopeDpm > 1.80, $"DPM-Solver++ 2M order expected ~2.0, got {slopeDpm:F2}");
        Assert.True(slopeUni > 2.60, $"UniPC-2M order expected ~3.0, got {slopeUni:F2}");

        Assert.True(eDpm32 < eEuler32 * 0.1, "DPM2M must beat Euler by >10x at N=32 with same 1 NFE/step");
        Assert.True(eUni32 < eDpm32 * 0.2, "UniPC-2M must beat DPM2M by >5x at N=32 with same 1 NFE/step");

        // Also verify non-uniform FLUX mu-shifted grid: UniPC2M & DPM2M still dramatically beat Euler
        double eEulerShift = RunSolver(FlowSolverKind.Euler, 24, dynamicShift: true);
        double eDpmShift = RunSolver(FlowSolverKind.DpmSolverPlusPlus2M, 24, dynamicShift: true);
        double eUniShift = RunSolver(FlowSolverKind.UniPc2M, 24, dynamicShift: true);
        Assert.True(eDpmShift < eEulerShift * 0.15, $"Non-uniform DPM2M ({eDpmShift:E2}) should beat Euler ({eEulerShift:E2})");
        Assert.True(eUniShift < eDpmShift * 0.35, $"Non-uniform UniPC2M ({eUniShift:E2}) should beat DPM2M ({eDpmShift:E2})");
    }

    [Fact]
    public void FlowMatchingScheduler_MultistepSolver_ZeroAllocationsInSteadyState()
    {
        const int dim = 256;
        var solver = FlowMatchingScheduler.CreateMultistepSolver(FlowSolverKind.UniPc2M, dim);
        float[] x = new float[dim];
        float[] v = new float[dim];
        Array.Fill(v, 0.1f);
        var ts = FlowMatchingScheduler.CreateFluxDynamic(16, 512, 512).Timesteps;

        // Warmup JIT
        for (int s = 0; s < 16; s++) solver.Step(x, v, ts[s], ts[s + 1]);
        solver.Reset();

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int s = 0; s < 16; s++) solver.Step(x, v, ts[s], ts[s + 1]);
        long after = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0, after - before);
    }

    [Fact]
    public void FlowMatchingScheduler_RfInversionAndInpaintMask_PreserveExactInvariants()
    {
        // 1. Straight-line rectified flow v(x, t) = eps - z0: forward RF-Inversion + reverse denoising is exact!
        const int channels = 4;
        const int spatial = 37; // Odd count across AVX-512/AVX2/scalar
        int total = channels * spatial;

        var rng = new Random(7);
        float[] z0 = new float[total];
        float[] eps = new float[total];
        for (int i = 0; i < total; i++)
        {
            z0[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            eps[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        float[] fwdTs = FlowMatchingScheduler.BuildInversionTimesteps(10, timeShift: 1.5f);
        Assert.Equal(0.0f, fwdTs[0], precision: 6);
        Assert.Equal(1.0f, fwdTs[^1], precision: 6);

        float[] x = (float[])z0.Clone();
        float[] vModel = new float[total];
        float[] vInv = new float[total];
        for (int i = 0; i < total; i++) vModel[i] = eps[i] - z0[i];

        // Forward inversion t: 0 -> 1 with eta = 0.5
        for (int s = 0; s < 10; s++)
        {
            FlowMatchingScheduler.ComputeRfInversionVelocity(x, vModel, eps, fwdTs[s], eta: 0.5f, vInv);
            FlowMatchingScheduler.Step(x, vInv, fwdTs[s], fwdTs[s + 1]);
        }
        // Reverse generation t: 1 -> 0
        for (int s = 10; s > 0; s--)
        {
            FlowMatchingScheduler.Step(x, vModel, fwdTs[s], fwdTs[s - 1]);
        }

        double maxRoundtripErr = 0.0;
        for (int i = 0; i < total; i++)
            maxRoundtripErr = Math.Max(maxRoundtripErr, Math.Abs(x[i] - z0[i]));
        Assert.True(maxRoundtripErr < 1e-4, $"RF-Inversion roundtrip error {maxRoundtripErr} >= 1e-4");

        // 2. Soft-mask latent inpainting invariant
        float[] mask = new float[spatial];
        for (int p = 0; p < spatial; p++) mask[p] = (p % 3 == 0) ? 0.0f : (p % 3 == 1 ? 1.0f : 0.4f);

        float[] generated = new float[total];
        for (int i = 0; i < total; i++) generated[i] = 5.0f + i * 0.01f;
        float[] working = (float[])generated.Clone();
        float tNow = 0.35f;

        FlowMatchingScheduler.ApplyInpaintMask(working, z0, eps, mask, channels, spatial, tNow);

        for (int c = 0; c < channels; c++)
        {
            for (int p = 0; p < spatial; p++)
            {
                int idx = c * spatial + p;
                float expectedKnown = (1.0f - tNow) * z0[idx] + tNow * eps[idx];
                float expected = mask[p] * generated[idx] + (1.0f - mask[p]) * expectedKnown;
                Assert.True(MathF.Abs(expected - working[idx]) < 1e-5f,
                    $"InpaintMask mismatch at c={c}, p={p}: expected={expected}, actual={working[idx]}");
            }
        }
    }

    #endregion

    #region 2. FlowGuidance (CFG-Zero* & Adaptive Projected Guidance)

    [Fact]
    public void FlowGuidance_CfgZeroStar_ZeroInitAndProjectionOrthogonalityHold()
    {
        const int len = 1037; // Exercises AVX-512 + AVX2 + scalar tail
        var rng = new Random(101);
        float[] vc = new float[len];
        float[] vu = new float[len];
        float[] outVel = new float[len];
        for (int i = 0; i < len; i++)
        {
            vc[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            vu[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        }

        // Step 0 zero-init
        Assert.True(FlowGuidance.ShouldZeroInitStep(0, zeroInitSteps: 1));
        Assert.False(FlowGuidance.ShouldZeroInitStep(1, zeroInitSteps: 1));

        Array.Fill(outVel, 99f);
        FlowGuidance.ApplyCfgZeroStar(vc, vu, guidanceScale: 5.0f, stepIndex: 0, outVel, out float s0);
        Assert.Equal(0f, s0);
        for (int i = 0; i < len; i++) Assert.Equal(0f, outVel[i]);

        // Step 1: verify exact projection orthogonality <v_c - s* v_u, v_u> == 0
        FlowGuidance.ApplyCfgZeroStar(vc, vu, guidanceScale: 5.0f, stepIndex: 1, outVel, out float sStar, new CfgZeroStarOptions(ZeroInitSteps: 1, Epsilon: 1e-12f));
        double orthoDot = 0.0;
        for (int i = 0; i < len; i++)
        {
            double residual = vc[i] - (double)sStar * vu[i];
            orthoDot += residual * vu[i];
        }
        Assert.True(Math.Abs(orthoDot) < 1e-3, $"CFG-Zero* residual not orthogonal to v_u: dot={orthoDot}");

        // Exact scalar recovery when v_c = 2.5 * v_u
        float[] scaled = new float[len];
        for (int i = 0; i < len; i++) scaled[i] = 2.5f * vu[i];
        float recovered = FlowGuidance.ComputeOptimalScale(scaled, vu, eps: 1e-12f);
        Assert.Equal(2.5f, recovered, precision: 5);
    }

    [Fact]
    public void FlowGuidance_Apg_CollapsesToStandardCfg_EnforcesOrthogonalityAndNormCap()
    {
        const int len = 523;
        var rng = new Random(202);
        float[] vc = new float[len];
        float[] vu = new float[len];
        float[] stdOut = new float[len];
        float[] apgOut = new float[len];
        for (int i = 0; i < len; i++)
        {
            vc[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            vu[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        const float w = 6.0f;
        FlowGuidance.ApplyStandardCfg(vc, vu, w, stdOut);

        // 1. Collapse check: eta=1, tau=+Inf, gamma=0 => exact Standard CFG
        FlowGuidance.ApplyAdaptiveProjectedGuidance(
            vc, vu, w, apgOut,
            new ApgOptions(ParallelScaleEta: 1.0f, NormThresholdTau: float.PositiveInfinity, MomentumGamma: 0.0f));
        for (int i = 0; i < len; i++)
            Assert.True(MathF.Abs(stdOut[i] - apgOut[i]) < 1e-4f,
                $"APG collapse mismatch at {i}: std={stdOut[i]}, apg={apgOut[i]}");

        // 2. Pure orthogonal projection check: eta=0, tau=+Inf => <(v_out - v_c)/(w - 1), v_c> == 0
        FlowGuidance.ApplyAdaptiveProjectedGuidance(
            vc, vu, w, apgOut,
            new ApgOptions(ParallelScaleEta: 0.0f, NormThresholdTau: float.PositiveInfinity, MomentumGamma: 0.0f, Epsilon: 1e-12f));
        double dotPerpVc = 0.0;
        for (int i = 0; i < len; i++)
        {
            double delta = (apgOut[i] - vc[i]) / (w - 1.0);
            dotPerpVc += delta * vc[i];
        }
        Assert.True(Math.Abs(dotPerpVc) < 1e-3, $"APG orthogonal delta not orthogonal to v_c: dot={dotPerpVc}");

        // 3. Norm cap check: ||(v_out - v_c)/(w - 1)||_2 <= tau
        const float tau = 1.25f;
        FlowGuidance.ApplyAdaptiveProjectedGuidance(
            vc, vu, w, apgOut,
            new ApgOptions(ParallelScaleEta: 0.0f, NormThresholdTau: tau, MomentumGamma: 0.0f));
        double normSq = 0.0;
        for (int i = 0; i < len; i++)
        {
            double delta = (apgOut[i] - vc[i]) / (w - 1.0);
            normSq += delta * delta;
        }
        Assert.True(Math.Sqrt(normSq) <= tau + 1e-4, $"APG delta norm {Math.Sqrt(normSq)} exceeded tau={tau}");

        // 4. Reverse momentum statefulness + Reset determinism + zero alloc check
        var mom = new ApgMomentumState(len);
        var opt = new ApgOptions(ParallelScaleEta: 0.1f, NormThresholdTau: 2.5f, MomentumGamma: -0.5f);
        float[] vuStep2 = new float[len];
        for (int i = 0; i < len; i++) vuStep2[i] = vu[(i + 7) % len];

        FlowGuidance.ApplyAdaptiveProjectedGuidance(vc, vu, w, apgOut, opt, mom);
        float[] step1 = (float[])apgOut.Clone();
        FlowGuidance.ApplyAdaptiveProjectedGuidance(vc, vuStep2, w, apgOut, opt, mom);
        float[] step2WithMom = (float[])apgOut.Clone();

        // Compare against fresh (no-prior-momentum) evaluation of step 2 to prove momentum altered direction
        mom.Reset();
        FlowGuidance.ApplyAdaptiveProjectedGuidance(vc, vuStep2, w, apgOut, opt, mom);
        float maxMomDelta = 0f;
        for (int i = 0; i < len; i++) maxMomDelta = MathF.Max(maxMomDelta, MathF.Abs(step2WithMom[i] - apgOut[i]));
        Assert.True(maxMomDelta > 1e-2f, $"Expected reverse momentum to shift step 2 output, got maxDelta={maxMomDelta}");

        // Verify Reset() reproduces step 1 deterministically
        mom.Reset();
        FlowGuidance.ApplyAdaptiveProjectedGuidance(vc, vu, w, apgOut, opt, mom);
        for (int i = 0; i < len; i++)
            Assert.True(MathF.Abs(step1[i] - apgOut[i]) < 1e-6f);

        long before = GC.GetAllocatedBytesForCurrentThread();
        FlowGuidance.ApplyAdaptiveProjectedGuidance(vc, vuStep2, w, apgOut, opt, mom);
        long after = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, after - before);
    }

    #endregion

    #region 3. DiTStepForecaster (TaylorSeer Order-2, FBCache, TeaCache & Multi-Stream CFG)

    [Fact]
    public void DiTStepForecaster_TaylorSeerOrder2_IsExactOnQuadraticNonUniformFluxGrid_AndSkipsOver50Pct()
    {
        const int steps = 20;
        const int featDim = 259; // Odd dimension across AVX-512 + AVX2 + scalar
        var sched = FlowMatchingScheduler.CreateFluxDynamic(steps, 1024, 1024);
        var ts = sched.Timesteps;

        var rng = new Random(303);
        float[] a = new float[featDim];
        float[] b = new float[featDim];
        float[] c = new float[featDim];
        for (int i = 0; i < featDim; i++)
        {
            a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            b[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            c[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        void EvalQuadraticResidual(float t, Span<float> dst)
        {
            for (int i = 0; i < featDim; i++)
                dst[i] = a[i] * t * t + b[i] * t + c[i];
        }

        var taylor = new DiTStepForecaster(new DiTStepForecasterOptions
        {
            Mode = DiTForecastMode.TaylorSeer,
            TaylorOrder = 2,
            TaylorInterval = 3, // Compute 1 full, forecast 2 -> >50% skip
            WarmupSteps = 3,
            MaxConsecutiveSkips = 3,
            ForceFinalStepFull = true
        });

        var reuse = new DiTStepForecaster(new DiTStepForecasterOptions
        {
            Mode = DiTForecastMode.TaylorSeer,
            TaylorOrder = 0, // Naive reuse baseline
            TaylorInterval = 3,
            WarmupSteps = 3,
            MaxConsecutiveSkips = 3,
            ForceFinalStepFull = true
        });

        taylor.BeginTrajectory(steps, featDim);
        reuse.BeginTrajectory(steps, featDim);

        float[] probe = new float[featDim];
        float[] trueRes = new float[featDim];
        float[] predTaylor = new float[featDim];
        float[] predReuse = new float[featDim];
        float[] block0Out = new float[featDim];
        float[] fusedFinal = new float[featDim];
        Array.Fill(block0Out, 1.5f);

        double maxTaylorErr = 0.0;
        double maxReuseErr = 0.0;

        for (int s = 0; s < steps; s++)
        {
            float t = ts[s];
            EvalQuadraticResidual(t, trueRes);
            trueRes.CopyTo(probe);

            bool skipT = taylor.ShouldSkipRemainingBlocks(s, t, probe);
            bool skipR = reuse.ShouldSkipRemainingBlocks(s, t, probe);
            Assert.Equal(skipT, skipR);

            if (!skipT)
            {
                taylor.RecordFullResidual(t, trueRes);
                reuse.RecordFullResidual(t, trueRes);
            }
            else
            {
                taylor.ForecastResidual(t, predTaylor);
                reuse.ForecastResidual(t, predReuse);
                taylor.ForecastAndAdd(block0Out, t, fusedFinal);

                for (int i = 0; i < featDim; i++)
                {
                    maxTaylorErr = Math.Max(maxTaylorErr, Math.Abs(predTaylor[i] - trueRes[i]));
                    maxReuseErr = Math.Max(maxReuseErr, Math.Abs(predReuse[i] - trueRes[i]));
                    Assert.True(MathF.Abs((block0Out[i] + predTaylor[i]) - fusedFinal[i]) < 1e-5f,
                        $"ForecastAndAdd mismatch at {i}: expected={block0Out[i] + predTaylor[i]}, actual={fusedFinal[i]}");
                }
            }
        }

        _output.WriteLine($"[TAYLORSEER-2] HitRate={taylor.CacheHitRate:P1} ({taylor.CacheHits}/{taylor.TotalSteps}), MaxTaylorErr={maxTaylorErr:E2}, MaxNaiveReuseErr={maxReuseErr:E2}");

        Assert.True(taylor.CacheHitRate >= 0.50f, $"Expected >= 50% skip rate, got {taylor.CacheHitRate:P1}");
        Assert.True(maxTaylorErr < 1e-5, $"Order-2 Newton TaylorSeer should be exact (<1e-5) on quadratic trajectory, got {maxTaylorErr:E2}");
        Assert.True(maxReuseErr > maxTaylorErr * 100.0, "Order-2 TaylorSeer should beat naive reuse by >100x");

        // Verify zero heap allocations during steady-state trajectory
        taylor.BeginTrajectory(steps, featDim);
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int s = 0; s < steps; s++)
        {
            float t = ts[s];
            if (!taylor.ShouldSkipRemainingBlocks(s, t, probe))
                taylor.RecordFullResidual(t, trueRes);
            else
                taylor.ForecastAndAdd(block0Out, t, fusedFinal);
        }
        long after = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, after - before);
    }

    [Fact]
    public void DiTStepForecaster_TeaCacheAndFbCache_IsolateCfgStreamsAndRespectEndpoints()
    {
        const int steps = 10;
        const int dim = 64;
        var tea = new DiTStepForecaster(new DiTStepForecasterOptions
        {
            Mode = DiTForecastMode.TeaCache,
            Preset = DiTForecastPreset.Wan21T2v1_3BModulated,
            Threshold = 0.25f,
            StreamCount = 2, // 0 = cond, 1 = uncond
            WarmupSteps = 1,
            ForceFinalStepFull = true
        });

        tea.BeginTrajectory(steps, dim);
        float[] condProbe = new float[dim];
        float[] uncondProbe = new float[dim];
        float[] condRes = new float[dim];
        float[] uncondRes = new float[dim];
        Array.Fill(condProbe, 1.0f);
        Array.Fill(uncondProbe, 2.0f);
        Array.Fill(condRes, 10.0f);
        Array.Fill(uncondRes, -5.0f);

        // Step 0 must be full compute for both streams
        Assert.False(tea.ShouldSkipRemainingBlocks(0, 1.0f, condProbe, streamId: 0));
        tea.RecordFullResidual(1.0f, condRes, streamId: 0);
        Assert.False(tea.ShouldSkipRemainingBlocks(0, 1.0f, uncondProbe, streamId: 1));
        tea.RecordFullResidual(1.0f, uncondRes, streamId: 1);

        // Step 1: tiny drift on cond -> skip; huge jump on uncond -> full recompute
        Array.Fill(condProbe, 1.005f);
        Array.Fill(uncondProbe, 6.0f);
        Assert.True(tea.ShouldSkipRemainingBlocks(1, 0.9f, condProbe, streamId: 0));
        Assert.False(tea.ShouldSkipRemainingBlocks(1, 0.9f, uncondProbe, streamId: 1));
        Array.Fill(uncondRes, -9.0f);
        tea.RecordFullResidual(0.9f, uncondRes, streamId: 1);

        // Verify streams did not overwrite each other
        float[] outC = new float[dim];
        float[] outU = new float[dim];
        tea.ForecastResidual(0.9f, outC, streamId: 0);
        tea.ForecastResidual(0.9f, outU, streamId: 1);
        Assert.Equal(10.0f, outC[0], precision: 5);
        Assert.Equal(-9.0f, outU[0], precision: 5);

        // Final step must be forced full compute
        Assert.False(tea.ShouldSkipRemainingBlocks(steps - 1, 0.0f, condProbe, streamId: 0));
        Assert.False(tea.ShouldSkipRemainingBlocks(steps - 1, 0.0f, uncondProbe, streamId: 1));
    }

    #endregion

    #region 4. VideoRoPE (RIFLEx Extrapolation + Cached Cos/Sin Tables)

    [Fact]
    public void VideoRoPE_RiflexModifiesSingleIntrinsicTemporalPairAndPreventsPhaseWraparound()
    {
        const int headDim = 128; // TemporalDim = 32 (16 pairs), Height = 48, Width = 48
        const int trainedLen = 21;
        const int targetLen = 63; // 3x horizon extrapolation
        const float safety = 0.9f;

        var baseline = new VideoRoPE(headDim: headDim, ropeTheta: 10000.0f);
        var riflex = VideoRoPE.CreateWithRiflex(
            headDim: headDim,
            ropeTheta: 10000.0f,
            trainedTemporalLength: trainedLen,
            targetTemporalLength: targetLen,
            safetyFactor: safety);

        Assert.True(riflex.RiflexEnabled);
        int k = riflex.IntrinsicFrequencyIndex;
        Assert.InRange(k, 0, baseline.TemporalFrequencies.Length - 1);

        // Verify ONLY the single intrinsic temporal frequency k changed
        int changedCount = 0;
        for (int i = 0; i < baseline.TemporalFrequencies.Length; i++)
        {
            if (MathF.Abs(riflex.TemporalFrequencies[i] - baseline.TemporalFrequencies[i]) > 1e-7f)
            {
                Assert.Equal(k, i);
                changedCount++;
            }
        }
        Assert.Equal(1, changedCount);

        // Spatial (H, W) frequencies must remain bit-for-bit identical
        Assert.True(baseline.HeightFrequencies.SequenceEqual(riflex.HeightFrequencies));
        Assert.True(baseline.WidthFrequencies.SequenceEqual(riflex.WidthFrequencies));

        // Intrinsic phase at targetLen must be <= 2 * pi * safety < 2 * pi (no periodic looping!)
        float phaseAtTarget = targetLen * riflex.TemporalFrequencies[k];
        Assert.True(phaseAtTarget <= 2.0f * MathF.PI * safety + 1e-4f, $"Intrinsic phase {phaseAtTarget} exceeded 2*pi*s");

        // Cached Apply3DRoPE & Apply3DRoPEBatch match scalar oracle and preserve L2 norm
        riflex.PrecomputeTables(maxT: 4, maxH: 4, maxW: 4);
        float[] vec = new float[headDim];
        for (int i = 0; i < headDim; i++) vec[i] = MathF.Sin(i * 0.25f + 0.1f);
        double normBefore = 0.0;
        for (int i = 0; i < headDim; i++) normBefore += (double)vec[i] * vec[i];

        float[] single = (float[])vec.Clone();
        riflex.Apply3DRoPE(single, t: 3, h: 2, w: 1);

        double normAfter = 0.0;
        for (int i = 0; i < headDim; i++) normAfter += (double)single[i] * single[i];
        Assert.Equal(Math.Sqrt(normBefore), Math.Sqrt(normAfter), precision: 4);

        // Batch must match single-vector application bit-accurately
        float[] batch = new float[4 * 4 * 4 * 2 * headDim];
        int targetTokenIdx = (3 * 4 + 2) * 4 + 1;
        vec.CopyTo(batch.AsSpan((targetTokenIdx * 2 + 1) * headDim, headDim));
        riflex.Apply3DRoPEBatch(batch, gridT: 4, gridH: 4, gridW: 4, numHeads: 2);
        var batchSlice = batch.AsSpan((targetTokenIdx * 2 + 1) * headDim, headDim);
        for (int i = 0; i < headDim; i++)
            Assert.True(MathF.Abs(single[i] - batchSlice[i]) < 1e-5f,
                $"VideoRoPE batch mismatch at {i}: single={single[i]}, batch={batchSlice[i]}");

        // Zero allocations after PrecomputeTables
        long before = GC.GetAllocatedBytesForCurrentThread();
        riflex.Apply3DRoPE(single, t: 2, h: 3, w: 1);
        long after = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, after - before);
    }

    #endregion

    #region 5. Plato's Key v2 (SgemmNT, Dual-Gram Ridge, LOOCV, Procrustes, Debiased CKA, Save/Open, Pooling)

    [Theory]
    [InlineData(20, 48, 12)] // N < d (Dual path)
    [InlineData(24, 24, 16)] // N == d
    [InlineData(48, 20, 12)] // N > d (Primal path)
    public void PlatoKeyCalibrator_PrimalAndDualRidge_MatchNumerically(int samples, int srcDim, int dstDim)
    {
        var rng = new Random(404 + samples);
        float[] x = new float[samples * srcDim];
        float[] y = new float[samples * dstDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < y.Length; i++) y[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        using var primal = PlatoKeyCalibrator.FitRidgePrimal(x, y, samples, srcDim, dstDim, lambda: 0.25f, center: true);
        using var dual = PlatoKeyCalibrator.FitRidgeDual(x, y, samples, srcDim, dstDim, lambda: 0.25f, center: true);
        using var auto = PlatoKeyCalibrator.FitRidge(x, y, samples, srcDim, dstDim, lambda: 0.25f, center: true);

        ReadOnlySpan<float> wp = primal.GetLayerWeights();
        ReadOnlySpan<float> wd = dual.GetLayerWeights();
        ReadOnlySpan<float> wa = auto.GetLayerWeights();
        float maxW = 0f;
        for (int i = 0; i < wp.Length; i++)
        {
            maxW = MathF.Max(maxW, MathF.Abs(wp[i] - wd[i]));
            Assert.True(MathF.Abs(wp[i] - wa[i]) < 1e-4f);
        }
        Assert.True(maxW < 1e-4f, $"Primal vs Dual weight max diff = {maxW}");

        float[] predP = new float[samples * dstDim];
        float[] predD = new float[samples * dstDim];
        primal.Project(x, predP, samples);
        dual.Project(x, predD, samples);

        float maxPred = 0f;
        for (int i = 0; i < predP.Length; i++)
            maxPred = MathF.Max(maxPred, MathF.Abs(predP[i] - predD[i]));
        Assert.True(maxPred < 1e-4f, $"Primal vs Dual prediction max diff = {maxPred}");
    }

    [Fact]
    public void PlatoKeyCalibrator_FitRidgeAutoLambda_SelectsRegularizerBeatingOverfit()
    {
        const int trainN = 32;
        const int testN = 32;
        const int srcDim = 48; // Underdetermined N < d where unregularized Ridge overfits noise
        const int dstDim = 8;

        var rng = new Random(505);
        float[] trueW = new float[dstDim * srcDim];
        for (int i = 0; i < trueW.Length; i++) trueW[i] = (float)(rng.NextDouble() * 0.4 - 0.2);

        float[] xTrain = new float[trainN * srcDim];
        float[] yTrain = new float[trainN * dstDim];
        float[] xTest = new float[testN * srcDim];
        float[] yTest = new float[testN * dstDim];

        void Fill(float[] x, float[] y, int n, float noiseStd)
        {
            for (int r = 0; r < n; r++)
            {
                for (int c = 0; c < srcDim; c++) x[r * srcDim + c] = (float)(rng.NextDouble() * 2.0 - 1.0);
                for (int o = 0; o < dstDim; o++)
                {
                    float acc = 0f;
                    for (int c = 0; c < srcDim; c++) acc += trueW[o * srcDim + c] * x[r * srcDim + c];
                    y[r * dstDim + o] = acc + (float)(rng.NextDouble() * 2.0 - 1.0) * noiseStd;
                }
            }
        }

        Fill(xTrain, yTrain, trainN, noiseStd: 0.6f);
        Fill(xTest, yTest, testN, noiseStd: 0.0f);

        using var overfit = PlatoKeyCalibrator.FitRidge(xTrain, yTrain, trainN, srcDim, dstDim, lambda: 1e-5f);
        var autoRes = PlatoKeyCalibrator.FitRidgeAutoLambda(xTrain, yTrain, trainN, srcDim, dstDim);
        using var tuned = autoRes.Projector;

        float[] pOver = new float[testN * dstDim];
        float[] pTuned = new float[testN * dstDim];
        overfit.Project(xTest, pOver, testN);
        tuned.Project(xTest, pTuned, testN);

        double mseOver = PlatoKeyAlignmentMetrics.ComputeMeanSquaredError(pOver, yTest);
        double mseTuned = PlatoKeyAlignmentMetrics.ComputeMeanSquaredError(pTuned, yTest);

        _output.WriteLine($"[LOOCV] BestLambda={autoRes.BestLambda}, LOOCV_MSE={autoRes.BestLoocvMse:F4}, TestMSE(overfit)={mseOver:F4}, TestMSE(tuned)={mseTuned:F4}");
        Assert.True(autoRes.BestLambda >= 1e-2f, $"Expected non-trivial regularization, got {autoRes.BestLambda}");
        Assert.True(mseTuned < mseOver, $"LOOCV-tuned MSE ({mseTuned:F4}) should beat overfit MSE ({mseOver:F4})");

        // Verify closed-form LOOCV MSE matches exact brute-force N-fold leave-one-out MSE to < 1e-4
        const int smallN = 10;
        float[] xSmall = xTrain.AsSpan(0, smallN * srcDim).ToArray();
        float[] ySmall = yTrain.AsSpan(0, smallN * dstDim).ToArray();
        const float checkLam = 1.0f;
        var singleLoocv = PlatoKeyCalibrator.FitRidgeAutoLambda(xSmall, ySmall, smallN, srcDim, dstDim, [checkLam], center: true);
        using var singleProj = singleLoocv.Projector;

        double bruteSumSq = 0.0;
        float[] xFold = new float[(smallN - 1) * srcDim];
        float[] yFold = new float[(smallN - 1) * dstDim];
        float[] predOne = new float[dstDim];
        for (int leave = 0; leave < smallN; leave++)
        {
            int dstRow = 0;
            for (int r = 0; r < smallN; r++)
            {
                if (r == leave) continue;
                Array.Copy(xSmall, r * srcDim, xFold, dstRow * srcDim, srcDim);
                Array.Copy(ySmall, r * dstDim, yFold, dstRow * dstDim, dstDim);
                dstRow++;
            }
            using var foldProj = PlatoKeyCalibrator.FitRidge(xFold, yFold, smallN - 1, srcDim, dstDim, lambda: checkLam, center: true);
            foldProj.Project(xSmall.AsSpan(leave * srcDim, srcDim), predOne, tokenCount: 1);
            for (int o = 0; o < dstDim; o++)
            {
                double diff = ySmall[leave * dstDim + o] - predOne[o];
                bruteSumSq += diff * diff;
            }
        }
        double bruteLoocvMse = bruteSumSq / (smallN * dstDim);
        Assert.True(Math.Abs(singleLoocv.BestLoocvMse - bruteLoocvMse) < 1e-4,
            $"Closed-form LOOCV ({singleLoocv.BestLoocvMse:F6}) != brute-force LOOCV ({bruteLoocvMse:F6})");
    }

    [Fact]
    public void PlatoKeyCalibrator_FitProcrustes_EnforcesOrthogonalityAndRecoversRotationAndScale()
    {
        const int dim = 24;
        const int samples = 80;
        const float trueScale = 2.3f;

        var rng = new Random(606);
        // Generate exact random orthogonal matrix R [dim, dim] via Gram-Schmidt
        double[] rMat = GenerateRandomOrthogonal(dim, rng);
        float[] shift = new float[dim];
        for (int i = 0; i < dim; i++) shift[i] = (float)(rng.NextDouble() * 1.0 - 0.5);

        float[] x = new float[samples * dim];
        float[] y = new float[samples * dim];
        for (int n = 0; n < samples; n++)
        {
            for (int c = 0; c < dim; c++) x[n * dim + c] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int o = 0; o < dim; o++)
            {
                double acc = 0.0;
                for (int c = 0; c < dim; c++) acc += rMat[o * dim + c] * x[n * dim + c];
                y[n * dim + o] = (float)(trueScale * acc) + shift[o];
            }
        }

        using var proc = PlatoKeyCalibrator.FitProcrustes(x, y, samples, dim, dim, center: true, isotropicScale: true);
        Assert.Equal(trueScale, proc.Scale, precision: 3);

        // Verify Q * Q^T == I
        ReadOnlySpan<float> q = proc.GetLayerWeights();
        double maxOrthoErr = 0.0;
        for (int i = 0; i < dim; i++)
        {
            for (int j = 0; j < dim; j++)
            {
                double dot = 0.0;
                for (int k = 0; k < dim; k++) dot += (double)q[i * dim + k] * q[j * dim + k];
                maxOrthoErr = Math.Max(maxOrthoErr, Math.Abs(dot - (i == j ? 1.0 : 0.0)));
            }
        }
        Assert.True(maxOrthoErr < 1e-4, $"Procrustes Q Q^T != I: maxErr={maxOrthoErr}");

        var report = PlatoKeyAlignmentMetrics.Evaluate(proc, x, y, samples);
        Assert.True(report.MeanSquaredError < 1e-4, $"Procrustes MSE too high: {report.MeanSquaredError}");
        Assert.True(report.DebiasedLinearCka > 0.9999);
        Assert.True(report.MeanCosineSimilarity > 0.9999);
        Assert.Equal(1.0, report.RecallAt1, precision: 6);
        Assert.Equal(1.0, report.RecallAt5, precision: 6);

        // Also check rectangular semi-orthogonal Procrustes (tall: dstDim=24 > srcDim=12 => Q^T Q == I_12)
        float[] xSmall = new float[samples * 12];
        for (int i = 0; i < xSmall.Length; i++) xSmall[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        using var tall = PlatoKeyCalibrator.FitProcrustes(xSmall, y, samples, sourceDim: 12, targetDim: dim, center: true);
        ReadOnlySpan<float> qt = tall.GetLayerWeights();
        double maxTallErr = 0.0;
        for (int i = 0; i < 12; i++)
        {
            for (int j = 0; j < 12; j++)
            {
                double dot = 0.0;
                for (int r = 0; r < dim; r++) dot += (double)qt[r * 12 + i] * qt[r * 12 + j];
                maxTallErr = Math.Max(maxTallErr, Math.Abs(dot - (i == j ? 1.0 : 0.0)));
            }
        }
        Assert.True(maxTallErr < 1e-4, $"Tall Procrustes Q^T Q != I: maxErr={maxTallErr}");
    }

    [Fact]
    public void PlatoKeyAlignmentMetrics_DebiasedLinearCka_IsRotationScaleInvariantAndUnbiasedOnNoise()
    {
        const int n = 40;
        const int dim = 32;
        var rng = new Random(707);
        double[] rot = GenerateRandomOrthogonal(dim, rng);

        float[] x = new float[n * dim];
        float[] yRotScaled = new float[n * dim];
        for (int i = 0; i < n; i++)
        {
            for (int d = 0; d < dim; d++) x[i * dim + d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int o = 0; o < dim; o++)
            {
                double acc = 0.0;
                for (int d = 0; d < dim; d++) acc += rot[o * dim + d] * x[i * dim + d];
                yRotScaled[i * dim + o] = (float)(3.7 * acc + 0.4 * o);
            }
        }

        double ckaSame = PlatoKeyAlignmentMetrics.ComputeDebiasedLinearCka(x, yRotScaled, n, dim, dim);
        Assert.Equal(1.0, ckaSame, precision: 5);

        // High-dimensional independent noise (d = 128 > n = 32): debiased CKA stays near 0
        const int highDim = 128;
        float[] noiseA = new float[32 * highDim];
        float[] noiseB = new float[32 * highDim];
        for (int i = 0; i < noiseA.Length; i++)
        {
            noiseA[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            noiseB[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        double ckaNoise = PlatoKeyAlignmentMetrics.ComputeDebiasedLinearCka(noiseA, noiseB, 32, highDim, highDim);
        _output.WriteLine($"[DEBIASED CKA] Rotated+Scaled={ckaSame:F6}, IndependentNoise(32x128)={ckaNoise:F4}");
        Assert.InRange(ckaNoise, -0.25, 0.25);
    }

    [Theory]
    [InlineData("F32", 1e-5f)]
    [InlineData("F16", 1e-2f)]
    [InlineData("BF16", 2e-2f)]
    public void PlatoKeyProjector_SaveAndOpen_RoundTripsSingleAndMultiLayerAcrossDtypes(string dtype, float tol)
    {
        const int srcDim = 19; // Odd dims exercise SgemmNT edge handling
        const int dstDim = 13;
        const int tokens = 5;

        var rng = new Random(808);
        float[] w0 = RandomArray(dstDim * srcDim, rng);
        float[] w1 = RandomArray(dstDim * srcDim, rng);
        float[] b0 = RandomArray(dstDim, rng, 0.25f);
        float[] b1 = RandomArray(dstDim, rng, 0.25f);
        float[] m0 = RandomArray(srcDim, rng, 0.2f);
        float[] m1 = RandomArray(srcDim, rng, 0.2f);
        float[] outMean = RandomArray(dstDim, rng, 0.2f);
        float[] src0 = RandomArray(tokens * srcDim, rng);
        float[] src1 = RandomArray(tokens * srcDim, rng);

        string singlePath = Path.Combine(Path.GetTempPath(), $"plato_save_single_{dtype}_{Guid.NewGuid():N}.safetensors");
        string multiPath = Path.Combine(Path.GetTempPath(), $"plato_save_multi_{dtype}_{Guid.NewGuid():N}.safetensors");
        try
        {
            // 1. Single-layer roundtrip
            using var singleOrig = new PlatoKeyProjector(srcDim, dstDim, w0, b0, scale: 1.35f, inputMean: m0, outputMean: outMean);
            singleOrig.Save(singlePath, dtype);
            using var singleLoaded = PlatoKeyProjector.Open(singlePath);

            Assert.Equal(srcDim, singleLoaded.SourceDim);
            Assert.Equal(dstDim, singleLoaded.TargetDim);
            Assert.Equal(1, singleLoaded.LayerCount);
            Assert.Equal(1.35f, singleLoaded.Scale, precision: 5);

            float[] expSingle = new float[tokens * dstDim];
            float[] actSingle = new float[tokens * dstDim];
            singleOrig.Project(src0, expSingle, tokens);
            singleLoaded.Project(src0, actSingle, tokens);
            for (int i = 0; i < expSingle.Length; i++)
                Assert.True(MathF.Abs(expSingle[i] - actSingle[i]) <= tol, $"Single {dtype} diff at {i}: {MathF.Abs(expSingle[i] - actSingle[i])}");

            // 2. Multi-layer roundtrip
            using var multiOrig = PlatoKeyProjector.CreateMultiLayer(
                srcDim, dstDim,
                [w0, w1],
                [b0, b1],
                [m0, m1],
                [0.8f, 1.2f],
                outMean);
            multiOrig.Save(multiPath, dtype);
            using var multiLoaded = PlatoKeyProjector.Open(multiPath);

            Assert.Equal(2, multiLoaded.LayerCount);
            float[] expMulti = new float[tokens * dstDim];
            float[] actMulti = new float[tokens * dstDim];
            ReadOnlyMemory<float>[] inputs = [src0, src1];
            multiOrig.ProjectMultiLayer(inputs, expMulti, tokens);
            multiLoaded.ProjectMultiLayer(inputs, actMulti, tokens);
            for (int i = 0; i < expMulti.Length; i++)
                Assert.True(MathF.Abs(expMulti[i] - actMulti[i]) <= tol * 2f, $"Multi {dtype} diff at {i}: {MathF.Abs(expMulti[i] - actMulti[i])}");
        }
        finally
        {
            if (File.Exists(singlePath)) File.Delete(singlePath);
            if (File.Exists(multiPath)) File.Delete(multiPath);
        }
    }

    [Fact]
    public void PlatoKeyProjector_PoolTokens_AllModesAccurateAndZeroAlloc()
    {
        const int tokens = 4;
        const int dim = 21;
        float[] seq = new float[tokens * dim];
        for (int t = 0; t < tokens; t++)
        {
            for (int d = 0; d < dim; d++)
                seq[t * dim + d] = (t + 1) * (d + 1) * 0.1f;
        }

        float[] pooled = new float[dim];

        // Mean (unnormalized)
        PlatoKeyProjector.PoolTokens(seq, tokens, dim, pooled, TokenPoolingMode.Mean, l2Normalize: false);
        Assert.Equal(2.5f * 0.1f, pooled[0], precision: 5); // mean(1,2,3,4) * 0.1

        // EOS with validTokenCount=3 selects token index 2 (multiplier 3)
        PlatoKeyProjector.PoolTokens(seq, tokens, dim, pooled, TokenPoolingMode.Eos, l2Normalize: false, validTokenCount: 3);
        Assert.Equal(3.0f * 0.1f, pooled[0], precision: 5);

        // Max selects token index 3 (multiplier 4)
        PlatoKeyProjector.PoolTokens(seq, tokens, dim, pooled, TokenPoolingMode.Max, l2Normalize: false);
        Assert.Equal(4.0f * 0.1f, pooled[0], precision: 5);

        // NormWeighted + L2 normalize => unit length
        PlatoKeyProjector.PoolTokens(seq, tokens, dim, pooled, TokenPoolingMode.NormWeighted, l2Normalize: true);
        double normSq = 0.0;
        for (int d = 0; d < dim; d++) normSq += (double)pooled[d] * pooled[d];
        Assert.Equal(1.0, Math.Sqrt(normSq), precision: 5);

        // Zero allocations
        long before = GC.GetAllocatedBytesForCurrentThread();
        PlatoKeyProjector.PoolTokens(seq, tokens, dim, pooled, TokenPoolingMode.NormWeighted, l2Normalize: true);
        long after = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, after - before);
    }

    [Fact]
    public void PlatoKeyProjector_SgemmNtProjection_MatchesScalarOracleAndAcceleratesThroughput()
    {
        const int tokens = 128;
        const int srcDim = 512;
        const int dstDim = 512;

        var rng = new Random(909);
        float[] w = RandomArray(dstDim * srcDim, rng);
        float[] bias = RandomArray(dstDim, rng, 0.25f);
        float[] src = RandomArray(tokens * srcDim, rng);

        using var projector = new PlatoKeyProjector(srcDim, dstDim, w, bias);
        float[] actual = new float[tokens * dstDim];
        float[] expected = new float[tokens * dstDim];

        // Warmup
        projector.Project(src, actual, tokens);

        // Naive single-threaded scalar oracle
        var swScalar = Stopwatch.StartNew();
        for (int t = 0; t < tokens; t++)
        {
            int xOff = t * srcDim;
            int yOff = t * dstDim;
            for (int o = 0; o < dstDim; o++)
            {
                int wOff = o * srcDim;
                float acc = bias[o];
                for (int k = 0; k < srcDim; k++)
                    acc += w[wOff + k] * src[xOff + k];
                expected[yOff + o] = acc;
            }
        }
        swScalar.Stop();

        const int iters = 10;
        long minSimdTicks = long.MaxValue;
        for (int it = 0; it < iters; it++)
        {
            long t0 = Stopwatch.GetTimestamp();
            projector.Project(src, actual, tokens);
            long t1 = Stopwatch.GetTimestamp();
            minSimdTicks = Math.Min(minSimdTicks, t1 - t0);
        }

        float maxDiff = 0f;
        for (int i = 0; i < expected.Length; i++)
            maxDiff = MathF.Max(maxDiff, MathF.Abs(expected[i] - actual[i]));

        double sgemmMs = (double)minSimdTicks * 1000.0 / Stopwatch.Frequency;
        double scalarMs = swScalar.Elapsed.TotalMilliseconds;
        double speedup = scalarMs / Math.Max(sgemmMs, 1e-4);
        double gflops = (2.0 * tokens * srcDim * dstDim) / (sgemmMs * 1e6);

        _output.WriteLine($"[PLATOKEY SGEMM] {tokens}x{srcDim}->{dstDim}: SgemmNT={sgemmMs:F2} ms ({gflops:F1} GFLOPS), Scalar={scalarMs:F2} ms, Speedup={speedup:F1}x, MaxDiff={maxDiff:E2}");
        Assert.True(maxDiff < 1e-3f, $"SgemmNT projection mismatch vs scalar oracle: {maxDiff}");
        Assert.True(speedup > 2.0, $"Expected >2x SgemmNT speedup over scalar loop, got {speedup:F2}x");
    }

    [Fact]
    public void DiTStepForecaster_MagCache_DisabledOnDistilledLowStepRuns()
    {
        var forecaster = new DiTStepForecaster(new DiTStepForecasterOptions
        {
            Mode = DiTForecastMode.MagCache,
            Threshold = 0.25f,
            WarmupSteps = 1,
            MaxConsecutiveSkips = 4,
            ForceFinalStepFull = true,
        });

        const int dim = 64;
        forecaster.BeginTrajectory(totalSteps: 8, residualLength: dim);
        var probe = new float[dim];
        var residual = new float[dim];
        Array.Fill(probe, 1.0f);
        Array.Fill(residual, 0.5f);

        for (int step = 0; step < 8; step++)
        {
            bool skipped = forecaster.ShouldSkipRemainingBlocks(step, 1.0f - step / 8.0f, probe);
            Assert.False(skipped, $"MagCache must remain strictly OFF for distilled 8-step runs (step {step}).");
            forecaster.RecordFullResidual(1.0f - step / 8.0f, residual);
        }

        Assert.Equal(0, forecaster.CacheHits);
        Assert.Equal(8, forecaster.FullEvaluations);
    }

    [Fact]
    public void DiTStepForecaster_MagCache_SkipsWhenMagnitudeStableAndRecomputesOnJump()
    {
        var forecaster = new DiTStepForecaster(new DiTStepForecasterOptions
        {
            Mode = DiTForecastMode.MagCache,
            Threshold = 0.15f,
            WarmupSteps = 1,
            MaxConsecutiveSkips = 4,
            ForceFinalStepFull = true,
        });

        const int dim = 64;
        const int totalSteps = 20;
        forecaster.BeginTrajectory(totalSteps: totalSteps, residualLength: dim);
        var probe = new float[dim];
        var residual = new float[dim];
        Array.Fill(residual, 0.25f);

        bool skippedStable = false;
        bool recomputedOnJump = false;
        for (int step = 0; step < totalSteps; step++)
        {
            float amp = step == 10 ? 3.5f : (1.0f + 0.01f * (step % 3));
            Array.Fill(probe, amp);
            bool skipped = forecaster.ShouldSkipRemainingBlocks(step, 1.0f - step / (float)totalSteps, probe);
            if (step == 10)
                recomputedOnJump = !skipped;
            else if (step >= 1 && step < totalSteps - 1 && skipped)
                skippedStable = true;
            else if (step == totalSteps - 1)
                Assert.False(skipped, "Final step must force full evaluation.");

            if (!skipped)
                forecaster.RecordFullResidual(1.0f - step / (float)totalSteps, residual);
        }

        Assert.True(skippedStable, "MagCache should skip blocks on stable-magnitude 20-step trajectories.");
        Assert.True(recomputedOnJump, "MagCache must force full recomputation on a large magnitude jump.");
        Assert.True(forecaster.CacheHits > 0);
    }

    #endregion

    private static float[] RandomArray(int len, Random rng, float amplitude = 1.0f)
    {
        float[] arr = new float[len];
        for (int i = 0; i < len; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * amplitude;
        return arr;
    }

    private static double[] GenerateRandomOrthogonal(int dim, Random rng)
    {
        double[] m = new double[dim * dim];
        for (int r = 0; r < dim; r++)
        {
            for (int c = 0; c < dim; c++)
                m[r * dim + c] = rng.NextDouble() * 2.0 - 1.0;

            // Modified Gram-Schmidt against previous rows
            for (int prev = 0; prev < r; prev++)
            {
                double dot = 0.0;
                for (int c = 0; c < dim; c++) dot += m[r * dim + c] * m[prev * dim + c];
                for (int c = 0; c < dim; c++) m[r * dim + c] -= dot * m[prev * dim + c];
            }

            double norm = 0.0;
            for (int c = 0; c < dim; c++) norm += m[r * dim + c] * m[r * dim + c];
            double inv = 1.0 / Math.Sqrt(norm);
            for (int c = 0; c < dim; c++) m[r * dim + c] *= inv;
        }
        return m;
    }
}
