namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;

/// <summary>
/// Pure .NET 10 implementation of <c>FlowUniPCMultistepScheduler</c> (matching EchoMimicV3 / Wan 2.1
/// <c>fm_solvers_unipc.py</c>) for fast 4–12 step flow-matching denoising.
/// Supports <c>solver_order = 2</c>, <c>solver_type = "bh2"</c>, <c>predict_x0 = true</c>,
/// <c>lower_order_final = true</c>, and shifted flow sigma schedules, plus an optional 1st-order
/// FlowMatch Euler mode for diagnostics.
/// </summary>
public sealed class FlowUniPCMultistepScheduler
{
    public int NumTrainTimesteps { get; }
    public int SolverOrder { get; }
    public bool LowerOrderFinal { get; }
    public bool UseBh2 { get; }

    public float[] Sigmas { get; private set; } = Array.Empty<float>();
    public float[] Timesteps { get; private set; } = Array.Empty<float>();
    public int NumInferenceSteps { get; private set; }

    private readonly float _initSigmaMax;
    private readonly float _initSigmaMin;
    private float[]?[] _modelOutputs;
    private float[]? _lastSample;
    private int _lowerOrderNums;
    private int _thisOrder = 1;

    public FlowUniPCMultistepScheduler(
        int numTrainTimesteps = 1000,
        int solverOrder = 2,
        float initShift = 1.0f,
        bool useBh2 = true,
        bool lowerOrderFinal = true)
    {
        if (numTrainTimesteps < 2) throw new ArgumentOutOfRangeException(nameof(numTrainTimesteps));
        if (solverOrder is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(solverOrder));

        NumTrainTimesteps = numTrainTimesteps;
        SolverOrder = solverOrder;
        UseBh2 = useBh2;
        LowerOrderFinal = lowerOrderFinal;

        // Match FlowUniPCMultistepScheduler.__init__:
        // alphas = linspace(1, 1/T, T)[::-1] -> sigmas = 1 - alphas in [0, 1 - 1/T]
        float sMin = 0.0f;
        float sMax = 1.0f - 1.0f / numTrainTimesteps;
        _initSigmaMin = initShift * sMin / (1.0f + (initShift - 1.0f) * sMin);
        _initSigmaMax = initShift * sMax / (1.0f + (initShift - 1.0f) * sMax);
        _modelOutputs = new float[solverOrder][];
    }

    /// <summary>
    /// Configures the shifted flow-matching sigma and timestep schedule for <paramref name="numInferenceSteps"/> steps.
    /// </summary>
    public void SetTimesteps(int numInferenceSteps, float shift = 5.0f)
    {
        if (numInferenceSteps < 1) throw new ArgumentOutOfRangeException(nameof(numInferenceSteps));
        if (shift <= 0f) throw new ArgumentOutOfRangeException(nameof(shift));

        NumInferenceSteps = numInferenceSteps;
        var sigmas = new float[numInferenceSteps + 1];
        var timesteps = new float[numInferenceSteps];

        for (int i = 0; i < numInferenceSteps; i++)
        {
            double frac = (double)i / numInferenceSteps;
            double s = _initSigmaMax + (_initSigmaMin - _initSigmaMax) * frac;
            double shifted = shift * s / (1.0 + (shift - 1.0) * s);
            sigmas[i] = (float)shifted;
            timesteps[i] = (float)(shifted * NumTrainTimesteps);
        }
        sigmas[numInferenceSteps] = 0.0f;

        Sigmas = sigmas;
        Timesteps = timesteps;
        _modelOutputs = new float[SolverOrder][];
        _lastSample = null;
        _lowerOrderNums = 0;
        _thisOrder = 1;
    }

    /// <summary>
    /// Advances <paramref name="sample"/> from step <paramref name="stepIndex"/> to <c>stepIndex + 1</c>
    /// using the flow-matching velocity prediction <paramref name="modelOutput"/>.
    /// </summary>
    public float[] Step(ReadOnlySpan<float> modelOutput, int stepIndex, ReadOnlySpan<float> sample, bool useEuler = false)
    {
        if (stepIndex < 0 || stepIndex >= NumInferenceSteps)
            throw new ArgumentOutOfRangeException(nameof(stepIndex));
        if (modelOutput.Length != sample.Length)
            throw new ArgumentException("modelOutput and sample lengths must match.");

        int n = sample.Length;
        float sigmaCurr = Sigmas[stepIndex];
        float sigmaNext = Sigmas[stepIndex + 1];

        if (useEuler)
        {
            float dt = sigmaNext - sigmaCurr;
            var eulerOut = new float[n];
            for (int i = 0; i < n; i++)
                eulerOut[i] = sample[i] + dt * modelOutput[i];
            return eulerOut;
        }

        // Convert flow_prediction to x0_pred = sample - sigma_t * model_output
        var mCurr = new float[n];
        for (int i = 0; i < n; i++)
            mCurr[i] = sample[i] - sigmaCurr * modelOutput[i];

        // Exact final step when sigmaNext == 0 -> x_0 = x0_pred (avoids log(0) singularity)
        var workingSample = new float[n];
        sample.CopyTo(workingSample);

        bool useCorrector = stepIndex > 0 && _lastSample != null && sigmaCurr > 1e-6f;
        if (useCorrector)
        {
            workingSample = CorrectorUpdate(mCurr, _lastSample!, stepIndex, _thisOrder);
        }

        // Shift model output history buffer
        for (int i = 0; i < SolverOrder - 1; i++)
            _modelOutputs[i] = _modelOutputs[i + 1];
        _modelOutputs[^1] = mCurr;

        int order = LowerOrderFinal
            ? Math.Min(SolverOrder, NumInferenceSteps - stepIndex)
            : SolverOrder;
        _thisOrder = Math.Min(order, _lowerOrderNums + 1);
        _lastSample = workingSample;

        float[] nextSample;
        if (sigmaNext <= 1e-7f)
        {
            // Analytical limit as sigma_t -> 0: x_0 = x0_pred
            nextSample = (float[])mCurr.Clone();
        }
        else
        {
            nextSample = PredictorUpdate(workingSample, stepIndex, _thisOrder);
        }

        if (_lowerOrderNums < SolverOrder)
            _lowerOrderNums++;

        return nextSample;
    }

    private float[] PredictorUpdate(float[] x, int stepIndex, int order)
    {
        double sigmaT = Sigmas[stepIndex + 1];
        double sigmaS0 = Sigmas[stepIndex];
        double alphaT = 1.0 - sigmaT;
        double alphaS0 = 1.0 - sigmaS0;

        double lambdaT = Math.Log(alphaT) - Math.Log(sigmaT);
        double lambdaS0 = Math.Log(alphaS0) - Math.Log(sigmaS0);
        double h = lambdaT - lambdaS0;
        double hh = -h; // predict_x0 = true
        double hPhi1 = Math.Exp(hh) - 1.0;
        double bH = UseBh2 ? hPhi1 : hh;

        float[] m0 = _modelOutputs[^1]!;
        double ratio = sigmaT / sigmaS0;
        double coeffM0 = -alphaT * hPhi1;
        double coeffRes = -alphaT * bH;

        var outArr = new float[x.Length];
        if (order <= 1 || _modelOutputs.Length < 2 || _modelOutputs[^2] == null)
        {
            for (int i = 0; i < x.Length; i++)
                outArr[i] = (float)(ratio * x[i] + coeffM0 * m0[i]);
            return outArr;
        }

        if (order == 2)
        {
            int si = stepIndex - 1;
            double sigmaSi = Sigmas[si];
            double alphaSi = 1.0 - sigmaSi;
            double lambdaSi = Math.Log(alphaSi) - Math.Log(sigmaSi);
            double rk = (lambdaSi - lambdaS0) / h;
            float[] m1 = _modelOutputs[^2]!;
            double scale = coeffRes * (0.5 / rk);
            for (int i = 0; i < x.Length; i++)
            {
                double d1 = m1[i] - m0[i];
                outArr[i] = (float)(ratio * x[i] + coeffM0 * m0[i] + scale * d1);
            }
            return outArr;
        }

        // Order 3 general Vandermonde solve
        var rks = new List<double>();
        var d1s = new List<float[]>();
        for (int k = 1; k < order; k++)
        {
            int si = stepIndex - k;
            float[]? mk = _modelOutputs[^(k + 1)];
            if (mk == null) break;
            double sigmaSi = Sigmas[si];
            double alphaSi = 1.0 - sigmaSi;
            double rk = (Math.Log(alphaSi) - Math.Log(sigmaSi) - lambdaS0) / h;
            rks.Add(rk);
            d1s.Add(mk);
        }
        double[] rhos = SolveUniPCRhos(rks, hh, bH, includeCurrent: false);
        for (int i = 0; i < x.Length; i++)
        {
            double predRes = 0.0;
            for (int k = 0; k < d1s.Count; k++)
                predRes += rhos[k] * (d1s[k][i] - m0[i]) / rks[k];
            outArr[i] = (float)(ratio * x[i] + coeffM0 * m0[i] + coeffRes * predRes);
        }
        return outArr;
    }

    private float[] CorrectorUpdate(float[] modelT, float[] lastSample, int stepIndex, int order)
    {
        double sigmaT = Sigmas[stepIndex];
        double sigmaS0 = Sigmas[stepIndex - 1];
        double alphaT = 1.0 - sigmaT;
        double alphaS0 = 1.0 - sigmaS0;

        double lambdaT = Math.Log(alphaT) - Math.Log(sigmaT);
        double lambdaS0 = Math.Log(alphaS0) - Math.Log(sigmaS0);
        double h = lambdaT - lambdaS0;
        double hh = -h;
        double hPhi1 = Math.Exp(hh) - 1.0;
        double bH = UseBh2 ? hPhi1 : hh;

        float[] m0 = _modelOutputs[^1]!;
        double ratio = sigmaT / sigmaS0;
        double coeffM0 = -alphaT * hPhi1;
        double coeffRes = -alphaT * bH;

        var outArr = new float[lastSample.Length];
        if (order == 1)
        {
            for (int i = 0; i < lastSample.Length; i++)
                outArr[i] = (float)(ratio * lastSample[i] + coeffM0 * m0[i] + coeffRes * 0.5 * (modelT[i] - m0[i]));
            return outArr;
        }

        var rks = new List<double>();
        var prevMs = new List<float[]>();
        for (int k = 1; k < order; k++)
        {
            int si = stepIndex - (k + 1);
            if (si < 0) break;
            float[]? mk = _modelOutputs[^(k + 1)];
            if (mk == null) break;
            double sigmaSi = Sigmas[si];
            double alphaSi = 1.0 - sigmaSi;
            double rk = (Math.Log(alphaSi) - Math.Log(sigmaSi) - lambdaS0) / h;
            rks.Add(rk);
            prevMs.Add(mk);
        }

        double[] rhos = SolveUniPCRhos(rks, hh, bH, includeCurrent: true);
        double rhoLast = rhos[^1];

        for (int i = 0; i < lastSample.Length; i++)
        {
            double corrRes = 0.0;
            for (int k = 0; k < prevMs.Count; k++)
                corrRes += rhos[k] * (prevMs[k][i] - m0[i]) / rks[k];
            double d1T = modelT[i] - m0[i];
            outArr[i] = (float)(ratio * lastSample[i] + coeffM0 * m0[i] + coeffRes * (corrRes + rhoLast * d1T));
        }
        return outArr;
    }

    private static double[] SolveUniPCRhos(List<double> prevRks, double hh, double bH, bool includeCurrent)
    {
        int n = prevRks.Count + (includeCurrent ? 1 : 0);
        if (n == 0) return Array.Empty<double>();
        if (n == 1 && !includeCurrent) return [0.5];

        var mat = new double[n, n];
        var rhs = new double[n];
        double hPhiK = (Math.Exp(hh) - 1.0) / hh - 1.0;
        double fact = 1.0;

        for (int row = 0; row < n; row++)
        {
            for (int col = 0; col < prevRks.Count; col++)
                mat[row, col] = Math.Pow(prevRks[col], row);
            if (includeCurrent)
                mat[row, n - 1] = 1.0; // rks[-1] = 1.0

            rhs[row] = hPhiK * fact / bH;
            fact *= row + 2;
            hPhiK = hPhiK / hh - 1.0 / fact;
        }

        return SolveLinearSystem(mat, rhs, n);
    }

    private static double[] SolveLinearSystem(double[,] a, double[] b, int n)
    {
        var m = new double[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) m[i, j] = a[i, j];
            m[i, n] = b[i];
        }

        for (int col = 0; col < n; col++)
        {
            int pivot = col;
            double maxAbs = Math.Abs(m[col, col]);
            for (int row = col + 1; row < n; row++)
            {
                double v = Math.Abs(m[row, col]);
                if (v > maxAbs) { maxAbs = v; pivot = row; }
            }
            if (pivot != col)
            {
                for (int j = col; j <= n; j++)
                    (m[col, j], m[pivot, j]) = (m[pivot, j], m[col, j]);
            }
            double diag = m[col, col];
            if (Math.Abs(diag) < 1e-18) continue;
            for (int row = col + 1; row < n; row++)
            {
                double f = m[row, col] / diag;
                for (int j = col; j <= n; j++)
                    m[row, j] -= f * m[col, j];
            }
        }

        var x = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            double sum = m[i, n];
            for (int j = i + 1; j < n; j++) sum -= m[i, j] * x[j];
            x[i] = Math.Abs(m[i, i]) < 1e-18 ? 0.0 : sum / m[i, i];
        }
        return x;
    }
}
