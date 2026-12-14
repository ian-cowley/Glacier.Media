namespace Glacier.Media.Image;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

/// <summary>
/// Result of automatic Leave-One-Out Cross-Validation (LOOCV) Ridge regularization search.
/// </summary>
public readonly record struct RidgeAutoTuneResult(
    PlatoKeyProjector Projector,
    float BestLambda,
    double BestLoocvMse);

/// <summary>
/// Pure C# closed-form cross-encoder alignment calibrators for generating Plato's Key projections:
/// - Automatic Primal (<c>N &gt;= d</c>) / Dual Woodbury Gram (<c>N &lt; d</c>) double-precision SIMD Ridge Regression
/// - Closed-form Leave-One-Out Cross-Validation (LOOCV) automatic <c>lambda*</c> selection
/// - Orthogonal &amp; Scaled Procrustes alignment via double-precision Newton-Schulz polar decomposition.
/// </summary>
public static class PlatoKeyCalibrator
{
    private static readonly float[] DefaultLambdaGrid =
    [
        1e-4f, 3e-4f, 1e-3f, 3e-3f, 1e-2f, 3e-2f, 1e-1f, 3e-1f, 1.0f, 3.0f, 10.0f, 30.0f, 100.0f
    ];

    /// <summary>
    /// Fits a closed-form Ridge regression projector minimizing <c>||X_c W^T - Y_c||_F^2 + lambda ||W||_F^2</c>.
    /// Automatically selects the Dual / Woodbury Gram solver when <c>sampleCount &lt; sourceDim</c>
    /// (O(N^3) vs O(d^3), 100x-500x faster for high-dim LLM/DiT embeddings) and Primal Normal Equations otherwise.
    /// </summary>
    public static PlatoKeyProjector FitRidge(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim,
        float lambda = 1e-2f,
        bool center = true)
    {
        ValidateCalibrationInputs(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim);
        ValidateLambda(lambda);

        return sampleCount < sourceDim
            ? FitRidgeDual(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim, lambda, center)
            : FitRidgePrimal(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim, lambda, center);
    }

    /// <summary>
    /// Explicitly solves Primal Ridge normal equations <c>(X_c^T X_c + lambda I_d) W^T = X_c^T Y_c</c>
    /// using parallelized double-precision SIMD accumulation and Cholesky factorization.
    /// </summary>
    public static PlatoKeyProjector FitRidgePrimal(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim,
        float lambda = 1e-2f,
        bool center = true)
    {
        ValidateCalibrationInputs(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim);
        ValidateLambda(lambda);

        CenterMatrices(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim, center,
            out double[] xc, out double[] yc, out double[] muX, out double[] muY);

        // Compute A = X_c^T X_c + lambda * I [sourceDim, sourceDim] and B = X_c^T Y_c [sourceDim, targetDim]
        // Transpose X_c to [sourceDim, sampleCount] and Y_c to [targetDim, sampleCount] for contiguous SIMD dot products.
        double[] xt = Transpose(xc, sampleCount, sourceDim);
        double[] yt = Transpose(yc, sampleCount, targetDim);

        double[] a = new double[checked(sourceDim * sourceDim)];
        double[] b = new double[checked(sourceDim * targetDim)];

        Parallel.For(0, sourceDim, i =>
        {
            int iOff = i * sampleCount;
            int aRow = i * sourceDim;
            for (int j = i; j < sourceDim; j++)
            {
                double dot = DotDouble(xt, iOff, xt, j * sampleCount, sampleCount);
                a[aRow + j] = dot;
            }

            int bRow = i * targetDim;
            for (int o = 0; o < targetDim; o++)
            {
                b[bRow + o] = DotDouble(xt, iOff, yt, o * sampleCount, sampleCount);
            }
        });

        for (int i = 0; i < sourceDim; i++)
        {
            a[i * sourceDim + i] += lambda;
            for (int j = 0; j < i; j++)
            {
                a[i * sourceDim + j] = a[j * sourceDim + i];
            }
        }

        CholeskyInPlace(a, sourceDim);

        float[] weightRowMajor = new float[checked(targetDim * sourceDim)];
        Parallel.For(0, targetDim, o =>
        {
            double[] col = new double[sourceDim];
            // Forward substitution: L * z = b[:, o]
            for (int i = 0; i < sourceDim; i++)
            {
                int iRow = i * sourceDim;
                double sum = b[i * targetDim + o] - DotDouble(a, iRow, col, 0, i);
                col[i] = sum / a[iRow + i];
            }

            // Backward substitution: L^T * w_o = z
            for (int i = sourceDim - 1; i >= 0; i--)
            {
                double sum = col[i];
                for (int k = i + 1; k < sourceDim; k++)
                {
                    sum -= a[k * sourceDim + i] * col[k];
                }
                col[i] = sum / a[i * sourceDim + i];
            }

            int dstRow = o * sourceDim;
            for (int i = 0; i < sourceDim; i++)
            {
                weightRowMajor[dstRow + i] = (float)col[i];
            }
        });

        return BuildProjector(sourceDim, targetDim, weightRowMajor, center, muX, muY, scale: 1.0f);
    }

    /// <summary>
    /// Explicitly solves Dual / Woodbury Gram Ridge <c>(X_c X_c^T + lambda I_N) A = Y_c</c>, <c>W = A^T X_c</c>.
    /// Mathematically identical to <see cref="FitRidgePrimal"/> via the Woodbury matrix identity,
    /// reducing Cholesky cost from O(d^3) to O(N^3) when <c>sampleCount &lt; sourceDim</c>.
    /// </summary>
    public static PlatoKeyProjector FitRidgeDual(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim,
        float lambda = 1e-2f,
        bool center = true)
    {
        ValidateCalibrationInputs(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim);
        ValidateLambda(lambda);

        CenterMatrices(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim, center,
            out double[] xc, out double[] yc, out double[] muX, out double[] muY);

        double[] gram = BuildGramMatrix(xc, sampleCount, sourceDim);
        double[] factor = new double[gram.Length];
        Array.Copy(gram, factor, gram.Length);
        for (int i = 0; i < sampleCount; i++)
        {
            factor[i * sampleCount + i] += lambda;
        }

        CholeskyInPlace(factor, sampleCount);

        // Solve (K + lambda * I) * A = Y_c -> alphaT stored [targetDim, sampleCount]
        double[] alphaT = SolveCholeskyMultiRhsTransposed(factor, yc, sampleCount, targetDim);

        // Recover primal weights W = A^T * X_c -> [targetDim, sourceDim]
        float[] weightRowMajor = ComputeWeightsFromDualAlpha(alphaT, xc, sampleCount, sourceDim, targetDim);
        return BuildProjector(sourceDim, targetDim, weightRowMajor, center, muX, muY, scale: 1.0f);
    }

    /// <summary>
    /// Automatically selects the optimal Ridge regularization <c>lambda*</c> using exact closed-form
    /// Leave-One-Out Cross-Validation (LOOCV) over <paramref name="candidateLambdas"/>:
    /// <c>e_i^LOO = (G_lambda Y_c)_i / (G_lambda)_{ii}</c>, where <c>G_lambda = (X_c X_c^T + lambda I_N)^{-1}</c>.
    /// </summary>
    public static RidgeAutoTuneResult FitRidgeAutoLambda(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim,
        ReadOnlySpan<float> candidateLambdas = default,
        bool center = true)
    {
        ValidateCalibrationInputs(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim);
        if (sampleCount < 2)
            throw new ArgumentOutOfRangeException(nameof(sampleCount), "LOOCV requires at least 2 samples.");

        ReadOnlySpan<float> grid = candidateLambdas.IsEmpty ? DefaultLambdaGrid : candidateLambdas;
        for (int g = 0; g < grid.Length; g++) ValidateLambda(grid[g]);

        CenterMatrices(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim, center,
            out double[] xc, out double[] yc, out double[] muX, out double[] muY);

        // Build Gram matrix K = X_c X_c^T once and reuse across every lambda candidate.
        // When center == true, K has a zero eigenvalue along 1/sqrt(N) (unpenalized intercept).
        // Shifting that orthogonal nullspace mode by +1/N * (1 1^T) leaves A = (K + lam I)^{-1} Y_c
        // identically unchanged (since 1^T Y_c = 0) while eliminating catastrophic 1/(N*lam) cancellation
        // when computing the exact centered hat-matrix diagonal:
        //   1 - h_ii = lam * (G_reg^{-1}_{ii} - 1 / (N * (lam + 1))).
        double[] gram = BuildGramMatrix(xc, sampleCount, sourceDim);
        if (center)
        {
            double invN = 1.0 / sampleCount;
            for (int idx = 0; idx < gram.Length; idx++)
                gram[idx] += invN;
        }

        double[] factor = new double[gram.Length];
        double[] invDiag = new double[sampleCount];

        float bestLambda = grid[0];
        double bestLoocv = double.PositiveInfinity;
        double[]? bestAlphaT = null;

        for (int g = 0; g < grid.Length; g++)
        {
            float lam = grid[g];
            Array.Copy(gram, factor, gram.Length);
            for (int i = 0; i < sampleCount; i++)
                factor[i * sampleCount + i] += lam;

            CholeskyInPlace(factor, sampleCount);

            // Solve (K_reg + lam I) * A = Y_c -> alphaT [targetDim, sampleCount]
            double[] alphaT = SolveCholeskyMultiRhsTransposed(factor, yc, sampleCount, targetDim);

            // Compute exact diagonal of (K_reg + lam I)^{-1}: diag_i = ||L^{-1} e_i||_2^2
            ComputeInverseCholeskyDiagonal(factor, sampleCount, invDiag);

            // Subtract the orthogonal intercept-mode eigenvalue contribution 1 / (N * (lam + 1)) when centered
            double interceptShift = center ? (1.0 / (sampleCount * (lam + 1.0))) : 0.0;

            // Exact LOOCV MSE = (1 / (N * targetDim)) * sum_i (||alpha[i, :]||_2^2 / d_eff[i]^2)
            double sumSqErr = 0.0;
            for (int i = 0; i < sampleCount; i++)
            {
                double rowNormSq = 0.0;
                for (int o = 0; o < targetDim; o++)
                {
                    double aVal = alphaT[o * sampleCount + i];
                    rowNormSq += aVal * aVal;
                }
                double dEff = Math.Max(invDiag[i] - interceptShift, 1e-18);
                sumSqErr += rowNormSq / (dEff * dEff);
            }

            double loocvMse = sumSqErr / ((double)sampleCount * targetDim);
            if (loocvMse < bestLoocv)
            {
                bestLoocv = loocvMse;
                bestLambda = lam;
                bestAlphaT = alphaT;
            }
        }

        float[] weightRowMajor = ComputeWeightsFromDualAlpha(bestAlphaT!, xc, sampleCount, sourceDim, targetDim);
        var projector = BuildProjector(sourceDim, targetDim, weightRowMajor, center, muX, muY, scale: 1.0f);
        return new RidgeAutoTuneResult(projector, bestLambda, bestLoocv);
    }

    /// <summary>
    /// Fits an Orthogonal (or Scaled Orthogonal) Procrustes projector minimizing
    /// <c>||s * X_c Q^T - Y_c||_F^2</c> subject to <c>Q Q^T = I</c> (when <c>targetDim &lt;= sourceDim</c>)
    /// or <c>Q^T Q = I</c> (when <c>targetDim &gt; sourceDim</c>), solved via pure-C# double-precision
    /// Newton-Schulz polar decomposition on the cross-covariance matrix <c>M = Y_c^T X_c</c>.
    /// Preserves cosine geometry and prevents out-of-distribution norm collapse.
    /// </summary>
    public static PlatoKeyProjector FitProcrustes(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim,
        bool center = true,
        bool isotropicScale = false,
        int maxIterations = 50,
        double tolerance = 1e-10)
    {
        ValidateCalibrationInputs(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim);
        if (maxIterations < 1) throw new ArgumentOutOfRangeException(nameof(maxIterations));
        if (tolerance <= 0.0 || !double.IsFinite(tolerance)) throw new ArgumentOutOfRangeException(nameof(tolerance));

        CenterMatrices(sourceMatrix, targetMatrix, sampleCount, sourceDim, targetDim, center,
            out double[] xc, out double[] yc, out double[] muX, out double[] muY);

        // Compute cross-covariance M = Y_c^T X_c with shape [targetDim, sourceDim] (row-major matching WeightRowMajor)
        double[] xt = Transpose(xc, sampleCount, sourceDim);
        double[] yt = Transpose(yc, sampleCount, targetDim);

        double[] q = new double[checked(targetDim * sourceDim)];
        Parallel.For(0, targetDim, o =>
        {
            int yOff = o * sampleCount;
            int qRow = o * sourceDim;
            for (int i = 0; i < sourceDim; i++)
            {
                q[qRow + i] = DotDouble(yt, yOff, xt, i * sampleCount, sampleCount);
            }
        });

        double frobSq = 0.0;
        for (int k = 0; k < q.Length; k++) frobSq += q[k] * q[k];
        if (frobSq <= 1e-24)
        {
            return BuildProjector(sourceDim, targetDim, new float[checked(targetDim * sourceDim)], center, muX, muY, scale: 1.0f);
        }

        // Estimate spectral norm via power iteration so sigma_max(Q_0) ~ 0.98 (strictly inside (0, sqrt(3)) basin)
        double spectralEst = EstimateSpectralNorm(q, targetDim, sourceDim, iterations: 10);
        double initScale = spectralEst > 1e-12 ? (1.0 / (1.02 * spectralEst)) : (1.0 / Math.Sqrt(frobSq));
        for (int k = 0; k < q.Length; k++) q[k] *= initScale;

        // Polar decomposition via Newton-Schulz:
        // If rows <= cols: Q_{k+1} = 0.5 * (3I - Q Q^T) * Q  -> converges to Q Q^T = I_rows
        // If rows >  cols: Q_{k+1} = 0.5 * Q * (3I - Q^T Q)  -> converges to Q^T Q = I_cols
        double[] nextQ = new double[q.Length];
        if (targetDim <= sourceDim)
        {
            int m = targetDim;
            int n = sourceDim;
            double[] gram = new double[m * m];
            for (int iter = 0; iter < maxIterations; iter++)
            {
                // G = Q * Q^T [m, m]
                Parallel.For(0, m, r =>
                {
                    int rOff = r * n;
                    for (int c = r; c < m; c++)
                    {
                        double d = DotDouble(q, rOff, q, c * n, n);
                        gram[r * m + c] = d;
                        gram[c * m + r] = d;
                    }
                });

                double errSq = 0.0;
                for (int r = 0; r < m; r++)
                {
                    for (int c = 0; c < m; c++)
                    {
                        double target = r == c ? 1.0 : 0.0;
                        double diff = gram[r * m + c] - target;
                        errSq += diff * diff;
                        gram[r * m + c] = (r == c ? 3.0 : 0.0) - gram[r * m + c];
                    }
                }

                if (Math.Sqrt(errSq) <= tolerance)
                    break;

                // nextQ = 0.5 * (3I - G) * Q
                double[] qT = Transpose(q, m, n);
                Parallel.For(0, m, r =>
                {
                    int gOff = r * m;
                    int dstRow = r * n;
                    for (int c = 0; c < n; c++)
                    {
                        nextQ[dstRow + c] = 0.5 * DotDouble(gram, gOff, qT, c * m, m);
                    }
                });

                (q, nextQ) = (nextQ, q);
            }
        }
        else
        {
            int m = targetDim;
            int n = sourceDim;
            double[] gram = new double[n * n];
            for (int iter = 0; iter < maxIterations; iter++)
            {
                double[] qT = Transpose(q, m, n);
                // G = Q^T * Q [n, n]
                Parallel.For(0, n, r =>
                {
                    int rOff = r * m;
                    for (int c = r; c < n; c++)
                    {
                        double d = DotDouble(qT, rOff, qT, c * m, m);
                        gram[r * n + c] = d;
                        gram[c * n + r] = d;
                    }
                });

                double errSq = 0.0;
                for (int r = 0; r < n; r++)
                {
                    for (int c = 0; c < n; c++)
                    {
                        double target = r == c ? 1.0 : 0.0;
                        double diff = gram[r * n + c] - target;
                        errSq += diff * diff;
                        gram[r * n + c] = (r == c ? 3.0 : 0.0) - gram[r * n + c];
                    }
                }

                if (Math.Sqrt(errSq) <= tolerance)
                    break;

                // nextQ = 0.5 * Q * (3I - G)  (since 3I - G is symmetric, column c == row c)
                Parallel.For(0, m, r =>
                {
                    int qOff = r * n;
                    int dstRow = r * n;
                    for (int c = 0; c < n; c++)
                    {
                        nextQ[dstRow + c] = 0.5 * DotDouble(q, qOff, gram, c * n, n);
                    }
                });

                (q, nextQ) = (nextQ, q);
            }
        }

        float scale = 1.0f;
        if (isotropicScale)
        {
            // Optimal s = <X_c Q^T, Y_c>_F / ||X_c Q^T||_F^2 (exact for both square & rectangular Q)
            double num = 0.0;
            double den = 0.0;
            object accLock = new();
            Parallel.For(0, sampleCount,
                () => (Num: 0.0, Den: 0.0),
                (nIdx, _, local) =>
                {
                    int xOff = nIdx * sourceDim;
                    int yOff = nIdx * targetDim;
                    for (int o = 0; o < targetDim; o++)
                    {
                        double pred = DotDouble(xc, xOff, q, o * sourceDim, sourceDim);
                        local.Num += pred * yc[yOff + o];
                        local.Den += pred * pred;
                    }
                    return local;
                },
                local =>
                {
                    lock (accLock)
                    {
                        num += local.Num;
                        den += local.Den;
                    }
                });

            if (den > 1e-18)
            {
                scale = (float)(num / den);
            }
        }

        float[] weightRowMajor = new float[q.Length];
        for (int k = 0; k < q.Length; k++)
            weightRowMajor[k] = (float)q[k];

        return BuildProjector(sourceDim, targetDim, weightRowMajor, center, muX, muY, scale);
    }

    private static void ValidateCalibrationInputs(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim)
    {
        if (sampleCount <= 0) throw new ArgumentOutOfRangeException(nameof(sampleCount));
        if (sourceDim <= 0) throw new ArgumentOutOfRangeException(nameof(sourceDim));
        if (targetDim <= 0) throw new ArgumentOutOfRangeException(nameof(targetDim));

        int expectedSrc = checked(sampleCount * sourceDim);
        int expectedDst = checked(sampleCount * targetDim);
        if (sourceMatrix.Length < expectedSrc)
            throw new ArgumentException($"sourceMatrix length ({sourceMatrix.Length}) < sampleCount * sourceDim ({expectedSrc}).", nameof(sourceMatrix));
        if (targetMatrix.Length < expectedDst)
            throw new ArgumentException($"targetMatrix length ({targetMatrix.Length}) < sampleCount * targetDim ({expectedDst}).", nameof(targetMatrix));
    }

    private static void ValidateLambda(float lambda)
    {
        if (lambda <= 0f || !float.IsFinite(lambda))
            throw new ArgumentOutOfRangeException(nameof(lambda), "Ridge regularization lambda must be finite and positive.");
    }

    private static void CenterMatrices(
        ReadOnlySpan<float> sourceMatrix,
        ReadOnlySpan<float> targetMatrix,
        int sampleCount,
        int sourceDim,
        int targetDim,
        bool center,
        out double[] xc,
        out double[] yc,
        out double[] muX,
        out double[] muY)
    {
        muX = new double[sourceDim];
        muY = new double[targetDim];
        xc = new double[checked(sampleCount * sourceDim)];
        yc = new double[checked(sampleCount * targetDim)];

        if (center)
        {
            for (int n = 0; n < sampleCount; n++)
            {
                int xOff = n * sourceDim;
                for (int i = 0; i < sourceDim; i++) muX[i] += sourceMatrix[xOff + i];
                int yOff = n * targetDim;
                for (int o = 0; o < targetDim; o++) muY[o] += targetMatrix[yOff + o];
            }
            double invN = 1.0 / sampleCount;
            for (int i = 0; i < sourceDim; i++) muX[i] *= invN;
            for (int o = 0; o < targetDim; o++) muY[o] *= invN;
        }

        for (int n = 0; n < sampleCount; n++)
        {
            int xOff = n * sourceDim;
            for (int i = 0; i < sourceDim; i++) xc[xOff + i] = sourceMatrix[xOff + i] - muX[i];
            int yOff = n * targetDim;
            for (int o = 0; o < targetDim; o++) yc[yOff + o] = targetMatrix[yOff + o] - muY[o];
        }
    }

    private static double[] BuildGramMatrix(double[] xc, int sampleCount, int sourceDim)
    {
        double[] gram = new double[checked(sampleCount * sampleCount)];
        Parallel.For(0, sampleCount, i =>
        {
            int iOff = i * sourceDim;
            for (int j = i; j < sampleCount; j++)
            {
                double dot = DotDouble(xc, iOff, xc, j * sourceDim, sourceDim);
                gram[i * sampleCount + j] = dot;
                gram[j * sampleCount + i] = dot;
            }
        });
        return gram;
    }

    private static double[] Transpose(double[] mat, int rows, int cols)
    {
        double[] t = new double[mat.Length];
        for (int r = 0; r < rows; r++)
        {
            int rOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                t[c * rows + r] = mat[rOff + c];
            }
        }
        return t;
    }

    /// <summary>
    /// In-place Cholesky factorization <c>A = L * L^T</c> (lower triangular L stored in lower triangle of <paramref name="a"/>).
    /// </summary>
    private static void CholeskyInPlace(double[] a, int dim)
    {
        for (int i = 0; i < dim; i++)
        {
            int iRow = i * dim;
            for (int j = 0; j <= i; j++)
            {
                int jRow = j * dim;
                double sum = a[iRow + j] - DotDouble(a, iRow, a, jRow, j);
                if (i == j)
                {
                    if (sum <= 0.0 || !double.IsFinite(sum))
                        throw new InvalidOperationException("Normal equations matrix is not positive definite; increase lambda.");
                    a[iRow + j] = Math.Sqrt(sum);
                }
                else
                {
                    a[iRow + j] = sum / a[jRow + j];
                }
            }
        }
    }

    /// <summary>
    /// Solves <c>(L L^T) A = Y</c> where <paramref name="y"/> is <c>[n, rhsCount]</c>,
    /// returning <c>A^T</c> in row-major <c>[rhsCount, n]</c>.
    /// </summary>
    private static double[] SolveCholeskyMultiRhsTransposed(double[] cholL, double[] y, int n, int rhsCount)
    {
        double[] solT = new double[checked(rhsCount * n)];
        Parallel.For(0, rhsCount, o =>
        {
            int dstOff = o * n;
            // Forward substitution: L * z = y[:, o]
            for (int i = 0; i < n; i++)
            {
                int iRow = i * n;
                double sum = y[i * rhsCount + o] - DotDouble(cholL, iRow, solT, dstOff, i);
                solT[dstOff + i] = sum / cholL[iRow + i];
            }

            // Backward substitution: L^T * a = z
            for (int i = n - 1; i >= 0; i--)
            {
                double sum = solT[dstOff + i];
                for (int k = i + 1; k < n; k++)
                {
                    sum -= cholL[k * n + i] * solT[dstOff + k];
                }
                solT[dstOff + i] = sum / cholL[i * n + i];
            }
        });
        return solT;
    }

    /// <summary>
    /// Computes exact diagonal entries of <c>(L L^T)^{-1}</c> via <c>(G^{-1})_{ii} = ||L^{-1} e_i||_2^2</c>.
    /// </summary>
    private static void ComputeInverseCholeskyDiagonal(double[] cholL, int n, double[] invDiagOut)
    {
        Parallel.For(0, n, i =>
        {
            double[] col = new double[n];
            col[i] = 1.0 / cholL[i * n + i];
            double normSq = col[i] * col[i];
            for (int r = i + 1; r < n; r++)
            {
                int rRow = r * n;
                double sum = -DotDouble(cholL, rRow + i, col, i, r - i);
                double val = sum / cholL[rRow + r];
                col[r] = val;
                normSq += val * val;
            }
            invDiagOut[i] = normSq;
        });
    }

    private static float[] ComputeWeightsFromDualAlpha(double[] alphaT, double[] xc, int sampleCount, int sourceDim, int targetDim)
    {
        double[] xt = Transpose(xc, sampleCount, sourceDim);
        float[] weightRowMajor = new float[checked(targetDim * sourceDim)];
        Parallel.For(0, targetDim, o =>
        {
            int aOff = o * sampleCount;
            int wRow = o * sourceDim;
            for (int i = 0; i < sourceDim; i++)
            {
                weightRowMajor[wRow + i] = (float)DotDouble(alphaT, aOff, xt, i * sampleCount, sampleCount);
            }
        });
        return weightRowMajor;
    }

    private static double EstimateSpectralNorm(double[] mat, int rows, int cols, int iterations)
    {
        double[] v = new double[cols];
        for (int c = 0; c < cols; c++) v[c] = Math.Sin((c + 1) * 0.731) + 0.5;
        NormalizeVector(v);

        double[] u = new double[rows];
        double sigma = 0.0;

        for (int it = 0; it < iterations; it++)
        {
            // u = M * v
            for (int r = 0; r < rows; r++)
            {
                u[r] = DotDouble(mat, r * cols, v, 0, cols);
            }
            sigma = NormalizeVector(u);
            if (sigma <= 1e-18) return 0.0;

            // v = M^T * u
            Array.Clear(v);
            for (int r = 0; r < rows; r++)
            {
                double ur = u[r];
                int rOff = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    v[c] += mat[rOff + c] * ur;
                }
            }
            sigma = NormalizeVector(v);
            if (sigma <= 1e-18) return 0.0;
        }

        return sigma;
    }

    private static double NormalizeVector(double[] vec)
    {
        double normSq = DotDouble(vec, 0, vec, 0, vec.Length);
        double norm = Math.Sqrt(normSq);
        if (norm > 1e-18)
        {
            double inv = 1.0 / norm;
            for (int i = 0; i < vec.Length; i++) vec[i] *= inv;
        }
        return norm;
    }

    private static PlatoKeyProjector BuildProjector(
        int sourceDim,
        int targetDim,
        float[] weightRowMajor,
        bool center,
        double[] muX,
        double[] muY,
        float scale)
    {
        if (!center)
        {
            return new PlatoKeyProjector(sourceDim, targetDim, weightRowMajor, bias: default, scale: scale);
        }

        float[] inMean = new float[sourceDim];
        float[] outMean = new float[targetDim];
        for (int i = 0; i < sourceDim; i++) inMean[i] = (float)muX[i];
        for (int o = 0; o < targetDim; o++) outMean[o] = (float)muY[o];

        return new PlatoKeyProjector(
            sourceDim,
            targetDim,
            weightRowMajor,
            bias: default,
            scale: scale,
            inputMean: inMean,
            outputMean: outMean);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static double DotDouble(double[] a, int aOffset, double[] b, int bOffset, int length)
    {
        if (length <= 0) return 0.0;

        ref double pa = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(a), aOffset);
        ref double pb = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(b), bOffset);

        double sum = 0.0;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && length >= 8)
        {
            var acc = Vector512<double>.Zero;
            for (; i <= length - 8; i += 8)
            {
                acc = Vector512.FusedMultiplyAdd(
                    Vector512.LoadUnsafe(ref pa, (nuint)i),
                    Vector512.LoadUnsafe(ref pb, (nuint)i),
                    acc);
            }
            sum += Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 4)
        {
            var acc = Vector256<double>.Zero;
            for (; i <= length - 4; i += 4)
            {
                acc = Vector256.FusedMultiplyAdd(
                    Vector256.LoadUnsafe(ref pa, (nuint)i),
                    Vector256.LoadUnsafe(ref pb, (nuint)i),
                    acc);
            }
            sum += Vector256.Sum(acc);
        }
        for (; i < length; i++)
        {
            sum += Unsafe.Add(ref pa, i) * Unsafe.Add(ref pb, i);
        }
        return sum;
    }
}
