namespace Glacier.Media.Image;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Summary report quantifying cross-encoder representational alignment quality.
/// </summary>
public readonly record struct PlatoKeyAlignmentReport(
    double DebiasedLinearCka,
    double MeanCosineSimilarity,
    double MeanSquaredError,
    double RecallAt1,
    double RecallAt5);

/// <summary>
/// Pure C# representation alignment diagnostics for Plato's Key &amp; Platonic Representation Hypothesis evaluation:
/// - Unbiased / Debiased Linear CKA (Song et al. / Murphy et al. unbiased HSIC_1 estimator; exact rotation &amp; scale invariance)
/// - Mean Cosine Similarity, Mean Squared Error, and Cross-Modal Retrieval Recall@K.
/// </summary>
public static class PlatoKeyAlignmentMetrics
{
    /// <summary>
    /// Computes Debiased Linear Centered Kernel Alignment (CKA) between two representation matrices
    /// <paramref name="x"/> (<c>[sampleCount, dimX]</c>) and <paramref name="y"/> (<c>[sampleCount, dimY]</c>)
    /// using the unbiased HSIC_1 estimator (requires <c>sampleCount &gt;= 4</c>).
    /// Strictly invariant to orthogonal rotations and positive isotropic scaling, with zero finite-sample upward bias on independent noise.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double ComputeDebiasedLinearCka(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> y,
        int sampleCount,
        int dimX,
        int dimY)
    {
        if (sampleCount < 4)
            throw new ArgumentOutOfRangeException(nameof(sampleCount), "Debiased HSIC_1 CKA requires at least 4 samples.");
        if (dimX <= 0) throw new ArgumentOutOfRangeException(nameof(dimX));
        if (dimY <= 0) throw new ArgumentOutOfRangeException(nameof(dimY));
        if (x.Length < checked(sampleCount * dimX))
            throw new ArgumentException("x length < sampleCount * dimX.", nameof(x));
        if (y.Length < checked(sampleCount * dimY))
            throw new ArgumentException("y length < sampleCount * dimY.", nameof(y));

        // Center representations first for numerical conditioning (HSIC_1 is translation-invariant)
        double[] xc = CenterToDouble(x, sampleCount, dimX);
        double[] yc = CenterToDouble(y, sampleCount, dimY);

        // Build zero-diagonal Gram matrices K_tilde and L_tilde [n, n]
        int n = sampleCount;
        double[] kTilde = new double[checked(n * n)];
        double[] lTilde = new double[checked(n * n)];

        for (int i = 0; i < n; i++)
        {
            int ixOff = i * dimX;
            int iyOff = i * dimY;
            for (int j = i + 1; j < n; j++)
            {
                double kv = PlatoKeyCalibrator.DotDouble(xc, ixOff, xc, j * dimX, dimX);
                double lv = PlatoKeyCalibrator.DotDouble(yc, iyOff, yc, j * dimY, dimY);
                kTilde[i * n + j] = kv;
                kTilde[j * n + i] = kv;
                lTilde[i * n + j] = lv;
                lTilde[j * n + i] = lv;
            }
        }

        double hsicXY = ComputeUnbiasedHsic1(kTilde, lTilde, n);
        double hsicXX = ComputeUnbiasedHsic1(kTilde, kTilde, n);
        double hsicYY = ComputeUnbiasedHsic1(lTilde, lTilde, n);

        double denom = Math.Sqrt(Math.Max(hsicXX, 0.0) * Math.Max(hsicYY, 0.0));
        if (denom <= 1e-24)
            return 0.0;

        return Math.Clamp(hsicXY / denom, -1.0, 1.0);
    }

    /// <summary>
    /// Computes mean row-wise cosine similarity between <paramref name="predicted"/> and <paramref name="target"/> (<c>[sampleCount, dim]</c>).
    /// </summary>
    public static double ComputeMeanCosineSimilarity(
        ReadOnlySpan<float> predicted,
        ReadOnlySpan<float> target,
        int sampleCount,
        int dim)
    {
        ValidateMatchedPair(predicted, target, sampleCount, dim);

        double sumCos = 0.0;
        for (int i = 0; i < sampleCount; i++)
        {
            ReadOnlySpan<float> pRow = predicted.Slice(i * dim, dim);
            ReadOnlySpan<float> tRow = target.Slice(i * dim, dim);
            ComputePairDotAndNorms(pRow, tRow, out double dot, out double normSqP, out double normSqT);
            double denom = Math.Sqrt(normSqP * normSqT);
            if (denom > 1e-18)
            {
                sumCos += dot / denom;
            }
        }

        return sumCos / sampleCount;
    }

    /// <summary>
    /// Computes element-wise Mean Squared Error between <paramref name="predicted"/> and <paramref name="target"/>.
    /// </summary>
    public static double ComputeMeanSquaredError(ReadOnlySpan<float> predicted, ReadOnlySpan<float> target)
    {
        if (predicted.Length != target.Length)
            throw new ArgumentException($"predicted length ({predicted.Length}) must equal target length ({target.Length}).");
        if (predicted.IsEmpty)
            return 0.0;

        double sumSq = 0.0;
        for (int i = 0; i < predicted.Length; i++)
        {
            double diff = (double)predicted[i] - target[i];
            sumSq += diff * diff;
        }
        return sumSq / predicted.Length;
    }

    /// <summary>
    /// Computes cross-modal top-K retrieval Recall@K: fraction of queries <c>i</c> whose paired gallery item <c>i</c>
    /// ranks among the top <paramref name="k"/> highest cosine-similarity items in <paramref name="gallery"/>.
    /// </summary>
    public static double ComputeRetrievalRecallAtK(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> gallery,
        int sampleCount,
        int dim,
        int k = 1)
    {
        ValidateMatchedPair(queries, gallery, sampleCount, dim);
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), "k must be >= 1.");

        int effK = Math.Min(k, sampleCount);
        double[] qNorms = new double[sampleCount];
        double[] gNorms = new double[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            qNorms[i] = Math.Sqrt(ComputeNormSq(queries.Slice(i * dim, dim)));
            gNorms[i] = Math.Sqrt(ComputeNormSq(gallery.Slice(i * dim, dim)));
        }

        int hits = 0;
        for (int i = 0; i < sampleCount; i++)
        {
            ReadOnlySpan<float> qRow = queries.Slice(i * dim, dim);
            double qn = qNorms[i];
            double selfSim = (qn > 1e-18 && gNorms[i] > 1e-18)
                ? ComputeDot(qRow, gallery.Slice(i * dim, dim)) / (qn * gNorms[i])
                : double.NegativeInfinity;

            int strictlyBetter = 0;
            for (int j = 0; j < sampleCount; j++)
            {
                if (j == i) continue;
                double sim = (qn > 1e-18 && gNorms[j] > 1e-18)
                    ? ComputeDot(qRow, gallery.Slice(j * dim, dim)) / (qn * gNorms[j])
                    : double.NegativeInfinity;

                if (sim > selfSim)
                {
                    strictlyBetter++;
                    if (strictlyBetter >= effK)
                        break;
                }
            }

            if (strictlyBetter < effK)
                hits++;
        }

        return (double)hits / sampleCount;
    }

    /// <summary>
    /// Projects <paramref name="source"/> through <paramref name="projector"/> and evaluates Debiased CKA,
    /// Mean Cosine Similarity, MSE, Recall@1, and Recall@5 against <paramref name="target"/>.
    /// </summary>
    public static PlatoKeyAlignmentReport Evaluate(
        PlatoKeyProjector projector,
        ReadOnlySpan<float> source,
        ReadOnlySpan<float> target,
        int sampleCount)
    {
        ArgumentNullException.ThrowIfNull(projector);
        if (sampleCount <= 0) throw new ArgumentOutOfRangeException(nameof(sampleCount));

        int dstDim = projector.TargetDim;
        float[] predicted = new float[checked(sampleCount * dstDim)];
        projector.Project(source, predicted, sampleCount);

        ReadOnlySpan<float> targetSlice = target.Slice(0, predicted.Length);
        double cka = sampleCount >= 4 ? ComputeDebiasedLinearCka(predicted, targetSlice, sampleCount, dstDim, dstDim) : 0.0;
        double cos = ComputeMeanCosineSimilarity(predicted, targetSlice, sampleCount, dstDim);
        double mse = ComputeMeanSquaredError(predicted, targetSlice);
        double r1 = ComputeRetrievalRecallAtK(predicted, targetSlice, sampleCount, dstDim, k: 1);
        double r5 = ComputeRetrievalRecallAtK(predicted, targetSlice, sampleCount, dstDim, k: 5);

        return new PlatoKeyAlignmentReport(cka, cos, mse, r1, r5);
    }

    /// <summary>
    /// Song et al. (2012) unbiased HSIC_1 estimator on zero-diagonal symmetric Gram matrices <c>K_tilde</c>, <c>L_tilde</c>.
    /// </summary>
    private static double ComputeUnbiasedHsic1(double[] kTilde, double[] lTilde, int n)
    {
        double traceKL = 0.0;
        double sumK = 0.0;
        double sumL = 0.0;
        double dotRowSums = 0.0;

        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            double rowSumK = 0.0;
            double rowSumL = 0.0;
            for (int j = 0; j < n; j++)
            {
                double kv = kTilde[rowOff + j];
                double lv = lTilde[rowOff + j];
                traceKL += kv * lv;
                rowSumK += kv;
                rowSumL += lv;
            }
            sumK += rowSumK;
            sumL += rowSumL;
            dotRowSums += rowSumK * rowSumL;
        }

        double term2 = (sumK * sumL) / ((double)(n - 1) * (n - 2));
        double term3 = (2.0 / (n - 2)) * dotRowSums;
        return (traceKL + term2 - term3) / ((double)n * (n - 3));
    }

    private static double[] CenterToDouble(ReadOnlySpan<float> mat, int sampleCount, int dim)
    {
        double[] mean = new double[dim];
        for (int n = 0; n < sampleCount; n++)
        {
            int off = n * dim;
            for (int d = 0; d < dim; d++) mean[d] += mat[off + d];
        }
        double invN = 1.0 / sampleCount;
        for (int d = 0; d < dim; d++) mean[d] *= invN;

        double[] centered = new double[checked(sampleCount * dim)];
        for (int n = 0; n < sampleCount; n++)
        {
            int off = n * dim;
            for (int d = 0; d < dim; d++) centered[off + d] = mat[off + d] - mean[d];
        }
        return centered;
    }

    private static void ValidateMatchedPair(ReadOnlySpan<float> a, ReadOnlySpan<float> b, int sampleCount, int dim)
    {
        if (sampleCount <= 0) throw new ArgumentOutOfRangeException(nameof(sampleCount));
        if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
        int expected = checked(sampleCount * dim);
        if (a.Length < expected) throw new ArgumentException($"First span length ({a.Length}) < {expected}.");
        if (b.Length < expected) throw new ArgumentException($"Second span length ({b.Length}) < {expected}.");
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputePairDotAndNorms(ReadOnlySpan<float> a, ReadOnlySpan<float> b, out double dot, out double normSqA, out double normSqB)
    {
        int len = a.Length;
        ref float pa = ref MemoryMarshal.GetReference(a);
        ref float pb = ref MemoryMarshal.GetReference(b);

        double accDot = 0.0, accA = 0.0, accB = 0.0;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vdLo = Vector512<double>.Zero; var vdHi = Vector512<double>.Zero;
            var vaLo = Vector512<double>.Zero; var vaHi = Vector512<double>.Zero;
            var vbLo = Vector512<double>.Zero; var vbHi = Vector512<double>.Zero;
            for (; i <= len - 16; i += 16)
            {
                var (aLo, aHi) = Vector512.Widen(Vector512.LoadUnsafe(ref pa, (nuint)i));
                var (bLo, bHi) = Vector512.Widen(Vector512.LoadUnsafe(ref pb, (nuint)i));
                vdLo = Vector512.FusedMultiplyAdd(aLo, bLo, vdLo);
                vdHi = Vector512.FusedMultiplyAdd(aHi, bHi, vdHi);
                vaLo = Vector512.FusedMultiplyAdd(aLo, aLo, vaLo);
                vaHi = Vector512.FusedMultiplyAdd(aHi, aHi, vaHi);
                vbLo = Vector512.FusedMultiplyAdd(bLo, bLo, vbLo);
                vbHi = Vector512.FusedMultiplyAdd(bHi, bHi, vbHi);
            }
            accDot += Vector512.Sum(vdLo + vdHi);
            accA += Vector512.Sum(vaLo + vaHi);
            accB += Vector512.Sum(vbLo + vbHi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var vdLo = Vector256<double>.Zero; var vdHi = Vector256<double>.Zero;
            var vaLo = Vector256<double>.Zero; var vaHi = Vector256<double>.Zero;
            var vbLo = Vector256<double>.Zero; var vbHi = Vector256<double>.Zero;
            for (; i <= len - 8; i += 8)
            {
                var (aLo, aHi) = Vector256.Widen(Vector256.LoadUnsafe(ref pa, (nuint)i));
                var (bLo, bHi) = Vector256.Widen(Vector256.LoadUnsafe(ref pb, (nuint)i));
                vdLo = Vector256.FusedMultiplyAdd(aLo, bLo, vdLo);
                vdHi = Vector256.FusedMultiplyAdd(aHi, bHi, vdHi);
                vaLo = Vector256.FusedMultiplyAdd(aLo, aLo, vaLo);
                vaHi = Vector256.FusedMultiplyAdd(aHi, aHi, vaHi);
                vbLo = Vector256.FusedMultiplyAdd(bLo, bLo, vbLo);
                vbHi = Vector256.FusedMultiplyAdd(bHi, bHi, vbHi);
            }
            accDot += Vector256.Sum(vdLo + vdHi);
            accA += Vector256.Sum(vaLo + vaHi);
            accB += Vector256.Sum(vbLo + vbHi);
        }
        for (; i < len; i++)
        {
            double fa = Unsafe.Add(ref pa, i);
            double fb = Unsafe.Add(ref pb, i);
            accDot += fa * fb;
            accA += fa * fa;
            accB += fb * fb;
        }

        dot = accDot;
        normSqA = accA;
        normSqB = accB;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static double ComputeDot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length;
        ref float pa = ref MemoryMarshal.GetReference(a);
        ref float pb = ref MemoryMarshal.GetReference(b);
        double acc = 0.0;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var lo = Vector512<double>.Zero;
            var hi = Vector512<double>.Zero;
            for (; i <= len - 16; i += 16)
            {
                var (aLo, aHi) = Vector512.Widen(Vector512.LoadUnsafe(ref pa, (nuint)i));
                var (bLo, bHi) = Vector512.Widen(Vector512.LoadUnsafe(ref pb, (nuint)i));
                lo = Vector512.FusedMultiplyAdd(aLo, bLo, lo);
                hi = Vector512.FusedMultiplyAdd(aHi, bHi, hi);
            }
            acc += Vector512.Sum(lo + hi);
        }
        if (Vector256.IsHardwareAccelerated && i <= len - 8)
        {
            var lo = Vector256<double>.Zero;
            var hi = Vector256<double>.Zero;
            for (; i <= len - 8; i += 8)
            {
                var (aLo, aHi) = Vector256.Widen(Vector256.LoadUnsafe(ref pa, (nuint)i));
                var (bLo, bHi) = Vector256.Widen(Vector256.LoadUnsafe(ref pb, (nuint)i));
                lo = Vector256.FusedMultiplyAdd(aLo, bLo, lo);
                hi = Vector256.FusedMultiplyAdd(aHi, bHi, hi);
            }
            acc += Vector256.Sum(lo + hi);
        }
        for (; i < len; i++)
            acc += (double)Unsafe.Add(ref pa, i) * Unsafe.Add(ref pb, i);
        return acc;
    }

    private static double ComputeNormSq(ReadOnlySpan<float> a) => ComputeDot(a, a);
}
