namespace Glacier.Media.Audio.Dsp;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;

/// <summary>
/// Pure C# Native AOT AVX-512 / AVX2 / scalar vectorized audio math primitives.
/// Provides Cody-Waite minimax transcendentals (Sin/Cos/Exp/Tanh/Sigmoid/GELU/Snake/Softmax),
/// NaN-safe PCM float32 &lt;-&gt; int16 conversions, and fused residual vector operations.
/// </summary>
public static unsafe class SimdAudioMath
{
    private const float InvPi = 0.31830988618379067154f;
    private const float Pi1 = 3.140625f;
    private const float Pi2 = 0.0009670257568359375f;
    private const float Pi3 = 6.277114152908325e-7f;

    private const float SinC3 = -1.6666665673255920e-1f;
    private const float SinC5 = +8.3333291113376617e-3f;
    private const float SinC7 = -1.9839334709104151e-4f;
    private const float SinC9 = +2.7183114939898219e-6f;

    private const float Log2E = 1.4426950408889634074f;
    private const float Ln2Hi = 0.693145751953125f;
    private const float Ln2Lo = 1.428606765330187e-6f;

    private const float ExpC2 = 0.5f;
    private const float ExpC3 = 0.1666666716337204f;
    private const float ExpC4 = 0.0416666679084301f;
    private const float ExpC5 = 0.008333333767950535f;
    private const float ExpC6 = 0.0013888889225199819f;

    private const float GeluSqrt2OverPi = 0.7978845608028654f;
    private const float GeluCubic = 0.044715f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> FastSin512(Vector512<float> x)
    {
        var q = Vector512.Round(x * Vector512.Create(InvPi));
        var y = Vector512.FusedMultiplyAdd(-q, Vector512.Create(Pi1), x);
        y = Vector512.FusedMultiplyAdd(-q, Vector512.Create(Pi2), y);
        y = Vector512.FusedMultiplyAdd(-q, Vector512.Create(Pi3), y);

        var y2 = y * y;
        var poly = Vector512.Create(SinC9);
        poly = Vector512.FusedMultiplyAdd(poly, y2, Vector512.Create(SinC7));
        poly = Vector512.FusedMultiplyAdd(poly, y2, Vector512.Create(SinC5));
        poly = Vector512.FusedMultiplyAdd(poly, y2, Vector512.Create(SinC3));
        var s = Vector512.FusedMultiplyAdd(poly, y2 * y, y);

        var qInt = Vector512.ConvertToInt32(q);
        var signMask = Vector512.ShiftLeft(Vector512.BitwiseAnd(qInt, Vector512.Create(1)), 31);
        return Vector512.Xor(s, signMask.AsSingle());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> FastSin256(Vector256<float> x)
    {
        var q = Vector256.Round(x * Vector256.Create(InvPi));
        var y = Vector256.FusedMultiplyAdd(-q, Vector256.Create(Pi1), x);
        y = Vector256.FusedMultiplyAdd(-q, Vector256.Create(Pi2), y);
        y = Vector256.FusedMultiplyAdd(-q, Vector256.Create(Pi3), y);

        var y2 = y * y;
        var poly = Vector256.Create(SinC9);
        poly = Vector256.FusedMultiplyAdd(poly, y2, Vector256.Create(SinC7));
        poly = Vector256.FusedMultiplyAdd(poly, y2, Vector256.Create(SinC5));
        poly = Vector256.FusedMultiplyAdd(poly, y2, Vector256.Create(SinC3));
        var s = Vector256.FusedMultiplyAdd(poly, y2 * y, y);

        var qInt = Vector256.ConvertToInt32(q);
        var signMask = Vector256.ShiftLeft(Vector256.BitwiseAnd(qInt, Vector256.Create(1)), 31);
        return Vector256.Xor(s, signMask.AsSingle());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<float> FastSin128(Vector128<float> x)
    {
        var q = Vector128.Round(x * Vector128.Create(InvPi));
        var y = Vector128.FusedMultiplyAdd(-q, Vector128.Create(Pi1), x);
        y = Vector128.FusedMultiplyAdd(-q, Vector128.Create(Pi2), y);
        y = Vector128.FusedMultiplyAdd(-q, Vector128.Create(Pi3), y);

        var y2 = y * y;
        var poly = Vector128.Create(SinC9);
        poly = Vector128.FusedMultiplyAdd(poly, y2, Vector128.Create(SinC7));
        poly = Vector128.FusedMultiplyAdd(poly, y2, Vector128.Create(SinC5));
        poly = Vector128.FusedMultiplyAdd(poly, y2, Vector128.Create(SinC3));
        var s = Vector128.FusedMultiplyAdd(poly, y2 * y, y);

        var qInt = Vector128.ConvertToInt32(q);
        var signMask = Vector128.ShiftLeft(Vector128.BitwiseAnd(qInt, Vector128.Create(1)), 31);
        return Vector128.Xor(s, signMask.AsSingle());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> FastExp512(Vector512<float> x)
    {
        var clamped = Vector512.Min(Vector512.Max(x, Vector512.Create(-87.33654f)), Vector512.Create(88.37626f));
        var k = Vector512.Round(clamped * Vector512.Create(Log2E));
        var r = Vector512.FusedMultiplyAdd(-k, Vector512.Create(Ln2Hi), clamped);
        r = Vector512.FusedMultiplyAdd(-k, Vector512.Create(Ln2Lo), r);

        var poly = Vector512.Create(ExpC6);
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC5));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC4));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC3));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512.Create(ExpC2));
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512<float>.One);
        poly = Vector512.FusedMultiplyAdd(poly, r, Vector512<float>.One);

        var kInt = Vector512.ConvertToInt32(k);
        var pow2k = Vector512.ShiftLeft(kInt + Vector512.Create(127), 23).AsSingle();
        var res = poly * pow2k;
        return Vector512.ConditionalSelect(Vector512.LessThan(x, Vector512.Create(-87.33654f)), Vector512<float>.Zero, res);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> FastExp256(Vector256<float> x)
    {
        var clamped = Vector256.Min(Vector256.Max(x, Vector256.Create(-87.33654f)), Vector256.Create(88.37626f));
        var k = Vector256.Round(clamped * Vector256.Create(Log2E));
        var r = Vector256.FusedMultiplyAdd(-k, Vector256.Create(Ln2Hi), clamped);
        r = Vector256.FusedMultiplyAdd(-k, Vector256.Create(Ln2Lo), r);

        var poly = Vector256.Create(ExpC6);
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC5));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC4));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC3));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256.Create(ExpC2));
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256<float>.One);
        poly = Vector256.FusedMultiplyAdd(poly, r, Vector256<float>.One);

        var kInt = Vector256.ConvertToInt32(k);
        var pow2k = Vector256.ShiftLeft(kInt + Vector256.Create(127), 23).AsSingle();
        var res = poly * pow2k;
        return Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256.Create(-87.33654f)), Vector256<float>.Zero, res);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> FastTanh512(Vector512<float> x)
    {
        var clamped = Vector512.Min(Vector512.Max(x, Vector512.Create(-9.0f)), Vector512.Create(9.0f));
        var exp2x = FastExp512(clamped + clamped);
        var one = Vector512<float>.One;
        return (exp2x - one) / (exp2x + one);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> FastTanh256(Vector256<float> x)
    {
        var clamped = Vector256.Min(Vector256.Max(x, Vector256.Create(-9.0f)), Vector256.Create(9.0f));
        var exp2x = FastExp256(clamped + clamped);
        var one = Vector256<float>.One;
        return (exp2x - one) / (exp2x + one);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> FastSigmoid512(Vector512<float> x)
    {
        var one = Vector512<float>.One;
        return one / (one + FastExp512(-x));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> FastSigmoid256(Vector256<float> x)
    {
        var one = Vector256<float>.One;
        return one / (one + FastExp256(-x));
    }

    /// <summary>
    /// Computes <c>dst[i] = sin(src[i])</c> using AVX-512/AVX2 Cody-Waite polynomial reduction.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Sin(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = Math.Min(src.Length, dst.Length);
        if (n <= 0) return;

        fixed (float* pSrc = src)
        fixed (float* pDst = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                var vLimit = Vector512.Create(12000.0f);
                for (; i <= n - 16; i += 16)
                {
                    var v = Vector512.Load(pSrc + i);
                    if (Vector512.LessThanOrEqualAll(Vector512.Abs(v), vLimit))
                    {
                        FastSin512(v).Store(pDst + i);
                    }
                    else
                    {
                        for (int k = 0; k < 16; k++) pDst[i + k] = MathF.Sin(pSrc[i + k]);
                    }
                }
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                var vLimit = Vector256.Create(12000.0f);
                for (; i <= n - 8; i += 8)
                {
                    var v = Vector256.Load(pSrc + i);
                    if (Vector256.LessThanOrEqualAll(Vector256.Abs(v), vLimit))
                    {
                        FastSin256(v).Store(pDst + i);
                    }
                    else
                    {
                        for (int k = 0; k < 8; k++) pDst[i + k] = MathF.Sin(pSrc[i + k]);
                    }
                }
            }
            for (; i < n; i++) pDst[i] = MathF.Sin(pSrc[i]);
        }
    }

    /// <summary>
    /// Computes <c>dst[i] = exp(src[i])</c> using AVX-512/AVX2 range-reduced polynomial evaluation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Exp(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = Math.Min(src.Length, dst.Length);
        if (n <= 0) return;

        fixed (float* pSrc = src)
        fixed (float* pDst = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                for (; i <= n - 16; i += 16)
                    FastExp512(Vector512.Load(pSrc + i)).Store(pDst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                for (; i <= n - 8; i += 8)
                    FastExp256(Vector256.Load(pSrc + i)).Store(pDst + i);
            }
            for (; i < n; i++) pDst[i] = MathF.Exp(pSrc[i]);
        }
    }

    /// <summary>
    /// Computes <c>data[i] = tanh(data[i])</c> in place with AVX-512/AVX2 acceleration.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TanhInPlace(Span<float> data)
    {
        int n = data.Length;
        if (n <= 0) return;

        fixed (float* p = data)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                for (; i <= n - 16; i += 16)
                    FastTanh512(Vector512.Load(p + i)).Store(p + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                for (; i <= n - 8; i += 8)
                    FastTanh256(Vector256.Load(p + i)).Store(p + i);
            }
            for (; i < n; i++) p[i] = MathF.Tanh(p[i]);
        }
    }

    /// <summary>
    /// Computes GELU (tanh approximation) in place using AVX-512/AVX2 vectorized math.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GeluInPlace(Span<float> data)
    {
        int n = data.Length;
        if (n <= 0) return;

        fixed (float* p = data)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                var vHalf = Vector512.Create(0.5f);
                var vOne = Vector512<float>.One;
                var vK = Vector512.Create(GeluSqrt2OverPi);
                var vCubic = Vector512.Create(GeluCubic);
                for (; i <= n - 16; i += 16)
                {
                    var x = Vector512.Load(p + i);
                    var inner = vK * Vector512.FusedMultiplyAdd(vCubic * x * x, x, x);
                    var res = vHalf * x * (vOne + FastTanh512(inner));
                    res.Store(p + i);
                }
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                var vHalf = Vector256.Create(0.5f);
                var vOne = Vector256<float>.One;
                var vK = Vector256.Create(GeluSqrt2OverPi);
                var vCubic = Vector256.Create(GeluCubic);
                for (; i <= n - 8; i += 8)
                {
                    var x = Vector256.Load(p + i);
                    var inner = vK * Vector256.FusedMultiplyAdd(vCubic * x * x, x, x);
                    var res = vHalf * x * (vOne + FastTanh256(inner));
                    res.Store(p + i);
                }
            }
            for (; i < n; i++)
            {
                float x = p[i];
                p[i] = 0.5f * x * (1.0f + MathF.Tanh(GeluSqrt2OverPi * (x + GeluCubic * x * x * x)));
            }
        }
    }

    /// <summary>
    /// Vectorized HiFi-GAN / StyleTTS2 Snake activation: <c>x[c,t] += sin^2(alpha[c] * x[c,t]) / alpha[c]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SnakeInPlace(Span<float> x, ReadOnlySpan<float> alpha, int channels, int time)
    {
        if (channels <= 0 || time <= 0) return;
        if (alpha.Length < channels)
            throw new ArgumentException($"alpha span length ({alpha.Length}) must be at least channels ({channels}).", nameof(alpha));
        if (x.Length < checked((long)channels * time))
            throw new ArgumentException($"x span length ({x.Length}) must be at least channels * time ({(long)channels * time}).", nameof(x));

        fixed (float* pX = x)
        fixed (float* pAlpha = alpha)
        {
            float* xPtr = pX;
            float* aPtr = pAlpha;

            if (channels >= 4 && (long)channels * time >= 8_192)
            {
                Parallel.For(0, channels, c =>
                {
                    SnakeChannelPtr(xPtr + (nint)c * time, aPtr[c], time);
                });
            }
            else
            {
                for (int c = 0; c < channels; c++)
                {
                    SnakeChannelPtr(xPtr + (nint)c * time, aPtr[c], time);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SnakeChannelPtr(float* row, float rawAlpha, int time)
    {
        float a = MathF.Max(rawAlpha, 1e-9f);
        float invA = 1.0f / a;
        int t = 0;

        if (Vector512.IsHardwareAccelerated && time >= 16)
        {
            var vA = Vector512.Create(a);
            var vInvA = Vector512.Create(invA);
            var vLimit = Vector512.Create(12000.0f);
            for (; t <= time - 16; t += 16)
            {
                var v = Vector512.Load(row + t);
                var ax = v * vA;
                if (Vector512.LessThanOrEqualAll(Vector512.Abs(ax), vLimit))
                {
                    var s = FastSin512(ax);
                    Vector512.FusedMultiplyAdd(s * s, vInvA, v).Store(row + t);
                }
                else
                {
                    for (int k = 0; k < 16; k++)
                    {
                        float val = row[t + k];
                        float s = MathF.Sin(a * val);
                        row[t + k] = val + (s * s) * invA;
                    }
                }
            }
        }
        if (Vector256.IsHardwareAccelerated && t <= time - 8)
        {
            var vA = Vector256.Create(a);
            var vInvA = Vector256.Create(invA);
            var vLimit = Vector256.Create(12000.0f);
            for (; t <= time - 8; t += 8)
            {
                var v = Vector256.Load(row + t);
                var ax = v * vA;
                if (Vector256.LessThanOrEqualAll(Vector256.Abs(ax), vLimit))
                {
                    var s = FastSin256(ax);
                    Vector256.FusedMultiplyAdd(s * s, vInvA, v).Store(row + t);
                }
                else
                {
                    for (int k = 0; k < 8; k++)
                    {
                        float val = row[t + k];
                        float s = MathF.Sin(a * val);
                        row[t + k] = val + (s * s) * invA;
                    }
                }
            }
        }
        for (; t < time; t++)
        {
            float v = row[t];
            float s = MathF.Sin(a * v);
            row[t] = v + (s * s) * invA;
        }
    }

    /// <summary>
    /// Vectorized in-place Softmax using AVX-512/AVX2 FastExp.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SoftmaxInPlace(Span<float> span)
    {
        int n = span.Length;
        if (n <= 0) return;

        fixed (float* p = span)
        {
            float max = p[0];
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                var vMax = Vector512.Load(p);
                i = 16;
                for (; i <= n - 16; i += 16)
                    vMax = Vector512.Max(vMax, Vector512.Load(p + i));
                for (int lane = 0; lane < 16; lane++)
                    if (vMax[lane] > max) max = vMax[lane];
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                var vMax = Vector256.Load(p + i);
                i += 8;
                for (; i <= n - 8; i += 8)
                    vMax = Vector256.Max(vMax, Vector256.Load(p + i));
                for (int lane = 0; lane < 8; lane++)
                    if (vMax[lane] > max) max = vMax[lane];
            }
            for (; i < n; i++)
                if (p[i] > max) max = p[i];

            float sum = 0f;
            i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                var vMax = Vector512.Create(max);
                var vSum = Vector512<float>.Zero;
                for (; i <= n - 16; i += 16)
                {
                    var e = FastExp512(Vector512.Load(p + i) - vMax);
                    e.Store(p + i);
                    vSum += e;
                }
                sum += Vector512.Sum(vSum);
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                var vMax = Vector256.Create(max);
                var vSum = Vector256<float>.Zero;
                for (; i <= n - 8; i += 8)
                {
                    var e = FastExp256(Vector256.Load(p + i) - vMax);
                    e.Store(p + i);
                    vSum += e;
                }
                sum += Vector256.Sum(vSum);
            }
            for (; i < n; i++)
            {
                float e = MathF.Exp(p[i] - max);
                p[i] = e;
                sum += e;
            }

            float invSum = 1.0f / MathF.Max(sum, 1e-9f);
            ScaleInPlacePtr(p, n, invSum);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ScaleInPlacePtr(float* p, int n, float scale)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && n >= 16)
        {
            var vS = Vector512.Create(scale);
            for (; i <= n - 16; i += 16)
                (Vector512.Load(p + i) * vS).Store(p + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= n - 8)
        {
            var vS = Vector256.Create(scale);
            for (; i <= n - 8; i += 8)
                (Vector256.Load(p + i) * vS).Store(p + i);
        }
        for (; i < n; i++) p[i] *= scale;
    }

    /// <summary>
    /// Computes <c>dst[i] = (a[i] + b[i]) * scale</c> using AVX-512/AVX2.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AddScaled(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst, float scale)
    {
        int n = Math.Min(Math.Min(a.Length, b.Length), dst.Length);
        if (n <= 0) return;

        fixed (float* pA = a, pB = b, pDst = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                var vS = Vector512.Create(scale);
                for (; i <= n - 16; i += 16)
                    ((Vector512.Load(pA + i) + Vector512.Load(pB + i)) * vS).Store(pDst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                var vS = Vector256.Create(scale);
                for (; i <= n - 8; i += 8)
                    ((Vector256.Load(pA + i) + Vector256.Load(pB + i)) * vS).Store(pDst + i);
            }
            for (; i < n; i++) pDst[i] = (pA[i] + pB[i]) * scale;
        }
    }

    /// <summary>
    /// Computes <c>dst[i] += src[i]</c> using AVX-512/AVX2.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void AddInPlace(Span<float> dst, ReadOnlySpan<float> src)
    {
        int n = Math.Min(dst.Length, src.Length);
        if (n <= 0) return;

        fixed (float* pDst = dst, pSrc = src)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 16)
            {
                for (; i <= n - 16; i += 16)
                    (Vector512.Load(pDst + i) + Vector512.Load(pSrc + i)).Store(pDst + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 8)
            {
                for (; i <= n - 8; i += 8)
                    (Vector256.Load(pDst + i) + Vector256.Load(pSrc + i)).Store(pDst + i);
            }
            for (; i < n; i++) pDst[i] += pSrc[i];
        }
    }

    /// <summary>
    /// Converts floating-point audio samples [-1.0, +1.0] to signed 16-bit PCM using AVX-512/AVX2.
    /// Sanitizes NaN to 0 and clips +/-Infinity and out-of-range values safely without throwing.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Float32ToInt16(ReadOnlySpan<float> src, Span<short> dst)
    {
        int n = Math.Min(src.Length, dst.Length);
        if (n <= 0) return;

        fixed (float* pSrc = src)
        fixed (short* pDst = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 32)
            {
                var vZero = Vector512<float>.Zero;
                var vMin = Vector512.Create(-1.0f);
                var vMax = Vector512.Create(1.0f);
                var vScale = Vector512.Create(32767.0f);
                for (; i <= n - 32; i += 32)
                {
                    var v0 = Vector512.Load(pSrc + i);
                    v0 = Vector512.ConditionalSelect(Vector512.Equals(v0, v0), v0, vZero);
                    v0 = Vector512.Min(Vector512.Max(v0, vMin), vMax);
                    var i0 = Vector512.ConvertToInt32(Vector512.Round(v0 * vScale));

                    var v1 = Vector512.Load(pSrc + i + 16);
                    v1 = Vector512.ConditionalSelect(Vector512.Equals(v1, v1), v1, vZero);
                    v1 = Vector512.Min(Vector512.Max(v1, vMin), vMax);
                    var i1 = Vector512.ConvertToInt32(Vector512.Round(v1 * vScale));

                    Vector512.Narrow(i0, i1).Store(pDst + i);
                }
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 16)
            {
                var vZero = Vector256<float>.Zero;
                var vMin = Vector256.Create(-1.0f);
                var vMax = Vector256.Create(1.0f);
                var vScale = Vector256.Create(32767.0f);
                for (; i <= n - 16; i += 16)
                {
                    var v0 = Vector256.Load(pSrc + i);
                    v0 = Vector256.ConditionalSelect(Vector256.Equals(v0, v0), v0, vZero);
                    v0 = Vector256.Min(Vector256.Max(v0, vMin), vMax);
                    var i0 = Vector256.ConvertToInt32(Vector256.Round(v0 * vScale));

                    var v1 = Vector256.Load(pSrc + i + 8);
                    v1 = Vector256.ConditionalSelect(Vector256.Equals(v1, v1), v1, vZero);
                    v1 = Vector256.Min(Vector256.Max(v1, vMin), vMax);
                    var i1 = Vector256.ConvertToInt32(Vector256.Round(v1 * vScale));

                    Vector256.Narrow(i0, i1).Store(pDst + i);
                }
            }
            for (; i < n; i++)
            {
                float s = pSrc[i];
                if (float.IsNaN(s))
                {
                    pDst[i] = 0;
                }
                else
                {
                    s = Math.Clamp(s, -1.0f, 1.0f);
                    pDst[i] = (short)MathF.Round(s * 32767.0f);
                }
            }
        }
    }

    /// <summary>
    /// Converts signed 16-bit PCM samples to floating-point [-1.0, +1.0) using AVX-512/AVX2.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Int16ToFloat32(ReadOnlySpan<short> src, Span<float> dst)
    {
        int n = Math.Min(src.Length, dst.Length);
        if (n <= 0) return;

        const float Inv32768 = 1.0f / 32768.0f;
        fixed (short* pSrc = src)
        fixed (float* pDst = dst)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && n >= 32)
            {
                var vScale = Vector512.Create(Inv32768);
                for (; i <= n - 32; i += 32)
                {
                    var vShort = Vector512.Load(pSrc + i);
                    (var lo, var hi) = Vector512.Widen(vShort);
                    (Vector512.ConvertToSingle(lo) * vScale).Store(pDst + i);
                    (Vector512.ConvertToSingle(hi) * vScale).Store(pDst + i + 16);
                }
            }
            if (Vector256.IsHardwareAccelerated && i <= n - 16)
            {
                var vScale = Vector256.Create(Inv32768);
                for (; i <= n - 16; i += 16)
                {
                    var vShort = Vector256.Load(pSrc + i);
                    (var lo, var hi) = Vector256.Widen(vShort);
                    (Vector256.ConvertToSingle(lo) * vScale).Store(pDst + i);
                    (Vector256.ConvertToSingle(hi) * vScale).Store(pDst + i + 8);
                }
            }
            for (; i < n; i++) pDst[i] = pSrc[i] * Inv32768;
        }
    }
}
