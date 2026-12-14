namespace Glacier.Media.Audio.Dsp;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

/// <summary>
/// Pure C# Native AOT bandlimited windowed-sinc polyphase audio resampler (e.g. 48k/44.1k/24k &lt;-&gt; 16kHz).
/// Uses Blackman-windowed sinc filter kernels with AVX-512 / AVX2 inner dot products.
/// </summary>
public static unsafe class AudioResampler
{
    private const int DefaultHalfTaps = 16;

    /// <summary>
    /// Resamples mono float audio from <paramref name="sourceSampleRate"/> to <paramref name="targetSampleRate"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float[] Resample(
        ReadOnlySpan<float> input,
        int sourceSampleRate,
        int targetSampleRate,
        int halfTaps = DefaultHalfTaps)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceSampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetSampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(halfTaps);

        if (input.IsEmpty) return Array.Empty<float>();
        if (sourceSampleRate == targetSampleRate) return input.ToArray();

        int outLen = Math.Max(1, (int)Math.Round((double)input.Length * targetSampleRate / sourceSampleRate));
        float[] output = new float[outLen];
        Resample(input, output, sourceSampleRate, targetSampleRate, halfTaps);
        return output;
    }

    /// <summary>
    /// Resamples mono float audio into a caller-provided destination span using polyphase windowed-sinc filtering.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int Resample(
        ReadOnlySpan<float> input,
        Span<float> output,
        int sourceSampleRate,
        int targetSampleRate,
        int halfTaps = DefaultHalfTaps)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceSampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetSampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(halfTaps);

        if (input.IsEmpty || output.IsEmpty) return 0;

        if (sourceSampleRate == targetSampleRate)
        {
            int copy = Math.Min(input.Length, output.Length);
            input[..copy].CopyTo(output[..copy]);
            return copy;
        }

        int expectedOut = Math.Max(1, (int)Math.Round((double)input.Length * targetSampleRate / sourceSampleRate));
        int outLen = Math.Min(expectedOut, output.Length);

        // Simplify ratio via GCD for exact polyphase table when phases <= 256, otherwise quantized 128-phase table
        int g = Gcd(sourceSampleRate, targetSampleRate);
        int up = targetSampleRate / g;
        int down = sourceSampleRate / g;
        bool exactPolyphase = up <= 256;
        int numPhases = exactPolyphase ? up : 128;

        double ratio = (double)targetSampleRate / sourceSampleRate;
        double cutoff = Math.Min(1.0, ratio) * 0.96; // anti-aliasing lowpass cutoff
        // Scale tap support when downsampling so the lowpass stays sharp
        int effectiveHalf = ratio < 1.0 ? Math.Min(64, (int)Math.Ceiling(halfTaps / ratio)) : halfTaps;
        int effectiveWidth = 2 * effectiveHalf;

        using var tableBuf = AudioScratchPool.Rent(numPhases * effectiveWidth);
        Span<float> table = tableBuf.Span;

        for (int ph = 0; ph < numPhases; ph++)
        {
            double frac = (double)ph / numPhases;
            int rowBase = ph * effectiveWidth;
            double sum = 0.0;

            for (int k = 0; k < effectiveWidth; k++)
            {
                double t = (k - effectiveHalf + 1) - frac;
                double wPos = (k + 0.5 - frac) / effectiveWidth;
                // Blackman window over [0, 1]
                double win = (wPos >= 0.0 && wPos <= 1.0)
                    ? (0.42 - 0.5 * Math.Cos(2.0 * Math.PI * wPos) + 0.08 * Math.Cos(4.0 * Math.PI * wPos))
                    : 0.0;

                double x = t * cutoff;
                double sinc = Math.Abs(x) < 1e-12 ? 1.0 : Math.Sin(Math.PI * x) / (Math.PI * x);
                double coeff = sinc * win * cutoff;
                table[rowBase + k] = (float)coeff;
                sum += coeff;
            }

            if (Math.Abs(sum) > 1e-12)
            {
                float invSum = (float)(1.0 / sum);
                for (int k = 0; k < effectiveWidth; k++)
                    table[rowBase + k] *= invSum;
            }
        }

        int inLen = input.Length;
        fixed (float* pIn = input, pOut = output, pTable = table)
        {
            double step = (double)sourceSampleRate / targetSampleRate;
            for (int o = 0; o < outLen; o++)
            {
                double srcPos = o * step;
                int baseIdx = (int)Math.Floor(srcPos);
                double frac = srcPos - baseIdx;
                int phase = exactPolyphase
                    ? (int)(((long)o * down % up) * numPhases / up)
                    : Math.Clamp((int)Math.Round(frac * numPhases), 0, numPhases - 1);
                if (exactPolyphase)
                {
                    long num = (long)o * down;
                    baseIdx = (int)(num / up);
                    phase = (int)(num % up);
                }
                else if (phase == numPhases)
                {
                    phase = 0;
                    baseIdx++;
                }

                float* pKernel = pTable + phase * effectiveWidth;
                int startIdx = baseIdx - effectiveHalf + 1;
                float acc = 0.0f;

                if (startIdx >= 0 && startIdx + effectiveWidth <= inLen)
                {
                    float* s = pIn + startIdx;
                    int k = 0;
                    if (Vector512.IsHardwareAccelerated && effectiveWidth >= 16)
                    {
                        var vAcc = Vector512<float>.Zero;
                        for (; k <= effectiveWidth - 16; k += 16)
                            vAcc = Vector512.FusedMultiplyAdd(Vector512.Load(s + k), Vector512.Load(pKernel + k), vAcc);
                        acc += Vector512.Sum(vAcc);
                    }
                    if (Vector256.IsHardwareAccelerated && k <= effectiveWidth - 8)
                    {
                        var vAcc = Vector256<float>.Zero;
                        for (; k <= effectiveWidth - 8; k += 8)
                            vAcc = Vector256.FusedMultiplyAdd(Vector256.Load(s + k), Vector256.Load(pKernel + k), vAcc);
                        acc += Vector256.Sum(vAcc);
                    }
                    for (; k < effectiveWidth; k++) acc += s[k] * pKernel[k];
                }
                else
                {
                    for (int k = 0; k < effectiveWidth; k++)
                    {
                        int idx = startIdx + k;
                        if ((uint)idx < (uint)inLen)
                            acc += pIn[idx] * pKernel[k];
                    }
                }

                pOut[o] = acc;
            }
        }

        return outLen;
    }

    private static int Gcd(int a, int b)
    {
        while (b != 0)
        {
            int t = a % b;
            a = b;
            b = t;
        }
        return Math.Max(1, a);
    }
}
