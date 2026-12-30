namespace Glacier.Media.Video.Ltx2;

using System;

/// <summary>
/// Double-precision split Rotary Position Embeddings (3D video <c>(t, y, x)</c> and 1D audio <c>(t)</c>)
/// matching Lightricks LTX-2 (<c>rope_double_precision=true</c>, <c>rope_type="split"</c>).
/// </summary>
public static class Ltx2RoPE
{
    /// <summary>
    /// Builds split 3D rotary cos/sin tables of shape <c>[numTokens, headDim / 2]</c> computed in FP64.
    /// </summary>
    public static (float[] Cos, float[] Sin) BuildVideo3D(
        int frames,
        int height,
        int width,
        int headDim,
        double theta = 10000.0,
        double maxPos = 20.0)
    {
        int halfDim = headDim / 2;
        if (halfDim <= 0 || (headDim & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(headDim), "headDim must be positive and even.");

        int numTokens = checked(frames * height * width);
        var cos = new float[checked(numTokens * halfDim)];
        var sin = new float[checked(numTokens * halfDim)];

        int freqT = halfDim / 3;
        int freqY = halfDim / 3;
        int freqX = halfDim - freqT - freqY;

        double[] invFreqT = BuildInvFreq(freqT, theta);
        double[] invFreqY = BuildInvFreq(freqY, theta);
        double[] invFreqX = BuildInvFreq(freqX, theta);

        double invF = frames > 1 ? maxPos / frames : 0.0;
        double invH = height > 1 ? maxPos / height : 0.0;
        double invW = width > 1 ? maxPos / width : 0.0;

        int tok = 0;
        for (int t = 0; t < frames; t++)
        {
            double pt = t * invF;
            for (int y = 0; y < height; y++)
            {
                double py = y * invH;
                for (int x = 0; x < width; x++)
                {
                    double px = x * invW;
                    int row = tok * halfDim;
                    int col = 0;
                    for (int i = 0; i < freqT; i++, col++)
                    {
                        double ang = pt * invFreqT[i];
                        cos[row + col] = (float)Math.Cos(ang);
                        sin[row + col] = (float)Math.Sin(ang);
                    }
                    for (int i = 0; i < freqY; i++, col++)
                    {
                        double ang = py * invFreqY[i];
                        cos[row + col] = (float)Math.Cos(ang);
                        sin[row + col] = (float)Math.Sin(ang);
                    }
                    for (int i = 0; i < freqX; i++, col++)
                    {
                        double ang = px * invFreqX[i];
                        cos[row + col] = (float)Math.Cos(ang);
                        sin[row + col] = (float)Math.Sin(ang);
                    }
                    tok++;
                }
            }
        }

        return (cos, sin);
    }

    /// <summary>
    /// Builds split 1D temporal rotary cos/sin tables of shape <c>[numTokens, headDim / 2]</c> in FP64.
    /// </summary>
    public static (float[] Cos, float[] Sin) BuildAudio1D(
        int frames,
        int headDim,
        double theta = 10000.0,
        double maxPos = 20.0)
    {
        int halfDim = headDim / 2;
        if (halfDim <= 0 || (headDim & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(headDim), "headDim must be positive and even.");

        var cos = new float[checked(frames * halfDim)];
        var sin = new float[checked(frames * halfDim)];
        double[] invFreq = BuildInvFreq(halfDim, theta);
        double invF = frames > 1 ? maxPos / frames : 0.0;

        for (int t = 0; t < frames; t++)
        {
            double pt = t * invF;
            int row = t * halfDim;
            for (int i = 0; i < halfDim; i++)
            {
                double ang = pt * invFreq[i];
                cos[row + i] = (float)Math.Cos(ang);
                sin[row + i] = (float)Math.Sin(ang);
            }
        }

        return (cos, sin);
    }

    private static double[] BuildInvFreq(int count, double theta)
    {
        var inv = new double[count];
        for (int i = 0; i < count; i++)
        {
            double exponent = count > 1 ? (double)i / count : 0.0;
            inv[i] = 1.0 / Math.Pow(theta, exponent);
        }
        return inv;
    }

    /// <summary>
    /// Applies norm-preserving split rotary embedding in-place to <paramref name="qk"/> of shape
    /// <c>[numTokens, numHeads * headDim]</c>.
    /// </summary>
    public static void ApplySplitRoPECpu(
        Span<float> qk,
        ReadOnlySpan<float> cos,
        ReadOnlySpan<float> sin,
        int numTokens,
        int numHeads,
        int headDim)
    {
        int half = headDim / 2;
        int dim = numHeads * headDim;
        for (int t = 0; t < numTokens; t++)
        {
            int cBase = t * half;
            int tokBase = t * dim;
            for (int h = 0; h < numHeads; h++)
            {
                int hBase = tokBase + h * headDim;
                for (int i = 0; i < half; i++)
                {
                    float x0 = qk[hBase + i];
                    float x1 = qk[hBase + half + i];
                    float c = cos[cBase + i];
                    float s = sin[cBase + i];
                    qk[hBase + i] = x0 * c - x1 * s;
                    qk[hBase + half + i] = x1 * c + x0 * s;
                }
            }
        }
    }

    /// <summary>
    /// Applies exact head-banded split RoPE in-place where <paramref name="cos"/> / <paramref name="sin"/>
    /// have shape <c>[numTokens, numHeads, headDim / 2]</c> matching Lightricks LTX-2.
    /// </summary>
    public static void ApplyHeadBandSplitRoPECpu(
        Span<float> qk,
        ReadOnlySpan<float> cos,
        ReadOnlySpan<float> sin,
        int numTokens,
        int numHeads,
        int headDim)
    {
        int half = headDim / 2;
        for (int t = 0; t < numTokens; t++)
        {
            for (int h = 0; h < numHeads; h++)
            {
                int cBase = (t * numHeads + h) * half;
                int hBase = (t * numHeads + h) * headDim;
                for (int i = 0; i < half; i++)
                {
                    float x0 = qk[hBase + i];
                    float x1 = qk[hBase + half + i];
                    float c = cos[cBase + i];
                    float s = sin[cBase + i];
                    qk[hBase + i] = x0 * c - x1 * s;
                    qk[hBase + half + i] = x1 * c + x0 * s;
                }
            }
        }
    }

    /// <summary>
    /// Exact Lightricks <c>LTX2AudioVideoRotaryPosEmbed</c> 3D video split RoPE over <c>innerDim</c>
    /// with pixel/second patch midpoints, FP64 <c>linspace(0, 1)</c> frequencies, <c>(t, h, w)</c>
    /// interleaving, leading identity padding, and head-banded output <c>[vTokens, numHeads, headDim / 2]</c>.
    /// </summary>
    public static (float[] Cos, float[] Sin) BuildExactVideo3D(
        int vFrames,
        int vH,
        int vW,
        int numHeads,
        int headDim,
        double theta = 10000.0,
        double baseNumFrames = 20.0,
        double baseHeight = 2048.0,
        double baseWidth = 2048.0,
        int temporalScale = 8,
        int spatialScale = 32,
        int causalOffset = 1,
        double fps = 24.0,
        bool doublePrecision = true)
    {
        int innerDim = numHeads * headDim;
        int expectedFreqs = innerDim / 2;
        int numPosDims = 3;
        int steps = innerDim / (2 * numPosDims);
        int padSize = expectedFreqs - steps * numPosDims;
        int vTokens = checked(vFrames * vH * vW);

        double[] freqs = BuildExactFreqs(steps, theta, doublePrecision);
        var cos = new float[checked(vTokens * expectedFreqs)];
        var sin = new float[checked(vTokens * expectedFreqs)];

        int tok = 0;
        for (int f = 0; f < vFrames; f++)
        {
            double tStart = Math.Max(0.0, f * temporalScale + causalOffset - temporalScale) / fps;
            double tEnd = Math.Max(0.0, (f + 1) * temporalScale + causalOffset - temporalScale) / fps;
            double gt = ((tStart + tEnd) * 0.5) / baseNumFrames;
            double sT = gt * 2.0 - 1.0;

            for (int y = 0; y < vH; y++)
            {
                double gy = ((y + 0.5) * spatialScale) / baseHeight;
                double sY = gy * 2.0 - 1.0;

                for (int x = 0; x < vW; x++)
                {
                    double gx = ((x + 0.5) * spatialScale) / baseWidth;
                    double sX = gx * 2.0 - 1.0;

                    int row = tok * expectedFreqs;
                    for (int p = 0; p < padSize; p++)
                    {
                        cos[row + p] = 1f;
                        sin[row + p] = 0f;
                    }
                    int col = padSize;
                    for (int i = 0; i < steps; i++)
                    {
                        double fq = freqs[i];
                        double aT = sT * fq;
                        double aY = sY * fq;
                        double aX = sX * fq;
                        cos[row + col] = (float)Math.Cos(aT); sin[row + col] = (float)Math.Sin(aT); col++;
                        cos[row + col] = (float)Math.Cos(aY); sin[row + col] = (float)Math.Sin(aY); col++;
                        cos[row + col] = (float)Math.Cos(aX); sin[row + col] = (float)Math.Sin(aX); col++;
                    }
                    tok++;
                }
            }
        }
        return (cos, sin);
    }

    /// <summary>
    /// Exact Lightricks 1D temporal split RoPE for video tokens in cross-modal A2V/V2A attention.
    /// Each video token receives its frame's temporal midpoint in seconds (repeated across <c>vH * vW</c>).
    /// Output shape: <c>[vFrames * vH * vW, audioHeads, audioHeadDim / 2]</c>.
    /// </summary>
    public static (float[] Cos, float[] Sin) BuildExactVideoCrossAttn1D(
        int vFrames,
        int vH,
        int vW,
        int audioHeads,
        int audioHeadDim,
        double theta = 10000.0,
        double baseNumFrames = 20.0,
        int temporalScale = 8,
        int causalOffset = 1,
        double fps = 24.0,
        bool doublePrecision = true)
    {
        int innerDim = audioHeads * audioHeadDim;
        int expectedFreqs = innerDim / 2;
        int steps = innerDim / 2;
        int padSize = expectedFreqs - steps;
        int vTokens = checked(vFrames * vH * vW);
        int spatial = vH * vW;

        double[] freqs = BuildExactFreqs(steps, theta, doublePrecision);
        var cos = new float[checked(vTokens * expectedFreqs)];
        var sin = new float[checked(vTokens * expectedFreqs)];

        for (int f = 0; f < vFrames; f++)
        {
            double tStart = Math.Max(0.0, f * temporalScale + causalOffset - temporalScale) / fps;
            double tEnd = Math.Max(0.0, (f + 1) * temporalScale + causalOffset - temporalScale) / fps;
            double gt = ((tStart + tEnd) * 0.5) / baseNumFrames;
            double sT = gt * 2.0 - 1.0;

            int firstRow = f * spatial * expectedFreqs;
            for (int p = 0; p < padSize; p++) { cos[firstRow + p] = 1f; sin[firstRow + p] = 0f; }
            for (int i = 0; i < steps; i++)
            {
                double ang = sT * freqs[i];
                cos[firstRow + padSize + i] = (float)Math.Cos(ang);
                sin[firstRow + padSize + i] = (float)Math.Sin(ang);
            }
            for (int sp = 1; sp < spatial; sp++)
            {
                int dst = (f * spatial + sp) * expectedFreqs;
                Array.Copy(cos, firstRow, cos, dst, expectedFreqs);
                Array.Copy(sin, firstRow, sin, dst, expectedFreqs);
            }
        }
        return (cos, sin);
    }

    /// <summary>
    /// Exact Lightricks 1D temporal split RoPE for audio tokens in seconds, head-banded over <c>audioInnerDim</c>.
    /// Output shape: <c>[aFrames, audioHeads, audioHeadDim / 2]</c>.
    /// </summary>
    public static (float[] Cos, float[] Sin) BuildExactAudio1D(
        int aFrames,
        int audioHeads,
        int audioHeadDim,
        double theta = 10000.0,
        double baseNumFrames = 20.0,
        int audioScaleFactor = 4,
        int hopLength = 160,
        int samplingRate = 16000,
        int causalOffset = 1,
        bool doublePrecision = true)
    {
        int innerDim = audioHeads * audioHeadDim;
        int expectedFreqs = innerDim / 2;
        int steps = innerDim / 2;
        int padSize = expectedFreqs - steps;

        double[] freqs = BuildExactFreqs(steps, theta, doublePrecision);
        var cos = new float[checked(aFrames * expectedFreqs)];
        var sin = new float[checked(aFrames * expectedFreqs)];

        for (int f = 0; f < aFrames; f++)
        {
            double mel0 = Math.Max(0.0, f * audioScaleFactor + causalOffset - audioScaleFactor);
            double mel1 = Math.Max(0.0, (f + 1) * audioScaleFactor + causalOffset - audioScaleFactor);
            double s0 = mel0 * hopLength / samplingRate;
            double s1 = mel1 * hopLength / samplingRate;
            double gt = ((s0 + s1) * 0.5) / baseNumFrames;
            double sT = gt * 2.0 - 1.0;

            int row = f * expectedFreqs;
            for (int p = 0; p < padSize; p++) { cos[row + p] = 1f; sin[row + p] = 0f; }
            for (int i = 0; i < steps; i++)
            {
                double ang = sT * freqs[i];
                cos[row + padSize + i] = (float)Math.Cos(ang);
                sin[row + padSize + i] = (float)Math.Sin(ang);
            }
        }
        return (cos, sin);
    }

    /// <summary>
    /// Exact Lightricks <c>LTX2RotaryPosEmbed1d</c> for text connectors (<c>base_seq_len=4096</c>).
    /// Output shape: <c>[seqLen, numHeads, headDim / 2]</c>.
    /// </summary>
    public static (float[] Cos, float[] Sin) BuildExactConnector1D(
        int seqLen,
        int numHeads,
        int headDim,
        int baseSeqLen = 4096,
        double theta = 10000.0,
        bool doublePrecision = true)
    {
        int innerDim = numHeads * headDim;
        int expectedFreqs = innerDim / 2;
        int steps = innerDim / 2;
        int padSize = expectedFreqs - steps;

        double[] freqs = BuildExactFreqs(steps, theta, doublePrecision);
        var cos = new float[checked(seqLen * expectedFreqs)];
        var sin = new float[checked(seqLen * expectedFreqs)];

        for (int t = 0; t < seqLen; t++)
        {
            double g = (double)t / baseSeqLen;
            double s = g * 2.0 - 1.0;
            int row = t * expectedFreqs;
            for (int p = 0; p < padSize; p++) { cos[row + p] = 1f; sin[row + p] = 0f; }
            for (int i = 0; i < steps; i++)
            {
                double ang = s * freqs[i];
                cos[row + padSize + i] = (float)Math.Cos(ang);
                sin[row + padSize + i] = (float)Math.Sin(ang);
            }
        }
        return (cos, sin);
    }

    private static double[] BuildExactFreqs(int steps, double theta, bool doublePrecision)
    {
        var freqs = new double[steps];
        for (int i = 0; i < steps; i++)
        {
            double t = steps > 1 ? (double)i / (steps - 1) : 0.0;
            double pow = doublePrecision ? Math.Pow(theta, t) : (float)Math.Pow(theta, t);
            freqs[i] = (float)(pow * (Math.PI * 0.5));
        }
        return freqs;
    }
}
