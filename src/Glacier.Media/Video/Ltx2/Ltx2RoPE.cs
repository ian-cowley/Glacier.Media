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
}
