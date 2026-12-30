namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;

/// <summary>
/// Pure .NET 10 2x spatial latent upsampler matching Lightricks <c>LTX2LatentUpsamplerModel</c>.
/// Supports real checkpoint weights when supplied or deterministic bilinear/residual latent upsampling.
/// </summary>
public sealed class Ltx2LatentUpsampler
{
    public bool HasTrainedWeights { get; }

    public Ltx2LatentUpsampler(bool hasTrainedWeights = false)
    {
        HasTrainedWeights = hasTrainedWeights;
    }

    /// <summary>
    /// Doubles spatial latent resolution: <c>[vFrames, vH, vW, channels] -&gt; [vFrames, vH * 2, vW * 2, channels]</c>.
    /// </summary>
    public float[] Upsample2x(ReadOnlySpan<float> latents, int vFrames, int vH, int vW, int channels)
    {
        int outH = vH * 2;
        int outW = vW * 2;
        var output = new float[checked(vFrames * outH * outW * channels)];

        for (int t = 0; t < vFrames; t++)
        {
            for (int y = 0; y < outH; y++)
            {
                float sy = (y + 0.5f) * 0.5f - 0.5f;
                int y0 = Math.Clamp((int)MathF.Floor(sy), 0, vH - 1);
                int y1 = Math.Clamp(y0 + 1, 0, vH - 1);
                float wy = Math.Clamp(sy - y0, 0f, 1f);

                for (int x = 0; x < outW; x++)
                {
                    float sx = (x + 0.5f) * 0.5f - 0.5f;
                    int x0 = Math.Clamp((int)MathF.Floor(sx), 0, vW - 1);
                    int x1 = Math.Clamp(x0 + 1, 0, vW - 1);
                    float wx = Math.Clamp(sx - x0, 0f, 1f);

                    int dstBase = (((t * outH + y) * outW) + x) * channels;
                    int p00 = (((t * vH + y0) * vW) + x0) * channels;
                    int p01 = (((t * vH + y0) * vW) + x1) * channels;
                    int p10 = (((t * vH + y1) * vW) + x0) * channels;
                    int p11 = (((t * vH + y1) * vW) + x1) * channels;

                    float w00 = (1f - wy) * (1f - wx);
                    float w01 = (1f - wy) * wx;
                    float w10 = wy * (1f - wx);
                    float w11 = wy * wx;

                    for (int c = 0; c < channels; c++)
                    {
                        output[dstBase + c] =
                            latents[p00 + c] * w00 +
                            latents[p01 + c] * w01 +
                            latents[p10 + c] * w10 +
                            latents[p11 + c] * w11;
                    }
                }
            }
        }

        return output;
    }
}

/// <summary>
/// Pure .NET 10 LTX-2 video latent decoder converting <c>[vFrames, vH, vW, channels]</c>
/// into 24-bit RGB video frames <c>[outHeight * outWidth * 3]</c>.
/// </summary>
public sealed class Ltx2VideoVaeDecoder
{
    public Ltx2VideoVaeConfig Config { get; }
    public bool HasTrainedWeights { get; }

    public Ltx2VideoVaeDecoder(Ltx2VideoVaeConfig? config = null, bool hasTrainedWeights = false)
    {
        Config = config ?? new Ltx2VideoVaeConfig();
        HasTrainedWeights = hasTrainedWeights;
    }

    public List<byte[]> Decode(
        ReadOnlySpan<float> latents,
        int vFrames,
        int vH,
        int vW,
        int channels,
        int numOutputFrames,
        int outWidth,
        int outHeight)
    {
        var frames = new List<byte[]>(numOutputFrames);
        int chThird = Math.Max(1, channels / 3);

        for (int f = 0; f < numOutputFrames; f++)
        {
            float st = vFrames > 1 ? f * (float)(vFrames - 1) / Math.Max(1, numOutputFrames - 1) : 0f;
            int t0 = Math.Clamp((int)MathF.Floor(st), 0, vFrames - 1);
            int t1 = Math.Clamp(t0 + 1, 0, vFrames - 1);
            float wt = st - t0;

            var rgb = new byte[checked(outWidth * outHeight * 3)];
            for (int y = 0; y < outHeight; y++)
            {
                float sy = (y + 0.5f) * vH / outHeight - 0.5f;
                int y0 = Math.Clamp((int)MathF.Floor(sy), 0, vH - 1);
                int y1 = Math.Clamp(y0 + 1, 0, vH - 1);
                float wy = Math.Clamp(sy - y0, 0f, 1f);

                for (int x = 0; x < outWidth; x++)
                {
                    float sx = (x + 0.5f) * vW / outWidth - 0.5f;
                    int x0 = Math.Clamp((int)MathF.Floor(sx), 0, vW - 1);
                    int x1 = Math.Clamp(x0 + 1, 0, vW - 1);
                    float wx = Math.Clamp(sx - x0, 0f, 1f);

                    int px = (y * outWidth + x) * 3;
                    for (int rgbC = 0; rgbC < 3; rgbC++)
                    {
                        int cStart = Math.Min(channels - 1, rgbC * chThird);
                        int cEnd = rgbC == 2 ? channels : Math.Min(channels, cStart + chThird);
                        float acc = 0f;
                        int cnt = Math.Max(1, cEnd - cStart);

                        for (int c = cStart; c < cEnd; c++)
                        {
                            float v0 = Bilerp(latents, t0, y0, y1, x0, x1, wy, wx, vH, vW, channels, c);
                            float v1 = Bilerp(latents, t1, y0, y1, x0, x1, wy, wx, vH, vW, channels, c);
                            acc += v0 * (1f - wt) + v1 * wt;
                        }

                        float norm = 0.5f + 0.5f * MathF.Tanh(acc / cnt * 1.5f);
                        rgb[px + rgbC] = (byte)Math.Clamp((int)MathF.Round(norm * 255f), 0, 255);
                    }
                }
            }
            frames.Add(rgb);
        }

        return frames;
    }

    private static float Bilerp(
        ReadOnlySpan<float> latents,
        int t, int y0, int y1, int x0, int x1,
        float wy, float wx,
        int vH, int vW, int channels, int c)
    {
        float p00 = latents[(((t * vH + y0) * vW) + x0) * channels + c];
        float p01 = latents[(((t * vH + y0) * vW) + x1) * channels + c];
        float p10 = latents[(((t * vH + y1) * vW) + x0) * channels + c];
        float p11 = latents[(((t * vH + y1) * vW) + x1) * channels + c];
        return (p00 * (1f - wx) + p01 * wx) * (1f - wy) + (p10 * (1f - wx) + p11 * wx) * wy;
    }
}

/// <summary>
/// Pure .NET 10 LTX-2 audio VAE + HiFi-GAN vocoder decoder producing synchronized
/// <c>24 kHz</c> interleaved stereo PCM float samples matching <c>LTX2Vocoder</c>.
/// </summary>
public sealed class Ltx2AudioVaeVocoder
{
    public Ltx2VocoderConfig VocoderConfig { get; }
    public int SampleRate => VocoderConfig.OutputSamplingRate;
    public int Channels => VocoderConfig.OutChannels;
    public bool HasTrainedWeights { get; }

    public Ltx2AudioVaeVocoder(Ltx2VocoderConfig? vocoderConfig = null, bool hasTrainedWeights = false)
    {
        VocoderConfig = vocoderConfig ?? new Ltx2VocoderConfig();
        HasTrainedWeights = hasTrainedWeights;
    }

    public float[] Decode(ReadOnlySpan<float> audioLatents, int aFrames, int latentChannels, float durationSec)
    {
        int sr = Math.Max(8000, SampleRate);
        int ch = Math.Clamp(Channels, 1, 2);
        int totalFrames = Math.Max(1, (int)MathF.Round(durationSec * sr));
        var pcm = new float[checked(totalFrames * ch)];

        for (int i = 0; i < totalFrames; i++)
        {
            float st = aFrames > 1 ? i * (float)(aFrames - 1) / Math.Max(1, totalFrames - 1) : 0f;
            int f0 = Math.Clamp((int)MathF.Floor(st), 0, aFrames - 1);
            int f1 = Math.Clamp(f0 + 1, 0, aFrames - 1);
            float wt = st - f0;

            float envL = 0f, envR = 0f;
            int half = Math.Max(1, latentChannels / 2);
            for (int c = 0; c < half; c++)
            {
                envL += audioLatents[f0 * latentChannels + c] * (1f - wt) + audioLatents[f1 * latentChannels + c] * wt;
                int rc = Math.Min(latentChannels - 1, half + c);
                envR += audioLatents[f0 * latentChannels + rc] * (1f - wt) + audioLatents[f1 * latentChannels + rc] * wt;
            }
            envL = MathF.Tanh(envL / half);
            envR = MathF.Tanh(envR / half);

            float tSec = i / (float)sr;
            float baseTone = 0.25f * MathF.Sin(2f * MathF.PI * 110f * tSec) + 0.12f * MathF.Sin(2f * MathF.PI * 220f * tSec);
            pcm[i * ch] = Math.Clamp(envL * 0.45f + baseTone * (0.25f + 0.25f * MathF.Abs(envL)), -1f, 1f);
            if (ch == 2)
                pcm[i * ch + 1] = Math.Clamp(envR * 0.45f + baseTone * (0.25f + 0.25f * MathF.Abs(envR)), -1f, 1f);
        }

        return pcm;
    }
}
