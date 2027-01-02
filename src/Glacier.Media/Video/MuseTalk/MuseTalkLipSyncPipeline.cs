namespace Glacier.Media.Video.MuseTalk;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;

/// <summary>
/// Bounding box for an actor's face in pixel coordinates (covering roughly forehead/eyebrows to chin).
/// </summary>
public readonly record struct MuseTalkFaceBox(int X1, int Y1, int X2, int Y2)
{
    public int Width => Math.Max(1, X2 - X1);
    public int Height => Math.Max(1, Y2 - Y1);
}

/// <summary>
/// One speaking turn binding a frame range and audio waveform slice to a single actor's face box.
/// All frames and pixels outside the active speaker's lower-face mask remain 100% untouched.
/// </summary>
public sealed record MuseTalkSpeakerTurn
{
    public required int StartFrame { get; init; }
    public required int EndFrameInclusive { get; init; }
    public required MuseTalkFaceBox InitialFaceBox { get; init; }
    public required float[] AudioPcm { get; init; }
    public required int AudioSampleRate { get; init; }
    public int AudioChannels { get; init; } = 1;
}

/// <summary>
/// Options controlling MuseTalk 1.5 face cropping, motion tracking, and lower-face feather blending.
/// </summary>
public sealed record MuseTalkOptions
{
    public int Fps { get; init; } = 24;
    public int CropResolution { get; init; } = 256;
    /// <summary>Extra bottom chin margin as a fraction of face box height (matches MuseTalk v1.5 <c>extra_margin</c>).</summary>
    public float ExtraChinMarginRatio { get; init; } = 0.06f;
    /// <summary>Top boundary of the blended region as a fraction of box height (default <c>0.48</c> preserves eyes/nose bridge untouched).</summary>
    public float UpperBoundaryRatio { get; init; } = 0.48f;
    /// <summary>Horizontal inset margin on left/right box edges to prevent seam artifacts on hair/background.</summary>
    public float HorizontalInsetRatio { get; init; } = 0.11f;
    /// <summary>Tracks subtle frame-to-frame head movement via upper-face NCC template matching.</summary>
    public bool TrackFaceMotion { get; init; } = true;
    /// <summary>Maximum per-frame tracking shift radius in pixels.</summary>
    public int TrackSearchRadiusPx { get; init; } = 14;
    /// <summary>Temporal smoothing factor for tracked face boxes (0 = locked, 1 = raw).</summary>
    public float TrackSmoothingAlpha { get; init; } = 0.65f;
    /// <summary>Mild per-channel border RGB shift clamp to match skin tone seamlessly.</summary>
    public float MaxColorMatchShift { get; init; } = 12f;
    /// <summary>Mild clamped unsharp-mask luminance detail boost on predicted mouth pixels (0 = disabled).</summary>
    public float LipSharpenStrength { get; init; } = 0.35f;
    /// <summary>When true, actively silences inactive actors across turns using a zero-audio MuseTalk pass so baked-in base-video listener mouth movement stays closed.</summary>
    public bool SilenceInactiveSpeakers { get; init; } = false;

    public static MuseTalkOptions Default { get; } = new();
}

/// <summary>
/// Pure .NET 10 Native AOT <c>MuseTalk 1.5</c> real-time lip-sync pipeline combining
/// <see cref="MuseTalkAudioEncoder"/> (<c>whisper-tiny</c>), <see cref="SdVaeFtMse"/>, and <see cref="MuseTalkUNet"/>.
/// Operates exclusively on each active speaker's lower face so listener mouths stay completely closed
/// and zero full-frame diffusion artifacts occur.
/// </summary>
public sealed class MuseTalkLipSyncPipeline : IDisposable
{
    private readonly MuseTalkAudioEncoder _audioEncoder;
    private readonly SdVaeFtMse _vae;
    private readonly MuseTalkUNet _unet;
    private bool _disposed;

    public string ActiveBackend => _unet.ActiveBackend;
    public double LastAudioEncodeMs { get; private set; }
    public double LastTotalMs { get; private set; }
    public double LastPerFrameMs { get; private set; }
    public ulong PeakVramBytes => _vae.PeakVramBytes + _unet.PeakVramBytes;

    public MuseTalkLipSyncPipeline(MuseTalkAudioEncoder audioEncoder, SdVaeFtMse vae, MuseTalkUNet unet)
    {
        _audioEncoder = audioEncoder ?? throw new ArgumentNullException(nameof(audioEncoder));
        _vae = vae ?? throw new ArgumentNullException(nameof(vae));
        _unet = unet ?? throw new ArgumentNullException(nameof(unet));
    }

    public static MuseTalkLipSyncPipeline LoadFromDirectory(
        string modelsRootDir,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        bool useQ8UNet = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelsRootDir);
        var audio = MuseTalkAudioEncoder.LoadFromDirectory(Path.Combine(modelsRootDir, "whisper-tiny"));
        SdVaeFtMse? vae = null;
        MuseTalkUNet? unet = null;
        try
        {
            vae = SdVaeFtMse.LoadFromDirectory(Path.Combine(modelsRootDir, "sd-vae-ft-mse"), devicePreference, useQ8Weights: false);
            unet = MuseTalkUNet.LoadFromCheckpoint(Path.Combine(modelsRootDir, "musetalkV15", "unet.pth"), devicePreference, useQ8Weights: useQ8UNet);
            return new MuseTalkLipSyncPipeline(audio, vae, unet);
        }
        catch
        {
            unet?.Dispose();
            vae?.Dispose();
            audio.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Applies per-turn MuseTalk 1.5 lip-sync onto cloned copies of <paramref name="framesRgb"/>.
    /// Pixels outside the active speaker's lower-face mask remain bit-identical to the input frame.
    /// </summary>
    public List<byte[]> ApplyLipSync(
        IReadOnlyList<byte[]> framesRgb,
        int frameWidth,
        int frameHeight,
        IReadOnlyList<MuseTalkSpeakerTurn> speakerTurns,
        MuseTalkOptions? options = null,
        IProgress<(int Done, int Total)>? progress = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(framesRgb);
        ArgumentNullException.ThrowIfNull(speakerTurns);

        var opts = options ?? MuseTalkOptions.Default;
        int cropSz = Math.Max(64, (opts.CropResolution / 8) * 8);
        int latSz = cropSz / 8;

        var output = new List<byte[]>(framesRgb.Count);
        for (int i = 0; i < framesRgb.Count; i++)
            output.Add((byte[])framesRgb[i].Clone());

        int totalTurnFrames = 0;
        foreach (var t in speakerTurns)
        {
            int s = Math.Clamp(t.StartFrame, 0, Math.Max(0, framesRgb.Count - 1));
            int e = Math.Clamp(t.EndFrameInclusive, s, Math.Max(0, framesRgb.Count - 1));
            totalTurnFrames += e - s + 1;
        }

        var swTotal = Stopwatch.StartNew();
        int done = 0;
        LastAudioEncodeMs = 0.0;

        // Collect unique actors when SilenceInactiveSpeakers is enabled
        var uniqueActors = new List<MuseTalkFaceBox>();
        if (opts.SilenceInactiveSpeakers)
        {
            foreach (var t in speakerTurns)
            {
                bool exists = false;
                foreach (var a in uniqueActors)
                    if (a == t.InitialFaceBox) { exists = true; break; }
                if (!exists) uniqueActors.Add(t.InitialFaceBox);
            }
        }
        var silenceTurnCount = 0;
        if (opts.SilenceInactiveSpeakers && uniqueActors.Count > 1)
        {
            foreach (var t in speakerTurns)
            {
                int s = Math.Clamp(t.StartFrame, 0, Math.Max(0, framesRgb.Count - 1));
                int e = Math.Clamp(t.EndFrameInclusive, s, Math.Max(0, framesRgb.Count - 1));
                silenceTurnCount += (e - s + 1) * (uniqueActors.Count - 1);
            }
        }
        int totalWorkItems = totalTurnFrames + silenceTurnCount;
        float[]? silencePrompt = null;

        void RunSingleActorRange(
            int sFrame, int eFrame, MuseTalkFaceBox initialBox,
            float[][]? activePrompts, float[]? fallbackSilencePrompt)
        {
            int count = eFrame - sFrame + 1;
            MuseTalkFaceBox prevBox = ClampBox(initialBox, frameWidth, frameHeight, opts.ExtraChinMarginRatio);
            byte[]? prevTpl = null;
            int tplW = 0, tplH = 0;
            float smoothDx = 0f, smoothDy = 0f;
            byte[]? prevCrop256 = null;
            float[]? prevLat8 = null;

            for (int li = 0; li < count; li++)
            {
                int fi = sFrame + li;
                byte[] src = framesRgb[fi];
                MuseTalkFaceBox box = prevBox;

                if (opts.TrackFaceMotion)
                {
                    if (prevTpl == null)
                    {
                        (prevTpl, tplW, tplH) = ExtractUpperFaceTemplate2x(src, frameWidth, frameHeight, box);
                    }
                    else
                    {
                        var (dx, dy) = TrackShiftNcc2x(src, frameWidth, frameHeight, box, prevTpl, tplW, tplH, opts.TrackSearchRadiusPx);
                        smoothDx = opts.TrackSmoothingAlpha * dx + (1f - opts.TrackSmoothingAlpha) * smoothDx;
                        smoothDy = opts.TrackSmoothingAlpha * dy + (1f - opts.TrackSmoothingAlpha) * smoothDy;
                        box = ClampRawBox(
                            box.X1 + (int)MathF.Round(smoothDx),
                            box.Y1 + (int)MathF.Round(smoothDy),
                            box.X2 + (int)MathF.Round(smoothDx),
                            box.Y2 + (int)MathF.Round(smoothDy),
                            frameWidth, frameHeight);
                        (prevTpl, tplW, tplH) = ExtractUpperFaceTemplate2x(src, frameWidth, frameHeight, box);
                        prevBox = box;
                    }
                }

                byte[] crop256 = ResizeRegionBilinear(src, frameWidth, frameHeight, box, cropSz, cropSz);
                float[] lat8;
                if (prevCrop256 != null && prevLat8 != null && crop256.AsSpan().SequenceEqual(prevCrop256))
                {
                    lat8 = prevLat8;
                }
                else
                {
                    lat8 = _vae.EncodePairForUNet(crop256, cropSz, cropSz);
                    prevCrop256 = crop256;
                    prevLat8 = lat8;
                }
                float[] audioPrompt = activePrompts != null ? activePrompts[li] : fallbackSilencePrompt!;
                float[] predLat4 = _unet.Forward(lat8, latSz, latSz, audioPrompt, MuseTalkAudioEncoder.DefaultSeqLen);
                byte[] pred256 = _vae.Decode(predLat4, latSz, latSz);
                if (opts.LipSharpenStrength > 0f)
                    ApplyMildUnsharpMask(pred256, cropSz, cropSz, opts.LipSharpenStrength);
                byte[] predBox = ResizeRgbBilinear(pred256, cropSz, cropSz, box.Width, box.Height);

                BlendLowerFace(output[fi], frameWidth, frameHeight, predBox, box, opts.UpperBoundaryRatio, opts.HorizontalInsetRatio, opts.MaxColorMatchShift);

                done++;
                progress?.Report((done, totalWorkItems));
            }
        }

        // Precompute exact silence prompt once if listener mouth locking is enabled
        if (opts.SilenceInactiveSpeakers && uniqueActors.Count > 1)
        {
            var aSw = Stopwatch.StartNew();
            silencePrompt = _audioEncoder.ExtractFrameAudioPrompts(
                new float[Math.Max(1600, opts.Fps > 0 ? 16000 / opts.Fps * 2 : 1600)],
                16000, 1, fps: opts.Fps, targetFrameCount: 1)[0];
            LastAudioEncodeMs += aSw.Elapsed.TotalMilliseconds;
        }

        foreach (var turn in speakerTurns)
        {
            if (framesRgb.Count == 0) break;
            int sFrame = Math.Clamp(turn.StartFrame, 0, framesRgb.Count - 1);
            int eFrame = Math.Clamp(turn.EndFrameInclusive, sFrame, framesRgb.Count - 1);
            int turnCount = eFrame - sFrame + 1;

            var aSw = Stopwatch.StartNew();
            float[][] audioPrompts = _audioEncoder.ExtractFrameAudioPrompts(
                turn.AudioPcm, turn.AudioSampleRate, turn.AudioChannels,
                fps: opts.Fps, targetFrameCount: turnCount);
            LastAudioEncodeMs += aSw.Elapsed.TotalMilliseconds;

            RunSingleActorRange(sFrame, eFrame, turn.InitialFaceBox, audioPrompts, null);

            if (opts.SilenceInactiveSpeakers && silencePrompt != null)
            {
                foreach (var actorBox in uniqueActors)
                {
                    if (actorBox == turn.InitialFaceBox) continue;
                    RunSingleActorRange(sFrame, eFrame, actorBox, null, silencePrompt);
                }
            }
        }

        LastTotalMs = swTotal.Elapsed.TotalMilliseconds;
        LastPerFrameMs = framesRgb.Count > 0 ? LastTotalMs / framesRgb.Count : 0.0;
        return output;
    }

    private static void ApplyMildUnsharpMask(byte[] rgb, int w, int h, float strength)
    {
        if (strength <= 0f || w < 3 || h < 3) return;
        float k = Math.Clamp(strength, 0f, 1.5f);
        var blurred = new byte[rgb.Length];
        Buffer.BlockCopy(rgb, 0, blurred, 0, rgb.Length);

        Parallel.For(1, h - 1, y =>
        {
            int row = y * w;
            for (int x = 1; x < w - 1; x++)
            {
                int idx = (row + x) * 3;
                for (int c = 0; c < 3; c++)
                {
                    int sum =
                        rgb[((y - 1) * w + (x - 1)) * 3 + c] + rgb[((y - 1) * w + x) * 3 + c] + rgb[((y - 1) * w + (x + 1)) * 3 + c] +
                        rgb[(row + (x - 1)) * 3 + c]         + rgb[idx + c]                    + rgb[(row + (x + 1)) * 3 + c] +
                        rgb[((y + 1) * w + (x - 1)) * 3 + c] + rgb[((y + 1) * w + x) * 3 + c] + rgb[((y + 1) * w + (x + 1)) * 3 + c];
                    float avg = sum * (1f / 9f);
                    float v = rgb[idx + c] + (rgb[idx + c] - avg) * k;
                    blurred[idx + c] = (byte)Math.Clamp((int)MathF.Round(v), 0, 255);
                }
            }
        });
        Buffer.BlockCopy(blurred, 0, rgb, 0, rgb.Length);
    }

    /// <summary>
    /// Feathered elliptical lower-face alpha blend keeping eyes, nose bridge, and all exterior pixels 100% untouched.
    /// </summary>
    public static void BlendLowerFace(
        byte[] dstFrameRgb, int frameW, int frameH,
        byte[] predFaceRgb, MuseTalkFaceBox box,
        float upperBoundaryRatio = 0.48f,
        float horizontalInsetRatio = 0.08f,
        float maxColorShift = 12f)
    {
        int bw = box.Width;
        int bh = box.Height;
        int yStart = Math.Clamp((int)MathF.Floor(bh * upperBoundaryRatio), 0, bh - 1);
        int xInset = Math.Clamp((int)MathF.Floor(bw * horizontalInsetRatio), 0, bw / 3);
        int xEnd = bw - xInset;
        int yBottom = Math.Max(yStart + 1, bh - Math.Max(1, bh / 24));

        // Mild border skin-tone matching on upper seam strip of lower face
        double sumDr = 0, sumDg = 0, sumDb = 0;
        int cnt = 0;
        int bandEnd = Math.Min(bh, yStart + Math.Max(3, bh / 16));
        for (int ly = yStart; ly < bandEnd; ly++)
        {
            int fy = box.Y1 + ly;
            if ((uint)fy >= (uint)frameH) continue;
            for (int lx = xInset; lx < xEnd; lx += 2)
            {
                int fx = box.X1 + lx;
                if ((uint)fx >= (uint)frameW) continue;
                int fOff = (fy * frameW + fx) * 3;
                int pOff = (ly * bw + lx) * 3;
                sumDr += dstFrameRgb[fOff] - predFaceRgb[pOff];
                sumDg += dstFrameRgb[fOff + 1] - predFaceRgb[pOff + 1];
                sumDb += dstFrameRgb[fOff + 2] - predFaceRgb[pOff + 2];
                cnt++;
            }
        }
        float adjR = cnt > 0 ? Math.Clamp((float)(sumDr / cnt), -maxColorShift, maxColorShift) : 0f;
        float adjG = cnt > 0 ? Math.Clamp((float)(sumDg / cnt), -maxColorShift, maxColorShift) : 0f;
        float adjB = cnt > 0 ? Math.Clamp((float)(sumDb / cnt), -maxColorShift, maxColorShift) : 0f;

        float cx = (xInset + xEnd) * 0.5f;
        float cy = (yStart + yBottom) * 0.5f;
        float rx = MathF.Max(1f, (xEnd - xInset) * 0.5f);
        float ry = MathF.Max(1f, (yBottom - yStart) * 0.5f);

        for (int ly = yStart; ly < yBottom; ly++)
        {
            int fy = box.Y1 + ly;
            if ((uint)fy >= (uint)frameH) continue;
            float dy = (ly - cy) / ry;
            for (int lx = xInset; lx < xEnd; lx++)
            {
                int fx = box.X1 + lx;
                if ((uint)fx >= (uint)frameW) continue;
                float dx = (lx - cx) / rx;
                float r2 = dx * dx + dy * dy;
                if (r2 >= 1.0f) continue;

                // Smooth raised-cosine feather from core (r <= 0.60) to edge (r = 1.0)
                float dist = MathF.Sqrt(r2);
                float alpha;
                if (dist <= 0.60f) alpha = 1.0f;
                else
                {
                    float t = (dist - 0.60f) / 0.40f;
                    alpha = 0.5f + 0.5f * MathF.Cos(MathF.PI * t);
                }

                // Soft vertical fade-in at top boundary so nose/upper cheeks never show a horizontal line
                if (ly - yStart < bh * 0.08f)
                {
                    float tv = (ly - yStart) / MathF.Max(1f, bh * 0.08f);
                    alpha *= 0.5f - 0.5f * MathF.Cos(MathF.PI * tv);
                }

                if (alpha <= 1e-4f) continue;
                float invA = 1f - alpha;
                int fOff = (fy * frameW + fx) * 3;
                int pOff = (ly * bw + lx) * 3;
                float pr = Math.Clamp(predFaceRgb[pOff] + adjR, 0f, 255f);
                float pg = Math.Clamp(predFaceRgb[pOff + 1] + adjG, 0f, 255f);
                float pb = Math.Clamp(predFaceRgb[pOff + 2] + adjB, 0f, 255f);

                dstFrameRgb[fOff] = (byte)MathF.Round(dstFrameRgb[fOff] * invA + pr * alpha);
                dstFrameRgb[fOff + 1] = (byte)MathF.Round(dstFrameRgb[fOff + 1] * invA + pg * alpha);
                dstFrameRgb[fOff + 2] = (byte)MathF.Round(dstFrameRgb[fOff + 2] * invA + pb * alpha);
            }
        }
    }

    private static MuseTalkFaceBox ClampBox(MuseTalkFaceBox b, int fw, int fh, float extraChinRatio)
    {
        int extra = (int)MathF.Round(b.Height * extraChinRatio);
        return ClampRawBox(b.X1, b.Y1, b.X2, b.Y2 + extra, fw, fh);
    }

    private static MuseTalkFaceBox ClampRawBox(int x1, int y1, int x2, int y2, int fw, int fh)
    {
        int bw = Math.Clamp(x2 - x1, 16, fw);
        int bh = Math.Clamp(y2 - y1, 16, fh);
        int cx1 = Math.Clamp(x1, 0, Math.Max(0, fw - bw));
        int cy1 = Math.Clamp(y1, 0, Math.Max(0, fh - bh));
        return new MuseTalkFaceBox(cx1, cy1, cx1 + bw, cy1 + bh);
    }

    private static (byte[] Gray, int W, int H) ExtractUpperFaceTemplate2x(byte[] rgb, int fw, int fh, MuseTalkFaceBox b)
    {
        int th = Math.Max(8, (int)(b.Height * 0.45f) / 2);
        int tw = Math.Max(8, b.Width / 2);
        var gray = new byte[tw * th];
        for (int y = 0; y < th; y++)
        {
            int sy = Math.Clamp(b.Y1 + y * 2, 0, fh - 1);
            for (int x = 0; x < tw; x++)
            {
                int sx = Math.Clamp(b.X1 + x * 2, 0, fw - 1);
                int off = (sy * fw + sx) * 3;
                gray[y * tw + x] = (byte)((rgb[off] * 77 + rgb[off + 1] * 150 + rgb[off + 2] * 29) >> 8);
            }
        }
        return (gray, tw, th);
    }

    private static (int Dx, int Dy) TrackShiftNcc2x(byte[] rgb, int fw, int fh, MuseTalkFaceBox b, byte[] tpl, int tw, int th, int radiusPx)
    {
        int rad2 = Math.Max(1, radiusPx / 2);
        double bestScore = double.NegativeInfinity;
        int bestDx = 0, bestDy = 0;
        double tplMean = 0;
        for (int i = 0; i < tpl.Length; i++) tplMean += tpl[i];
        tplMean /= tpl.Length;

        for (int dy2 = -rad2; dy2 <= rad2; dy2++)
        {
            for (int dx2 = -rad2; dx2 <= rad2; dx2++)
            {
                int bx = b.X1 + dx2 * 2;
                int by = b.Y1 + dy2 * 2;
                if (bx < 0 || by < 0 || bx + tw * 2 >= fw || by + th * 2 >= fh) continue;
                double num = 0, dT = 0, dI = 0;
                for (int y = 0; y < th; y += 2)
                {
                    int sy = by + y * 2;
                    for (int x = 0; x < tw; x += 2)
                    {
                        int sx = bx + x * 2;
                        int off = (sy * fw + sx) * 3;
                        double v = (rgb[off] * 77 + rgb[off + 1] * 150 + rgb[off + 2] * 29) >> 8;
                        double dt = tpl[y * tw + x] - tplMean;
                        double di = v - tplMean;
                        num += dt * di;
                        dT += dt * dt;
                        dI += di * di;
                    }
                }
                double denom = Math.Sqrt(Math.Max(1e-6, dT * dI));
                double score = num / denom;
                if (score > bestScore) { bestScore = score; bestDx = dx2 * 2; bestDy = dy2 * 2; }
            }
        }
        return (bestDx, bestDy);
    }

    private static byte[] ResizeRegionBilinear(byte[] src, int sw, int sh, MuseTalkFaceBox b, int dw, int dh)
    {
        var dst = new byte[dw * dh * 3];
        float xScale = b.Width / (float)dw;
        float yScale = b.Height / (float)dh;
        Parallel.For(0, dh, y =>
        {
            float sy = Math.Clamp(b.Y1 + (y + 0.5f) * yScale - 0.5f, 0f, sh - 1f);
            int y0 = (int)sy; int y1 = Math.Min(y0 + 1, sh - 1); float wy = sy - y0;
            for (int x = 0; x < dw; x++)
            {
                float sx = Math.Clamp(b.X1 + (x + 0.5f) * xScale - 0.5f, 0f, sw - 1f);
                int x0 = (int)sx; int x1 = Math.Min(x0 + 1, sw - 1); float wx = sx - x0;
                int o00 = (y0 * sw + x0) * 3, o01 = (y0 * sw + x1) * 3;
                int o10 = (y1 * sw + x0) * 3, o11 = (y1 * sw + x1) * 3;
                int dOff = (y * dw + x) * 3;
                for (int c = 0; c < 3; c++)
                {
                    float v0 = src[o00 + c] + (src[o01 + c] - src[o00 + c]) * wx;
                    float v1 = src[o10 + c] + (src[o11 + c] - src[o10 + c]) * wx;
                    dst[dOff + c] = (byte)MathF.Round(v0 + (v1 - v0) * wy);
                }
            }
        });
        return dst;
    }

    private static byte[] ResizeRgbBilinear(byte[] src, int sw, int sh, int dw, int dh)
        => ResizeRegionBilinear(src, sw, sh, new MuseTalkFaceBox(0, 0, sw, sh), dw, dh);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _unet.Dispose();
        _vae.Dispose();
        _audioEncoder.Dispose();
    }
}
