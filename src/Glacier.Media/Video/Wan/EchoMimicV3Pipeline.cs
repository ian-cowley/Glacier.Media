namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Inference.Diagnostics;
using Glacier.Media.Audio.Wav2Vec2;
using Glacier.Media.Image.Flux;

/// <summary>
/// Model paths and generation settings for Pure .NET 10 <see cref="EchoMimicV3Pipeline"/>.
/// </summary>
public sealed record EchoMimicV3Options
{
    public required string TransformerPath { get; init; }
    public required string VaePath { get; init; }
    public required string ClipVisionPath { get; init; }
    public required string Umt5GgufPath { get; init; }
    public required string Wav2Vec2Path { get; init; }

    public int Fps { get; init; } = 25;
    /// <summary>Maximum frames per sliding-window diffusion chunk (aligned to <c>1 + 4k</c>).</summary>
    public int MaxFramesPerChunk { get; init; } = 81;
    /// <summary>Temporal overlap frames between consecutive sliding-window chunks (aligned to <c>1 + 4k</c>; default <c>9</c> = 3 anchor latent frames).</summary>
    public int OverlapFrames { get; init; } = 9;
    public int NumInferenceSteps { get; init; } = 8;
    public float Shift { get; init; } = 5.0f;
    public float AudioGuidanceScale { get; init; } = 3.0f;
    /// <summary>Fraction of final denoising steps that skip the unconditional CFG branch (e.g., <c>0.25</c> skips last 25% of steps).</summary>
    public float CfgSkipRatio { get; init; } = 0.25f;
    public float AudioScale { get; init; } = 1.0f;
    public int Seed { get; init; } = 43;
    /// <summary>Opt-in TeaCache (recommended only for 20+ step non-distilled schedules; disabled by default for 8-step Flash-Pro).</summary>
    public bool EnableTeaCache { get; init; } = false;
    public double TeaCacheThreshold { get; init; } = 0.12;
    public int TeaCacheSkipStartSteps { get; init; } = 3;
    public int RiflexK { get; init; } = 6;
    public bool UseEulerSampler { get; init; } = false;
    public bool LoudnessNormalizeAudio { get; init; } = true;
    /// <summary>Extra silent tail seconds appended after audio end for natural mouth-close settle.</summary>
    public float TailSilenceSeconds { get; init; } = 0.16f;
    /// <summary>Maximum latent tile edge for <see cref="Wan3DVaeDecoder"/> (default <c>28</c> = 224×224 px tiles, optimal for FP16 Tensor Cores).</summary>
    public int VaeDecoderMaxTileLatentSize { get; init; } = 28;
    public MediaDevicePreference DevicePreference { get; init; } = MediaDevicePreference.Auto;
}

/// <summary>
/// Speaker track with normalized bounding region <c>[0, 1]</c> for multi-speaker wide shots.
/// </summary>
public sealed record SpeakerAudioTrack(
    string WavPath,
    float X0Norm,
    float Y0Norm,
    float X1Norm,
    float Y1Norm,
    float FeatherNorm = 0.06f);

/// <summary>
/// Generated RGB24 video clip plus detailed stage timings and diagnostics.
/// </summary>
public sealed record EchoMimicV3Result(
    List<byte[]> FramesRgb24,
    int Width,
    int Height,
    int Fps,
    long Wav2Vec2Ms,
    long ClipMs,
    long Umt5Ms,
    long VaeEncodeMs,
    long DitTotalMs,
    long VaeDecodeMs,
    int TeaCacheSkips,
    string ActiveBackend,
    ulong DitWeightVramBytes);

/// <summary>
/// Pure .NET 10 Native AOT end-to-end audio-driven full-actor video diffusion pipeline
/// (<c>EchoMimicV3-Flash-Pro</c>). Generates full-duration talking-actor performances with
/// sliding-window temporal chunking, CFG tail skipping, TeaCache, GPU VAE encode/decode,
/// and optional spatially-masked multi-speaker wide-shot conditioning.
/// </summary>
public static class EchoMimicV3Pipeline
{
    public static EchoMimicV3Result Generate(
        EchoMimicV3Options opts,
        byte[] refImageRgb24,
        int width,
        int height,
        string audioWavPath,
        string prompt,
        Action<string>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(opts);
        ArgumentNullException.ThrowIfNull(refImageRgb24);
        ValidateDimensions(width, height);

        var sw = Stopwatch.StartNew();

        // 1. Load full audio & compute exact target frame count (+ short tail settle)
        float[] pcm = Wav2Vec2Encoder.LoadWav16kMono(audioWavPath);
        if (opts.LoudnessNormalizeAudio)
            pcm = Wav2Vec2Encoder.LoudnessNormalize(pcm, Wav2Vec2Encoder.SampleRate, -23.0f);

        double durationSec = (double)pcm.Length / Wav2Vec2Encoder.SampleRate + Math.Max(0f, opts.TailSilenceSeconds);
        int targetFrames = Math.Max(1, (int)Math.Ceiling(durationSec * opts.Fps));
        int totalAlignedFrames = AlignUp4kPlus1(targetFrames);

        int paddedSamples = Math.Max(pcm.Length, (int)Math.Round((double)totalAlignedFrames / opts.Fps * Wav2Vec2Encoder.SampleRate));
        if (pcm.Length != paddedSamples)
            Array.Resize(ref pcm, paddedSamples);

        progress?.Invoke($"[EchoMimicV3] {width}x{height}, full target={targetFrames} frames ({targetFrames / (double)opts.Fps:F2}s, aligned={totalAlignedFrames}) @ {opts.Fps} fps, {opts.NumInferenceSteps} steps");

        // 2. Wav2Vec2 audio features ONCE for full audio duration
        sw.Restart();
        float[] fullAudioWindows;
        using (var w2v = Wav2Vec2Encoder.Open(opts.Wav2Vec2Path))
        {
            float[] allStates = w2v.EncodeAllLayers(pcm, totalAlignedFrames);
            fullAudioWindows = Wav2Vec2Encoder.BuildAudioWindows(allStates, totalAlignedFrames);
        }
        long wav2vecMs = sw.ElapsedMilliseconds;
        progress?.Invoke($"[EchoMimicV3] Wav2Vec2 done in {wav2vecMs} ms ({totalAlignedFrames} frames)");

        // 3. CLIP ViT-H/14 locked to original reference portrait across all chunks
        sw.Restart();
        float[] clipEmbeds;
        using (var clip = WanClipVisionEncoder.Open(opts.ClipVisionPath))
        {
            clipEmbeds = clip.EncodeImage(refImageRgb24, width, height);
        }
        long clipMs = sw.ElapsedMilliseconds;
        progress?.Invoke($"[EchoMimicV3] CLIP ViT-H/14 done in {clipMs} ms");

        // 4. UMT5-XXL prompt embedding ONCE
        sw.Restart();
        float[] textEmbeds;
        using (var umt5 = FluxT5Encoder.Open(opts.Umt5GgufPath))
        {
            textEmbeds = umt5.Encode(prompt, WanAudioDiT.TextLen);
        }
        long umt5Ms = sw.ElapsedMilliseconds;
        progress?.Invoke($"[EchoMimicV3] UMT5-XXL done in {umt5Ms} ms");

        return ExecuteChunkedLoop(
            opts, refImageRgb24, width, height, targetFrames, totalAlignedFrames,
            textEmbeds, clipEmbeds,
            speakerAudioWindows: [fullAudioWindows],
            speakerMasks: null,
            wav2vecMs, clipMs, umt5Ms, progress);
    }

    public static EchoMimicV3Result GenerateMultiSpeaker(
        EchoMimicV3Options opts,
        byte[] refImageRgb24,
        int width,
        int height,
        IReadOnlyList<SpeakerAudioTrack> speakers,
        string prompt,
        Action<string>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(opts);
        ArgumentNullException.ThrowIfNull(refImageRgb24);
        ArgumentNullException.ThrowIfNull(speakers);
        if (speakers.Count == 0)
            throw new ArgumentException("At least one speaker audio track is required.", nameof(speakers));
        ValidateDimensions(width, height);

        var sw = Stopwatch.StartNew();

        // 1. Load all speaker WAVs & find longest track duration
        var pcms = new float[speakers.Count][];
        int maxSamples = 0;
        for (int s = 0; s < speakers.Count; s++)
        {
            float[] pcm = Wav2Vec2Encoder.LoadWav16kMono(speakers[s].WavPath);
            if (opts.LoudnessNormalizeAudio)
                pcm = Wav2Vec2Encoder.LoudnessNormalize(pcm, Wav2Vec2Encoder.SampleRate, -23.0f);
            pcms[s] = pcm;
            if (pcm.Length > maxSamples) maxSamples = pcm.Length;
        }

        double durationSec = (double)maxSamples / Wav2Vec2Encoder.SampleRate + Math.Max(0f, opts.TailSilenceSeconds);
        int targetFrames = Math.Max(1, (int)Math.Ceiling(durationSec * opts.Fps));
        int totalAlignedFrames = AlignUp4kPlus1(targetFrames);
        int paddedSamples = Math.Max(maxSamples, (int)Math.Round((double)totalAlignedFrames / opts.Fps * Wav2Vec2Encoder.SampleRate));

        progress?.Invoke($"[EchoMimicV3-Multi] {width}x{height}, {speakers.Count} speakers, target={targetFrames} frames ({targetFrames / (double)opts.Fps:F2}s, aligned={totalAlignedFrames}) @ {opts.Fps} fps");

        // 2. Encode all speaker tracks with a single Wav2Vec2 model load
        sw.Restart();
        var speakerAudioWindows = new float[speakers.Count][];
        using (var w2v = Wav2Vec2Encoder.Open(opts.Wav2Vec2Path))
        {
            for (int s = 0; s < speakers.Count; s++)
            {
                float[] pcm = pcms[s];
                if (pcm.Length != paddedSamples)
                    Array.Resize(ref pcm, paddedSamples);
                float[] allStates = w2v.EncodeAllLayers(pcm, totalAlignedFrames);
                speakerAudioWindows[s] = Wav2Vec2Encoder.BuildAudioWindows(allStates, totalAlignedFrames);
            }
        }
        long wav2vecMs = sw.ElapsedMilliseconds;
        progress?.Invoke($"[EchoMimicV3-Multi] Wav2Vec2 ({speakers.Count} tracks) done in {wav2vecMs} ms");

        // 3. Build normalized smoothstep feathered spatial masks [tokenH * tokenW]
        int tokenH = (height / 8) / WanAudioDiT.PatchH;
        int tokenW = (width / 8) / WanAudioDiT.PatchW;
        int spatialTokens = tokenH * tokenW;
        var speakerMasks = new float[speakers.Count][];
        for (int s = 0; s < speakers.Count; s++)
        {
            var spk = speakers[s];
            speakerMasks[s] = BuildSpatialMask(tokenH, tokenW, spk.X0Norm, spk.Y0Norm, spk.X1Norm, spk.Y1Norm, spk.FeatherNorm);
        }
        // Prevent double-amplification where masks partially overlap
        for (int p = 0; p < spatialTokens; p++)
        {
            float sum = 0f;
            for (int s = 0; s < speakers.Count; s++) sum += speakerMasks[s][p];
            if (sum > 1.0f)
            {
                float inv = 1.0f / sum;
                for (int s = 0; s < speakers.Count; s++) speakerMasks[s][p] *= inv;
            }
        }

        // 4. CLIP ViT-H/14 locked to hero wide shot across all chunks
        sw.Restart();
        float[] clipEmbeds;
        using (var clip = WanClipVisionEncoder.Open(opts.ClipVisionPath))
        {
            clipEmbeds = clip.EncodeImage(refImageRgb24, width, height);
        }
        long clipMs = sw.ElapsedMilliseconds;
        progress?.Invoke($"[EchoMimicV3-Multi] CLIP ViT-H/14 done in {clipMs} ms");

        // 5. UMT5-XXL prompt embedding ONCE
        sw.Restart();
        float[] textEmbeds;
        using (var umt5 = FluxT5Encoder.Open(opts.Umt5GgufPath))
        {
            textEmbeds = umt5.Encode(prompt, WanAudioDiT.TextLen);
        }
        long umt5Ms = sw.ElapsedMilliseconds;
        progress?.Invoke($"[EchoMimicV3-Multi] UMT5-XXL done in {umt5Ms} ms");

        return ExecuteChunkedLoop(
            opts, refImageRgb24, width, height, targetFrames, totalAlignedFrames,
            textEmbeds, clipEmbeds, speakerAudioWindows, speakerMasks,
            wav2vecMs, clipMs, umt5Ms, progress);
    }

    private static EchoMimicV3Result ExecuteChunkedLoop(
        EchoMimicV3Options opts,
        byte[] refImageRgb24,
        int width,
        int height,
        int targetFrames,
        int totalAlignedFrames,
        float[] textEmbeds,
        float[] clipEmbeds,
        float[][] speakerAudioWindows,
        float[][]? speakerMasks,
        long wav2vecMs,
        long clipMs,
        long umt5Ms,
        Action<string>? progress)
    {
        int chunkMax = AlignDown4kPlus1(Math.Max(5, opts.MaxFramesPerChunk));
        int overlap = totalAlignedFrames <= chunkMax
            ? 0
            : AlignDown4kPlus1(Math.Clamp(opts.OverlapFrames, 5, Math.Min(21, chunkMax - 8)));
        int stride = overlap > 0 ? chunkMax - overlap : chunkMax;

        int latentH = height / 8;
        int latentW = width / 8;
        int hw = latentH * latentW;
        int latFrameFloats = 16 * hw;
        int hwPx = width * height;
        int planarLen = 3 * hwPx;
        int winStride = WanAudioDiT.AudioSeqLenFirst * WanAudioDiT.AudioLayers * WanAudioDiT.AudioChannels;

        bool isMultiSpeaker = speakerMasks != null;
        int spkCount = speakerAudioWindows.Length;

        var allFrames = new List<byte[]>(targetFrames);
        long totalVaeEncMs = 0, totalDitMs = 0, totalVaeDecMs = 0;
        int totalTeaSkips = 0;
        string backend = "Cpu";
        ulong ditWeightBytes = 0;

        int chunkIdx = 0;
        int startFrame = 0;
        while (startFrame < totalAlignedFrames)
        {
            int remaining = totalAlignedFrames - startFrame;
            int chunkLen = remaining <= chunkMax ? AlignUp4kPlus1(remaining) : chunkMax;
            int chunkLatentT = chunkLen == 1 ? 1 : 1 + (chunkLen - 1) / 4;
            int anchorPixelFrames = chunkIdx == 0 ? 1 : overlap;
            int anchorLatentFrames = anchorPixelFrames == 1 ? 1 : 1 + (anchorPixelFrames - 1) / 4;

            progress?.Invoke($"[EchoMimicV3] === Chunk {chunkIdx + 1}: start={startFrame}, len={chunkLen} ({chunkLatentT} latT, anchor={anchorPixelFrames} px / {anchorLatentFrames} lat) ===");

            // Slice per-speaker audio windows for [startFrame, startFrame + chunkLen)
            var condFirst = new float[spkCount][];
            var condLatter = new float[spkCount][];
            var zeroFirst = new float[spkCount][];
            var zeroLatter = new float[spkCount][];
            for (int s = 0; s < spkCount; s++)
            {
                float[] fullWin = speakerAudioWindows[s];
                var chunkWin = new float[chunkLen * winStride];
                int copyFrames = Math.Min(chunkLen, totalAlignedFrames - startFrame);
                Array.Copy(fullWin, startFrame * winStride, chunkWin, 0, copyFrames * winStride);
                if (copyFrames < chunkLen)
                {
                    int lastOff = (copyFrames - 1) * winStride;
                    for (int f = copyFrames; f < chunkLen; f++)
                        Array.Copy(chunkWin, lastOff, chunkWin, f * winStride, winStride);
                }

                var (af, al) = WanAudioDiT.PackAi2vAudio(chunkWin, chunkLen, chunkLatentT);
                condFirst[s] = af;
                condLatter[s] = al;
                zeroFirst[s] = new float[af.Length];
                zeroLatter[s] = new float[al.Length];
            }

            // Encode masked planar video (exact 0.0f for unconditioned future frames!)
            var sw = Stopwatch.StartNew();
            int steadyCap = anchorPixelFrames + 12;
            int encFrameCount = chunkLen <= steadyCap ? chunkLen : steadyCap;
            var maskedPlanar = new List<float[]>(encFrameCount);
            if (chunkIdx == 0)
            {
                maskedPlanar.Add(RgbToPlanarMinus1To1(refImageRgb24, hwPx));
            }
            else
            {
                for (int a = 0; a < anchorPixelFrames; a++)
                    maskedPlanar.Add(RgbToPlanarMinus1To1(allFrames[startFrame + a], hwPx));
            }
            var zeroPlanar = new float[planarLen];
            for (int i = anchorPixelFrames; i < encFrameCount; i++) maskedPlanar.Add(zeroPlanar);

            float[] encodedPrefix;
            int encLatentT;
            using (var vaeEnc = Wan3DVaeEncoder.Open(opts.VaePath, opts.DevicePreference))
            {
                progress?.Invoke($"[EchoMimicV3]   VAE Encode ({encFrameCount}/{chunkLen} causal frames) on {vaeEnc.ActiveBackend} (FP16-MMA={vaeEnc.IsFp16TensorCoreEnabled})...");
                encodedPrefix = vaeEnc.EncodePlanarVideo(maskedPlanar, width, height, out encLatentT, out _, out _);
            }

            var yCond = new float[chunkLatentT * 20 * hw];
            for (int f = 0; f < chunkLatentT; f++)
            {
                int maskBase = f * 20 * hw;
                if (f < anchorLatentFrames) Array.Fill(yCond, 1.0f, maskBase, 4 * hw);
                int srcLat = Math.Min(f, encLatentT - 1);
                Array.Copy(encodedPrefix, srcLat * latFrameFloats, yCond, maskBase + 4 * hw, latFrameFloats);
            }
            long vaeEncMs = sw.ElapsedMilliseconds;
            totalVaeEncMs += vaeEncMs;
            progress?.Invoke($"[EchoMimicV3]   VAE Encode done in {vaeEncMs} ms");

            GC.Collect();
            GC.WaitForPendingFinalizers();

            // FlowUniPC denoising loop (with TeaCache + CFG tail skip)
            int latentCount = chunkLatentT * 16 * hw;
            float[] latents = SampleStandardNormal(latentCount, opts.Seed + chunkIdx * 97);

            var scheduler = new FlowUniPCMultistepScheduler(numTrainTimesteps: 1000, solverOrder: 2, initShift: 1.0f, useBh2: true, lowerOrderFinal: true);
            scheduler.SetTimesteps(opts.NumInferenceSteps, shift: opts.Shift);

            int cfgSkipStartStep = opts.CfgSkipRatio > 0f
                ? Math.Max(1, (int)Math.Ceiling(opts.NumInferenceSteps * (1.0 - Math.Clamp(opts.CfgSkipRatio, 0f, 0.9f))))
                : opts.NumInferenceSteps;

            sw.Restart();
            using (var dit = WanAudioDiT.Open(opts.TransformerPath, opts.DevicePreference))
            {
                backend = dit.ActiveBackend;
                ditWeightBytes = dit.WeightVramBytes;
                dit.ConfigureTeaCache(opts.EnableTeaCache, opts.NumInferenceSteps, opts.TeaCacheThreshold, opts.TeaCacheSkipStartSteps);
                progress?.Invoke($"[EchoMimicV3]   WanAudioDiT on {backend} ({ditWeightBytes / (1024 * 1024)} MiB, cfgSkipFromStep={cfgSkipStartStep + 1})");

                bool useAudioCfg = MathF.Abs(opts.AudioGuidanceScale - 1.0f) > 1e-4f;
                SpeakerAudioCondition[]? condSpks = null;
                SpeakerAudioCondition[]? uncondSpks = null;
                if (isMultiSpeaker)
                {
                    condSpks = new SpeakerAudioCondition[spkCount];
                    uncondSpks = new SpeakerAudioCondition[spkCount];
                    for (int s = 0; s < spkCount; s++)
                    {
                        condSpks[s] = new SpeakerAudioCondition(condFirst[s], condLatter[s], speakerMasks![s]);
                        uncondSpks[s] = new SpeakerAudioCondition(zeroFirst[s], zeroLatter[s], speakerMasks![s]);
                    }
                }

                for (int step = 0; step < opts.NumInferenceSteps; step++)
                {
                    var stepSw = Stopwatch.StartNew();
                    float t = scheduler.Timesteps[step];
                    bool runUncond = useAudioCfg && step < cfgSkipStartStep;

                    float[] predCond = isMultiSpeaker
                        ? dit.ForwardMultiSpeaker(
                            latents, yCond, t, textEmbeds, WanAudioDiT.TextLen, clipEmbeds,
                            condSpks!, chunkLatentT, latentH, latentW,
                            audioScale: opts.AudioScale, isCondPass: true, riflexK: opts.RiflexK)
                        : dit.Forward(
                            latents, yCond, t, textEmbeds, WanAudioDiT.TextLen, clipEmbeds,
                            condFirst[0], condLatter[0], chunkLatentT, latentH, latentW,
                            audioScale: opts.AudioScale, isCondPass: true, riflexK: opts.RiflexK);

                    float[] pred;
                    if (runUncond)
                    {
                        float[] predUn = isMultiSpeaker
                            ? dit.ForwardMultiSpeaker(
                                latents, yCond, t, textEmbeds, WanAudioDiT.TextLen, clipEmbeds,
                                uncondSpks!, chunkLatentT, latentH, latentW,
                                audioScale: opts.AudioScale, isCondPass: false, riflexK: opts.RiflexK)
                            : dit.Forward(
                                latents, yCond, t, textEmbeds, WanAudioDiT.TextLen, clipEmbeds,
                                zeroFirst[0], zeroLatter[0], chunkLatentT, latentH, latentW,
                                audioScale: opts.AudioScale, isCondPass: false, riflexK: opts.RiflexK);

                        pred = new float[latentCount];
                        float g = opts.AudioGuidanceScale;
                        for (int i = 0; i < latentCount; i++)
                            pred[i] = predUn[i] + g * (predCond[i] - predUn[i]);
                    }
                    else
                    {
                        pred = predCond;
                    }

                    latents = scheduler.Step(pred, step, latents, useEuler: opts.UseEulerSampler);
                    dit.AdvanceTeaCacheStep();
                    progress?.Invoke($"[EchoMimicV3]     step {step + 1}/{opts.NumInferenceSteps} (t={t:F1}, cfg={runUncond}) in {stepSw.ElapsedMilliseconds} ms (TeaCache skips={dit.TeaCacheSkipCount})");
                }
                totalTeaSkips += dit.TeaCacheSkipCount;
            }
            long ditMs = sw.ElapsedMilliseconds;
            totalDitMs += ditMs;

            // Decode chunk frames on FP16 Tensor-Core Wan3DVaeDecoder
            sw.Restart();
            List<byte[]> chunkFrames;
            using (var vaeDec = Wan3DVaeDecoder.Open(opts.VaePath, opts.DevicePreference))
            {
                vaeDec.MaxGpuTileLatentSize = opts.VaeDecoderMaxTileLatentSize;
                progress?.Invoke($"[EchoMimicV3]   VAE Decode on {vaeDec.ActiveBackend} (maxTile={vaeDec.MaxGpuTileLatentSize}, FP16-MMA={vaeDec.IsFp16TensorCoreEnabled})...");
                chunkFrames = vaeDec.DecodeVideo(latents, chunkLatentT, chunkLen, latentH, latentW);
            }
            long vaeDecMs = sw.ElapsedMilliseconds;
            totalVaeDecMs += vaeDecMs;
            progress?.Invoke($"[EchoMimicV3]   VAE Decode done in {vaeDecMs} ms ({chunkFrames.Count} frames)");

            // Stitch with smooth linear crossfade over overlapping frames
            if (chunkIdx == 0)
            {
                allFrames.AddRange(chunkFrames);
            }
            else
            {
                int blendCount = Math.Min(overlap, Math.Min(chunkFrames.Count, allFrames.Count - startFrame));
                for (int b = 0; b < blendCount; b++)
                {
                    float alpha = (b + 1f) / (blendCount + 1f);
                    byte[] prev = allFrames[startFrame + b];
                    byte[] curr = chunkFrames[b];
                    byte[] blended = new byte[prev.Length];
                    for (int p = 0; p < prev.Length; p++)
                    {
                        float v = prev[p] * (1f - alpha) + curr[p] * alpha;
                        blended[p] = (byte)Math.Clamp((int)MathF.Round(v), 0, 255);
                    }
                    allFrames[startFrame + b] = blended;
                }
                for (int i = blendCount; i < chunkFrames.Count; i++)
                    allFrames.Add(chunkFrames[i]);
            }

            if (startFrame + chunkLen >= totalAlignedFrames) break;
            startFrame += stride;
            chunkIdx++;
        }

        if (allFrames.Count > targetFrames)
            allFrames.RemoveRange(targetFrames, allFrames.Count - targetFrames);

        return new EchoMimicV3Result(
            allFrames, width, height, opts.Fps,
            wav2vecMs, clipMs, umt5Ms, totalVaeEncMs, totalDitMs, totalVaeDecMs,
            totalTeaSkips, backend, ditWeightBytes);
    }

    internal static float[] BuildSpatialMask(
        int tokenH, int tokenW, float x0, float y0, float x1, float y1, float feather)
    {
        var mask = new float[tokenH * tokenW];
        float f = Math.Max(0f, feather);
        for (int th = 0; th < tokenH; th++)
        {
            float py = (th + 0.5f) / tokenH;
            float my = Smoothstep(y0 - f, y0 + f, py) * (1f - Smoothstep(y1 - f, y1 + f, py));
            for (int tw = 0; tw < tokenW; tw++)
            {
                float px = (tw + 0.5f) / tokenW;
                float mx = Smoothstep(x0 - f, x0 + f, px) * (1f - Smoothstep(x1 - f, x1 + f, px));
                mask[th * tokenW + tw] = mx * my;
            }
        }
        return mask;
    }

    private static float Smoothstep(float e0, float e1, float x)
    {
        if (e1 <= e0) return x >= e0 ? 1f : 0f;
        float t = Math.Clamp((x - e0) / (e1 - e0), 0f, 1f);
        return t * t * (3f - 2f * t);
    }

    private static float[] RgbToPlanarMinus1To1(byte[] rgb, int hwPx)
    {
        var planar = new float[3 * hwPx];
        const float inv255x2 = 2.0f / 255.0f;
        for (int p = 0; p < hwPx; p++)
        {
            planar[p] = rgb[p * 3] * inv255x2 - 1.0f;
            planar[hwPx + p] = rgb[p * 3 + 1] * inv255x2 - 1.0f;
            planar[2 * hwPx + p] = rgb[p * 3 + 2] * inv255x2 - 1.0f;
        }
        return planar;
    }

    private static void ValidateDimensions(int width, int height)
    {
        if (width <= 0 || (width & 15) != 0) throw new ArgumentException("Width must be positive and divisible by 16.", nameof(width));
        if (height <= 0 || (height & 15) != 0) throw new ArgumentException("Height must be positive and divisible by 16.", nameof(height));
    }

    private static int AlignUp4kPlus1(int frames)
        => frames <= 1 ? 1 : 1 + ((frames - 1 + 3) / 4) * 4;

    private static int AlignDown4kPlus1(int frames)
        => frames <= 1 ? 1 : 1 + ((frames - 1) / 4) * 4;

    private static float[] SampleStandardNormal(int count, int seed)
    {
        var rng = new Random(seed);
        var arr = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            arr[i] = (float)(r * Math.Cos(theta));
            if (i + 1 < count) arr[i + 1] = (float)(r * Math.Sin(theta));
        }
        return arr;
    }
}
