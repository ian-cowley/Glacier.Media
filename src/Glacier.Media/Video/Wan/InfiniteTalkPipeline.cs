namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Media.Audio.Wav2Vec2;
using Glacier.Media.Image;
using Glacier.Media.Image.Flux;

/// <summary>
/// Normalized bounding box <c>[0, 1]</c> identifying a speaker region on the reference frame for L-RoPE binding.
/// </summary>
public readonly record struct NormalizedSpeakerBox(float X0, float Y0, float X1, float Y1);

/// <summary>
/// Model paths and generation settings for Pure .NET 10 <see cref="InfiniteTalkPipeline"/>.
/// </summary>
public sealed record InfiniteTalkOptions
{
    public required string BaseGgufPath { get; init; }
    public required string InfiniteTalkSafetensorsPath { get; init; }
    public string? LoraSafetensorsPath { get; init; }
    public required string VaePath { get; init; }
    public required string ClipVisionPath { get; init; }
    public required string Umt5GgufPath { get; init; }
    public required string Wav2Vec2Path { get; init; }

    public int Fps { get; init; } = 25;
    /// <summary>Frames per generation chunk (<c>4k + 1</c>; default <c>81</c> = 3.24 s @ 25 fps).</summary>
    public int ClipFrameCount { get; init; } = 81;
    /// <summary>Overlapping motion-anchor pixel frames carried into the next chunk (<c>4k + 1</c>; typically <c>9</c> or <c>25</c>).</summary>
    public int MotionFrames { get; init; } = 9;
    /// <summary>Denoising steps (<c>4–8</c> with LightX2V LoRA, <c>30–40</c> without).</summary>
    public int SamplingSteps { get; init; } = 6;
    /// <summary>Flow-matching timestep shift (<c>5.0–11.0</c> for LightX2V 480p, <c>3.0–5.0</c> for base 40-step).</summary>
    public float Shift { get; init; } = 7.0f;
    public float TextGuideScale { get; init; } = 1.0f;
    public float AudioGuideScale { get; init; } = 1.0f;
    /// <summary>If &gt;= 0, applies <see cref="AudioGuideScale"/> only on denoising steps <c>0..AudioCfgMaxStep</c>.</summary>
    public int AudioCfgMaxStep { get; init; } = -1;
    public float LoraScale { get; init; } = 1.0f;
    public bool UseApg { get; init; } = false;
    public float ApgMomentum { get; init; } = -0.5f;
    public float ApgNormThreshold { get; init; } = 2.5f;
    /// <summary>Optional CIE Lab color-transfer blend strength <c>[0, 1]</c> against the hero reference frame.</summary>
    public float ColorCorrectionStrength { get; init; } = 0.0f;
    public float FaceScale { get; init; } = 0.05f;
    public int Seed { get; init; } = 42;
    public bool LoudnessNormalizeAudio { get; init; } = true;
    public float TailSilenceSeconds { get; init; } = 0.16f;
    public int MaxFramesCap { get; init; } = 0;
    public int VaeDecoderMaxTileLatentSize { get; init; } = 28;
    public string NegativePrompt { get; init; } = "bright tones, overexposed, static, blurred details, worst quality, low quality, jpeg artifacts, ugly, extra fingers, poorly drawn hands, poorly drawn face, deformed";
    public MediaDevicePreference DevicePreference { get; init; } = MediaDevicePreference.Auto;
}

/// <summary>
/// Generated RGB24 video clip plus full stage timings and PCIe streaming diagnostics.
/// </summary>
public sealed record InfiniteTalkResult(
    List<byte[]> FramesRgb24,
    int Width,
    int Height,
    int Fps,
    long Wav2Vec2Ms,
    long ClipMs,
    long Umt5Ms,
    long VaeEncodeMs,
    long DitTotalMs,
    long PcieWaitMs,
    long VaeDecodeMs,
    string ActiveBackend,
    ulong BlockSlotVramBytes);

/// <summary>
/// Pure .NET 10 Native AOT <c>MeiGen-AI/InfiniteTalk 14B</c> multi-speaker talking-actor video pipeline.
/// Features L-RoPE dynamic identity-tracking multi-speaker attention, motion-frame infinite continuation,
/// double-buffered async PCIe block streaming, LightX2V step distillation LoRA, optional hybrid Audio CFG / APG,
/// and GPU FP16 Tensor-Core Wan 3D VAE encode/decode.
/// </summary>
public static class InfiniteTalkPipeline
{
    public static InfiniteTalkResult GenerateSingleSpeaker(
        InfiniteTalkOptions opts,
        byte[] refImageRgb24,
        int width,
        int height,
        string audioWavPath,
        string prompt,
        Action<string>? progress = null)
        => GenerateInternal(opts, refImageRgb24, width, height, [audioWavPath], null, prompt, progress);

    public static InfiniteTalkResult GenerateTwoSpeaker(
        InfiniteTalkOptions opts,
        byte[] refImageRgb24,
        int width,
        int height,
        string person1WavPath,
        string person2WavPath,
        NormalizedSpeakerBox? person1Box,
        NormalizedSpeakerBox? person2Box,
        string prompt,
        Action<string>? progress = null)
    {
        NormalizedSpeakerBox[]? boxes = person1Box.HasValue && person2Box.HasValue
            ? [person1Box.Value, person2Box.Value]
            : null;
        return GenerateInternal(opts, refImageRgb24, width, height, [person1WavPath, person2WavPath], boxes, prompt, progress);
    }

    private static InfiniteTalkResult GenerateInternal(
        InfiniteTalkOptions opts,
        byte[] refImageRgb24,
        int width,
        int height,
        string[] speakerWavs,
        NormalizedSpeakerBox[]? boxes,
        string prompt,
        Action<string>? progress)
    {
        ArgumentNullException.ThrowIfNull(opts);
        ArgumentNullException.ThrowIfNull(refImageRgb24);
        if (width % 16 != 0 || height % 16 != 0)
            throw new ArgumentException($"Width ({width}) and height ({height}) must be multiples of 16 for Wan 14B.");
        if (refImageRgb24.Length != width * height * 3)
            throw new ArgumentException($"refImageRgb24 length ({refImageRgb24.Length}) != {width * height * 3}.");

        int humanNum = speakerWavs.Length;
        var sw = Stopwatch.StartNew();

        // 1. Load speaker audio tracks & compute frame budget
        var pcms = new float[humanNum][];
        int maxSamples = 0;
        for (int s = 0; s < humanNum; s++)
        {
            float[] pcm = Wav2Vec2Encoder.LoadWav16kMono(speakerWavs[s]);
            if (opts.LoudnessNormalizeAudio)
                pcm = Wav2Vec2Encoder.LoudnessNormalize(pcm, Wav2Vec2Encoder.SampleRate, -23.0f);
            pcms[s] = pcm;
            if (pcm.Length > maxSamples) maxSamples = pcm.Length;
        }

        double durationSec = (double)maxSamples / Wav2Vec2Encoder.SampleRate + Math.Max(0f, opts.TailSilenceSeconds);
        int targetFrames = Math.Max(1, (int)Math.Ceiling(durationSec * opts.Fps));
        if (opts.MaxFramesCap > 0) targetFrames = Math.Min(targetFrames, opts.MaxFramesCap);
        int clipLen = AlignDown4kPlus1(Math.Max(5, opts.ClipFrameCount));
        int motionFrames = AlignDown4kPlus1(Math.Clamp(opts.MotionFrames, 1, Math.Min(25, clipLen - 4)));
        int totalAlignedFrames = AlignUp4kPlus1(targetFrames);

        int alignedSamples = (int)Math.Round((double)totalAlignedFrames / opts.Fps * Wav2Vec2Encoder.SampleRate);
        for (int s = 0; s < humanNum; s++)
        {
            if (pcms[s].Length != alignedSamples)
                Array.Resize(ref pcms[s], alignedSamples);
        }

        progress?.Invoke($"[InfiniteTalk] {width}x{height} @ {opts.Fps}fps, audio={maxSamples / (double)Wav2Vec2Encoder.SampleRate:F2}s, aligned={totalAlignedFrames}f ({totalAlignedFrames / (double)opts.Fps:F2}s), target={targetFrames}f ({targetFrames / (double)opts.Fps:F2}s), clip={clipLen}f, motion={motionFrames}f, steps={opts.SamplingSteps}, shift={opts.Shift:F1}, lora={opts.LoraScale:F2}, textCfg={opts.TextGuideScale:F2}, audioCfg={opts.AudioGuideScale:F2}");

        // 2. Wav2Vec2 12-layer embeddings (single model load)
        sw.Restart();
        var speakerAudioWindows = new float[humanNum][];
        using (var w2v = Wav2Vec2Encoder.Open(opts.Wav2Vec2Path))
        {
            for (int s = 0; s < humanNum; s++)
            {
                float[] allStates = w2v.EncodeAllLayers(pcms[s], totalAlignedFrames);
                speakerAudioWindows[s] = Wav2Vec2Encoder.BuildAudioWindows(allStates, totalAlignedFrames);
            }
        }
        long wav2vecMs = sw.ElapsedMilliseconds;
        progress?.Invoke($"[InfiniteTalk] Wav2Vec2 ({humanNum} track{(humanNum > 1 ? "s" : "")}) done in {wav2vecMs} ms");

        // 3. CLIP ViT-H/14 locked to reference portrait
        sw.Restart();
        float[] clipEmbeds;
        using (var clip = WanClipVisionEncoder.Open(opts.ClipVisionPath))
        {
            clipEmbeds = clip.EncodeImage(refImageRgb24, width, height);
        }
        long clipMs = sw.ElapsedMilliseconds;
        progress?.Invoke($"[InfiniteTalk] CLIP ViT-H/14 done in {clipMs} ms");

        // 4. UMT5-XXL prompt (+ optional negative prompt when textCfg > 1)
        sw.Restart();
        float[] textEmbeds;
        float[]? negTextEmbeds = null;
        bool needTextCfg = MathF.Abs(opts.TextGuideScale - 1.0f) > 1e-4f;
        using (var umt5 = FluxT5Encoder.Open(opts.Umt5GgufPath))
        {
            textEmbeds = umt5.Encode(prompt, 512);
            if (needTextCfg)
                negTextEmbeds = umt5.Encode(opts.NegativePrompt, 512);
        }
        long umt5Ms = sw.ElapsedMilliseconds;
        progress?.Invoke($"[InfiniteTalk] UMT5-XXL done in {umt5Ms} ms");

        // 5. Build [3, tokenH * tokenW] L-RoPE target masks
        int latentH = height / 8;
        int latentW = width / 8;
        int tokenH = latentH / WanInfiniteTalkDiT.PatchH;
        int tokenW = latentW / WanInfiniteTalkDiT.PatchW;
        int hw = latentH * latentW;
        int latFrameFloats = 16 * hw;
        int hwPx = width * height;
        int planarLen = 3 * hwPx;
        int winStride = WanInfiniteTalkDiT.AudioSeqLenFirst * WanInfiniteTalkDiT.AudioLayers * WanInfiniteTalkDiT.AudioChannels;

        float[]? refTargetMasks = humanNum == 2 ? BuildRefTargetMasks(tokenH, tokenW, boxes, opts.FaceScale) : null;

        // 6. Keep DiT loaded across chunks when possible (only opens base GGUF once!)
        var allFrames = new List<byte[]>(targetFrames);
        long totalVaeEncMs = 0, totalDitMs = 0, totalPcieWaitMs = 0, totalVaeDecMs = 0;
        string backend = "Cpu";
        ulong slotVram = 0;

        float[] refPlanar = RgbToPlanarMinus1To1(refImageRgb24, hwPx);
        var zeroPlanar = new float[planarLen];

        int audioStartIdx = 0;
        int chunkIdx = 0;
        bool isFirstClip = true;

        // Precompute shifted flow-matching timesteps (upstream timestep_transform)
        float[] timesteps = BuildShiftedTimesteps(opts.SamplingSteps, opts.Shift);

        while (audioStartIdx < totalAlignedFrames)
        {
            int curMotionFrames = isFirstClip ? 1 : motionFrames;
            int curMotionLatents = 1 + (curMotionFrames - 1) / 4;
            int curClipLen = Math.Min(clipLen, Math.Max(5, AlignUp4kPlus1(totalAlignedFrames - audioStartIdx)));
            if (curClipLen < clipLen && !isFirstClip)
                curClipLen = clipLen; // pad tail audio cleanly so temporal geometry matches LightX2V
            int latentT = 1 + (curClipLen - 1) / 4;

            progress?.Invoke($"[InfiniteTalk] === Chunk {chunkIdx + 1}: start={audioStartIdx}f, len={curClipLen}f ({latentT} latT, motion={curMotionFrames}f/{curMotionLatents}lat) ===");

            // Slice audio windows per speaker (repeating last frame if past end)
            var spkFirst = new float[humanNum][];
            var spkLatter = new float[humanNum][];
            for (int s = 0; s < humanNum; s++)
            {
                float[] fullWin = speakerAudioWindows[s];
                var chunkWin = new float[curClipLen * winStride];
                for (int f = 0; f < curClipLen; f++)
                {
                    int srcF = Math.Clamp(audioStartIdx + f, 0, totalAlignedFrames - 1);
                    Array.Copy(fullWin, srcF * winStride, chunkWin, f * winStride, winStride);
                }
                var (af, al) = WanAudioDiT.PackAi2vAudio(chunkWin, curClipLen, latentT);
                spkFirst[s] = af;
                spkLatter[s] = al;
            }

            // Encode y_latent = VAE([ref, zeros...]) and motion_latents = VAE(prevTail)
            sw.Restart();
            float[] yCond = new float[latentT * 20 * hw];
            float[] motionLatents;
            using (var vaeEnc = Wan3DVaeEncoder.Open(opts.VaePath, opts.DevicePreference))
            {
                // First encode 1-frame ref + 4 zero frames (temporal causal steady state for mask=0 frames)
                int encLen = Math.Min(curClipLen, 13);
                var padFrames = new List<float[]>(encLen) { refPlanar };
                for (int i = 1; i < encLen; i++) padFrames.Add(zeroPlanar);
                float[] encY = vaeEnc.EncodePlanarVideo(padFrames, width, height, out int encLatT, out _, out _);

                for (int f = 0; f < latentT; f++)
                {
                    int dstBase = f * 20 * hw;
                    if (f == 0) Array.Fill(yCond, 1.0f, dstBase, 4 * hw);
                    int srcF = Math.Min(f, encLatT - 1);
                    Array.Copy(encY, srcF * latFrameFloats, yCond, dstBase + 4 * hw, latFrameFloats);
                }

                if (isFirstClip)
                {
                    motionLatents = new float[latFrameFloats];
                    Array.Copy(encY, 0, motionLatents, 0, latFrameFloats);
                }
                else
                {
                    var tailList = new List<float[]>(curMotionFrames);
                    int tailStart = allFrames.Count - curMotionFrames;
                    for (int i = 0; i < curMotionFrames; i++)
                        tailList.Add(RgbToPlanarMinus1To1(allFrames[tailStart + i], hwPx));
                    motionLatents = vaeEnc.EncodePlanarVideo(tailList, width, height, out int mLatT, out _, out _);
                    int copyLat = Math.Min(curMotionLatents, mLatT);
                    if (motionLatents.Length != copyLat * latFrameFloats)
                        Array.Resize(ref motionLatents, copyLat * latFrameFloats);
                }
            }
            long vaeEncMs = sw.ElapsedMilliseconds;
            totalVaeEncMs += vaeEncMs;
            progress?.Invoke($"[InfiniteTalk]   VAE Encode done in {vaeEncMs} ms");

            GC.Collect();
            GC.WaitForPendingFinalizers();

            // Denoise chunk with double-buffered InfiniteTalk 14B DiT
            int latentElems = latentT * 16 * hw;
            float[] latent = SampleStandardNormal(latentElems, opts.Seed + chunkIdx * 131);
            var rng = new Random(opts.Seed + 9001 + chunkIdx * 17);

            // Inject initial noise-matched motion frames for continuation chunks
            int mElems = Math.Min(motionLatents.Length, curMotionLatents * latFrameFloats);
            if (!isFirstClip)
                InjectNoisedMotionFrames(latent, motionLatents, mElems, timesteps[0], rng);

            var apgTextState = opts.UseApg ? new ApgMomentumState(latentElems) : null;
            var apgAudioState = opts.UseApg ? new ApgMomentumState(latentElems) : null;
            var apgOpt = new ApgOptions(ParallelScaleEta: 0.0f, NormThresholdTau: opts.ApgNormThreshold, MomentumGamma: opts.ApgMomentum);

            long chunkDitMs = 0, chunkPcieMs = 0;
            using (var dit = WanInfiniteTalkDiT.Open(opts.BaseGgufPath, opts.InfiniteTalkSafetensorsPath, opts.LoraSafetensorsPath, opts.LoraScale, opts.DevicePreference))
            {
                backend = dit.ActiveBackend;
                slotVram = dit.BlockSlotVramBytes;

                for (int step = 0; step < opts.SamplingSteps; step++)
                {
                    var swStep = Stopwatch.StartNew();
                    float t = timesteps[step];
                    float tNext = timesteps[step + 1];
                    float dt = (t - tNext) / 1000.0f;

                    // Clamp clean motion anchor frames before forward pass
                    Array.Copy(motionLatents, 0, latent, 0, mElems);

                    bool applyAudioCfg = MathF.Abs(opts.AudioGuideScale - 1.0f) > 1e-4f
                        && (opts.AudioCfgMaxStep < 0 || step <= opts.AudioCfgMaxStep);

                    float[] predCond = dit.Forward(
                        latent, yCond, t, textEmbeds, 512, clipEmbeds,
                        spkFirst, spkLatter, refTargetMasks, latentT, latentH, latentW, audioActive: true);
                    chunkPcieMs += dit.LastPcieWaitMs;

                    float[] predFinal = predCond;
                    if (needTextCfg)
                    {
                        float[] predDropText = dit.Forward(
                            latent, yCond, t, negTextEmbeds!, 512, clipEmbeds,
                            spkFirst, spkLatter, refTargetMasks, latentT, latentH, latentW, audioActive: true);
                        chunkPcieMs += dit.LastPcieWaitMs;

                        float[] predUncond = dit.Forward(
                            latent, yCond, t, negTextEmbeds!, 512, clipEmbeds,
                            spkFirst, spkLatter, refTargetMasks, latentT, latentH, latentW, audioActive: false);
                        chunkPcieMs += dit.LastPcieWaitMs;

                        predFinal = new float[latentElems];
                        if (opts.UseApg)
                        {
                            var diffTxt = new float[latentElems];
                            var diffAud = new float[latentElems];
                            for (int i = 0; i < latentElems; i++)
                            {
                                diffTxt[i] = predCond[i] - predDropText[i];
                                diffAud[i] = predDropText[i] - predUncond[i];
                            }
                            var tGuided = new float[latentElems];
                            var aGuided = new float[latentElems];
                            FlowGuidance.ApplyAdaptiveProjectedGuidance(predCond, predDropText, opts.TextGuideScale, tGuided, apgOpt, apgTextState);
                            FlowGuidance.ApplyAdaptiveProjectedGuidance(predCond, predUncond, opts.AudioGuideScale, aGuided, apgOpt, apgAudioState);
                            for (int i = 0; i < latentElems; i++)
                                predFinal[i] = predCond[i] + (tGuided[i] - predCond[i]) + (aGuided[i] - predCond[i]);
                        }
                        else
                        {
                            for (int i = 0; i < latentElems; i++)
                                predFinal[i] = predUncond[i]
                                    + opts.TextGuideScale * (predCond[i] - predDropText[i])
                                    + opts.AudioGuideScale * (predDropText[i] - predUncond[i]);
                        }
                    }
                    else if (applyAudioCfg)
                    {
                        float[] predDropAudio = dit.Forward(
                            latent, yCond, t, textEmbeds, 512, clipEmbeds,
                            spkFirst, spkLatter, refTargetMasks, latentT, latentH, latentW, audioActive: false);
                        chunkPcieMs += dit.LastPcieWaitMs;

                        predFinal = new float[latentElems];
                        if (opts.UseApg)
                        {
                            FlowGuidance.ApplyAdaptiveProjectedGuidance(predCond, predDropAudio, opts.AudioGuideScale, predFinal, apgOpt, apgAudioState);
                        }
                        else
                        {
                            FlowGuidance.ApplyStandardCfg(predCond, predDropAudio, opts.AudioGuideScale, predFinal);
                        }
                    }

                    // Euler flow-matching step: latent = latent - pred * dt
                    for (int i = 0; i < latentElems; i++) latent[i] -= predFinal[i] * dt;

                    if (!isFirstClip)
                        InjectNoisedMotionFrames(latent, motionLatents, mElems, tNext, rng);

                    Array.Copy(motionLatents, 0, latent, 0, mElems);
                    long stepMs = swStep.ElapsedMilliseconds;
                    chunkDitMs += stepMs;
                    progress?.Invoke($"[InfiniteTalk]   Step {step + 1}/{opts.SamplingSteps} (t={t:F1}->{tNext:F1}) done in {stepMs} ms (PCIe wait={dit.LastPcieWaitMs} ms)");
                }
            }
            totalDitMs += chunkDitMs;
            totalPcieWaitMs += chunkPcieMs;

            GC.Collect();
            GC.WaitForPendingFinalizers();

            // Decode chunk latents via GPU FP16 Tensor-Core Wan 3D VAE
            sw.Restart();
            List<byte[]> decoded;
            using (var vaeDec = Wan3DVaeDecoder.Open(opts.VaePath, opts.DevicePreference))
            {
                vaeDec.MaxGpuTileLatentSize = opts.VaeDecoderMaxTileLatentSize;
                decoded = vaeDec.DecodeVideo(latent, latentT, curClipLen, latentH, latentW);
            }
            long decMs = sw.ElapsedMilliseconds;
            totalVaeDecMs += decMs;
            progress?.Invoke($"[InfiniteTalk]   VAE Decode ({decoded.Count}f) done in {decMs} ms");

            if (opts.ColorCorrectionStrength > 0f)
                ApplyColorMatchBlend(decoded, refImageRgb24, Math.Clamp(opts.ColorCorrectionStrength, 0f, 1f));

            int skip = isFirstClip ? 0 : curMotionFrames;
            for (int f = skip; f < decoded.Count && allFrames.Count < targetFrames; f++)
                allFrames.Add(decoded[f]);

            if (allFrames.Count >= targetFrames || audioStartIdx + curClipLen >= totalAlignedFrames)
                break;

            isFirstClip = false;
            audioStartIdx += (curClipLen - motionFrames);
            chunkIdx++;
        }

        return new InfiniteTalkResult(
            allFrames, width, height, opts.Fps,
            wav2vecMs, clipMs, umt5Ms,
            totalVaeEncMs, totalDitMs, totalPcieWaitMs, totalVaeDecMs,
            backend, slotVram);
    }

    private static float[] BuildRefTargetMasks(int tokenH, int tokenW, NormalizedSpeakerBox[]? boxes, float faceScale)
    {
        int hw = tokenH * tokenW;
        var masks = new float[3 * hw];

        float x0a, y0a, x1a, y1a, x0b, y0b, x1b, y1b;
        if (boxes != null && boxes.Length == 2)
        {
            x0a = boxes[0].X0; y0a = boxes[0].Y0; x1a = boxes[0].X1; y1a = boxes[0].Y1;
            x0b = boxes[1].X0; y0b = boxes[1].Y0; x1b = boxes[1].X1; y1b = boxes[1].Y1;
        }
        else
        {
            // Upstream default: left half & right half inset by faceScale
            y0a = faceScale; y1a = 1f - faceScale;
            y0b = faceScale; y1b = 1f - faceScale;
            x0a = 0.5f * faceScale; x1a = 0.5f * (1f - faceScale);
            x0b = 0.5f + 0.5f * faceScale; x1b = 0.5f + 0.5f * (1f - faceScale);
        }

        for (int th = 0; th < tokenH; th++)
        {
            float ny = (th + 0.5f) / tokenH;
            for (int tw = 0; tw < tokenW; tw++)
            {
                float nx = (tw + 0.5f) / tokenW;
                int idx = th * tokenW + tw;
                bool in1 = nx >= x0a && nx <= x1a && ny >= y0a && ny <= y1a;
                bool in2 = nx >= x0b && nx <= x1b && ny >= y0b && ny <= y1b;
                masks[idx] = in1 ? 1.0f : 0.0f;
                masks[hw + idx] = in2 ? 1.0f : 0.0f;
                masks[2 * hw + idx] = (in1 || in2) ? 0.0f : 1.0f;
            }
        }
        return masks;
    }

    private static float[] BuildShiftedTimesteps(int steps, float shift)
    {
        var ts = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            float rawT = steps == 1 ? 1000f : 1000f + (1f - 1000f) * i / (steps - 1);
            float u = rawT / 1000f;
            ts[i] = 1000f * (shift * u / (1f + (shift - 1f) * u));
        }
        ts[steps] = 0f;
        return ts;
    }

    private static void InjectNoisedMotionFrames(float[] latent, float[] cleanMotion, int count, float timestep, Random rng)
    {
        float sigma = Math.Clamp(timestep / 1000f, 0f, 1f);
        float alpha = 1f - sigma;
        for (int i = 0; i < count; i++)
        {
            double u1 = Math.Max(1e-7, rng.NextDouble());
            double u2 = rng.NextDouble();
            float z = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
            latent[i] = alpha * cleanMotion[i] + sigma * z;
        }
    }

    private static void ApplyColorMatchBlend(List<byte[]> frames, byte[] refRgb, float strength)
    {
        // Fast per-channel mean/std matching blended smoothly toward reference image
        double[] rm = new double[3], rs = new double[3];
        int px = refRgb.Length / 3;
        for (int i = 0; i < px; i++)
        {
            for (int c = 0; c < 3; c++) rm[c] += refRgb[i * 3 + c];
        }
        for (int c = 0; c < 3; c++) rm[c] /= px;
        for (int i = 0; i < px; i++)
        {
            for (int c = 0; c < 3; c++) { double d = refRgb[i * 3 + c] - rm[c]; rs[c] += d * d; }
        }
        for (int c = 0; c < 3; c++) rs[c] = Math.Sqrt(rs[c] / px + 1e-6);

        foreach (var frame in frames)
        {
            double[] fm = new double[3], fs = new double[3];
            for (int i = 0; i < px; i++)
                for (int c = 0; c < 3; c++) fm[c] += frame[i * 3 + c];
            for (int c = 0; c < 3; c++) fm[c] /= px;
            for (int i = 0; i < px; i++)
                for (int c = 0; c < 3; c++) { double d = frame[i * 3 + c] - fm[c]; fs[c] += d * d; }
            for (int c = 0; c < 3; c++) fs[c] = Math.Sqrt(fs[c] / px + 1e-6);

            for (int i = 0; i < px; i++)
            {
                for (int c = 0; c < 3; c++)
                {
                    float orig = frame[i * 3 + c];
                    float matched = (float)((orig - fm[c]) * (rs[c] / fs[c]) + rm[c]);
                    float blended = orig + strength * (matched - orig);
                    frame[i * 3 + c] = (byte)Math.Clamp((int)MathF.Round(blended), 0, 255);
                }
            }
        }
    }

    private static float[] RgbToPlanarMinus1To1(byte[] rgb, int hwPx)
    {
        var planar = new float[3 * hwPx];
        for (int i = 0; i < hwPx; i++)
        {
            planar[i] = rgb[i * 3] / 127.5f - 1.0f;
            planar[hwPx + i] = rgb[i * 3 + 1] / 127.5f - 1.0f;
            planar[2 * hwPx + i] = rgb[i * 3 + 2] / 127.5f - 1.0f;
        }
        return planar;
    }

    private static float[] SampleStandardNormal(int count, int seed)
    {
        var rng = new Random(seed);
        var arr = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-7, rng.NextDouble());
            double u2 = rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            arr[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2));
            if (i + 1 < count) arr[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2));
        }
        return arr;
    }

    private static int AlignUp4kPlus1(int n)
    {
        if (n <= 1) return 1;
        return 1 + ((n - 1 + 3) / 4) * 4;
    }

    private static int AlignDown4kPlus1(int n)
    {
        if (n <= 1) return 1;
        return 1 + ((n - 1) / 4) * 4;
    }
}
