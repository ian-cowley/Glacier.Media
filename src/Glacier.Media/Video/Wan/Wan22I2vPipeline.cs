namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using Glacier.Media.Image.Flux;

/// <summary>
/// Model paths and generation settings for Pure .NET 10 <see cref="Wan22I2vPipeline"/>
/// (<c>Wan-AI/Wan2.2-I2V-A14B</c> dual-expert MoE: High-Noise + Low-Noise + optional LightX2V 4-step LoRAs).
/// </summary>
public sealed record Wan22I2vOptions
{
    public required string HighNoiseGgufPath { get; init; }
    public required string LowNoiseGgufPath { get; init; }
    public string? HighNoiseLoraPath { get; init; }
    public float HighNoiseLoraScale { get; init; } = 1.0f;
    public string? LowNoiseLoraPath { get; init; }
    public float LowNoiseLoraScale { get; init; } = 1.0f;
    public required string VaePath { get; init; }
    public required string Umt5GgufPath { get; init; }

    public int Fps { get; init; } = 16;
    /// <summary>Output frame count (<c>4k + 1</c>; default <c>81</c> = 5.06 s @ 16 fps).</summary>
    public int NumFrames { get; init; } = 81;
    /// <summary>Total flow-matching denoising steps (<c>4–6</c> with LightX2V 4-step LoRA, <c>30–40</c> without).</summary>
    public int SamplingSteps { get; init; } = 4;
    /// <summary>Flow-matching timestep shift (default <c>5.0</c> for Wan 2.2 I2V 480p/720p).</summary>
    public float Shift { get; init; } = 5.0f;
    /// <summary>Noise boundary ratio splitting High-Noise (<c>sigma &gt;= BoundaryRatio</c>) and Low-Noise experts.</summary>
    public float BoundaryRatio { get; init; } = 0.900f;
    /// <summary>Classifier-free guidance scale (<c>1.0</c> for distilled LoRA; <c>&gt; 1.01</c> enables 2-pass CFG).</summary>
    public float GuidanceScale { get; init; } = 1.0f;
    /// <summary>Optional channel mean/std color-transfer blend strength <c>[0, 1]</c> against the first frame.</summary>
    public float ColorCorrectionStrength { get; init; } = 0.12f;
    public int Seed { get; init; } = 42;
    /// <summary>Optional path to save raw float32 denoised latents before VAE decode (prevents losing DiT work).</summary>
    public string? SaveLatentsPath { get; init; }
    /// <summary>Optional path to load pre-computed raw float32 denoised latents (skips UMT5, VAE encode, and DiT).</summary>
    public string? LoadLatentsPath { get; init; }
    /// <summary>Max latent tile edge for <see cref="Wan3DVaeDecoder"/> (auto-drops to <c>28</c> above 750k px).</summary>
    public int VaeDecoderMaxTileLatentSize { get; init; } = 64;
    public string NegativePrompt { get; init; } = "blurry, deformed, distorted anatomy, extra limbs, static frozen frame, plastic skin, flickering, artifacts, watermark, text, low quality";
    public MediaDevicePreference DevicePreference { get; init; } = MediaDevicePreference.Auto;
}

/// <summary>
/// Generated RGB24 video clip plus full dual-expert stage timings and PCIe streaming diagnostics.
/// </summary>
public sealed record Wan22I2vResult(
    List<byte[]> FramesRgb24,
    int Width,
    int Height,
    int Fps,
    long Umt5Ms,
    long VaeEncodeMs,
    long HighNoiseDitMs,
    long LowNoiseDitMs,
    long PcieWaitMs,
    long VaeDecodeMs,
    string ActiveBackend,
    ulong BlockSlotVramBytes,
    int HighNoiseStepCount,
    int LowNoiseStepCount);

/// <summary>
/// Pure .NET 10 Native AOT <c>Wan-AI/Wan2.2-I2V-A14B</c> dual-expert MoE Image-to-Video pipeline.
/// Runs cleanly inside 8 GB (RTX 4060), 12 GB (RTX 3060), AMD ROCm/HIP, and Apple M-series Metal 4 UMA
/// by strictly disposing the High-Noise expert before loading the Low-Noise expert.
/// </summary>
public static class Wan22I2vPipeline
{
    /// <summary>
    /// Computes the shifted flow-matching sigma schedule <c>[sigma_0, ..., sigma_N = 0]</c> and partitions
    /// step indices into High-Noise (<c>sigma_k &gt;= boundaryRatio</c>) and Low-Noise phases.
    /// </summary>
    public static (float[] Sigmas, int HighNoiseSteps, int LowNoiseSteps) BuildSchedule(
        int samplingSteps,
        float shift,
        float boundaryRatio)
    {
        if (samplingSteps <= 0) throw new ArgumentOutOfRangeException(nameof(samplingSteps));
        if (shift <= 0f) throw new ArgumentOutOfRangeException(nameof(shift));

        var sigmas = new float[samplingSteps + 1];
        for (int k = 0; k < samplingSteps; k++)
        {
            float u = 1.0f - (float)k / samplingSteps;
            sigmas[k] = shift * u / (1.0f + (shift - 1.0f) * u);
        }
        sigmas[samplingSteps] = 0.0f;

        int highCount = 0;
        for (int k = 0; k < samplingSteps; k++)
        {
            if (sigmas[k] >= boundaryRatio) highCount++;
        }
        // Always ensure valid bounds when both experts are requested on short schedules
        if (samplingSteps >= 2)
        {
            highCount = Math.Clamp(highCount, 1, samplingSteps - 1);
        }
        return (sigmas, highCount, samplingSteps - highCount);
    }

    public static Wan22I2vResult Generate(
        Wan22I2vOptions opts,
        byte[] firstFrameRgb24,
        int width,
        int height,
        string prompt,
        byte[]? lastFrameRgb24 = null,
        Action<string>? progress = null)
    {
        ArgumentNullException.ThrowIfNull(opts);
        ArgumentNullException.ThrowIfNull(firstFrameRgb24);
        if (width % 16 != 0 || height % 16 != 0)
            throw new ArgumentException($"Width ({width}) and height ({height}) must be multiples of 16 for Wan 2.2 I2V.");
        int expectedBytes = checked(width * height * 3);
        if (firstFrameRgb24.Length != expectedBytes)
            throw new ArgumentException($"firstFrameRgb24 length ({firstFrameRgb24.Length}) != {expectedBytes}.");
        if (lastFrameRgb24 != null && lastFrameRgb24.Length != expectedBytes)
            throw new ArgumentException($"lastFrameRgb24 length ({lastFrameRgb24.Length}) != {expectedBytes}.");

        int numFrames = AlignUp4kPlus1(Math.Max(5, opts.NumFrames));
        int latentT = 1 + (numFrames - 1) / 4;
        int latentH = height / 8;
        int latentW = width / 8;
        int totalTokens = latentT * (latentH / 2) * (latentW / 2);
        if (totalTokens > 65535)
            throw new ArgumentOutOfRangeException(
                nameof(opts),
                $"Total DiT tokens ({totalTokens} = {latentT}x{latentH / 2}x{latentW / 2}) exceeds CUDA/HIP gridDim.y limit (65535). Reduce NumFrames (e.g. 81) or resolution.");
        int hw = latentH * latentW;
        int latFrameFloats = 16 * hw;
        int hwPx = width * height;

        var (sigmas, highSteps, lowSteps) = BuildSchedule(opts.SamplingSteps, opts.Shift, opts.BoundaryRatio);
        bool doCfg = opts.GuidanceScale > 1.01f;

        progress?.Invoke(
            $"[Wan2.2-I2V] {width}x{height} x {numFrames}f ({latentT} latT) @ {opts.Fps}fps | " +
            $"steps={opts.SamplingSteps} (High={highSteps}, Low={lowSteps}, boundary={opts.BoundaryRatio:F3}) " +
            $"shift={opts.Shift:F1} cfg={opts.GuidanceScale:F2} flf2v={(lastFrameRgb24 != null)}");

        var sw = Stopwatch.StartNew();
        float[] x;
        long umt5Ms = 0, vaeEncMs = 0, highDitMs = 0, lowDitMs = 0, totalPcieWaitMs = 0;
        string backend = "Cpu";
        ulong slotVram = 0;

        if (!string.IsNullOrWhiteSpace(opts.LoadLatentsPath))
        {
            byte[] raw = System.IO.File.ReadAllBytes(opts.LoadLatentsPath);
            int expectedFloats = latentT * latFrameFloats;
            if (raw.Length != expectedFloats * sizeof(float))
                throw new System.IO.InvalidDataException($"Latent file size {raw.Length} != expected {expectedFloats * sizeof(float)}.");
            x = new float[expectedFloats];
            Buffer.BlockCopy(raw, 0, x, 0, raw.Length);
            progress?.Invoke($"[Wan2.2-I2V] Loaded pre-computed latents from {opts.LoadLatentsPath} ({raw.Length / 1024} KiB)");
        }
        else
        {
            // 1. UMT5-XXL prompt encoding (disposed immediately to free RAM/VRAM)
            float[] textEmbeds;
            float[]? negTextEmbeds = null;
            using (var umt5 = FluxT5Encoder.Open(opts.Umt5GgufPath))
            {
                textEmbeds = umt5.Encode(prompt, 512);
                if (doCfg)
                    negTextEmbeds = umt5.Encode(opts.NegativePrompt, 512);
            }
            umt5Ms = sw.ElapsedMilliseconds;
            progress?.Invoke($"[Wan2.2-I2V] UMT5-XXL done in {umt5Ms} ms");

            // 2. Encode yCond = [4-ch binary mask, 16-ch VAE latent]
            sw.Restart();
            float[] yCond = new float[latentT * 20 * hw];
            float[] firstPlanar = RgbToPlanarMinus1To1(firstFrameRgb24, hwPx);
            var zeroPlanar = new float[3 * hwPx];

            using (var vaeEnc = Wan3DVaeEncoder.Open(opts.VaePath, opts.DevicePreference))
            {
                if (lastFrameRgb24 == null)
                {
                    int encLen = Math.Min(numFrames, 13);
                    var padFrames = new List<float[]>(encLen) { firstPlanar };
                    for (int i = 1; i < encLen; i++) padFrames.Add(zeroPlanar);
                    float[] encY = vaeEnc.EncodePlanarVideo(padFrames, width, height, out int encLatT, out _, out _);

                    for (int f = 0; f < latentT; f++)
                    {
                        int dstBase = f * 20 * hw;
                        if (f == 0) Array.Fill(yCond, 1.0f, dstBase, 4 * hw);
                        int srcF = Math.Min(f, encLatT - 1);
                        Array.Copy(encY, srcF * latFrameFloats, yCond, dstBase + 4 * hw, latFrameFloats);
                    }
                }
                else
                {
                    float[] lastPlanar = RgbToPlanarMinus1To1(lastFrameRgb24, hwPx);
                    var fullFrames = new List<float[]>(numFrames) { firstPlanar };
                    for (int i = 1; i < numFrames - 1; i++) fullFrames.Add(zeroPlanar);
                    fullFrames.Add(lastPlanar);
                    float[] encY = vaeEnc.EncodePlanarVideo(fullFrames, width, height, out int encLatT, out _, out _);

                    for (int f = 0; f < latentT; f++)
                    {
                        int dstBase = f * 20 * hw;
                        if (f == 0 || f == latentT - 1) Array.Fill(yCond, 1.0f, dstBase, 4 * hw);
                        int srcF = Math.Min(f, encLatT - 1);
                        Array.Copy(encY, srcF * latFrameFloats, yCond, dstBase + 4 * hw, latFrameFloats);
                    }
                }
            }
            vaeEncMs = sw.ElapsedMilliseconds;
            progress?.Invoke($"[Wan2.2-I2V] VAE Encode done in {vaeEncMs} ms");

            GC.Collect();
            GC.WaitForPendingFinalizers();

            // 3. Initialize deterministic Gaussian noise latents x ~ N(0, I)
            x = SampleStandardNormal(latentT * latFrameFloats, opts.Seed);

            void RunPhase(string label, string ggufPath, string? loraPath, float loraScale, int startStep, int endStep, ref long phaseMs)
            {
                if (startStep >= endStep) return;
                progress?.Invoke($"[Wan2.2-I2V] Loading {label} expert (steps {startStep}..{endStep - 1})...");
                using var dit = WanInfiniteTalkDiT.OpenWanI2v(ggufPath, loraPath, loraScale, opts.DevicePreference);
                backend = dit.ActiveBackend;
                slotVram = Math.Max(slotVram, dit.BlockSlotVramBytes);

                var swPhase = Stopwatch.StartNew();
                for (int k = startStep; k < endStep; k++)
                {
                    float sigma = sigmas[k];
                    float sigmaNext = sigmas[k + 1];
                    float dt = sigmaNext - sigma;
                    float timestep = sigma * 1000.0f;

                    var swStep = Stopwatch.StartNew();
                    float[] vCond = dit.ForwardI2v(x, yCond, timestep, textEmbeds, 512, null, latentT, latentH, latentW);
                    totalPcieWaitMs += dit.LastPcieWaitMs;

                    float[] vPred = vCond;
                    if (doCfg && negTextEmbeds != null)
                    {
                        float[] vUncond = dit.ForwardI2v(x, yCond, timestep, negTextEmbeds, 512, null, latentT, latentH, latentW);
                        totalPcieWaitMs += dit.LastPcieWaitMs;
                        float gs = opts.GuidanceScale;
                        vPred = new float[vCond.Length];
                        for (int i = 0; i < vCond.Length; i++)
                            vPred[i] = vUncond[i] + gs * (vCond[i] - vUncond[i]);
                    }

                    for (int i = 0; i < x.Length; i++)
                        x[i] += dt * vPred[i];

                    progress?.Invoke(
                        $"[Wan2.2-I2V]   {label} step {k + 1}/{opts.SamplingSteps} (sigma={sigma:F3}->{sigmaNext:F3}) " +
                        $"{swStep.Elapsed.TotalSeconds:F2}s (compute={dit.LastComputeMs}ms, pcieWait={dit.LastPcieWaitMs}ms)");
                }
                phaseMs = swPhase.ElapsedMilliseconds;
                dit.ReleaseGpuBuffers();
            }

            // 4. High-Noise phase (strictly disposed before loading Low-Noise!)
            RunPhase("HighNoise", opts.HighNoiseGgufPath, opts.HighNoiseLoraPath, opts.HighNoiseLoraScale, 0, highSteps, ref highDitMs);
            GC.Collect();
            GC.WaitForPendingFinalizers();

            // 5. Low-Noise phase (strictly disposed before VAE decode!)
            RunPhase("LowNoise", opts.LowNoiseGgufPath, opts.LowNoiseLoraPath, opts.LowNoiseLoraScale, highSteps, opts.SamplingSteps, ref lowDitMs);
            GC.Collect();
            GC.WaitForPendingFinalizers();

            if (!string.IsNullOrWhiteSpace(opts.SaveLatentsPath))
            {
                string? dir = System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(opts.SaveLatentsPath));
                if (!string.IsNullOrEmpty(dir)) System.IO.Directory.CreateDirectory(dir);
                byte[] raw = new byte[x.Length * sizeof(float)];
                Buffer.BlockCopy(x, 0, raw, 0, raw.Length);
                System.IO.File.WriteAllBytes(opts.SaveLatentsPath, raw);
                progress?.Invoke($"[Wan2.2-I2V] Saved denoised latents to {opts.SaveLatentsPath} ({raw.Length / 1024} KiB)");
            }
        }

        // 6. Wan 3D VAE Decode
        sw.Restart();
        int tileCap = (long)width * height > 750_000L
            ? Math.Min(opts.VaeDecoderMaxTileLatentSize, 28)
            : opts.VaeDecoderMaxTileLatentSize;
        List<byte[]> decoded;
        using (var vaeDec = Wan3DVaeDecoder.Open(opts.VaePath, opts.DevicePreference))
        {
            vaeDec.MaxGpuTileLatentSize = tileCap;
            decoded = vaeDec.DecodeVideo(x, latentT, numFrames, latentH, latentW);
        }
        long vaeDecMs = sw.ElapsedMilliseconds;
        progress?.Invoke($"[Wan2.2-I2V] VAE Decode ({decoded.Count}f, tile={tileCap}) done in {vaeDecMs} ms");

        if (opts.ColorCorrectionStrength > 0f)
            ApplyColorMatchBlend(decoded, firstFrameRgb24, Math.Clamp(opts.ColorCorrectionStrength, 0f, 1f));

        return new Wan22I2vResult(
            decoded, width, height, opts.Fps,
            umt5Ms, vaeEncMs, highDitMs, lowDitMs, totalPcieWaitMs, vaeDecMs,
            backend, slotVram, highSteps, lowSteps);
    }

    private static void ApplyColorMatchBlend(List<byte[]> frames, byte[] refRgb, float strength)
    {
        double[] rm = new double[3], rs = new double[3];
        int px = refRgb.Length / 3;
        for (int i = 0; i < px; i++)
            for (int c = 0; c < 3; c++) rm[c] += refRgb[i * 3 + c];
        for (int c = 0; c < 3; c++) rm[c] /= px;
        for (int i = 0; i < px; i++)
            for (int c = 0; c < 3; c++) { double d = refRgb[i * 3 + c] - rm[c]; rs[c] += d * d; }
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
}
