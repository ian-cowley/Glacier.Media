namespace Glacier.Media.Audio;

using System;

public enum CinemaFoleyKind
{
    EspressoDrip,
    RelayClack,
    HydraulicHiss,
    ServoMicroMove,
    WetDogShake,
    SubBassImpact,
}

/// <summary>
/// Pure .NET 10 48 kHz stereo cinema ambience, foley, and dark bowed-cello score synthesizer
/// tuned to the acoustic palette of <i>Facility 09 ("The Saltbox")</i>: coastal Pacific surf,
/// rain on triple-glazed blast glass, 60 Hz ballast hum + Rack 19 +200 Hz fan drift, mechanical
/// Bay 4 relays/servos, and Katya's <c>B1 / B2–D3–F#3</c> harmonic motif.
/// </summary>
public static class CinemaSoundscapeSynthesizer
{
    public const int SampleRate = CinemaAudioMixer.TargetSampleRate;

    /// <summary>Rolling stereo Pacific surf swells + low gale wind against concrete louvers.</summary>
    public static float[] GenerateCoastalStormBed(double durationSec, float intensity = 0.8f, int seed = 101)
    {
        int frames = checked((int)Math.Ceiling(durationSec * SampleRate));
        var st = new float[frames * 2];
        var rng = new Random(seed);
        float lpSurfL = 0f, lpSurfR = 0f, lpWindL = 0f, lpWindR = 0f;
        float hpWindL = 0f, hpWindR = 0f;

        for (int f = 0; f < frames; f++)
        {
            double t = (double)f / SampleRate;
            float nL = NextWhite(rng);
            float nR = NextWhite(rng);

            // 6.8 s & 11.3 s opposing surf swell envelopes
            float swellL = 0.45f + 0.55f * (0.5f + 0.5f * MathF.Sin((float)(2.0 * Math.PI * t / 6.8)));
            float swellR = 0.45f + 0.55f * (0.5f + 0.5f * MathF.Sin((float)(2.0 * Math.PI * t / 7.3 + 1.4)));
            lpSurfL = lpSurfL * 0.991f + nL * 0.009f;
            lpSurfR = lpSurfR * 0.990f + nR * 0.010f;

            // Band-pass wind howl whistling around concrete louvers (~260–420 Hz)
            float gust = 0.55f + 0.45f * MathF.Sin((float)(2.0 * Math.PI * t / 9.7 + 0.6));
            float wc = 0.032f + 0.018f * gust;
            lpWindL += wc * (nL - lpWindL);
            hpWindL = 0.985f * (hpWindL + lpWindL - (f > 0 ? st[(f - 1) * 2] * 0.1f : 0f));
            lpWindR += wc * (nR - lpWindR);
            hpWindR = 0.985f * (hpWindR + lpWindR - (f > 0 ? st[(f - 1) * 2 + 1] * 0.1f : 0f));

            st[f * 2] = (lpSurfL * 2.8f * swellL + lpWindL * 0.65f * gust) * intensity;
            st[f * 2 + 1] = (lpSurfR * 2.8f * swellR + lpWindR * 0.65f * gust) * intensity;
        }
        return st;
    }

    /// <summary>Steady rain hiss plus Poisson micro-droplet taps against triple-glazed blast glass.</summary>
    public static float[] GenerateRainOnGlass(double durationSec, float density = 0.7f, int seed = 202)
    {
        int frames = checked((int)Math.Ceiling(durationSec * SampleRate));
        var st = new float[frames * 2];
        var rng = new Random(seed);
        float lpL = 0f, lpR = 0f;
        float dropRatePerSample = Math.Clamp(density, 0.1f, 2.0f) * 32.0f / SampleRate;

        for (int f = 0; f < frames; f++)
        {
            float nL = NextWhite(rng);
            float nR = NextWhite(rng);
            lpL = lpL * 0.80f + nL * 0.20f;
            lpR = lpR * 0.80f + nR * 0.20f;
            st[f * 2] += lpL * 0.09f * density;
            st[f * 2 + 1] += lpR * 0.09f * density;

            if (rng.NextDouble() < dropRatePerSample)
            {
                bool onLeft = rng.NextDouble() < 0.5;
                float panL = onLeft ? 0.85f : 0.35f;
                float panR = onLeft ? 0.35f : 0.85f;
                float amp = 0.08f + (float)rng.NextDouble() * 0.14f;
                float freq = 1400f + (float)rng.NextDouble() * 2400f;
                int len = Math.Min(frames - f, (int)(SampleRate * (0.008 + rng.NextDouble() * 0.012)));
                for (int k = 0; k < len; k++)
                {
                    float kt = (float)k / SampleRate;
                    float tap = MathF.Exp(-kt * 260f) * MathF.Sin(2f * MathF.PI * freq * kt) * amp;
                    st[(f + k) * 2] += tap * panL;
                    st[(f + k) * 2 + 1] += tap * panR;
                }
            }
        }
        return st;
    }

    /// <summary>Corridor C 60/120/180 Hz fluorescent ballast hum + server airflow + Rack 19 +200 Hz fan drift.</summary>
    public static float[] GenerateCorridorRoomTone(
        double durationSec,
        double rack19DriftStartSec,
        double rack19DriftEndSec,
        int seed = 303)
    {
        int frames = checked((int)Math.Ceiling(durationSec * SampleRate));
        var st = new float[frames * 2];
        var rng = new Random(seed);
        float lpAirL = 0f, lpAirR = 0f;
        double fanPhase = 0.0;

        for (int f = 0; f < frames; f++)
        {
            double t = (double)f / SampleRate;
            float nL = NextWhite(rng);
            float nR = NextWhite(rng);
            lpAirL = lpAirL * 0.94f + nL * 0.06f;
            lpAirR = lpAirR * 0.94f + nR * 0.06f;

            // Fluorescent ballast & power transformer hum
            float ballast =
                0.018f * MathF.Sin((float)(2.0 * Math.PI * 60.0 * t)) +
                0.011f * MathF.Sin((float)(2.0 * Math.PI * 120.0 * t + 0.3)) +
                0.005f * MathF.Sin((float)(2.0 * Math.PI * 180.0 * t + 1.1));

            // Rack 19 cooling fan whine ramps +200 Hz (1180 Hz -> 1380 Hz) during outbound telemetry cue
            float drift = 0f;
            if (rack19DriftEndSec > rack19DriftStartSec && t >= rack19DriftStartSec && t <= rack19DriftEndSec)
            {
                double u = (t - rack19DriftStartSec) / (rack19DriftEndSec - rack19DriftStartSec);
                drift = (float)Math.Sin(Math.PI * u);
            }
            double fanFreq = 1180.0 + 200.0 * drift;
            fanPhase += 2.0 * Math.PI * fanFreq / SampleRate;
            float fanAmp = 0.004f + 0.014f * drift;
            float fan = fanAmp * (float)Math.Sin(fanPhase);

            // Server racks live on RIGHT wall -> slightly stronger airflow & Rack 19 whine in right channel
            st[f * 2] = ballast + lpAirL * 0.08f + fan * 0.55f;
            st[f * 2 + 1] = ballast * 0.95f + lpAirR * 0.11f + fan * 1.15f;
        }
        return st;
    }

    /// <summary>Synthesizes discrete cinema foley events in 48 kHz stereo.</summary>
    public static float[] GenerateFoleyEvent(CinemaFoleyKind kind, double durationSec = 1.5, int seed = 404)
    {
        int frames = checked((int)Math.Ceiling(durationSec * SampleRate));
        var st = new float[frames * 2];
        var rng = new Random(seed);

        switch (kind)
        {
            case CinemaFoleyKind.EspressoDrip:
            {
                // Resonant water droplet falling into rust-stained steel sink
                int hit = Math.Min(frames - 1, (int)(SampleRate * 0.25));
                for (int k = 0; k < Math.Min(frames - hit, (int)(SampleRate * 0.12)); k++)
                {
                    float kt = (float)k / SampleRate;
                    float freq = 1050f + 950f * (1f - MathF.Exp(-kt * 45f));
                    float v = MathF.Exp(-kt * 48f) * MathF.Sin(2f * MathF.PI * freq * kt) * 0.55f;
                    st[(hit + k) * 2] = v * 0.85f;
                    st[(hit + k) * 2 + 1] = v * 0.65f;
                }
                break;
            }
            case CinemaFoleyKind.RelayClack:
            {
                // Heavy Bay 4 solenoid interlock clack + subtle metallic cage ring
                int len = Math.Min(frames, (int)(SampleRate * 0.35));
                for (int k = 0; k < len; k++)
                {
                    float kt = (float)k / SampleRate;
                    float burst = NextWhite(rng) * MathF.Exp(-kt * 160f) * 0.75f;
                    float body = (MathF.Sin(2f * MathF.PI * 190f * kt) + 0.6f * MathF.Sin(2f * MathF.PI * 520f * kt)) * MathF.Exp(-kt * 32f) * 0.55f;
                    float click2 = kt >= 0.042f ? MathF.Exp(-(kt - 0.042f) * 140f) * (NextWhite(rng) * 0.45f + MathF.Sin(2f * MathF.PI * 880f * kt) * 0.3f) : 0f;
                    float v = (burst + body + click2) * 0.8f;
                    st[k * 2] = v * 0.9f;
                    st[k * 2 + 1] = v * 0.55f; // Bay 4 sits on LEFT
                }
                break;
            }
            case CinemaFoleyKind.HydraulicHiss:
            {
                float lp = 0f;
                for (int f = 0; f < frames; f++)
                {
                    float u = (float)f / Math.Max(1, frames - 1);
                    float env = MathF.Sin(MathF.PI * Math.Clamp(u, 0f, 1f)) * MathF.Exp(-u * 1.4f);
                    float n = NextWhite(rng);
                    lp = lp * 0.65f + n * 0.35f;
                    float v = (n - lp * 0.6f) * env * 0.32f;
                    st[f * 2] = v * 0.95f;
                    st[f * 2 + 1] = v * 0.45f;
                }
                break;
            }
            case CinemaFoleyKind.ServoMicroMove:
            {
                double phase = 0.0;
                for (int f = 0; f < frames; f++)
                {
                    float u = (float)f / Math.Max(1, frames - 1);
                    float env = MathF.Sin(MathF.PI * Math.Clamp(u, 0f, 1f));
                    double freq = 260.0 - 95.0 * u; // settling downward 2 mm
                    phase += 2.0 * Math.PI * freq / SampleRate;
                    float motor = (float)(Math.Sin(phase) * 0.4 + Math.Sin(phase * 3.0) * 0.12) * env * 0.25f;
                    float thud = u > 0.72f ? MathF.Exp(-(u - 0.72f) * 38f) * MathF.Sin(2f * MathF.PI * 58f * u) * 0.65f : 0f;
                    float v = motor + thud;
                    st[f * 2] = v * 0.92f;
                    st[f * 2 + 1] = v * 0.58f;
                }
                break;
            }
            case CinemaFoleyKind.WetDogShake:
            {
                // Rapid alternating stereo fur-flick/water-spray bursts
                float lpL = 0f, lpR = 0f;
                for (int f = 0; f < frames; f++)
                {
                    float t = (float)f / SampleRate;
                    float env = MathF.Sin(MathF.PI * Math.Clamp(t / (float)durationSec, 0f, 1f));
                    float shakeMod = MathF.Pow(MathF.Max(0f, 0.5f + 0.5f * MathF.Sin(2f * MathF.PI * 11.5f * t)), 2f);
                    float pan = 0.5f + 0.4f * MathF.Sin(2f * MathF.PI * 11.5f * t);
                    float nL = NextWhite(rng);
                    float nR = NextWhite(rng);
                    lpL = lpL * 0.55f + nL * 0.45f;
                    lpR = lpR * 0.55f + nR * 0.45f;
                    st[f * 2] = lpL * env * shakeMod * pan * 0.55f;
                    st[f * 2 + 1] = lpR * env * shakeMod * (1.0f - pan) * 0.55f;
                }
                break;
            }
            case CinemaFoleyKind.SubBassImpact:
            {
                for (int f = 0; f < frames; f++)
                {
                    float t = (float)f / SampleRate;
                    float freq = 72f * MathF.Exp(-t * 2.2f) + 34f;
                    float v = MathF.Exp(-t * 1.65f) * MathF.Sin(2f * MathF.PI * freq * t) * 0.85f;
                    st[f * 2] = v;
                    st[f * 2 + 1] = v;
                }
                break;
            }
        }
        return st;
    }

    /// <summary>
    /// Dark detuned bowed-cello &amp; sub-bass cinema score rooted on <c>B1 (61.74 Hz)</c> with slow
    /// swelling intervals on Katya's <c>B2–D3–F#3</c> motif, rising toward a taut climax and clean release.
    /// </summary>
    public static float[] GenerateDarkCelloScore(double durationSec, double climaxSec, int seed = 505)
    {
        int frames = checked((int)Math.Ceiling(durationSec * SampleRate));
        var st = new float[frames * 2];
        var rng = new Random(seed);
        float lpL = 0f, lpR = 0f;

        // Katya's Facility 09 motif (B minor): B1, B2, D3, F#3
        double[] droneFreqs = [61.74, 61.98, 123.47];
        double[] motifNotes = [123.47, 146.83, 185.00, 146.83, 123.47, 116.54]; // subtle B2-D3-F#3 -> taut A#2 before climax
        double[] dPhase = new double[droneFreqs.Length];
        double mPhase1 = 0.0, mPhase2 = 0.0;

        for (int f = 0; f < frames; f++)
        {
            double t = (double)f / SampleRate;
            float prog = (float)Math.Clamp(t / Math.Max(0.1, climaxSec), 0.0, 1.3);
            float tension = MathF.Pow(Math.Clamp(prog, 0f, 1f), 1.6f);
            float cutTail = t > climaxSec + 1.8 ? MathF.Exp(-(float)(t - (climaxSec + 1.8)) * 0.9f) : 1.0f;
            float bowLfo = 0.80f + 0.20f * MathF.Sin((float)(2.0 * Math.PI * 0.14 * t));
            float vib = 1.0f + 0.0028f * MathF.Sin((float)(2.0 * Math.PI * 5.1 * t));

            float drone = 0f;
            for (int v = 0; v < droneFreqs.Length; v++)
            {
                dPhase[v] += 2.0 * Math.PI * droneFreqs[v] * (v == 1 ? vib : 1.0) / SampleRate;
                // Bowed sawtooth approximation via first 4 harmonics
                float s = (float)(
                    Math.Sin(dPhase[v]) +
                    0.42 * Math.Sin(2.0 * dPhase[v]) +
                    0.18 * Math.Sin(3.0 * dPhase[v]) +
                    0.09 * Math.Sin(4.0 * dPhase[v]));
                drone += s * (v == 2 ? 0.35f : 0.45f);
            }

            // Slow 7-second cello motif swells
            double noteDur = Math.Max(4.0, climaxSec / motifNotes.Length);
            int idx = Math.Min(motifNotes.Length - 1, (int)(t / noteDur));
            double noteU = (t - idx * noteDur) / noteDur;
            float noteEnv = MathF.Pow(MathF.Max(0f, MathF.Sin((float)(Math.PI * Math.Clamp(noteU, 0.0, 1.0)))), 1.4f);
            double mf = motifNotes[idx] * vib;
            mPhase1 += 2.0 * Math.PI * mf / SampleRate;
            mPhase2 += 2.0 * Math.PI * (mf * 1.0025) / SampleRate;
            float motif = (float)(
                Math.Sin(mPhase1) + 0.38 * Math.Sin(2.0 * mPhase1) + 0.14 * Math.Sin(3.0 * mPhase1) +
                Math.Sin(mPhase2) * 0.65) * noteEnv * (0.28f + 0.32f * tension);

            // Subtle bow-hair rosin breath noise
            float rosin = NextWhite(rng) * 0.008f * (0.5f + tension);
            float sigL = (drone * 0.55f + motif * 0.85f + rosin) * bowLfo * cutTail;
            float sigR = (drone * 0.55f + motif * 0.72f - rosin * 0.5f) * bowLfo * cutTail;

            // Warm chamber low-pass opening slightly with tension
            float alpha = 0.030f + 0.045f * tension;
            lpL += alpha * (sigL - lpL);
            lpR += alpha * (sigR - lpR);

            st[f * 2] = lpL * 0.55f;
            st[f * 2 + 1] = lpR * 0.55f;
        }
        return st;
    }

    private static float NextWhite(Random rng) => (float)(rng.NextDouble() * 2.0 - 1.0);
}
