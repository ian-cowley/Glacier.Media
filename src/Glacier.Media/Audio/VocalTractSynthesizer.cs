namespace Glacier.Media.Audio;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

/// <summary>
/// Voice style configuration containing physiological vocal tract and acoustic parameters.
/// </summary>
public sealed class VoiceProfile
{
    public string Name { get; set; } = string.Empty;
    public string DisplayName { get; set; } = string.Empty;
    public EnglishAccent Accent { get; set; }
    public VoiceGender Gender { get; set; }
    public float BaseF0 { get; set; }
    public float PitchRange { get; set; }
    public float FormantScale { get; set; } = 1.0f;
    public float Breathiness { get; set; } = 0.04f;
    public float JitterAmount { get; set; } = 0.006f;
    public float ShimmerAmount { get; set; } = 0.025f;
    public float OpenQuotient { get; set; } = 0.60f;
    public float Warmth { get; set; } = 1.15f;
    public float VibratoRate { get; set; } = 5.2f;
    public float VibratoDepth { get; set; } = 1.1f;
    public string Description { get; set; } = string.Empty;
}

/// <summary>
/// High-fidelity acoustic vocal tract synthesizer implementing physical glottal flow dynamics (Liljencrants-Fant / Rosenberg),
/// cascade recursive digital biquad resonators (F1-F5) updated at 32-sample control rate (~1.33 ms at 24 kHz),
/// nasal anti-resonance zero filters, diphthong formant trajectory glides, organic micro-perturbations,
/// coarticulation smoothing, pause resonator ring-down draining, consonant transient shaping, and lip radiation impedance.
/// </summary>
public sealed class VocalTractSynthesizer
{
    public const int DefaultSampleRate = 24000;
    private const int ControlRateSamples = 32;
    private readonly int _sampleRate;

    public int SampleRate => _sampleRate;

    public VocalTractSynthesizer(int sampleRate = DefaultSampleRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        _sampleRate = sampleRate;
    }

    private struct CascadeResonator
    {
        private float _b1;
        private float _b2;
        private float _gain;
        private float _y1;
        private float _y2;

        public void SetParameters(float f, float bw, int sampleRate)
        {
            f = Math.Clamp(f, 40.0f, sampleRate * 0.48f);
            bw = Math.Clamp(bw, 30.0f, 1800.0f);

            float r = MathF.Exp(-MathF.PI * bw / sampleRate);
            float theta = 2.0f * MathF.PI * f / sampleRate;

            _b1 = 2.0f * r * MathF.Cos(theta);
            _b2 = -r * r;
            _gain = 1.0f - _b1 - _b2;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float Process(float input)
        {
            float output = _gain * input + _b1 * _y1 + _b2 * _y2;
            _y2 = _y1;
            _y1 = output;
            return output;
        }

        public void Reset()
        {
            _y1 = 0.0f;
            _y2 = 0.0f;
        }
    }

    private struct AntiResonator
    {
        private float _a0;
        private float _a1;
        private float _a2;
        private float _x1;
        private float _x2;

        public void SetParameters(float fZero, float bw, int sampleRate)
        {
            float r = MathF.Exp(-MathF.PI * bw / sampleRate);
            float theta = 2.0f * MathF.PI * fZero / sampleRate;

            float b1 = 2.0f * r * MathF.Cos(theta);
            float b2 = -r * r;
            float scale = 1.0f / (1.0f - b1 - b2);

            _a0 = scale;
            _a1 = -scale * b1;
            _a2 = -scale * b2;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float Process(float input)
        {
            float output = _a0 * input + _a1 * _x1 + _a2 * _x2;
            _x2 = _x1;
            _x1 = input;
            return output;
        }

        public void Reset()
        {
            _x1 = 0.0f;
            _x2 = 0.0f;
        }
    }

    private struct BandpassResonator
    {
        private float _b1;
        private float _b2;
        private float _gain;
        private float _y1;
        private float _y2;

        public void SetParameters(float f, float bw, int sampleRate)
        {
            f = Math.Clamp(f, 100.0f, sampleRate * 0.48f);
            bw = Math.Clamp(bw, 50.0f, 2500.0f);

            float r = MathF.Exp(-MathF.PI * bw / sampleRate);
            float theta = 2.0f * MathF.PI * f / sampleRate;

            _b1 = 2.0f * r * MathF.Cos(theta);
            _b2 = -r * r;
            _gain = 1.0f - r;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float Process(float input)
        {
            float output = _gain * input + _b1 * _y1 + _b2 * _y2;
            _y2 = _y1;
            _y1 = output;
            return output;
        }

        public void Reset()
        {
            _y1 = 0.0f;
            _y2 = 0.0f;
        }
    }

    /// <summary>
    /// Synthesizes high-fidelity 24kHz audio from a sequence of phonetic tokens and voice profile parameters.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] Render(List<SynthesizedToken> tokens, VoiceProfile profile, float speed = 1.0f)
    {
        if (tokens == null || tokens.Count == 0) return Array.Empty<float>();

        int totalSamples = 0;
        foreach (var tok in tokens)
        {
            totalSamples += (int)(tok.DurationSec * _sampleRate);
        }

        if (totalSamples <= 0) return Array.Empty<float>();

        var output = new float[totalSamples];
        int sampleCursor = 0;

        var r1 = new CascadeResonator();
        var r2 = new CascadeResonator();
        var r3 = new CascadeResonator();
        var r4 = new CascadeResonator();
        var r5 = new CascadeResonator();
        var rNasalPole = new CascadeResonator();
        var rNasalZero = new AntiResonator();
        var rFricative = new BandpassResonator();
        var rBurst = new BandpassResonator();

        r1.SetParameters(500, 70, _sampleRate);
        r2.SetParameters(1500, 100, _sampleRate);
        r3.SetParameters(2500, 140, _sampleRate);
        r4.SetParameters(3600 * profile.FormantScale, 180, _sampleRate);
        r5.SetParameters(4500 * profile.FormantScale, 220, _sampleRate);
        rNasalPole.SetParameters(280, 80, _sampleRate);
        rNasalZero.SetParameters(1000, 120, _sampleRate);
        rFricative.SetParameters(5500, 1200, _sampleRate);
        rBurst.SetParameters(3500, 800, _sampleRate);

        float glottalPhase = 0.0f;
        float lipPrev = 0.0f;

        float curF1 = 500f, curF2 = 1500f, curF3 = 2500f;
        float curPitch = profile.BaseF0;

        // Control-rate exponential smoothing coefficients equivalent to per-sample 0.0013 / 0.0016 over 32 samples
        float formantControlAlpha = 1.0f - MathF.Pow(1.0f - 0.0013f, ControlRateSamples);
        float pitchControlAlpha = 1.0f - MathF.Pow(1.0f - 0.0016f, ControlRateSamples);

        var prng = new Random(42);
        float oq = profile.OpenQuotient;
        const float K_ret = 6.0f;
        float aRet = (oq * (2.0f / MathF.PI)) / ((1.0f - oq) * (1.0f - MathF.Exp(-K_ret)) / K_ret);
        float twoPi = 2.0f * MathF.PI;
        float invTwoPi = 1.0f / twoPi;
        float invSampleRate = 1.0f / _sampleRate;

        for (int tIdx = 0; tIdx < tokens.Count; tIdx++)
        {
            var tok = tokens[tIdx];
            var spec = tok.Spec;
            int tokenSamples = (int)(tok.DurationSec * _sampleRate);
            if (tokenSamples <= 0) continue;

            if (tok.IsPause)
            {
                // Properly drain acoustic vocal tract resonators with smooth cosine fade-out so pauses never click
                int drainSamples = Math.Min(tokenSamples, 96);
                for (int s = 0; s < drainSamples && (sampleCursor + s) < totalSamples; s++)
                {
                    float ring = r5.Process(r4.Process(r3.Process(r2.Process(r1.Process(0.0f)))));
                    float radiated = ring - 0.95f * lipPrev;
                    lipPrev = ring;
                    float fade = 0.5f * (1.0f + MathF.Cos(MathF.PI * (s + 1) / drainSamples));
                    float val = MathF.Tanh(radiated * fade * 0.50f * profile.Warmth);
                    output[sampleCursor + s] = Math.Clamp(val, -1.0f, 1.0f);
                }

                r1.Reset();
                r2.Reset();
                r3.Reset();
                r4.Reset();
                r5.Reset();
                rNasalPole.Reset();
                rNasalZero.Reset();
                rFricative.Reset();
                rBurst.Reset();
                lipPrev = 0.0f;
                glottalPhase = 0.0f;

                sampleCursor += tokenSamples;
                continue;
            }

            float targetStartF1 = spec.F1 * (spec.IsVoiced ? profile.FormantScale : 1.0f);
            float targetStartF2 = spec.F2 * profile.FormantScale;
            float targetStartF3 = spec.F3 * profile.FormantScale;
            float targetEndF1 = spec.F1End * (spec.IsVoiced ? profile.FormantScale : 1.0f);
            float targetEndF2 = spec.F2End * profile.FormantScale;
            float targetEndF3 = spec.F3End * profile.FormantScale;

            float targetF4 = spec.F4 * profile.FormantScale;
            float targetF5 = spec.F5 * profile.FormantScale;
            float targetPitch = tok.TargetF0 > 20.0f ? tok.TargetF0 : profile.BaseF0;

            r4.SetParameters(targetF4, 180, _sampleRate);
            r5.SetParameters(targetF5, 220, _sampleRate);

            if (spec.IsFricative)
                rFricative.SetParameters(spec.FricativeFreq, 1000, _sampleRate);

            bool isPlosive = spec.IsPlosive;
            int closureSamples = isPlosive ? (int)(tokenSamples * 0.60f) : 0;
            int burstSamples = isPlosive ? Math.Min(tokenSamples - closureSamples, (int)(0.006f * _sampleRate)) : 0;
            float invVotWindow = 1.0f / (0.015f * _sampleRate);

            if (isPlosive)
                rBurst.SetParameters(spec.FricativeFreq, 900, _sampleRate);

            int edgeSamples = Math.Min(tokenSamples / 4, 80);
            float invEdge = edgeSamples > 0 ? 1.0f / edgeSamples : 1.0f;
            float invTokenSamples = 1.0f / tokenSamples;
            float vibFreqRad = twoPi * profile.VibratoRate * invSampleRate;

            for (int s = 0; s < tokenSamples && (sampleCursor + s) < totalSamples; s++)
            {
                // Update F1/F2/F3 biquads at control rate (every 32 samples = 1.33 ms) instead of 72,000 trig+exp/sec
                if ((s & (ControlRateSamples - 1)) == 0)
                {
                    float tNorm = s * invTokenSamples;
                    float targetF1 = spec.IsDiphthong ? (targetStartF1 + (targetEndF1 - targetStartF1) * tNorm) : targetStartF1;
                    float targetF2 = spec.IsDiphthong ? (targetStartF2 + (targetEndF2 - targetStartF2) * tNorm) : targetStartF2;
                    float targetF3 = spec.IsDiphthong ? (targetStartF3 + (targetEndF3 - targetStartF3) * tNorm) : targetStartF3;

                    curF1 += (targetF1 - curF1) * formantControlAlpha;
                    curF2 += (targetF2 - curF2) * formantControlAlpha;
                    curF3 += (targetF3 - curF3) * formantControlAlpha;
                    curPitch += (targetPitch - curPitch) * pitchControlAlpha;

                    r1.SetParameters(curF1, spec.Bandwidth1, _sampleRate);
                    r2.SetParameters(curF2, spec.Bandwidth2, _sampleRate);
                    r3.SetParameters(curF3, spec.Bandwidth3, _sampleRate);
                }

                float voicedAcoustic = 0.0f;
                if (spec.IsVoiced)
                {
                    float vibrato = MathF.Sin(vibFreqRad * (sampleCursor + s)) * profile.VibratoDepth;
                    float jitter = ((float)prng.NextDouble() * 2.0f - 1.0f) * profile.JitterAmount * curPitch;
                    float instPitch = MathF.Max(50.0f, curPitch + vibrato + jitter);

                    glottalPhase += twoPi * instPitch * invSampleRate;
                    if (glottalPhase >= twoPi) glottalPhase -= twoPi;

                    float cyclePos = glottalPhase * invTwoPi;
                    float glottalPulse = cyclePos < oq
                        ? MathF.Sin(MathF.PI * (cyclePos / oq))
                        : -aRet * MathF.Exp(-((cyclePos - oq) / (1.0f - oq)) * K_ret);

                    float shimmer = 1.0f + ((float)prng.NextDouble() * 2.0f - 1.0f) * profile.ShimmerAmount;
                    float aspiration = ((float)prng.NextDouble() * 2.0f - 1.0f) * profile.Breathiness;
                    float excitation = (glottalPulse * shimmer + aspiration) * spec.VoicingGain;

                    if (isPlosive && s < closureSamples)
                        excitation *= 0.12f;

                    float sOut = r5.Process(r4.Process(r3.Process(r2.Process(r1.Process(excitation)))));
                    if (spec.IsNasal)
                    {
                        float nasalP = rNasalPole.Process(sOut);
                        sOut = rNasalZero.Process(nasalP) * 0.65f;
                    }
                    voicedAcoustic = sOut;
                }

                float unvoicedAcoustic = 0.0f;
                if (spec.NoiseGain > 0.01f)
                {
                    float rawNoise = (float)prng.NextDouble() * 2.0f - 1.0f;
                    if (isPlosive)
                    {
                        if (s >= closureSamples && s < closureSamples + burstSamples)
                        {
                            float burstEnv = 1.0f - (float)(s - closureSamples) / burstSamples;
                            unvoicedAcoustic = rBurst.Process(rawNoise * burstEnv * spec.NoiseGain * 2.2f);
                        }
                        else if (s >= closureSamples + burstSamples)
                        {
                            float votDecay = MathF.Max(0.0f, 1.0f - (s - closureSamples - burstSamples) * invVotWindow);
                            unvoicedAcoustic = rawNoise * votDecay * spec.NoiseGain * 0.35f;
                        }
                    }
                    else
                    {
                        unvoicedAcoustic = rFricative.Process(rawNoise * spec.NoiseGain);
                    }
                }

                float acousticTotal = voicedAcoustic + unvoicedAcoustic;
                float radiated = acousticTotal - 0.95f * lipPrev;
                lipPrev = acousticTotal;

                float envelope = 1.0f;
                if (s < edgeSamples) envelope = s * invEdge;
                else if (s > tokenSamples - edgeSamples) envelope = (tokenSamples - s) * invEdge;

                float sampleVal = radiated * envelope * tok.StressEmphasis * 0.50f;
                output[sampleCursor + s] = Math.Clamp(MathF.Tanh(sampleVal * profile.Warmth), -1.0f, 1.0f);
            }

            sampleCursor += tokenSamples;
        }

        if (totalSamples > 4)
        {
            float prev = output[0];
            for (int i = 1; i < totalSamples; i++)
            {
                float cur = output[i];
                output[i] = 0.85f * cur + 0.15f * prev;
                prev = cur;
            }
        }

        return output;
    }
}
