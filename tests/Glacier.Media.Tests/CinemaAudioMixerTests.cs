namespace Glacier.Media.Tests;

using System;
using Glacier.Media.Audio;
using Xunit;
using Xunit.Abstractions;

public sealed class CinemaAudioMixerTests
{
    private readonly ITestOutputHelper _output;

    public CinemaAudioMixerTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void CinemaAudioMixer_JLcut_SidechainDuck_Reverb_AndLufsMaster()
    {
        const int sr = CinemaAudioMixer.TargetSampleRate;
        var mixer = new CinemaAudioMixer
        {
            TargetLufs = -14.0f,
            PeakCeilingDb = -1.0f,
            ScoreDuckDb = -6.0f,
        };

        // 6-second continuous score bed
        float[] score = CinemaSoundscapeSynthesizer.GenerateDarkCelloScore(6.0, climaxSec: 4.5, seed: 7);
        mixer.AddClip(new CinemaAudioClip
        {
            Samples = score,
            SampleRate = sr,
            Channels = 2,
            StartSec = 0.0,
            Bus = CinemaAudioBus.Score,
            GainDb = -6.0f,
        });

        // 24 kHz mono speech burst placed at exact J-cut offset 2.00 s with concrete reverb + polish
        var speech = new float[24_000 * 2];
        for (int i = 0; i < speech.Length; i++)
        {
            float t = i / 24_000f;
            speech[i] = 0.35f * (MathF.Sin(2f * MathF.PI * 176f * t) + 0.4f * MathF.Sin(2f * MathF.PI * 352f * t));
        }
        mixer.AddClip(new CinemaAudioClip
        {
            Samples = speech,
            SampleRate = 24_000,
            Channels = 1,
            StartSec = 2.0,
            Bus = CinemaAudioBus.Dialogue,
            GainDb = 0.0f,
            ApplyRoomReverb = true,
            RoomReverbWet = 0.16f,
            ApplyDialoguePolish = true,
        });

        // Coastal ambience + relay foley
        mixer.AddClip(new CinemaAudioClip
        {
            Samples = CinemaSoundscapeSynthesizer.GenerateCoastalStormBed(6.0, 0.5f, 11),
            SampleRate = sr,
            Channels = 2,
            StartSec = 0.0,
            Bus = CinemaAudioBus.Ambience,
            GainDb = -14.0f,
        });
        mixer.AddClip(new CinemaAudioClip
        {
            Samples = CinemaSoundscapeSynthesizer.GenerateFoleyEvent(CinemaFoleyKind.RelayClack, 1.0, 12),
            SampleRate = sr,
            Channels = 2,
            StartSec = 4.6,
            Bus = CinemaAudioBus.Foley,
            GainDb = -3.0f,
        });

        CinemaMixResult result = mixer.Mix(6.0);
        Assert.Equal(sr, result.SampleRate);
        Assert.Equal(2, result.Channels);
        Assert.Equal(6 * sr * 2, result.InterleavedStereo.Length);
        foreach (float v in result.InterleavedStereo) Assert.True(float.IsFinite(v));

        _output.WriteLine($"Master LUFS={result.IntegratedLufs:F2}, Peak={result.TruePeakDb:F2} dBTP, MaxScoreDuck={result.MaxScoreDuckDb:F2} dB");
        Assert.InRange(result.IntegratedLufs, -15.5, -12.5);
        Assert.True(result.TruePeakDb <= -0.9, $"Expected true peak <= -0.9 dBTP, got {result.TruePeakDb:F2}");
        Assert.True(result.MaxScoreDuckDb <= -4.0, $"Expected sidechain duck <= -4.0 dB, got {result.MaxScoreDuckDb:F2}");
    }

    [Fact]
    public void CinemaSoundscapeSynthesizer_AllStemsFiniteAndNonSilent()
    {
        CheckStem("Storm", CinemaSoundscapeSynthesizer.GenerateCoastalStormBed(1.5, 0.8f));
        CheckStem("Rain", CinemaSoundscapeSynthesizer.GenerateRainOnGlass(1.5, 0.7f));
        CheckStem("RoomTone", CinemaSoundscapeSynthesizer.GenerateCorridorRoomTone(2.0, 0.4, 1.6));
        CheckStem("Score", CinemaSoundscapeSynthesizer.GenerateDarkCelloScore(2.0, 1.5));
        foreach (CinemaFoleyKind kind in Enum.GetValues<CinemaFoleyKind>())
            CheckStem(kind.ToString(), CinemaSoundscapeSynthesizer.GenerateFoleyEvent(kind, 1.0));
    }

    private void CheckStem(string name, float[] stereo)
    {
        double sumSq = 0;
        foreach (float v in stereo)
        {
            Assert.True(float.IsFinite(v), $"Non-finite sample in {name}");
            sumSq += (double)v * v;
        }
        double rms = Math.Sqrt(sumSq / stereo.Length);
        _output.WriteLine($"Stem {name}: len={stereo.Length / 2}f rms={rms:F5}");
        Assert.True(rms > 1e-4, $"Stem {name} appears silent (rms={rms})");
    }
}
