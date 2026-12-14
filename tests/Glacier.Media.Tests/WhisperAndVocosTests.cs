namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Media.Audio;
using Glacier.Media.Audio.Vocoders;
using Glacier.Media.Audio.Whisper;
using Xunit;
using Xunit.Abstractions;

#pragma warning disable GLACIER_EXP001

public sealed unsafe class WhisperAndVocosTests
{
    private readonly ITestOutputHelper _output;

    public WhisperAndVocosTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // ════════════════════════════════════════════════════════════════════════
    // 1. WhisperConfig Presets & JSON Loading
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void WhisperConfig_PresetsAndJson_MatchCanonicalArchitectures()
    {
        var tiny = WhisperConfig.Create(WhisperModelPreset.Tiny);
        Assert.Equal(80, tiny.NumMelBins);
        Assert.Equal(384, tiny.DModel);
        Assert.Equal(4, tiny.EncoderLayers);
        Assert.Equal(4, tiny.DecoderLayers);
        Assert.Equal(6, tiny.EncoderAttentionHeads);
        Assert.Equal(51865, tiny.VocabSize);
        Assert.Equal(50364, tiny.TimestampBeginTokenId);

        var baseCfg = WhisperConfig.Create(WhisperModelPreset.Base);
        Assert.Equal(512, baseCfg.DModel);
        Assert.Equal(6, baseCfg.EncoderLayers);
        Assert.Equal(6, baseCfg.DecoderLayers);

        var small = WhisperConfig.Create(WhisperModelPreset.Small);
        Assert.Equal(768, small.DModel);
        Assert.Equal(12, small.EncoderLayers);

        var medium = WhisperConfig.Create(WhisperModelPreset.Medium);
        Assert.Equal(1024, medium.DModel);
        Assert.Equal(24, medium.EncoderLayers);

        var largeV3 = WhisperConfig.Create(WhisperModelPreset.LargeV3);
        Assert.Equal(128, largeV3.NumMelBins);
        Assert.Equal(1280, largeV3.DModel);
        Assert.Equal(32, largeV3.EncoderLayers);
        Assert.Equal(32, largeV3.DecoderLayers);
        Assert.Equal(51866, largeV3.VocabSize);
        Assert.Equal(50365, largeV3.TimestampBeginTokenId);

        var turbo = WhisperConfig.Create(WhisperModelPreset.LargeV3Turbo);
        Assert.Equal(128, turbo.NumMelBins);
        Assert.Equal(1280, turbo.DModel);
        Assert.Equal(32, turbo.EncoderLayers);
        Assert.Equal(4, turbo.DecoderLayers);
        Assert.Equal(20, turbo.EncoderAttentionHeads);
        Assert.Equal(20, turbo.DecoderAttentionHeads);
        Assert.Equal(51866, turbo.VocabSize);
        Assert.Equal(50365, turbo.TimestampBeginTokenId);

        // Reflection-free Native AOT config.json parsing
        string json = """
        {
          "_name_or_path": "openai/whisper-large-v3-turbo",
          "d_model": 1280,
          "encoder_layers": 32,
          "decoder_layers": 4,
          "encoder_attention_heads": 20,
          "decoder_attention_heads": 20,
          "encoder_ffn_dim": 5120,
          "decoder_ffn_dim": 5120,
          "num_mel_bins": 128,
          "max_source_positions": 1500,
          "max_target_positions": 448,
          "vocab_size": 51866
        }
        """;
        var parsed = WhisperConfig.ParseJson(json);
        Assert.Equal(128, parsed.NumMelBins);
        Assert.Equal(32, parsed.EncoderLayers);
        Assert.Equal(4, parsed.DecoderLayers);
        Assert.Equal(51866, parsed.VocabSize);
        Assert.Equal(50365, parsed.TimestampBeginTokenId);
    }

    // ════════════════════════════════════════════════════════════════════════
    // 2. WhisperTokenizer: GPT-2 Byte-Level BPE, Languages & 20ms Timestamps
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void WhisperTokenizer_Gpt2ByteBpeAndTimestampSegments_DecodeExactUtf8AndTimings()
    {
        var cfg = CreateTinySyntheticConfig(dModel: 32, vocabSize: 64);

        string[] vocab = new string[cfg.VocabSize];
        vocab[0] = WhisperTokenizer.EncodeTextToGpt2Bpe("Hello");
        vocab[1] = WhisperTokenizer.EncodeTextToGpt2Bpe(" world");
        vocab[2] = WhisperTokenizer.EncodeTextToGpt2Bpe(" café");
        vocab[3] = WhisperTokenizer.EncodeTextToGpt2Bpe(" 東京");
        vocab[4] = WhisperTokenizer.EncodeTextToGpt2Bpe("!");

        var tok = WhisperTokenizer.CreateFromTokens(vocab, cfg);

        // Verify GPT-2 byte-level BPE space marker 'Ġ' and UTF-8 round-trip
        Assert.StartsWith("\u0120", vocab[1]); // ' ' -> 'Ġ'
        string decoded = tok.Decode([0, 1, 2, 3, 4], skipSpecialTokens: true);
        Assert.Equal("Hello world café 東京!", decoded);

        // Verify 20ms timestamp conversion & segment parsing
        int ts000 = tok.SecondsToTimestampToken(0.00);
        int ts010 = tok.SecondsToTimestampToken(0.10);
        int ts014 = tok.SecondsToTimestampToken(0.14);
        int ts026 = tok.SecondsToTimestampToken(0.26);

        Assert.Equal(0.00, tok.TimestampToSeconds(ts000), precision: 4);
        Assert.Equal(0.10, tok.TimestampToSeconds(ts010), precision: 4);
        Assert.Equal(0.14, tok.TimestampToSeconds(ts014), precision: 4);
        Assert.Equal(0.26, tok.TimestampToSeconds(ts026), precision: 4);

        int[] tokenStream = [ts000, 0, 1, ts010, ts014, 2, 4, ts026, cfg.EotTokenId];
        var (fullText, segments) = tok.ParseSegments(tokenStream, timeOffsetSeconds: 10.0);

        Assert.Equal("Hello world café!", fullText);
        Assert.Equal(2, segments.Count);
        Assert.Equal("Hello world", segments[0].Text);
        Assert.Equal(10.00, segments[0].StartSeconds, precision: 3);
        Assert.Equal(10.10, segments[0].EndSeconds, precision: 3);
        Assert.Equal("café!", segments[1].Text);
        Assert.Equal(10.14, segments[1].StartSeconds, precision: 3);
        Assert.Equal(10.26, segments[1].EndSeconds, precision: 3);

        // Verify Large-v3-Turbo 100-language table & JSON loaders (vocab.json + tokenizer.json)
        var v3Tok = WhisperTokenizer.CreateDefault(WhisperConfig.CreateLargeV3Turbo());
        Assert.True(v3Tok.TryGetLanguageTokenId("en", out int enId));
        Assert.True(v3Tok.TryGetLanguageTokenId("yue", out int yueId));
        Assert.Equal(50259, enId);
        Assert.Equal(50358, yueId);

        string vocabJson = $$"""{"{{vocab[0]}}":0,"{{vocab[1]}}":1}""";
        var fromVocab = WhisperTokenizer.FromJson(vocabJson, cfg);
        Assert.Equal("Hello world", fromVocab.Decode([0, 1]));

        string hfTokJson = $$$"""{"model":{"vocab":{"{{{vocab[0]}}}":0}},"added_tokens":[{"id":1,"content":"{{{vocab[1]}}}"}]}""";
        var fromHfTok = WhisperTokenizer.FromJson(hfTokJson, cfg);
        Assert.Equal("Hello world", fromHfTok.Decode([0, 1]));
    }

    // ════════════════════════════════════════════════════════════════════════
    // 3. WhisperModel SafeTensors (F32 & F16): E2E, KV-Cache Parity, Beam & Guard
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void WhisperModel_SyntheticSafetensors_F32AndF16_KvCacheParityGreedyBeamAndRepetitionGuard()
    {
        string f32Path = Path.Combine(Path.GetTempPath(), $"glacier_whisper_f32_{Guid.NewGuid():N}.safetensors");
        string f16Path = Path.Combine(Path.GetTempPath(), $"glacier_whisper_f16_{Guid.NewGuid():N}.safetensors");

        try
        {
            var cfg = CreateTinySyntheticConfig(dModel: 32, vocabSize: 64, encLayers: 2, decLayers: 2, ffnDim: 64);
            WriteSyntheticWhisperSafetensors(f32Path, cfg, dtype: "F32", seed: 101);
            WriteSyntheticWhisperSafetensors(f16Path, cfg, dtype: "F16", seed: 101);

            var tok = CreateTestTokenizer(cfg);
            using var modelF32 = WhisperModel.OpenSafetensors(f32Path, cfg, tok);
            using var modelF16 = WhisperModel.OpenSafetensors(f16Path, cfg, tok);

            // Generate 0.4s deterministic harmonic speech-like audio (16 kHz)
            float[] audio16k = BuildHarmonicSignal(sampleRate: 16000, durationSeconds: 0.40);
            var (mel, melFrames) = modelF32.ExtractMel(audio16k, 16000, padToWindow: false);
            Assert.True(melFrames >= 30);

            WhisperEncoderOutput encF32 = modelF32.Encode(mel, melFrames);
            WhisperEncoderOutput encF16 = modelF16.Encode(mel, melFrames);
            Assert.Equal((melFrames + 1) / 2, encF32.EncLen);

            // 1. Exact KV-cache parity: incremental cached decode == uncached full prefix (< 1e-5) on BOTH F32 & F16!
            int[] prefix = [cfg.SotTokenId, cfg.SotTokenId + 1, cfg.TranscribeTokenId, 0, 1, 2];
            VerifyKvCacheExactParity(modelF32, encF32, prefix, maxAllowedDiff: 1e-5f, label: "SafeTensors-F32");
            VerifyKvCacheExactParity(modelF16, encF16, prefix, maxAllowedDiff: 1e-5f, label: "SafeTensors-F16");

            // 2. F32 vs F16 numerical parity
            float[] logitsF32 = new float[cfg.VocabSize];
            float[] logitsF16 = new float[cfg.VocabSize];
            modelF32.DecodePrefixUncached(prefix, encF32, logitsF32);
            modelF16.DecodePrefixUncached(prefix, encF16, logitsF16);

            float maxF16Diff = 0f;
            for (int i = 0; i < logitsF32.Length; i++)
            {
                Assert.True(float.IsFinite(logitsF32[i]) && float.IsFinite(logitsF16[i]));
                float d = MathF.Abs(logitsF32[i] - logitsF16[i]);
                if (d > maxF16Diff) maxF16Diff = d;
            }
            _output.WriteLine($"[Whisper SafeTensors] F32 vs F16 MaxLogitDiff={maxF16Diff:E3}, EncLen={encF32.EncLen}");
            Assert.True(maxF16Diff < 5e-2f, $"F16 logits drifted too far from F32: {maxF16Diff}");

            // 3. Greedy vs Beam Search + AlignAtt cross-attention capture
            var greedyTrace = modelF32.DecodeWindow(encF32, new WhisperDecodeOptions
            {
                Language = "en",
                IncludeTimestamps = true,
                BeamSize = 1,
                MaxNewTokens = 10,
                CaptureCrossAttention = true
            });
            Assert.Equal(greedyTrace.GeneratedTokens.Length, greedyTrace.CrossAttentionFrames.Length);
            Assert.InRange(greedyTrace.NoSpeechProbability, 0.0f, 1.0f);
            foreach (float f in greedyTrace.CrossAttentionFrames)
                Assert.InRange(f, 0.0f, encF32.EncLen - 1);

            var beamTrace = modelF32.DecodeWindow(encF32, new WhisperDecodeOptions
            {
                Language = "en",
                IncludeTimestamps = true,
                BeamSize = 3,
                MaxNewTokens = 10,
                CaptureCrossAttention = true
            });
            Assert.Equal(beamTrace.GeneratedTokens.Length, beamTrace.CrossAttentionFrames.Length);
            Assert.NotNull(beamTrace.Result);

            // 4. Resampling 24 kHz -> 16 kHz end-to-end Transcribe
            float[] audio24k = BuildHarmonicSignal(sampleRate: 24000, durationSeconds: 0.35);
            TranscriptionResult res24k = modelF32.Transcribe(audio24k, sampleRate: 24000, new WhisperDecodeOptions { MaxNewTokens = 8 });
            Assert.NotNull(res24k);
            Assert.NotNull(res24k.DurationSeconds);
            Assert.InRange(res24k.DurationSeconds!.Value, 0.30, 0.40);

            // 5. Repetition guard verification (1-gram, 2-gram, 3-gram)
            Assert.True(WhisperModel.HasRunawayRepetition([5, 5, 5], maxNgram: 3, maxRepeats: 3));
            Assert.True(WhisperModel.HasRunawayRepetition([1, 2, 1, 2, 1, 2], maxNgram: 3, maxRepeats: 3));
            Assert.True(WhisperModel.HasRunawayRepetition([4, 5, 6, 4, 5, 6, 4, 5, 6], maxNgram: 3, maxRepeats: 3));
            Assert.False(WhisperModel.HasRunawayRepetition([1, 2, 3, 1, 2, 4], maxNgram: 3, maxRepeats: 3));
        }
        finally
        {
            if (File.Exists(f32Path)) File.Delete(f32Path);
            if (File.Exists(f16Path)) File.Delete(f16Path);
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    // 4. WhisperModel GGUF (Q8_0 & Q4_K): Direct Quantized MatMul & KV Parity
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void WhisperModel_SyntheticGguf_Q8_0AndQ4_K_DirectQuantizedInferenceAndKvCacheParity()
    {
        string q8Path = Path.Combine(Path.GetTempPath(), $"glacier_whisper_q8_{Guid.NewGuid():N}.gguf");
        string q4kPath = Path.Combine(Path.GetTempPath(), $"glacier_whisper_q4k_{Guid.NewGuid():N}.gguf");

        try
        {
            // Q8_0 requires multiples of 32; Q4_K requires multiples of 256
            var cfgQ8 = CreateTinySyntheticConfig(dModel: 64, vocabSize: 64, encLayers: 1, decLayers: 1, ffnDim: 128);
            var cfgQ4K = CreateTinySyntheticConfig(dModel: 256, vocabSize: 64, encLayers: 1, decLayers: 1, ffnDim: 256);

            WriteSyntheticWhisperGguf(q8Path, cfgQ8, GgufType.Q8_0, seed: 202);
            WriteSyntheticWhisperGguf(q4kPath, cfgQ4K, GgufType.Q4_K, seed: 303);

            float[] audio = BuildHarmonicSignal(sampleRate: 16000, durationSeconds: 0.30);

            // Q8_0 GGUF
            using (var modelQ8 = WhisperModel.Open(q8Path))
            {
                Assert.Contains("Q8_0", modelQ8.ActiveBackend);
                Assert.Equal(64, modelQ8.Config.DModel);
                Assert.Equal(64, modelQ8.Config.VocabSize);

                var (mel, melFrames) = modelQ8.ExtractMel(audio, 16000);
                WhisperEncoderOutput enc = modelQ8.Encode(mel, melFrames);
                int[] prefix = [modelQ8.Config.SotTokenId, modelQ8.Config.SotTokenId + 1, modelQ8.Config.TranscribeTokenId, 0, 1];
                VerifyKvCacheExactParity(modelQ8, enc, prefix, maxAllowedDiff: 1e-5f, label: "GGUF-Q8_0");

                TranscriptionResult res = modelQ8.Transcribe(audio, 16000, new WhisperDecodeOptions { MaxNewTokens = 6 });
                Assert.NotNull(res);
                Assert.NotNull(res.Segments);
            }

            // Q4_K GGUF
            using (var modelQ4K = WhisperModel.Open(q4kPath))
            {
                Assert.Contains("Q4_K", modelQ4K.ActiveBackend);
                Assert.Equal(256, modelQ4K.Config.DModel);
                Assert.Equal(256, modelQ4K.Config.EncoderFfnDim);

                var (mel, melFrames) = modelQ4K.ExtractMel(audio, 16000);
                WhisperEncoderOutput enc = modelQ4K.Encode(mel, melFrames);
                int[] prefix = [modelQ4K.Config.SotTokenId, modelQ4K.Config.SotTokenId + 1, modelQ4K.Config.TranscribeTokenId, 0, 1];
                VerifyKvCacheExactParity(modelQ4K, enc, prefix, maxAllowedDiff: 1e-5f, label: "GGUF-Q4_K");

                TranscriptionResult res = modelQ4K.Transcribe(audio, 16000, new WhisperDecodeOptions { MaxNewTokens = 6 });
                Assert.NotNull(res);
                Assert.NotNull(res.Segments);
            }
        }
        finally
        {
            if (File.Exists(q8Path)) File.Delete(q8Path);
            if (File.Exists(q4kPath)) File.Delete(q4kPath);
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    // 5. WhisperEngine Local Model Wiring & Backward-Compatible Remote Behavior
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public async Task WhisperEngine_LocalSafetensorsAndGguf_EnablesLocalDecodingWithoutHttp()
    {
        string stPath = Path.Combine(Path.GetTempPath(), $"glacier_whisper_eng_st_{Guid.NewGuid():N}.safetensors");
        string ggufPath = Path.Combine(Path.GetTempPath(), $"glacier_whisper_eng_gguf_{Guid.NewGuid():N}.gguf");

        try
        {
            var cfg = CreateTinySyntheticConfig(dModel: 32, vocabSize: 64, encLayers: 1, decLayers: 1, ffnDim: 64);
            WriteSyntheticWhisperSafetensors(stPath, cfg, dtype: "F32", seed: 404);
            WriteSyntheticWhisperGguf(ggufPath, CreateTinySyntheticConfig(dModel: 64, vocabSize: 64, encLayers: 1, decLayers: 1, ffnDim: 128), GgufType.Q8_0, seed: 505);

            float[] audio = BuildHarmonicSignal(sampleRate: 16000, durationSeconds: 0.25);

            // Via WhisperEngineOptions.ModelPath (.safetensors)
            using (var engineSt = new WhisperEngine(new WhisperEngineOptions
            {
                ModelPath = stPath,
                LocalConfig = cfg,
                DecodeOptions = new WhisperDecodeOptions { MaxNewTokens = 6 }
            }))
            {
                Assert.True(engineSt.SupportsLocalDecoding);
                Assert.False(engineSt.RequiresRemoteEndpoint);
                Assert.False(engineSt.HasRemoteClient);
                Assert.StartsWith("LocalWhisper", engineSt.ActiveBackend);
                Assert.Equal(1, engineSt.EncoderLayers);
                Assert.Equal(1, engineSt.DecoderLayers);

                TranscriptionResult detailed = await engineSt.TranscribeDetailedAsync(audio, 16000, "en");
                Assert.NotNull(detailed);
                Assert.NotNull(detailed.DurationSeconds);
                Assert.True(detailed.DurationSeconds > 0.2);

                string text = await engineSt.TranscribeAsync(audio, 16000, "en");
                Assert.Equal(detailed.Text, text);
            }

            // Via direct string constructor auto-detecting local .gguf path
            using (var engineGguf = new WhisperEngine(ggufPath))
            {
                Assert.True(engineGguf.SupportsLocalDecoding);
                Assert.False(engineGguf.RequiresRemoteEndpoint);
                Assert.Contains("Q8_0", engineGguf.ActiveBackend);

                TranscriptionResult res = await engineGguf.TranscribeDetailedAsync(audio, 16000);
                Assert.NotNull(res);
                engineGguf.Dispose();
                await Assert.ThrowsAsync<ObjectDisposedException>(() => engineGguf.TranscribeAsync(audio, 16000));
            }

            // Offline unconfigured WhisperEngine retains exact backward-compatible flags
            using var offline = new WhisperEngine(new WhisperEngineOptions { AutoDiscoverNpu = false });
            Assert.False(offline.SupportsLocalDecoding);
            Assert.True(offline.RequiresRemoteEndpoint);
        }
        finally
        {
            if (File.Exists(stPath)) File.Delete(stPath);
            if (File.Exists(ggufPath)) File.Delete(ggufPath);
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    // 6. WhisperStreamingSession: LocalAgreement-2 + AlignAtt Frame Horizon
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void WhisperStreamingSession_LocalAgreement2AndAlignAtt_GatesCommitsStablyAndRunsLiveModel()
    {
        var cfg = CreateTinySyntheticConfig(dModel: 32, vocabSize: 64, encLayers: 1, decLayers: 1, ffnDim: 64);
        string[] vocab = new string[cfg.VocabSize];
        vocab[0] = WhisperTokenizer.EncodeTextToGpt2Bpe("Hello");
        vocab[1] = WhisperTokenizer.EncodeTextToGpt2Bpe(" world");
        vocab[2] = WhisperTokenizer.EncodeTextToGpt2Bpe(" today");
        vocab[3] = WhisperTokenizer.EncodeTextToGpt2Bpe(" tomorrow");
        vocab[4] = WhisperTokenizer.EncodeTextToGpt2Bpe(" friend");
        var tok = WhisperTokenizer.CreateFromTokens(vocab, cfg);

        // Scripted sequence of rolling windows to prove BOTH LocalAgreement-2 AND AlignAtt gating
        var scripted = new Queue<WhisperWindowHypothesis>(new[]
        {
            // Window 1 (encFrames=20, safeCutoff=16): first pass -> LocalAgreement-2 must commit 0 tokens!
            new WhisperWindowHypothesis([0, 1, 2], [3f, 9f, 18f], EncoderFrames: 20),
            // Window 2 (encFrames=20, safeCutoff=16): agrees on [0, 1] (frames 3, 9 < 16), token 3 replaces 2 at frame 18 >= 16
            new WhisperWindowHypothesis([0, 1, 3], [3f, 9f, 18f], EncoderFrames: 20),
            // Window 3 (encFrames=21, safeCutoff=17): agrees on token 3, BUT AlignAtt frame 18 >= 17 must STILL hold token 3 back!
            new WhisperWindowHypothesis([0, 1, 3], [3f, 9f, 18f], EncoderFrames: 21),
            // Window 4 (encFrames=26, safeCutoff=22): audio advanced -> frame 18 < 22 -> commits token 3, holds token 4 (frame 24 >= 22)
            new WhisperWindowHypothesis([0, 1, 3, 4], [3f, 9f, 18f, 24f], EncoderFrames: 26)
        });

        var session = new WhisperStreamingSession(
            tok,
            _ => scripted.Dequeue(),
            new WhisperStreamingOptions
            {
                MinAgreementCount = 2,
                EnableAlignAtt = true,
                AlignAttFrameHorizon = 4,
                MinAudioSamples = 800
            });

        float[] chunk = new float[1600];

        // Window 1: 0 commits (waiting for 2nd agreeing window)
        session.PushAudio(chunk);
        var u1 = session.ProcessWindow();
        Assert.Empty(u1.CommittedTokens);
        Assert.Equal("", u1.CommittedText);
        Assert.Equal("Hello world today", u1.TentativeText);

        // Window 2: LocalAgreement-2 commits "Hello world", holds "tomorrow"
        session.PushAudio(chunk);
        var u2 = session.ProcessWindow();
        Assert.Equal(2, u2.CommittedTokens.Count);
        Assert.Equal("Hello world", u2.CommittedText);
        Assert.Equal("Hello world", u2.NewCommittedText);
        Assert.Equal("tomorrow", u2.TentativeText);

        // Window 3: LocalAgreement-2 matches token 3, but AlignAtt (18 >= 17) holds it tentative!
        session.PushAudio(chunk);
        var u3 = session.ProcessWindow();
        Assert.Equal(2, u3.CommittedTokens.Count);
        Assert.Equal("", u3.NewCommittedText);
        Assert.Equal("tomorrow", u3.TentativeText);

        // Window 4: AlignAtt frame horizon passes 18 (< 22) -> commits " tomorrow", holds "friend"
        session.PushAudio(chunk);
        var u4 = session.ProcessWindow();
        Assert.Equal(3, u4.CommittedTokens.Count);
        Assert.Equal("Hello world tomorrow", u4.CommittedText);
        Assert.Equal(" tomorrow", u4.NewCommittedText);
        Assert.Equal("friend", u4.TentativeText);

        // Flush commits remaining tentative tail cleanly
        var finalUpdate = session.Flush();
        Assert.Equal(4, finalUpdate.CommittedTokens.Count);
        Assert.Equal("Hello world tomorrow friend", finalUpdate.CommittedText);
        Assert.Equal("", finalUpdate.TentativeText);

        // Live integration with synthetic WhisperModel
        string stPath = Path.Combine(Path.GetTempPath(), $"glacier_whisper_stream_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSyntheticWhisperSafetensors(stPath, cfg, dtype: "F32", seed: 606);
            using var model = WhisperModel.OpenSafetensors(stPath, cfg, tok);
            var liveSession = new WhisperStreamingSession(model, new WhisperStreamingOptions
            {
                MinAgreementCount = 2,
                EnableAlignAtt = true,
                AlignAttFrameHorizon = 3,
                MinAudioSamples = 1600,
                DecodeOptions = new WhisperDecodeOptions { MaxNewTokens = 6 }
            });

            int prevCommitted = 0;
            for (int step = 0; step < 3; step++)
            {
                liveSession.PushAudio(BuildHarmonicSignal(16000, 0.15));
                var upd = liveSession.ProcessWindow();
                Assert.True(upd.CommittedTokens.Count >= prevCommitted, "Committed token count must be monotonically non-decreasing.");
                Assert.True(upd.EncoderFrames > 0);
                prevCommitted = upd.CommittedTokens.Count;
            }

            var flushed = liveSession.Flush();
            Assert.True(flushed.CommittedTokens.Count >= prevCommitted);
            Assert.Empty(flushed.TentativeTokens);

            liveSession.Reset();
            Assert.Equal(0, liveSession.BufferedSamples);
            Assert.Empty(liveSession.CommittedTokens);
        }
        finally
        {
            if (File.Exists(stPath)) File.Delete(stPath);
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    // 7. VocosVocoder (ICLR 2024 ConvNeXt1D + SgemmNT + iSTFT): F32/F16 & RTF
    // ════════════════════════════════════════════════════════════════════════

    [Fact]
    public void VocosVocoder_SyntheticSafetensors_F32AndF16_ParityBoundedWaveformAndRealtimeThroughput()
    {
        string f32Path = Path.Combine(Path.GetTempPath(), $"glacier_vocos_f32_{Guid.NewGuid():N}.safetensors");
        string f16Path = Path.Combine(Path.GetTempPath(), $"glacier_vocos_f16_{Guid.NewGuid():N}.safetensors");
        string benchPath = Path.Combine(Path.GetTempPath(), $"glacier_vocos_bench_{Guid.NewGuid():N}.safetensors");

        try
        {
            var cfg = new VocosConfig
            {
                InputChannels = 80,
                Dim = 128,
                IntermediateDim = 384,
                NumLayers = 4,
                KernelSize = 7,
                NFft = 512,
                HopLength = 128,
                SampleRate = 24000
            };

            WriteSyntheticVocosSafetensors(f32Path, cfg, dtype: "F32", seed: 707);
            WriteSyntheticVocosSafetensors(f16Path, cfg, dtype: "F16", seed: 707);

            using var vocosF32 = new VocosVocoder(f32Path);
            using var vocosF16 = new VocosVocoder(f16Path);

            Assert.Equal(cfg.InputChannels, vocosF32.InputChannels);
            Assert.Equal(cfg.Dim, vocosF32.Config.Dim);
            Assert.Equal(cfg.IntermediateDim, vocosF32.Config.IntermediateDim);
            Assert.Equal(cfg.NumLayers, vocosF32.Config.NumLayers);
            Assert.Equal(cfg.NFft, vocosF32.NFft);
            Assert.Equal(cfg.HopLength, vocosF32.HopLength);

            int numFrames = 48;
            float[] mel = new float[cfg.InputChannels * numFrames];
            for (int c = 0; c < cfg.InputChannels; c++)
                for (int t = 0; t < numFrames; t++)
                    mel[c * numFrames + t] = -2.0f + 0.8f * MathF.Sin(0.15f * t + 0.09f * c);

            float[] wavF32 = vocosF32.Synthesize(mel, numFrames);
            float[] wavF16 = vocosF16.Synthesize(mel, numFrames);

            Assert.Equal((numFrames - 1) * cfg.HopLength, wavF32.Length);
            Assert.Equal(wavF32.Length, wavF16.Length);

            double sumSq = 0.0, dot = 0.0, normA = 0.0, normB = 0.0;
            float maxDiff = 0f;
            for (int i = 0; i < wavF32.Length; i++)
            {
                float a = wavF32[i], b = wavF16[i];
                Assert.True(float.IsFinite(a) && float.IsFinite(b));
                Assert.InRange(a, -1.0f, 1.0f);
                Assert.InRange(b, -1.0f, 1.0f);
                sumSq += a * a;
                dot += a * b;
                normA += a * a;
                normB += b * b;
                float d = MathF.Abs(a - b);
                if (d > maxDiff) maxDiff = d;
            }

            double rms = Math.Sqrt(sumSq / wavF32.Length);
            double cosSim = dot / (Math.Sqrt(normA * normB) + 1e-12);
            Assert.True(rms > 1e-4, $"Vocos waveform unexpectedly silent (RMS={rms:E3})");
            Assert.True(cosSim > 0.995, $"Vocos F32 vs F16 cosine similarity too low: {cosSim:F6} (maxDiff={maxDiff:E3})");

            // Verify FrameMajor overload matches ChannelFirst bit-identically
            float[] melFrameMajor = new float[numFrames * cfg.InputChannels];
            for (int t = 0; t < numFrames; t++)
                for (int c = 0; c < cfg.InputChannels; c++)
                    melFrameMajor[t * cfg.InputChannels + c] = mel[c * numFrames + t];
            float[] wavFromFm = vocosF32.SynthesizeFrameMajor(melFrameMajor, numFrames);
            Assert.Equal(wavF32, wavFromFm);

            // Verify 1-frame edge case returns finite HopLength samples
            float[] singleMel = new float[cfg.InputChannels];
            float[] singleWav = vocosF32.Synthesize(singleMel, 1);
            Assert.Equal(cfg.HopLength, singleWav.Length);
            Assert.All(singleWav, v => Assert.True(float.IsFinite(v) && v >= -1f && v <= 1f));

            // Real-time CPU throughput check on production-shaped 24 kHz Vocos (256 dim, 768 inter, 6 blocks, 1024 nFft, 256 hop, 2.0s audio)
            var benchCfg = new VocosConfig
            {
                InputChannels = 100,
                Dim = 256,
                IntermediateDim = 768,
                NumLayers = 6,
                KernelSize = 7,
                NFft = 1024,
                HopLength = 256,
                SampleRate = 24000
            };
            WriteSyntheticVocosSafetensors(benchPath, benchCfg, dtype: "F16", seed: 808);
            using var vocosBench = new VocosVocoder(benchPath, benchCfg);

            int benchFrames = 188; // ~2.0s @ 24 kHz (hop=256)
            float[] benchMel = new float[benchCfg.InputChannels * benchFrames];
            for (int i = 0; i < benchMel.Length; i++) benchMel[i] = -1.5f + 0.5f * MathF.Cos(i * 0.01f);

            // Warmup JIT & scratch pool
            _ = vocosBench.Synthesize(benchMel, benchFrames);

            var sw = Stopwatch.StartNew();
            float[] benchWav = vocosBench.Synthesize(benchMel, benchFrames);
            sw.Stop();

            double audioSec = (double)benchWav.Length / benchCfg.SampleRate;
            double rtf = sw.Elapsed.TotalSeconds / Math.Max(audioSec, 1e-6);
            double realtimeX = audioSec / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
            _output.WriteLine(
                $"[VocosVocoder CPU Benchmark] Audio={audioSec:F2}s ({benchWav.Length} samples @ 24kHz), " +
                $"Elapsed={sw.Elapsed.TotalMilliseconds:F1}ms, RTF={rtf:F4} ({realtimeX:F2}x RT), F32vsF16Cos={cosSim:F6}");

            Assert.True(realtimeX > 1.0, $"Expected VocosVocoder CPU synthesis > 1.0x real-time, got {realtimeX:F2}x RT ({sw.Elapsed.TotalMilliseconds:F1}ms)");
        }
        finally
        {
            if (File.Exists(f32Path)) File.Delete(f32Path);
            if (File.Exists(f16Path)) File.Delete(f16Path);
            if (File.Exists(benchPath)) File.Delete(benchPath);
        }
    }

    // ════════════════════════════════════════════════════════════════════════
    // Helpers: KV-Cache Parity Oracle, Synthetic Whisper SafeTensors/GGUF & Vocos Writers
    // ════════════════════════════════════════════════════════════════════════

    private void VerifyKvCacheExactParity(
        WhisperModel model,
        WhisperEncoderOutput enc,
        int[] prefixTokens,
        float maxAllowedDiff,
        string label)
    {
        int vocab = model.Config.VocabSize;
        float[] cachedLogits = new float[vocab];
        float[] uncachedLogits = new float[vocab];

        var cache = model.CreateKvCache();
        for (int i = 0; i < prefixTokens.Length; i++)
            model.DecodeStepCached(prefixTokens[i], enc, cache, cachedLogits);

        Assert.Equal(prefixTokens.Length, cache.Length);
        model.DecodePrefixUncached(prefixTokens, enc, uncachedLogits);

        float maxDiff = 0f;
        for (int i = 0; i < vocab; i++)
        {
            Assert.True(float.IsFinite(cachedLogits[i]) && float.IsFinite(uncachedLogits[i]));
            float d = MathF.Abs(cachedLogits[i] - uncachedLogits[i]);
            if (d > maxDiff) maxDiff = d;
        }

        _output.WriteLine($"[Whisper KV-Cache Parity {label}] PrefixLen={prefixTokens.Length}, MaxAbsDiff={maxDiff:E3}");
        Assert.True(maxDiff < maxAllowedDiff, $"[{label}] KV-cache mismatch: maxDiff={maxDiff:E4} >= {maxAllowedDiff:E4}");
    }

    private static WhisperConfig CreateTinySyntheticConfig(
        int dModel = 32,
        int vocabSize = 64,
        int encLayers = 2,
        int decLayers = 2,
        int ffnDim = 64)
    {
        int tsBegin = vocabSize - 16;
        return new WhisperConfig
        {
            Variant = "whisper-synthetic-tiny",
            NumMelBins = 80,
            MaxSourcePositions = 64,
            MaxTargetPositions = 32,
            DModel = dModel,
            EncoderLayers = encLayers,
            DecoderLayers = decLayers,
            EncoderAttentionHeads = 4,
            DecoderAttentionHeads = 4,
            EncoderFfnDim = ffnDim,
            DecoderFfnDim = ffnDim,
            VocabSize = vocabSize,
            NumLanguages = 1,
            EotTokenId = tsBegin - 9,
            SotTokenId = tsBegin - 8,
            TranslateTokenId = tsBegin - 6,
            TranscribeTokenId = tsBegin - 5,
            StartOfLmTokenId = tsBegin - 4,
            StartOfPrevTokenId = tsBegin - 3,
            NoSpeechTokenId = tsBegin - 2,
            NoTimestampsTokenId = tsBegin - 1,
            TimestampBeginTokenId = tsBegin
        };
    }

    private static WhisperTokenizer CreateTestTokenizer(WhisperConfig cfg)
    {
        string[] vocab = new string[cfg.VocabSize];
        string[] words = ["Hello", " world", " Glacier", " audio", " speech", " pure", " sharp", " neural"];
        for (int i = 0; i < cfg.EotTokenId; i++)
            vocab[i] = WhisperTokenizer.EncodeTextToGpt2Bpe(words[i % words.Length]);
        return WhisperTokenizer.CreateFromTokens(vocab, cfg);
    }

    private static float[] BuildHarmonicSignal(int sampleRate, double durationSeconds)
    {
        int n = (int)Math.Round(sampleRate * durationSeconds);
        float[] pcm = new float[n];
        for (int i = 0; i < n; i++)
        {
            float t = (float)i / sampleRate;
            pcm[i] = 0.35f * MathF.Sin(2f * MathF.PI * 220f * t)
                   + 0.25f * MathF.Sin(2f * MathF.PI * 660f * t)
                   + 0.15f * MathF.Sin(2f * MathF.PI * 1320f * t);
        }
        return pcm;
    }

    private static void WriteSyntheticWhisperSafetensors(string path, WhisperConfig cfg, string dtype, int seed)
    {
        int d = cfg.DModel;
        int encFfn = cfg.EncoderFfnDim;
        int decFfn = cfg.DecoderFfnDim;

        var specs = new List<(string Name, int[] Shape)>
        {
            ("model.encoder.conv1.weight", [d, cfg.NumMelBins, 3]),
            ("model.encoder.conv1.bias", [d]),
            ("model.encoder.conv2.weight", [d, d, 3]),
            ("model.encoder.conv2.bias", [d]),
            ("model.encoder.embed_positions.weight", [cfg.MaxSourcePositions, d]),
            ("model.encoder.layer_norm.weight", [d]),
            ("model.encoder.layer_norm.bias", [d]),
            ("model.decoder.embed_tokens.weight", [cfg.VocabSize, d]),
            ("model.decoder.embed_positions.weight", [cfg.MaxTargetPositions, d]),
            ("model.decoder.layer_norm.weight", [d]),
            ("model.decoder.layer_norm.bias", [d])
        };

        for (int l = 0; l < cfg.EncoderLayers; l++)
        {
            string p = $"model.encoder.layers.{l}";
            specs.Add(($"{p}.self_attn_layer_norm.weight", [d]));
            specs.Add(($"{p}.self_attn_layer_norm.bias", [d]));
            specs.Add(($"{p}.self_attn.q_proj.weight", [d, d]));
            specs.Add(($"{p}.self_attn.q_proj.bias", [d]));
            specs.Add(($"{p}.self_attn.k_proj.weight", [d, d])); // OpenAI Whisper has NO k_proj.bias!
            specs.Add(($"{p}.self_attn.v_proj.weight", [d, d]));
            specs.Add(($"{p}.self_attn.v_proj.bias", [d]));
            specs.Add(($"{p}.self_attn.out_proj.weight", [d, d]));
            specs.Add(($"{p}.self_attn.out_proj.bias", [d]));
            specs.Add(($"{p}.final_layer_norm.weight", [d]));
            specs.Add(($"{p}.final_layer_norm.bias", [d]));
            specs.Add(($"{p}.fc1.weight", [encFfn, d]));
            specs.Add(($"{p}.fc1.bias", [encFfn]));
            specs.Add(($"{p}.fc2.weight", [d, encFfn]));
            specs.Add(($"{p}.fc2.bias", [d]));
        }

        for (int l = 0; l < cfg.DecoderLayers; l++)
        {
            string p = $"model.decoder.layers.{l}";
            specs.Add(($"{p}.self_attn_layer_norm.weight", [d]));
            specs.Add(($"{p}.self_attn_layer_norm.bias", [d]));
            specs.Add(($"{p}.self_attn.q_proj.weight", [d, d]));
            specs.Add(($"{p}.self_attn.q_proj.bias", [d]));
            specs.Add(($"{p}.self_attn.k_proj.weight", [d, d]));
            specs.Add(($"{p}.self_attn.v_proj.weight", [d, d]));
            specs.Add(($"{p}.self_attn.v_proj.bias", [d]));
            specs.Add(($"{p}.self_attn.out_proj.weight", [d, d]));
            specs.Add(($"{p}.self_attn.out_proj.bias", [d]));
            specs.Add(($"{p}.encoder_attn_layer_norm.weight", [d]));
            specs.Add(($"{p}.encoder_attn_layer_norm.bias", [d]));
            specs.Add(($"{p}.encoder_attn.q_proj.weight", [d, d]));
            specs.Add(($"{p}.encoder_attn.q_proj.bias", [d]));
            specs.Add(($"{p}.encoder_attn.k_proj.weight", [d, d]));
            specs.Add(($"{p}.encoder_attn.v_proj.weight", [d, d]));
            specs.Add(($"{p}.encoder_attn.v_proj.bias", [d]));
            specs.Add(($"{p}.encoder_attn.out_proj.weight", [d, d]));
            specs.Add(($"{p}.encoder_attn.out_proj.bias", [d]));
            specs.Add(($"{p}.final_layer_norm.weight", [d]));
            specs.Add(($"{p}.final_layer_norm.bias", [d]));
            specs.Add(($"{p}.fc1.weight", [decFfn, d]));
            specs.Add(($"{p}.fc1.bias", [decFfn]));
            specs.Add(($"{p}.fc2.weight", [d, decFfn]));
            specs.Add(($"{p}.fc2.bias", [d]));
        }

        WriteSafetensorsBlob(path, specs, dtype, seed);
    }

    private static void WriteSyntheticVocosSafetensors(string path, VocosConfig cfg, string dtype, int seed)
    {
        int d = cfg.Dim;
        int inter = cfg.IntermediateDim;
        int k = cfg.KernelSize;
        int headOut = cfg.NFft + 2;

        var specs = new List<(string Name, int[] Shape)>
        {
            ("backbone.embed.weight", [d, cfg.InputChannels, k]),
            ("backbone.embed.bias", [d]),
            ("backbone.norm.weight", [d]),
            ("backbone.norm.bias", [d]),
            ("backbone.final_layer_norm.weight", [d]),
            ("backbone.final_layer_norm.bias", [d]),
            ("head.out.weight", [headOut, d]),
            ("head.out.bias", [headOut])
        };

        for (int i = 0; i < cfg.NumLayers; i++)
        {
            string p = $"backbone.convnext.{i}";
            specs.Add(($"{p}.dwconv.weight", [d, 1, k]));
            specs.Add(($"{p}.dwconv.bias", [d]));
            specs.Add(($"{p}.norm.weight", [d]));
            specs.Add(($"{p}.norm.bias", [d]));
            specs.Add(($"{p}.pwconv1.weight", [inter, d]));
            specs.Add(($"{p}.pwconv1.bias", [inter]));
            specs.Add(($"{p}.pwconv2.weight", [d, inter]));
            specs.Add(($"{p}.pwconv2.bias", [d]));
            specs.Add(($"{p}.gamma", [d]));
        }

        WriteSafetensorsBlob(path, specs, dtype, seed);
    }

    private static void WriteSafetensorsBlob(string path, List<(string Name, int[] Shape)> specs, string dtype, int seed)
    {
        int elemBytes = dtype == "F32" ? 4 : 2;
        ulong offset = 0;
        var sb = new StringBuilder("{");
        var counts = new List<int>(specs.Count);

        for (int i = 0; i < specs.Count; i++)
        {
            if (i > 0) sb.Append(',');
            ulong elems = 1;
            foreach (int dim in specs[i].Shape) elems *= (ulong)dim;
            ulong bytes = elems * (ulong)elemBytes;
            counts.Add(checked((int)elems));

            sb.Append(JsonSerializer.Serialize(specs[i].Name));
            sb.Append(':');
            sb.Append($$"""{"dtype":"{{dtype}}","shape":[{{string.Join(',', specs[i].Shape)}}],"data_offsets":[{{offset}},{{offset + bytes}}]}""");
            offset += bytes;
        }
        sb.Append('}');

        byte[] headerBytes = Encoding.UTF8.GetBytes(sb.ToString());
        var rng = new Random(seed);

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);
        bw.Write((ulong)headerBytes.Length);
        bw.Write(headerBytes);

        for (int t = 0; t < specs.Count; t++)
        {
            string name = specs[t].Name;
            bool isNormWeight = (name.Contains("norm.weight", StringComparison.Ordinal) || name.EndsWith(".gamma", StringComparison.Ordinal))
                                && !name.Contains("bias", StringComparison.Ordinal);
            bool isHeadBias = name == "head.out.bias";
            int n = counts[t];

            for (int i = 0; i < n; i++)
            {
                float val = isNormWeight
                    ? 1.0f
                    : isHeadBias
                        ? -1.5f
                        : (float)(rng.NextDouble() * 0.10 - 0.05);

                if (dtype == "F32")
                    bw.Write(val);
                else if (dtype == "F16")
                    bw.Write(BitConverter.HalfToUInt16Bits((Half)val));
                else
                    bw.Write((ushort)(BitConverter.SingleToUInt32Bits(val) >> 16));
            }
        }
    }

    private static void WriteSyntheticWhisperGguf(string path, WhisperConfig cfg, GgufType quantType, int seed)
    {
        int d = cfg.DModel;
        int encFfn = cfg.EncoderFfnDim;
        int decFfn = cfg.DecoderFfnDim;
        var rng = new Random(seed);

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)>();

        void AddF32(string name, ulong[] dims, bool ones = false)
        {
            ulong elems = 1;
            foreach (ulong dm in dims) elems *= dm;
            int n = checked((int)elems);
            byte[] buf = new byte[n * sizeof(float)];
            Span<float> floats = MemoryMarshal.Cast<byte, float>(buf.AsSpan());
            for (int i = 0; i < n; i++)
                floats[i] = ones ? 1.0f : (float)(rng.NextDouble() * 0.10 - 0.05);
            tensors.Add((name, dims, GgufType.F32, buf));
        }

        void AddQuant2D(string name, int inCols, int outRows)
        {
            byte[] data = quantType switch
            {
                GgufType.Q8_0 => BuildSyntheticQ8_0Matrix(inCols, outRows, rng),
                GgufType.Q4_K => BuildSyntheticQ4_KMatrix(inCols, outRows, rng),
                _ => throw new NotSupportedException($"Unsupported synthetic quant type {quantType}")
            };
            // GGUF 2D dimension order: [inCols, outRows]
            tensors.Add((name, [(ulong)inCols, (ulong)outRows], quantType, data));
        }

        // Encoder stem & embeddings (GGUF conv1d dims: [kernel, inCh, outCh])
        AddF32("encoder.conv1.weight", [3UL, (ulong)cfg.NumMelBins, (ulong)d]);
        AddF32("encoder.conv1.bias", [(ulong)d]);
        AddF32("encoder.conv2.weight", [3UL, (ulong)d, (ulong)d]);
        AddF32("encoder.conv2.bias", [(ulong)d]);
        AddF32("encoder.positional_embedding", [(ulong)d, (ulong)cfg.MaxSourcePositions]);
        AddF32("encoder.ln_post.weight", [(ulong)d], ones: true);
        AddF32("encoder.ln_post.bias", [(ulong)d]);

        for (int l = 0; l < cfg.EncoderLayers; l++)
        {
            string p = $"encoder.blocks.{l}";
            AddF32($"{p}.attn_ln.weight", [(ulong)d], ones: true);
            AddF32($"{p}.attn_ln.bias", [(ulong)d]);
            AddQuant2D($"{p}.attn.query.weight", d, d);
            AddF32($"{p}.attn.query.bias", [(ulong)d]);
            AddQuant2D($"{p}.attn.key.weight", d, d);
            AddQuant2D($"{p}.attn.value.weight", d, d);
            AddF32($"{p}.attn.value.bias", [(ulong)d]);
            AddQuant2D($"{p}.attn.out.weight", d, d);
            AddF32($"{p}.attn.out.bias", [(ulong)d]);
            AddF32($"{p}.mlp_ln.weight", [(ulong)d], ones: true);
            AddF32($"{p}.mlp_ln.bias", [(ulong)d]);
            AddQuant2D($"{p}.mlp.0.weight", d, encFfn);
            AddF32($"{p}.mlp.0.bias", [(ulong)encFfn]);
            AddQuant2D($"{p}.mlp.2.weight", encFfn, d);
            AddF32($"{p}.mlp.2.bias", [(ulong)d]);
        }

        // Decoder embeddings & blocks
        AddQuant2D("decoder.token_embedding", d, cfg.VocabSize);
        AddF32("decoder.positional_embedding", [(ulong)d, (ulong)cfg.MaxTargetPositions]);
        AddF32("decoder.ln.weight", [(ulong)d], ones: true);
        AddF32("decoder.ln.bias", [(ulong)d]);

        for (int l = 0; l < cfg.DecoderLayers; l++)
        {
            string p = $"decoder.blocks.{l}";
            AddF32($"{p}.attn_ln.weight", [(ulong)d], ones: true);
            AddF32($"{p}.attn_ln.bias", [(ulong)d]);
            AddQuant2D($"{p}.attn.query.weight", d, d);
            AddF32($"{p}.attn.query.bias", [(ulong)d]);
            AddQuant2D($"{p}.attn.key.weight", d, d);
            AddQuant2D($"{p}.attn.value.weight", d, d);
            AddF32($"{p}.attn.value.bias", [(ulong)d]);
            AddQuant2D($"{p}.attn.out.weight", d, d);
            AddF32($"{p}.attn.out.bias", [(ulong)d]);

            AddF32($"{p}.cross_attn_ln.weight", [(ulong)d], ones: true);
            AddF32($"{p}.cross_attn_ln.bias", [(ulong)d]);
            AddQuant2D($"{p}.cross_attn.query.weight", d, d);
            AddF32($"{p}.cross_attn.query.bias", [(ulong)d]);
            AddQuant2D($"{p}.cross_attn.key.weight", d, d);
            AddQuant2D($"{p}.cross_attn.value.weight", d, d);
            AddF32($"{p}.cross_attn.value.bias", [(ulong)d]);
            AddQuant2D($"{p}.cross_attn.out.weight", d, d);
            AddF32($"{p}.cross_attn.out.bias", [(ulong)d]);

            AddF32($"{p}.mlp_ln.weight", [(ulong)d], ones: true);
            AddF32($"{p}.mlp_ln.bias", [(ulong)d]);
            AddQuant2D($"{p}.mlp.0.weight", d, decFfn);
            AddF32($"{p}.mlp.0.bias", [(ulong)decFfn]);
            AddQuant2D($"{p}.mlp.2.weight", decFfn, d);
            AddF32($"{p}.mlp.2.bias", [(ulong)d]);
        }

        // Build tokenizer tokens metadata
        string[] tokens = new string[cfg.VocabSize];
        string[] words = ["Hello", " world", " Glacier", " quantized", " whisper"];
        for (int i = 0; i < cfg.VocabSize; i++)
            tokens[i] = i < cfg.EotTokenId ? WhisperTokenizer.EncodeTextToGpt2Bpe(words[i % words.Length]) : $"<|sp_{i}|>";

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);

        void WriteStr(string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            bw.Write((ulong)b.Length);
            bw.Write(b);
        }

        void WriteU32Kv(string key, uint val)
        {
            WriteStr(key);
            bw.Write((uint)GgufValueType.Uint32);
            bw.Write(val);
        }

        bw.Write(0x46554747u); // 'GGUF'
        bw.Write(3u);          // GGUF v3
        bw.Write((ulong)tensors.Count);
        bw.Write(6UL);         // 6 metadata KVs

        // 1. general.architecture
        WriteStr("general.architecture");
        bw.Write((uint)GgufValueType.String);
        WriteStr("whisper");
        // 2-5. Whisper head counts & special tokens
        WriteU32Kv("whisper.encoder.attention.head_count", (uint)cfg.EncoderAttentionHeads);
        WriteU32Kv("whisper.decoder.attention.head_count", (uint)cfg.DecoderAttentionHeads);
        WriteU32Kv("whisper.eot_token_id", (uint)cfg.EotTokenId);
        WriteU32Kv("whisper.sot_token_id", (uint)cfg.SotTokenId);
        // 6. tokenizer.ggml.tokens
        WriteStr("tokenizer.ggml.tokens");
        bw.Write((uint)GgufValueType.Array);
        bw.Write((uint)GgufValueType.String);
        bw.Write((ulong)tokens.Length);
        foreach (string t in tokens) WriteStr(t);

        // Compute 32-byte aligned offsets for all tensors
        ulong relOffset = 0;
        var offsets = new ulong[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            offsets[i] = relOffset;
            ulong paddedLen = ((ulong)tensors[i].Data.Length + 31UL) & ~31UL;
            relOffset += paddedLen;
        }

        // Write tensor directory
        for (int i = 0; i < tensors.Count; i++)
        {
            var t = tensors[i];
            WriteStr(t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong dim in t.Dims) bw.Write(dim);
            bw.Write((uint)t.Type);
            bw.Write(offsets[i]);
        }

        // Pad header to 32-byte alignment
        long alignedPos = (fs.Position + 31L) & ~31L;
        while (fs.Position < alignedPos) bw.Write((byte)0);

        // Write tensor payloads with 32-byte alignment between tensors
        for (int i = 0; i < tensors.Count; i++)
        {
            byte[] data = tensors[i].Data;
            bw.Write(data);
            int pad = (int)(((data.Length + 31) & ~31) - data.Length);
            for (int p = 0; p < pad; p++) bw.Write((byte)0);
        }
    }

    private static byte[] BuildSyntheticQ8_0Matrix(int inCols, int outRows, Random rng)
    {
        int blocksPerRow = inCols / 32;
        int totalBlocks = blocksPerRow * outRows;
        byte[] buf = new byte[totalBlocks * sizeof(BlockQ8_0)];

        fixed (byte* pBase = buf)
        {
            var blocks = (BlockQ8_0*)pBase;
            for (int b = 0; b < totalBlocks; b++)
            {
                blocks[b].Delta = (Half)0.002f;
                for (int i = 0; i < 32; i++)
                    blocks[b].Qs[i] = (sbyte)rng.Next(-32, 33);
            }
        }
        return buf;
    }

    private static byte[] BuildSyntheticQ4_KMatrix(int inCols, int outRows, Random rng)
    {
        int blocksPerRow = inCols / 256;
        int totalBlocks = blocksPerRow * outRows;
        byte[] buf = new byte[totalBlocks * sizeof(BlockQ4_K)];

        fixed (byte* pBase = buf)
        {
            var blocks = (BlockQ4_K*)pBase;
            for (int b = 0; b < totalBlocks; b++)
            {
                blocks[b].Delta = (Half)0.004f;
                blocks[b].DeltaMin = (Half)0.002f;
                for (int s = 0; s < 8; s++) blocks[b].Scales[s] = (byte)rng.Next(1, 5);
                for (int s = 8; s < 12; s++) blocks[b].Scales[s] = 0;
                for (int q = 0; q < 128; q++) blocks[b].Qs[q] = (byte)rng.Next(0, 256);
            }
        }
        return buf;
    }
}
