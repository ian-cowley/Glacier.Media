namespace Glacier.Media.Audio.Whisper;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Glacier.Media.Audio.Dsp;

/// <summary>
/// Configuration for rolling-window streaming Whisper decoding using LocalAgreement-2 and AlignAtt.
/// </summary>
public sealed class WhisperStreamingOptions
{
    /// <summary>
    /// Number of consecutive overlapping windows that must agree on a prefix token before committing (default 2: LocalAgreement-2).
    /// </summary>
    public int MinAgreementCount { get; init; } = 2;

    /// <summary>
    /// Enables AlignAtt (Papi et al., Interspeech 2023) cross-attention frame-horizon gating so tokens attending
    /// near the unfinished right boundary of live audio are held as tentative until more audio arrives.
    /// </summary>
    public bool EnableAlignAtt { get; init; } = true;

    /// <summary>
    /// Trailing encoder frame horizon (1 frame = 20 ms at 16 kHz) within which tokens remain tentative under AlignAtt.
    /// </summary>
    public int AlignAttFrameHorizon { get; init; } = 4;

    /// <summary>
    /// Maximum rolling audio window length retained in seconds.
    /// </summary>
    public int MaxWindowSeconds { get; init; } = 30;

    /// <summary>
    /// Minimum buffered 16 kHz samples required before running window inference.
    /// </summary>
    public int MinAudioSamples { get; init; } = 1600;

    /// <summary>
    /// Underlying <see cref="WhisperModel"/> decoding parameters (defaults to greedy with cross-attention capture enabled).
    /// </summary>
    public WhisperDecodeOptions? DecodeOptions { get; init; }
}

/// <summary>
/// Single-window decoder hypothesis passed into <see cref="WhisperStreamingSession"/> for stability gating.
/// </summary>
public sealed record WhisperWindowHypothesis(
    int[] Tokens,
    float[]? AttendedFrames,
    int EncoderFrames);

/// <summary>
/// Incremental streaming transcription update separating immutable committed tokens from unstable tentative tokens.
/// </summary>
public sealed record WhisperStreamingUpdate(
    string CommittedText,
    string TentativeText,
    string NewCommittedText,
    IReadOnlyList<int> CommittedTokens,
    IReadOnlyList<int> TentativeTokens,
    int EncoderFrames,
    int SafeFrameCutoff);

/// <summary>
/// Low-latency streaming Whisper transcription session combining **LocalAgreement-2** prefix consensus
/// across consecutive rolling audio windows with **AlignAtt** cross-attention frame-horizon commitment.
/// </summary>
public sealed class WhisperStreamingSession
{
    private const int TargetSampleRate = 16000;

    private readonly WhisperTokenizer _tokenizer;
    private readonly Func<ReadOnlySpan<float>, WhisperWindowHypothesis> _windowDecoder;
    private readonly WhisperStreamingOptions _options;
    private readonly int _maxWindowSamples;

    private readonly List<float> _audioBuffer = new(TargetSampleRate * 8);
    private readonly List<int> _committedTokens = new();
    private int[] _previousHypothesis = Array.Empty<int>();
    private int[] _latestTentative = Array.Empty<int>();
    private int _windowsProcessed;
    private int _lastEncoderFrames;
    private bool _hasUnprocessedAudio;

    public WhisperStreamingOptions Options => _options;
    public int BufferedSamples => _audioBuffer.Count;
    public IReadOnlyList<int> CommittedTokens => _committedTokens;
    public string CommittedText => _tokenizer.Decode(CollectionsMarshal.AsSpan(_committedTokens), skipSpecialTokens: true).Trim();
    public string TentativeText => _tokenizer.Decode(_latestTentative, skipSpecialTokens: true).Trim();

    public WhisperStreamingSession(WhisperModel model, WhisperStreamingOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        _tokenizer = model.Tokenizer;
        _options = options ?? new WhisperStreamingOptions();
        _maxWindowSamples = Math.Max(TargetSampleRate, _options.MaxWindowSeconds * TargetSampleRate);

        var baseDecode = _options.DecodeOptions ?? new WhisperDecodeOptions();
        var streamDecode = new WhisperDecodeOptions
        {
            Language = baseDecode.Language,
            Translate = baseDecode.Translate,
            IncludeTimestamps = false,
            BeamSize = baseDecode.BeamSize,
            LengthPenalty = baseDecode.LengthPenalty,
            MaxNewTokens = baseDecode.MaxNewTokens,
            RepetitionNgramSize = baseDecode.RepetitionNgramSize,
            MaxRepetitionCount = baseDecode.MaxRepetitionCount,
            NoSpeechThreshold = baseDecode.NoSpeechThreshold,
            PadToWindowLength = baseDecode.PadToWindowLength,
            CaptureCrossAttention = _options.EnableAlignAtt,
            AlignAttLayer = baseDecode.AlignAttLayer
        };

        _windowDecoder = pcm =>
        {
            var (mel, melFrames) = model.ExtractMel(pcm, TargetSampleRate, streamDecode.PadToWindowLength);
            WhisperEncoderOutput enc = model.Encode(mel, melFrames);
            WhisperDecodeTrace trace = model.DecodeWindow(enc, streamDecode);
            return new WhisperWindowHypothesis(trace.GeneratedTokens, trace.CrossAttentionFrames, trace.EncoderFrames);
        };
    }

    /// <summary>
    /// Creates a streaming session backed by a custom or mock window decoder delegate (ideal for deterministic streaming verification).
    /// </summary>
    public WhisperStreamingSession(
        WhisperTokenizer tokenizer,
        Func<ReadOnlySpan<float>, WhisperWindowHypothesis> windowDecoder,
        WhisperStreamingOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(windowDecoder);
        _tokenizer = tokenizer;
        _windowDecoder = windowDecoder;
        _options = options ?? new WhisperStreamingOptions();
        _maxWindowSamples = Math.Max(TargetSampleRate, _options.MaxWindowSeconds * TargetSampleRate);
    }

    /// <summary>
    /// Appends live PCM audio samples into the rolling streaming window (resampling to 16 kHz if needed).
    /// </summary>
    public void PushAudio(ReadOnlySpan<float> pcmSamples, int sampleRate = TargetSampleRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (pcmSamples.IsEmpty) return;

        float[]? resampled = sampleRate != TargetSampleRate
            ? AudioResampler.Resample(pcmSamples, sampleRate, TargetSampleRate)
            : null;
        ReadOnlySpan<float> src = resampled != null ? resampled : pcmSamples;

        for (int i = 0; i < src.Length; i++)
            _audioBuffer.Add(src[i]);

        if (_audioBuffer.Count > _maxWindowSamples)
        {
            int trim = _audioBuffer.Count - _maxWindowSamples;
            _audioBuffer.RemoveRange(0, trim);
        }

        _hasUnprocessedAudio = true;
    }

    /// <summary>
    /// Runs inference on the current rolling audio window and applies LocalAgreement-2 + AlignAtt gating
    /// to promote only stable tokens from tentative to committed.
    /// </summary>
    public WhisperStreamingUpdate ProcessWindow()
    {
        if (_audioBuffer.Count < _options.MinAudioSamples)
        {
            return new WhisperStreamingUpdate(
                CommittedText,
                TentativeText,
                string.Empty,
                _committedTokens.ToArray(),
                _latestTentative,
                _lastEncoderFrames,
                SafeFrameCutoff: 0);
        }

        WhisperWindowHypothesis hyp = _windowDecoder(CollectionsMarshal.AsSpan(_audioBuffer));
        _hasUnprocessedAudio = false;
        _windowsProcessed++;
        _lastEncoderFrames = hyp.EncoderFrames;

        int[] tokens = FilterTextTokens(hyp.Tokens, hyp.AttendedFrames, out float[]? alignedFrames);
        int safeCutoff = _options.EnableAlignAtt
            ? Math.Max(0, hyp.EncoderFrames - Math.Max(0, _options.AlignAttFrameHorizon))
            : int.MaxValue;

        // 1. AlignAtt frame-horizon bound: halt commitment at the first token attending within the trailing horizon
        int alignAttLimit = tokens.Length;
        if (_options.EnableAlignAtt && alignedFrames != null)
        {
            for (int i = _committedTokens.Count; i < tokens.Length; i++)
            {
                if (i < alignedFrames.Length && alignedFrames[i] >= safeCutoff)
                {
                    alignAttLimit = i;
                    break;
                }
            }
        }

        // 2. LocalAgreement-N longest common prefix with previous window hypothesis
        int agreementLimit = _committedTokens.Count;
        int requiredAgreements = Math.Max(1, _options.MinAgreementCount);
        if (requiredAgreements <= 1)
        {
            agreementLimit = tokens.Length;
        }
        else if (_windowsProcessed >= requiredAgreements && _previousHypothesis.Length > 0)
        {
            int maxCmp = Math.Min(_previousHypothesis.Length, tokens.Length);
            int lcp = 0;
            while (lcp < maxCmp && _previousHypothesis[lcp] == tokens[lcp])
                lcp++;
            agreementLimit = Math.Max(_committedTokens.Count, lcp);
        }

        // 3. Commit only tokens that satisfy BOTH LocalAgreement AND AlignAtt (monotonic append)
        int commitEnd = Math.Min(agreementLimit, alignAttLimit);
        int prevCommitCount = _committedTokens.Count;
        var newlyCommitted = new List<int>();

        // Ensure window prefix aligns with already-committed prefix before appending
        int matchedPrefix = 0;
        while (matchedPrefix < prevCommitCount && matchedPrefix < tokens.Length && _committedTokens[matchedPrefix] == tokens[matchedPrefix])
            matchedPrefix++;

        if (matchedPrefix == prevCommitCount && commitEnd > prevCommitCount)
        {
            for (int i = prevCommitCount; i < commitEnd; i++)
            {
                _committedTokens.Add(tokens[i]);
                newlyCommitted.Add(tokens[i]);
            }
        }

        int tentStart = Math.Min(_committedTokens.Count, tokens.Length);
        _latestTentative = tentStart < tokens.Length ? tokens[tentStart..] : Array.Empty<int>();
        _previousHypothesis = tokens;

        string newText = newlyCommitted.Count > 0
            ? _tokenizer.Decode(CollectionsMarshal.AsSpan(newlyCommitted), skipSpecialTokens: true)
            : string.Empty;

        return new WhisperStreamingUpdate(
            CommittedText,
            TentativeText,
            newText,
            _committedTokens.ToArray(),
            _latestTentative,
            hyp.EncoderFrames,
            safeCutoff);
    }

    /// <summary>
    /// Finalizes the stream at end-of-utterance, bypassing AlignAtt right-edge holdback to commit all remaining tentative tokens.
    /// </summary>
    public WhisperStreamingUpdate Flush()
    {
        if (_hasUnprocessedAudio && _audioBuffer.Count >= _options.MinAudioSamples)
        {
            WhisperWindowHypothesis hyp = _windowDecoder(CollectionsMarshal.AsSpan(_audioBuffer));
            _hasUnprocessedAudio = false;
            _lastEncoderFrames = hyp.EncoderFrames;
            int[] tokens = FilterTextTokens(hyp.Tokens, hyp.AttendedFrames, out _);
            _previousHypothesis = tokens;
            int start = Math.Min(_committedTokens.Count, tokens.Length);
            _latestTentative = start < tokens.Length ? tokens[start..] : Array.Empty<int>();
        }

        string newText = string.Empty;
        if (_latestTentative.Length > 0)
        {
            newText = _tokenizer.Decode(_latestTentative, skipSpecialTokens: true);
            _committedTokens.AddRange(_latestTentative);
            _latestTentative = Array.Empty<int>();
        }

        return new WhisperStreamingUpdate(
            CommittedText,
            string.Empty,
            newText,
            _committedTokens.ToArray(),
            Array.Empty<int>(),
            _lastEncoderFrames,
            _lastEncoderFrames);
    }

    public void Reset()
    {
        _audioBuffer.Clear();
        _committedTokens.Clear();
        _previousHypothesis = Array.Empty<int>();
        _latestTentative = Array.Empty<int>();
        _windowsProcessed = 0;
        _lastEncoderFrames = 0;
        _hasUnprocessedAudio = false;
    }

    private int[] FilterTextTokens(int[] rawTokens, float[]? rawFrames, out float[]? alignedFrames)
    {
        var kept = new List<int>(rawTokens.Length);
        List<float>? keptFrames = rawFrames != null ? new List<float>(rawTokens.Length) : null;

        for (int i = 0; i < rawTokens.Length; i++)
        {
            int id = rawTokens[i];
            if (id == _tokenizer.EotTokenId) break;
            if (_tokenizer.IsSpecialToken(id)) continue;

            kept.Add(id);
            if (keptFrames != null)
                keptFrames.Add(i < rawFrames!.Length ? rawFrames[i] : _lastEncoderFrames);
        }

        alignedFrames = keptFrames?.ToArray();
        return kept.ToArray();
    }
}
