namespace Glacier.Media.Audio;

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Hardware;
using Glacier.Media.Audio.Kitten;
using Glacier.Media.Audio.Streaming;
using Glacier.Media.Audio.Vad;

/// <summary>
/// Experimental conversational voice pipeline linking local NPU/Whisper STT (<see cref="WhisperEngine"/>)
/// with procedural formant TTS (<see cref="KokoroTtsEngine"/>), neural TTS (<see cref="KittenTtsEngine"/>),
/// streaming clause synthesis, and full-duplex VAD + barge-in <see cref="StreamingVoiceSession"/>.
/// </summary>
[Experimental("GLACIER_EXP001")]
public sealed class VoicePipeline : IDisposable
{
#pragma warning disable GLACIER_EXP001
    private readonly WhisperEngine _stt;
    private readonly KokoroTtsEngine _tts;
    private readonly KittenTtsEngine? _kittenTts;
    private readonly bool _ownsStt;
    private readonly bool _ownsTts;
    private readonly bool _ownsKittenTts;
    private bool _disposed;

    public WhisperEngine Stt => _stt;
    public KokoroTtsEngine Tts => _tts;
    public KittenTtsEngine? NeuralTts => _kittenTts;
    public bool IsNeuralSynthesis => _kittenTts != null || _tts.IsNeural;
    public ISpeechSynthesizer ActiveSynthesizer => (ISpeechSynthesizer?)_kittenTts ?? _tts;

    public VoicePipeline()
    {
        _stt = new WhisperEngine();
        _tts = new KokoroTtsEngine();
        _ownsStt = true;
        _ownsTts = true;
    }

    public VoicePipeline(
        OpenAiWhisperClient whisperClient,
        KokoroTtsEngine? tts = null,
        KittenTtsEngine? kittenTts = null,
        bool ownsWhisperClient = false)
    {
        ArgumentNullException.ThrowIfNull(whisperClient);

        _stt = new WhisperEngine(whisperClient, ownsClient: ownsWhisperClient);
        _tts = tts ?? new KokoroTtsEngine();
        _kittenTts = kittenTts;
        _ownsStt = true;
        _ownsTts = tts == null;
        _ownsKittenTts = false;
    }

    public VoicePipeline(
        WhisperEngine stt,
        KokoroTtsEngine? tts = null,
        KittenTtsEngine? kittenTts = null,
        bool ownsEngines = false)
    {
        ArgumentNullException.ThrowIfNull(stt);

        _stt = stt;
        _tts = tts ?? new KokoroTtsEngine();
        _kittenTts = kittenTts;
        _ownsStt = ownsEngines;
        _ownsTts = tts == null || ownsEngines;
        _ownsKittenTts = kittenTts != null && ownsEngines;
    }

    public VoicePipeline(
        string sttEndpointUrl,
        string? sttModelId = null,
        string? apiKey = null,
        HttpClient? httpClient = null,
        KokoroTtsEngine? tts = null,
        KittenTtsEngine? kittenTts = null)
    {
        _stt = new WhisperEngine(sttEndpointUrl, sttModelId, apiKey, httpClient);
        _tts = tts ?? new KokoroTtsEngine();
        _kittenTts = kittenTts;
        _ownsStt = true;
        _ownsTts = tts == null;
        _ownsKittenTts = false;
    }

    public static Task<VoicePipeline> CreateAutoAsync(
        string? sttModelId = null,
        bool tryLoadKittenTts = false,
        CancellationToken cancellationToken = default)
    {
        return CreateAutoAsync(
            httpClient: null,
            candidates: null,
            sttModelId: sttModelId,
            tryLoadKittenTts: tryLoadKittenTts,
            cancellationToken: cancellationToken);
    }

    internal static async Task<VoicePipeline> CreateAutoAsync(
        HttpClient? httpClient,
        IReadOnlyList<(string BaseUrl, NpuSidecarRuntime Runtime)>? candidates,
        string? sttModelId = null,
        bool tryLoadKittenTts = false,
        CancellationToken cancellationToken = default)
    {
        OpenAiWhisperClient? discovered = await OpenAiWhisperClient.DiscoverAsync(
            httpClient: httpClient,
            candidates: candidates,
            explicitEndpoint: null,
            modelId: sttModelId,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        WhisperEngine stt = discovered != null
            ? new WhisperEngine(discovered, ownsClient: true)
            : new WhisperEngine(new WhisperEngineOptions { AutoDiscoverNpu = false });

        KittenTtsEngine? kitten = null;
        try
        {
            if (tryLoadKittenTts)
            {
                try
                {
                    kitten = KittenTtsEngine.CreateDefault();
                }
                catch (FileNotFoundException)
                {
                    kitten = null;
                }
            }

            return new VoicePipeline(stt, tts: null, kittenTts: kitten, ownsEngines: true);
        }
        catch
        {
            kitten?.Dispose();
            stt.Dispose();
            throw;
        }
    }

    public string Listen(ReadOnlySpan<float> audio16kHz)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _stt.Transcribe(audio16kHz);
    }

    public string Listen(ReadOnlySpan<float> audio, int sampleRate, string? language = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _stt.Transcribe(audio, sampleRate, language);
    }

    public Task<string> ListenAsync(
        ReadOnlyMemory<float> audio16kHz,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _stt.TranscribeAsync(audio16kHz, cancellationToken);
    }

    public Task<string> ListenAsync(
        ReadOnlyMemory<float> audio,
        int sampleRate,
        string? language = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _stt.TranscribeAsync(audio, sampleRate, language, cancellationToken);
    }

    /// <summary>
    /// Creates a full-duplex <see cref="StreamingVoiceSession"/> backed by this pipeline's STT and active neural/procedural TTS.
    /// Defaults to zero-weight <see cref="SpectralVadEngine"/> and <see cref="AudioPlayer.CreateOutputSink"/> if unspecified.
    /// </summary>
    public StreamingVoiceSession CreateStreamingSession(
        Func<string, CancellationToken, IAsyncEnumerable<string>> responseStreamFactory,
        IVoiceActivityDetector? vad = null,
        IAudioOutputSink? outputSink = null,
        SpeechEndpointOptions? endpointOptions = null,
        TtsSynthesisOptions? ttsOptions = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(responseStreamFactory);

        bool ownsVad = vad == null;
        IVoiceActivityDetector activeVad = vad ?? new SpectralVadEngine(_stt.SampleRate);
        var endpoint = new SpeechEndpointDetector(activeVad, endpointOptions, ownsVad: ownsVad);
        IAudioOutputSink sink = outputSink ?? AudioPlayer.CreateOutputSink(ActiveSynthesizer.SampleRate);

        return new StreamingVoiceSession(endpoint, _stt, ActiveSynthesizer, sink, responseStreamFactory, ttsOptions);
    }
#pragma warning restore GLACIER_EXP001

    /// <summary>
    /// Synthesizes text into 24 kHz audio samples via <see cref="KokoroTtsEngine"/>.
    /// </summary>
    public float[] Speak(string text, KokoroVoice voice = KokoroVoice.AfHeart, float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _tts.Synthesize(text, voice, speed);
    }

    /// <summary>
    /// Synthesizes text using <see cref="KittenTtsEngine"/> if loaded, falling back cleanly to <see cref="KokoroTtsEngine"/>.
    /// </summary>
    public float[] SpeakNeural(string text, string voice = "bella", float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_kittenTts != null)
            return _kittenTts.Synthesize(text, voice, speed);

        return _tts.Synthesize(text, MapKittenVoiceToKokoro(voice), speed);
    }

    /// <summary>
    /// Streams synthesized 24 kHz audio chunks clause-by-clause using the active neural synthesizer (if loaded) or procedural fallback.
    /// </summary>
    public IAsyncEnumerable<ReadOnlyMemory<float>> SpeakStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return ActiveSynthesizer.SynthesizeStreamAsync(text, options, cancellationToken);
    }

    /// <summary>
    /// Synthesizes text directly to a WAV file.
    /// </summary>
    public void SpeakToFile(string text, string outputPath, KokoroVoice voice = KokoroVoice.AfHeart, float speed = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_kittenTts != null)
        {
            _kittenTts.SynthesizeToFile(text, outputPath, MapKokoroVoiceToKitten(voice), speed);
            return;
        }
        _tts.SynthesizeToFile(text, outputPath, voice, speed);
    }

    /// <summary>
    /// Executes a conversational turn: ingests audio, transcribes to text, applies a response delegate,
    /// and synthesizes spoken response audio (preferring loaded neural <see cref="KittenTtsEngine"/> when available).
    /// </summary>
    public (string TranscribedText, string ResponseText, float[] ResponseAudio) ConversationalTurn(
        ReadOnlySpan<float> userAudio16kHz,
        Func<string, string> responseGenerator,
        KokoroVoice voice = KokoroVoice.AfHeart)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(responseGenerator);

        string inputPrompt = Listen(userAudio16kHz);
        string response = responseGenerator(inputPrompt);
        float[] audioOut = SynthesizeTurnAudio(response, voice);

        return (inputPrompt, response, audioOut);
    }

    /// <summary>
    /// Asynchronously executes a conversational turn using a synchronous response generator
    /// (preferring loaded neural <see cref="KittenTtsEngine"/> when available).
    /// </summary>
    public async Task<(string TranscribedText, string ResponseText, float[] ResponseAudio)> ConversationalTurnAsync(
        ReadOnlyMemory<float> userAudio16kHz,
        Func<string, string> responseGenerator,
        KokoroVoice voice = KokoroVoice.AfHeart,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(responseGenerator);

        string inputPrompt = await ListenAsync(userAudio16kHz, cancellationToken).ConfigureAwait(false);
        string response = responseGenerator(inputPrompt);
        float[] audioOut = SynthesizeTurnAudio(response, voice);

        return (inputPrompt, response, audioOut);
    }

    /// <summary>
    /// Asynchronously executes a conversational turn using an asynchronous response generator
    /// (preferring loaded neural <see cref="KittenTtsEngine"/> when available).
    /// </summary>
    public async Task<(string TranscribedText, string ResponseText, float[] ResponseAudio)> ConversationalTurnAsync(
        ReadOnlyMemory<float> userAudio16kHz,
        Func<string, CancellationToken, Task<string>> responseGenerator,
        KokoroVoice voice = KokoroVoice.AfHeart,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(responseGenerator);

        string inputPrompt = await ListenAsync(userAudio16kHz, cancellationToken).ConfigureAwait(false);
        string response = await responseGenerator(inputPrompt, cancellationToken).ConfigureAwait(false);
        float[] audioOut = SynthesizeTurnAudio(response, voice);

        return (inputPrompt, response, audioOut);
    }

    private float[] SynthesizeTurnAudio(string response, KokoroVoice voice)
    {
        if (_kittenTts != null)
            return _kittenTts.Synthesize(response, MapKokoroVoiceToKitten(voice), speed: 1.0f);
        return _tts.Synthesize(response, voice);
    }

    private static KokoroVoice MapKittenVoiceToKokoro(string? voice)
    {
        if (string.IsNullOrWhiteSpace(voice))
            return KokoroVoice.AfHeart;

        return voice.Trim().ToLowerInvariant() switch
        {
            "bella" => KokoroVoice.AfBella,
            "luna" => KokoroVoice.AfSky,
            "kiki" => KokoroVoice.BfEmma,
            "rosie" => KokoroVoice.BfAlice,
            "bruno" => KokoroVoice.AmAdam,
            "jasper" => KokoroVoice.AmMichael,
            "leo" => KokoroVoice.AmEric,
            "hugo" => KokoroVoice.BmGeorge,
            _ => KokoroVoice.AfHeart
        };
    }

    private static string MapKokoroVoiceToKitten(KokoroVoice voice)
    {
        return voice switch
        {
            KokoroVoice.AfBella => "bella",
            KokoroVoice.AfSky => "luna",
            KokoroVoice.BfEmma => "kiki",
            KokoroVoice.BfAlice => "rosie",
            KokoroVoice.AmAdam => "bruno",
            KokoroVoice.AmMichael => "jasper",
            KokoroVoice.AmEric => "leo",
            KokoroVoice.BmGeorge => "hugo",
            _ => "bella"
        };
    }

#pragma warning disable GLACIER_EXP001
    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_ownsStt)
                _stt.Dispose();
            if (_ownsTts)
                _tts.Dispose();
            if (_ownsKittenTts)
                _kittenTts?.Dispose();
        }
    }
#pragma warning restore GLACIER_EXP001
}
