namespace Glacier.Media.Audio;

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Hardware;
using Glacier.Media.Audio.Whisper;

/// <summary>
/// Configuration options for <see cref="WhisperEngine"/> supporting both local in-process
/// <see cref="WhisperModel"/> (<c>.safetensors</c> / <c>.gguf</c>) decoding and remote HTTP
/// <c>/v1/audio/transcriptions</c> STT client routing.
/// </summary>
public sealed class WhisperEngineOptions
{
    public int EncoderLayers { get; init; } = 4;
    public int DecoderLayers { get; init; } = 4;
    public int SampleRate { get; init; } = 16000;
    public string? Endpoint { get; init; }
    public string? ModelPath { get; init; }
    public string? TokenizerPath { get; init; }
    public WhisperConfig? LocalConfig { get; init; }
    public WhisperDecodeOptions? DecodeOptions { get; init; }
    public string? ModelId { get; init; }
    public string? ApiKey { get; init; }
    public string? DefaultLanguage { get; init; }
    public bool AutoDiscoverNpu { get; init; } = true;
    public HttpClient? HttpClient { get; init; }
    public TimeSpan? Timeout { get; init; }
    public TimeSpan? ProbeTimeout { get; init; }
}

/// <summary>
/// Speech-to-Text (STT) engine supporting local in-process pure-C# <see cref="WhisperModel"/> decoding
/// (<c>.safetensors</c> and quantized <c>.gguf</c>) as well as OpenAI-compatible HTTP
/// <c>POST /v1/audio/transcriptions</c> endpoints and auto-discovered local NPU sidecars.
/// Implements <see cref="ISpeechRecognizer"/> with structured <see cref="TranscriptionResult"/> support.
/// </summary>
[Experimental("GLACIER_EXP001")]
public sealed class WhisperEngine : ISpeechRecognizer
{
    public const int DefaultSampleRate = 16000;
    public const int MelBins = 80;
    public const int EncoderDim = 512;
    public const int DecoderDim = 512;
    public const int EncoderHeads = 8;
    public const int DecoderHeads = 8;
    public const int HeadDim = EncoderDim / EncoderHeads;

    public const int TokenStartOfTranscript = 50258;
    public const int TokenEnglish = 50259;
    public const int TokenTranscribe = 50359;
    public const int TokenNoTimestamps = 50363;
    public const int TokenEndOfTranscript = 50257;

    private const string UnsupportedFallbackMessage =
        "WhisperEngine is an HTTP /v1/audio/transcriptions client proxy with no local GGUF/neural decoding; configure an explicit endpoint or start a reachable local OpenAI-compatible STT/NPU sidecar.";

    private readonly int _encoderLayers;
    private readonly int _decoderLayers;
    private readonly int _defaultSampleRate;
    private readonly string? _defaultLanguage;
    private readonly bool _autoDiscoverNpu;
    private readonly string? _explicitEndpoint;
    private readonly string? _modelId;
    private readonly string? _apiKey;
    private readonly HttpClient? _probeHttpClient;
    private readonly TimeSpan? _timeout;
    private readonly TimeSpan? _probeTimeout;
    private readonly IReadOnlyList<(string BaseUrl, NpuSidecarRuntime Runtime)>? _discoveryCandidates;
    private readonly SemaphoreSlim _discoveryLock = new(1, 1);
    private readonly CancellationTokenSource _disposeCts = new();

    private readonly WhisperDecodeOptions? _localDecodeOptions;
    private WhisperModel? _localModel;
    private bool _ownsLocalModel;
    private OpenAiWhisperClient? _client;
    private bool _ownsClient;
    private bool _discoveryAttempted;
    private int _disposed;
    private int _activeDiscoveryUsers;
    private int _lockDisposed;

    public int SampleRate => _defaultSampleRate;
    public int EncoderLayers => Volatile.Read(ref _localModel)?.Config.EncoderLayers ?? _encoderLayers;
    public int DecoderLayers => Volatile.Read(ref _localModel)?.Config.DecoderLayers ?? _decoderLayers;
    public WhisperModel? LocalModel => Volatile.Read(ref _localModel);
    public bool HasRemoteClient => Volatile.Read(ref _client) != null;
    public bool SupportsLocalDecoding => Volatile.Read(ref _localModel) != null;
    public bool RequiresRemoteEndpoint => Volatile.Read(ref _localModel) == null;
    public string ActiveBackend => Volatile.Read(ref _localModel) is { } local
        ? local.ActiveBackend
        : (HasRemoteClient ? "RemoteOpenAiHttp" : "Unconfigured");

    public WhisperEngine(int encoderLayers = 4, int decoderLayers = 4)
        : this(new WhisperEngineOptions
        {
            EncoderLayers = encoderLayers,
            DecoderLayers = decoderLayers
        })
    {
    }

    public WhisperEngine(WhisperModel localModel, bool ownsModel = false, WhisperDecodeOptions? decodeOptions = null)
    {
        ArgumentNullException.ThrowIfNull(localModel);
        _localModel = localModel;
        _ownsLocalModel = ownsModel;
        _localDecodeOptions = decodeOptions;
        _encoderLayers = localModel.Config.EncoderLayers;
        _decoderLayers = localModel.Config.DecoderLayers;
        _defaultSampleRate = localModel.Config.SampleRate;
        _autoDiscoverNpu = false;
    }

    /// <summary>
    /// Opens a local <see cref="WhisperModel"/> (<c>.safetensors</c> or <c>.gguf</c>) wrapped in a <see cref="WhisperEngine"/>.
    /// </summary>
    public static WhisperEngine OpenLocal(
        string modelPath,
        WhisperConfig? config = null,
        string? tokenizerPath = null,
        WhisperDecodeOptions? decodeOptions = null)
    {
        var model = WhisperModel.Open(modelPath, config, tokenizer: null, tokenizerPath);
        return new WhisperEngine(model, ownsModel: true, decodeOptions);
    }

    public WhisperEngine(
        OpenAiWhisperClient client,
        bool ownsClient = false,
        int encoderLayers = 4,
        int decoderLayers = 4)
    {
        ArgumentNullException.ThrowIfNull(client);

        _encoderLayers = encoderLayers;
        _decoderLayers = decoderLayers;
        _defaultSampleRate = DefaultSampleRate;
        _client = client;
        _ownsClient = ownsClient;
        _autoDiscoverNpu = false;
    }

    public WhisperEngine(
        string endpointUrl,
        string? modelId = null,
        string? apiKey = null,
        HttpClient? httpClient = null,
        int encoderLayers = 4,
        int decoderLayers = 4)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(endpointUrl);

        _encoderLayers = encoderLayers;
        _decoderLayers = decoderLayers;
        _defaultSampleRate = DefaultSampleRate;

        if (IsLocalModelPath(endpointUrl))
        {
            _localModel = WhisperModel.Open(endpointUrl);
            _ownsLocalModel = true;
            _encoderLayers = _localModel.Config.EncoderLayers;
            _decoderLayers = _localModel.Config.DecoderLayers;
            _defaultSampleRate = _localModel.Config.SampleRate;
            _autoDiscoverNpu = false;
        }
        else if (OpenAiWhisperClient.IsAutoNpuEndpoint(endpointUrl))
        {
            _autoDiscoverNpu = true;
            _modelId = modelId;
            _apiKey = apiKey;
            _probeHttpClient = httpClient;
        }
        else
        {
            _client = new OpenAiWhisperClient(endpointUrl, modelId, apiKey, httpClient);
            _ownsClient = true;
            _autoDiscoverNpu = false;
        }
    }

    public WhisperEngine(WhisperEngineOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.SampleRate);

        _encoderLayers = options.EncoderLayers;
        _decoderLayers = options.DecoderLayers;
        _defaultSampleRate = options.SampleRate;
        _defaultLanguage = options.DefaultLanguage;
        _localDecodeOptions = options.DecodeOptions;

        if (!string.IsNullOrWhiteSpace(options.ModelPath))
        {
            _localModel = WhisperModel.Open(options.ModelPath, options.LocalConfig, tokenizer: null, options.TokenizerPath);
            _ownsLocalModel = true;
            _encoderLayers = _localModel.Config.EncoderLayers;
            _decoderLayers = _localModel.Config.DecoderLayers;
            _autoDiscoverNpu = false;
            return;
        }

        bool isAutoNpu = OpenAiWhisperClient.IsAutoNpuEndpoint(options.Endpoint);
        if (!string.IsNullOrWhiteSpace(options.Endpoint) && !isAutoNpu)
        {
            if (IsLocalModelPath(options.Endpoint))
            {
                _localModel = WhisperModel.Open(options.Endpoint, options.LocalConfig, tokenizer: null, options.TokenizerPath);
                _ownsLocalModel = true;
                _encoderLayers = _localModel.Config.EncoderLayers;
                _decoderLayers = _localModel.Config.DecoderLayers;
                _autoDiscoverNpu = false;
            }
            else
            {
                _client = new OpenAiWhisperClient(
                    baseUrl: options.Endpoint,
                    modelId: options.ModelId,
                    apiKey: options.ApiKey,
                    httpClient: options.HttpClient,
                    timeout: options.Timeout);
                _ownsClient = true;
                _autoDiscoverNpu = false;
            }
        }
        else
        {
            _autoDiscoverNpu = isAutoNpu || options.AutoDiscoverNpu;
            _modelId = options.ModelId;
            _apiKey = options.ApiKey;
            _probeHttpClient = options.HttpClient;
            _timeout = options.Timeout;
            _probeTimeout = options.ProbeTimeout;
        }
    }

    internal WhisperEngine(
        HttpClient? probeHttpClient,
        IReadOnlyList<(string BaseUrl, NpuSidecarRuntime Runtime)>? discoveryCandidates,
        string? endpoint = null,
        string? modelId = null,
        string? apiKey = null,
        bool autoDiscoverNpu = true,
        TimeSpan? probeTimeout = null,
        TimeSpan? timeout = null,
        int encoderLayers = 4,
        int decoderLayers = 4)
    {
        _encoderLayers = encoderLayers;
        _decoderLayers = decoderLayers;
        _defaultSampleRate = DefaultSampleRate;
        _probeHttpClient = probeHttpClient;
        _discoveryCandidates = discoveryCandidates;
        _explicitEndpoint = endpoint;
        _modelId = modelId;
        _apiKey = apiKey;
        _autoDiscoverNpu = autoDiscoverNpu;
        _probeTimeout = probeTimeout;
        _timeout = timeout;
    }

    public string Transcribe(ReadOnlySpan<float> audio)
        => Transcribe(audio, _defaultSampleRate, language: null);

    public string Transcribe(ReadOnlySpan<float> audio, int sampleRate, string? language = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);

        float[] audioCopy = audio.IsEmpty ? Array.Empty<float>() : audio.ToArray();
        if (SynchronizationContext.Current is not null)
        {
            return Task.Run(() => TranscribeAsync(audioCopy, sampleRate, language, CancellationToken.None))
                .GetAwaiter()
                .GetResult();
        }

        return TranscribeAsync(audioCopy, sampleRate, language, CancellationToken.None)
            .GetAwaiter()
            .GetResult();
    }

    public Task<string> TranscribeAsync(
        ReadOnlyMemory<float> audio,
        CancellationToken cancellationToken = default)
        => TranscribeAsync(audio, _defaultSampleRate, language: null, cancellationToken);

    public async Task<string> TranscribeAsync(
        ReadOnlyMemory<float> audio,
        int sampleRate,
        string? language = null,
        CancellationToken cancellationToken = default)
    {
        TranscriptionResult result = await TranscribeDetailedAsync(
            audio, sampleRate, language, cancellationToken).ConfigureAwait(false);
        return result.Text;
    }

    public async Task<TranscriptionResult> TranscribeDetailedAsync(
        ReadOnlyMemory<float> audio,
        int sampleRate,
        string? language = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);

        Interlocked.Increment(ref _activeLocalUsers);
        WhisperModel? localModel = Volatile.Read(ref _localModel);
        if (localModel != null && Volatile.Read(ref _disposed) == 0)
        {
            try
            {
                cancellationToken.ThrowIfCancellationRequested();
                var baseOpts = _localDecodeOptions ?? new WhisperDecodeOptions();
                var effectiveOpts = new WhisperDecodeOptions
                {
                    Language = language ?? _defaultLanguage ?? baseOpts.Language,
                    Translate = baseOpts.Translate,
                    IncludeTimestamps = baseOpts.IncludeTimestamps,
                    BeamSize = baseOpts.BeamSize,
                    LengthPenalty = baseOpts.LengthPenalty,
                    MaxNewTokens = baseOpts.MaxNewTokens,
                    RepetitionNgramSize = baseOpts.RepetitionNgramSize,
                    MaxRepetitionCount = baseOpts.MaxRepetitionCount,
                    NoSpeechThreshold = baseOpts.NoSpeechThreshold,
                    PadToWindowLength = baseOpts.PadToWindowLength,
                    CaptureCrossAttention = baseOpts.CaptureCrossAttention,
                    AlignAttLayer = baseOpts.AlignAttLayer
                };

                return await Task.Run(() => localModel.Transcribe(audio.Span, sampleRate, effectiveOpts), cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                if (Interlocked.Decrement(ref _activeLocalUsers) == 0 && Volatile.Read(ref _disposed) != 0 && _ownsLocalModel)
                {
                    Interlocked.Exchange(ref _localModel, null)?.Dispose();
                }
            }
        }
        if (Interlocked.Decrement(ref _activeLocalUsers) == 0 && Volatile.Read(ref _disposed) != 0 && _ownsLocalModel)
        {
            Interlocked.Exchange(ref _localModel, null)?.Dispose();
        }
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        OpenAiWhisperClient? client = await ResolveClientAsync(cancellationToken).ConfigureAwait(false);
        if (client == null)
            throw new NotSupportedException(UnsupportedFallbackMessage);

        return await client.TranscribeDetailedAsync(
            samples: audio,
            sampleRate: sampleRate,
            language: language ?? _defaultLanguage,
            responseFormat: null,
            cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    private static bool IsLocalModelPath(string value)
    {
        if (string.IsNullOrWhiteSpace(value)) return false;
        if (value.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            value.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            return false;

        return value.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ||
               value.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);
    }

    private async Task<OpenAiWhisperClient?> ResolveClientAsync(CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        var existing = Volatile.Read(ref _client);
        if (existing != null)
            return existing;

        if (!_autoDiscoverNpu || _discoveryAttempted)
            return null;

        Interlocked.Increment(ref _activeDiscoveryUsers);
        bool acquired = false;
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

            try
            {
                await _discoveryLock.WaitAsync(cancellationToken).ConfigureAwait(false);
                acquired = true;
            }
            catch (ObjectDisposedException)
            {
                throw new ObjectDisposedException(nameof(WhisperEngine));
            }

            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_client != null)
                return _client;
            if (_discoveryAttempted)
                return null;

            CancellationTokenSource linkedCts;
            try
            {
                linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _disposeCts.Token);
            }
            catch (ObjectDisposedException)
            {
                throw new ObjectDisposedException(nameof(WhisperEngine));
            }

            OpenAiWhisperClient? discovered;
            using (linkedCts)
            {
                try
                {
                    discovered = await OpenAiWhisperClient.DiscoverAsync(
                        httpClient: _probeHttpClient,
                        candidates: _discoveryCandidates,
                        explicitEndpoint: _explicitEndpoint,
                        modelId: _modelId,
                        apiKey: _apiKey,
                        probeTimeout: _probeTimeout,
                        requestTimeout: _timeout,
                        cancellationToken: linkedCts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (Volatile.Read(ref _disposed) != 0 && !cancellationToken.IsCancellationRequested)
                {
                    throw new ObjectDisposedException(nameof(WhisperEngine));
                }
            }

            if (Volatile.Read(ref _disposed) != 0)
            {
                discovered?.Dispose();
                throw new ObjectDisposedException(nameof(WhisperEngine));
            }

            _discoveryAttempted = true;
            if (discovered != null)
            {
                _ownsClient = true;
                Volatile.Write(ref _client, discovered);
            }

            return discovered;
        }
        finally
        {
            if (acquired)
            {
                try { _discoveryLock.Release(); } catch (ObjectDisposedException) { }
            }

            if (Interlocked.Decrement(ref _activeDiscoveryUsers) == 0 && Volatile.Read(ref _disposed) != 0)
            {
                TryDisposeDiscoveryResources();
            }
        }
    }

    private int _activeLocalUsers;

    private void TryDisposeDiscoveryResources()
    {
        if (Interlocked.CompareExchange(ref _lockDisposed, 1, 0) == 0)
        {
            _discoveryLock.Dispose();
            _disposeCts.Dispose();
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        try { _disposeCts.Cancel(); } catch (ObjectDisposedException) { }

        if (_ownsClient)
            Interlocked.Exchange(ref _client, null)?.Dispose();
        if (_ownsLocalModel && Volatile.Read(ref _activeLocalUsers) == 0)
            Interlocked.Exchange(ref _localModel, null)?.Dispose();

        // Only dispose _discoveryLock / _disposeCts immediately if no ResolveClientAsync caller is active;
        // otherwise the final exiting caller disposes them deterministically without leak or race.
        if (Volatile.Read(ref _activeDiscoveryUsers) == 0)
        {
            TryDisposeDiscoveryResources();
        }
    }
}
