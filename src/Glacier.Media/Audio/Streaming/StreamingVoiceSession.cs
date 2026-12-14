namespace Glacier.Media.Audio.Streaming;

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Media.Audio.Vad;

/// <summary>
/// Full-duplex conversational voice session linking on-device VAD + endpointing, STT, streaming LLM token output,
/// clause-chunked streaming TTS, and instant barge-in cancellation on user speech onset.
/// </summary>
public sealed class StreamingVoiceSession : IDisposable
{
    private readonly SpeechEndpointDetector _endpoint;
    private readonly ISpeechRecognizer _recognizer;
    private readonly ISpeechSynthesizer _synthesizer;
    private readonly IAudioOutputSink _outputSink;
    private readonly Func<string, CancellationToken, IAsyncEnumerable<string>> _responseStreamFactory;
    private readonly TtsSynthesisOptions _ttsOptions;

    private readonly object _turnLock = new();
    private CancellationTokenSource? _activeTurnCts;
    private Task _activeTurnTask = Task.CompletedTask;
    private int _bargeInCount;
    private int _completedTurns;
    private bool _disposed;

    public int BargeInCount => Volatile.Read(ref _bargeInCount);
    public int CompletedTurns => Volatile.Read(ref _completedTurns);
    public bool IsAssistantSpeaking
    {
        get
        {
            lock (_turnLock)
            {
                return _activeTurnCts != null || !_activeTurnTask.IsCompleted;
            }
        }
    }

    public event Action? OnBargeIn;
    public event Action<string>? OnTranscriptReady;

    public StreamingVoiceSession(
        SpeechEndpointDetector endpointDetector,
        ISpeechRecognizer recognizer,
        ISpeechSynthesizer synthesizer,
        IAudioOutputSink outputSink,
        Func<string, CancellationToken, IAsyncEnumerable<string>> responseStreamFactory,
        TtsSynthesisOptions? ttsOptions = null)
    {
        ArgumentNullException.ThrowIfNull(endpointDetector);
        ArgumentNullException.ThrowIfNull(recognizer);
        ArgumentNullException.ThrowIfNull(synthesizer);
        ArgumentNullException.ThrowIfNull(outputSink);
        ArgumentNullException.ThrowIfNull(responseStreamFactory);

        _endpoint = endpointDetector;
        _recognizer = recognizer;
        _synthesizer = synthesizer;
        _outputSink = outputSink;
        _responseStreamFactory = responseStreamFactory;
        _ttsOptions = ttsOptions ?? new TtsSynthesisOptions();
    }

    /// <summary>
    /// Feeds one live microphone PCM chunk (length == <see cref="SpeechEndpointDetector.ChunkSamples"/>).
    /// Immediately triggers barge-in cancellation if user speech interrupts active assistant speech, and
    /// dispatches STT -&gt; streaming LLM -&gt; streaming TTS playback as soon as an utterance completes.
    /// </summary>
    public EndpointStepResult PushAudioChunk(ReadOnlySpan<float> pcmChunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        EndpointStepResult step = _endpoint.ProcessChunk(pcmChunk);

        if (step.BargeInTriggered && IsAssistantSpeaking)
        {
            CancelActiveResponse();
            Interlocked.Increment(ref _bargeInCount);
            OnBargeIn?.Invoke();
        }

        if (step.CompletedUtterance is { Length: > 0 } utterance)
        {
            StartTurn(utterance);
        }

        return step;
    }

    /// <summary>
    /// Explicitly triggers a conversational streaming response for an already-segmented utterance.
    /// Cancels any previous in-flight response turn before starting.
    /// </summary>
    public Task RunUtteranceAsync(ReadOnlyMemory<float> utteranceAudio, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return StartTurn(utteranceAudio, cancellationToken);
    }

    /// <summary>
    /// Immediately cancels any active LLM generation / TTS synthesis and stops the audio output sink.
    /// </summary>
    public void CancelActiveResponse()
    {
        CancellationTokenSource? toCancel;
        lock (_turnLock)
        {
            toCancel = _activeTurnCts;
        }
        try { toCancel?.Cancel(); } catch (ObjectDisposedException) { }
        _outputSink.Stop();
    }

    /// <summary>
    /// Awaits completion (or cancellation) of the currently running assistant response turn.
    /// </summary>
    public Task WaitForCurrentTurnAsync()
    {
        lock (_turnLock)
        {
            return _activeTurnTask;
        }
    }

    private Task StartTurn(ReadOnlyMemory<float> utteranceAudio, CancellationToken externalCt = default)
    {
        CancellationTokenSource turnCts = externalCt.CanBeCanceled
            ? CancellationTokenSource.CreateLinkedTokenSource(externalCt)
            : new CancellationTokenSource();

        CancellationTokenSource? previousCts;
        lock (_turnLock)
        {
            previousCts = _activeTurnCts;
            _activeTurnCts = turnCts;
        }

        if (previousCts != null)
        {
            try { previousCts.Cancel(); } catch (ObjectDisposedException) { }
            _outputSink.Stop();
        }

        Task turnTask = ExecuteTurnAsync(utteranceAudio, turnCts);
        lock (_turnLock)
        {
            if (ReferenceEquals(_activeTurnCts, turnCts))
                _activeTurnTask = turnTask;
        }

        return turnTask;
    }

    private async Task ExecuteTurnAsync(ReadOnlyMemory<float> utteranceAudio, CancellationTokenSource turnCts)
    {
        CancellationToken ct = turnCts.Token;
        try
        {
            string transcript = await _recognizer.TranscribeAsync(
                utteranceAudio,
                _endpoint.SampleRate,
                language: null,
                cancellationToken: ct).ConfigureAwait(false);

            if (string.IsNullOrWhiteSpace(transcript))
                return;

            OnTranscriptReady?.Invoke(transcript);

            IAsyncEnumerable<string> llmTokens = _responseStreamFactory(transcript, ct);
            await foreach (string clause in TextChunker.AccumulateStreamAsync(llmTokens, cancellationToken: ct).ConfigureAwait(false))
            {
                ct.ThrowIfCancellationRequested();
                await foreach (ReadOnlyMemory<float> audioChunk in _synthesizer.SynthesizeStreamAsync(clause, _ttsOptions, ct).ConfigureAwait(false))
                {
                    ct.ThrowIfCancellationRequested();
                    await _outputSink.WriteAsync(audioChunk, ct).ConfigureAwait(false);
                }
            }

            Interlocked.Increment(ref _completedTurns);
        }
        catch (OperationCanceledException)
        {
            // Expected on barge-in or shutdown
        }
        finally
        {
            lock (_turnLock)
            {
                if (ReferenceEquals(_activeTurnCts, turnCts))
                    _activeTurnCts = null;
            }
            turnCts.Dispose();
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            CancelActiveResponse();
        }
    }
}
