namespace Glacier.Media.Audio;

using System;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Unified pure-C# Native AOT speech-to-text recognizer contract for local and remote STT backends.
/// </summary>
public interface ISpeechRecognizer : IDisposable
{
    int SampleRate { get; }
    bool SupportsLocalDecoding { get; }
    string ActiveBackend { get; }

    Task<string> TranscribeAsync(
        ReadOnlyMemory<float> audio,
        int sampleRate,
        string? language = null,
        CancellationToken cancellationToken = default);

    Task<TranscriptionResult> TranscribeDetailedAsync(
        ReadOnlyMemory<float> audio,
        int sampleRate,
        string? language = null,
        CancellationToken cancellationToken = default);
}
