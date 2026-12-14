namespace Glacier.Media.Audio.Streaming;

using System;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Cross-platform audio playback / output sink abstraction supporting streaming PCM chunks and instant barge-in cancellation.
/// </summary>
public interface IAudioOutputSink : IDisposable
{
    int SampleRate { get; }
    ValueTask WriteAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken = default);
    void Stop();
}
