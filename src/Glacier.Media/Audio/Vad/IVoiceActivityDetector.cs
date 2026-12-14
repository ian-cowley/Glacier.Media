namespace Glacier.Media.Audio.Vad;

using System;

/// <summary>
/// Real-time streaming Voice Activity Detector (VAD) contract processing fixed-size mono PCM frames.
/// </summary>
public interface IVoiceActivityDetector : IDisposable
{
    int SampleRate { get; }
    int ChunkSamples { get; }
    bool IsNeural { get; }

    /// <summary>
    /// Evaluates one frame of mono float PCM audio (length == <see cref="ChunkSamples"/>) and returns
    /// speech presence probability in <c>[0.0, 1.0]</c>.
    /// </summary>
    float ProcessChunk(ReadOnlySpan<float> pcmChunk);

    /// <summary>
    /// Resets all recurrent/temporal internal states between independent audio streams.
    /// </summary>
    void Reset();
}
