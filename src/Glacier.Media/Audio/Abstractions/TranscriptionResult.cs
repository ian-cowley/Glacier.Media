namespace Glacier.Media.Audio;

using System.Collections.Generic;

/// <summary>
/// A single time-aligned speech recognition segment.
/// </summary>
public sealed record TranscriptionSegment(
    int Id,
    double StartSeconds,
    double EndSeconds,
    string Text,
    float Confidence = 1.0f);

/// <summary>
/// A single word-level timestamp emitted by an STT backend.
/// </summary>
public sealed record TranscriptionWord(
    string Word,
    double StartSeconds,
    double EndSeconds,
    float Confidence = 1.0f);

/// <summary>
/// Structured transcription output returned by <see cref="ISpeechRecognizer"/> implementations.
/// </summary>
public sealed record TranscriptionResult(
    string Text,
    string? Language = null,
    double? DurationSeconds = null,
    IReadOnlyList<TranscriptionSegment>? Segments = null,
    IReadOnlyList<TranscriptionWord>? Words = null);
