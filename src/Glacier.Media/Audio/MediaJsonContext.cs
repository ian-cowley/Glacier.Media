namespace Glacier.Media.Audio;

using System.Collections.Generic;
using System.Text.Json.Serialization;

/// <summary>
/// AOT-serializable OpenAI-compatible <c>POST /v1/audio/speech</c> request DTO.
/// </summary>
public sealed class OpenAiSpeechRequest
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = "kokoro-82m";

    [JsonPropertyName("input")]
    public string Input { get; set; } = string.Empty;

    [JsonPropertyName("voice")]
    public string Voice { get; set; } = "bella";

    [JsonPropertyName("response_format")]
    public string ResponseFormat { get; set; } = "wav";

    [JsonPropertyName("speed")]
    public float Speed { get; set; } = 1.0f;
}

/// <summary>
/// AOT-serializable OpenAI-compatible <c>POST /v1/audio/transcriptions</c> response DTO
/// supporting both <c>json</c> and <c>verbose_json</c> payloads.
/// </summary>
public sealed class OpenAiAudioTranscriptionResponse
{
    [JsonPropertyName("task")]
    public string? Task { get; set; }

    [JsonPropertyName("language")]
    public string? Language { get; set; }

    [JsonPropertyName("duration")]
    public double? Duration { get; set; }

    [JsonPropertyName("text")]
    public string Text { get; set; } = string.Empty;

    [JsonPropertyName("segments")]
    public List<OpenAiAudioSegment>? Segments { get; set; }

    [JsonPropertyName("words")]
    public List<OpenAiAudioWord>? Words { get; set; }
}

/// <summary>
/// Segment entry in an OpenAI <c>verbose_json</c> transcription payload.
/// </summary>
public sealed class OpenAiAudioSegment
{
    [JsonPropertyName("id")]
    public int Id { get; set; }

    [JsonPropertyName("start")]
    public double Start { get; set; }

    [JsonPropertyName("end")]
    public double End { get; set; }

    [JsonPropertyName("text")]
    public string Text { get; set; } = string.Empty;
}

/// <summary>
/// Word timestamp entry in an OpenAI <c>verbose_json</c> transcription payload.
/// </summary>
public sealed class OpenAiAudioWord
{
    [JsonPropertyName("word")]
    public string Word { get; set; } = string.Empty;

    [JsonPropertyName("start")]
    public double Start { get; set; }

    [JsonPropertyName("end")]
    public double End { get; set; }
}

internal sealed class WhisperTranscriptionResponse
{
    [JsonPropertyName("text")]
    public string? Text { get; set; }

    [JsonPropertyName("language")]
    public string? Language { get; set; }

    [JsonPropertyName("duration")]
    public double? Duration { get; set; }

    [JsonPropertyName("segments")]
    public List<WhisperSegment>? Segments { get; set; }

    [JsonPropertyName("words")]
    public List<OpenAiAudioWord>? Words { get; set; }
}

internal sealed class WhisperSegment
{
    [JsonPropertyName("id")]
    public int Id { get; set; }

    [JsonPropertyName("start")]
    public double Start { get; set; }

    [JsonPropertyName("end")]
    public double End { get; set; }

    [JsonPropertyName("text")]
    public string? Text { get; set; }
}

internal sealed class WhisperErrorResponse
{
    [JsonPropertyName("error")]
    public WhisperErrorDetail? Error { get; set; }
}

internal sealed class WhisperErrorDetail
{
    [JsonPropertyName("message")]
    public string? Message { get; set; }

    [JsonPropertyName("type")]
    public string? Type { get; set; }

    [JsonPropertyName("code")]
    public string? Code { get; set; }
}

[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(OpenAiSpeechRequest))]
[JsonSerializable(typeof(OpenAiAudioTranscriptionResponse))]
[JsonSerializable(typeof(OpenAiAudioSegment))]
[JsonSerializable(typeof(OpenAiAudioWord))]
public partial class OpenAiAudioJsonContext : JsonSerializerContext
{
}

[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(OpenAiSpeechRequest))]
[JsonSerializable(typeof(OpenAiAudioTranscriptionResponse))]
[JsonSerializable(typeof(OpenAiAudioSegment))]
[JsonSerializable(typeof(OpenAiAudioWord))]
[JsonSerializable(typeof(WhisperTranscriptionResponse))]
[JsonSerializable(typeof(WhisperSegment))]
[JsonSerializable(typeof(WhisperErrorResponse))]
[JsonSerializable(typeof(WhisperErrorDetail))]
internal partial class MediaJsonContext : JsonSerializerContext
{
}
