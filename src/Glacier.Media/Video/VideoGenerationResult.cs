namespace Glacier.Media.Video;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Media.Audio;
using Glacier.Media.Image;

/// <summary>
/// Result container for generated video containing frame pixel buffers, optional synchronized audio PCM,
/// and multi-format exporters.
/// </summary>
public sealed class VideoGenerationResult
{
    public IReadOnlyList<byte[]> Frames { get; }
    public int Width { get; }
    public int Height { get; }
    public int NumFrames => Frames.Count;
    public int Fps { get; }
    public long ElapsedMilliseconds { get; }
    public string Prompt { get; }
    public CameraMotion CameraMotion { get; }

    /// <summary>Optional interleaved PCM audio samples in <c>[-1, 1]</c> (e.g. LTX-2 synchronized 24 kHz stereo).</summary>
    public float[]? AudioSamples { get; }

    /// <summary>Audio sample rate in Hz when <see cref="HasAudio"/> is true.</summary>
    public int AudioSampleRate { get; }

    /// <summary>Audio channel count when <see cref="HasAudio"/> is true.</summary>
    public int AudioChannels { get; }

    /// <summary>True when synchronized audio samples are attached to this generated clip.</summary>
    public bool HasAudio => AudioSamples is { Length: > 0 } && AudioSampleRate > 0 && AudioChannels > 0;

    public VideoGenerationResult(
        IReadOnlyList<byte[]> frames,
        int width,
        int height,
        int fps,
        long elapsedMilliseconds,
        string prompt,
        CameraMotion motion,
        float[]? audioSamples = null,
        int audioSampleRate = 0,
        int audioChannels = 0)
    {
        Frames = frames;
        Width = width;
        Height = height;
        Fps = fps;
        ElapsedMilliseconds = elapsedMilliseconds;
        Prompt = prompt;
        CameraMotion = motion;
        AudioSamples = audioSamples;
        AudioSampleRate = audioSampleRate;
        AudioChannels = audioChannels;
    }

    /// <summary>
    /// Exports synchronized audio samples to a 16-bit PCM WAV file using pure-C# <see cref="WavWriter"/>.
    /// Preserves interleaved multi-channel stereo layout without duplicating samples.
    /// </summary>
    public void SaveWav(string path)
    {
        if (!HasAudio)
            throw new InvalidOperationException("VideoGenerationResult does not contain audio samples.");
        WavWriter.WriteInterleavedPcm16(path, AudioSamples!, AudioSampleRate, (short)AudioChannels);
    }

    /// <summary>
    /// Exports the generated video sequence to an Animated PNG (APNG) file.
    /// </summary>
    public void SaveApng(string path)
    {
        ApngWriter.SaveApng(path, Frames, Width, Height, Fps);
    }

    /// <summary>
    /// Exports the generated video sequence to an Animated GIF89a file.
    /// </summary>
    public void SaveGif(string path)
    {
        GifWriter.SaveGif(path, Frames, Width, Height, Fps);
    }

    /// <summary>
    /// Exports the generated video sequence to a standard RIFF/AVI container file.
    /// </summary>
    public void SaveAvi(string path)
    {
        AviWriter.SaveAvi(path, Frames, Width, Height, Fps);
    }

    /// <summary>
    /// Exports the generated video sequence to a compressed Motion-JPEG RIFF/AVI container file.
    /// </summary>
    public void SaveMjpegAvi(string path, int quality = 90)
    {
        AviWriter.SaveMjpegAvi(path, Frames, Width, Height, Fps, quality);
    }

    /// <summary>
    /// Exports the generated video sequence to an ISO-BMFF MP4 container file (MJPEG via <see cref="Mp4Muxer"/>).
    /// </summary>
    public void SaveMp4(string path, int quality = 90)
    {
        Mp4Muxer.SaveMjpegMp4(path, Frames, Width, Height, Fps, quality);
    }

    /// <summary>
    /// Exports the generated video sequence to a lossless planar YUV420p YUV4MPEG2 (.y4m) stream file.
    /// </summary>
    public void SaveY4m(string path, ColorMatrix matrix = ColorMatrix.Bt709Full)
    {
        Y4mWriter.SaveY4m(path, Frames, Width, Height, Fps, matrix);
    }

    /// <summary>
    /// Exports each video frame as a separate PNG or BMP file in the target directory.
    /// </summary>
    public void SaveFrames(string directory, string format = "png")
    {
        Directory.CreateDirectory(directory);
        for (int i = 0; i < Frames.Count; i++)
        {
            string ext = format.TrimStart('.').ToLowerInvariant();
            string fileName = $"frame_{i + 1:D4}.{ext}";
            string fullPath = Path.Combine(directory, fileName);

            if (ext == "bmp")
            {
                BmpWriter.SaveBmp24(fullPath, Frames[i], Width, Height);
            }
            else
            {
                PngWriter.SavePng24(fullPath, Frames[i], Width, Height);
            }
        }
    }

    /// <summary>
    /// Automatically saves the video based on the file extension (.mp4, .y4m, .apng, .png, .gif, .avi).
    /// </summary>
    public void Save(string path)
    {
        string ext = Path.GetExtension(path).ToLowerInvariant();
        switch (ext)
        {
            case ".mp4":
            case ".m4v":
                SaveMp4(path);
                break;
            case ".y4m":
                SaveY4m(path);
                break;
            case ".gif":
                SaveGif(path);
                break;
            case ".avi":
                SaveAvi(path);
                break;
            case ".apng":
            case ".png":
            default:
                SaveApng(path);
                break;
        }
    }
}
