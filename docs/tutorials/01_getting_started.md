# Tutorial: Getting Started with Glacier.Media

This guide shows how to build `Glacier.Media`, run its test suite, and synthesize a 24 kHz WAV speech file in C# without downloading external model weights.

## Prerequisites

- **.NET 10 SDK** installed on Windows, Linux, or macOS.
- Repository cloned locally (or `dotnet add package Glacier.Media`).
- For FLUX.1 image or Wan 2.1 video generation, local `.gguf` and `.safetensors` weights are required.

## Step 1: Build and Run Tests

From the `Glacier.Media` root directory:

```powershell
dotnet build Glacier.Media.slnx -c Release
dotnet test Glacier.Media.slnx -c Release
```

## Step 2: Synthesize Speech with Zero External Weights

`ProceduralFormantTtsEngine` computes 24 kHz audio mathematically using glottal flow and vocal-tract biquad filters, writing directly to `WavWriter`:

```csharp
using Glacier.Media.Audio;

using var tts = new ProceduralFormantTtsEngine();
tts.SynthesizeToFile(
    text: "Glacier Media generates audio directly in pure C sharp.",
    outputPath: "quickstart.wav",
    voice: KokoroVoice.AfHeart,
    speed: 1.0f);
```

Open `quickstart.wav` in any media player to hear the synthesized output.

## Step 3: Move to Neural TTS and Diffusion

When you have local SafeTensors or GGUF weights ready:

- Check [`docs/manual/audio.md`](../manual/audio.md) for `KittenTtsEngine` (distilled StyleTTS 2 / HiFi-GAN) and `WhisperEngine` / `OpenAiWhisperClient`.
- Check [`docs/manual/image-and-video.md`](../manual/image-and-video.md) for `DiffusionGgufPipeline` (FLUX.1) and `VideoGenerationPipeline` (Wan 2.1).
- Check [`docs/manual/vision.md`](../manual/vision.md) for `VisionPreprocessor` and `VideoFrameSampler`.
