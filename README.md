![Glacier.Media Banner](assets/banner.jpg)

# Glacier.Media

[![NuGet CI](https://github.com/ian-cowley/Glacier.Media/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Media/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet](https://img.shields.io/nuget/v/Glacier.Media.svg)](https://www.nuget.org/packages/Glacier.Media/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Media` is a pure C# generative audio, image, video, and multimodal vision library for `.NET 10+` built on `Glacier.Inference`. It runs local neural speech synthesis (`KittenTtsEngine`), procedural vocal-tract synthesis, FLUX.1 image generation, Wan 2.1 video generation, and speech transcription in-process.

Everything from CLIP-L/T5-XXL prompt encoding and Euler flow-matching trajectories to WAV, PNG, BMP, APNG, GIF, and AVI container writers stays inside Native AOT-compatible managed code with AVX-512/AVX2 kernels and optional NVIDIA CUDA acceleration.

![Glacier.Media Overview](assets/overview.jpg)

## Quick Start

```powershell
dotnet add package Glacier.Media
```

Synthesize speech to a 24 kHz PCM WAV file with zero external weights using `ProceduralFormantTtsEngine`:

```csharp
using Glacier.Media.Audio;

using var tts = new ProceduralFormantTtsEngine();
tts.SynthesizeToFile(
    text: "Glacier Media synthesizes speech directly in C sharp.",
    outputPath: "hello.wav",
    voice: KokoroVoice.AfHeart,
    speed: 1.0f);
```

Generate a FLUX.1 image from local GGUF and SafeTensors weights (`DiffusionGgufModel` + `DiffusionGgufPipeline`):

```csharp
using Glacier.Media.Image;
using Glacier.Media.Image.Gguf;

using var model = DiffusionGgufModel.Open("flux1-schnell-Q4_K_M.gguf");
using var pipeline = new DiffusionGgufPipeline(
    model,
    vaeSafetensorsPath: "ae.safetensors",
    clipSafetensorsPath: "clip_l.safetensors",
    t5GgufPath: "t5xxl.gguf");

ImageGenerationResult img = pipeline.Generate("Misty Nordic fjord at dawn", width: 512, height: 512, numSteps: 4);
PngWriter.SavePng24("fjord.png", img.RgbPixels, img.Width, img.Height);
```

## Key Capabilities

| Subsystem | Core Types | Highlights |
| :--- | :--- | :--- |
| **Audio (TTS & STT)** | `KittenTtsEngine`, `ProceduralFormantTtsEngine`, `KokoroTtsEngine`, `WhisperEngine` | Distilled StyleTTS 2 / HiFi-GAN via SafeTensors, 24 kHz formant TTS, OpenAI `/v1/audio/transcriptions` |
| **Image Generation** | `DiffusionGgufModel`, `DiffusionGgufPipeline`, `FluxDiT`, `FluxVaeDecoder` | Built-in CLIP-L BPE and T5-XXL SentencePiece encoders with Euler flow matching |
| **Video Generation** | `VideoGenerationPipeline`, `WanDiT`, `Wan3DVaeDecoder`, `ApngWriter`, `AviWriter` | 3D spatio-temporal DiT, causal 3D VAE decoding, pure C# APNG/GIF/AVI writers |
| **Vision & Kernels** | `VisionPreprocessor`, `MultimodalProjector`, `MediaKernels`, `KittenTensorOps` | AVX-512/AVX2 math kernels, optional CUDA offload, `[Experimental("GLACIER_EXP001")]` test surfaces |

## Benchmarks

Measured in Release on `AMD Ryzen AI 9 HX 370` (Zen 5 AVX-512), Windows 11, `.NET 10.0.15`:

| Workload | Shape / Scope | Result | Notes |
| :--- | :--- | ---: | :--- |
| `MelSpectrogram.Process` | 30 s @ 16 kHz (`80 x 2,998`) | **1.115 ms** | Sparse Mel filterbanks + vectorized FFT |
| `MediaKernels.ConvertFrameBottomUp` | `1920 x 1080` RGB -> BGR | **237.4 us** | **4,212 FPS** (`0 B` heap alloc) |
| `VisionPreprocessor.ExtractPatches` | `1024^2 -> 392^2` (`14x14`) | **1.055 ms** | 784 patches (`parallel` resample) |
| `KittenTensorOps.BatchLinear` | `64 x 512 -> 512` | **0.205 ms** | 4-row tiled `Vector512` FMA |

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — build from source and synthesize your first WAV and PNG outputs
- [User Manual](docs/manual.md) — overview plus dedicated guides for [Audio](docs/manual/audio.md), [Image & Video](docs/manual/image-and-video.md), and [Vision](docs/manual/vision.md)
- [Architecture](docs/architecture.md) — `MediaKernels`, DiT flow-matching pipelines, KittenTTS, and container encoding
- [Benchmarks](docs/benchmarks.md) and [Changelog](CHANGELOG.md) — kernel timings and release history (`v1.1.7`)

## Part of the Glacier Ecosystem

`Glacier.Media` adds multimodal generation and speech pipelines to the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference) — underlying GGUF loader, tensor ops, and CUDA execution backend
- [Glacier.Vision](https://github.com/ian-cowley/Glacier.Vision) — classical zero-allocation computer vision filters, features, and optical flow
- [Glacier.Agent](https://github.com/ian-cowley/Glacier.Agent) — autonomous agent runtime pairing tools with local audio and vision
- [Glacier.Graphics](https://github.com/ian-cowley/Glacier.Graphics) — pure managed 2D vector engine, typography, and PNG/JPEG/PDF export

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
