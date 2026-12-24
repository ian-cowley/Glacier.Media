![Glacier.Media Banner](assets/banner.jpg)

# Glacier.Media

[![NuGet CI](https://github.com/ian-cowley/Glacier.Media/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Media/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet](https://img.shields.io/nuget/v/Glacier.Media.svg)](https://www.nuget.org/packages/Glacier.Media/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Media` (`v1.4.0`) is a pure C# generative audio, image, video, and vision library for `.NET 10+` built on `Glacier.Inference` (`1.16.2`). It runs local neural speech synthesis (`Qwen3-TTS-12Hz-1.7B` VoiceDesign/CustomVoice/Base zero-shot voice cloning, KittenTTS Nano, Kokoro-82M, and Vocos), local SafeTensors/GGUF Whisper speech recognition with streaming LocalAgreement-2 and AlignAtt, on-device Silero/spectral VAD with barge-in, FLUX.1 image generation, editing, and decoupled multi-LoRA, Wan 2.1 video generation with Radial Sparse Attention and I2V/FLF2V, and GGUF Vision Transformer encoding inside Native AOT-compatible managed code.

Execution targets AVX-512/AVX2 and ARM64 NEON (`AdvSimd.Arm64` / `Crc32.Arm64`) CPU kernels (`QuantKernels.SgemmNT`, `MediaKernels`, `PngFilterPrimitives`, `SimdAudioMath`) and dual-vendor GPU offload (`MediaGpuRuntime` on NVIDIA CUDA and AMD ROCm/HIP with WMMA/MMA quantized GEMMs and tiled VAE decoding). Container and image codecs (`WAV`, `PNG`, `APNG`, `JPEG` decode, progressive/fragmented `MP4`, `MJPEG AVI`, `Y4M`, `QOI`, `BMP`, Wu+Oklab `GIF`) require no FFmpeg, libjpeg, libpng, or ONNX Runtime binaries.

![Glacier.Media Overview](assets/overview.jpg)

## Quick Start

```powershell
dotnet add package Glacier.Media
```

Synthesize speech to a 24 kHz PCM WAV file with zero external weights using `ProceduralFormantTtsEngine`, or stream neural speech from SafeTensors weights with `KittenTtsEngine`:

```csharp
using Glacier.Media.Audio;
using Glacier.Media.Audio.Kitten;

// Zero-weight procedural speech (24 kHz mono)
using var formant = new ProceduralFormantTtsEngine();
formant.SynthesizeToFile("Glacier Media runs in pure C sharp.", "hello.wav", KokoroVoice.AfHeart);

// Local neural StyleTTS 2 / KittenTTS Nano or Kokoro-82M (SafeTensors, 6.59x RT on Zen 5 CPU)
using var neural = KittenTtsEngine.CreateDefault();
await foreach (ReadOnlyMemory<float> chunk in neural.SynthesizeStreamAsync("Streaming clause-by-clause speech."))
{
    // Push chunk to IAudioOutputSink or WavWriter.WritePcm16
}
```

Generate or edit a FLUX.1 image from local GGUF and SafeTensors weights using `FlowMatchingScheduler` (`UniPc2M` / `DpmSolverPlusPlus2M`), `FlowGuidance` (`CFG-Zero*` / `APG`), `DiTStepForecaster` (`TaylorSeer` / `TeaCache`), and optional runtime `FluxLoraStack`:

```csharp
using Glacier.Media.Image;
using Glacier.Media.Image.Gguf;

using var model = DiffusionGgufModel.Open("flux1-schnell-Q4_K_S.gguf");
using var pipeline = new DiffusionGgufPipeline(
    model,
    vaeSafetensorsPath: "models/ae.safetensors",
    clipSafetensorsPath: "models/clip_l.safetensors",
    t5GgufPath: "models/t5xxl.gguf");

ImageGenerationResult img = pipeline.Generate("Misty Nordic fjord at dawn", width: 512, height: 512, numSteps: 4);
PngWriter.SavePng24("fjord.png", img.RgbPixels, img.Width, img.Height);
```

## Capabilities

| Subsystem | Core Types | Highlights |
| :--- | :--- | :--- |
| **Audio (Local STT, Neural TTS, Vocoder & VAD)** | `Qwen3TtsEngine`, `Qwen3TalkerModel`, `Qwen3CodePredictor`, `Qwen3SpeakerEncoder`, `Qwen3GpuSpeechDecoder`, `Qwen3MetalSpeechDecoder`, `WhisperConfig`, `WhisperTokenizer`, `WhisperModel`, `WhisperStreamingSession`, `WhisperEngine`, `VocosVocoder`, `KittenTtsEngine`, `KittenConfig`, `TextChunker`, `SileroVadEngine`, `SpectralVadEngine`, `SpeechEndpointDetector`, `AudioRingBuffer`, `StreamingVoiceSession`, `ProceduralFormantTtsEngine` | Pure-C# `Qwen3-TTS-12Hz-1.7B` (CUDA/HIP Graph capture, FP16 GPU/Metal 4 SpeechDecoder, zero-redundancy stateful streaming, ECAPA-TDNN voice cloning with tightened `temp=0.62` accent-lock), local SafeTensors (`F32`/`F16`/`BF16`) & GGUF (`Q4_K`..`F32`) Whisper STT (`0.0` KV-cache parity) with `LocalAgreement-2` + `AlignAtt` streaming and HTTP/NPU fallback, `47.32x` RT `VocosVocoder`, unified KittenTTS Nano & Kokoro-82M (`6.59x` RT CPU, `4.21 MiB` alloc), 0-alloc Silero VAD v5/v6, `< 250 ms` barge-in, Whisper-exact 3,000-frame Slaney mel |
| **Image Generation, Editing & LoRA** | `DiffusionGgufPipeline`, `FluxDiT`, `FluxLoraAdapter`, `FluxLoraStack`, `FluxVaeDecoder`, `FluxVaeEncoder`, `FluxClipEncoder`, `FluxT5Encoder`, `PlatoKeyProjector`, `LlmPlatoConditioningProvider` | FLUX.1 T2I, SDEdit Img2Img, Soft-Mask Inpainting, RF-Inversion, zero-dequant decoupled Kohya/Diffusers multi-LoRA (`CPU` + `CUDA` + `HIP`), T5 PAD-skip, LLM-to-DiT conditioning via `PlatoKeyProjector` v2 (centered LOOCV auto-$\lambda$ + Debiased CKA), dynamic FLUX $\mu$-shift |
| **Video Generation, Sparse Attention & Flow Core** | `VideoGenerationPipeline`, `VideoGenerationResult`, `WanDiT`, `Wan3DVaeDecoder`, `Wan3DVaeEncoder`, `RadialAttentionMask`, `RadialBlockSparseAttention`, `FlowMatchingScheduler`, `FlowGuidance`, `DiTStepForecaster`, `VideoRoPE` | Wan 2.1 T2V, VAE-backed SDEdit I2V & FLF2V (`41.56 dB` 1-frame / `38.71 dB` min 5-frame causal), 36-ch I2V detection, NeurIPS 2025 $O(N \log N)$ Radial Block-Sparse FlashAttention (`3.91x`), `UniPc2M`/`DpmSolverPlusPlus2M`, `CFG-Zero*`/`APG`, `TeaCache`/`TaylorSeer`/`FBCache`, `RIFLEx` extrapolation, `.mp4`/`.avi`/`.y4m`/`.apng`/`.gif` export |
| **Dual-GPU Runtime & Orchestration** | `MediaGpuRuntime`, `WddmVramGuard`, `SpatialTileBlender`, `MediaStageOrchestrator`, `AsyncBlockStreamer`, `MediaRagInterop` | Unified NVIDIA CUDA + AMD ROCm/HIP backend with WMMA/MMA quantized GEMMs (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`), raised-cosine tiled VAE decode, dual-GPU stage placement (`1.47x` concurrent CUDA+HIP), 2-slot async DiT block streaming (`< 2.5 GB` VRAM cap), zero-copy multimodal RAG bridge |
| **Codecs & Production Vision** | `Mp4Muxer`, `Mp4Reader`, `MediaKernels`, `PngFilterPrimitives`, `PngWriter`, `ApngWriter`, `JpegDecoder`, `MjpegEncoder`, `AviWriter`, `Y4mWriter`, `Y4mReader`, `QoiCodec`, `GifWriter`, `GgufVisionEncoder`, `VisionPreprocessor`, `VisualTokenCompressor` | Progressive & fragmented ISO-BMFF MP4 (`43.87 dB` MJPEG + H.264/HEVC NAL passthrough), AVX-512/AVX2/ARM64 NEON YUV420p/NV12 & RGB/BGR kernels, vectorized SIMD PNG/APNG filter scoring & Paeth unfilter, JPEG decode, MJPEG AVI, Y4M, QOI, Wu+Oklab delta GIF, production `GgufVisionEncoder` (`mmproj-*.gguf`), NaViT dynamic grid, `DivPrune` & `ToMe` token compression |

## Verified Benchmarks

Measured in Release (`.NET 10`, `TreatWarningsAsErrors=true`, AOT/Trim/SingleFile clean; `333` passed / `15` honest `[LocalModelFact]` missing-weight skips in `Glacier.Media.Tests`) on `AMD Ryzen AI 9 HX 370` (Zen 5 AVX-512), `NVIDIA RTX 4060 Laptop` (`sm_89`, 8 GB), `AMD Radeon 890M` (`gfx1150`, ROCm/HIP UMA), and `Apple M6` (`macOS 27.3.0`, `.NET 10.0.16`, `AdvSimd.Arm64`):

| Workload | Scope / Hardware | Result | Notes |
| :--- | :--- | ---: | :--- |
| `Qwen3TtsEngine` (Voice Clone, `Q8_0` + FP16 Decoder) | Beast RTX 3060 (`CUDA sm_86`) / RTX 4060 (`sm_89`) / Apple M6 (`Metal 4`) / Radeon 890M (`HIP gfx1150`) | **3.84x / 3.31x / 2.17x / 1.18x RT** | Streaming TTFA: `366 ms` / `433 ms` / `736 ms` / `1,188 ms`; zero-redundancy stateful causal streaming (`cosSim = 1.000000`, `maxAbsErr = 0.00000`) |
| `KittenTtsEngine.Synthesize` | Real `kitten-nano.safetensors` (`12.35 s` @ 24 kHz, CPU) | **6.59x RT** | `1,872.9 ms` (`RTF 0.152`); `4.21 MiB` steady-state alloc (**-97.0%** vs `141.68 MiB`); `1,036.5 ms` streaming TTFA |
| `VocosVocoder.Synthesize` | `1.99 s` @ 24 kHz on Zen 5 CPU (`SgemmNT` + `StftProcessor`) | **47.32x RT** | `42.1 ms` (`RTF 0.0211`); `F32 vs F16 Cos = 1.000000` |
| `WhisperModel` (SafeTensors & GGUF) | `F32`/`F16`/`Q8_0`/`Q4_K` KV-cache parity | **MaxAbsDiff `0.000`** | `F32 vs F16 MaxLogitDiff = 1.732e-4`; `LocalAgreement-2` + `AlignAtt` streaming |
| `FluxLoraStack` (Multi-LoRA) | CPU (`SgemmNT`), RTX 4060 CUDA, Radeon 890M HIP | **MaxRelErr `2.31e-7` / `5.49e-7`** | Live strength update `6.337e-7`; `0` VRAM leak on CUDA and HIP |
| `RadialBlockSparseAttention` | `T=32, HW=64, N=2048` (`82.2%` sparsity; `93.96%` @ `T=128`) | **24.18 ms (3.91x)** | Down from `94.61 ms` dense (`DenseParityMaxDiff = 8.20e-8`) |
| `Mp4Muxer` -> `Mp4Reader` -> `JpegDecoder` | `128x96x6` progressive & fragmented ISO-BMFF | **minPSNR `43.87 dB`** | Progressive `13,388 B`, Fragmented (`3 moof`) `13,700 B`, H.264/HEVC NAL passthrough |
| `GgufVisionEncoder` (Production ViT) | Real `mmproj-embeddinggemma-2-Q8_0.gguf` (`144x144`) | **774 ms** | `81 -> 9x512` tokens, `SelfCos = 1.000000`, `SunsetVsOcean = 0.8718 > SunsetVsChecker = 0.3332` |
| `Wan3DVaeEncoder` -> `Wan3DVaeDecoder` | Real `wan_2.1_vae.safetensors` (`64x64`, 1-frame & 5-frame causal) | **41.56 dB / min 38.71 dB** | `CausalLeak = 0.00`, FLF2V `41.56 -> 38.53 dB`; `Conv2D_1x1` `4.48x` (`-99.51%` GC allocs) |
| `MediaStageOrchestrator` Dual-GPU | Live RTX 4060 CUDA (`ae`) + Radeon 890M HIP (`wan_2.1_vae`) | **951 ms (1.47x)** | Down from `1,402 ms` sequential; bit-exact parity; `0 MiB` 10-iter VRAM drift on both GPUs |
| `MediaGpuRuntime` Quantized WMMA | RTX 4060 CUDA / Radeon 890M HIP (`Q4_K`–`Q8_0`) | **1.37x–3.69x** | Direct CUDA-vs-HIP cross-vendor parity (`Batch RelL2 <= 1e-4`, `MMA_Q8 <= 1e-3`) |
| Real Tiled VAE Decode (`SpatialTileBlender`) | `ae.safetensors` (`256->512`, `192 px`) & `wan_2.1_vae.safetensors` | **CosSim `0.999889` / `0.999351`** | Verified on both RTX 4060 CUDA and Radeon 890M HIP |
| `DiTStepForecaster` (TaylorSeer Order-2) | 20-step flow trajectory | **55.0% step skip (`11/20`)** | `MaxTaylorErr = 3.34e-6` (`75,700x` tighter than naive reuse) |
| `FlowMatchingScheduler` (`UniPc2M`) | Predictor-corrector convergence order | **Order 3.06 (`1.29e-4`)** | `584x` lower terminal error than `Euler` (`7.53e-2`) |
| `PlatoKeyProjector` v2 (`SgemmNT` + LOOCV) | Ridge calibration + batched projection | **42.6x–154.4x faster** | Centered LOOCV auto-$\lambda$ cut test MSE `2.37x` (`0.3615 -> 0.1528`) |
| `MelSpectrogram.Process` / `MediaKernels` | `30 s` Whisper mel / `1080p` RGB -> BGR (HX 370) | **1.115 ms / 237.4 us** | Exact `80 x 3,000` Slaney mel; `4,212 FPS` (`0 B` heap alloc) |
| `MediaKernels` RGB -> BGR (`convert_rgb_to_bgr_row`) | `1920x1080` on Apple M6 ARM64 NEON | **26,248.1 MP/s (`78.74 GB/s`)** | `0.0790 ms` median (`AdvSimd.Arm64` `VectorTableLookup`) |
| `MediaKernels` RGB -> YUV420p (`rgb_to_yuv420p`) | `1920x1080` on Apple M6 ARM64 NEON | **2,493.36 MP/s (`0.832 ms`)** | `7.480 GB/s` (`0.8317 ms` median, `2.86x` vectorized NEON BT.601) |
| `PngFilterPrimitives` Best-Filter (`png_select_apply_best_filter`) | `1920x1080` RGBA on Apple M6 ARM64 NEON | **3.175 GB/s (`2.612 ms`)** | `2.6122 ms` median (`6.89x` vectorized NEON filter scoring + encode) |
| `PngFilterPrimitives` Unfilter Paeth (`png_unfilter_paeth`) | `1920x1080` RGBA on Apple M6 ARM64 NEON | **1.067 GB/s (`7.772 ms`)** | `7.7722 ms` median (`2.13x`, `ZeroExtendWideningLower` + libpng Paeth identity) |

Full per-kernel breakdowns and cross-suite numbers are in [Benchmarks](docs/benchmarks.md).

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — build from source and produce your first WAV and PNG files
- [User Manual](docs/manual.md) — dedicated guides for [Audio](docs/manual/audio.md), [Image & Video](docs/manual/image-and-video.md), and [Vision](docs/manual/vision.md)
- [Architecture](docs/architecture.md) — `MediaGpuRuntime`, dual-GPU orchestration, flow solvers, multi-LoRA, Radial Attention, local Whisper, Vocos, unified Kokoro/Kitten TTS, and codecs
- [Benchmarks](docs/benchmarks.md) and [Changelog](CHANGELOG.md) — hardware numbers, test hygiene, and release history

## Part of the Glacier Ecosystem

`Glacier.Media` sits on top of `Glacier.Inference` (`1.16.0`) and feeds multimodal serving, tools, and retrieval across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference) — GGUF/SafeTensors loaders, `QuantKernels.SgemmNT` (`155.1 GFLOPS`), Gemma4 multimodal SIMD (`7.77x` audio / `0.999942` HF vision cosine), and CUDA/ROCm native drivers
- [Glacier.Serve](https://github.com/ian-cowley/Glacier.Serve) — Native AOT OpenAI multimodal HTTP endpoints (`POST /v1/audio/speech` at `9.19x` RT on `kitten-nano`, `/v1/audio/transcriptions`, `/v1/images/generations`, `/v1/videos/generations`, multimodal `/v1/embeddings`)
- [Glacier.Rag](https://github.com/ian-cowley/Glacier.Rag) — local GraphRAG with Matryoshka multimodal indexing via `MediaRagInterop`
- [Glacier.Agent](https://github.com/ian-cowley/Glacier.Agent) — agent loop with AOT inline media parts (`LlmPart.InlineData`) and `LocalMediaToolSuite`
- [Glacier.Vision](https://github.com/ian-cowley/Glacier.Vision) — classical zero-allocation computer vision filters, features, and optical flow
- [Glacier.Graphics](https://github.com/ian-cowley/Glacier.Graphics) — pure managed 2D vector engine, typography, and PDF/SVG export

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
