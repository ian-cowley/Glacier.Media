# Changelog

All notable changes to `Glacier.Media` are documented here.

## v1.3.0 (2026-12-21)

- Added ARM64 NEON (`AdvSimd`/`AdvSimd.Arm64`) SIMD hot paths in `MediaKernels` (including `VectorTableLookup` RGB/BGR shuffling and widening helpers) and `PngFilterPrimitives` (vectorized Up/Sub filter reconstruction and pairwise widening SAD accumulation), with Apple M6 parity tests (`Arm64NeonParityTests.cs`).
- Aligned `Glacier.Inference` (`1.15.0` -> `1.16.0`) package dependency.
- Apple M6 NEON benchmarks (`.NET 10.0.16`, `macOS 27.3.0`, `1920x1080`): `convert_rgb_to_bgr_row` at `0.0759 ms` median (`27,320.2 MP/s`, `81.96 GB/s`), `rgb_to_yuv420p` at `2.3794 ms` (`871.48 MP/s`, `2.614 GB/s`), `png_select_apply_best_filter` (RGBA) at `17.9958 ms` (`0.461 GB/s`), and `png_unfilter_paeth` (RGBA) at `16.5744 ms` (`0.500 GB/s`; Paeth predictor carries a sequential byte dependency).

## v1.2.0 (2026-12-14)

- Aligned `Glacier.Inference` package dependency to `1.15.0` (AVX-512 `QuantKernels.SgemmNT`, Gemma4 multimodal SIMD, and loopback proxy bypass).

### Dual-Vendor GPU Runtime, Tiled VAE & Orchestration
- Added `MediaGpuRuntime` (`Media/MediaGpuRuntime.cs`) unifying NVIDIA CUDA (`sm_89`) and AMD ROCm/HIP (`gfx1150`) execution with WMMA/MMA quantized GEMMs (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) and verified cross-vendor numerical parity (`Batch RelL2 <= 1e-4`, `MMA_Q8 <= 1e-3`).
- Added `WddmVramGuard` and `SpatialTileBlender` (exact 1D/2D raised-cosine partition-of-unity blending, `<= 1e-5` error), fixing `FluxVaeDecoder` `256->512` VRAM overflow (`CosSim = 0.999889`) and enabling tiled `Wan3DVaeDecoder` (`CosSim = 0.999351`) on both RTX 4060 CUDA and Radeon 890M HIP.
- Added `MediaStageOrchestrator` (verified `1.47x` concurrent dual-GPU CUDA+HIP throughput with `0 MiB` VRAM drift across 10 iterations), `AsyncBlockStreamer` (2-slot ping-pong VRAM block prefetching capping DiT VRAM `< 2.5 GB`, bit-exact `maxDiff = 0.0` on CUDA and HIP), and `MediaRagInterop` (zero-copy RGB24/PCM16k/keyframe bridge for multimodal GraphRAG).

### Image & Video Generation, Flow Solvers, LoRA & Conditioning
- Upgraded `FlowMatchingScheduler` with higher-order solvers (`Heun`, `Midpoint`, `DpmSolverPlusPlus2M`, `UniPc2M` achieving order `3.06`) and dynamic FLUX $\mu$-shift.
- Added `FlowGuidance` (`CFG`, `CFG-Zero*`, `APG`, FLUX.1-dev distilled guidance) and `DiTStepForecaster` (`TeaCache`, Order-1/2 `TaylorSeer` skipping `55.0%` of steps at `3.34e-6` error, `FBCache`), wired into `FluxDiT`, `WanDiT`, `DiffusionGgufPipeline`, and `VideoGenerationPipeline`.
- Added `FluxLoraAdapter` and `FluxLoraStack` (`Image/Flux/`) loading Kohya, Diffusers/PEFT, and BFL `.safetensors` LoRAs (`F32`/`F16`/`BF16`) with zero base-weight dequantization across CPU (`QuantKernels.SgemmNT`, `MaxRelErr = 2.31e-7`), RTX 4060 CUDA, and Radeon 890M ROCm/HIP (`MaxRelErr = 5.492e-7`, live strength update `6.337e-7`, `0` VRAM leak).
- Added `FluxVaeEncoder` (`ae.safetensors` `encoder.*`, `PSNR > 26 dB` real round-trip) powering SDEdit Img2Img, Soft-Mask Inpainting, and RF-Inversion in `DiffusionGgufPipeline`, plus `FluxT5Encoder` PAD-token QKV skip and tiled pooled `FluxVaeDecoder.Cpu`.
- Added `IPromptConditioningProvider` and `LlmPlatoConditioningProvider` to condition FLUX/Wan from local LLMs (`Qwen3.5-4B`) via `PlatoKeyProjector` v2 (`SgemmNT` `42.6x–154.4x` speedup, centered LOOCV auto-$\lambda$ `2.37x` lower test MSE, and Debiased Linear CKA) without loading 4.8 GB T5-XXL.
- Added `Wan3DVaeEncoder` (`wan_2.1_vae.safetensors` `encoder.*` + `conv1`, verified `41.56 dB` 1-frame and `38.71 dB` min 5-frame causal PSNR with `0.00` causal leak), real VAE-backed SDEdit I2V + First-Last-Frame (FLF2V) anchoring, automatic 36-channel I2V mask-concat detection, `RIFLEx` temporal extrapolation in `VideoRoPE`, lazy procedural fallback allocation (`568 B` ctor vs `64 MB` eager), and `Wan3DVaeDecoder.Kernels` `SgemmNT` (`4.48x` `Conv2D_1x1`, `1.61x` `Conv3D_Causal`, `-99.51%` GC allocs) + RMSNorm epsilon parity.
- Added NeurIPS 2025 $O(N \log N)$ `RadialAttentionMask` and AVX-512/AVX2 tiled FlashAttention-2 `RadialBlockSparseAttention` (`94.61 -> 24.18 ms` = `3.91x` speedup at `T=32, HW=64, N=2048` / `82.2%` sparsity; `93.96%` at `T=128`; `DenseParityMaxDiff = 8.20e-8`).

### Audio (Local Whisper STT, Vocos Vocoder, Unified Kokoro-82M/KittenTTS, VAD & Barge-In)
- Added pure-C# local neural STT: `WhisperConfig` (`Tiny` through `LargeV3Turbo` 128-mel), `WhisperTokenizer` (AOT GPT-2 byte-level BPE, 100 languages, 20 ms timestamps), `WhisperModel` (HuggingFace `.safetensors` `F32`/`F16`/`BF16` and `whisper.cpp` `.gguf` `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F16`/`F32` with `MaxAbsDiff = 0.000` KV-cache parity, beam search, n-gram repetition guard, and AlignAtt capture), and `WhisperStreamingSession` (`LocalAgreement-2` + `AlignAtt`), wired into `WhisperEngine` (`OpenLocal` / `ModelPath` alongside remote HTTP/NPU fallback).
- Added pure-C# `VocosVocoder` and `VocosConfig` (`Audio/Vocoders/`, ICLR 2024 ConvNeXt1D in frame-major AVX-512 layout + `SgemmNT` pointwise MLPs + `StftProcessor` iSTFT head, SafeTensors `F32`/`F16`/`BF16`, verified `47.32x` real-time on Zen 5 CPU at `42.1 ms` for `1.99 s` @ 24 kHz and `F32 vs F16 Cos = 1.000000`).
- Unified `KittenTtsEngine` and `KittenConfig.CreateKokoro82M()` to execute both KittenTTS Nano and Kokoro-82M (`F32`/`F16`/`BF16`, WeightNorm fusion, PyTorch LSTM gate reordering, voice blending, pitch/energy control) with `QuantKernels.SgemmNT` im2col/polyphase GEMM, SIMD Snake/Tanh/Sigmoid, and hybrid best-fit `AudioScratchPool` (`6.59x` real-time on Zen 5 CPU, `RTF = 0.152`, `4.21 MiB` steady-state allocation = `-97.0%` vs `141.68 MiB`, `1,036.5 ms` streaming TTFA).
- Added `TextChunker` (ALBERT `< 512`-token clause chunking + cosine-squared OLA crossfade), `ISpeechSynthesizer`, `ISpeechRecognizer`, `TranscriptionResult`, and public Native AOT OpenAI audio DTOs (`OpenAiAudioJsonContext`).
- Added on-device `SileroVadEngine` (v5/v6 SafeTensors, `0 B/chunk` hot path), `SpectralVadEngine`, `SpeechEndpointDetector` (hysteresis + pre-roll), lock-free SPSC `AudioRingBuffer` (`Write` + `WriteOrDrop`), and full-duplex `StreamingVoiceSession` (`< 250 ms` barge-in cancellation).
- Added `StftProcessor` (pow2 + Bluestein arbitrary-N), polyphase sinc `AudioResampler`, and streaming/interleaved `WavWriter` helpers.
- Fixed P0 bugs: `AudioPlayer` async waveOut UAF, Whisper `MelSpectrogram` exact `N=400` / Slaney / `3,000`-frame compliance (`1.115 ms`), `OpenAiWhisperClient` loopback proxy bypass, and `VoicePipeline` neural routing.

### Codecs, SIMD Kernels, Production GGUF Vision & CI Hygiene
- Expanded AVX-512/AVX2 `MediaKernels` (BT.709/BT.601 Full & Studio YUV420p/NV12 with `<= 1 LSB` float-oracle parity, `VPSADBW` motion energy, Catmull-Rom blend).
- Added pure-C# ISO-BMFF `Mp4Muxer` and `Mp4Reader` (progressive fast-start and fragmented `moof`/`mdat` MP4, MJPEG/PhotoJpeg `43.87 dB` round-trip, and H.264 `avc1`/`avcC` + HEVC `hvc1`/`hvcC` raw NAL passthrough) and wired `SaveMp4`, `SaveMjpegAvi`, `SaveY4m`, and extension-based `Save` into `VideoGenerationResult`.
- Added pure-C# `JpegDecoder`, `MjpegEncoder`, `AviWriter.SaveMjpegAvi`, `Y4mWriter`/`Y4mReader`, `QoiCodec`, adaptive SIMD `PngWriter`/`ApngWriter` (`> 25%` smaller), and Wu+Oklab temporal-delta `GifWriter` (`< 50%` size vs full-frame).
- Added production non-experimental `GgufVisionEncoder` (`Vision/GgufVisionEncoder.cs`) executing quantized and floating-point `mmproj-*.gguf` ViT towers (`gemma4v` and `clip.vision.*`), verified on real `mmproj-embeddinggemma-2-Q8_0.gguf` (`774 ms` at `144x144`, `SelfCos = 1.000000`, `SunsetVsOcean = 0.8718 > SunsetVsChecker = 0.3332`), integrated with NaViT `VisionPreprocessor` and `VisualTokenCompressor` (`DivPrune` + `ToMe`, also wired into `VideoPipeline`).
- Added `[LocalModelFact]` to eliminate silent false-green `if (!File.Exists(...)) return;` test passes across `DiffusionGgufTests`, `VideoProductionTests`, and `KittenHardeningTests`.

## v1.1.7 (2026-12-09)

- Aligned `Glacier.Inference` package dependency to `1.13.1`.

## v1.1.6 (2026-12-07)

- Aligned `Glacier.Inference` package dependency to `1.12.0`.

## v1.1.5 (2026-12-06)

- Aligned `Glacier.Inference` package dependency to `1.11.0`.

## v1.1.4 (2026-11-30)

- Added `PlatoKeyProjector` (`Image/PlatoKeyProjector.cs`) and `PlatoKeyProjectorTests`.
- Vectorized audio, vision, and VAE SIMD kernels and optimized `MelSpectrogram` and BiLSTM execution paths (`f5ec349`).
- Standardized repository documentation (`README.md`, `docs/manual/`, `docs/architecture.md`, `docs/benchmarks.md`) and aligned `Glacier.Inference` to `1.10.3`.

## v1.1.3

- Hardened image dimension and buffer bounds validation in `ImageDecoder`.
- Enforced `F32` decode dtype precision in `FluxVaeDecoder`.
- Aligned `Glacier.Inference` package dependency to `1.10.1`.

## v1.1.0

- Marked procedural test pipelines (`ImageGenerationPipeline`, `VisionPipeline`, `SpatioTemporalDiT`, `TemporalLatentVaeDecoder`) and HTTP client proxies (`WhisperEngine`, `VoicePipeline`) with `[Experimental("GLACIER_EXP001")]`.
- Separated `KokoroTtsEngine` procedural presets from neural `KittenTtsEngine` SafeTensors synthesis (`IsNeural = false`).
- Added fail-fast weight checks in `DiffusionGgufPipeline` and `VideoGenerationPipeline` to prevent silent fallback to uninitialized noise.
