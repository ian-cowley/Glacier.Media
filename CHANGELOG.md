# Changelog

All notable changes to `Glacier.Media` are documented here.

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
