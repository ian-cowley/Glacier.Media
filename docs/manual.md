# Glacier.Media User Manual

`Glacier.Media` splits its multimodal APIs into three subsystem guides:

- [Audio Guide](manual/audio.md) — `KittenTtsEngine` (KittenTTS Nano & Kokoro-82M), `VocosVocoder`, local `WhisperModel` / `WhisperStreamingSession` / `WhisperEngine`, `SileroVadEngine`, `StreamingVoiceSession`, `ProceduralFormantTtsEngine`, `MelSpectrogram`, and `WavWriter`
- [Image & Video Guide](manual/image-and-video.md) — FLUX.1 (`DiffusionGgufPipeline`, `FluxVaeEncoder`, `FluxLoraStack`, `LlmPlatoConditioningProvider`), Wan 2.1 (`VideoGenerationPipeline`, `Wan3DVaeEncoder`, `RadialAttentionMask`, `RadialBlockSparseAttention`), `MediaGpuRuntime`, `Mp4Muxer`/`Mp4Reader`, `ImageDecoder`, `PngWriter`, `ApngWriter`, `GifWriter`, `AviWriter`, and `Y4mWriter`
- [Vision & Frame Sampling Guide](manual/vision.md) — production `GgufVisionEncoder` (`mmproj-*.gguf`), `VisionPreprocessor` (NaViT), `VisualTokenCompressor` (`DivPrune`/`ToMe`), `VideoPipeline`, `VideoFrameSampler`, `MediaRagInterop`, and weightless `VisionPipeline`

---

## Shared Math & Experimental Diagnostics

- **`Glacier.Media.Media.MediaKernels`:** Shared AVX-512/AVX2 helpers (RGB/BGR, BT.709/BT.601 Full & Studio YUV420p/NV12, `VPSADBW` motion energy, Catmull-Rom blend, activations, normalization, and RoPE) reused across vision, audio, image, and video pipelines.
- **Experimental Flag (`GLACIER_EXP001`):** Procedural test harnesses (`ImageGenerationPipeline`, `VisionPipeline`, `SpatioTemporalDiT`, `TemporalLatentVaeDecoder`) and dual-mode wrappers (`VoicePipeline`, `WhisperEngine`) carry `[Experimental("GLACIER_EXP001")]`. Production neural pipelines (`WhisperModel`, `VocosVocoder`, `KittenTtsEngine`, `DiffusionGgufPipeline`, `VideoGenerationPipeline`, `GgufVisionEncoder`) require explicit SafeTensors/GGUF weight files and fail fast with `FileNotFoundException` rather than silently producing noise.
