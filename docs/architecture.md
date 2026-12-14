# Glacier.Media Architecture

`Glacier.Media` builds generative audio, image, video, and vision pipelines on top of `Glacier.Inference` (`GgufFile`, `SafetensorsFile`, `QuantKernels.SgemmNT`, and `NativeGpuDriver`) without pulling in Python, ONNX Runtime, or FFmpeg. All public surfaces compile under `.NET 10`, `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, and `TreatWarningsAsErrors=true`.

---

## Subsystem Map

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TB
    Core["Glacier.Inference (GGUF / SafeTensors / SgemmNT / CUDA + ROCm HIP)"]
    Runtime["Media Runtime: MediaGpuRuntime, WddmVramGuard, SpatialTileBlender, MediaStageOrchestrator, AsyncBlockStreamer"]
    Kernels["CPU SIMD: MediaKernels, SimdAudioMath, AudioScratchPool, StftProcessor"]

    Core --> Runtime
    Core --> Kernels

    Runtime --> Image["Image: FluxDiT, FluxLoraStack, FluxVaeEncoder/Decoder, FluxClip/T5, LlmPlatoConditioningProvider, PlatoKeyProjector"]
    Runtime --> Video["Video: WanDiT, Wan3DVaeEncoder/Decoder, RadialAttentionMask/BlockSparseAttention, FlowMatchingScheduler, FlowGuidance, DiTStepForecaster, VideoRoPE"]
    Kernels --> Audio["Audio: WhisperModel/StreamingSession, VocosVocoder, KittenTtsEngine (Nano + Kokoro-82M), SileroVadEngine, SpeechEndpointDetector, StreamingVoiceSession"]
    Kernels --> Codecs["Codecs & Vision: Mp4Muxer/Reader, Png/Apng/Gif/Avi/Y4m/Qoi, JpegDecoder, MjpegEncoder, GgufVisionEncoder, VisionPreprocessor (NaViT), VisualTokenCompressor, MediaRagInterop"]
```

---

## Core Architectural Decisions

### 1. Dual-Vendor GPU Execution & WDDM VRAM Safety (`Media/`)
`MediaGpuRuntime` abstracts NVIDIA CUDA (`sm_89`) and AMD ROCm/HIP (`gfx1150`) behind a single module/kernel interface, running WMMA and MMA quantized GEMM kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) on both vendors with verified cross-vendor numerical parity (`Batch RelL2 <= 1e-4`, `MMA_Q8 <= 1e-3`).

Consumer Windows laptops combine an 8 GB discrete GPU (subject to WDDM desktop reservations) with a larger unified-memory iGPU. `WddmVramGuard` tracks safe allocatable headroom, `SpatialTileBlender` splits high-resolution VAE decodes into overlapping raised-cosine tiles with exact partition-of-unity weights (`<= 1e-5`), and `AsyncBlockStreamer` overlaps HtoD prefetch of DiT block `b + 1` with execution of block `b` over a 2-slot ring buffer to keep peak DiT VRAM under `2.5 GB` (`maxDiff = 0.000` on both RTX 4060 CUDA and Radeon 890M HIP). On dual-GPU machines, `MediaStageOrchestrator` disaggregates DiT execution onto dGPU CUDA while placing VAE and encoder stages onto iGPU HIP UMA (verified `1.47x` concurrent throughput, `1,402 -> 951 ms`, with `0 MiB` VRAM drift across 10 iterations on both GPUs).

### 2. Flow-Matching Backbone, LoRA, Sparse Attention & LLM Conditioning (`Image/`, `Video/`)
Both `DiffusionGgufPipeline` (FLUX.1) and `VideoGenerationPipeline` (Wan 2.1) share the same numerical core:
- **Solvers (`FlowMatchingScheduler`)**: `Euler`, `Heun`, `Midpoint`, `DpmSolverPlusPlus2M`, and predictor-corrector `UniPc2M` (order `3.06`), plus dynamic resolution-dependent FLUX $\mu$-shift.
- **Guidance (`FlowGuidance`)**: Standard CFG, `CFG-Zero*` (projection-scaled velocity with zero-init early steps), `APG` (orthogonal projection, momentum, and norm clamping to prevent oversaturation), and FLUX.1-dev distilled guidance embedding.
- **Step Forecasting (`DiTStepForecaster`)**: Block-0 relative drift detection (`TeaCache` / `FBCache`) paired with Order-1/2 `TaylorSeer` finite-difference velocity forecasting. Both `FluxDiT.PredictVelocity` and `WanDiT.PredictVelocity` accept an optional `stepForecaster` to skip redundant DiT passes on CPU and GPU.
- **Decoupled Quantized-GGUF Multi-LoRA (`FluxLoraAdapter` & `FluxLoraStack`)**: Loads Kohya, Diffusers/PEFT, and BFL `.safetensors` LoRAs (`F32`/`F16`/`BF16`) and injects low-rank residuals $y = W_{\text{quant}} x + \sum_k (\alpha_k / r_k) s_k B_k (A_k x)$ directly after quantized projections with zero base-weight dequantization and dynamic strength updates. Verified across CPU (`SgemmNT`, `MaxRelErr = 2.31e-7`), RTX 4060 CUDA, and Radeon 890M HIP (`MaxRelErr = 5.492e-7`, live strength update `6.337e-7`, `0` VRAM leak).
- **Radial Sparse Video Attention (`RadialAttentionMask` & `RadialBlockSparseAttention`)**: Implements NeurIPS 2025 $O(N \log N)$ spatiotemporal attention with exponential temporal decay and frame-0 Attention Sink in compact CSR format, executed via AVX-512/AVX2 tiled online-softmax FlashAttention-2 with zero $O(N^2)$ attention matrix materialization (`94.61 -> 24.18 ms`, `3.91x` at `T=32, HW=64, N=2048` / `82.2%` sparsity, `DenseParityMaxDiff = 8.20e-8`).
- **Latent Encoders & Editing**: `FluxVaeEncoder` (`ae.safetensors` `encoder.*`, `PSNR > 26 dB`) enables SDEdit Img2Img, Soft-Mask Inpainting, and RF-Inversion without external tooling. `Wan3DVaeEncoder` (`wan_2.1_vae.safetensors` `encoder.*` + `conv1`, `41.56 dB` 1-frame and `38.71 dB` min 5-frame causal PSNR with `0.00` causal leak) enables real VAE-backed SDEdit I2V and First-Last-Frame (FLF2V) anchoring alongside automatic 36-channel Wan I2V detection.
- **LLM Conditioning (`IPromptConditioningProvider` + `PlatoKeyProjector`)**: `LlmPlatoConditioningProvider` extracts hidden states from a local `Glacier.Inference` LLM (such as `Qwen3.5-4B`) and projects them into the 4,096-dim DiT text space via `PlatoKeyProjector` v2 (centered LOOCV ridge calibration + `SgemmNT` projection), removing the need to keep a 4.8 GB T5-XXL encoder resident. `FluxT5Encoder` remains supported with PAD-token QKV skipping when exact T5 conditioning is required.

### 3. Pure-C# Neural Speech Stack: Local Whisper STT, Vocos, Unified TTS & Barge-In (`Audio/`)
- **Local Neural STT (`WhisperConfig`, `WhisperTokenizer`, `WhisperModel`, `WhisperStreamingSession`)**: Runs Whisper encoder-decoder models (`Tiny` through `LargeV3Turbo` 128-mel) directly in managed Native AOT C# from HuggingFace `.safetensors` (`F32`/`F16`/`BF16`) or `whisper.cpp` `.gguf` (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `F32` via direct mmap `QuantKernels.MatMulBatch` without expanding base weights to F32). Precomputed cross-attention KV projections and a clonable incremental self-attention KV cache match full uncached decoding to `MaxAbsDiff = 0.000` across all supported formats (`F32 vs F16 MaxLogitDiff = 1.732e-4`). `WhisperStreamingSession` combines `LocalAgreement-2` prefix consensus with `AlignAtt` cross-attention frame-horizon gating for rolling-window live transcription, and `WhisperEngine` wires both local `WhisperModel` decoding (`OpenLocal` / `ModelPath`) and remote OpenAI HTTP/NPU sidecar fallback.
- **Fourier Neural Vocoder (`VocosVocoder` & `VocosConfig`)**: Executes ICLR 2024 ConvNeXt1D blocks in frame-major `[T, C]` layout with AVX-512 depthwise 1D convolutions, `QuantKernels.SgemmNT` pointwise MLPs, `AudioScratchPool` buffers, and `StftProcessor` iSTFT synthesis (`42.1 ms` for `1.99 s` @ 24 kHz = `47.32x` real-time on Zen 5 CPU; `F32 vs F16 Cos = 1.000000`).
- **Unified StyleTTS 2 / Kokoro-82M / KittenTTS (`KittenTtsEngine`)**: Reads shape-driven StyleTTS 2 graphs from SafeTensors and runs both KittenTTS Nano (`KittenConfig.CreateNano()`) and Kokoro-82M (`KittenConfig.CreateKokoro82M()`), handling `F32`/`F16`/`BF16` weights, PyTorch WeightNorm fusion (`g * v / ||v||`), and PyTorch `i,f,c,o` BiLSTM gate reordering at load time. Because vocoder stages (`2M–16M` floats) exceed `ArrayPool<float>.Shared`'s `1,048,576`-float cap, `AudioScratchPool` routes buffers `<= 1M` floats to `ArrayPool<float>.Shared` and buffers `> 1M` floats (up to `32M`) to a thread-safe best-fit cache, cutting steady-state allocations by `97.0%` (`141.68 MiB -> 4.21 MiB`) and reaching `6.59x` real-time (`RTF = 0.152`) on real `kitten-nano.safetensors`. `TextChunker` splits long prompts below ALBERT's 512-token ceiling and stitches streamed chunks with complementary cosine-squared overlap-add crossfades (`1,036.5 ms` TTFA).
- **On-Device VAD & Full-Duplex Barge-In**: `SileroVadEngine` (v5/v6 SafeTensors, `0 B/chunk` allocation) or `SpectralVadEngine` feeds `SpeechEndpointDetector` (dual-threshold hysteresis + pre-roll ring). `StreamingVoiceSession` connects endpointing, `ISpeechRecognizer`, streaming LLM tokens, `ISpeechSynthesizer`, and `IAudioOutputSink` with `< 250 ms` barge-in cancellation.

### 4. Zero-Dependency Codecs, Production GGUF Vision & Honest Boundaries
- **Codecs (`MediaKernels`, `Image/`, `Video/`)**: Pure managed encoders/decoders for WAV (16-bit PCM, 32-bit float, streaming, interleaved), progressive and fragmented ISO-BMFF MP4 (`Mp4Muxer` / `Mp4Reader`, `43.87 dB` MJPEG/PhotoJpeg round-trip + H.264 `avc1`/`avcC` and HEVC `hvc1`/`hvcC` raw NAL passthrough), adaptive SIMD PNG/APNG, baseline JPEG decode, MJPEG AVI, Y4M (`Y4mWriter`/`Y4mReader`), QOI (`QoiCodec`), BMP, and Wu-quantized Oklab + temporal-delta GIF (`GifWriter`). `VideoGenerationResult` exposes `SaveMp4`, `SaveMjpegAvi`, `SaveY4m`, `SaveApng`, `SaveGif`, `SaveAvi`, and extension-dispatched `Save`.
- **Production GGUF Vision & RAG Interop (`Vision/`, `Media/MediaRagInterop.cs`)**: `GgufVisionEncoder` runs quantized and floating-point `mmproj-*.gguf` Vision Transformers (`gemma4v` and standard `clip.vision.*` CLIP/SigLIP towers) using `QuantKernels.MatMulBatch`, `SgemmNT`, and `RadialBlockSparseAttention.ForwardDense`, verified on real `mmproj-embeddinggemma-2-Q8_0.gguf` (`774 ms` at `144x144`, `SelfCos = 1.000000`). `VisionPreprocessor` supports NaViT dynamic grids (`ExtractDynamicPatches`), `VisualTokenCompressor` implements `DivPrune` and `ToMe` (integrated into both `GgufVisionEncoder` and `VideoPipeline`), and `MediaRagInterop` normalizes images, 16 kHz audio, and motion-sampled keyframes into spans consumed directly by `Glacier.Rag`.
- **Fail-Fast & Honest Flags**: Missing weights throw `FileNotFoundException` rather than silently generating noise. Production weight-backed classes (`WhisperModel`, `VocosVocoder`, `KittenTtsEngine`, `DiffusionGgufPipeline`, `VideoGenerationPipeline`, `GgufVisionEncoder`) carry no experimental attribute; diagnostic flags (`IsNeural`, `SupportsModelWeights`, `SupportsLocalDecoding`, `RequiresRemoteEndpoint`, `[Experimental("GLACIER_EXP001")]`) distinguish weightless procedural harnesses (`ImageGenerationPipeline`, `VisionPipeline`, `SpatioTemporalDiT`, `TemporalLatentVaeDecoder`) and dual-mode client wrappers (`WhisperEngine` reports `SupportsLocalDecoding == true` when opened with a local `WhisperModel` and `RequiresRemoteEndpoint == true` when used as an HTTP/NPU client proxy). Local-weight tests use `[LocalModelFact]` so absent weights report explicit xUnit skips instead of silent 1 ms passes.
