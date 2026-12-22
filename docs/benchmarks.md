# Glacier.Media Benchmarks

Every number below was measured directly on local hardware in Release mode (`.NET 10`, `TreatWarningsAsErrors=true`, `TieredPGO=true`) with no synthetic extrapolation. Waves 1–3 numbers come from the verified Release test and hardware parity runs (`333` passed / `15` honest `[LocalModelFact]` missing-weight skips in `Glacier.Media.Tests`, `18/18` in `Glacier.Inference.Tests` `SgemmNtTests|Gemma4MultimodalSimdTests`, `7/7` in `Glacier.Serve.Tests` `OpenAiMediaEndpointsTests`, `91/91` in `Glacier.Rag.Tests`, and `204/204` in `Glacier.Agent.Tests` — `653/653` executed tests passing, `0` warnings).

## Test Hardware

### Workstation 1 — Windows 11 x64 + Dual GPU
- **CPU:** AMD Ryzen AI 9 HX 370 (12 physical cores / 24 logical threads, Zen 5, AVX-512F)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, 8 GB GDDR6, WDDM safe budget `6,464 MiB`)
- **Integrated GPU:** AMD Radeon 890M (`gfx1150`, `amdhip64_7.dll` ROCm/HIP UMA, safe budget `11,424 MiB`)
- **Memory & OS:** 31 GB RAM, Windows 11 (`10.0.26300`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Native AOT / Trim / SingleFile analyzers active with `0` warnings)

### Workstation 2 — Apple Silicon M6 (`AdvSimd.Arm64`)
- **SoC / CPU:** Apple M6 (12 cores: 2 Super + 4 Performance + 6 Efficiency)
- **Unified Memory & OS:** `32 GiB` UMA, `macOS 27.3.0` (`Arm64`)
- **Runtime:** `.NET 10.0.16` (Release `Arm64`, `AdvSimd=True`, `AdvSimd.Arm64=True`, `Crc32.Arm64=True`, `0` warnings)

---

## 1. Dual-Vendor GPU Runtime (`MediaGpuRuntime` & `SpatialTileBlender`)

Verified live on both NVIDIA RTX 4060 (CUDA) and AMD Radeon 890M (ROCm/HIP) with direct cross-vendor parity across all 5 GGUF formats (`Batch RelL2 <= 1e-4`, `MMA_Q8 <= 1e-3`):

| Workload | RTX 4060 CUDA (`sm_89`) | Radeon 890M HIP (`gfx1150`) | Notes |
| :--- | ---: | ---: | :--- |
| `Q4_K` Batch -> WMMA | `0.030 ms` -> **`0.015 ms` (2.00x)** | `0.086 ms` -> **`0.038 ms` (2.26x)** | FP32 dequant oracle `RelL2 <= 1e-4`, `CosSim >= 0.99999` |
| `Q5_K` Batch -> WMMA | `0.022 ms` -> **`0.016 ms` (1.38x)** | `0.166 ms` -> **`0.045 ms` (3.69x)** | Verified across both vendors |
| `Q6_K` Batch -> WMMA | Verified (`RelL2 <= 1e-4`) | `0.113 ms` -> **`0.051 ms` (2.22x)** | Cross-vendor parity verified |
| `Q8_0` Batch -> `MMA_Q8` | `0.026 ms` -> **`0.019 ms` (1.37x)** | `0.118 ms` -> **`0.033 ms` (3.58x)** | Cross-vendor `RelL2 <= 1e-3` |
| Real `ae.safetensors` Tiled Decode (`256->512`, `192 px`) | **`CosSim = 0.999889`** | **`CosSim = 0.999889`** | Fixes `256->512` WDDM VRAM overflow |
| Real `wan_2.1_vae.safetensors` Tiled Decode | **`frame0 CosSim = 0.999351`** | **`frame0 CosSim = 0.999351`** | Synthetic 3D parity `minCos = 0.999993` |

`SpatialTileBlender` satisfies 1D/2D raised-cosine partition-of-unity within `<= 1e-5` with zero FP32 seam discontinuity across tile boundaries.

---

## 2. Neural Audio (`KittenTtsEngine`, `SileroVadEngine`, DSP)

| Workload | Scope / Model | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `KittenTtsEngine.Synthesize` | Real `kitten-nano.safetensors` (`12.35 s` @ 24 kHz) | **`1,872.9 ms` (`RTF 0.152`)** | **6.59x real-time** on Zen 5 CPU (`SgemmNT` + SIMD Snake; Wave 1 baseline `2,212 ms`) |
| `KittenTtsEngine` Steady-State Allocations | `12.35 s` synthesis (`AudioScratchPool` best-fit) | **`4.21 MiB`** (`4,312.0 KB`) | **-97.0%** LOH reduction vs `141.68 MiB` unpooled baseline |
| `KittenTtsEngine.SynthesizeStreamAsync` | 2-chunk clause stream (`MaxChunkPhonemes = 64`) | **`1,036.5 ms` TTFA** | Equal-power cosine-squared OLA crossfade |
| `SileroVadEngine.ProcessChunk` | 512-sample chunk @ 16 kHz (v5 SafeTensors) | **`0 B` / chunk** | Deterministic, stateful, zero hot-path allocations |
| `StreamingVoiceSession` Barge-In | 2-chunk VAD onset during active LLM + TTS | **`< 250 ms` cancel** | Deterministic LLM cancellation + immediate sink `Stop()` |
| `MelSpectrogram.Process` | 30 s @ 16 kHz (`80 x 3,000` Whisper frames) | **`1.115 ms`** | Sparse Slaney filterbank + Bluestein `N=400` / SIMD FFT |

### Micro-Kernels (`KittenTensorOps` & `QuantKernels.SgemmNT`)

| Kernel | Shape / Workload | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `QuantKernels.SgemmNT` (`Glacier.Inference`) | `256 x 512 x 512` (AVX-512 8x16 FMA) | **`0.866 ms` (`155.1 GFLOPS`)** | `<= 1e-4` parity across 11 odd/blocked shapes |
| `KittenTensorOps.Dot` | `Dim = 512` / `Dim = 1024` | **`17.5 ns` / `40.1 ns`** | Inline `Vector512` FMA |
| `KittenTensorOps.Linear` | `512 -> 512` | **`10.38 us`** | 4-row tiled AVX-512 FMA |
| `KittenTensorOps.BatchLinear` | `seq=64, 512 -> 512` | **`0.205 ms`** | Backed by `QuantKernels.SgemmNT` |
| `KittenTensorOps.LayerNorm` | `64 x 512` | **`5.55 us`** | Vectorized variance + fused affine |
| `KittenTensorOps.AdaINWithAffine` | `128 x 512` | **`18.79 us`** | Single fused norm + style affine pass |
| `KittenTensorOps.LeakyRelu` | `65,536` floats | **`2.35 us`** | Branchless `Vector512.ConditionalSelect` |
| `KittenTensorOps.Softmax` | `1,024` floats | **`2.36 us`** | Vectorized scaling |

---

## 3. Flow Solvers, Forecasting & `PlatoKeyProjector` v2

| Component | Test Scope | Measured Result | Baseline / Comparison |
| :--- | :--- | ---: | :--- |
| `FlowMatchingScheduler` (`Euler`) | Non-linear ODE convergence | Order `0.96`, err `7.53e-2` | Baseline first-order solver |
| `FlowMatchingScheduler` (`Heun` / `Midpoint`) | Non-linear ODE convergence | Order `1.97`, err `7.48e-4` | 2nd-order RK |
| `FlowMatchingScheduler` (`DpmSolverPlusPlus2M`) | Non-linear ODE convergence | Order `1.99`, err `3.28e-3` | 2nd-order multistep |
| `FlowMatchingScheduler` (`UniPc2M`) | Non-linear ODE convergence | **Order `3.06`, err `1.29e-4`** | **584x tighter** than Euler |
| `DiTStepForecaster` (TaylorSeer Order-2) | 20-step flow trajectory | **55.0% step skip (`11/20`)** | `MaxTaylorErr = 3.34e-6` (**75,700x** below `2.53e-1` naive reuse) |
| `PlatoKeyProjector` v2 (`SgemmNT`) | Batched ridge projection | **42.6x–154.4x faster** | `MaxDiff = 1.34e-5` vs reference |
| `PlatoKeyProjector.FitRidgeAutoLambda` | Centered LOOCV regularization | **2.37x lower test MSE** | `0.3615 -> 0.1528` (`< 1e-4` vs brute-force N-fold LOOCV) |
| `PlatoKeyProjector` Debiased Linear CKA | Rotation/scale invariance vs noise | **`1.000000` vs `0.0363`** | Exact invariance, near-zero null baseline |

---

## 4. `MediaKernels`, Pure C# Codecs & Vision

| Pipeline | Workload | Measured Result | Verification Notes |
| :--- | :--- | ---: | :--- |
| `MediaKernels.ConvertFrameBottomUp` | `1920 x 1080` RGB -> BGR | **`237.4 us` (`4,212 FPS`)** | `0 B` heap allocation |
| `MediaKernels` YUV420p / NV12 | BT.709 & BT.601 (Full & Studio) | **`<= 1 LSB` vs float oracle** | `> 40 dB` smooth PSNR, `0 B` alloc |
| `PngWriter` / `ApngWriter` | Adaptive SIMD filter selection | **`> 25%` smaller** | Bit-exact `ImageDecoder` round-trip |
| `MjpegEncoder` -> `JpegDecoder` | Baseline JPEG round-trip | **`> 34 dB` PSNR** | Real `assets/banner.jpg` & `overview.jpg` decoded cleanly |
| `Y4mWriter` <-> `Y4mReader` | YUV420p stream round-trip | **`> 40 dB` PSNR** | Lossless header/frame transport |
| `GifWriter` (Wu + Oklab + Delta) | Animated sequence w/ static background | **`< 50%` file size** | Transparent delta cropping vs full-frame GIF |
| `VisionPreprocessor.ExtractPatches` | `1024^2 -> 392^2` (`784` patches) | **`1.055 ms`** | Parallel resample + NaViT dynamic grid |
| `VisualTokenCompressor` (`DivPrune` / `ToMe`) | Clustered visual tokens | **100% cluster recall** | `ToMe` preserves token mass & centroid invariants |

---

## 5. Wave 2 Real-Weight & Cross-Suite Verified Benchmarks

| Workload | Scope | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `FluxVaeEncoder` -> `FluxVaeDecoder` | Real `ae.safetensors` encode-decode round-trip (`8s` test) | **`PSNR > 26 dB`** | `128x128` tiled parity `cos > 0.95`; synthetic `F32/F16/BF16` `maxAbsErr < 1e-4`, `cos > 0.9999` |
| `Wan3DVaeEncoder` -> `Wan3DVaeDecoder` (1-frame) | Real `wan_2.1_vae.safetensors` `64x64` CUDA decode | **`41.56 dB` PSNR** | `Enc = 229 ms`, `Dec(CUDA) = 231 ms` |
| `Wan3DVaeEncoder` -> `Wan3DVaeDecoder` (5-frame causal) | Real `wan_2.1_vae.safetensors` `64x64` causal round-trip | **`Min 38.71 dB` PSNR** | Per-frame `[41.56, 38.71, 40.25, 40.57, 39.54] dB`, `Enc 644 ms`, `Dec 300 ms`, **`CausalLeak = 0.00E+000`**; FLF2V `41.56 -> 38.53 dB` |
| `Wan3DVaeDecoder.Kernels.Conv2D_1x1` | `384 -> 1152 @ 1024` (zero-transpose 8x32 AVX-512) | **`1.19 ms` (`4.48x`)** | Down from `5.32 ms` direct (`RelL2 = 0.00E+000`; `SgemmNT RelL2 = 3.23e-7`) |
| `Wan3DVaeDecoder.Kernels.Conv3D_Causal` | `192 -> 192 @ 16x16` (`SgemmNT` + pooled scratch) | **`2.54 ms` (`1.61x`)** | Down from `4.09 ms` (`RelL2 = 1.09e-6`); pooled GC **`-99.51%`** (`9,437,184 B -> 45,848 B`); live CUDA `WanRMSNorm` diff `7.15e-7`–`9.54e-7` |
| `FluxT5Encoder` PAD-token QKV skip | `seqLen=256` valid-token gating (`45 ms` test) | **`< 1e-5` parity** | Measured short-prompt speedup over full `seqLen` |
| `LlmPlatoConditioningProvider` | Live `Qwen3.5-4B-Q4_K_M.gguf` -> `PlatoKeyProjector` | **`7s` E2E test** | Live `IHiddenStateSource` extraction & projection to `[seqLen, 4096]` + `768`-dim pooled embeddings |
| `MediaStageOrchestrator` Dual-GPU Concurrent | Live RTX 4060 CUDA (`ae`) + Radeon 890M HIP (`wan_2.1_vae`) | **`951 ms` (`1.47x`)** | Down from `1,402 ms` sequential; bit-exact parity; **10-iter VRAM delta `0 MiB` CUDA / `0 MiB` HIP** (`ActiveRentedBytes = 0`) |
| `AsyncBlockStreamer` 2-Slot Ping-Pong | `12 Q4_K` blocks (`MemcpyHtoDAsync` overlap) | **`144 KiB` peak VRAM** | **`maxDiff = 0.000E+000`** on RTX 4060 CUDA (`97 ms`) and Radeon 890M HIP (`380 ms`) |
| `VideoGenerationPipeline` & `VideoPipeline` | Lazy ctor + temporal `DivPrune` (`1024->256`) / `ToMe` | **`568 B` ctor alloc** | Eliminates `64 MB` eager DiT alloc; `10/10` cluster recall & exact `1024.0` token mass |
| `Glacier.Rag` Live Multimodal GraphRAG | `embeddinggemma-2-Q8_0.gguf` + `mmproj` (`256d`) | **`ImageTop1 = 1.0000`** | `AudioTop1 = 1.0000`, `Text->ImageTop1 = 0.7395` (`91/91` tests PASS) |
| `Glacier.Agent` Multimodal Tools & `LlmPart.InlineData` | AOT `AdkJsonContext` + loopback `LocalMediaToolSuite` | **`204/204` PASS** | Covers `generate_image`, `speak_text`, `transcribe_audio`, `embed_media` |

---

## 6. Wave 3 Real-Weight, Serving & Cross-Suite Verified Benchmarks

| Workload | Scope | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `Glacier.Serve` `POST /v1/audio/speech` | Live `kitten-nano.safetensors` (`7.88 s` 24 kHz audio) | **`856 ms` (`9.19x` RT)** | `RTF = 0.109`; valid `378,044 B` WAV & `378,000 B` raw PCM |
| `Glacier.Serve` `POST /v1/embeddings` + Media Capabilities | Live `embeddinggemma-2-Q8_0.gguf` + `mmproj` (`768d`/`256d`) | **`173 ms` (768d text)** | Mixed Text+PNG+WAV (`Cos(text_red, red_png) = 0.7395 > 0.6766`); `DualGpuDisaggregated` (`RTX 4060 CUDA` + `Radeon 890M HIP`); `LocalMediaToolSuite -> Serve` `7/7` PASS |
| `WhisperModel` (SafeTensors & GGUF) | `F32` / `F16` / `Q8_0` / `Q4_K` KV-cache parity | **`MaxAbsDiff = 0.000E+000`** | `F32 vs F16 MaxLogitDiff = 1.732e-4`; `SupportsLocalDecoding = true`; `LocalAgreement-2` + `AlignAtt` verified |
| `VocosVocoder` (ConvNeXt1D + iSTFT) | `1.99 s` 24 kHz audio on Zen 5 CPU (`SgemmNT` + `StftProcessor`) | **`42.1 ms` (`47.32x` RT)** | `RTF = 0.0211`; `F32 vs F16 Cos = 1.000000` |
| `FluxLoraStack` (Decoupled Quantized-GGUF Multi-LoRA) | CPU (`SgemmNT`) + RTX 4060 CUDA + Radeon 890M HIP | **`MaxRelErr = 2.31e-7` CPU** | **`5.492e-7`** CUDA & HIP (`6.337e-7` live strength update, `0` VRAM leak on both GPUs) |
| `Gemma4AudioTower` / `Gemma4VisionTower` SIMD | Real `mmproj-embeddinggemma-2-Q8_0.gguf` (`Glacier.Inference`) | **`7.77x` Subsample / `4.02x` Mel** | Subsample `39.83 -> 5.13 ms` (`Cos = 1.00000000`), LogMel `3.55 -> 0.88 ms`, Bicubic `6.83 -> 3.84 ms` (`1.78x`, `MaxByteDiff = 1`), Vision HF Golden **`Cos = 0.999942`** |
| `RadialBlockSparseAttention` (NeurIPS 2025) | `T=32, HW=64, N=2048` (`82.2%` sparsity; `93.96%` @ `T=128`) | **`24.18 ms` (`3.91x`)** | Down from `94.61 ms` dense (`DenseParityMaxDiff = 8.20e-8`) |
| `Mp4Muxer` -> `Mp4Reader` -> `JpegDecoder` | `128x96x6` progressive & fragmented ISO-BMFF | **`minPSNR = 43.87 dB`** | Progressive `13,388 B`, Fragmented (`3 moof`) `13,700 B`, PhotoJpeg `12,793 B`; H.264 `avc1`/`avcC` & HEVC `hvc1`/`hvcC` passthrough |
| `GgufVisionEncoder` (Production ViT) | Real local `mmproj-embeddinggemma-2-Q8_0.gguf` (`144x144`) | **`774 ms` (`81 -> 9x512`)** | `SelfCos = 1.000000`, `SunsetVsOcean = 0.8718 > SunsetVsChecker = 0.3332`, `DivPrune` & `ToMe` integrated |

---

## 7. Apple Silicon M6 ARM64 NEON Pixel & PNG Filter Kernels (`v1.3.0`)

Measured in `Release` on Apple M6 (`macOS 27.3.0`, `.NET 10.0.16` `Arm64`, `AdvSimd.Arm64`, `Glacier.Inference 1.16.0`):

| Benchmark | Shape | Warmup/Iters | Median (ms) | Mean (ms) | p95 (ms) | Primary Throughput | Secondary | vs Base | Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `convert_rgb_to_bgr_row` | `1920x1080` | `5/40` | `0.0790` | `0.0872` | `0.0825` | **26,248.1 MP/s** | `78.74 GB/s` | `0.96x` | `VectorTableLookup` RGB/BGR shuffle |
| `rgb_to_yuv420p` | `1920x1080` | `5/30` | `0.8317` | `0.8268` | `0.8448` | **2,493.36 MP/s** | `7.480 GB/s` | **2.86x** | Vectorized NEON BT.601 luma/chroma |
| `png_select_apply_best_filter` | `1920x1080 RGBA` | `5/25` | `2.6122` | `2.6204` | `2.6436` | **3.175 GB/s** | `2.612 ms` | **6.89x** | Vectorized NEON filter scoring + encode |
| `png_unfilter_paeth` | `1920x1080 RGBA` | `5/30` | `7.7722` | `7.7942` | `8.1644` | **1.067 GB/s** | `7.772 ms` | **2.13x** | `ZeroExtendWideningLower` + libpng Paeth identity |
