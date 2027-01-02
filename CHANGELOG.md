# Changelog

All notable changes to `Glacier.Media` are documented here.

## v1.18.1 (2027-01-02)

- **Fix FP32 `sin(pi)` `NaN` in `CinemaSoundscapeSynthesizer` & Bus-Sum Sanitization (`CinemaAudioMixer`):**
  - Clamped `MathF.Sin(...)` base `>= 0` before fractional `MathF.Pow(..., 1.4f)` in `GenerateDarkCelloScore` (and `WetDogShake`), eliminating the note-boundary `NaN` that poisoned the 1-pole low-pass filter on long cues (e.g. `80.90 s`, `climaxSec = 53.77`).
  - Added per-sample `float.IsFinite` guard on `CinemaAudioMixer.Mix` master bus summation and added regression test `GenerateDarkCelloScore_LongDurationBoundary_ZeroNonFiniteAndAudibleTail` in `CinemaAudioMixerTests`.

## v1.18.0 (2027-01-02)

- **Standalone Wan 2.2 I2V A14B MoE Pipeline (`Wan22I2vPipeline`, `WanInfiniteTalkDiT`, `.Gpu`, `.Metal`, `Wan22I2vTests`):**
  - Added dual-expert High-Noise -> Low-Noise MoE `Wan22I2vPipeline` (`BoundaryRatio = 0.900f`, `Shift = 5.0f`, `SamplingSteps = 4`, optional FLF2V `lastFrameRgb24`, strict per-expert disposal + `GC.Collect()`), `SaveLatentsPath` / `LoadLatentsPath` pre-VAE latent caching, and an explicit CUDA `65535` `gridDim.y` token-count guard (`ArgumentOutOfRangeException`).
  - Added `OpenWanI2v` / `ForwardI2v`, `HasClipVision` / `HasAudioCrossAttn` guards across CPU, CUDA/HIP, and Apple Metal 4 (`SlotVRAM = 233.8 MB` standalone vs `332.7 MB` InfiniteTalk), plus `.lora_A` / `.lora_B` `.alpha/rank` scaling and full LightX2V diff support (`blocks.*.diff_m`, `head.diff_m`, `head.head.diff`, `patch_embedding.diff`).
- **Aligned CinemaScope Spatial Tile Slicing (`SpatialTileBlender`, `Wan3DVaeDecoder.Gpu`, `MediaGpuRuntimeUpgradeTests`):**
  - Added optional `alignMultiple = 1` to `SpatialTileBlender.ComputeTileSlices` and passed `alignMultiple: 4` in `Wan3DVaeDecoder.Gpu.DecodeVideoGpuTiled`, eliminating the odd-width tile deadlock on `1280x544` (`68x160` latent: `59x38 -> 60x40`, dropping 81f decode from `>12m` stall to `74.95 s` on Beast RTX 3060).
- **Pure `.NET 10` Cinema Audio Suite (`CinemaAudioMixer`, `CinemaSoundscapeSynthesizer`, `CinemaAudioMixerTests`):**
  - Added zero-dependency 48 kHz 4-bus stereo mixer (`Dialogue`, `Foley`, `Ambience`, `Score`) with J/L-cut timing, voice polish EQ/compressor, 4-line Hadamard FDN concrete room reverb, dialogue-triggered sidechain ducking, BS.1770 `-14 LUFS` loudness normalization, and `-1.0 dBTP` lookahead brickwall peak limiting.
  - Added procedural coastal storm surf, rain-on-glass, Corridor C ballast/Rack 19 `+200 Hz` fan drift, mechanical Bay 4 foley (`EspressoDrip`, `RelayClack`, `HydraulicHiss`, `ServoMicroMove`, `WetDogShake`, `SubBassImpact`), and dark bowed-cello `B1 / B2–D3–F#3` score synthesis.

## v1.17.2 (2027-01-02)

- **Apple Silicon Metal Backend for Wan 2.1 (`WanMetalKernels`, `WanInfiniteTalkDiT.Metal`, `WanAudioDiT.Metal`, `Wan3DVaeDecoder.Metal`, `Wan3DVaeEncoder.Metal`):**
  - Added runtime-compiled MSL 3.1/4 suite (`<= 32 KiB` TG memory, zero Apple dylibs on Windows/Linux) with `simdgroup_matrix` FlashAttention-2, warp `PV-skip`, `SpargeAttn`, batched cross-attn, online-softmax `RefAttnMap` + `LRoPE`, fused `RMSNorm+RoPE3D`, `Wan3DVae` NHWC Conv3D tap, and asymmetric stride-2 Conv2D.
  - Added memory-guarded, watchdog-safe Apple Metal execution across `InfiniteTalk` (UMA residency with `>= 2 GiB` margin, 1 block/command buffer), `EchoMimicV3` single/multi-speaker (1 block/command buffer), `Wan3DVaeDecoder` (tiled `64->32` fallback, exact 3x `Conv2d1x1` `time_conv`, per-stage batch commits), and `Wan3DVaeEncoder` (per-stage batch commits).
- **LTX-2 Metal Safety & Attention Upgrades (`Ltx2DiT.Metal`, `Ltx2MetalKernels`):** Guarded `TryCreateBufferNoCopy` with `ctx.CanAllocate`, logged memory telemetry, capped HD (`vTokens >= 2048`) command buffers to 1 block (`<= 4` otherwise), and added simdgroup-uniform warp `PV-skip` to `run_flash_attn_exact_f16tc`.
- Verified live on Apple M6 Metal 4 (`WanMetalParityTests 5/5` all `cos=1.000000`, `Wan3DVaeDecoder maxByteDiff=1`, `Ltx2ConnectorsAndAudioGpuTests 3/3`, `0` warnings) and Windows (`46/46` passed).
- Aligned `Glacier.Inference` package dependency (`1.19.9` -> `1.19.10`).

## v1.17.1 (2027-01-02)

- **`1.39x–1.45x` End-to-End `InfiniteTalk 14B` Speedup (`8.76 s`, `219f`, `832x480`):** RTX 4060 (`6-step, shift=7.0`) `35m 40s -> 25m 36s` (`vaeEnc 57.7 -> 32.4 s`, `dit 1,887.0 -> 1,363.5 s`, `vaeDec 159.3 -> 115.8 s`, `pcieWait=0 ms`); Beast RTX 3060 (`8-step, shift=5.0`) `51m 05s -> 35m 21s` (`vaeEnc 177.0 -> 31.9 s`, `dit 2,632.7 -> 1,943.0 s`, `vaeDec 218.3 -> 119.8 s`, `pcieWait=0 ms`).
- **DiT Kernels, `Q8_0` Audio & Hybrid VRAM Residency (`MediaGpuRuntime`, `WanInfiniteTalkDiT`, `WanInfiniteTalkDiT.Gpu`):** Wired `sm_80+` `128x128x32` `cp.async` INT8 TC GEMMs, load-time `Q8_0` `AudioQ`/`AudioProj` (`SlotVRAM 379.6 -> 332.7 MB/blk`), `SpargeAttn+SageAttn2++` self-attention (opt-out via `GLACIER_SELF_ATTN=fp16|sage2`), pre-packed contiguous static block slabs, hybrid VRAM residency (`1,536 MiB` WDDM reserve), and opt-in `GLACIER_FUSE_LORA=q4k` (default off).
- **`Wan3DVae` & Pipeline Hoisting:** `tile=64` + `(32, 8, 1)` `32x33` transpose + `wan_spatial_attention_fast` + hoisted `yCond` and `WanInfiniteTalkDiT.Open`.
- **Cross-Stack Propagation & `MagCache`:** Propagated `wan_rmsnorm_rope3d_f16` and batched `attention_cross_flash_f16_batch` to `EchoMimicV3` (`WanAudioDiT.Gpu`), and added `DiTForecastMode.MagCache` (`MinStepsForMagCache=16` guard) with unit tests in `FlowAndPlatoUpgradeTests`.
- Aligned `Glacier.Inference` package dependency (`1.19.8` -> `1.19.9`).

## v1.17.0 (2027-01-02)

- **Pure `.NET 10` `InfiniteTalk 14B` Engine (`WanInfiniteTalkDiT`, `WanInfiniteTalkDiT.Gpu`, `InfiniteTalkPipeline`, `InfiniteTalkTests`):** Composes `Wan2.1-I2V-14B-480P` GGUF + `Wan2_1-InfiniteTalk-Multi_fp16.safetensors` L-RoPE + optional `LightX2V` rank-64 `BF16` LoRA (live `SetLoraScale` without base-weight reload), double-buffered async PCIe block streaming (`0 ms` PCIe wait on RTX 4060 & RTX 3060), ultra-lean `~4.4 GB` VRAM (`3` FP32 buffers + `4096`-token tiled FFN), row-split `AudioKv`, exact `alignedSamples` audio slicing, and verified full-duration `8.76 s` (`219f`, `832x480`) two-actor wide-shot lip-sync (`35m 40s` 6-step `shift=7.0` on RTX 4060; `51m 5s` 8-step `shift=5.0` on RTX 3060).
- **Pure `.NET 10` `EchoMimicV3` & `MuseTalk` Lip-Sync Pipelines:** Added `EchoMimicV3Pipeline`, `WanAudioDiT`/`WanAudioDiT.Gpu`, `WanClipVisionEncoder`, `Wav2Vec2`, `FlowUniPCMultistepScheduler` (`EchoMimicV3Tests`), and `Video/MuseTalk/` (`MuseTalkLipSyncTests`).
- **GPU `Wan3DVae` & `MediaGpuRuntime` Upgrades:** Added `Wan3DVaeEncoder.Gpu`, NHWC/NCHW `Wan3DVaeDecoder.Gpu` upgrades, `MediaGpuRuntime` `128x128` MMA tile `gridY` fix, `CastF32ToF16` arg/vec4 fixes, async DMA & pinned host helpers, plus `Ltx2DiT`, `Ltx2GenerationPipeline`, `WhisperModel`, and `FluxT5Encoder` refinements.
- Aligned `Glacier.Inference` package dependency (`1.19.7` -> `1.19.8`).

## v1.16.0 (2027-01-01)

- **LTX-2 Audio-to-Video (A2V) Lip-Sync & `GenerateScriptedVideo` (`PR #70`):** Added `Ltx2RealAudioVaeEncoder` (Native AOT stereo log-Mel + Slaney 64-bin filterbank + causal 2D pixel-norm ResNet `AutoencoderKLLTX2Audio` across CPU/CUDA/HIP/Metal 4), wired `t_audio=0.0` conditioning (`denoise_mask_audio=0`) across Stage 1 & Stage 2 + FBCache guard, and added `Ltx2ShotSegment` + `GenerateScriptedVideo`/`GenerateScriptedVideoAsync` (verified live on Beast RTX 3060 `1536x896` Stage-2 A/B shootout).

## v1.15.0 (2027-01-01)

- **Cinema Stage-2 High-Res Refinement & True 2-Pass CFG (`PR #68`):** Added canonical Lightricks `DistilledStage2Sigmas [0.909375, 0.725, 0.421875, 0.0]`, `EnableStage2Refinement` / `Stage2Strength` / `Stage2Seed` with full-res `t=0.0` I2V anchoring, automatic resident-block eviction/re-pinning (`Res=24/48` at `1024x640x121f`, `Res=18/48` at `1536x896x73f`), true 2-pass CFG (`PredictGuidedVelocity` + `NegativePrompt` + `CfgRescale`), and P0/P1/P2 fixes (`PackBlockFromStore` true `Q4_K`, `_metalRopeUploaded` reset, 2-slot caption cache).

## v1.14.2 (2027-01-01)

- **Per-Token `t=0.0` Conditioning & `>2.7 s` Vocoder Chunking (`PR #66`):** Added contiguous-slice prefix/suffix `t=0.0` AdaLN + residual-gate + final-norm in `PredictVelocity(..., condPrefixFrames, condSuffixFrames)` with double-buffered Metal 4 clean modulations, plus `MaxBatchChunk=32768` tiling in `Ltx2AudioVaeVocoder` (`batchSize <= 65535` guard in `MediaGpuRuntime`).

## v1.14.1 (2027-01-01)

- **Latent-Anchored Repaint Long-Clip & Interleaved Stereo `SaveWav` (`PR #64`):** Chained pre-upscaled tail latents across chunks 2..N (`LastImgEnc=0.0 ms`), replaced per-step clamping with exact flow-matching Repaint trajectory clamping, and switched `VideoGenerationResult.SaveWav` to `WavWriter.WriteInterleavedPcm16`.

## v1.14.0 (2027-01-01)

- **2027 Track B2 LTX-2 Production Hardening (`PR #62`):** Added zero-wired-leak `ImgEncMs` weight caching in `Ltx2VideoVaeEncoder` (Apple M6 `512x320` warm `11.80 s -> 0.311 s`, `38.0x`, `0` swaps), Native AOT runtime `.safetensors` LoRA hot-swap (`Ltx2LoraLoader` across CPU/CUDA/HIP/Metal 4), multi-chunk `GenerateLongVideo`/`GenerateLongVideoAsync` with raised-cosine stereo crossfade, and 2 P0 Metal/GPU buffer fixes.

## v1.13.0 (2026-12-31)

- **Moonshot 2A+2B 3-Platform LTX-2 Breakthrough (`PR #60`):** Beast RTX 3060 `512x320` `39.04 -> 25.96 s` (`5.45x` vs `v1.10.0`) and Native HD `1024x640` `42.92 -> 28.58 s`; Apple M6 Metal 4 cold T2V `99.99 -> 35.76 s` (`2.80x`) and warm I2V `87.39 -> 41.04 s` (`2.13x`); AMD Radeon 890M HIP FA2 `5.50x` & FFN `2.67–3.37x`. Unlocked `41/48` DiT block residency on 12 GB WDDM, fused `Q8_1` activations, 100% GPU-resident 2x spatial upscaler, and Metal 4 MPP `matmul2d` FA2/Conv3D; aligned `Glacier.Inference 1.19.7`.

## v1.12.0 (2026-12-30)

- **Native HD `1024x640` LTX-2 & Apple M6 Real-Weight 19B (`PR #58`):** Added `Ltx2SpatialLatentUpscaler` (73 BF16 tensors, `conv3d_k3_implicit_f16_mma`, `PixelShuffle(2)`), overlapping temporal Video VAE tiling (`58.37 dB` PSNR), Dual-Stream FBCache (opt-in), opt-in SageAttention2++, and Apple M6 Metal 4 real-weight 19B T2V (`99.99 s` cold) + I2V (`87.39 s` warm) with fast-math `tanh [-10, 10]` clamp fix.

## v1.11.0 (2026-12-30)

- **`3.64x` LTX-2 E2E Speedup (`PR #56`):** Beast RTX 3060 `512x320x49f` T2V `141.6 -> 38.91 s`, I2V `141.7 -> 41.01 s` via VRAM-budgeted hybrid DiT block residency + CUDA Graphs, 3-platform GPU `Ltx2TextConnectors` and `Ltx2RealAudioVaeVocoder`, Tensor Core/WMMA Implicit-GEMM Conv3D NHWC VAE (`17–18.4x`), and Metal 4 zero-copy NoCopy UMA + FA2; aligned `Glacier.Inference 1.19.6`.

## v1.10.0 (2026-12-30)

- **3-Platform LTX-2 Acceleration (`PR #54`):** Triple-overlap `AsyncBlockStreamer` DMA, race-free packed pinned modulation upload, pre-quantized `Q8_1` reuse, fused `rmsnorm_rope_split_headband_f32`, 2-slot CUDA Graphs, 100% GPU-resident Video VAE & Gemma 3 text encoder, and Metal 4 async batching + `64x64x32` FP16 `simdgroup_matrix` GEMM; aligned `Glacier.Inference 1.19.5`.

## v1.9.0 (2026-12-30)

- **Native LTX-2 I2V / FLF2V & 3-Vendor GPU Parity (`PR #52`):** Added `Ltx2RealVideoVaeEncoder`, 100% GPU-resident Video VAE, and CUDA/ROCm HIP/Metal 4 UMA (`Ltx2MetalKernels`, `Ltx2DiT.Metal`, `MediaDevicePreference.Metal`); aligned `Glacier.Inference 1.19.4`.

## v1.8.0 (2026-12-30)

- **Sub-60s LTX-2 Acceleration (`PR #50`):** Wired tiled shared-memory FlashAttention into `Ltx2DiT.Gpu`, quantized `AutoencoderKLLTX2Video` Conv3D weights to `Q8_0` INT8 Tensor Cores, and added `Q4_K` `AsyncBlockStreamer` + `.gemma3q4k` mmap cache support to `Ltx2Gemma3TextEncoder`; aligned `Glacier.Inference 1.19.3`.

## v1.7.0 (2026-12-30)

- **Zero-Python Real-Weight End-to-End LTX-2 (`PR #48`):** Added `Q4_K` super-block quantization (`gemm_q4_k_mma_q8`), persistent `mma_q8` scratch, head-banded split RoPE, `Ltx2Gemma3TextEncoder`, `Ltx2TextConnectors`, `Ltx2RealVideoVaeDecoder`, and `Ltx2RealAudioVaeVocoder`; aligned `Glacier.Inference 1.19.2`.

## v1.6.0 (2026-12-30)

- **Exact Lightricks LTX-2 Math & `.ltx2q4`/`.ltx2q8` Slab Cache (`PR #46`):** Added `Ltx2AdaLnSingle`, 2-layer GELU caption projections, `[5, dim]` cross-modal tables, distilled LoRA fusion, in-VRAM `rope_split_in_vram`, and zero-copy `Ltx2SlabCacheFile`; aligned `Glacier.Inference 1.19.1`.

## v1.5.0 (2026-12-30)

- **Native `.NET 10` LTX-2 Dual-Stream Engine (`PR #42`, `PR #44`):** Added `Ltx2DiT`, `Ltx2GenerationPipeline` (`LoadFromDirectory`), `ShardedSafetensorsStore`, `Ltx2WeightQuantizer`, `Ltx2RoPE`, `Ltx2Scheduler`, `Ltx2LatentUpsampler`, `Ltx2VideoVaeDecoder`, `Ltx2AudioVaeVocoder`, and `Ltx2PromptEmbedCache`.

## v1.4.0 (2026-12-24)

- **Pure-C# `Qwen3-TTS-12Hz-1.7B` Speech Synthesis & Voice Cloning (`PR #37`):** Added `Qwen3TtsEngine`, `Qwen3TalkerModel`, `Qwen3CodePredictor`, `Qwen3SpeakerEncoder`, `Qwen3GpuSpeechDecoder`, and `Qwen3MetalSpeechDecoder` with CUDA/HIP Graph capture and FP16 GPU/Metal 4 decoding (up to `3.84x` RT on RTX 3060, `3.31x` RT on RTX 4060, `2.17x` RT on Apple M6 Metal 4, `1.18x` RT on Radeon 890M HIP); aligned `Glacier.Inference 1.16.2`. *(Also followed on `2026-12-28` by `PR #39`, wiring pure-CUDA `SVDQuant` `W4A4` + Rank-32 runner into `FluxDiT`.)*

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
