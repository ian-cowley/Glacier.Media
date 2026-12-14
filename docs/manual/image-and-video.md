# Glacier.Media — Image & Video Generation Manual

This manual covers FLUX.1 image generation, editing, and decoupled multi-LoRA (`Glacier.Media.Image`), Wan 2.1 video generation, I2V/FLF2V, and Radial Sparse Attention (`Glacier.Media.Video`), shared flow-matching solvers and forecasting, dual-GPU stage orchestration (`Glacier.Media`), and pure C# image/video codecs including ISO-BMFF MP4.

---

## 1. FLUX.1 Text-to-Image, Editing & Decoupled Multi-LoRA

`DiffusionGgufPipeline` loads quantized FLUX.1 GGUF weights (`FluxDiT`), CLIP-L (`FluxClipEncoder`), optional T5-XXL (`FluxT5Encoder` with PAD-token QKV skipping), or an `IPromptConditioningProvider` (`LlmPlatoConditioningProvider`), plus neural `FluxVaeDecoder` and `FluxVaeEncoder` (`ae.safetensors`).

```csharp
using Glacier.Media.Image;
using Glacier.Media.Image.Flux;
using Glacier.Media.Image.Gguf;

using var model = DiffusionGgufModel.Open("models/flux1-schnell-Q4_K_S.gguf");
using var loras = new FluxLoraStack()
    .AddFromFile("models/cinematic-lighting.safetensors", strength: 0.75f);

using var pipeline = new DiffusionGgufPipeline(
    model,
    vaeSafetensorsPath: "models/ae.safetensors",
    clipSafetensorsPath: "models/clip_l.safetensors",
    t5GgufPath: "models/t5xxl.gguf",
    loraStack: loras);

ImageGenerationResult img = pipeline.Generate(
    prompt: "Sunlit alpine lake reflection, high detail",
    width: 512,
    height: 512,
    numSteps: 4,
    cfgScale: 3.5f,
    seed: 42);

PngWriter.SavePng24("lake.png", img.RgbPixels, img.Width, img.Height);
```

### Decoupled Multi-LoRA (`FluxLoraAdapter` & `FluxLoraStack`)
`FluxLoraAdapter` (`Glacier.Media.Image.Flux`) reads Kohya (`lora_down`/`lora_up`/`alpha`), Diffusers/PEFT (`lora_A`/`lora_B`), and BFL/ComfyUI `.safetensors` checkpoints in `F32`, `F16`, or `BF16` precision and maps both fused QKV/MLP keys and split Q/K/V slices onto canonical FLUX GGUF targets. `FluxLoraStack` evaluates $y = W_{\text{quant}} x + \sum_k (\alpha_k / r_k) s_k B_k (A_k x)$ directly after quantized projections without dequantizing base GGUF weights, and `SetStrength(index, strength)` updates adapter weights live between generations (attach globally via `pipeline.LoraStack` or per call via `FluxGenerationOptions.LoraStack`). Verified numerical parity: `MaxRelErr = 2.31e-7` on CPU (`QuantKernels.SgemmNT`) and `5.492e-7` on both NVIDIA RTX 4060 CUDA and AMD Radeon 890M HIP (`6.337e-7` after live strength update, `0` VRAM leak on both GPUs).

### Image Editing Workflows (`FluxVaeEncoder`)
`FluxVaeEncoder` loads all `encoder.*` tensors from `ae.safetensors` (`F32`/`F16`/`BF16`) with pooled `SgemmNT` tiled CPU execution and standard FLUX latent scaling `z = (mu - 0.1159f) * 0.3611f` (verified `PSNR > 26 dB` on real `ae.safetensors` round-trips, `128x128` tiled parity `cos > 0.95`). `DiffusionGgufPipeline` exposes three editing workflows on top of it:
- **SDEdit Img2Img**: Encodes a source RGB image to latent space, injects controlled flow noise at `strength` (`0 < strength <= 1`), and denoises along the remaining trajectory.
- **Soft-Mask Inpainting**: Blends denoised latents with noise-matched reference latents outside a feathered mask on every solver step.
- **RF-Inversion**: Integrates forward from data latent $z_0$ toward noise with guidance steering and reverses back under an edit prompt.

### Replacing T5-XXL with a Local LLM (`LlmPlatoConditioningProvider`)
Instead of keeping a 4.8 GB T5-XXL checkpoint in RAM, `LlmPlatoConditioningProvider` implements `IPromptConditioningProvider` by reading hidden states from a local `Glacier.Inference.Engine.InferenceSession` (verified on `Qwen3.5-4B-Q4_K_M.gguf`) and projecting them into the 4,096-dim DiT text space via `PlatoKeyProjector` v2 (`SgemmNT` projection `42.6x–154.4x` faster, centered LOOCV auto-$\lambda$ calibration cutting test MSE `2.37x`, and Debiased Linear CKA diagnostics).

---

## 2. Wan 2.1 Video Generation, I2V, FLF2V & Radial Sparse Attention

`VideoGenerationPipeline` pairs `WanDiT`, `FluxT5Encoder` (or an `IPromptConditioningProvider`), `Wan3DVaeDecoder`, and `Wan3DVaeEncoder` (`wan_2.1_vae.safetensors`):

```csharp
using Glacier.Media.Video;

using var video = new VideoGenerationPipeline(
    modelPath: "models/Wan2.1-T2V-1.3B-Q4_K_M.gguf",
    t5Path: "models/t5xxl.gguf",
    vaePath: "models/wan_2.1_vae.safetensors");

VideoGenerationResult clip = video.Generate(
    prompt: "Drone glide over ocean cliffs at sunset",
    width: 832,
    height: 480,
    numFrames: 17,
    fps: 16,
    numSteps: 25,
    motion: CameraMotion.PanRight,
    seed: 42,
    guidanceScale: 5.0f);

clip.SaveMp4("cliffs.mp4", quality: 90);
clip.SaveMjpegAvi("cliffs.avi", quality: 90);
clip.SaveY4m("cliffs.y4m");
clip.SaveApng("cliffs.apng");
clip.SaveGif("cliffs.gif");
```

Key capabilities in `VideoGenerationPipeline` and `Wan`:
- **Real VAE-Backed I2V & FLF2V**: `Wan3DVaeEncoder` loads causal 3D `encoder.*` + `conv1` tensors from `wan_2.1_vae.safetensors` (verified `41.56 dB` 1-frame and `38.71 dB` min 5-frame causal PSNR with `CausalLeak = 0.00`; FLF2V `41.56 -> 38.53 dB`) to power Flow-Matching SDEdit Image-to-Video (`GenerateFromImage`), First-Last-Frame anchoring (FLF2V), and automatic 36-channel Wan I2V mask-concat checkpoint detection.
- **Radial Block-Sparse Video Attention (`RadialAttentionMask` & `RadialBlockSparseAttention`)**: Implements NeurIPS 2025 $O(N \log N)$ spatiotemporal attention with exponential temporal decay and frame-0 Attention Sink in compact CSR format. `RadialBlockSparseAttention.Forward` runs AVX-512/AVX2 tiled online-softmax FlashAttention-2 without materializing an $O(N^2)$ attention matrix (`94.61 -> 24.18 ms`, **3.91x** speedup at `T=32, HW=64, N=2048` / `82.2%` sparsity; `93.96%` sparsity at `T=128`; `DenseParityMaxDiff = 8.20e-8`).
- **Extended Horizon Extrapolation**: `VideoRoPE` implements `RIFLEx` intrinsic-frequency scaling so temporal attention stays coherent past training clip lengths.
- **Lazy Procedural Fallback & Kernels**: The 64 MB `SpatioTemporalDiT` fallback allocates lazily only if accessed (`568 B` constructor allocation). `Wan3DVaeDecoder.Kernels` aligns RMSNorm epsilon (`1e-12`) across CPU and GPU (`7.15e-7`–`9.54e-7` CUDA parity), cuts `Conv2D_1x1` `4.48x` (`5.32 -> 1.19 ms`), cuts `Conv3D_Causal` `1.61x` (`4.09 -> 2.54 ms`), and drops pooled GC allocations `99.51%`.

---

## 3. Shared Flow Solvers, Guidance & Step Forecasting

Both `DiffusionGgufPipeline` and `VideoGenerationPipeline` wire the same flow core:
- **`FlowMatchingScheduler`**: Choose `Euler`, `Heun`, `Midpoint`, `DpmSolverPlusPlus2M`, or `UniPc2M` (verified order `3.06`, `584x` tighter than Euler on non-linear ODEs) with dynamic FLUX resolution $\mu$-shift.
- **`FlowGuidance`**: Supports standard CFG, `CFG-Zero*` (projection-matched scaling with zero-init early steps), `APG` (orthogonal guidance projection + momentum + norm threshold clamping), and FLUX.1-dev distilled `guidance_in`.
- **`DiTStepForecaster`**: Passed via optional `stepForecaster` parameter on `FluxDiT.PredictVelocity` and `WanDiT.PredictVelocity`. Supports `TeaCache`, `FBCache`, and Order-1/2 `TaylorSeer` forecasting (verified **55.0% step skip** at `3.34e-6` error on 20-step trajectories, `75,700x` tighter than naive residual reuse).

---

## 4. Dual-Vendor GPU Runtime, Tiled VAE & Multi-GPU Orchestration

- **`MediaGpuRuntime`**: Runs quantized WMMA/MMA GEMMs (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) on both NVIDIA CUDA (`sm_89`) and AMD ROCm/HIP (`gfx1150`) with verified cross-vendor parity (`Batch RelL2 <= 1e-4`, `MMA_Q8 <= 1e-3`).
- **`WddmVramGuard` & `SpatialTileBlender`**: Prevents 8 GB Windows laptop VRAM exhaustion by tiling `FluxVaeDecoder` (`CosSim = 0.999889` on real `ae.safetensors`) and `Wan3DVaeDecoder` (`CosSim = 0.999351` on real `wan_2.1_vae.safetensors`) with raised-cosine partition-of-unity blending (`<= 1e-5` weight error, zero FP32 seams).
- **`MediaStageOrchestrator` & `AsyncBlockStreamer`**: Probes CUDA + HIP + CPU headroom to emit a `MediaPlacementPlan` (disaggregated DiT on dGPU CUDA + VAE/Encoders on iGPU HIP UMA — verified `1.47x` concurrent speedup `1,402 -> 951 ms` with `0 MiB` 10-iteration VRAM drift on both GPUs — or single-GPU eviction + 2-slot async DiT block streaming capping peak VRAM `< 2.5 GB` with `maxDiff = 0.000` on CUDA and HIP).

---

## 5. Pure C# Image & Video Codecs (Including ISO-BMFF MP4)

All encoders and decoders run in managed Native AOT C# with AVX-512/AVX2 `MediaKernels` and zero FFmpeg/libjpeg/libpng binaries:
- **ISO-BMFF MP4 (`Mp4Muxer` & `Mp4Reader`)**: Writes progressive fast-start (`ftyp` + `moov` + `mdat`) and MSE-friendly fragmented (`ftyp` + `moov/mvex` + `moof/mdat`) MP4 containers. Supports parallel pure-C# MJPEG (`Mp4VideoCodec.Mjpeg` / `PhotoJpeg`, verified `minPSNR = 43.87 dB` round-trip through `Mp4Reader.DecodeAllMjpegFrames` -> `JpegDecoder`) as well as raw H.264 Annex-B (`avc1`/`avcC`) and HEVC (`hvc1`/`hvcC`) NAL passthrough.
- **Images**: `PngWriter` (adaptive SIMD filter selection, `> 25%` smaller), `BmpWriter`, `QoiCodec`, `ImageDecoder` (PNG, BMP, QOI, baseline JPEG via `JpegDecoder`), and `MjpegEncoder`.
- **Video & Animation**: `ApngWriter` (adaptive SIMD), `GifWriter` (Wu color quantization in Oklab + temporal delta cropping, `< 50%` file size vs full-frame), `AviWriter` (uncompressed `SaveAvi` and Motion-JPEG `SaveMjpegAvi`), and `Y4mWriter` / `Y4mReader` (YUV420p stream round-trip `> 40 dB` PSNR). `VideoGenerationResult.Save(path)` dispatches automatically by extension (`.mp4`, `.m4v`, `.y4m`, `.gif`, `.avi`, `.apng`, `.png`).
- **Color Conversions (`MediaKernels`)**: Zero-allocation AVX-512/AVX2 BT.709 & BT.601 (Full and Studio range) YUV420p/NV12 conversions matching a float oracle within `<= 1 LSB`, `VPSADBW` motion energy, and Catmull-Rom blending.

---

## 6. Experimental Procedural Harness (`ImageGenerationPipeline`)

`ImageGenerationPipeline` (`[Experimental("GLACIER_EXP001")]`) provides a lightweight weightless `DiffusionTransformer` + `LatentVaeDecoder` harness for deterministic CI testing without large GGUF downloads. Both `width` and `height` must be multiples of `16`.
