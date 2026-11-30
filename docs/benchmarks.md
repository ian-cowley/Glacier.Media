# Glacier.Media Benchmarks

Measured directly on local hardware in Release mode with no synthetic extrapolation. Audio tensor kernels were timed on a 50,000-iteration or workload-matched warmup loop before sampling.

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M (12 physical cores / 24 logical threads, Zen 5, AVX-512)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6)
- **Memory & OS:** 31 GB RAM, Microsoft Windows 11 (`10.0.26300`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, `TieredPGO=true`)

## 1. KittenTTS Tensor Kernels (`KittenTensorOps`)

| Kernel | Shape / Workload | Latency | Notes |
| :--- | :--- | ---: | :--- |
| `Dot` | `Dim = 512` / `Dim = 1024` | **17.5 ns** / **40.1 ns** | Inline `Vector512` FMA |
| `Linear` | `512 -> 512` | **10.38 us** | 4-row tiled AVX-512 FMA |
| `BatchLinear` | `seq=64, 512 -> 512` | **0.205 ms** | Parallel across sequence tokens |
| `Conv1D` | `128 -> 128`, `len=512, k=3` | **2.488 ms** | Parallel output channels + AVX-512 FMA |
| `ConvTranspose1D` | `128 -> 64`, `len=256, k=16, s=8` | **1.389 ms** | Vectorized interior kernel accumulation |
| `LayerNorm` | `64 x 512` | **5.55 us** | Vectorized variance & fused affine pass |
| `AdaIN` | `128 x 512` | **18.79 us** | Single fused norm + style affine pass |
| `LeakyRelu` | `65,536` floats | **2.35 us** | Branchless `Vector512.ConditionalSelect` |
| `Softmax` | `1,024` floats | **2.36 us** | Scalar `Exp` + `Vector512` scale |

## 2. Audio, Video Container & Vision Preprocessing

| Pipeline | Workload | Measured Result | Throughput |
| :--- | :--- | ---: | ---: |
| `MelSpectrogram.Process` | 30 s @ 16 kHz (`80 x 2,998` frames) | **1.115 ms** | **~26,900x real-time** (sparse Mel bins + SIMD FFT) |
| `MediaKernels.ConvertFrameBottomUp` | `1920 x 1080` RGB to bottom-up BGR | **237.4 us** | **4,212 FPS** (`0 B` allocated) |
| `VisionPreprocessor.ExtractPatches` | `1024 x 1024` -> `392 x 392` (`784` patches, `14x14`) | **1.055 ms** | Parallel row resample + `Buffer.MemoryCopy` |
