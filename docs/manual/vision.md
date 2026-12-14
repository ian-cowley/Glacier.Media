# Glacier.Media — Vision, GGUF Encoders, Token Compression & RAG Bridge Manual

This guide covers pure C# image decoding (`ImageDecoder`, `JpegDecoder`, `QoiCodec`), production GGUF Vision Transformers (`GgufVisionEncoder`), fixed and NaViT dynamic patch preprocessing (`VisionPreprocessor`), visual token compression (`VisualTokenCompressor`), temporal video sampling (`VideoPipeline`, `VideoFrameSampler`), and zero-copy multimodal retrieval interop (`MediaRagInterop`).

---

## 1. Pure C# Image Decoding (`ImageDecoder`, `JpegDecoder`, `QoiCodec`)

`Glacier.Media.Image.ImageDecoder` decodes PNG, BMP, QOI (`QoiCodec`), and baseline JPEG (`JpegDecoder`) byte streams directly in managed Native AOT code with strict dimension and buffer bounds enforcement, outputting contiguous RGB24/RGBA32 pixel buffers without `libjpeg` or `libpng`.

---

## 2. Production GGUF Vision Transformer (`GgufVisionEncoder`)

`Glacier.Media.Vision.GgufVisionEncoder` is a non-experimental Native AOT Vision Transformer executing quantized and floating-point `mmproj-*.gguf` checkpoints (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`) directly in C#. It supports both EmbeddingGemma 2 (`gemma4v`, factorized 2D position tables, axial 2D RoPE, 3x3 spatial pooling) and standard `clip.vision.*` CLIP/SigLIP towers. Quantized projections run through `QuantKernels.MatMulBatch`, FP32 projections through `QuantKernels.SgemmNT`, and attention through AVX-512/AVX2 tiled online-softmax FlashAttention (`RadialBlockSparseAttention.ForwardDense`).

```csharp
using Glacier.Media.Vision;

using var encoder = GgufVisionEncoder.Open("models/mmproj-embeddinggemma-2-Q8_0.gguf");
GgufVisionResult result = encoder.EncodeImage(
    rgbBytes,
    width: 640,
    height: 480,
    channels: 3,
    new GgufVisionEncodeOptions
    {
        MaxSoftTokens = 280,
        CompressionMode = VisionTokenCompressionMode.DivPrune,
        KeepRatio = 0.5f
    });

float[] pooledEmbedding = result.MeanPoolAndL2Normalize();
```

- Verified on real local `mmproj-embeddinggemma-2-Q8_0.gguf` (`144 x 144`): encodes `81` patches to `9 x 512` tokens in **`774 ms`** on CPU with `SelfCos = 1.000000`, `SunsetVsOcean = 0.8718 > SunsetVsChecker = 0.3332`, `DivPrune` (`9 -> 4`), and mass-preserving `ToMe` (`ToMeMass = 9.0`).
- `MeanPoolAndL2Normalize()` weights tokens by `TokenMasses` automatically when `VisionTokenCompressionMode.ToMe` is enabled.

---

## 3. Patch Extraction & NaViT Dynamic Resolution (`VisionPreprocessor`)

`VisionPreprocessor` prepares RGB/RGBA frames for ViT and multimodal LLM encoders (`1.055 ms` for `1024^2 -> 392^2` / `784` patches on Zen 5 CPU):
- **Fixed-Grid Extraction (`ExtractPatches`)**: Parallel bilinear or bicubic resize to target dimensions (default `448 x 448`), patch extraction, and optional SigLIP/CLIP normalization.
- **NaViT Dynamic-Resolution Grid (`ComputeDynamicGrid` & `ExtractDynamicPatches`)**: Computes an aspect-preserving patch grid (`DynamicVisionGrid`) rounded to `patchSize * spatialMergeFactor` within pixel bounds `[minPixels, maxPixels]`, keeping wide or tall images legible without aspect distortion.

---

## 4. Visual & Temporal Token Compression (`VisualTokenCompressor`)

High-resolution images and multi-frame videos quickly saturate LLM context windows. `Glacier.Media.Vision.VisualTokenCompressor` implements two training-free token reduction strategies:
- **`DivPrune` (`CompressDivPrune`)**: Greedily selects maximally diverse visual tokens by cosine distance while preserving spatial token ordering (verified `100%` cluster recall on synthetic multi-cluster benchmarks).
- **`ToMe` (`MergeTokensBipartite`)**: Bipartite soft matching that merges redundant adjacent tokens while tracking token mass and preserving weighted centroid invariants (`ToMeResult`).

Both `GgufVisionEncoder` (via `GgufVisionEncodeOptions.CompressionMode`) and `VideoPipeline` wire `VisualTokenCompressor` directly so redundant spatial or temporal tokens collapse before projection.

---

## 5. Video Frame Sampling (`VideoPipeline` & `VideoFrameSampler`)

`Glacier.Media.Video.VideoPipeline` and `VideoFrameSampler` extract clip metadata (`VideoMetadata`), uniform frame grids, and motion-aware keyframes (`MediaKernels` `VPSADBW` motion scoring) from supported container streams (`Mp4Reader`, `Y4mReader`, raw frame sequences) without FFmpeg binaries.

---

## 6. Multimodal GraphRAG Bridge (`MediaRagInterop`)

`Glacier.Media.MediaRagInterop` provides zero-copy normalization helpers connecting `Glacier.Media` codecs and samplers to `Glacier.Rag` (`IMultimodalEmbeddingModel` / `EmbeddingGemma2RagAdapter` / `GraphRagEngine.IndexMediaAsset`, verified `ImageTop1 = 1.0000`, `AudioTop1 = 1.0000`, `Text->ImageTop1 = 0.7395`):
- Decodes PNG/BMP/JPEG/QOI assets into canonical RGB24 spans.
- Resamples audio clips via `AudioResampler` to 16 kHz mono float spans.
- Extracts motion-aware keyframes via `VideoFrameSampler` and pools token sequences via `PlatoKeyProjector.PoolTokens`.

---

## 7. Experimental Vision Harness (`VisionPipeline`)

`Glacier.Media.Vision.VisionPipeline` (`[Experimental("GLACIER_EXP001")]`) pairs `VisionPreprocessor`, `VisionTransformer`, and `MultimodalProjector` (2D spatial merging with `factor = 2`) as a weightless structural test surface (use `GgufVisionEncoder` above for real GGUF vision weights):

```csharp
#pragma warning disable GLACIER_EXP001
using Glacier.Media.Vision;

using var vision = new VisionPipeline(numLayers: 4, visionDim: 768, llmDim: 3584, patchSize: 14);
var (tokenCount, embeddings, meta) = vision.ProcessImage(rgbBytes, width: 640, height: 480, channels: 3);
Console.WriteLine($"Extracted {tokenCount} merged tokens ({meta.Width}x{meta.Height})");
#pragma warning restore GLACIER_EXP001
```

`VisionPipeline.Query(...)` throws `NotSupportedException` because this procedural harness does not load multimodal LLM weights.
