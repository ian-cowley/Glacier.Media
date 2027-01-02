namespace Glacier.Media.Video.Wan;

using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Glacier.Inference.Quant;
using Glacier.Media.Video.Ltx2;

/// <summary>
/// Pure .NET 10 Native AOT OpenCLIP ViT-H/14 image encoder (<c>clip_vision_h.safetensors</c>)
/// for Wan 2.1 I2V, EchoMimicV3, MultiTalk, and InfiniteTalk.
/// Executes the first 31 of 32 transformer blocks (<c>use_31_block = true</c>) without post-norm,
/// emitting <c>[257, 1280]</c> conditioning embeddings matching <c>wan_image_encoder.py</c>.
/// </summary>
public sealed unsafe class WanClipVisionEncoder : IDisposable
{
    public const int ImageSize = 224;
    public const int PatchSize = 14;
    public const int NumPatches = 256; // (224 / 14)^2
    public const int SeqLen = 257;     // CLS + 256 patches
    public const int Dim = 1280;
    public const int NumHeads = 16;
    public const int HeadDim = 80;
    public const int MlpDim = 5120;
    public const int ActiveBlocks = 31; // use_31_block = true in Wan 2.1
    private const float LayerNormEps = 1e-5f;

    private static readonly float[] ClipMean = [0.48145466f, 0.4578275f, 0.40821073f];
    private static readonly float[] ClipStd = [0.26862954f, 0.26130258f, 0.27577711f];

    private sealed class BlockWeights
    {
        public float[] Norm1W = null!, Norm1B = null!;
        public float[] QkvW = null!, QkvB = null!; // [3*1280, 1280]
        public float[] ProjW = null!, ProjB = null!;
        public float[] Norm2W = null!, Norm2B = null!;
        public float[] Fc1W = null!, Fc1B = null!;
        public float[] Fc2W = null!, Fc2B = null!;
    }

    private readonly float[] _patchW; // [1280, 3*14*14]
    private readonly float[]? _patchB;
    private readonly float[] _clsEmb; // [1280]
    private readonly float[] _posEmb; // [257, 1280]
    private readonly float[] _preNormW, _preNormB;
    private readonly BlockWeights[] _blocks;
    private bool _disposed;

    private WanClipVisionEncoder(
        float[] patchW, float[]? patchB,
        float[] clsEmb, float[] posEmb,
        float[] preNormW, float[] preNormB,
        BlockWeights[] blocks)
    {
        _patchW = patchW;
        _patchB = patchB;
        _clsEmb = clsEmb;
        _posEmb = posEmb;
        _preNormW = preNormW;
        _preNormB = preNormB;
        _blocks = blocks;
    }

    /// <summary>
    /// Opens <c>clip_vision_h.safetensors</c>, automatically supporting HF <c>vision_model.*</c>,
    /// OpenCLIP <c>visual.*</c>, and Wan <c>model.visual.*</c> tensor key conventions.
    /// </summary>
    public static WanClipVisionEncoder Open(string safetensorsPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        using var store = ShardedSafetensorsStore.Open(safetensorsPath);
        return FromStore(store);
    }

    internal static WanClipVisionEncoder FromStore(ShardedSafetensorsStore store)
    {
        bool isHf = store.Contains("vision_model.embeddings.patch_embedding.weight");
        if (isHf)
        {
            float[] patchW = store.ReadAsFloat32Array("vision_model.embeddings.patch_embedding.weight");
            float[]? patchB = store.Contains("vision_model.embeddings.patch_embedding.bias")
                ? store.ReadAsFloat32Array("vision_model.embeddings.patch_embedding.bias") : null;
            float[] clsEmb = store.ReadAsFloat32Array("vision_model.embeddings.class_embedding");
            float[] posEmb = store.ReadAsFloat32Array("vision_model.embeddings.position_embedding.weight");
            float[] preW = store.ReadAsFloat32Array("vision_model.pre_layrnorm.weight");
            float[] preB = store.ReadAsFloat32Array("vision_model.pre_layrnorm.bias");

            var blocks = new BlockWeights[ActiveBlocks];
            for (int i = 0; i < ActiveBlocks; i++)
            {
                string p = $"vision_model.encoder.layers.{i}.";
                float[] qW = store.ReadAsFloat32Array(p + "self_attn.q_proj.weight");
                float[] kW = store.ReadAsFloat32Array(p + "self_attn.k_proj.weight");
                float[] vW = store.ReadAsFloat32Array(p + "self_attn.v_proj.weight");
                float[] qB = store.ReadAsFloat32Array(p + "self_attn.q_proj.bias");
                float[] kB = store.ReadAsFloat32Array(p + "self_attn.k_proj.bias");
                float[] vB = store.ReadAsFloat32Array(p + "self_attn.v_proj.bias");

                var qkvW = new float[qW.Length + kW.Length + vW.Length];
                Array.Copy(qW, 0, qkvW, 0, qW.Length);
                Array.Copy(kW, 0, qkvW, qW.Length, kW.Length);
                Array.Copy(vW, 0, qkvW, qW.Length + kW.Length, vW.Length);

                var qkvB = new float[qB.Length + kB.Length + vB.Length];
                Array.Copy(qB, 0, qkvB, 0, qB.Length);
                Array.Copy(kB, 0, qkvB, qB.Length, kB.Length);
                Array.Copy(vB, 0, qkvB, qB.Length + kB.Length, vB.Length);

                blocks[i] = new BlockWeights
                {
                    Norm1W = store.ReadAsFloat32Array(p + "layer_norm1.weight"),
                    Norm1B = store.ReadAsFloat32Array(p + "layer_norm1.bias"),
                    QkvW = qkvW, QkvB = qkvB,
                    ProjW = store.ReadAsFloat32Array(p + "self_attn.out_proj.weight"),
                    ProjB = store.ReadAsFloat32Array(p + "self_attn.out_proj.bias"),
                    Norm2W = store.ReadAsFloat32Array(p + "layer_norm2.weight"),
                    Norm2B = store.ReadAsFloat32Array(p + "layer_norm2.bias"),
                    Fc1W = store.ReadAsFloat32Array(p + "mlp.fc1.weight"),
                    Fc1B = store.ReadAsFloat32Array(p + "mlp.fc1.bias"),
                    Fc2W = store.ReadAsFloat32Array(p + "mlp.fc2.weight"),
                    Fc2B = store.ReadAsFloat32Array(p + "mlp.fc2.bias"),
                };
            }
            return new WanClipVisionEncoder(patchW, patchB, clsEmb, posEmb, preW, preB, blocks);
        }

        string root = store.Contains("visual.patch_embedding.weight") ? "visual." :
            store.Contains("model.visual.patch_embedding.weight") ? "model.visual." :
            throw new InvalidDataException($"Unrecognized CLIP Vision safetensors layout. Sample keys: {string.Join(", ", store.TensorNames.Take(8))}");

        {
            float[] patchW = store.ReadAsFloat32Array(root + "patch_embedding.weight");
            float[]? patchB = store.Contains(root + "patch_embedding.bias")
                ? store.ReadAsFloat32Array(root + "patch_embedding.bias") : null;
            float[] clsEmb = store.ReadAsFloat32Array(root + "cls_embedding");
            float[] posEmb = store.ReadAsFloat32Array(root + "pos_embedding");
            float[] preW = store.ReadAsFloat32Array(root + "pre_norm.weight");
            float[] preB = store.ReadAsFloat32Array(root + "pre_norm.bias");

            var blocks = new BlockWeights[ActiveBlocks];
            for (int i = 0; i < ActiveBlocks; i++)
            {
                string p = $"{root}transformer.{i}.";
                blocks[i] = new BlockWeights
                {
                    Norm1W = store.ReadAsFloat32Array(p + "norm1.weight"),
                    Norm1B = store.ReadAsFloat32Array(p + "norm1.bias"),
                    QkvW = store.ReadAsFloat32Array(p + "attn.to_qkv.weight"),
                    QkvB = store.ReadAsFloat32Array(p + "attn.to_qkv.bias"),
                    ProjW = store.ReadAsFloat32Array(p + "attn.proj.weight"),
                    ProjB = store.ReadAsFloat32Array(p + "attn.proj.bias"),
                    Norm2W = store.ReadAsFloat32Array(p + "norm2.weight"),
                    Norm2B = store.ReadAsFloat32Array(p + "norm2.bias"),
                    Fc1W = store.ReadAsFloat32Array(p + "mlp.0.weight"),
                    Fc1B = store.ReadAsFloat32Array(p + "mlp.0.bias"),
                    Fc2W = store.ReadAsFloat32Array(p + "mlp.2.weight"),
                    Fc2B = store.ReadAsFloat32Array(p + "mlp.2.bias"),
                };
            }
            return new WanClipVisionEncoder(patchW, patchB, clsEmb, posEmb, preW, preB, blocks);
        }
    }

    internal static WanClipVisionEncoder CreateSynthetic(int seed = 13, int blockCount = ActiveBlocks)
    {
        var rng = new Random(seed);
        float[] Rand(int n, float s = 0.02f)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s;
            return a;
        }
        float[] Ones(int n) { var a = new float[n]; Array.Fill(a, 1f); return a; }

        var blocks = new BlockWeights[blockCount];
        for (int i = 0; i < blockCount; i++)
        {
            blocks[i] = new BlockWeights
            {
                Norm1W = Ones(Dim), Norm1B = new float[Dim],
                QkvW = Rand(3 * Dim * Dim), QkvB = new float[3 * Dim],
                ProjW = Rand(Dim * Dim), ProjB = new float[Dim],
                Norm2W = Ones(Dim), Norm2B = new float[Dim],
                Fc1W = Rand(MlpDim * Dim), Fc1B = new float[MlpDim],
                Fc2W = Rand(Dim * MlpDim), Fc2B = new float[Dim],
            };
        }

        return new WanClipVisionEncoder(
            Rand(Dim * 3 * PatchSize * PatchSize), null,
            Rand(Dim), Rand(SeqLen * Dim),
            Ones(Dim), new float[Dim], blocks);
    }

    /// <summary>
    /// Encodes an RGB24 image into <c>[257, 1280]</c> OpenCLIP ViT-H/14 embeddings (block 31 output).
    /// </summary>
    public float[] EncodeImage(ReadOnlySpan<byte> rgbPixels, int width, int height)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (rgbPixels.Length < checked(width * height * 3))
            throw new ArgumentException("RGB pixel buffer too small.", nameof(rgbPixels));

        // 1. Bicubic resize to 224x224 + normalize to OpenAI CLIP mean/std (CHW)
        float[] img = ResizeBicubicAndNormalize(rgbPixels, width, height, ImageSize, ImageSize);

        // 2. Patchify [256, 3*14*14] and project to [256, 1280]
        const int patchDim = 3 * PatchSize * PatchSize;
        var patches = new float[NumPatches * patchDim];
        for (int py = 0; py < 16; py++)
        {
            for (int px = 0; px < 16; px++)
            {
                int row = (py * 16 + px) * patchDim;
                int idx = 0;
                for (int c = 0; c < 3; c++)
                {
                    int cBase = c * ImageSize * ImageSize;
                    for (int ky = 0; ky < PatchSize; ky++)
                    {
                        int yOff = cBase + (py * PatchSize + ky) * ImageSize + px * PatchSize;
                        for (int kx = 0; kx < PatchSize; kx++)
                            patches[row + idx++] = img[yOff + kx];
                    }
                }
            }
        }

        var patchProj = new float[NumPatches * Dim];
        fixed (float* pP = patches) fixed (float* pW = _patchW) fixed (float* pO = patchProj)
            QuantKernels.SgemmNT(pP, pW, pO, NumPatches, Dim, patchDim);
        if (_patchB != null)
        {
            for (int t = 0; t < NumPatches; t++)
                for (int d = 0; d < Dim; d++)
                    patchProj[t * Dim + d] += _patchB[d];
        }

        // 3. Prepend CLS token + add positional embedding + pre_norm
        var x = new float[SeqLen * Dim];
        Array.Copy(_clsEmb, 0, x, 0, Dim);
        Array.Copy(patchProj, 0, x, Dim, NumPatches * Dim);
        for (int i = 0; i < x.Length; i++) x[i] += _posEmb[i];
        ApplyLayerNorm(x, x, _preNormW, _preNormB);

        // 4. Execute 31 transformer blocks (no post_norm)
        var normBuf = new float[SeqLen * Dim];
        var qkv = new float[SeqLen * 3 * Dim];
        var attnOut = new float[SeqLen * Dim];
        var projOut = new float[SeqLen * Dim];
        var mlpMid = new float[SeqLen * MlpDim];

        for (int i = 0; i < _blocks.Length; i++)
        {
            var blk = _blocks[i];
            ApplyLayerNorm(x, normBuf, blk.Norm1W, blk.Norm1B);
            LinearBatch(normBuf, qkv, blk.QkvW, blk.QkvB, SeqLen, 3 * Dim, Dim);
            SelfAttention(qkv, attnOut);
            LinearBatch(attnOut, projOut, blk.ProjW, blk.ProjB, SeqLen, Dim, Dim);
            for (int k = 0; k < x.Length; k++) x[k] += projOut[k];

            ApplyLayerNorm(x, normBuf, blk.Norm2W, blk.Norm2B);
            LinearBatch(normBuf, mlpMid, blk.Fc1W, blk.Fc1B, SeqLen, MlpDim, Dim);
            ApplyExactGelu(mlpMid);
            LinearBatch(mlpMid, projOut, blk.Fc2W, blk.Fc2B, SeqLen, Dim, MlpDim);
            for (int k = 0; k < x.Length; k++) x[k] += projOut[k];
        }

        return x;
    }

    private static float[] ResizeBicubicAndNormalize(ReadOnlySpan<byte> rgbSpan, int srcW, int srcH, int dstW, int dstH)
    {
        byte[] rgb = rgbSpan.ToArray();
        var outChw = new float[3 * dstH * dstW];
        float scaleX = (float)srcW / dstW;
        float scaleY = (float)srcH / dstH;

        Parallel.For(0, dstH, dy =>
        {
            float sy = (dy + 0.5f) * scaleY - 0.5f;
            int iy = (int)MathF.Floor(sy);
            float fy = sy - iy;
            for (int dx = 0; dx < dstW; dx++)
            {
                float sx = (dx + 0.5f) * scaleX - 0.5f;
                int ix = (int)MathF.Floor(sx);
                float fx = sx - ix;
                for (int c = 0; c < 3; c++)
                {
                    float acc = 0f;
                    for (int m = -1; m <= 2; m++)
                    {
                        float wy = CubicWeight(m - fy);
                        int cy = Math.Clamp(iy + m, 0, srcH - 1);
                        for (int n = -1; n <= 2; n++)
                        {
                            float wx = CubicWeight(n - fx);
                            int cx = Math.Clamp(ix + n, 0, srcW - 1);
                            float p = rgb[(cy * srcW + cx) * 3 + c] / 255.0f;
                            acc += p * wy * wx;
                        }
                    }
                    acc = Math.Clamp(acc, 0f, 1f);
                    outChw[c * dstH * dstW + dy * dstW + dx] = (acc - ClipMean[c]) / ClipStd[c];
                }
            }
        });
        return outChw;
    }

    private static float CubicWeight(float x)
    {
        const float a = -0.5f;
        float ax = MathF.Abs(x);
        if (ax <= 1f) return (a + 2f) * ax * ax * ax - (a + 3f) * ax * ax + 1f;
        if (ax < 2f) return a * ax * ax * ax - 5f * a * ax * ax + 8f * a * ax - 4f * a;
        return 0f;
    }

    private static void ApplyLayerNorm(float[] src, float[] dst, float[] w, float[] b)
    {
        Parallel.For(0, SeqLen, t =>
        {
            int off = t * Dim;
            double sum = 0.0, sumSq = 0.0;
            for (int i = 0; i < Dim; i++) { float v = src[off + i]; sum += v; sumSq += (double)v * v; }
            double mean = sum / Dim;
            double var = Math.Max(0.0, sumSq / Dim - mean * mean);
            float invStd = 1.0f / MathF.Sqrt((float)var + LayerNormEps);
            for (int i = 0; i < Dim; i++)
                dst[off + i] = (src[off + i] - (float)mean) * invStd * w[i] + b[i];
        });
    }

    private static void LinearBatch(float[] x, float[] y, float[] w, float[] b, int m, int n, int k)
    {
        fixed (float* px = x) fixed (float* pw = w) fixed (float* py = y)
            QuantKernels.SgemmNT(px, pw, py, m, n, k);
        for (int t = 0; t < m; t++)
        {
            int off = t * n;
            for (int o = 0; o < n; o++) y[off + o] += b[o];
        }
    }

    private static void SelfAttention(float[] qkv, float[] outBuf)
    {
        float scale = 1.0f / MathF.Sqrt(HeadDim);
        Parallel.For(0, NumHeads, h =>
        {
            int hOff = h * HeadDim;
            var scores = new float[SeqLen];
            for (int i = 0; i < SeqLen; i++)
            {
                int qOff = i * 3 * Dim + hOff;
                float maxS = float.NegativeInfinity;
                for (int j = 0; j < SeqLen; j++)
                {
                    int kOff = j * 3 * Dim + Dim + hOff;
                    float dot = 0f;
                    for (int d = 0; d < HeadDim; d++) dot += qkv[qOff + d] * qkv[kOff + d];
                    float s = dot * scale;
                    scores[j] = s;
                    if (s > maxS) maxS = s;
                }
                float sumExp = 0f;
                for (int j = 0; j < SeqLen; j++) { float e = MathF.Exp(scores[j] - maxS); scores[j] = e; sumExp += e; }
                float inv = 1.0f / MathF.Max(sumExp, 1e-12f);

                int oOff = i * Dim + hOff;
                Array.Clear(outBuf, oOff, HeadDim);
                for (int j = 0; j < SeqLen; j++)
                {
                    float w = scores[j] * inv;
                    int vOff = j * 3 * Dim + 2 * Dim + hOff;
                    for (int d = 0; d < HeadDim; d++)
                        outBuf[oOff + d] += w * qkv[vOff + d];
                }
            }
        });
    }

    private static void ApplyExactGelu(float[] buf)
    {
        for (int i = 0; i < buf.Length; i++)
        {
            float x = buf[i];
            float z = x * 0.70710678f;
            float ax = MathF.Abs(z);
            float t = 1.0f / (1.0f + 0.3275911f * ax);
            float erf = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * MathF.Exp(-ax * ax);
            if (z < 0f) erf = -erf;
            buf[i] = 0.5f * x * (1.0f + erf);
        }
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
