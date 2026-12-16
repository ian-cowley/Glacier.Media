namespace Glacier.Media.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Inference.Engine;
using Glacier.Media.Image;
using Glacier.Media.Image.Flux;
using Glacier.Media.Image.Gguf;
using Xunit;

public class FluxWorkflowUpgradeTests
{
    private static double ComputeRgbPsnr(ReadOnlySpan<byte> reference, ReadOnlySpan<byte> reconstructed)
    {
        Assert.Equal(reference.Length, reconstructed.Length);
        double mse = 0.0;
        for (int i = 0; i < reference.Length; i++)
        {
            double diff = reference[i] - reconstructed[i];
            mse += diff * diff;
        }
        mse /= reference.Length;
        if (mse <= 1e-12) return 99.0;
        return 10.0 * Math.Log10((255.0 * 255.0) / mse);
    }

    private static double ComputeCosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        if (na <= 1e-18 || nb <= 1e-18) return 0.0;
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb));
    }

    private static byte[] CreateSyntheticTestImage(int width, int height)
    {
        var rgb = new byte[width * height * 3];
        float cx = width * 0.5f;
        float cy = height * 0.48f;
        float radius = MathF.Min(width, height) * 0.28f;

        for (int y = 0; y < height; y++)
        {
            float ny = (float)y / Math.Max(1, height - 1);
            for (int x = 0; x < width; x++)
            {
                float nx = (float)x / Math.Max(1, width - 1);

                // Smooth sunset sky gradient
                float r = 45f + 170f * nx + 30f * MathF.Sin(ny * MathF.PI);
                float g = 60f + 120f * (1f - ny) + 25f * MathF.Cos(nx * MathF.PI * 2f);
                float b = 150f - 80f * nx + 60f * (1f - ny);

                // Smooth glowing orb in center
                float dx = x - cx;
                float dy = y - cy;
                float dist = MathF.Sqrt(dx * dx + dy * dy);
                if (dist < radius)
                {
                    float u = 1f - dist / radius;
                    float blend = u * u * (3f - 2f * u);
                    r = r * (1f - blend) + 245f * blend;
                    g = g * (1f - blend) + 175f * blend;
                    b = b * (1f - blend) + 65f * blend;
                }

                // Soft lower horizon band
                if (ny > 0.75f)
                {
                    float hb = Math.Clamp((ny - 0.75f) / 0.25f, 0f, 1f);
                    r = r * (1f - hb * 0.55f) + 30f * hb;
                    g = g * (1f - hb * 0.45f) + 85f * hb;
                    b = b * (1f - hb * 0.40f) + 75f * hb;
                }

                int idx = (y * width + x) * 3;
                rgb[idx + 0] = (byte)Math.Clamp((int)MathF.Round(r), 0, 255);
                rgb[idx + 1] = (byte)Math.Clamp((int)MathF.Round(g), 0, 255);
                rgb[idx + 2] = (byte)Math.Clamp((int)MathF.Round(b), 0, 255);
            }
        }
        return rgb;
    }

    private static void WriteSyntheticMiniVaeEncoderSafetensors(string path, string dtype, int seed = 1337, bool centerTapOnly = false)
    {
        var rng = new Random(seed);
        var entries = new List<(string Name, long[] Shape, float[] Data)>();

        float[] RandWeight(int count, float scale)
        {
            var data = new float[count];
            for (int i = 0; i < count; i++)
                data[i] = ((float)rng.NextDouble() * 2f - 1f) * scale;
            return data;
        }

        float[] ConstVec(int count, float val)
        {
            var data = new float[count];
            Array.Fill(data, val);
            return data;
        }

        void AddConv3x3(string pfx, int outC, int inC, int activeTap = -1)
        {
            float scale = 0.25f / MathF.Sqrt(inC * 9f);
            float[] w = RandWeight(outC * inC * 9, scale);
            if (centerTapOnly && activeTap >= 0)
            {
                for (int i = 0; i < outC * inC; i++)
                {
                    int b = i * 9;
                    for (int t = 0; t < 9; t++)
                    {
                        if (t != activeTap) w[b + t] = 0f;
                    }
                }
            }
            entries.Add((pfx + ".weight", [outC, inC, 3, 3], w));
            entries.Add((pfx + ".bias", [outC], RandWeight(outC, 0.02f)));
        }

        void AddConv1x1(string pfx, int outC, int inC)
        {
            float scale = 0.25f / MathF.Sqrt(inC);
            entries.Add((pfx + ".weight", [outC, inC, 1, 1], RandWeight(outC * inC, scale)));
            entries.Add((pfx + ".bias", [outC], RandWeight(outC, 0.02f)));
        }

        void AddNorm(string pfx, int c)
        {
            entries.Add((pfx + ".weight", [c], ConstVec(c, 1.0f)));
            entries.Add((pfx + ".bias", [c], ConstVec(c, 0.0f)));
        }

        void AddResBlock(string pfx, int inC, int outC)
        {
            AddNorm(pfx + ".norm1", inC);
            AddConv3x3(pfx + ".conv1", outC, inC, activeTap: 4);
            AddNorm(pfx + ".norm2", outC);
            AddConv3x3(pfx + ".conv2", outC, outC, activeTap: 4);
            if (inC != outC)
                AddConv1x1(pfx + ".nin_shortcut", outC, inC);
        }

        // Mini FLUX encoder topology: 3 -> 4 -> 4 (down) -> 8 (down) -> 16 (down) -> 16 -> mid -> 8 (z=4)
        AddConv3x3("encoder.conv_in", 4, 3, activeTap: 4);

        AddResBlock("encoder.down.0.block.0", 4, 4);
        AddResBlock("encoder.down.0.block.1", 4, 4);
        AddConv3x3("encoder.down.0.downsample.conv", 4, 4, activeTap: 0);

        AddResBlock("encoder.down.1.block.0", 4, 8);
        AddResBlock("encoder.down.1.block.1", 8, 8);
        AddConv3x3("encoder.down.1.downsample.conv", 8, 8, activeTap: 0);

        AddResBlock("encoder.down.2.block.0", 8, 16);
        AddResBlock("encoder.down.2.block.1", 16, 16);
        AddConv3x3("encoder.down.2.downsample.conv", 16, 16, activeTap: 0);

        AddResBlock("encoder.down.3.block.0", 16, 16);
        AddResBlock("encoder.down.3.block.1", 16, 16);

        AddResBlock("encoder.mid.block_1", 16, 16);
        AddNorm("encoder.mid.attn_1.norm", 16);
        AddConv1x1("encoder.mid.attn_1.q", 16, 16);
        AddConv1x1("encoder.mid.attn_1.k", 16, 16);
        AddConv1x1("encoder.mid.attn_1.v", 16, 16);
        AddConv1x1("encoder.mid.attn_1.proj_out", 16, 16);
        AddResBlock("encoder.mid.block_2", 16, 16);

        AddNorm("encoder.norm_out", 16);
        AddConv3x3("encoder.conv_out", 8, 16, activeTap: 4);

        byte[] EncodeBytes(float[] data)
        {
            if (dtype == "F32")
            {
                var raw = new byte[data.Length * 4];
                Buffer.BlockCopy(data, 0, raw, 0, raw.Length);
                return raw;
            }
            if (dtype == "F16")
            {
                var raw = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++)
                {
                    ushort bits = BitConverter.HalfToUInt16Bits((Half)data[i]);
                    BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(i * 2, 2), bits);
                }
                return raw;
            }
            if (dtype == "BF16")
            {
                var raw = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++)
                {
                    uint f32Bits = BitConverter.SingleToUInt32Bits(data[i]);
                    ushort bf16 = (ushort)((f32Bits + 0x7FFFu + ((f32Bits >> 16) & 1u)) >> 16);
                    BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(i * 2, 2), bf16);
                }
                return raw;
            }
            throw new NotSupportedException(dtype);
        }

        var rawEntries = new List<(string Name, long[] Shape, byte[] Raw)>(entries.Count);
        foreach (var e in entries)
            rawEntries.Add((e.Name, e.Shape, EncodeBytes(e.Data)));

        using var headerMs = new MemoryStream(4096);
        using (var writer = new Utf8JsonWriter(headerMs))
        {
            writer.WriteStartObject();
            ulong offset = 0;
            foreach (var (name, shape, raw) in rawEntries)
            {
                ulong end = offset + (ulong)raw.Length;
                writer.WriteStartObject(name);
                writer.WriteString("dtype", dtype);
                writer.WriteStartArray("shape");
                foreach (long d in shape) writer.WriteNumberValue(d);
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(offset);
                writer.WriteNumberValue(end);
                writer.WriteEndArray();
                writer.WriteEndObject();
                offset = end;
            }
            writer.WriteEndObject();
        }

        byte[] headerBytes = headerMs.ToArray();
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
        fs.Write(lenBuf);
        fs.Write(headerBytes);
        foreach (var (_, _, raw) in rawEntries)
            fs.Write(raw);
    }

    private static string WriteSyntheticRealT5Gguf(
        string path,
        int hiddenDim = 64,
        int intermediateDim = 128,
        int numHeads = 4,
        int numLayers = 4,
        int numBuckets = 32,
        int seed = 42)
    {
        string[] tokens =
        [
            "<pad>",
            "</s>",
            "<unk>",
            "\u2581a",
            "\u2581glowing",
            "\u2581crystal",
            "\u2581orb",
            "\u2581in",
            "\u2581snow",
            "\u2581forest",
            "\u2581red",
            "\u2581fox",
            "\u2581night",
            "\u2581city",
            "\u2581neon",
            "\u2581sky"
        ];
        float[] scores = new float[tokens.Length];
        for (int i = 3; i < tokens.Length; i++) scores[i] = -1.0f - i * 0.05f;
        scores[2] = -100f;

        var rng = new Random(seed);
        float[] MakeWeights(int count, float scale)
        {
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = ((float)rng.NextDouble() * 2f - 1f) * scale;
            return arr;
        }

        float[] MakeOnes(int count)
        {
            var arr = new float[count];
            Array.Fill(arr, 1.0f);
            return arr;
        }

        var tensors = new List<(string Name, ulong[] Dims, float[] Data)>
        {
            ("token_embd.weight", [(ulong)hiddenDim, (ulong)tokens.Length], MakeWeights(hiddenDim * tokens.Length, 0.4f)),
            ("enc.output_norm.weight", [(ulong)hiddenDim], MakeOnes(hiddenDim)),
            ("enc.blk.0.attn_rel_b.weight", [(ulong)numHeads, (ulong)numBuckets], MakeWeights(numHeads * numBuckets, 0.1f))
        };

        float qScale = 0.25f / MathF.Sqrt(hiddenDim);
        float dScale = 0.25f / MathF.Sqrt(intermediateDim);
        for (int l = 0; l < numLayers; l++)
        {
            string pfx = $"enc.blk.{l}.";
            tensors.Add((pfx + "attn_norm.weight", [(ulong)hiddenDim], MakeOnes(hiddenDim)));
            tensors.Add((pfx + "attn_q.weight", [(ulong)hiddenDim, (ulong)hiddenDim], MakeWeights(hiddenDim * hiddenDim, qScale)));
            tensors.Add((pfx + "attn_k.weight", [(ulong)hiddenDim, (ulong)hiddenDim], MakeWeights(hiddenDim * hiddenDim, qScale)));
            tensors.Add((pfx + "attn_v.weight", [(ulong)hiddenDim, (ulong)hiddenDim], MakeWeights(hiddenDim * hiddenDim, qScale)));
            tensors.Add((pfx + "attn_o.weight", [(ulong)hiddenDim, (ulong)hiddenDim], MakeWeights(hiddenDim * hiddenDim, qScale)));
            tensors.Add((pfx + "ffn_norm.weight", [(ulong)hiddenDim], MakeOnes(hiddenDim)));
            tensors.Add((pfx + "ffn_gate.weight", [(ulong)hiddenDim, (ulong)intermediateDim], MakeWeights(hiddenDim * intermediateDim, qScale)));
            tensors.Add((pfx + "ffn_up.weight", [(ulong)hiddenDim, (ulong)intermediateDim], MakeWeights(hiddenDim * intermediateDim, qScale)));
            tensors.Add((pfx + "ffn_down.weight", [(ulong)intermediateDim, (ulong)hiddenDim], MakeWeights(intermediateDim * hiddenDim, dScale)));
        }

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);

        void WriteGgufString(string s)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(s);
            bw.Write((ulong)bytes.Length);
            bw.Write(bytes);
        }

        bw.Write(0x46554747u); // 'GGUF'
        bw.Write(3u);          // version 3
        bw.Write((ulong)tensors.Count);
        bw.Write(2UL);         // 2 metadata KVs

        WriteGgufString("tokenizer.ggml.tokens");
        bw.Write(9u); // ARRAY
        bw.Write(8u); // STRING
        bw.Write((ulong)tokens.Length);
        foreach (string t in tokens) WriteGgufString(t);

        WriteGgufString("tokenizer.ggml.scores");
        bw.Write(9u); // ARRAY
        bw.Write(6u); // FLOAT32
        bw.Write((ulong)scores.Length);
        foreach (float sc in scores) bw.Write(sc);

        // Compute 32-byte aligned offsets in data section
        ulong dataOffset = 0;
        var offsets = new ulong[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            offsets[i] = dataOffset;
            ulong byteSize = (ulong)tensors[i].Data.Length * 4UL;
            dataOffset = (dataOffset + byteSize + 31UL) & ~31UL;
        }

        for (int i = 0; i < tensors.Count; i++)
        {
            var (name, dims, _) = tensors[i];
            WriteGgufString(name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write(0u); // GgufType.F32
            bw.Write(offsets[i]);
        }

        // Align data section start to 32 bytes
        long dataStart = (fs.Position + 31L) & ~31L;
        while (fs.Position < dataStart) bw.Write((byte)0);

        for (int i = 0; i < tensors.Count; i++)
        {
            long targetPos = dataStart + (long)offsets[i];
            while (fs.Position < targetPos) bw.Write((byte)0);
            ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(tensors[i].Data.AsSpan());
            fs.Write(bytes);
        }

        return path;
    }

    [Fact]
    public void FluxVaeEncoder_SyntheticMiniVae_F32_F16_BF16_AndTiledParity()
    {
        string pF32 = Path.Combine(Path.GetTempPath(), $"glacier_vae_enc_f32_{Guid.NewGuid():N}.safetensors");
        string pF16 = Path.Combine(Path.GetTempPath(), $"glacier_vae_enc_f16_{Guid.NewGuid():N}.safetensors");
        string pBf16 = Path.Combine(Path.GetTempPath(), $"glacier_vae_enc_bf16_{Guid.NewGuid():N}.safetensors");
        string pTileInv = Path.Combine(Path.GetTempPath(), $"glacier_vae_enc_tileinv_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSyntheticMiniVaeEncoderSafetensors(pF32, "F32", seed: 2026, centerTapOnly: false);
            WriteSyntheticMiniVaeEncoderSafetensors(pF16, "F16", seed: 2026, centerTapOnly: false);
            WriteSyntheticMiniVaeEncoderSafetensors(pBf16, "BF16", seed: 2026, centerTapOnly: false);
            WriteSyntheticMiniVaeEncoderSafetensors(pTileInv, "F32", seed: 2026, centerTapOnly: true);

            const int w = 32, h = 32;
            byte[] img = CreateSyntheticTestImage(w, h);

            using var encF32 = FluxVaeEncoder.Open(pF32);
            using var encF16 = FluxVaeEncoder.Open(pF16);
            using var encBf16 = FluxVaeEncoder.Open(pBf16);

            Assert.Equal(4, encF32.LatentChannels);
            Assert.Equal(8, encF32.DownsampleFactor);

            int latentLen = encF32.LatentChannels * (h / 8) * (w / 8);
            var zF32 = new float[latentLen];
            var zF16 = new float[latentLen];
            var zBf16 = new float[latentLen];
            var zSingleTile = new float[latentLen];

            encF32.Encode(img, h, w, zF32);
            encF16.Encode(img, h, w, zF16);
            encBf16.Encode(img, h, w, zBf16);
            encF32.EncodeTiled(img, h, w, zSingleTile, maxTilePixels: 32, minOverlapPixels: 8);

            float maxDiffF16 = 0f;
            float maxDiffBf16 = 0f;
            float maxDiffSingleTile = 0f;
            float maxAbsF32 = 0f;
            for (int i = 0; i < latentLen; i++)
            {
                Assert.True(float.IsFinite(zF32[i]));
                Assert.True(float.IsFinite(zF16[i]));
                Assert.True(float.IsFinite(zBf16[i]));
                Assert.True(float.IsFinite(zSingleTile[i]));
                maxAbsF32 = MathF.Max(maxAbsF32, MathF.Abs(zF32[i]));
                maxDiffF16 = MathF.Max(maxDiffF16, MathF.Abs(zF32[i] - zF16[i]));
                maxDiffBf16 = MathF.Max(maxDiffBf16, MathF.Abs(zF32[i] - zBf16[i]));
                maxDiffSingleTile = MathF.Max(maxDiffSingleTile, MathF.Abs(zF32[i] - zSingleTile[i]));
            }

            Assert.True(maxAbsF32 > 1e-3f, "Encoded latents should be non-trivial.");
            Assert.True(maxDiffF16 < 1e-2f, $"F16 parity drift too large: {maxDiffF16}");
            Assert.True(maxDiffBf16 < 3e-2f, $"BF16 parity drift too large: {maxDiffBf16}");
            Assert.Equal(0.0f, maxDiffSingleTile);
            Assert.True(ComputeCosineSimilarity(zF32, zF16) > 0.9999);
            Assert.True(ComputeCosineSimilarity(zF32, zBf16) > 0.999);

            // Exact multi-tile partition-of-unity & coordinate-mapping parity test:
            // Center-tap 1x1-equivalent synthetic encoder + 16px-periodic non-constant 64x64 image
            // with 2x2 overlapping 48x48 tiles (maxTilePixels=48, minOverlapPixels=24 -> exact 6x6 latent tiles
            // = 3x3 periods vs 4x4 full canvas, so GroupNorm and self-attention statistics are algebraically identical).
            const int tileTestW = 64, tileTestH = 64;
            var periodicImg = new byte[tileTestW * tileTestH * 3];
            for (int y = 0; y < tileTestH; y++)
            {
                float sy = MathF.Sin(2f * MathF.PI * y / 16f + 0.35f);
                for (int x = 0; x < tileTestW; x++)
                {
                    float sx = MathF.Cos(2f * MathF.PI * x / 16f + 0.25f);
                    int idx = (y * tileTestW + x) * 3;
                    periodicImg[idx + 0] = (byte)Math.Clamp((int)MathF.Round(128f + 70f * sx), 0, 255);
                    periodicImg[idx + 1] = (byte)Math.Clamp((int)MathF.Round(128f + 70f * sy), 0, 255);
                    periodicImg[idx + 2] = (byte)Math.Clamp((int)MathF.Round(128f + 50f * sx * sy), 0, 255);
                }
            }

            using var encTileInv = FluxVaeEncoder.Open(pTileInv);
            int tiledLen = encTileInv.LatentChannels * (tileTestH / 8) * (tileTestW / 8);
            var zFull64 = new float[tiledLen];
            var zTiled64 = new float[tiledLen];
            encTileInv.Encode(periodicImg, tileTestH, tileTestW, zFull64);
            encTileInv.EncodeTiled(periodicImg, tileTestH, tileTestW, zTiled64, maxTilePixels: 48, minOverlapPixels: 24);

            float maxTiledDiff = 0f;
            float minVal = float.MaxValue, maxVal = float.MinValue;
            for (int i = 0; i < tiledLen; i++)
            {
                Assert.True(float.IsFinite(zFull64[i]));
                Assert.True(float.IsFinite(zTiled64[i]));
                maxTiledDiff = MathF.Max(maxTiledDiff, MathF.Abs(zFull64[i] - zTiled64[i]));
                minVal = MathF.Min(minVal, zFull64[i]);
                maxVal = MathF.Max(maxVal, zFull64[i]);
            }
            Assert.True(maxVal - minVal > 1e-3f, "Latent field must vary spatially across the 2x2 latent period.");
            double cosTiled64 = ComputeCosineSimilarity(zFull64, zTiled64);
            Assert.True(maxTiledDiff < 1e-4f, $"Expected exact multi-tile partition-of-unity parity < 1e-4, got {maxTiledDiff:E3}.");
            Assert.True(cosTiled64 > 0.9999, $"Expected exact multi-tile encode cosine > 0.9999, got {cosTiled64:F6}.");

            encF32.Dispose();
            Assert.Throws<ObjectDisposedException>(() => encF32.Encode(img, h, w, zF32));
        }
        finally
        {
            if (File.Exists(pF32)) File.Delete(pF32);
            if (File.Exists(pF16)) File.Delete(pF16);
            if (File.Exists(pBf16)) File.Delete(pBf16);
            if (File.Exists(pTileInv)) File.Delete(pTileInv);
        }
    }

    [LocalModelFact("ae.safetensors")]
    public void FluxVaeEncoderDecoder_RealWeights_EncodeDecodeRoundtrip_AndCpuTiledParity()
    {
        string aePath = LocalModelFactAttribute.ResolveRequired("ae.safetensors");

        const int w = 128;
        const int h = 128;
        const int latW = w / 8;
        const int latH = h / 8;

        byte[] originalRgb = CreateSyntheticTestImage(w, h);
        var latents = new float[16 * latH * latW];
        var tiledLatents = new float[16 * latH * latW];
        var decodedCpu = new byte[w * h * 3];
        var decodedTiledCpu = new byte[w * h * 3];
        var decodedFromTiledEnc = new byte[w * h * 3];

        using (var encoder = FluxVaeEncoder.Open(aePath))
        {
            Assert.Equal(16, encoder.LatentChannels);
            Assert.Equal(8, encoder.DownsampleFactor);

            encoder.Encode(originalRgb, h, w, latents);
            encoder.EncodeTiled(originalRgb, h, w, tiledLatents, maxTilePixels: 96, minOverlapPixels: 32);
        }

        double sum = 0.0, sumSq = 0.0;
        for (int i = 0; i < latents.Length; i++)
        {
            Assert.True(float.IsFinite(latents[i]), $"Non-finite latent at index {i}");
            Assert.True(float.IsFinite(tiledLatents[i]), $"Non-finite tiled latent at index {i}");
            sum += latents[i];
            sumSq += (double)latents[i] * latents[i];
        }
        double mean = sum / latents.Length;
        double std = Math.Sqrt(Math.Max(0.0, sumSq / latents.Length - mean * mean));
        Assert.True(std > 0.05, $"Expected meaningful FLUX latent variance, got std={std:F4}");

        using (var decoder = FluxVaeDecoder.Open(aePath, MediaDevicePreference.Cpu))
        {
            Assert.Equal("Cpu", decoder.ActiveBackend);
            decoder.Decode(latents, latH, latW, decodedCpu);
            decoder.DecodeTiledCpu(latents, latH, latW, decodedTiledCpu, maxTileLatent: 12, minOverlapLatent: 4);
            decoder.Decode(tiledLatents, latH, latW, decodedFromTiledEnc);
        }

        double psnrSingle = ComputeRgbPsnr(originalRgb, decodedCpu);
        double psnrTiledDec = ComputeRgbPsnr(originalRgb, decodedTiledCpu);
        double psnrTiledEnc = ComputeRgbPsnr(originalRgb, decodedFromTiledEnc);
        double psnrTiledVsUntiled = ComputeRgbPsnr(decodedCpu, decodedTiledCpu);
        double realTiledLatentCos = ComputeCosineSimilarity(latents, tiledLatents);

        Assert.True(realTiledLatentCos > 0.95, $"Expected real ae.safetensors tiled vs untiled latent cosine > 0.95, got {realTiledLatentCos:F4}.");
        Assert.True(psnrSingle > 26.0, $"Expected FLUX VAE encode->decode roundtrip PSNR > 26 dB, got {psnrSingle:F2} dB.");
        Assert.True(psnrTiledDec > 25.0, $"Expected FLUX VAE tiled CPU decode PSNR > 25 dB, got {psnrTiledDec:F2} dB.");
        Assert.True(psnrTiledEnc > 24.0, $"Expected FLUX VAE tiled encode->decode PSNR > 24 dB, got {psnrTiledEnc:F2} dB.");
        Assert.True(psnrTiledVsUntiled > 26.0, $"Expected tiled vs untiled CPU VAE decode parity > 26 dB, got {psnrTiledVsUntiled:F2} dB.");
    }

    [Fact]
    public void FluxT5Encoder_PadSkip_MatchesFullReferenceAndAcceleratesShortPrompts()
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_t5_padskip_{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticRealT5Gguf(path, hiddenDim: 64, intermediateDim: 128, numHeads: 4, numLayers: 4);
            using var encoder = FluxT5Encoder.Open(path);

            Assert.Equal(64, encoder.EmbeddingDim);
            Assert.Equal(4, encoder.LayerCount);
            Assert.Equal(4, encoder.HeadCount);
            Assert.Equal(128, encoder.FeedForwardDim);

            const string prompt = "a glowing crystal orb in snow";
            const int seqLen = 256;

            var (_, validCount) = encoder.Tokenize(prompt, maxTokens: seqLen);
            Assert.True(validCount is > 3 and < 16);

            // Warmup JIT & verify deterministic PAD-skip active token counts
            float[] fastOut = encoder.Encode(prompt, seqLen);
            Assert.Equal(validCount, encoder.LastEncodedActiveTokenCount);
            float[] refOut = encoder.EncodeWithPadSkipOption(prompt, seqLen, skipPadding: false);
            Assert.Equal(seqLen, encoder.LastEncodedActiveTokenCount);
            var (validOnly, countOut) = encoder.EncodeWithCount(prompt, maxSeqLen: seqLen);
            Assert.Equal(validCount, encoder.LastEncodedActiveTokenCount);

            Assert.Equal(validCount, countOut);
            Assert.Equal(seqLen * 64, fastOut.Length);
            Assert.Equal(validCount * 64, validOnly.Length);

            // Bit-tight parity on valid tokens + exact zeros on padded tail
            float maxErr = 0f;
            float maxAbs = 0f;
            for (int i = 0; i < validCount * 64; i++)
            {
                Assert.True(float.IsFinite(fastOut[i]));
                maxAbs = MathF.Max(maxAbs, MathF.Abs(fastOut[i]));
                maxErr = MathF.Max(maxErr, MathF.Abs(fastOut[i] - refOut[i]));
                Assert.True(MathF.Abs(fastOut[i] - validOnly[i]) < 1e-5f, $"EncodeWithCount mismatch at {i}");
            }
            Assert.True(maxAbs > 1e-3f, "T5 encoder outputs must be non-trivial.");
            Assert.True(maxErr < 1e-5f, $"PAD-skip parity error too large: {maxErr:E3}");

            for (int i = validCount * 64; i < fastOut.Length; i++)
            {
                Assert.Equal(0.0f, fastOut[i]);
                Assert.Equal(0.0f, refOut[i]);
            }

            // IPromptConditioningProvider interface parity
            IPromptConditioningProvider provider = encoder;
            var (provSeq, provLen, provPooled) = provider.EncodePrompt(prompt, maxTokens: seqLen);
            Assert.Equal(seqLen, provLen);
            Assert.Null(provPooled);
            for (int i = 0; i < provSeq.Length; i++)
                Assert.True(MathF.Abs(provSeq[i] - fastOut[i]) < 1e-6f);

            // Measured speedup on seqLen=256 with short prompt (validCount ~= 7):
            // Interleave paired trials (flipping order each trial) and take per-mode minimum
            // so shared CI runner preemption / GC pauses do not invert fast vs full timings.
            const int trials = 9;
            long minFastTicks = long.MaxValue;
            long minFullTicks = long.MaxValue;

            for (int t = 0; t < trials; t++)
            {
                if ((t & 1) == 0)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    _ = encoder.EncodeWithPadSkipOption(prompt, seqLen, skipPadding: true);
                    long t1 = Stopwatch.GetTimestamp();
                    _ = encoder.EncodeWithPadSkipOption(prompt, seqLen, skipPadding: false);
                    long t2 = Stopwatch.GetTimestamp();

                    minFastTicks = Math.Min(minFastTicks, t1 - t0);
                    minFullTicks = Math.Min(minFullTicks, t2 - t1);
                }
                else
                {
                    long t0 = Stopwatch.GetTimestamp();
                    _ = encoder.EncodeWithPadSkipOption(prompt, seqLen, skipPadding: false);
                    long t1 = Stopwatch.GetTimestamp();
                    _ = encoder.EncodeWithPadSkipOption(prompt, seqLen, skipPadding: true);
                    long t2 = Stopwatch.GetTimestamp();

                    minFullTicks = Math.Min(minFullTicks, t1 - t0);
                    minFastTicks = Math.Min(minFastTicks, t2 - t1);
                }
            }

            double minFastMs = (double)minFastTicks * 1000.0 / Stopwatch.Frequency;
            double minFullMs = (double)minFullTicks * 1000.0 / Stopwatch.Frequency;

            Assert.True(
                minFastTicks < minFullTicks,
                $"Expected PAD-skip ({minFastMs:F2} ms) to beat full-seqLen ({minFullMs:F2} ms).");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [LocalModelFact("Qwen3.5-4B-Q4_K_M.gguf")]
    public void LlmPlatoConditioningProvider_RealQwen35_4B_ExtractsAndProjectsTo4096()
    {
        string qwenPath = LocalModelFactAttribute.ResolveRequired("Qwen3.5-4B-Q4_K_M.gguf");

        using var session = new InferenceSession(qwenPath, maxSeqLen: 64, device: InferenceDevice.Cpu);
        Assert.NotNull(session.HiddenStateSource);

        int srcDim = session.HiddenStateSource!.HiddenDim;
        Assert.True(srcDim >= 512, $"Unexpected Qwen3.5 hidden dim: {srcDim}");

        const int targetSeqDim = 4096;
        const int targetPoolDim = 768;

        // Build deterministic normalized random Plato's Key projections: [4096, srcDim] and [768, srcDim]
        var rng = new Random(77);
        var seqW = new float[targetSeqDim * srcDim];
        float seqScale = 1.0f / MathF.Sqrt(srcDim);
        for (int i = 0; i < seqW.Length; i++)
            seqW[i] = ((float)rng.NextDouble() * 2f - 1f) * seqScale;

        var poolW = new float[targetPoolDim * srcDim];
        for (int i = 0; i < poolW.Length; i++)
            poolW[i] = ((float)rng.NextDouble() * 2f - 1f) * seqScale;

        using var seqProj = new PlatoKeyProjector(srcDim, targetSeqDim, seqW);
        using var poolProj = new PlatoKeyProjector(srcDim, targetPoolDim, poolW);

        // Dimension mismatch validation
        using var badProj = new PlatoKeyProjector(16, targetSeqDim, new float[16 * targetSeqDim]);
        Assert.Throws<ArgumentException>(() => new LlmPlatoConditioningProvider(session, badProj));

        using var paddedProvider = new LlmPlatoConditioningProvider(
            session,
            seqProj,
            poolProj,
            maxSequenceLength: 16,
            padToMaxTokens: true,
            pooledMode: TokenPoolingMode.NormWeighted,
            ownsSession: false,
            ownsProjectors: false);

        using var compactProvider = new LlmPlatoConditioningProvider(
            session,
            seqProj,
            poolProj,
            maxSequenceLength: 16,
            padToMaxTokens: false,
            pooledMode: TokenPoolingMode.NormWeighted,
            ownsSession: false,
            ownsProjectors: false);

        Assert.Equal(targetSeqDim, paddedProvider.EmbeddingDim);
        Assert.Equal(srcDim, paddedProvider.SourceHiddenDim);
        Assert.True(paddedProvider.HasPooledProjector);

        var (seqA, lenA, poolA) = paddedProvider.EncodePrompt("a red fox in snow", maxTokens: 16);
        var (seqCompact, lenCompact, poolCompact) = compactProvider.EncodePrompt("a red fox in snow", maxTokens: 16);
        var (seqB, lenB, poolB) = paddedProvider.EncodePrompt("neon cyberpunk street at midnight", maxTokens: 16);
        var (seqEmpty, lenEmpty, poolEmpty) = paddedProvider.EncodePrompt("", maxTokens: 8);

        Assert.Equal(16, lenA);
        Assert.Equal(16 * targetSeqDim, seqA.Length);
        Assert.NotNull(poolA);
        Assert.Equal(targetPoolDim, poolA!.Length);

        Assert.True(lenCompact >= 2 && lenCompact <= 16);
        Assert.Equal(lenCompact * targetSeqDim, seqCompact.Length);
        Assert.NotNull(poolCompact);

        Assert.Equal(16, lenB);
        Assert.NotNull(poolB);

        Assert.Equal(8, lenEmpty);
        Assert.NotNull(poolEmpty);

        // Finite & non-zero valid embeddings, exact zeros on padded tail, deterministic across padded/compact modes
        float normA = 0f;
        for (int i = 0; i < lenCompact * targetSeqDim; i++)
        {
            Assert.True(float.IsFinite(seqA[i]));
            normA += seqA[i] * seqA[i];
            Assert.True(MathF.Abs(seqA[i] - seqCompact[i]) < 1e-4f, $"Padded vs compact mismatch at {i}");
        }
        Assert.True(normA > 1e-2f, "Projected sequence embeddings must be non-trivial.");

        for (int i = lenCompact * targetSeqDim; i < seqA.Length; i++)
            Assert.Equal(0.0f, seqA[i]);

        for (int i = 0; i < targetPoolDim; i++)
        {
            Assert.True(float.IsFinite(poolA[i]));
            Assert.True(float.IsFinite(poolB![i]));
            Assert.True(float.IsFinite(poolEmpty![i]));
            Assert.True(MathF.Abs(poolA[i] - poolCompact![i]) < 1e-4f);
        }

        // Distinct prompts must produce meaningfully distinct pooled conditioning vectors
        double simAB = ComputeCosineSimilarity(poolA, poolB!);
        Assert.True(simAB < 0.995, $"Expected distinct prompts to yield distinct conditioning vectors, got cos={simAB:F4}");
    }

    [Fact]
    public void DiffusionGgufPipeline_AllFiveSolvers_AndDynamicTimeShiftDispatch()
    {
        // 1. Scheduler dispatch policy checks
        var schnellSched = DiffusionGgufPipeline.BuildScheduler(
            steps: 4, width: 1024, height: 1024,
            hasGuidanceEmbedding: false, useDynamicTimeShift: true, explicitTimeShift: null);
        Assert.False(schnellSched.UsesDynamicExponentialShift);
        Assert.True(MathF.Abs(schnellSched.TimeShift - 1.0f) < 1e-5f);

        var devSched = DiffusionGgufPipeline.BuildScheduler(
            steps: 20, width: 1024, height: 1024,
            hasGuidanceEmbedding: true, useDynamicTimeShift: true, explicitTimeShift: null);
        Assert.True(devSched.UsesDynamicExponentialShift);
        Assert.True(MathF.Abs(devSched.Mu - 1.15f) < 1e-4f);

        var explicitSched = DiffusionGgufPipeline.BuildScheduler(
            steps: 16, width: 512, height: 512,
            hasGuidanceEmbedding: true, useDynamicTimeShift: true, explicitTimeShift: 3.0f);
        Assert.False(explicitSched.UsesDynamicExponentialShift);
        Assert.True(MathF.Abs(explicitSched.TimeShift - 3.0f) < 1e-5f);

        // 2. Analytic ODE convergence across all 5 solvers on FLUX dynamic mu-shifted grid:
        // Exact trajectory: x(t) = x0 + t^3 * c, so dx/dt = 3 * t^2 * c.
        const int dim = 256;
        var x0 = new float[dim];
        var c = new float[dim];
        var rng = new Random(99);
        for (int i = 0; i < dim; i++)
        {
            x0[i] = (float)rng.NextDouble() * 2f - 1f;
            c[i] = (float)rng.NextDouble() * 2f - 1f;
        }

        var sched = FlowMatchingScheduler.CreateFluxDynamic(numSteps: 12, width: 1024, height: 1024);
        var errors = new Dictionary<FlowSolverKind, float>();

        foreach (FlowSolverKind solver in Enum.GetValues<FlowSolverKind>())
        {
            var x = new float[dim];
            for (int i = 0; i < dim; i++) x[i] = x0[i] + c[i]; // x(1) = x0 + 1^3 * c

            int primaryCalls = 0;
            int secondaryCalls = 0;

            DiffusionGgufPipeline.RunDenoisingTrajectory(
                x,
                sched.Timesteps,
                solver,
                (_, t, _, isPrimary, outVel) =>
                {
                    if (isPrimary) primaryCalls++;
                    else secondaryCalls++;
                    float scale = 3.0f * t * t;
                    for (int i = 0; i < dim; i++) outVel[i] = scale * c[i];
                },
                knownCleanLatents: ReadOnlySpan<float>.Empty,
                inpaintNoise: ReadOnlySpan<float>.Empty,
                inpaintLatentMask: ReadOnlySpan<float>.Empty,
                channels: 16,
                spatialCount: 16);

            Assert.Equal(12, primaryCalls);
            if (solver is FlowSolverKind.Heun or FlowSolverKind.Midpoint)
                Assert.Equal(12, secondaryCalls);
            else
                Assert.Equal(0, secondaryCalls);

            float maxErr = 0f;
            for (int i = 0; i < dim; i++)
                maxErr = MathF.Max(maxErr, MathF.Abs(x[i] - x0[i]));
            errors[solver] = maxErr;
        }

        Assert.True(errors[FlowSolverKind.Euler] < 0.25f);
        Assert.True(errors[FlowSolverKind.Heun] < errors[FlowSolverKind.Euler] * 0.1f, $"Heun ({errors[FlowSolverKind.Heun]}) should be >>10x tighter than Euler ({errors[FlowSolverKind.Euler]}).");
        Assert.True(errors[FlowSolverKind.Midpoint] < errors[FlowSolverKind.Euler] * 0.1f);
        Assert.True(errors[FlowSolverKind.DpmSolverPlusPlus2M] < errors[FlowSolverKind.Euler] * 0.5f);
        Assert.True(errors[FlowSolverKind.UniPc2M] < errors[FlowSolverKind.Euler] * 0.05f);
    }

    [Fact]
    public void DiffusionGgufPipeline_SDEdit_SoftMaskInpainting_AndRfInversion_Roundtrips()
    {
        const int channels = 16;
        const int latH = 8;
        const int latW = 8;
        const int spatial = latH * latW;
        const int latentSize = channels * spatial;

        var rng = new Random(1234);
        var clean = new float[latentSize];
        var target = new float[latentSize];
        var noise = new float[latentSize];
        for (int i = 0; i < latentSize; i++)
        {
            clean[i] = (float)rng.NextDouble() * 2f - 1f;
            target[i] = (float)rng.NextDouble() * 2f - 1f;
            noise[i] = (float)rng.NextDouble() * 2f - 1f;
        }

        // 1. SDEdit Img2Img exact recovery on constant velocity v = noise - clean
        var sched = FlowMatchingScheduler.CreateFluxDynamic(numSteps: 10, width: 512, height: 512);
        ReadOnlySpan<float> subSchedule = sched.SliceForStrength(0.6f);
        Assert.True(subSchedule.Length >= 2 && subSchedule[0] < 1.0f && MathF.Abs(subSchedule[^1]) < 1e-6f);

        var img2imgLatents = new float[latentSize];
        FlowMatchingScheduler.AddFlowNoise(clean, noise, subSchedule[0], img2imgLatents);

        DiffusionGgufPipeline.RunDenoisingTrajectory(
            img2imgLatents,
            subSchedule,
            FlowSolverKind.UniPc2M,
            (_, _, _, _, outVel) =>
            {
                for (int i = 0; i < latentSize; i++) outVel[i] = noise[i] - clean[i];
            },
            ReadOnlySpan<float>.Empty,
            ReadOnlySpan<float>.Empty,
            ReadOnlySpan<float>.Empty,
            channels,
            spatial);

        for (int i = 0; i < latentSize; i++)
            Assert.True(MathF.Abs(img2imgLatents[i] - clean[i]) < 1e-4f, $"SDEdit mismatch at {i}");

        // 2. Soft-mask pixel -> latent downsampling + soft-mask inpainting trajectory
        const int pixH = latH * 8;
        const int pixW = latW * 8;
        var pixelMask = new float[pixH * pixW];
        for (int y = 0; y < pixH; y++)
        {
            for (int x = 0; x < pixW; x++)
            {
                if (x < pixW / 2 - 8) pixelMask[y * pixW + x] = 0.0f;       // Preserve left region
                else if (x >= pixW / 2) pixelMask[y * pixW + x] = 1.0f;     // Inpaint right region
                else pixelMask[y * pixW + x] = 0.5f;                        // Soft 1-latent-col feather strip
            }
        }

        float[] latentMask = DiffusionGgufPipeline.DownsamplePixelMaskToLatent(pixelMask, pixH, pixW, downsampleFactor: 8);
        Assert.Equal(spatial, latentMask.Length);
        Assert.True(MathF.Abs(latentMask[0] - 0.0f) < 1e-6f);
        Assert.True(MathF.Abs(latentMask[latW / 2 - 1] - 0.5f) < 1e-6f);
        Assert.True(MathF.Abs(latentMask[latW - 1] - 1.0f) < 1e-6f);

        var inpaintLatents = (float[])noise.Clone();
        FlowMatchingScheduler.ApplyInpaintMask(inpaintLatents, clean, noise, latentMask, channels, spatial, sched.Timesteps[0]);

        DiffusionGgufPipeline.RunDenoisingTrajectory(
            inpaintLatents,
            sched.Timesteps,
            FlowSolverKind.Euler,
            (_, _, _, _, outVel) =>
            {
                // Model denoises toward 'target' everywhere; mask enforces 'clean' where mask==0
                for (int i = 0; i < latentSize; i++) outVel[i] = noise[i] - target[i];
            },
            knownCleanLatents: clean,
            inpaintNoise: noise,
            inpaintLatentMask: latentMask,
            channels,
            spatial);

        for (int c = 0; c < channels; c++)
        {
            for (int y = 0; y < latH; y++)
            {
                for (int x = 0; x < latW; x++)
                {
                    int p = y * latW + x;
                    int idx = c * spatial + p;
                    float m = latentMask[p];
                    if (m <= 1e-6f)
                    {
                        Assert.True(MathF.Abs(inpaintLatents[idx] - clean[idx]) < 1e-5f, "Unmasked region must preserve source latents.");
                    }
                    else if (m >= 1f - 1e-6f)
                    {
                        Assert.True(MathF.Abs(inpaintLatents[idx] - target[idx]) < 1e-4f, "Fully masked region must match generated target.");
                    }
                    else
                    {
                        // Soft feather region must lie cleanly between clean and target bounds
                        float lo = MathF.Min(clean[idx], target[idx]) - 1e-3f;
                        float hi = MathF.Max(clean[idx], target[idx]) + 1e-3f;
                        Assert.True(inpaintLatents[idx] >= lo && inpaintLatents[idx] <= hi);
                    }
                }
            }
        }

        // 3. Controlled RF-Inversion forward (0 -> 1) then reverse (1 -> 0) roundtrip
        float[] forwardSchedule = DiffusionGgufPipeline.BuildForwardInversionSchedule(
            numSteps: 16, width: 512, height: 512,
            hasGuidanceEmbedding: true, useDynamicTimeShift: true, explicitTimeShift: null);
        Assert.Equal(17, forwardSchedule.Length);
        Assert.True(MathF.Abs(forwardSchedule[0]) < 1e-6f);
        Assert.True(MathF.Abs(forwardSchedule[^1] - 1.0f) < 1e-6f);
        for (int i = 0; i < forwardSchedule.Length - 1; i++)
            Assert.True(forwardSchedule[i] < forwardSchedule[i + 1]);

        var rfLatents = (float[])clean.Clone();
        DiffusionGgufPipeline.RunRfInversionTrajectory(
            rfLatents,
            noise,
            forwardSchedule,
            eta: 0.7f,
            (_, _, _, modelVel) =>
            {
                for (int i = 0; i < latentSize; i++) modelVel[i] = noise[i] - clean[i];
            });

        // Forward controlled ODE should arrive at target noise x_1 = noise
        for (int i = 0; i < latentSize; i++)
            Assert.True(MathF.Abs(rfLatents[i] - noise[i]) < 1e-3f, $"RF-Inversion x_1 mismatch at {i}: {rfLatents[i]} vs {noise[i]}");

        // Reverse ODE along the exact reversed schedule should recover clean x_0
        var reverseSchedule = new float[forwardSchedule.Length];
        for (int i = 0; i < forwardSchedule.Length; i++)
            reverseSchedule[i] = forwardSchedule[forwardSchedule.Length - 1 - i];

        DiffusionGgufPipeline.RunDenoisingTrajectory(
            rfLatents,
            reverseSchedule,
            FlowSolverKind.Heun,
            (_, _, _, _, outVel) =>
            {
                for (int i = 0; i < latentSize; i++) outVel[i] = noise[i] - clean[i];
            },
            ReadOnlySpan<float>.Empty,
            ReadOnlySpan<float>.Empty,
            ReadOnlySpan<float>.Empty,
            channels,
            spatial);

        for (int i = 0; i < latentSize; i++)
            Assert.True(MathF.Abs(rfLatents[i] - clean[i]) < 1e-3f, $"RF-Inversion roundtrip mismatch at {i}");
    }
}
