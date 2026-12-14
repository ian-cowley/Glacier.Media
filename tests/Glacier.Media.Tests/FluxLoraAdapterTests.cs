namespace Glacier.Media.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Media.Image.Flux;
using Xunit;
using Xunit.Abstractions;

[Collection("SequentialGpu")]
public unsafe sealed class FluxLoraAdapterTests
{
    private readonly ITestOutputHelper _output;

    public FluxLoraAdapterTests(ITestOutputHelper output) => _output = output;

    private static float[] MakeRandomArray(int count, int seed, float scale = 0.25f)
    {
        var rng = new Random(seed);
        var arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = ((float)rng.NextDouble() * 2f - 1f) * scale;
        return arr;
    }

    private static void WriteLoraSafetensors(
        string path,
        IReadOnlyList<(string Name, long[] Shape, float[] Data, string Dtype)> tensors)
    {
        static byte[] Encode(float[] data, string dtype)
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

        var encoded = new List<(string Name, long[] Shape, string Dtype, byte[] Raw)>(tensors.Count);
        foreach (var t in tensors)
            encoded.Add((t.Name, t.Shape, t.Dtype, Encode(t.Data, t.Dtype)));

        using var headerMs = new MemoryStream(2048);
        using (var writer = new Utf8JsonWriter(headerMs))
        {
            writer.WriteStartObject();
            ulong offset = 0;
            foreach (var (name, shape, dtype, raw) in encoded)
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
        foreach (var (_, _, _, raw) in encoded)
            fs.Write(raw);
    }

    private static float[] ComputeFusedLinearReference(
        float[] xBatch,
        float[] baseWeight,
        float[] bias,
        int inDim,
        int outDim,
        int batchSize,
        IReadOnlyList<(float[] Down, float[] Up, int Rank, int SliceOut, int OutOffset, float EffScale)> loras)
    {
        // Build explicit fused FP32 weight matrix: W_fused = W_base + sum_k effScale_k * B_k * A_k
        var wFused = (float[])baseWeight.Clone();
        foreach (var (down, up, rank, sliceOut, outOffset, effScale) in loras)
        {
            for (int r = 0; r < sliceOut; r++)
            {
                int dstRow = (outOffset + r) * inDim;
                for (int c = 0; c < inDim; c++)
                {
                    double acc = 0.0;
                    for (int k = 0; k < rank; k++)
                        acc += (double)up[r * rank + k] * down[k * inDim + c];
                    wFused[dstRow + c] += (float)(effScale * acc);
                }
            }
        }

        var y = new float[batchSize * outDim];
        for (int b = 0; b < batchSize; b++)
        {
            for (int o = 0; o < outDim; o++)
            {
                double sum = bias[o];
                for (int c = 0; c < inDim; c++)
                    sum += (double)xBatch[b * inDim + c] * wFused[o * inDim + c];
                y[b * outDim + o] = (float)sum;
            }
        }
        return y;
    }

    private static (float MaxAbsErr, float MaxRelErr) ComputeErrors(ReadOnlySpan<float> reference, ReadOnlySpan<float> actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        float maxAbs = 0f;
        float maxRef = 0f;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"Non-finite value at index {i}");
            maxAbs = MathF.Max(maxAbs, MathF.Abs(reference[i] - actual[i]));
            maxRef = MathF.Max(maxRef, MathF.Abs(reference[i]));
        }
        float maxRel = maxAbs / MathF.Max(maxRef, 1e-6f);
        return (maxAbs, maxRel);
    }

    [Fact]
    public void FluxLoraAdapter_KohyaAndDiffusersSafetensors_F32_F16_BF16_NormalizationAndParity()
    {
        string pKohyaF32 = Path.Combine(Path.GetTempPath(), $"glacier_lora_kohya_f32_{Guid.NewGuid():N}.safetensors");
        string pKohyaF16 = Path.Combine(Path.GetTempPath(), $"glacier_lora_kohya_f16_{Guid.NewGuid():N}.safetensors");
        string pDiffBf16 = Path.Combine(Path.GetTempPath(), $"glacier_lora_diff_bf16_{Guid.NewGuid():N}.safetensors");
        try
        {
            const int inDim = 64, qkvOut = 192, headDimOut = 64, rank = 8;
            float[] downQkv = MakeRandomArray(rank * inDim, seed: 101);
            float[] upQkv = MakeRandomArray(qkvOut * rank, seed: 102);
            float[] downLin1 = MakeRandomArray(rank * inDim, seed: 103);
            float[] upLin1 = MakeRandomArray(256 * rank, seed: 104);

            var kohyaTensorsF32 = new List<(string, long[], float[], string)>
            {
                ("lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", [rank, inDim], downQkv, "F32"),
                ("lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight", [qkvOut, rank], upQkv, "F32"),
                ("lora_unet_double_blocks_0_img_attn_qkv.alpha", [1], [12.0f], "F32"),
                ("lora_unet_single_blocks_3_linear1.lora_down.weight", [rank, inDim], downLin1, "F32"),
                ("lora_unet_single_blocks_3_linear1.lora_up.weight", [256, rank], upLin1, "F32"),
                ("lora_unet_single_blocks_3_linear1.alpha", [], [16.0f], "F32")
            };
            WriteLoraSafetensors(pKohyaF32, kohyaTensorsF32);

            var kohyaTensorsF16 = new List<(string, long[], float[], string)>
            {
                ("lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", [rank, inDim], downQkv, "F16"),
                ("lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight", [qkvOut, rank], upQkv, "F16"),
                ("lora_unet_double_blocks_0_img_attn_qkv.alpha", [1], [12.0f], "F16"),
                ("lora_unet_single_blocks_3_linear1.lora_down.weight", [rank, inDim], downLin1, "F16"),
                ("lora_unet_single_blocks_3_linear1.lora_up.weight", [256, rank], upLin1, "F16"),
                ("lora_unet_single_blocks_3_linear1.alpha", [1], [16.0f], "F16")
            };
            WriteLoraSafetensors(pKohyaF16, kohyaTensorsF16);

            float[] downQ = MakeRandomArray(4 * inDim, seed: 201);
            float[] upQ = MakeRandomArray(headDimOut * 4, seed: 202);
            float[] downK = MakeRandomArray(4 * inDim, seed: 203);
            float[] upK = MakeRandomArray(headDimOut * 4, seed: 204);
            float[] downV = MakeRandomArray(4 * inDim, seed: 205);
            float[] upV = MakeRandomArray(headDimOut * 4, seed: 206);
            float[] downMlp = MakeRandomArray(4 * inDim, seed: 207);
            float[] upMlp = MakeRandomArray(128 * 4, seed: 208);

            var diffTensorsBf16 = new List<(string, long[], float[], string)>
            {
                ("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", [4, inDim], downQ, "BF16"),
                ("transformer.transformer_blocks.0.attn.to_q.lora_B.weight", [headDimOut, 4], upQ, "BF16"),
                ("transformer.transformer_blocks.0.attn.to_k.lora_A.weight", [4, inDim], downK, "BF16"),
                ("transformer.transformer_blocks.0.attn.to_k.lora_B.weight", [headDimOut, 4], upK, "BF16"),
                ("transformer.transformer_blocks.0.attn.to_v.lora_A.weight", [4, inDim], downV, "BF16"),
                ("transformer.transformer_blocks.0.attn.to_v.lora_B.weight", [headDimOut, 4], upV, "BF16"),
                ("transformer.single_transformer_blocks.3.proj_mlp.lora_A.weight", [4, inDim], downMlp, "BF16"),
                ("transformer.single_transformer_blocks.3.proj_mlp.lora_B.weight", [128, 4], upMlp, "BF16")
            };
            WriteLoraSafetensors(pDiffBf16, diffTensorsBf16);

            using var kohyaF32 = FluxLoraAdapter.Open(pKohyaF32, "kohya-f32");
            using var kohyaF16 = FluxLoraAdapter.Open(pKohyaF16, "kohya-f16");
            using var diffBf16 = FluxLoraAdapter.Open(pDiffBf16, "diff-bf16");

            Assert.Equal(2, kohyaF32.LayerCount);
            Assert.True(kohyaF32.TryGetLayers("double_blocks.0.img_attn.qkv", out var f32Qkv));
            Assert.Single(f32Qkv);
            Assert.Equal(12.0f, f32Qkv[0].Alpha);
            Assert.True(MathF.Abs(f32Qkv[0].BaseScale - 1.5f) < 1e-6f);
            Assert.True(kohyaF32.TryGetLayers("single_blocks.3.linear1", out var f32Lin1));
            Assert.Equal(16.0f, f32Lin1[0].Alpha);

            Assert.True(kohyaF16.TryGetLayers("double_blocks.0.img_attn.qkv", out var f16Qkv));
            var (f16DownErr, _) = ComputeErrors(f32Qkv[0].DownWeight.Span, f16Qkv[0].DownWeight.Span);
            var (f16UpErr, _) = ComputeErrors(f32Qkv[0].UpWeight.Span, f16Qkv[0].UpWeight.Span);
            Assert.True(f16DownErr < 5e-4f, $"F16 down weight drift too high: {f16DownErr}");
            Assert.True(f16UpErr < 5e-4f, $"F16 up weight drift too high: {f16UpErr}");

            // Diffusers split Q/K/V all normalize to canonical fused QKV with offsets [0, 64, 128]
            Assert.True(diffBf16.TryGetLayers("double_blocks.0.img_attn.qkv", out var diffQkv));
            Assert.Equal(3, diffQkv.Count);
            Assert.Equal(0, diffQkv[0].OutOffset);
            Assert.Equal(headDimOut, diffQkv[1].OutOffset);
            Assert.Equal(headDimOut * 2, diffQkv[2].OutOffset);
            Assert.Equal(4.0f, diffQkv[0].Alpha); // Default alpha == rank when omitted

            // Diffusers single_transformer_blocks.3.proj_mlp normalizes to single_blocks.3.linear1 offset 3*inDim
            Assert.True(diffBf16.TryGetLayers("single_blocks.3.linear1", out var diffMlp));
            Assert.Single(diffMlp);
            Assert.Equal(inDim * 3, diffMlp[0].OutOffset);
            var (bf16Err, _) = ComputeErrors(downQ, diffQkv[0].DownWeight.Span);
            Assert.True(bf16Err < 3e-3f, $"BF16 down weight drift too high: {bf16Err}");
        }
        finally
        {
            if (File.Exists(pKohyaF32)) File.Delete(pKohyaF32);
            if (File.Exists(pKohyaF16)) File.Delete(pKohyaF16);
            if (File.Exists(pDiffBf16)) File.Delete(pDiffBf16);
        }
    }

    [Fact]
    public void FluxLoraStack_CpuDecoupled_MatchesFusedFp32Reference_MultiLoraAndZeroStrength()
    {
        const int inDim = 64, sliceDim = 64, outDim = 192, batch = 16;
        const string targetKey = "double_blocks.0.img_attn.qkv";

        float[] x = MakeRandomArray(batch * inDim, seed: 301, scale: 0.8f);
        float[] wBase = MakeRandomArray(outDim * inDim, seed: 302, scale: 0.2f);
        float[] bias = MakeRandomArray(outDim, seed: 303, scale: 0.1f);

        // Adapter 1: Fused QKV (Kohya style, rank 8, alpha 12.0)
        float[] a1 = MakeRandomArray(8 * inDim, seed: 304, scale: 0.25f);
        float[] b1 = MakeRandomArray(outDim * 8, seed: 305, scale: 0.25f);
        using var lora1 = FluxLoraAdapter.CreateInMemory("style-a",
        [
            new FluxLoraLayer(targetKey, "lora_unet_double_blocks_0_img_attn_qkv", 8, inDim, outDim, 0, 12.0f, a1, b1)
        ]);

        // Adapter 2: Split Q/K/V (Diffusers style, rank 4, alpha 8.0)
        float[] a2q = MakeRandomArray(4 * inDim, seed: 306, scale: 0.25f);
        float[] b2q = MakeRandomArray(sliceDim * 4, seed: 307, scale: 0.25f);
        float[] a2k = MakeRandomArray(4 * inDim, seed: 308, scale: 0.25f);
        float[] b2k = MakeRandomArray(sliceDim * 4, seed: 309, scale: 0.25f);
        float[] a2v = MakeRandomArray(4 * inDim, seed: 310, scale: 0.25f);
        float[] b2v = MakeRandomArray(sliceDim * 4, seed: 311, scale: 0.25f);
        using var lora2 = FluxLoraAdapter.CreateInMemory("detail-b",
        [
            new FluxLoraLayer(targetKey, "transformer_blocks.0.attn.to_q", 4, inDim, sliceDim, 0, 8.0f, a2q, b2q),
            new FluxLoraLayer(targetKey, "transformer_blocks.0.attn.to_k", 4, inDim, sliceDim, sliceDim, 8.0f, a2k, b2k),
            new FluxLoraLayer(targetKey, "transformer_blocks.0.attn.to_v", 4, inDim, sliceDim, sliceDim * 2, 8.0f, a2v, b2v)
        ]);

        // Base output: Y_base = X * W_base^T + bias
        var yBase = new float[batch * outDim];
        fixed (float* pX = x, pW = wBase, pB = bias, pY = yBase)
        {
            QuantKernels.SgemmNT(pX, pW, pY, batch, outDim, inDim, pB, accumulate: false);
        }

        using var stack = new FluxLoraStack();
        stack.Add(lora1, strength: 0.75f);
        stack.Add(lora2, strength: 1.25f);

        // 1. Stacked multi-LoRA decoupled vs fused FP32 reference (< 1e-5)
        var yDecoupled = (float[])yBase.Clone();
        stack.ApplyToCpu(targetKey, x, yDecoupled, inDim, outDim, batch);

        float[] yFusedRef = ComputeFusedLinearReference(x, wBase, bias, inDim, outDim, batch,
        [
            (a1, b1, 8, outDim, 0, (12.0f / 8.0f) * 0.75f),
            (a2q, b2q, 4, sliceDim, 0, (8.0f / 4.0f) * 1.25f),
            (a2k, b2k, 4, sliceDim, sliceDim, (8.0f / 4.0f) * 1.25f),
            (a2v, b2v, 4, sliceDim, sliceDim * 2, (8.0f / 4.0f) * 1.25f)
        ]);

        var (maxAbs1, maxRel1) = ComputeErrors(yFusedRef, yDecoupled);
        _output.WriteLine($"[CPU Multi-LoRA] MaxAbsErr={maxAbs1:E3}, MaxRelErr={maxRel1:E3}");
        Assert.True(maxAbs1 < 1e-5f, $"CPU decoupled LoRA error {maxAbs1:E3} >= 1e-5.");

        // 2. Dynamic zero-strength identity (exact 0.0f difference from base output)
        Assert.True(stack.SetStrength(0, 0.0f));
        Assert.True(stack.SetStrength("detail-b", 0.0f));
        Assert.False(stack.HasTarget(targetKey));

        var yZero = (float[])yBase.Clone();
        stack.ApplyToCpu(targetKey, x, yZero, inDim, outDim, batch);
        var (zeroErr, _) = ComputeErrors(yBase, yZero);
        Assert.Equal(0.0f, zeroErr);

        // 3. Dynamic negative/positive strength update parity
        Assert.True(stack.SetStrength(0, -0.5f));
        Assert.True(stack.SetStrength(1, 0.4f));
        Assert.True(stack.HasTarget(targetKey));

        var yUpdated = (float[])yBase.Clone();
        stack.ApplyToCpu(targetKey, x, yUpdated, inDim, outDim, batch);

        float[] yUpdatedRef = ComputeFusedLinearReference(x, wBase, bias, inDim, outDim, batch,
        [
            (a1, b1, 8, outDim, 0, (12.0f / 8.0f) * -0.5f),
            (a2q, b2q, 4, sliceDim, 0, (8.0f / 4.0f) * 0.4f),
            (a2k, b2k, 4, sliceDim, sliceDim, (8.0f / 4.0f) * 0.4f),
            (a2v, b2v, 4, sliceDim, sliceDim * 2, (8.0f / 4.0f) * 0.4f)
        ]);

        var (maxAbs2, _) = ComputeErrors(yUpdatedRef, yUpdated);
        Assert.True(maxAbs2 < 1e-5f, $"Updated dynamic strength LoRA error {maxAbs2:E3} >= 1e-5.");

        // 4. Unmatched target key is a zero-cost no-op
        var yUnmatched = (float[])yBase.Clone();
        stack.ApplyToCpu("double_blocks.18.txt_mlp.2", x, yUnmatched, inDim, outDim, batch);
        Assert.Equal(0.0f, ComputeErrors(yBase, yUnmatched).MaxAbsErr);
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void FluxLoraStack_LiveGpu_CudaAndHip_MatchesCpuAndFusedReference_ZeroVramLeak()
    {
        var backends = new List<MediaDevicePreference>();
        if (MediaGpuRuntime.IsCudaAvailable) backends.Add(MediaDevicePreference.Cuda);
        if (MediaGpuRuntime.IsHipAvailable) backends.Add(MediaDevicePreference.Hip);

        if (backends.Count == 0)
        {
            _output.WriteLine("[SKIP-SOFT] Neither CUDA nor ROCm/HIP GPU available; skipping live GPU LoRA parity test.");
            return;
        }

        const int inDim = 256, sliceDim = 256, outDim = 768, batch = 32;
        const string targetKey = "double_blocks.0.img_attn.qkv";

        float[] x = MakeRandomArray(batch * inDim, seed: 401, scale: 0.5f);
        float[] wBase = MakeRandomArray(outDim * inDim, seed: 402, scale: 0.15f);
        float[] bias = MakeRandomArray(outDim, seed: 403, scale: 0.1f);

        float[] a1 = MakeRandomArray(16 * inDim, seed: 404, scale: 0.15f);
        float[] b1 = MakeRandomArray(outDim * 16, seed: 405, scale: 0.15f);
        float[] a2q = MakeRandomArray(8 * inDim, seed: 406, scale: 0.15f);
        float[] b2q = MakeRandomArray(sliceDim * 8, seed: 407, scale: 0.15f);
        float[] a2v = MakeRandomArray(8 * inDim, seed: 408, scale: 0.15f);
        float[] b2v = MakeRandomArray(sliceDim * 8, seed: 409, scale: 0.15f);

        using var lora1 = FluxLoraAdapter.CreateInMemory("gpu-kohya",
        [
            new FluxLoraLayer(targetKey, "lora_unet_double_blocks_0_img_attn_qkv", 16, inDim, outDim, 0, 16.0f, a1, b1)
        ]);
        using var lora2 = FluxLoraAdapter.CreateInMemory("gpu-diffusers",
        [
            new FluxLoraLayer(targetKey, "transformer_blocks.0.attn.to_q", 8, inDim, sliceDim, 0, 12.0f, a2q, b2q),
            new FluxLoraLayer(targetKey, "transformer_blocks.0.attn.to_v", 8, inDim, sliceDim, sliceDim * 2, 12.0f, a2v, b2v)
        ]);

        // Compute CPU baseline + decoupled reference for strength (0.8, 0.6) and updated (0.3, -0.4)
        var yBaseCpu = new float[batch * outDim];
        fixed (float* pX = x, pW = wBase, pB = bias, pY = yBaseCpu)
            QuantKernels.SgemmNT(pX, pW, pY, batch, outDim, inDim, pB, accumulate: false);

        using var stack = new FluxLoraStack();
        stack.Add(lora1, 0.8f);
        stack.Add(lora2, 0.6f);

        var yCpu1 = (float[])yBaseCpu.Clone();
        stack.ApplyToCpu(targetKey, x, yCpu1, inDim, outDim, batch);

        foreach (MediaDevicePreference pref in backends)
        {
            using MediaGpuRuntime? gpu = MediaGpuRuntime.TryAcquire(pref, deviceOrdinal: 0, shared: false);
            Assert.NotNull(gpu);
            gpu!.MakeCurrent();

            nuint xBytes = (nuint)(x.Length * sizeof(float));
            nuint wBytes = (nuint)(wBase.Length * sizeof(float));
            nuint bBytes = (nuint)(bias.Length * sizeof(float));
            nuint yBytes = (nuint)(yBaseCpu.Length * sizeof(float));

            IntPtr dX = gpu.AllocateDevice(xBytes);
            IntPtr dW = gpu.AllocateDevice(wBytes);
            IntPtr dB = gpu.AllocateDevice(bBytes);
            IntPtr dY = gpu.AllocateDevice(yBytes);

            try
            {
                fixed (float* pX = x, pW = wBase, pB = bias)
                {
                    gpu.CopyToDevice(dX, (IntPtr)pX, xBytes);
                    gpu.CopyToDevice(dW, (IntPtr)pW, wBytes);
                    gpu.CopyToDevice(dB, (IntPtr)pB, bBytes);
                }

                // Pass 1: Initial strengths (0.8, 0.6)
                stack.SetStrength(0, 0.8f);
                stack.SetStrength(1, 0.6f);

                gpu.LaunchMatMulBatch(GgufType.F32, dW, dB, dX, dY, inDim, outDim, batch);
                stack.ApplyToGpu(gpu, targetKey, dX, dY, inDim, outDim, batch);
                gpu.Synchronize();

                var yGpu1 = new float[batch * outDim];
                fixed (float* pOut = yGpu1) gpu.CopyToHost((IntPtr)pOut, dY, yBytes);

                var (abs1, rel1) = ComputeErrors(yCpu1, yGpu1);
                _output.WriteLine($"[{gpu.ActiveBackend} {gpu.DeviceName} ({gpu.ArchString})] Pass 1 Multi-LoRA: MaxAbsErr={abs1:E3}, MaxRelErr={rel1:E3}");
                Assert.True(rel1 <= 1e-3f, $"[{gpu.ActiveBackend}] Pass 1 GPU LoRA MaxRelErr={rel1:E3} > 1e-3.");

                // Pass 2: Dynamic live strength change (0.3, -0.4) -> automatic VRAM cache refresh
                stack.SetStrength(0, 0.3f);
                stack.SetStrength(1, -0.4f);

                var yCpu2 = (float[])yBaseCpu.Clone();
                stack.ApplyToCpu(targetKey, x, yCpu2, inDim, outDim, batch);

                gpu.LaunchMatMulBatch(GgufType.F32, dW, dB, dX, dY, inDim, outDim, batch);
                stack.ApplyToGpu(gpu, targetKey, dX, dY, inDim, outDim, batch);
                gpu.Synchronize();

                var yGpu2 = new float[batch * outDim];
                fixed (float* pOut = yGpu2) gpu.CopyToHost((IntPtr)pOut, dY, yBytes);

                var (abs2, rel2) = ComputeErrors(yCpu2, yGpu2);
                _output.WriteLine($"[{gpu.ActiveBackend} {gpu.DeviceName}] Pass 2 Live Strength Update: MaxAbsErr={abs2:E3}, MaxRelErr={rel2:E3}");
                Assert.True(rel2 <= 1e-3f, $"[{gpu.ActiveBackend}] Pass 2 GPU LoRA MaxRelErr={rel2:E3} > 1e-3.");

                // Pass 3: Zero-strength identity on GPU
                stack.SetStrength(0, 0.0f);
                stack.SetStrength(1, 0.0f);

                gpu.LaunchMatMulBatch(GgufType.F32, dW, dB, dX, dY, inDim, outDim, batch);
                stack.ApplyToGpu(gpu, targetKey, dX, dY, inDim, outDim, batch);
                gpu.Synchronize();

                var yGpuZero = new float[batch * outDim];
                fixed (float* pOut = yGpuZero) gpu.CopyToHost((IntPtr)pOut, dY, yBytes);

                var (_, relZero) = ComputeErrors(yBaseCpu, yGpuZero);
                Assert.True(relZero <= 1e-4f, $"[{gpu.ActiveBackend}] Zero-strength GPU identity drift: {relZero:E3}");

                // Evict LoRA VRAM cache and verify zero leaked pooled buffers
                stack.EvictGpuCache(gpu);
                Assert.Equal(0UL, gpu.BufferPool.ActiveRentedBytes);
            }
            finally
            {
                stack.EvictGpuCache(gpu);
                gpu.FreeDevice(dX);
                gpu.FreeDevice(dW);
                gpu.FreeDevice(dB);
                gpu.FreeDevice(dY);
            }
        }
    }
}
