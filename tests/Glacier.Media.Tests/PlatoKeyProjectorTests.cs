namespace Glacier.Media.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.Media.Image;
using Xunit;

public class PlatoKeyProjectorTests
{
    private static string WriteSafetensors(
        string path,
        params (string Name, string Dtype, long[] Shape, float[] Data)[] tensors)
    {
        var header = new Dictionary<string, object>();
        using var payloadMs = new MemoryStream();
        ulong offset = 0;

        foreach (var (name, dtype, shape, data) in tensors)
        {
            byte[] raw = dtype switch
            {
                "F32" => MemoryMarshal.AsBytes(data.AsSpan()).ToArray(),
                "F16" => EncodeF16(data),
                "BF16" => EncodeBf16(data),
                _ => throw new NotSupportedException(dtype)
            };

            payloadMs.Write(raw, 0, raw.Length);
            ulong end = offset + (ulong)raw.Length;
            header[name] = new
            {
                dtype,
                shape,
                data_offsets = new[] { offset, end }
            };
            offset = end;
        }

        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);
        bw.Write((ulong)headerBytes.Length);
        bw.Write(headerBytes);
        byte[] payload = payloadMs.ToArray();
        bw.Write(payload);
        return path;
    }

    private static byte[] EncodeF16(float[] data)
    {
        byte[] bytes = new byte[data.Length * 2];
        for (int i = 0; i < data.Length; i++)
        {
            ushort bits = BitConverter.HalfToUInt16Bits((Half)data[i]);
            bytes[i * 2] = (byte)(bits & 0xFF);
            bytes[i * 2 + 1] = (byte)(bits >> 8);
        }
        return bytes;
    }

    private static byte[] EncodeBf16(float[] data)
    {
        byte[] bytes = new byte[data.Length * 2];
        for (int i = 0; i < data.Length; i++)
        {
            uint f32Bits = BitConverter.SingleToUInt32Bits(data[i]);
            ushort bf16 = (ushort)(f32Bits >> 16);
            bytes[i * 2] = (byte)(bf16 & 0xFF);
            bytes[i * 2 + 1] = (byte)(bf16 >> 8);
        }
        return bytes;
    }

    [Theory]
    [InlineData("F32", 1e-5f)]
    [InlineData("F16", 1e-2f)]
    [InlineData("BF16", 2e-2f)]
    public void OpenAndProject_MatchesDoublePrecisionReference_AcrossDtypes(string dtype, float tol)
    {
        const int srcDim = 16;
        const int dstDim = 8;
        const int tokens = 3;

        var rng = new Random(42);
        float[] weight = new float[dstDim * srcDim];
        float[] bias = new float[dstDim];
        float[] inMean = new float[srcDim];
        float[] outMean = new float[dstDim];
        float[] src = new float[tokens * srcDim];
        float scale = 1.25f;

        for (int i = 0; i < weight.Length; i++) weight[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        for (int i = 0; i < inMean.Length; i++) inMean[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
        for (int i = 0; i < outMean.Length; i++) outMean[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
        for (int i = 0; i < src.Length; i++) src[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        string tempPath = Path.Combine(Path.GetTempPath(), $"plato_key_{dtype}_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSafetensors(
                tempPath,
                ("weight", dtype, [dstDim, srcDim], weight),
                ("bias", dtype, [dstDim], bias),
                ("in_mean", dtype, [srcDim], inMean),
                ("out_mean", dtype, [dstDim], outMean),
                ("scale", "F32", [1], [scale]));

            using var projector = PlatoKeyProjector.Open(tempPath);
            Assert.Equal(srcDim, projector.SourceDim);
            Assert.Equal(dstDim, projector.TargetDim);
            Assert.Equal(1, projector.LayerCount);

            float[] actual = new float[tokens * dstDim];
            projector.Project(src, actual, tokens);

            for (int t = 0; t < tokens; t++)
            {
                for (int o = 0; o < dstDim; o++)
                {
                    double acc = 0.0;
                    for (int i = 0; i < srcDim; i++)
                    {
                        acc += (double)weight[o * srcDim + i] * (src[t * srcDim + i] - inMean[i]);
                    }
                    double expected = acc * scale + bias[o] + outMean[o];
                    Assert.True(
                        Math.Abs(expected - actual[t * dstDim + o]) <= tol,
                        $"Mismatch at token={t}, out={o}: expected={expected}, actual={actual[t * dstDim + o]}");
                }
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public void ProjectMultiLayer_SumsPerLayerProjectionsAccurately()
    {
        const int srcDim = 8;
        const int dstDim = 4;
        const int tokens = 2;

        float[] w0 = new float[dstDim * srcDim];
        float[] w1 = new float[dstDim * srcDim];
        for (int o = 0; o < dstDim; o++)
        {
            w0[o * srcDim + o] = 1.0f;
            w1[o * srcDim + (o + 4)] = 0.5f;
        }

        string tempPath = Path.Combine(Path.GetTempPath(), $"plato_multilayer_{Guid.NewGuid():N}.safetensors");
        try
        {
            WriteSafetensors(
                tempPath,
                ("layer_0.weight", "F32", [dstDim, srcDim], w0),
                ("layer_1.weight", "F32", [dstDim, srcDim], w1));

            using var projector = PlatoKeyProjector.Open(tempPath);
            Assert.Equal(2, projector.LayerCount);

            float[] l0 =
            [
                1f, 2f, 3f, 4f, 0f, 0f, 0f, 0f,
                5f, 6f, 7f, 8f, 0f, 0f, 0f, 0f
            ];
            float[] l1 =
            [
                0f, 0f, 0f, 0f, 2f, 4f, 6f, 8f,
                0f, 0f, 0f, 0f, 10f, 12f, 14f, 16f
            ];

            float[] dst = new float[tokens * dstDim];
            ReadOnlyMemory<float>[] layers = [l0, l1];
            projector.ProjectMultiLayer(layers, dst, tokens);

            Assert.Equal([2f, 4f, 6f, 8f, 10f, 12f, 14f, 16f], dst);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public void PlatoKeyCalibrator_FitRidge_RecoversKnownLinearTransform()
    {
        const int samples = 48;
        const int srcDim = 6;
        const int dstDim = 4;

        var rng = new Random(123);
        float[] trueW = new float[dstDim * srcDim];
        float[] trueBias = [0.5f, -0.3f, 0.8f, -0.1f];
        for (int i = 0; i < trueW.Length; i++) trueW[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        float[] x = new float[samples * srcDim];
        float[] y = new float[samples * dstDim];
        for (int n = 0; n < samples; n++)
        {
            for (int i = 0; i < srcDim; i++) x[n * srcDim + i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            for (int o = 0; o < dstDim; o++)
            {
                float acc = trueBias[o];
                for (int i = 0; i < srcDim; i++) acc += trueW[o * srcDim + i] * x[n * srcDim + i];
                y[n * dstDim + o] = acc;
            }
        }

        using var fitted = PlatoKeyCalibrator.FitRidge(x, y, samples, srcDim, dstDim, lambda: 1e-5f, center: true);
        float[] predicted = new float[samples * dstDim];
        fitted.Project(x, predicted, samples);

        double mse = 0.0;
        for (int i = 0; i < predicted.Length; i++)
        {
            double diff = y[i] - predicted[i];
            mse += diff * diff;
        }
        mse /= predicted.Length;
        Assert.True(mse < 1e-4, $"Expected reconstruction MSE < 1e-4, got {mse}");
    }

    [Fact]
    public void Project_ValidatesShapesAndDisposedState()
    {
        using var projector = new PlatoKeyProjector(4, 2, new float[8]);
        Assert.Throws<ArgumentException>(() => projector.Project(new float[3], new float[2], tokenCount: 1));
        Assert.Throws<ArgumentException>(() => projector.Project(new float[4], new float[1], tokenCount: 1));

        projector.Dispose();
        Assert.Throws<ObjectDisposedException>(() => projector.Project(new float[4], new float[2], tokenCount: 1));
    }
}
