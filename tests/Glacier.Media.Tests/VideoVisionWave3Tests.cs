namespace Glacier.Media.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Media.Image;
using Glacier.Media.Video;
using Glacier.Media.Vision;
using Xunit;
using Xunit.Abstractions;

public sealed class VideoVisionWave3Tests
{
    private readonly ITestOutputHelper _output;

    public VideoVisionWave3Tests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static byte[] MakePhotographicFrame(int width, int height, float phaseShift = 0f, float hueShift = 0f)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            float ny = (float)y / Math.Max(1, height - 1);
            for (int x = 0; x < width; x++)
            {
                float nx = (float)x / Math.Max(1, width - 1);
                float sx = nx + phaseShift;
                float r = 0.50f + 0.38f * MathF.Sin(sx * MathF.PI * 2.0f + hueShift) * MathF.Cos(ny * MathF.PI * 1.1f);
                float g = 0.48f + 0.36f * MathF.Cos(ny * MathF.PI * 1.4f + sx * 2.1f - hueShift * 0.4f);
                float b = 0.25f + 0.58f * (1.0f - ny) + 0.12f * MathF.Sin((sx + ny) * 4.2f + hueShift);
                int o = (y * width + x) * 3;
                rgb[o + 0] = (byte)Math.Clamp((int)MathF.Round(r * 255f), 0, 255);
                rgb[o + 1] = (byte)Math.Clamp((int)MathF.Round(g * 255f), 0, 255);
                rgb[o + 2] = (byte)Math.Clamp((int)MathF.Round(b * 255f), 0, 255);
            }
        }
        return rgb;
    }

    private static byte[] MakeCheckerboardFrame(int width, int height, int cellSize = 16)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                bool white = (((x / cellSize) + (y / cellSize)) & 1) == 0;
                int o = (y * width + x) * 3;
                rgb[o + 0] = white ? (byte)240 : (byte)20;
                rgb[o + 1] = white ? (byte)240 : (byte)30;
                rgb[o + 2] = white ? (byte)245 : (byte)45;
            }
        }
        return rgb;
    }

    private static double ComputePsnr(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        Assert.Equal(a.Length, b.Length);
        double mse = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            mse += d * d;
        }
        mse /= a.Length;
        if (mse <= 1e-12) return 99.0;
        return 10.0 * Math.Log10((255.0 * 255.0) / mse);
    }

    private static double ComputeCosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return dot / Math.Max(Math.Sqrt(na * nb), 1e-12);
    }

    // =========================================================================
    // 1. NeurIPS 2025 RadialAttentionMask & RadialBlockSparseAttention
    // =========================================================================

    [Fact]
    public void RadialAttentionMask_FollowsO_NLogN_SparsityAndPreservesMainDiagonalAndSink()
    {
        const int hw = 64;
        const int blockSize = 16; // 4 spatial blocks per frame
        int[] frameCounts = [8, 16, 32, 64, 128];
        float prevDensity = 1.01f;

        foreach (int t in frameCounts)
        {
            var mask = RadialAttentionMask.Create(t, hw, blockSize, includeAttentionSink: true, fullTemporalWindow: 0);
            int blocksPerFrame = hw / blockSize;
            Assert.Equal(t * blocksPerFrame, mask.NumQueryBlocks);
            Assert.Equal(t * blocksPerFrame, mask.NumKeyBlocks);

            // 1. Strict O(N log N) density decay as T doubles
            Assert.True(mask.Density < prevDensity,
                $"Expected Radial Attention density to monotonically decrease with T: T={t} had {mask.Density:F4} >= prev {prevDensity:F4}");
            prevDensity = mask.Density;

            // Active blocks / (NumBlocks * log2(T)) must remain O(1) bounded
            double normalizedNLogN = mask.TotalActiveBlocks / (mask.NumQueryBlocks * Math.Log2(t));
            Assert.True(normalizedNLogN < blocksPerFrame * 2.5,
                $"Expected O(N log N) bounded scaling at T={t}, got active/(N*log2(T))={normalizedNLogN:F2}");

            // 2. Main diagonal, full intra-frame (dt == 0), and Attention Sink (frame 0) strictly preserved
            for (int qb = 0; qb < mask.NumQueryBlocks; qb++)
            {
                Assert.True(mask.IsBlockActive(qb, qb), $"Main diagonal block ({qb},{qb}) missing at T={t}");

                int fq = qb / blocksPerFrame;
                for (int sk = 0; sk < blocksPerFrame; sk++)
                {
                    Assert.True(mask.IsBlockActive(qb, fq * blocksPerFrame + sk),
                        $"Intra-frame block missing for frame {fq} at T={t}");
                    Assert.True(mask.IsBlockActive(qb, sk),
                        $"Attention sink frame-0 block {sk} missing for qBlock={qb} at T={t}");
                }

                // CSR columns must be strictly ascending
                ReadOnlySpan<int> cols = mask.GetActiveKeyBlocks(qb);
                for (int i = 1; i < cols.Length; i++)
                    Assert.True(cols[i] > cols[i - 1], $"CSR columns not strictly sorted at qb={qb}");
            }

            _output.WriteLine(
                $"[RadialMask T={t,3}, HW={hw}, B={blockSize}] Active={mask.TotalActiveBlocks,6}/{mask.TotalBlocks,8}, " +
                $"Density={mask.Density * 100:F2}%, Sparsity={mask.Sparsity * 100:F2}%, Active/(N*log2T)={normalizedNLogN:F2}");
        }

        // Non-frame-aligned geometry check
        var nonAligned = RadialAttentionMask.Create(temporalFrames: 24, spatialTokensPerFrame: 50, blockSize: 16);
        for (int b = 0; b < nonAligned.NumQueryBlocks; b++)
            Assert.True(nonAligned.IsBlockActive(b, b));
        Assert.True(nonAligned.Density < 0.45f);
    }

    [Fact]
    public void RadialBlockSparseAttention_DenseExactnessUnder1e5_AndSpeedupAtLeast2xAtT32Hw64()
    {
        // --- Part A: Exact dense-vs-sparse parity at density = 1.0 (< 1e-5 vs ForwardDense & scalar naive softmax) ---
        const int pT = 6, pHw = 32, pN = pT * pHw, pHeads = 4, pHeadDim = 64, pHidden = pHeads * pHeadDim;
        var rng = new Random(2025);
        float[] qSmall = MakeRandomFloats(rng, pN * pHidden);
        float[] kSmall = MakeRandomFloats(rng, pN * pHidden);
        float[] vSmall = MakeRandomFloats(rng, pN * pHidden);
        float[] outSparseDense = new float[pN * pHidden];
        float[] outDense = new float[pN * pHidden];
        float[] outNaive = new float[pN * pHidden];

        var denseMask = RadialAttentionMask.CreateDense(pT, pHw, blockSize: 16);
        Assert.Equal(1.0f, denseMask.Density);

        RadialBlockSparseAttention.Forward(qSmall, kSmall, vSmall, outSparseDense, pHeads, pHeadDim, denseMask);
        RadialBlockSparseAttention.ForwardDense(qSmall, kSmall, vSmall, outDense, pN, pHeads, pHeadDim, blockSize: 16);
        NaiveScalarAttention(qSmall, kSmall, vSmall, outNaive, pN, pHeads, pHeadDim);

        float maxDiffVsDense = MaxAbsDiff(outSparseDense, outDense);
        float maxDiffVsNaive = MaxAbsDiff(outSparseDense, outNaive);
        Assert.True(maxDiffVsDense < 1e-5f, $"Sparse(density=1) vs ForwardDense maxDiff={maxDiffVsDense:E3}");
        Assert.True(maxDiffVsNaive < 1e-5f, $"Sparse(density=1) vs naive scalar softmax maxDiff={maxDiffVsNaive:E3}");

        // --- Part B: Measured >= 2x speedup at long-horizon T=32, HW=64 (N=2048) ---
        const int T = 32, HW = 64, N = T * HW, numHeads = 8, headDim = 64, hidden = numHeads * headDim, blockSize = 16;
        float[] q = MakeRandomFloats(rng, N * hidden);
        float[] k = MakeRandomFloats(rng, N * hidden);
        float[] v = MakeRandomFloats(rng, N * hidden);
        float[] denseOut = new float[N * hidden];
        float[] sparseOut = new float[N * hidden];

        var radialMask = RadialAttentionMask.Create(T, HW, blockSize, includeAttentionSink: true, fullTemporalWindow: 0);
        Assert.True(radialMask.Density < 0.30f, $"Expected Radial density < 30% at T=32 HW=64, got {radialMask.Density:P2}");

        // Warmup JIT & thread pool
        RadialBlockSparseAttention.ForwardDense(q, k, v, denseOut, N, numHeads, headDim, blockSize);
        RadialBlockSparseAttention.Forward(q, k, v, sparseOut, numHeads, headDim, radialMask);
        Assert.All(sparseOut, x => Assert.True(float.IsFinite(x)));

        const int trials = 5;
        long minDenseTicks = long.MaxValue;
        long minSparseTicks = long.MaxValue;

        for (int t = 0; t < trials; t++)
        {
            if ((t & 1) == 0)
            {
                long t0 = Stopwatch.GetTimestamp();
                RadialBlockSparseAttention.ForwardDense(q, k, v, denseOut, N, numHeads, headDim, blockSize);
                long t1 = Stopwatch.GetTimestamp();
                RadialBlockSparseAttention.Forward(q, k, v, sparseOut, numHeads, headDim, radialMask);
                long t2 = Stopwatch.GetTimestamp();

                minDenseTicks = Math.Min(minDenseTicks, t1 - t0);
                minSparseTicks = Math.Min(minSparseTicks, t2 - t1);
            }
            else
            {
                long t0 = Stopwatch.GetTimestamp();
                RadialBlockSparseAttention.Forward(q, k, v, sparseOut, numHeads, headDim, radialMask);
                long t1 = Stopwatch.GetTimestamp();
                RadialBlockSparseAttention.ForwardDense(q, k, v, denseOut, N, numHeads, headDim, blockSize);
                long t2 = Stopwatch.GetTimestamp();

                minSparseTicks = Math.Min(minSparseTicks, t1 - t0);
                minDenseTicks = Math.Min(minDenseTicks, t2 - t1);
            }
        }

        double minDenseMs = (double)minDenseTicks * 1000.0 / Stopwatch.Frequency;
        double minSparseMs = (double)minSparseTicks * 1000.0 / Stopwatch.Frequency;
        double speedup = (double)minDenseTicks / Math.Max(minSparseTicks, 1);
        _output.WriteLine(
            $"[RadialAttention T={T} HW={HW} N={N} H={numHeads} D={headDim}] " +
            $"Dense={minDenseMs:F2}ms, RadialSparse={minSparseMs:F2}ms, " +
            $"Speedup={speedup:F2}x, Density={radialMask.Density * 100:F1}%, DenseParityMaxDiff={maxDiffVsNaive:E2}");

        Assert.True(speedup >= 2.0,
            $"Expected RadialBlockSparseAttention speedup >= 2.0x over tiled FlashAttention-2 dense at T=32 HW=64, got {speedup:F2}x");
    }

    // =========================================================================
    // 2. ISO-BMFF Mp4Muxer / Mp4Reader & VideoGenerationResult Exporters
    // =========================================================================

    [Fact]
    public void Mp4Muxer_ProgressivePhotoJpegAndFragmented_RoundtripThroughMp4ReaderAndJpegDecoder_Exceeds34DbPsnr()
    {
        const int w = 128, h = 96, fps = 16;
        var frames = Enumerable.Range(0, 6)
            .Select(f => MakePhotographicFrame(w, h, phaseShift: f * 0.08f, hueShift: f * 0.25f))
            .ToList();

        // 1. Progressive fast-start MJPEG MP4 (mp4v + esds)
        byte[] mp4 = Mp4Muxer.EncodeMjpegMp4(frames, w, h, fps, quality: 92, Mp4VideoCodec.Mjpeg);
        var reader = Mp4Reader.Parse(mp4);
        Assert.Equal(new[] { "ftyp", "moov", "mdat" }, reader.TopLevelBoxes);
        Assert.Equal("isom", reader.MajorBrand);
        Assert.Equal("mp4v", reader.CodecFourCc);
        Assert.Equal("esds", reader.CodecConfigBoxType);
        Assert.Equal(w, reader.Width);
        Assert.Equal(h, reader.Height);
        Assert.Equal(fps, reader.Fps);
        Assert.Equal(frames.Count, reader.SampleCount);
        Assert.False(reader.IsFragmented);

        var decoded = reader.DecodeAllMjpegFrames();
        Assert.Equal(frames.Count, decoded.Count);
        double minPsnr = double.MaxValue;
        for (int f = 0; f < frames.Count; f++)
        {
            double psnr = ComputePsnr(frames[f], decoded[f]);
            minPsnr = Math.Min(minPsnr, psnr);
            Assert.True(psnr > 34.0, $"Progressive MP4 frame {f} PSNR {psnr:F2} dB <= 34.0 dB");
        }

        // 2. QuickTime Photo-JPEG variant (jpeg)
        byte[] qtMp4 = Mp4Muxer.EncodeMjpegMp4(frames, w, h, fps, quality: 90, Mp4VideoCodec.PhotoJpeg);
        var qtReader = Mp4Reader.Parse(qtMp4);
        Assert.Equal("jpeg", qtReader.CodecFourCc);
        Assert.Equal(frames.Count, qtReader.SampleCount);
        Assert.True(ComputePsnr(frames[0], qtReader.DecodeAllMjpegFrames()[0]) > 34.0);

        // 3. Fragmented MP4 (ftyp + moov/mvex + 3 x [moof + mdat])
        byte[] fmp4 = Mp4Muxer.EncodeFragmentedMjpegMp4(frames, w, h, fps, quality: 92, framesPerFragment: 2);
        var fReader = Mp4Reader.Parse(fmp4);
        Assert.True(fReader.IsFragmented);
        Assert.Equal(3, fReader.FragmentCount);
        Assert.Equal(frames.Count, fReader.SampleCount);
        Assert.Contains("moof", fReader.TopLevelBoxes);

        var fDecoded = fReader.DecodeAllMjpegFrames();
        Assert.Equal(frames.Count, fDecoded.Count);
        for (int f = 0; f < frames.Count; f++)
        {
            Assert.True(ComputePsnr(frames[f], fDecoded[f]) > 34.0);
        }

        _output.WriteLine(
            $"[Mp4Muxer Roundtrip 128x96x6] Progressive={mp4.Length:N0}B (minPSNR={minPsnr:F2} dB), " +
            $"Fragmented(3 moof)={fmp4.Length:N0}B, PhotoJpeg={qtMp4.Length:N0}B");
    }

    [Fact]
    public void Mp4Muxer_H264Avc1AndHevcHvc1_AnnexBPassthrough_ParsesValidBoxesAndSamples()
    {
        // Synthetic Annex-B H.264 stream: SPS (NAL 7), PPS (NAL 8), IDR slice (NAL 5), P-slice (NAL 1)
        byte[] au0 = [
            0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x1F, 0xAC, 0xD9, // SPS (type 7, High@3.1)
            0x00, 0x00, 0x00, 0x01, 0x68, 0xEE, 0x3C, 0xB0,             // PPS (type 8)
            0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x21, 0xAA, 0xBB  // IDR (type 5, 6 bytes)
        ];
        byte[] au1 = [
            0x00, 0x00, 0x01, 0x41, 0x9A, 0x24, 0x6C, 0xCC              // P-slice (type 1, 5 bytes)
        ];

        byte[] avcMp4 = Mp4Muxer.MuxH264AnnexB([au0, au1], 640, 360, fps: 30);
        var avcReader = Mp4Reader.Parse(avcMp4);
        Assert.Equal("avc1", avcReader.CodecFourCc);
        Assert.Equal("avcC", avcReader.CodecConfigBoxType);
        Assert.NotNull(avcReader.CodecConfigBox);
        Assert.Equal(640, avcReader.Width);
        Assert.Equal(360, avcReader.Height);
        Assert.Equal(30, avcReader.Fps);
        Assert.Equal(2, avcReader.SampleCount);

        var avcSamples = avcReader.ReadAllSamples();
        // Sample 0 must be 4-byte length (6) + 6-byte IDR payload
        Assert.Equal(10, avcSamples[0].Length);
        Assert.Equal(6u, BinaryPrimitives.ReadUInt32BigEndian(avcSamples[0].AsSpan(0, 4)));
        Assert.Equal((byte)0x65, avcSamples[0][4]);
        // Sample 1 must be 4-byte length (5) + 5-byte P-slice payload
        Assert.Equal(9, avcSamples[1].Length);
        Assert.Equal(5u, BinaryPrimitives.ReadUInt32BigEndian(avcSamples[1].AsSpan(0, 4)));
        Assert.Equal((byte)0x41, avcSamples[1][4]);

        // Synthetic Annex-B HEVC stream: VPS (32), SPS (33), PPS (34), IDR (19), TRAIL_R (1)
        byte[] hevc0 = [
            0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01, // VPS (type 32)
            0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x01, // SPS (type 33)
            0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xC1, 0x72, // PPS (type 34)
            0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0xAF, 0x55  // IDR_W_RADL (type 19)
        ];
        byte[] hevc1 = [
            0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0xD0, 0x77  // TRAIL_R (type 1)
        ];

        byte[] hevcMp4 = Mp4Muxer.MuxHevcAnnexB([hevc0, hevc1], 640, 360, fps: 24, fragmented: true);
        var hevcReader = Mp4Reader.Parse(hevcMp4);
        Assert.Equal("hvc1", hevcReader.CodecFourCc);
        Assert.Equal("hvcC", hevcReader.CodecConfigBoxType);
        Assert.True(hevcReader.IsFragmented);
        Assert.Equal(2, hevcReader.FragmentCount);
        Assert.Equal(2, hevcReader.SampleCount);
    }

    [Fact]
    public void VideoGenerationResult_SaveMp4_SaveMjpegAvi_SaveY4m_ExportValidContainers()
    {
        const int w = 128, h = 96, fps = 12;
        var frames = Enumerable.Range(0, 4)
            .Select(f => MakePhotographicFrame(w, h, phaseShift: f * 0.1f))
            .ToList();
        var result = new VideoGenerationResult(frames, w, h, fps, 15, "test clip", CameraMotion.PanRight);

        string tmpDir = Path.Combine(Path.GetTempPath(), $"glacier_vid_export_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            string mp4Path = Path.Combine(tmpDir, "out.mp4");
            string mp4AutoPath = Path.Combine(tmpDir, "auto.mp4");
            string mjpgAviPath = Path.Combine(tmpDir, "out_mjpg.avi");
            string y4mPath = Path.Combine(tmpDir, "out.y4m");
            string y4mAutoPath = Path.Combine(tmpDir, "auto.y4m");

            result.SaveMp4(mp4Path, quality: 92);
            result.Save(mp4AutoPath);
            result.SaveMjpegAvi(mjpgAviPath, quality: 90);
            result.SaveY4m(y4mPath);
            result.Save(y4mAutoPath);

            var mp4Reader = Mp4Reader.Open(mp4Path);
            Assert.Equal(4, mp4Reader.SampleCount);
            Assert.Equal(w, mp4Reader.Width);
            Assert.Equal(h, mp4Reader.Height);
            Assert.True(ComputePsnr(frames[0], mp4Reader.DecodeAllMjpegFrames()[0]) > 34.0);
            Assert.Equal(4, Mp4Reader.Open(mp4AutoPath).SampleCount);

            byte[] aviBytes = File.ReadAllBytes(mjpgAviPath);
            string aviAscii = Encoding.ASCII.GetString(aviBytes);
            Assert.Contains("MJPG", aviAscii);
            Assert.Contains("idx1", aviAscii);

            using (var y4mFs = File.OpenRead(y4mPath))
            using (var y4mReader = new Y4mReader(y4mFs))
            {
                var y4mDecoded = y4mReader.ReadAllFramesAsRgb();
                Assert.Equal(4, y4mDecoded.Count);
                Assert.True(ComputePsnr(frames[0], y4mDecoded[0]) > 40.0);
            }
            Assert.True(new FileInfo(y4mAutoPath).Length > 0);
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // =========================================================================
    // 3. Production GGUF GgufVisionEncoder (Synthetic Q8_0/F32 + Real mmproj)
    // =========================================================================

    [Fact]
    public void GgufVisionEncoder_SyntheticQuantizedQ8_0Gguf_EncodesAndSupportsDivPruneAndToMe()
    {
        string ggufPath = WriteSyntheticVisionGguf(
            numLayers: 2, hiddenDim: 64, numHeads: 4, ffnDim: 128, patchSize: 8, imageSize: 32, projDim: 32);
        try
        {
            using var encoder = GgufVisionEncoder.Open(ggufPath);
            Assert.False(encoder.IsGemma4Vision);
            Assert.Equal(2, encoder.NumLayers);
            Assert.Equal(64, encoder.HiddenDim);
            Assert.Equal(4, encoder.NumHeads);
            Assert.Equal(8, encoder.PatchSize);
            Assert.Equal(32, encoder.OutputDim);

            byte[] imgA = MakePhotographicFrame(32, 32, phaseShift: 0f, hueShift: 0f);
            byte[] imgB = MakeCheckerboardFrame(32, 32, cellSize: 8);

            var resA1 = encoder.EncodeImage(imgA, 32, 32);
            var resA2 = encoder.EncodeImage(imgA, 32, 32);
            var resB = encoder.EncodeImage(imgB, 32, 32);

            Assert.Equal(16, resA1.TokenCount); // (32/8)^2 = 16 patches
            Assert.Equal(32, resA1.OutputDim);
            Assert.All(resA1.Embeddings, v => Assert.True(float.IsFinite(v)));

            // Determinism & discrimination
            double sameCos = ComputeCosine(resA1.MeanPoolAndL2Normalize(), resA2.MeanPoolAndL2Normalize());
            double diffCos = ComputeCosine(resA1.MeanPoolAndL2Normalize(), resB.MeanPoolAndL2Normalize());
            Assert.True(sameCos > 0.99999, $"Expected deterministic encode cosine > 0.99999, got {sameCos}");
            Assert.True(diffCos < 0.999, $"Expected distinct images to produce distinct embeddings, got cos={diffCos}");

            // DivPrune compression (16 -> 8)
            var divRes = encoder.EncodeImage(imgA, 32, 32, 3, new GgufVisionEncodeOptions
            {
                CompressionMode = VisionTokenCompressionMode.DivPrune,
                KeepRatio = 0.5f
            });
            Assert.Equal(16, divRes.OriginalTokenCount);
            Assert.Equal(8, divRes.TokenCount);
            Assert.NotNull(divRes.SelectedTokenIndices);
            Assert.Equal(8, divRes.SelectedTokenIndices!.Length);

            // ToMe compression (16 -> 8, exact mass conservation = 16.0)
            var tomeRes = encoder.EncodeImage(imgA, 32, 32, 3, new GgufVisionEncodeOptions
            {
                CompressionMode = VisionTokenCompressionMode.ToMe,
                KeepRatio = 0.5f
            });
            Assert.Equal(8, tomeRes.TokenCount);
            Assert.NotNull(tomeRes.TokenMasses);
            Assert.InRange(tomeRes.TokenMasses!.Sum(), 15.999f, 16.001f);
        }
        finally
        {
            if (File.Exists(ggufPath)) File.Delete(ggufPath);
        }
    }

    [LocalModelFact("mmproj-embeddinggemma-2-Q8_0.gguf")]
    public void GgufVisionEncoder_RealLocalMmprojEmbeddingGemma2_EncodesDistinctImagesAndCompresses()
    {
        string mmprojPath = LocalModelFactAttribute.ResolveRequired("mmproj-embeddinggemma-2-Q8_0.gguf");
        using var encoder = GgufVisionEncoder.Open(mmprojPath);

        Assert.True(encoder.IsGemma4Vision);
        Assert.Equal("gemma4v", encoder.ProjectorType);
        Assert.Equal(16, encoder.NumLayers);
        Assert.Equal(768, encoder.HiddenDim);
        Assert.Equal(12, encoder.NumHeads);
        Assert.Equal(64, encoder.HeadDim);
        Assert.Equal(3072, encoder.FfnDim);
        Assert.Equal(16, encoder.PatchSize);
        Assert.Equal(3, encoder.SpatialPoolKernel);
        Assert.Equal(512, encoder.OutputDim);

        // 144x144 -> 9x9=81 patches -> 3x3 pool -> 9 soft tokens of 512 dims
        byte[] imgSunset = MakePhotographicFrame(144, 144, phaseShift: 0.0f, hueShift: 0.0f);
        byte[] imgOcean = MakePhotographicFrame(144, 144, phaseShift: 0.5f, hueShift: 2.2f);
        byte[] imgChecker = MakeCheckerboardFrame(144, 144, cellSize: 16);

        var opts = new GgufVisionEncodeOptions { TargetWidth = 144, TargetHeight = 144 };

        var sw = Stopwatch.StartNew();
        var resSunset1 = encoder.EncodeImage(imgSunset, 144, 144, 3, opts);
        sw.Stop();
        var resSunset2 = encoder.EncodeImage(imgSunset, 144, 144, 3, opts);
        var resOcean = encoder.EncodeImage(imgOcean, 144, 144, 3, opts);
        var resChecker = encoder.EncodeImage(imgChecker, 144, 144, 3, opts);

        Assert.Equal(9, resSunset1.TokenCount);
        Assert.Equal(512, resSunset1.OutputDim);
        Assert.Equal(9 * 512, resSunset1.Embeddings.Length);
        Assert.All(resSunset1.Embeddings, v => Assert.True(float.IsFinite(v)));

        float[] embSunset1 = resSunset1.MeanPoolAndL2Normalize();
        float[] embSunset2 = resSunset2.MeanPoolAndL2Normalize();
        float[] embOcean = resOcean.MeanPoolAndL2Normalize();
        float[] embChecker = resChecker.MeanPoolAndL2Normalize();

        double selfCos = ComputeCosine(embSunset1, embSunset2);
        double sunsetOceanCos = ComputeCosine(embSunset1, embOcean);
        double sunsetCheckerCos = ComputeCosine(embSunset1, embChecker);

        Assert.True(selfCos > 0.99999, $"Expected bit-consistent self cosine > 0.99999, got {selfCos:F6}");
        Assert.True(sunsetOceanCos < 0.995, $"Expected sunset vs ocean embeddings to differ, got cos={sunsetOceanCos:F4}");
        Assert.True(sunsetCheckerCos < 0.995, $"Expected sunset vs checkerboard embeddings to differ, got cos={sunsetCheckerCos:F4}");

        // DivPrune & ToMe compression directly on real Gemma4v visual soft tokens (9 -> 4)
        var divRes = encoder.EncodeImage(imgSunset, 144, 144, 3, opts with
        {
            CompressionMode = VisionTokenCompressionMode.DivPrune,
            MaxOutputTokens = 4
        });
        Assert.Equal(9, divRes.OriginalTokenCount);
        Assert.Equal(4, divRes.TokenCount);
        Assert.Equal(4, divRes.SelectedTokenIndices!.Length);

        var tomeRes = encoder.EncodeImage(imgSunset, 144, 144, 3, opts with
        {
            CompressionMode = VisionTokenCompressionMode.ToMe,
            MaxOutputTokens = 4
        });
        Assert.Equal(4, tomeRes.TokenCount);
        Assert.InRange(tomeRes.TokenMasses!.Sum(), 8.999f, 9.001f);

        _output.WriteLine(
            $"[GgufVisionEncoder Real mmproj-embeddinggemma-2-Q8_0.gguf 144x144] " +
            $"Encode={sw.ElapsedMilliseconds}ms (81 patches -> 9x512 tokens), " +
            $"SelfCos={selfCos:F6}, SunsetVsOcean={sunsetOceanCos:F4}, SunsetVsChecker={sunsetCheckerCos:F4}, " +
            $"DivPrune=9->{divRes.TokenCount}, ToMeMass={tomeRes.TokenMasses!.Sum():F1}");
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static float[] MakeRandomFloats(Random rng, int count)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++) arr[i] = (float)(rng.NextDouble() * 1.6 - 0.8);
        return arr;
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > max) max = d;
        }
        return max;
    }

    private static void NaiveScalarAttention(
        float[] q, float[] k, float[] v, float[] output, int seqLen, int numHeads, int headDim)
    {
        int hidden = numHeads * headDim;
        float scale = 1.0f / MathF.Sqrt(headDim);
        var scores = new float[seqLen];

        for (int h = 0; h < numHeads; h++)
        {
            for (int i = 0; i < seqLen; i++)
            {
                float maxS = float.NegativeInfinity;
                for (int j = 0; j < seqLen; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < headDim; d++)
                        dot += (double)q[i * hidden + h * headDim + d] * k[j * hidden + h * headDim + d];
                    float s = (float)(dot * scale);
                    scores[j] = s;
                    if (s > maxS) maxS = s;
                }

                double sumExp = 0;
                for (int j = 0; j < seqLen; j++)
                {
                    float e = MathF.Exp(scores[j] - maxS);
                    scores[j] = e;
                    sumExp += e;
                }

                float invSum = (float)(1.0 / sumExp);
                for (int d = 0; d < headDim; d++)
                {
                    double acc = 0;
                    for (int j = 0; j < seqLen; j++)
                        acc += scores[j] * v[j * hidden + h * headDim + d];
                    output[i * hidden + h * headDim + d] = (float)(acc * invSum);
                }
            }
        }
    }

    private static byte[] QuantizeToQ8_0(float[] data, int nCols, int nRows)
    {
        int blocksPerRow = nCols / 32;
        byte[] dst = new byte[nRows * blocksPerRow * 34];
        int pos = 0;
        for (int r = 0; r < nRows; r++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int baseIdx = r * nCols + b * 32;
                float maxAbs = 0f;
                for (int i = 0; i < 32; i++)
                    maxAbs = MathF.Max(maxAbs, MathF.Abs(data[baseIdx + i]));

                float scale = maxAbs / 127.0f;
                Half hScale = (Half)scale;
                float effScale = (float)hScale;
                float invScale = effScale > 0f ? 1.0f / effScale : 0f;

                BinaryPrimitives.WriteUInt16LittleEndian(dst.AsSpan(pos, 2), BitConverter.HalfToUInt16Bits(hScale));
                pos += 2;
                for (int i = 0; i < 32; i++)
                {
                    int q = Math.Clamp((int)MathF.Round(data[baseIdx + i] * invScale), -127, 127);
                    dst[pos++] = unchecked((byte)(sbyte)q);
                }
            }
        }
        return dst;
    }

    private static string WriteSyntheticVisionGguf(
        int numLayers, int hiddenDim, int numHeads, int ffnDim, int patchSize, int imageSize, int projDim)
    {
        var rng = new Random(9001);
        int patchDim = patchSize * patchSize * 3;
        int gridSide = imageSize / patchSize;
        int numPatches = gridSide * gridSide;

        var tensors = new List<(string Name, ulong[] Dims, uint Type, byte[] Payload)>();

        void AddF32(string name, ulong[] dims, float[] data)
        {
            byte[] buf = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, buf, 0, buf.Length);
            tensors.Add((name, dims, 0u, buf)); // GgufType.F32 = 0
        }

        void AddQ8(string name, int nCols, int nRows, float scale)
        {
            var data = new float[nCols * nRows];
            for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            tensors.Add((name, [(ulong)nCols, (ulong)nRows], 8u, QuantizeToQ8_0(data, nCols, nRows))); // GgufType.Q8_0 = 8
        }

        float[] MakeNormW(int len) => Enumerable.Repeat(1.0f, len).ToArray();
        float[] MakeZeros(int len) => new float[len];

        // Patch embedding [patchSize, patchSize, 3, hiddenDim] (F32)
        float[] pe = new float[patchDim * hiddenDim];
        for (int i = 0; i < pe.Length; i++) pe[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.1f;
        AddF32("v.patch_embd.weight", [(ulong)patchSize, (ulong)patchSize, 3UL, (ulong)hiddenDim], pe);

        // 1D position embedding [hiddenDim, numPatches] (F32)
        float[] pos = new float[hiddenDim * numPatches];
        for (int i = 0; i < pos.Length; i++) pos[i] = (float)Math.Sin(i * 0.13) * 0.05f;
        AddF32("v.position_embd.weight", [(ulong)hiddenDim, (ulong)numPatches], pos);

        for (int l = 0; l < numLayers; l++)
        {
            string p = $"v.blk.{l}.";
            AddF32(p + "ln1.weight", [(ulong)hiddenDim], MakeNormW(hiddenDim));
            AddF32(p + "ln1.bias", [(ulong)hiddenDim], MakeZeros(hiddenDim));
            AddQ8(p + "attn_q.weight", hiddenDim, hiddenDim, 0.12f);
            AddQ8(p + "attn_k.weight", hiddenDim, hiddenDim, 0.12f);
            AddQ8(p + "attn_v.weight", hiddenDim, hiddenDim, 0.12f);
            AddQ8(p + "attn_out.weight", hiddenDim, hiddenDim, 0.12f);
            AddF32(p + "ln2.weight", [(ulong)hiddenDim], MakeNormW(hiddenDim));
            AddF32(p + "ln2.bias", [(ulong)hiddenDim], MakeZeros(hiddenDim));
            AddQ8(p + "ffn_up.weight", hiddenDim, ffnDim, 0.10f);
            AddQ8(p + "ffn_down.weight", ffnDim, hiddenDim, 0.10f);
        }

        AddF32("v.post_ln.weight", [(ulong)hiddenDim], MakeNormW(hiddenDim));
        AddF32("v.post_ln.bias", [(ulong)hiddenDim], MakeZeros(hiddenDim));
        AddQ8("mm.0.weight", hiddenDim, projDim, 0.15f);

        // Metadata KV pairs
        var meta = new List<(string Key, uint Type, object Value)>
        {
            ("general.architecture", 8u, "clip"),
            ("clip.vision.projector_type", 8u, "mlp"),
            ("clip.vision.block_count", 4u, (uint)numLayers),
            ("clip.vision.embedding_length", 4u, (uint)hiddenDim),
            ("clip.vision.attention.head_count", 4u, (uint)numHeads),
            ("clip.vision.feed_forward_length", 4u, (uint)ffnDim),
            ("clip.vision.patch_size", 4u, (uint)patchSize),
            ("clip.vision.image_size", 4u, (uint)imageSize),
            ("clip.vision.projection_dim", 4u, (uint)projDim)
        };

        string path = Path.Combine(Path.GetTempPath(), $"glacier_synth_mmproj_{Guid.NewGuid():N}.gguf");
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        bw.Write(0x46554747u);         // 'GGUF'
        bw.Write(3u);                  // Version 3
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)meta.Count);

        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        foreach (var (k, t, val) in meta)
        {
            WriteStr(bw, k);
            bw.Write(t);
            if (t == 8u) WriteStr(bw, (string)val);
            else bw.Write((uint)val);
        }

        // Compute 32-byte aligned offsets within tensor data section
        ulong curOffset = 0;
        var offsets = new ulong[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            offsets[i] = curOffset;
            ulong len = (ulong)tensors[i].Payload.Length;
            curOffset += (len + 31UL) & ~31UL;
        }

        for (int i = 0; i < tensors.Count; i++)
        {
            var (name, dims, type, _) = tensors[i];
            WriteStr(bw, name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write(type);
            bw.Write(offsets[i]);
        }

        // Align tensor data start to 32 bytes
        bw.Flush();
        long pad = (32 - (fs.Position % 32)) % 32;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);

        // Write aligned tensor payloads
        for (int i = 0; i < tensors.Count; i++)
        {
            byte[] payload = tensors[i].Payload;
            bw.Write(payload);
            int tailPad = (int)(((ulong)payload.Length + 31UL) & ~31UL) - payload.Length;
            for (int p = 0; p < tailPad; p++) bw.Write((byte)0);
        }

        return path;
    }
}
