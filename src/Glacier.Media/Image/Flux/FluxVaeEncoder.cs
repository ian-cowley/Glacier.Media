namespace Glacier.Media.Image.Flux;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Quant;

/// <summary>
/// Pure C# .NET 10 Neural Variational Autoencoder (VAE) Encoder for FLUX.1.
/// Encodes 24-bit RGB images (or normalized planar FP32 tensors in <c>[-1, 1]</c>) into
/// 16-channel FLUX latent fields using the official 106-tensor <c>encoder.*</c> ResNet + Self-Attention
/// architecture from <c>ae.safetensors</c> (<c>F32</c>/<c>F16</c>/<c>BF16</c>).
/// Uses cache-blocked AVX-512/AVX2 <see cref="QuantKernels.SgemmNT"/>, pooled ping-pong activations,
/// BFL asymmetric stride-2 downsampling (<c>pad=(0,1,0,1)</c>), and seamless <see cref="SpatialTileBlender"/>
/// raised-cosine tiled encoding for high-resolution inputs.
/// </summary>
public unsafe sealed class FluxVaeEncoder : IDisposable
{
    /// <summary>Official Black Forest Labs FLUX.1 VAE latent scale factor.</summary>
    public const float ScaleFactor = FluxVaeDecoder.ScaleFactor; // 0.3611f

    /// <summary>Official Black Forest Labs FLUX.1 VAE latent shift factor.</summary>
    public const float ShiftFactor = FluxVaeDecoder.ShiftFactor; // 0.1159f

    /// <summary>Spatial downsampling factor (3 stride-2 downsampling stages -> 8x).</summary>
    public const int SpatialDownsampleFactor = 8;

    private readonly SafetensorsFile _weights;
    private readonly bool _ownsWeights;
    private readonly object _weightCacheLock = new();
    private readonly Dictionary<string, nint> _decodedWeightPtrs = new(StringComparer.Ordinal);
    private readonly StageTopology[] _downStages;
    private readonly int _baseChannels;
    private readonly int _midChannels;
    private readonly int _latentChannels;
    private readonly int _convOutChannels;
    private bool _disposed;

    private readonly record struct StageTopology(
        int StageIndex,
        int InChannels,
        int OutChannels,
        int BlockCount,
        bool HasDownsample);

    public int BaseChannels => _baseChannels;
    public int MidChannels => _midChannels;
    public int LatentChannels => _latentChannels;
    public int DownsampleFactor { get; }

    public FluxVaeEncoder(SafetensorsFile weights, bool ownsWeights = true)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _weights = weights;
        _ownsWeights = ownsWeights;

        // Infer topology from encoder tensors (exact 128->128->256->512->512, z=16 on real ae.safetensors,
        // and also supports smaller synthetic VAE Safetensors files for deterministic CI parity tests).
        var convInInfo = RequireTensor("encoder.conv_in.weight");
        if (convInInfo.Shape.Length != 4)
            throw new InvalidDataException($"encoder.conv_in.weight must be 4D [outC, inC, 3, 3], got rank {convInInfo.Shape.Length}.");
        _baseChannels = checked((int)convInInfo.Shape[0]);

        var stages = new List<StageTopology>(4);
        int curChannels = _baseChannels;
        int downsampleCount = 0;

        for (int stage = 0; stage < 8; stage++)
        {
            string b0Conv1 = $"encoder.down.{stage}.block.0.conv1.weight";
            if (!_weights.ContainsTensor(b0Conv1))
                break;

            var b0Info = RequireTensor(b0Conv1);
            int stageOutC = checked((int)b0Info.Shape[0]);
            int stageInC = checked((int)b0Info.Shape[1]);
            if (stageInC != curChannels)
            {
                throw new InvalidDataException(
                    $"encoder.down.{stage}.block.0.conv1.weight inChannels ({stageInC}) != previous stage channels ({curChannels}).");
            }

            int blockCount = 0;
            while (_weights.ContainsTensor($"encoder.down.{stage}.block.{blockCount}.conv1.weight"))
            {
                blockCount++;
            }

            bool hasDownsample = _weights.ContainsTensor($"encoder.down.{stage}.downsample.conv.weight");
            if (hasDownsample) downsampleCount++;

            stages.Add(new StageTopology(stage, stageInC, stageOutC, blockCount, hasDownsample));
            curChannels = stageOutC;
        }

        if (stages.Count == 0)
            throw new InvalidDataException("No encoder.down.*.block.0.conv1.weight tensors found in Safetensors file.");

        _downStages = stages.ToArray();
        _midChannels = curChannels;
        DownsampleFactor = 1 << downsampleCount;

        var convOutInfo = RequireTensor("encoder.conv_out.weight");
        if (convOutInfo.Shape.Length != 4)
            throw new InvalidDataException($"encoder.conv_out.weight must be 4D [2*z, midC, 3, 3], got rank {convOutInfo.Shape.Length}.");
        _convOutChannels = checked((int)convOutInfo.Shape[0]);
        _latentChannels = _convOutChannels >= 2 && (_convOutChannels % 2 == 0)
            ? _convOutChannels / 2
            : _convOutChannels;
    }

    public static FluxVaeEncoder Open(string safetensorsPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        var sf = SafetensorsFile.Open(safetensorsPath);
        try
        {
            return new FluxVaeEncoder(sf, ownsWeights: true);
        }
        catch
        {
            sf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Encodes a 24-bit interleaved RGB image <c>[height, width, 3]</c> into FLUX latent representation
    /// <c>[LatentChannels, height / DownsampleFactor, width / DownsampleFactor]</c>, applying official BFL
    /// normalization <c>z = (mu - 0.1159) * 0.3611</c>. Automatically uses raised-cosine tiled encoding
    /// when <paramref name="height"/> or <paramref name="width"/> exceeds 512 pixels.
    /// </summary>
    public void Encode(ReadOnlySpan<byte> rgbPixels, int height, int width, Span<float> outputLatents)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDimensions(height, width, out int latentH, out int latentW);

        int requiredRgb = checked(height * width * 3);
        int requiredLatents = checked(_latentChannels * latentH * latentW);
        if (rgbPixels.Length < requiredRgb)
            throw new ArgumentException($"rgbPixels length ({rgbPixels.Length}) < height * width * 3 ({requiredRgb}).", nameof(rgbPixels));
        if (outputLatents.Length < requiredLatents)
            throw new ArgumentException($"outputLatents length ({outputLatents.Length}) < LatentChannels * latentH * latentW ({requiredLatents}).", nameof(outputLatents));

        if (latentH > 64 || latentW > 64)
        {
            EncodeTiled(rgbPixels, height, width, outputLatents, maxTilePixels: 64 * DownsampleFactor, minOverlapPixels: 8 * DownsampleFactor);
            return;
        }

        int planarLen = checked(3 * height * width);
        float[] rentedPlanar = ArrayPool<float>.Shared.Rent(planarLen);
        try
        {
            Rgb24ToNormalizedPlanar(rgbPixels, height, width, rentedPlanar.AsSpan(0, planarLen));
            EncodeSingleShotPlanar(rentedPlanar.AsSpan(0, planarLen), height, width, outputLatents);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rentedPlanar);
        }
    }

    /// <summary>
    /// Encodes a pre-normalized planar FP32 RGB image <c>[3, height, width]</c> with pixel values in <c>[-1, 1]</c>
    /// into FLUX latent space <c>[LatentChannels, height / DownsampleFactor, width / DownsampleFactor]</c>.
    /// </summary>
    public void EncodePlanarFloat(ReadOnlySpan<float> planarRgb, int height, int width, Span<float> outputLatents)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDimensions(height, width, out int latentH, out int latentW);

        int requiredPlanar = checked(3 * height * width);
        int requiredLatents = checked(_latentChannels * latentH * latentW);
        if (planarRgb.Length < requiredPlanar)
            throw new ArgumentException($"planarRgb length ({planarRgb.Length}) < 3 * height * width ({requiredPlanar}).", nameof(planarRgb));
        if (outputLatents.Length < requiredLatents)
            throw new ArgumentException($"outputLatents length ({outputLatents.Length}) < LatentChannels * latentH * latentW ({requiredLatents}).", nameof(outputLatents));

        if (latentH > 64 || latentW > 64)
        {
            EncodeTiledPlanarFloat(planarRgb, height, width, outputLatents, maxTilePixels: 64 * DownsampleFactor, minOverlapPixels: 8 * DownsampleFactor);
            return;
        }

        EncodeSingleShotPlanar(planarRgb, height, width, outputLatents);
    }

    /// <summary>
    /// Explicitly encodes a 24-bit RGB image using seamless <see cref="SpatialTileBlender"/> raised-cosine
    /// overlapping tiles to bound peak activation memory on large canvases.
    /// </summary>
    public void EncodeTiled(
        ReadOnlySpan<byte> rgbPixels,
        int height,
        int width,
        Span<float> outputLatents,
        int maxTilePixels = 512,
        int minOverlapPixels = 64)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDimensions(height, width, out int latentH, out int latentW);

        int requiredRgb = checked(height * width * 3);
        int requiredLatents = checked(_latentChannels * latentH * latentW);
        if (rgbPixels.Length < requiredRgb)
            throw new ArgumentException($"rgbPixels length ({rgbPixels.Length}) < height * width * 3 ({requiredRgb}).", nameof(rgbPixels));
        if (outputLatents.Length < requiredLatents)
            throw new ArgumentException($"outputLatents length ({outputLatents.Length}) < LatentChannels * latentH * latentW ({requiredLatents}).", nameof(outputLatents));

        int planarLen = checked(3 * height * width);
        float[] rentedPlanar = ArrayPool<float>.Shared.Rent(planarLen);
        try
        {
            Rgb24ToNormalizedPlanar(rgbPixels, height, width, rentedPlanar.AsSpan(0, planarLen));
            EncodeTiledPlanarFloat(rentedPlanar.AsSpan(0, planarLen), height, width, outputLatents, maxTilePixels, minOverlapPixels);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rentedPlanar);
        }
    }

    /// <summary>
    /// Explicitly encodes a planar FP32 RGB image <c>[3, height, width]</c> in <c>[-1, 1]</c> using
    /// <see cref="SpatialTileBlender"/> raised-cosine overlapping latent-aligned tiles.
    /// </summary>
    public void EncodeTiledPlanarFloat(
        ReadOnlySpan<float> planarRgb,
        int height,
        int width,
        Span<float> outputLatents,
        int maxTilePixels = 512,
        int minOverlapPixels = 64)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateDimensions(height, width, out int latentH, out int latentW);

        int requiredPlanar = checked(3 * height * width);
        int requiredLatents = checked(_latentChannels * latentH * latentW);
        if (planarRgb.Length < requiredPlanar)
            throw new ArgumentException($"planarRgb length ({planarRgb.Length}) < 3 * height * width ({requiredPlanar}).", nameof(planarRgb));
        if (outputLatents.Length < requiredLatents)
            throw new ArgumentException($"outputLatents length ({outputLatents.Length}) < LatentChannels * latentH * latentW ({requiredLatents}).", nameof(outputLatents));

        int maxTileLatent = Math.Max(1, maxTilePixels / DownsampleFactor);
        int minOverlapLatent = Math.Max(0, minOverlapPixels / DownsampleFactor);

        TileSlice[] ySlices = SpatialTileBlender.ComputeTileSlices(latentH, maxTileLatent, minOverlapLatent);
        TileSlice[] xSlices = SpatialTileBlender.ComputeTileSlices(latentW, maxTileLatent, minOverlapLatent);

        if (ySlices.Length == 1 && xSlices.Length == 1)
        {
            EncodeSingleShotPlanar(planarRgb, height, width, outputLatents);
            return;
        }

        int totalTiles = ySlices.Length * xSlices.Length;
        GlacierDiagnostics.LogInformation(
            $"[FLUX VAE Encoder] Tiled FP32 encoding active: {xSlices.Length}x{ySlices.Length} ({totalTiles} tiles) for {width}x{height} -> {latentW}x{latentH}...");

        int latentSpatial = checked(latentH * latentW);
        int canvasLatentLen = checked(_latentChannels * latentSpatial);
        float[] canvasAccum = ArrayPool<float>.Shared.Rent(canvasLatentLen);
        float[] weightAccum = ArrayPool<float>.Shared.Rent(latentSpatial);

        try
        {
            canvasAccum.AsSpan(0, canvasLatentLen).Clear();
            weightAccum.AsSpan(0, latentSpatial).Clear();

            var sw = Stopwatch.StartNew();
            int tileIndex = 0;

            for (int yi = 0; yi < ySlices.Length; yi++)
            {
                TileSlice ys = ySlices[yi];
                int tileLatH = ys.Length;
                int tilePixY = ys.Start * DownsampleFactor;
                int tilePixH = tileLatH * DownsampleFactor;

                for (int xi = 0; xi < xSlices.Length; xi++)
                {
                    TileSlice xs = xSlices[xi];
                    tileIndex++;

                    int tileLatW = xs.Length;
                    int tilePixX = xs.Start * DownsampleFactor;
                    int tilePixW = tileLatW * DownsampleFactor;

                    int subPlanarLen = checked(3 * tilePixH * tilePixW);
                    int subLatentLen = checked(_latentChannels * tileLatH * tileLatW);
                    float[] subPlanar = ArrayPool<float>.Shared.Rent(subPlanarLen);
                    float[] subLatent = ArrayPool<float>.Shared.Rent(subLatentLen);
                    float[] wyArr = ArrayPool<float>.Shared.Rent(tileLatH);
                    float[] wxArr = ArrayPool<float>.Shared.Rent(tileLatW);

                    try
                    {
                        int srcPlane = height * width;
                        int dstPlane = tilePixH * tilePixW;
                        for (int c = 0; c < 3; c++)
                        {
                            int srcChanOff = c * srcPlane;
                            int dstChanOff = c * dstPlane;
                            for (int y = 0; y < tilePixH; y++)
                            {
                                planarRgb
                                    .Slice(srcChanOff + (tilePixY + y) * width + tilePixX, tilePixW)
                                    .CopyTo(subPlanar.AsSpan(dstChanOff + y * tilePixW, tilePixW));
                            }
                        }

                        EncodeSingleShotPlanar(subPlanar.AsSpan(0, subPlanarLen), tilePixH, tilePixW, subLatent.AsSpan(0, subLatentLen));

                        SpatialTileBlender.Compute1DWeights(wyArr.AsSpan(0, tileLatH), tileLatH, ys.OverlapStart, ys.OverlapEnd);
                        SpatialTileBlender.Compute1DWeights(wxArr.AsSpan(0, tileLatW), tileLatW, xs.OverlapStart, xs.OverlapEnd);

                        int tileLatSpatial = tileLatH * tileLatW;
                        for (int ly = 0; ly < tileLatH; ly++)
                        {
                            float wy = wyArr[ly];
                            int dstRowBase = (ys.Start + ly) * latentW + xs.Start;
                            int srcRowBase = ly * tileLatW;

                            for (int lx = 0; lx < tileLatW; lx++)
                            {
                                weightAccum[dstRowBase + lx] += wy * wxArr[lx];
                            }

                            for (int c = 0; c < _latentChannels; c++)
                            {
                                int srcOff = c * tileLatSpatial + srcRowBase;
                                int dstOff = c * latentSpatial + dstRowBase;
                                for (int lx = 0; lx < tileLatW; lx++)
                                {
                                    canvasAccum[dstOff + lx] += subLatent[srcOff + lx] * (wy * wxArr[lx]);
                                }
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(subPlanar);
                        ArrayPool<float>.Shared.Return(subLatent);
                        ArrayPool<float>.Shared.Return(wyArr);
                        ArrayPool<float>.Shared.Return(wxArr);
                    }
                }
            }

            // Normalize blended canvas into outputLatents
            for (int c = 0; c < _latentChannels; c++)
            {
                int chOff = c * latentSpatial;
                for (int p = 0; p < latentSpatial; p++)
                {
                    float w = weightAccum[p];
                    outputLatents[chOff + p] = w > 1e-8f ? canvasAccum[chOff + p] / w : 0f;
                }
            }

            sw.Stop();
            GlacierDiagnostics.LogInformation(
                $"[FLUX VAE Encoder] Tiled FP32 encode complete ({tileIndex} tiles) in {sw.ElapsedMilliseconds} ms.");
        }
        finally
        {
            ArrayPool<float>.Shared.Return(canvasAccum);
            ArrayPool<float>.Shared.Return(weightAccum);
        }
    }

    private void EncodeSingleShotPlanar(ReadOnlySpan<float> planarRgb, int height, int width, Span<float> outputLatents)
    {
        int curH = height;
        int curW = width;
        int curC = _baseChannels;

        // 1. encoder.conv_in (3 -> baseChannels, 3x3 pad=1)
        float[] curBuf = ArrayPool<float>.Shared.Rent(checked(curC * curH * curW));
        try
        {
            fixed (float* pIn = planarRgb)
            fixed (float* pCur = curBuf)
            {
                Conv3x3Sgemm(
                    pIn, pCur,
                    inC: 3, outC: curC, h: curH, w: curW,
                    weight: GetWeight("encoder.conv_in.weight"),
                    bias: GetWeight("encoder.conv_in.bias"));
            }

            // 2. encoder.down.0 .. down.(N-1)
            for (int s = 0; s < _downStages.Length; s++)
            {
                StageTopology stage = _downStages[s];
                string stagePrefix = $"encoder.down.{stage.StageIndex}";

                for (int b = 0; b < stage.BlockCount; b++)
                {
                    int bInC = (b == 0) ? stage.InChannels : stage.OutChannels;
                    int bOutC = stage.OutChannels;
                    string blockPrefix = $"{stagePrefix}.block.{b}";

                    float[] nextBuf = ArrayPool<float>.Shared.Rent(checked(bOutC * curH * curW));
                    try
                    {
                        fixed (float* pSrc = curBuf)
                        fixed (float* pDst = nextBuf)
                        {
                            ResNetBlock(pSrc, pDst, bInC, bOutC, curH, curW, blockPrefix);
                        }
                    }
                    catch
                    {
                        ArrayPool<float>.Shared.Return(nextBuf);
                        throw;
                    }

                    ArrayPool<float>.Shared.Return(curBuf);
                    curBuf = nextBuf;
                    curC = bOutC;
                }

                if (stage.HasDownsample)
                {
                    int nextH = curH / 2;
                    int nextW = curW / 2;
                    float[] downBuf = ArrayPool<float>.Shared.Rent(checked(curC * nextH * nextW));
                    try
                    {
                        fixed (float* pSrc = curBuf)
                        fixed (float* pDst = downBuf)
                        {
                            Conv3x3Stride2AsymPadSgemm(
                                pSrc, pDst,
                                inC: curC, outC: curC, inH: curH, inW: curW,
                                weight: GetWeight($"{stagePrefix}.downsample.conv.weight"),
                                bias: GetWeight($"{stagePrefix}.downsample.conv.bias"));
                        }
                    }
                    catch
                    {
                        ArrayPool<float>.Shared.Return(downBuf);
                        throw;
                    }

                    ArrayPool<float>.Shared.Return(curBuf);
                    curBuf = downBuf;
                    curH = nextH;
                    curW = nextW;
                }
            }

            // 3. encoder.mid: block_1 -> attn_1 -> block_2 (ping-pong between curBuf and midBuf)
            int midElements = checked(curC * curH * curW);
            float[] midBuf = ArrayPool<float>.Shared.Rent(midElements);
            try
            {
                fixed (float* pA = curBuf)
                fixed (float* pB = midBuf)
                {
                    ResNetBlock(pA, pB, curC, curC, curH, curW, "encoder.mid.block_1");
                    SelfAttention(pB, pA, curC, curH, curW, "encoder.mid.attn_1");
                    ResNetBlock(pA, pB, curC, curC, curH, curW, "encoder.mid.block_2");

                    // 4. encoder.norm_out + SiLU (output into pA)
                    GroupNorm(
                        pB, pA, curC, curH, curW, ComputeGroups(curC),
                        GetWeight("encoder.norm_out.weight"),
                        GetWeight("encoder.norm_out.bias"));
                    SiLU(pA, midElements);

                    // 5. encoder.conv_out (midC -> 2*z, 3x3 pad=1)
                    int latentSpatial = checked(curH * curW);
                    int outRawLen = checked(_convOutChannels * latentSpatial);
                    float[] convOutBuf = ArrayPool<float>.Shared.Rent(outRawLen);
                    try
                    {
                        fixed (float* pOutRaw = convOutBuf)
                        {
                            Conv3x3Sgemm(
                                pA, pOutRaw,
                                inC: curC, outC: _convOutChannels, h: curH, w: curW,
                                weight: GetWeight("encoder.conv_out.weight"),
                                bias: GetWeight("encoder.conv_out.bias"));

                            // 6. Take mean channels [0..LatentChannels-1] and apply FLUX scale/shift:
                            // z = (mu - ShiftFactor) * ScaleFactor  (exact inverse of decoder's z / ScaleFactor + ShiftFactor)
                            int latentCount = checked(_latentChannels * latentSpatial);
                            fixed (float* pDstLat = outputLatents)
                            {
                                NormalizeMeanLatentsSimd(pOutRaw, pDstLat, latentCount);
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(convOutBuf);
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(midBuf);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(curBuf);
        }
    }

    private void ValidateDimensions(int height, int width, out int latentH, out int latentW)
    {
        if (height < DownsampleFactor || (height % DownsampleFactor) != 0)
            throw new ArgumentOutOfRangeException(nameof(height), $"height ({height}) must be a positive multiple of {DownsampleFactor}.");
        if (width < DownsampleFactor || (width % DownsampleFactor) != 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"width ({width}) must be a positive multiple of {DownsampleFactor}.");

        latentH = height / DownsampleFactor;
        latentW = width / DownsampleFactor;
    }

    private SafetensorsTensorInfo RequireTensor(string name)
    {
        if (!_weights.Tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Tensor '{name}' not found in Safetensors file.");
        return info;
    }

    private bool HasTensor(string name) => _weights.ContainsTensor(name);

    private float* GetWeight(string name)
    {
        var info = RequireTensor(name);
        if (string.Equals(info.Dtype, "F32", StringComparison.Ordinal))
        {
            return (float*)_weights.GetTensorPointer(name);
        }

        lock (_weightCacheLock)
        {
            if (_decodedWeightPtrs.TryGetValue(name, out nint cached))
                return (float*)cached;

            long count = info.ElementCount;
            if (count <= 0)
                throw new InvalidDataException($"Tensor '{name}' has invalid element count {count}.");

            nuint byteLen = checked((nuint)(count * sizeof(float)));
            float* decoded = (float*)NativeMemory.AlignedAlloc(byteLen, 64);
            try
            {
                byte* raw = _weights.GetTensorPointer(name);
                if (string.Equals(info.Dtype, "F16", StringComparison.Ordinal))
                {
                    ushort* src = (ushort*)raw;
                    for (long i = 0; i < count; i++)
                    {
                        decoded[i] = (float)BitConverter.UInt16BitsToHalf(src[i]);
                    }
                }
                else if (string.Equals(info.Dtype, "BF16", StringComparison.Ordinal))
                {
                    ushort* src = (ushort*)raw;
                    for (long i = 0; i < count; i++)
                    {
                        decoded[i] = BitConverter.UInt32BitsToSingle((uint)src[i] << 16);
                    }
                }
                else
                {
                    throw new NotSupportedException(
                        $"FluxVaeEncoder supports F32/F16/BF16 weights, but tensor '{name}' has unsupported dtype '{info.Dtype}'.");
                }

                _decodedWeightPtrs[name] = (nint)decoded;
                return decoded;
            }
            catch
            {
                NativeMemory.AlignedFree(decoded);
                throw;
            }
        }
    }

    private void ResNetBlock(float* src, float* dst, int inC, int outC, int h, int w, string prefix)
    {
        int spatial = h * w;
        int inElems = checked(inC * spatial);
        int outElems = checked(outC * spatial);

        float[] norm1Buf = ArrayPool<float>.Shared.Rent(inElems);
        float[] conv1Buf = ArrayPool<float>.Shared.Rent(outElems);
        float[] norm2Buf = ArrayPool<float>.Shared.Rent(outElems);
        try
        {
            fixed (float* pNorm1 = norm1Buf)
            fixed (float* pConv1 = conv1Buf)
            fixed (float* pNorm2 = norm2Buf)
            {
                GroupNorm(src, pNorm1, inC, h, w, ComputeGroups(inC), GetWeight($"{prefix}.norm1.weight"), GetWeight($"{prefix}.norm1.bias"));
                SiLU(pNorm1, inElems);
                Conv3x3Sgemm(pNorm1, pConv1, inC, outC, h, w, GetWeight($"{prefix}.conv1.weight"), GetWeight($"{prefix}.conv1.bias"));

                GroupNorm(pConv1, pNorm2, outC, h, w, ComputeGroups(outC), GetWeight($"{prefix}.norm2.weight"), GetWeight($"{prefix}.norm2.bias"));
                SiLU(pNorm2, outElems);
                Conv3x3Sgemm(pNorm2, dst, outC, outC, h, w, GetWeight($"{prefix}.conv2.weight"), GetWeight($"{prefix}.conv2.bias"));

                if (inC != outC && HasTensor($"{prefix}.nin_shortcut.weight"))
                {
                    // Reuse conv1Buf as shortcut scratch (both have size outElems)
                    Conv1x1Sgemm(src, pConv1, inC, outC, h, w, GetWeight($"{prefix}.nin_shortcut.weight"), GetWeight($"{prefix}.nin_shortcut.bias"));
                    AddInPlaceSimd(dst, pConv1, outElems);
                }
                else
                {
                    AddInPlaceSimd(dst, src, outElems);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(norm1Buf);
            ArrayPool<float>.Shared.Return(conv1Buf);
            ArrayPool<float>.Shared.Return(norm2Buf);
        }
    }

    private void SelfAttention(float* src, float* dst, int channels, int h, int w, string prefix)
    {
        int spatial = h * w;
        int total = checked(channels * spatial);

        float[] normBuf = ArrayPool<float>.Shared.Rent(total);
        float[] normT = ArrayPool<float>.Shared.Rent(total);
        float[] qT = ArrayPool<float>.Shared.Rent(total);
        float[] kT = ArrayPool<float>.Shared.Rent(total);
        float[] vT = ArrayPool<float>.Shared.Rent(total);
        float[] attnT = ArrayPool<float>.Shared.Rent(total);

        try
        {
            fixed (float* pNorm = normBuf)
            fixed (float* pNormT = normT)
            fixed (float* pQT = qT)
            fixed (float* pKT = kT)
            fixed (float* pVT = vT)
            fixed (float* pAttnT = attnT)
            {
                // 1. GroupNorm + single transpose [C, spatial] -> [spatial, C]
                GroupNorm(src, pNorm, channels, h, w, ComputeGroups(channels), GetWeight($"{prefix}.norm.weight"), GetWeight($"{prefix}.norm.bias"));
                TransposePlanarToInterleaved(pNorm, pNormT, channels, spatial);

                // 2. Q, K, V via cache-blocked SgemmNT: [spatial, C] * [C, C]^T + bias
                QuantKernels.SgemmNT(pNormT, GetWeight($"{prefix}.q.weight"), pQT, spatial, channels, channels, GetWeight($"{prefix}.q.bias"), accumulate: false);
                QuantKernels.SgemmNT(pNormT, GetWeight($"{prefix}.k.weight"), pKT, spatial, channels, channels, GetWeight($"{prefix}.k.bias"), accumulate: false);
                QuantKernels.SgemmNT(pNormT, GetWeight($"{prefix}.v.weight"), pVT, spatial, channels, channels, GetWeight($"{prefix}.v.bias"), accumulate: false);

                // 3. Contiguous AVX-512 scaled dot-product attention in [spatial, C] layout
                float scale = 1.0f / MathF.Sqrt(channels);
                nint qPtr = (nint)pQT;
                nint kPtr = (nint)pKT;
                nint vPtr = (nint)pVT;
                nint attnPtr = (nint)pAttnT;

                Parallel.For(0, spatial, i =>
                {
                    float* qRow = (float*)qPtr + (nint)i * channels;
                    float* kBase = (float*)kPtr;
                    float* vBase = (float*)vPtr;
                    float* outRow = (float*)attnPtr + (nint)i * channels;

                    float[] scoresArr = ArrayPool<float>.Shared.Rent(spatial);
                    try
                    {
                        fixed (float* pScores = scoresArr)
                        {
                            float maxScore = float.NegativeInfinity;
                            for (int j = 0; j < spatial; j++)
                            {
                                float sc = DotPtr(qRow, kBase + (nint)j * channels, channels) * scale;
                                pScores[j] = sc;
                                if (sc > maxScore) maxScore = sc;
                            }

                            float sumExp = 0f;
                            for (int j = 0; j < spatial; j++)
                            {
                                float e = MathF.Exp(pScores[j] - maxScore);
                                pScores[j] = e;
                                sumExp += e;
                            }
                            float invSum = 1.0f / MathF.Max(sumExp, 1e-12f);
                            ScaleInPlaceSimd(pScores, spatial, invSum);

                            new Span<float>(outRow, channels).Clear();
                            for (int j = 0; j < spatial; j++)
                            {
                                AxpyPtrSimd(outRow, vBase + (nint)j * channels, pScores[j], channels);
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(scoresArr);
                    }
                });

                // 4. proj_out via SgemmNT (reuse normT as projT) + single transpose back to [C, spatial]
                QuantKernels.SgemmNT(pAttnT, GetWeight($"{prefix}.proj_out.weight"), pNormT, spatial, channels, channels, GetWeight($"{prefix}.proj_out.bias"), accumulate: false);
                TransposeInterleavedToPlanar(pNormT, dst, spatial, channels);

                // 5. Residual connection: dst += src
                AddInPlaceSimd(dst, src, total);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(normBuf);
            ArrayPool<float>.Shared.Return(normT);
            ArrayPool<float>.Shared.Return(qT);
            ArrayPool<float>.Shared.Return(kT);
            ArrayPool<float>.Shared.Return(vT);
            ArrayPool<float>.Shared.Return(attnT);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv1x1Sgemm(float* src, float* dst, int inC, int outC, int h, int w, float* weight, float* bias)
    {
        int spatial = h * w;
        int stripM = Math.Clamp(1024, 1, spatial);

        float[] inStrip = ArrayPool<float>.Shared.Rent(checked(stripM * inC));
        float[] outStrip = ArrayPool<float>.Shared.Rent(checked(stripM * outC));
        try
        {
            fixed (float* pInStrip = inStrip)
            fixed (float* pOutStrip = outStrip)
            {
                for (int s0 = 0; s0 < spatial; s0 += stripM)
                {
                    int m = Math.Min(stripM, spatial - s0);
                    // Pack planar [inC, spatial] slice [s0..s0+m) -> interleaved [m, inC]
                    for (int ic = 0; ic < inC; ic++)
                    {
                        float* srcRow = src + (nint)ic * spatial + s0;
                        for (int p = 0; p < m; p++)
                        {
                            pInStrip[(nint)p * inC + ic] = srcRow[p];
                        }
                    }

                    QuantKernels.SgemmNT(pInStrip, weight, pOutStrip, m, outC, inC, bias, accumulate: false);

                    // Scatter interleaved [m, outC] -> planar [outC, spatial] slice [s0..s0+m)
                    for (int oc = 0; oc < outC; oc++)
                    {
                        float* dstRow = dst + (nint)oc * spatial + s0;
                        for (int p = 0; p < m; p++)
                        {
                            dstRow[p] = pOutStrip[(nint)p * outC + oc];
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(inStrip);
            ArrayPool<float>.Shared.Return(outStrip);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv3x3Sgemm(float* src, float* dst, int inC, int outC, int h, int w, float* weight, float* bias)
    {
        int spatial = h * w;
        int k = checked(inC * 9);
        int stripH = Math.Clamp(512 / Math.Max(1, w), 1, h);
        int maxM = checked(stripH * w);

        float[] colBuf = ArrayPool<float>.Shared.Rent(checked(maxM * k));
        float[] outStrip = ArrayPool<float>.Shared.Rent(checked(maxM * outC));

        try
        {
            fixed (float* pCol = colBuf)
            fixed (float* pOutStrip = outStrip)
            {
                nint srcNint = (nint)src;
                nint colNint = (nint)pCol;
                nint outStripNint = (nint)pOutStrip;
                nint dstNint = (nint)dst;

                for (int y0 = 0; y0 < h; y0 += stripH)
                {
                    int curStripH = Math.Min(stripH, h - y0);
                    int m = curStripH * w;

                    // Im2Col for strip rows [y0..y0+curStripH): [m, inC * 9]
                    Parallel.For(0, curStripH, dy =>
                    {
                        int y = y0 + dy;
                        float* pSrcLocal = (float*)srcNint;
                        float* pColRowBase = (float*)colNint + (nint)dy * w * k;

                        int iy0 = y - 1;
                        int iy1 = y;
                        int iy2 = y + 1;
                        bool hasTop = iy0 >= 0;
                        bool hasBot = iy2 < h;

                        for (int x = 0; x < w; x++)
                        {
                            float* colPx = pColRowBase + (nint)x * k;
                            int ix0 = x - 1;
                            int ix1 = x;
                            int ix2 = x + 1;
                            bool hasL = ix0 >= 0;
                            bool hasR = ix2 < w;

                            for (int ic = 0; ic < inC; ic++)
                            {
                                float* pCh = pSrcLocal + (nint)ic * spatial;
                                float* c9 = colPx + ic * 9;

                                if (hasTop)
                                {
                                    float* r = pCh + iy0 * w;
                                    c9[0] = hasL ? r[ix0] : 0f;
                                    c9[1] = r[ix1];
                                    c9[2] = hasR ? r[ix2] : 0f;
                                }
                                else
                                {
                                    c9[0] = 0f; c9[1] = 0f; c9[2] = 0f;
                                }

                                {
                                    float* r = pCh + iy1 * w;
                                    c9[3] = hasL ? r[ix0] : 0f;
                                    c9[4] = r[ix1];
                                    c9[5] = hasR ? r[ix2] : 0f;
                                }

                                if (hasBot)
                                {
                                    float* r = pCh + iy2 * w;
                                    c9[6] = hasL ? r[ix0] : 0f;
                                    c9[7] = r[ix1];
                                    c9[8] = hasR ? r[ix2] : 0f;
                                }
                                else
                                {
                                    c9[6] = 0f; c9[7] = 0f; c9[8] = 0f;
                                }
                            }
                        }
                    });

                    // Cache-blocked AVX-512/AVX2 GEMM: [m, inC*9] * [outC, inC*9]^T + bias -> [m, outC]
                    QuantKernels.SgemmNT(pCol, weight, pOutStrip, m, outC, k, bias, accumulate: false);

                    // Scatter [m, outC] -> planar dst[outC, h * w] at pixel offset y0 * w
                    int pixOffset = y0 * w;
                    Parallel.For(0, outC, oc =>
                    {
                        float* pStrip = (float*)outStripNint;
                        float* pDstRow = (float*)dstNint + (nint)oc * spatial + pixOffset;
                        for (int p = 0; p < m; p++)
                        {
                            pDstRow[p] = pStrip[(nint)p * outC + oc];
                        }
                    });
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colBuf);
            ArrayPool<float>.Shared.Return(outStrip);
        }
    }

    /// <summary>
    /// Official BFL FLUX / LDM asymmetric-padded stride-2 3x3 downsampling convolution:
    /// pads right by 1 and bottom by 1 (<c>F.pad(x, (0, 1, 0, 1))</c>) then applies 3x3 stride-2 conv.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Conv3x3Stride2AsymPadSgemm(
        float* src,
        float* dst,
        int inC,
        int outC,
        int inH,
        int inW,
        float* weight,
        float* bias)
    {
        int outH = inH / 2;
        int outW = inW / 2;
        int inSpatial = inH * inW;
        int outSpatial = outH * outW;
        int k = checked(inC * 9);

        int stripH = Math.Clamp(512 / Math.Max(1, outW), 1, outH);
        int maxM = checked(stripH * outW);

        float[] colBuf = ArrayPool<float>.Shared.Rent(checked(maxM * k));
        float[] outStrip = ArrayPool<float>.Shared.Rent(checked(maxM * outC));

        try
        {
            fixed (float* pCol = colBuf)
            fixed (float* pOutStrip = outStrip)
            {
                nint srcNint = (nint)src;
                nint colNint = (nint)pCol;
                nint outStripNint = (nint)pOutStrip;
                nint dstNint = (nint)dst;

                for (int oy0 = 0; oy0 < outH; oy0 += stripH)
                {
                    int curStripH = Math.Min(stripH, outH - oy0);
                    int m = curStripH * outW;

                    Parallel.For(0, curStripH, dy =>
                    {
                        int oy = oy0 + dy;
                        float* pSrcLocal = (float*)srcNint;
                        float* pColRowBase = (float*)colNint + (nint)dy * outW * k;

                        int iy0 = oy * 2;
                        int iy1 = iy0 + 1;
                        int iy2 = iy0 + 2;
                        bool hasY1 = iy1 < inH;
                        bool hasY2 = iy2 < inH;

                        for (int ox = 0; ox < outW; ox++)
                        {
                            float* colPx = pColRowBase + (nint)ox * k;
                            int ix0 = ox * 2;
                            int ix1 = ix0 + 1;
                            int ix2 = ix0 + 2;
                            bool hasX1 = ix1 < inW;
                            bool hasX2 = ix2 < inW;

                            for (int ic = 0; ic < inC; ic++)
                            {
                                float* pCh = pSrcLocal + (nint)ic * inSpatial;
                                float* c9 = colPx + ic * 9;

                                float* r0 = pCh + iy0 * inW;
                                c9[0] = r0[ix0];
                                c9[1] = hasX1 ? r0[ix1] : 0f;
                                c9[2] = hasX2 ? r0[ix2] : 0f;

                                if (hasY1)
                                {
                                    float* r1 = pCh + iy1 * inW;
                                    c9[3] = r1[ix0];
                                    c9[4] = hasX1 ? r1[ix1] : 0f;
                                    c9[5] = hasX2 ? r1[ix2] : 0f;
                                }
                                else
                                {
                                    c9[3] = 0f; c9[4] = 0f; c9[5] = 0f;
                                }

                                if (hasY2)
                                {
                                    float* r2 = pCh + iy2 * inW;
                                    c9[6] = r2[ix0];
                                    c9[7] = hasX1 ? r2[ix1] : 0f;
                                    c9[8] = hasX2 ? r2[ix2] : 0f;
                                }
                                else
                                {
                                    c9[6] = 0f; c9[7] = 0f; c9[8] = 0f;
                                }
                            }
                        }
                    });

                    QuantKernels.SgemmNT(pCol, weight, pOutStrip, m, outC, k, bias, accumulate: false);

                    int pixOffset = oy0 * outW;
                    Parallel.For(0, outC, oc =>
                    {
                        float* pStrip = (float*)outStripNint;
                        float* pDstRow = (float*)dstNint + (nint)oc * outSpatial + pixOffset;
                        for (int p = 0; p < m; p++)
                        {
                            pDstRow[p] = pStrip[(nint)p * outC + oc];
                        }
                    });
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(colBuf);
            ArrayPool<float>.Shared.Return(outStrip);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ComputeGroups(int channels)
    {
        if (channels >= 32 && (channels % 32) == 0) return 32;
        for (int g = Math.Min(32, channels); g >= 1; g--)
        {
            if ((channels % g) == 0) return g;
        }
        return 1;
    }

    private static void Rgb24ToNormalizedPlanar(ReadOnlySpan<byte> rgbPixels, int height, int width, Span<float> planarRgb)
    {
        int planeSize = height * width;
        const float scale = 2.0f / 255.0f;
        fixed (byte* pRgb = rgbPixels)
        fixed (float* pDst = planarRgb)
        {
            nint rgbPtr = (nint)pRgb;
            nint dstPtr = (nint)pDst;

            Parallel.For(0, height, y =>
            {
                byte* srcRow = (byte*)rgbPtr + (nint)y * width * 3;
                float* rRow = (float*)dstPtr + (nint)y * width;
                float* gRow = rRow + planeSize;
                float* bRow = gRow + planeSize;

                for (int x = 0; x < width; x++)
                {
                    int s = x * 3;
                    rRow[x] = srcRow[s] * scale - 1.0f;
                    gRow[x] = srcRow[s + 1] * scale - 1.0f;
                    bRow[x] = srcRow[s + 2] * scale - 1.0f;
                }
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void NormalizeMeanLatentsSimd(float* srcMu, float* dstLatent, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            var vShift = Vector512.Create(ShiftFactor);
            var vScale = Vector512.Create(ScaleFactor);
            for (; i <= count - 16; i += 16)
            {
                ((Vector512.Load(srcMu + i) - vShift) * vScale).Store(dstLatent + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            var vShift = Vector256.Create(ShiftFactor);
            var vScale = Vector256.Create(ScaleFactor);
            for (; i <= count - 8; i += 8)
            {
                ((Vector256.Load(srcMu + i) - vShift) * vScale).Store(dstLatent + i);
            }
        }
        for (; i < count; i++)
        {
            dstLatent[i] = (srcMu[i] - ShiftFactor) * ScaleFactor;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void TransposePlanarToInterleaved(float* src, float* dst, int channels, int spatial)
    {
        nint srcPtr = (nint)src;
        nint dstPtr = (nint)dst;
        Parallel.For(0, spatial, s =>
        {
            float* pS = (float*)srcPtr;
            float* pD = (float*)dstPtr + (nint)s * channels;
            for (int c = 0; c < channels; c++)
            {
                pD[c] = pS[(nint)c * spatial + s];
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void TransposeInterleavedToPlanar(float* src, float* dst, int spatial, int channels)
    {
        nint srcPtr = (nint)src;
        nint dstPtr = (nint)dst;
        Parallel.For(0, channels, c =>
        {
            float* pS = (float*)srcPtr;
            float* pD = (float*)dstPtr + (nint)c * spatial;
            for (int s = 0; s < spatial; s++)
            {
                pD[s] = pS[(nint)s * channels + c];
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GroupNorm(float* src, float* dst, int channels, int h, int w, int groups, float* weight, float* bias)
    {
        int channelsPerGroup = channels / groups;
        int spatial = h * w;
        int groupSpatial = channelsPerGroup * spatial;

        Parallel.For(0, groups, g =>
        {
            double sum = 0.0;
            double sumSq = 0.0;

            for (int c = 0; c < channelsPerGroup; c++)
            {
                int fullC = g * channelsPerGroup + c;
                float* pC = src + (nint)fullC * spatial;
                int i = 0;
                if (Vector512.IsHardwareAccelerated && spatial >= 16)
                {
                    var vSum = Vector512<float>.Zero;
                    var vSq = Vector512<float>.Zero;
                    for (; i <= spatial - 16; i += 16)
                    {
                        var v = Vector512.Load(pC + i);
                        vSum += v;
                        vSq = Vector512.FusedMultiplyAdd(v, v, vSq);
                    }
                    sum += Vector512.Sum(vSum);
                    sumSq += Vector512.Sum(vSq);
                }
                if (Vector256.IsHardwareAccelerated && i <= spatial - 8)
                {
                    var vSum = Vector256<float>.Zero;
                    var vSq = Vector256<float>.Zero;
                    for (; i <= spatial - 8; i += 8)
                    {
                        var v = Vector256.Load(pC + i);
                        vSum += v;
                        vSq = Vector256.FusedMultiplyAdd(v, v, vSq);
                    }
                    sum += Vector256.Sum(vSum);
                    sumSq += Vector256.Sum(vSq);
                }
                for (; i < spatial; i++)
                {
                    float v = pC[i];
                    sum += v;
                    sumSq += v * v;
                }
            }

            float mean = (float)(sum / groupSpatial);
            float variance = MathF.Max(0.0f, (float)(sumSq / groupSpatial) - (mean * mean));
            float invStd = 1.0f / MathF.Sqrt(variance + 1e-6f);

            for (int c = 0; c < channelsPerGroup; c++)
            {
                int fullC = g * channelsPerGroup + c;
                float scale = invStd * weight[fullC];
                float shift = bias[fullC] - mean * scale;
                float* pSrcC = src + (nint)fullC * spatial;
                float* pDstC = dst + (nint)fullC * spatial;

                int i = 0;
                if (Vector512.IsHardwareAccelerated && spatial >= 16)
                {
                    var vScale = Vector512.Create(scale);
                    var vShift = Vector512.Create(shift);
                    for (; i <= spatial - 16; i += 16)
                        Vector512.FusedMultiplyAdd(Vector512.Load(pSrcC + i), vScale, vShift).Store(pDstC + i);
                }
                if (Vector256.IsHardwareAccelerated && i <= spatial - 8)
                {
                    var vScale = Vector256.Create(scale);
                    var vShift = Vector256.Create(shift);
                    for (; i <= spatial - 8; i += 8)
                        Vector256.FusedMultiplyAdd(Vector256.Load(pSrcC + i), vScale, vShift).Store(pDstC + i);
                }
                for (; i < spatial; i++)
                {
                    pDstC[i] = pSrcC[i] * scale + shift;
                }
            }
        });
    }

    private static void SiLU(float* data, int length)
    {
        int chunks = (length + 1023) / 1024;
        Parallel.For(0, chunks, chunk =>
        {
            int start = chunk * 1024;
            int end = Math.Min(start + 1024, length);
            for (int i = start; i < end; i++)
            {
                float x = data[i];
                data[i] = x / (1.0f + MathF.Exp(-x));
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInPlaceSimd(float* dst, float* src, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            for (; i <= count - 16; i += 16)
                (Vector512.Load(dst + i) + Vector512.Load(src + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            for (; i <= count - 8; i += 8)
                (Vector256.Load(dst + i) + Vector256.Load(src + i)).Store(dst + i);
        }
        for (; i < count; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleInPlaceSimd(float* data, int count, float scale)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            var vS = Vector512.Create(scale);
            for (; i <= count - 16; i += 16)
                (Vector512.Load(data + i) * vS).Store(data + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            var vS = Vector256.Create(scale);
            for (; i <= count - 8; i += 8)
                (Vector256.Load(data + i) * vS).Store(data + i);
        }
        for (; i < count; i++) data[i] *= scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void AxpyPtrSimd(float* dst, float* src, float alpha, int count)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && count >= 16)
        {
            var vA = Vector512.Create(alpha);
            for (; i <= count - 16; i += 16)
                Vector512.FusedMultiplyAdd(vA, Vector512.Load(src + i), Vector512.Load(dst + i)).Store(dst + i);
        }
        if (Vector256.IsHardwareAccelerated && i <= count - 8)
        {
            var vA = Vector256.Create(alpha);
            for (; i <= count - 8; i += 8)
                Vector256.FusedMultiplyAdd(vA, Vector256.Load(src + i), Vector256.Load(dst + i)).Store(dst + i);
        }
        for (; i < count; i++) dst[i] += alpha * src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotPtr(float* pA, float* pB, int length)
    {
        int i = 0;
        float sum = 0f;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16)
                acc = Vector512.FusedMultiplyAdd(Vector512.Load(pA + i), Vector512.Load(pB + i), acc);
            sum += Vector512.Sum(acc);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8)
                acc = Vector256.FusedMultiplyAdd(Vector256.Load(pA + i), Vector256.Load(pB + i), acc);
            sum += Vector256.Sum(acc);
        }
        for (; i < length; i++) sum += pA[i] * pB[i];
        return sum;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            lock (_weightCacheLock)
            {
                foreach (nint ptr in _decodedWeightPtrs.Values)
                {
                    if (ptr != 0)
                        NativeMemory.AlignedFree((void*)ptr);
                }
                _decodedWeightPtrs.Clear();
            }
            if (_ownsWeights)
            {
                _weights.Dispose();
            }
        }
    }
}
