namespace Glacier.Media.Video.MuseTalk;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Media.Video.Ltx2;

/// <summary>
/// Shared GPU/Metal/CPU compute primitives for Pure .NET 10 MuseTalk 1.5 (<see cref="SdVaeFtMse"/> and <see cref="MuseTalkUNet"/>).
/// Reuses <see cref="MediaGpuRuntime"/> (<c>CUDA</c> / <c>HIP</c>) and <see cref="MetalInferenceKernels"/> (<c>Apple Metal</c>)
/// with cached <c>Q8_0</c> / <c>F32</c> device weights and SIMD CPU fallback.
/// </summary>
internal sealed unsafe class MuseTalkComputeBackend : IDisposable
{
    private const long MaxIm2ColFloats = 16L * 1024 * 1024; // 64 MB im2col cap
    private const ulong MinGpuVramHeadroomBytes = 256UL * 1024 * 1024;

    internal sealed record Conv2dLayer(float[] W, float[] B, int OutC, int InC, int KH, int KW);
    internal sealed record LinearLayer(float[] W, float[]? B, int OutC, int InC);
    internal sealed record GroupNormLayer(float[] W, float[] B, int NumGroups, float Eps);
    internal sealed record LayerNormLayer(float[] W, float[] B, float Eps);

    private readonly record struct GpuWeightEntry(IntPtr DW, IntPtr DB, GgufType Type, int Rows, int Cols);
    private readonly record struct MetalWeightEntry(MetalBufferSlice SW, MetalBufferSlice SB, GgufType Type, int Rows, int Cols);

    private MediaGpuRuntime? _gpu;
    private MetalContext? _metalCtx;
    private MetalInferenceKernels? _metalInf;

    private readonly Dictionary<object, GpuWeightEntry> _gpuCache = new();
    private readonly Dictionary<object, IntPtr> _gpuF32Cache = new();
    private readonly Dictionary<object, IntPtr> _gpuF16Cache = new();
    private readonly Dictionary<object, IntPtr> _gpuConvTapF16Cache = new();
    private readonly Dictionary<int, IntPtr> _gpuRepeat4F16Cache = new();
    private readonly Dictionary<object, MetalWeightEntry> _metalCache = new();
    private readonly List<IntPtr> _gpuAllocs = new();
    private readonly List<IntPtr> _metalAllocs = new();

    private IntPtr _fnConv2d3x3, _fnConv2d1x1, _fnGroupNormSilu, _fnUpsample2x, _fnTensorAdd, _fnVaeSpatialAttn, _fnVaeClampRgb;
    private IntPtr _fnConv3dImplicit, _fnGemmF16Async, _fnF32ToF16, _fnGroupNormSiluNhwc, _fnPixelShuffle2xNhwc, _fnVaeUnpatchifyNhwc;
    private IntPtr _dCol, _dCol16, _dY, _stream;
    private nuint _dColCap, _dCol16Cap, _dYCap;
    private bool _ownsStream;
    private bool _gpuHeadroomOk;
    private MetalBufferSlice _sCol, _sY;
    private nuint _sColCap, _sYCap;
    private float[]? _hostCol, _hostY;
    private bool _useQ8Weights;
    private bool _disposed;

    public bool IsGpuAccelerated => _gpu != null || IsMetalAccelerated;
    public bool IsMetalAccelerated => _metalCtx != null && _metalInf != null;
    public bool SupportsGpuResidentVae =>
        _gpu != null && _gpuHeadroomOk &&
        _fnConv2d3x3 != IntPtr.Zero && _fnConv2d1x1 != IntPtr.Zero &&
        _fnGroupNormSilu != IntPtr.Zero && _fnUpsample2x != IntPtr.Zero &&
        _fnTensorAdd != IntPtr.Zero && _fnVaeClampRgb != IntPtr.Zero;
    public bool SupportsFp16TensorCore =>
        _gpu != null && _gpuHeadroomOk &&
        _fnConv3dImplicit != IntPtr.Zero && _fnGemmF16Async != IntPtr.Zero &&
        _fnF32ToF16 != IntPtr.Zero && _fnGroupNormSiluNhwc != IntPtr.Zero &&
        _fnPixelShuffle2xNhwc != IntPtr.Zero && _fnVaeUnpatchifyNhwc != IntPtr.Zero;
    public bool SupportsVaeSpatialAttn512 => SupportsGpuResidentVae && _fnVaeSpatialAttn != IntPtr.Zero;
    public MediaGpuRuntime? Gpu => _gpu;
    public IntPtr Stream => _stream;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : IsMetalAccelerated ? "Metal" : "Cpu";
    public ulong WeightCacheBytes { get; private set; }
    public ulong PeakVramBytes { get; private set; }

    public MuseTalkComputeBackend(MediaDevicePreference devicePreference, bool useQ8Weights = false)
    {
        _useQ8Weights = useQ8Weights;
        _gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);

        if (_gpu == null && (devicePreference == MediaDevicePreference.Metal ||
                             (devicePreference == MediaDevicePreference.Auto && OperatingSystem.IsMacOS())))
        {
            (_metalCtx, _metalInf) = TryInitMetal();
        }

        if (_gpu != null)
        {
            if (_gpu.Driver.StreamCreate(out IntPtr stream, 0) == 0)
            {
                _stream = stream;
                _ownsStream = true;
            }
            _fnConv2d3x3 = _gpu.TryGetFunction("conv2d_3x3");
            _fnConv2d1x1 = _gpu.TryGetFunction("conv2d_1x1");
            _fnGroupNormSilu = _gpu.TryGetFunction("group_norm_silu");
            _fnUpsample2x = _gpu.TryGetFunction("upsample2x_nearest");
            _fnTensorAdd = _gpu.TryGetFunction("tensor_add");
            _fnVaeSpatialAttn = _gpu.TryGetFunction("vae_spatial_attention");
            _fnVaeClampRgb = _gpu.TryGetFunction("vae_clamp_rgb");
            _fnConv3dImplicit = _gpu.TryGetFunction("conv3d_k3_implicit_f16_mma");
            _fnGemmF16Async = _gpu.TryGetFunction("gemm_f16_mma_async");
            _fnF32ToF16 = _gpu.TryGetFunction("f32_to_f16_batch");
            _fnGroupNormSiluNhwc = _gpu.TryGetFunction("group_norm_silu_nhwc_f32");
            _fnPixelShuffle2xNhwc = _gpu.TryGetFunction("pixel_shuffle_2x_nhwc_f32");
            _fnVaeUnpatchifyNhwc = _gpu.TryGetFunction("vae_unpatchify_rgb24_nhwc_f32");
            RefreshGpuHeadroom();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (MetalContext? Ctx, MetalInferenceKernels? Inf) TryInitMetal()
    {
        if (!OperatingSystem.IsMacOS()) return (null, null);
        MetalContext? ctx = null;
        MetalInferenceKernels? inf = null;
        try
        {
            if (!MetalContext.IsSupported) return (null, null);
            ctx = new MetalContext(0);
            inf = new MetalInferenceKernels(ctx);
            return (ctx, inf);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[MuseTalk] Metal init skipped ({ex.Message}); using CPU.", ex);
            inf?.Dispose();
            ctx?.Dispose();
            return (null, null);
        }
    }

    private void RefreshGpuHeadroom()
    {
        if (_gpu == null) { _gpuHeadroomOk = false; return; }
        try { _gpuHeadroomOk = _gpu.QueryVramHeadroom().SafeAvailableBytes >= MinGpuVramHeadroomBytes; }
        catch { _gpuHeadroomOk = false; }
    }

    internal IntPtr EnsureGpuWeightF32(object key, float[] data)
    {
        if (_gpuF32Cache.TryGetValue(key, out IntPtr existing)) return existing;
        MediaGpuRuntime gpu = _gpu!;
        nuint bytes = checked((nuint)((long)data.Length * sizeof(float)));
        IntPtr dPtr = gpu.AllocateDevice(bytes);
        fixed (float* p = data)
        {
            CopyHtoDAsync(dPtr, p, bytes);
            SyncStream();
        }
        _gpuAllocs.Add(dPtr);
        _gpuF32Cache[key] = dPtr;
        WeightCacheBytes += bytes;
        UpdatePeak();
        return dPtr;
    }

    internal void LaunchConv3x3(IntPtr dSrc, IntPtr dDst, Conv2dLayer conv, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr dW = EnsureGpuWeightF32(conv.W, conv.W);
        IntPtr dB = conv.B != null && conv.B.Length > 0 ? EnsureGpuWeightF32(conv.B, conv.B) : IntPtr.Zero;
        int inC = conv.InC, outC = conv.OutC;
        void** args = stackalloc void*[8];
        args[0] = &dSrc; args[1] = &dDst; args[2] = &dW; args[3] = &dB;
        args[4] = &inC; args[5] = &outC; args[6] = &h; args[7] = &w;
        gpu.LaunchKernel(_fnConv2d3x3, (uint)((w + 15) / 16), (uint)((h + 15) / 16), (uint)outC, 16, 16, 1, 0, _stream, (IntPtr)args, "conv2d_3x3");
    }

    internal void LaunchConv1x1(IntPtr dSrc, IntPtr dDst, float[] wArr, float[]? bArr, int inC, int outC, int spatial)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr dW = EnsureGpuWeightF32(wArr, wArr);
        IntPtr dB = bArr != null && bArr.Length > 0 ? EnsureGpuWeightF32(bArr, bArr) : IntPtr.Zero;
        void** args = stackalloc void*[7];
        args[0] = &dSrc; args[1] = &dDst; args[2] = &dW; args[3] = &dB;
        args[4] = &inC; args[5] = &outC; args[6] = &spatial;
        gpu.LaunchKernel(_fnConv2d1x1, (uint)((spatial + 15) / 16), (uint)((outC + 15) / 16), 1, 16, 16, 1, 0, _stream, (IntPtr)args, "conv2d_1x1");
    }

    internal void LaunchGroupNormSilu(IntPtr dSrc, IntPtr dDst, GroupNormLayer gn, int channels, int spatial, bool applySilu)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr dW = EnsureGpuWeightF32(gn.W, gn.W);
        IntPtr dB = EnsureGpuWeightF32(gn.B, gn.B);
        int groups = Math.Max(1, Math.Min(gn.NumGroups, channels));
        int siluFlag = applySilu ? 1 : 0;
        void** args = stackalloc void*[8];
        args[0] = &dSrc; args[1] = &dDst; args[2] = &dW; args[3] = &dB;
        args[4] = &channels; args[5] = &spatial; args[6] = &groups; args[7] = &siluFlag;
        gpu.LaunchKernel(_fnGroupNormSilu, (uint)groups, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, "group_norm_silu");
    }

    internal void LaunchUpsample2x(IntPtr dSrc, IntPtr dDst, int channels, int inH, int inW)
    {
        MediaGpuRuntime gpu = _gpu!;
        int outW = inW * 2, outH = inH * 2;
        void** args = stackalloc void*[5];
        args[0] = &dSrc; args[1] = &dDst; args[2] = &channels; args[3] = &inH; args[4] = &inW;
        gpu.LaunchKernel(_fnUpsample2x, (uint)((outW + 15) / 16), (uint)((outH + 15) / 16), (uint)channels, 16, 16, 1, 0, _stream, (IntPtr)args, "upsample2x_nearest");
    }

    internal void LaunchTensorAdd(IntPtr dA, IntPtr dB, int count)
    {
        MediaGpuRuntime gpu = _gpu!;
        void** args = stackalloc void*[3];
        args[0] = &dA; args[1] = &dB; args[2] = &count;
        gpu.LaunchKernel(_fnTensorAdd, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, "tensor_add");
    }

    internal void LaunchVaeSpatialAttn512(IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int spatial)
    {
        MediaGpuRuntime gpu = _gpu!;
        int channels = 512;
        float scale = 1.0f / MathF.Sqrt(channels);
        void** args = stackalloc void*[7];
        args[0] = &dQ; args[1] = &dK; args[2] = &dV; args[3] = &dOut;
        args[4] = &spatial; args[5] = &channels; args[6] = &scale;
        gpu.LaunchKernel(_fnVaeSpatialAttn, (uint)spatial, 1, 1, 128, 1, 1, 0, _stream, (IntPtr)args, "vae_spatial_attention");
    }

    internal void LaunchVaeClampRgb(IntPtr dSrc, IntPtr dRgb, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        void** args = stackalloc void*[4];
        args[0] = &dSrc; args[1] = &dRgb; args[2] = &h; args[3] = &w;
        gpu.LaunchKernel(_fnVaeClampRgb, (uint)((w + 15) / 16), (uint)((h + 15) / 16), 1, 16, 16, 1, 0, _stream, (IntPtr)args, "vae_clamp_rgb");
    }

    internal void CopyHtoDAsync(IntPtr dDst, void* pSrc, nuint bytes)
    {
        if (_ownsStream)
            _gpu!.Driver.Check(_gpu.Driver.MemcpyHtoDAsync(dDst, (IntPtr)pSrc, bytes, _stream), "HtoD(musetalk)");
        else
            _gpu!.CopyToDevice(dDst, (IntPtr)pSrc, bytes);
    }

    internal void CopyDtoHAsync(void* pDst, IntPtr dSrc, nuint bytes)
    {
        if (_ownsStream)
            _gpu!.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)pDst, dSrc, bytes, _stream), "DtoH(musetalk)");
        else
            _gpu!.CopyToHost((IntPtr)pDst, dSrc, bytes);
    }

    internal void SyncStream()
    {
        if (_ownsStream)
            _gpu!.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), "Sync(musetalk)");
        else
            _gpu!.Driver.Synchronize();
    }

    private float[] RentCol(int minLength)
    {
        if (_hostCol != null && _hostCol.Length >= minLength) return _hostCol;
        if (_hostCol != null) ArrayPool<float>.Shared.Return(_hostCol);
        _hostCol = ArrayPool<float>.Shared.Rent(minLength);
        return _hostCol;
    }

    private float[] RentY(int minLength)
    {
        if (_hostY != null && _hostY.Length >= minLength) return _hostY;
        if (_hostY != null) ArrayPool<float>.Shared.Return(_hostY);
        _hostY = ArrayPool<float>.Shared.Rent(minLength);
        return _hostY;
    }

    private void UpdatePeak()
    {
        ulong cur = WeightCacheBytes + _dColCap + _dCol16Cap + _dYCap + _sColCap + _sYCap;
        if (cur > PeakVramBytes) PeakVramBytes = cur;
    }

    private static ushort ToHalfBitsClamped(float v)
    {
        float c = Math.Clamp(v, -65504.0f, 65504.0f);
        return BitConverter.HalfToUInt16Bits((Half)c);
    }

    internal IntPtr EnsureGpuWeightF16(object key, float[] wF32)
    {
        if (_gpuF16Cache.TryGetValue(key, out IntPtr existing)) return existing;
        var f16 = new ushort[wF32.Length];
        if (wF32.Length >= 65536)
            Parallel.For(0, wF32.Length, i => f16[i] = ToHalfBitsClamped(wF32[i]));
        else
            for (int i = 0; i < wF32.Length; i++) f16[i] = ToHalfBitsClamped(wF32[i]);

        MediaGpuRuntime gpu = _gpu!;
        nuint bytes = checked((nuint)((long)f16.Length * sizeof(ushort)));
        IntPtr dPtr = gpu.AllocateDevice(bytes);
        fixed (ushort* p = f16)
        {
            CopyHtoDAsync(dPtr, p, bytes);
            SyncStream();
        }
        _gpuAllocs.Add(dPtr);
        _gpuF16Cache[key] = dPtr;
        WeightCacheBytes += bytes;
        UpdatePeak();
        return dPtr;
    }

    internal IntPtr EnsureGpuConv2dTapF16(Conv2dLayer conv)
    {
        if (_gpuConvTapF16Cache.TryGetValue(conv, out IntPtr existing)) return existing;
        int outC = conv.OutC, inC = conv.InC;
        int tapStride = outC * inC;
        var f16 = new ushort[checked(9 * tapStride)];
        float[] w = conv.W;
        Parallel.For(0, outC, oc =>
        {
            for (int ic = 0; ic < inC; ic++)
            {
                int srcBase = (oc * inC + ic) * 9;
                int dstBase = oc * inC + ic;
                for (int tap = 0; tap < 9; tap++)
                    f16[tap * tapStride + dstBase] = ToHalfBitsClamped(w[srcBase + tap]);
            }
        });

        MediaGpuRuntime gpu = _gpu!;
        nuint bytes = checked((nuint)((long)f16.Length * sizeof(ushort)));
        IntPtr dPtr = gpu.AllocateDevice(bytes);
        fixed (ushort* p = f16)
        {
            CopyHtoDAsync(dPtr, p, bytes);
            SyncStream();
        }
        _gpuAllocs.Add(dPtr);
        _gpuConvTapF16Cache[conv] = dPtr;
        WeightCacheBytes += bytes;
        UpdatePeak();
        return dPtr;
    }

    internal IntPtr EnsureGpuRepeat4IdentityF16(int c)
    {
        if (_gpuRepeat4F16Cache.TryGetValue(c, out IntPtr existing)) return existing;
        int rows = c * 4;
        var f16 = new ushort[checked(rows * c)];
        ushort one = BitConverter.HalfToUInt16Bits((Half)1.0f);
        for (int ch = 0; ch < c; ch++)
        {
            for (int sub = 0; sub < 4; sub++)
                f16[(ch * 4 + sub) * c + ch] = one;
        }

        MediaGpuRuntime gpu = _gpu!;
        nuint bytes = checked((nuint)((long)f16.Length * sizeof(ushort)));
        IntPtr dPtr = gpu.AllocateDevice(bytes);
        fixed (ushort* p = f16)
        {
            CopyHtoDAsync(dPtr, p, bytes);
            SyncStream();
        }
        _gpuAllocs.Add(dPtr);
        _gpuRepeat4F16Cache[c] = dPtr;
        WeightCacheBytes += bytes;
        UpdatePeak();
        return dPtr;
    }

    internal void LaunchF32ToF16(IntPtr dSrcF32, IntPtr dDstF16, int totalElems)
    {
        MediaGpuRuntime gpu = _gpu!;
        int nArg = totalElems;
        void** args = stackalloc void*[3] { &dSrcF32, &dDstF16, &nArg };
        uint grid = (uint)((((long)totalElems + 3) / 4 + 255) / 256);
        gpu.LaunchKernel(_fnF32ToF16, grid, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, "f32_to_f16_batch");
    }

    internal void LaunchConv2dImplicitF16(IntPtr dXF16, IntPtr dYF32, IntPtr dResidualF32, Conv2dLayer conv, int t, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr dW = EnsureGpuConv2dTapF16(conv);
        IntPtr dB = conv.B != null && conv.B.Length > 0 ? EnsureGpuWeightF32(conv.B, conv.B) : IntPtr.Zero;
        int inC = conv.InC, outC = conv.OutC;
        int flags = 4; // bit 2 = spatial_2d (9-tap 3x3 zero-pad)
        void** args = stackalloc void*[11];
        args[0] = &dXF16; args[1] = &dW; args[2] = &dYF32; args[3] = &dB; args[4] = &dResidualF32;
        args[5] = &inC; args[6] = &outC; args[7] = &t; args[8] = &h; args[9] = &w; args[10] = &flags;
        int totalN = t * h * w;
        gpu.LaunchKernel(_fnConv3dImplicit, (uint)((outC + 127) / 128), (uint)((totalN + 127) / 128), 1, 256, 1, 1, 0, _stream, (IntPtr)args, "conv3d_k3_implicit_f16_mma");
    }

    internal void LaunchGemmF16Async(IntPtr dXF16, IntPtr dYF32, IntPtr dResidualF32, object wKey, float[] wF32, float[]? biasF32, int batch, int outC, int inC)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr dW = EnsureGpuWeightF16(wKey, wF32);
        IntPtr dB = biasF32 != null && biasF32.Length > 0 ? EnsureGpuWeightF32(biasF32, biasF32) : IntPtr.Zero;
        void** args = stackalloc void*[8];
        args[0] = &dYF32; args[1] = &dXF16; args[2] = &dW;
        args[3] = &inC; args[4] = &outC; args[5] = &batch;
        args[6] = &dB; args[7] = &dResidualF32;
        gpu.LaunchKernel(_fnGemmF16Async, (uint)((outC + 127) / 128), (uint)((batch + 127) / 128), 1, 256, 1, 1, 0, _stream, (IntPtr)args, "gemm_f16_mma_async");
    }

    internal void LaunchGroupNormSiluNhwc(IntPtr dXInPlace, GroupNormLayer gn, int n, int channels, bool applySilu)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr dGamma = EnsureGpuWeightF32(gn.W, gn.W);
        IntPtr dBeta = EnsureGpuWeightF32(gn.B, gn.B);
        IntPtr dResNull = IntPtr.Zero;
        int groups = Math.Max(1, Math.Min(gn.NumGroups, channels));
        float eps = gn.Eps;
        int siluFlag = applySilu ? 1 : 0;
        void** args = stackalloc void*[9];
        args[0] = &dXInPlace; args[1] = &dGamma; args[2] = &dBeta; args[3] = &dResNull;
        args[4] = &n; args[5] = &channels; args[6] = &groups; args[7] = &eps; args[8] = &siluFlag;
        gpu.LaunchKernel(_fnGroupNormSiluNhwc, (uint)groups, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, "group_norm_silu_nhwc_f32");
    }

    internal void LaunchUpsample2xNhwc(IntPtr dSrcF32, IntPtr dTmpF16, IntPtr dTmp4F32, IntPtr dDstF32, int c, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        int n = h * w;
        LaunchF32ToF16(dSrcF32, dTmpF16, n * c);
        IntPtr dW = EnsureGpuRepeat4IdentityF16(c);
        IntPtr dZero = IntPtr.Zero;
        int outC = c * 4;
        void** gArgs = stackalloc void*[8];
        gArgs[0] = &dTmp4F32; gArgs[1] = &dTmpF16; gArgs[2] = &dW;
        gArgs[3] = &c; gArgs[4] = &outC; gArgs[5] = &n;
        gArgs[6] = &dZero; gArgs[7] = &dZero;
        gpu.LaunchKernel(_fnGemmF16Async, (uint)((outC + 127) / 128), (uint)((n + 127) / 128), 1, 256, 1, 1, 0, _stream, (IntPtr)gArgs, "gemm_f16_mma_async(up2x)");

        int t = 1;
        long total = (long)h * 2 * w * 2 * c;
        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dTmp4F32; pArgs[1] = &dDstF32;
        pArgs[2] = &t; pArgs[3] = &h; pArgs[4] = &w; pArgs[5] = &c;
        gpu.LaunchKernel(_fnPixelShuffle2xNhwc, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)pArgs, "pixel_shuffle_2x_nhwc_f32");
    }

    internal void LaunchVaeUnpatchifyRgb24Nhwc(IntPtr dFeat, IntPtr dRgb, int h, int w)
    {
        MediaGpuRuntime gpu = _gpu!;
        int t = 1, p = 1, pt = 1;
        long totalPx = (long)h * w;
        void** args = stackalloc void*[7];
        args[0] = &dFeat; args[1] = &dRgb;
        args[2] = &t; args[3] = &h; args[4] = &w; args[5] = &p; args[6] = &pt;
        gpu.LaunchKernel(_fnVaeUnpatchifyNhwc, (uint)((totalPx + 255) / 256), 1, 1, 256, 1, 1, 0, _stream, (IntPtr)args, "vae_unpatchify_rgb24_nhwc_f32");
    }

    internal void CopyDtoDAsync(IntPtr dDst, IntPtr dSrc, nuint bytes)
    {
        if (_ownsStream)
            _gpu!.Driver.Check(_gpu.Driver.MemcpyDtoDAsync(dDst, dSrc, bytes, _stream), "DtoD(musetalk)");
        else
            _gpu!.CopyDeviceToDevice(dDst, dSrc, bytes);
    }

    private GpuWeightEntry GetOrUploadGpuWeight(object key, float[] wF32, float[]? bias, int rows, int cols)
    {
        if (_gpuCache.TryGetValue(key, out GpuWeightEntry existing)) return existing;
        MediaGpuRuntime gpu = _gpu!;
        bool useQ8 = _useQ8Weights && gpu.SupportsGpuMatMul(GgufType.Q8_0) && gpu.IsMmaQ8Available && (cols % Ltx2WeightQuantizer.BlockSize) == 0;
        IntPtr dW;
        GgufType wType;
        nuint wBytes;
        if (useQ8)
        {
            wBytes = (nuint)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0);
            byte[] q8 = new byte[(int)wBytes];
            Ltx2WeightQuantizer.QuantizeFloatToQ8_0(wF32, q8, rows, cols);
            dW = gpu.AllocateDevice(wBytes);
            fixed (byte* pw = q8)
            {
                CopyHtoDAsync(dW, pw, wBytes);
                SyncStream();
            }
            wType = GgufType.Q8_0;
        }
        else
        {
            wBytes = (nuint)((long)rows * cols * sizeof(float));
            dW = gpu.AllocateDevice(wBytes);
            fixed (float* pw = wF32)
            {
                CopyHtoDAsync(dW, pw, wBytes);
                SyncStream();
            }
            wType = GgufType.F32;
        }
        _gpuAllocs.Add(dW);
        WeightCacheBytes += wBytes;

        IntPtr dB = IntPtr.Zero;
        if (bias != null)
        {
            nuint bBytes = (nuint)((long)bias.Length * sizeof(float));
            dB = gpu.AllocateDevice(bBytes);
            fixed (float* pb = bias)
            {
                CopyHtoDAsync(dB, pb, bBytes);
                SyncStream();
            }
            _gpuAllocs.Add(dB);
            WeightCacheBytes += bBytes;
        }

        UpdatePeak();
        var entry = new GpuWeightEntry(dW, dB, wType, rows, cols);
        _gpuCache[key] = entry;
        return entry;
    }

    private MetalWeightEntry GetOrUploadMetalWeight(object key, float[] wF32, float[]? bias, int rows, int cols)
    {
        if (_metalCache.TryGetValue(key, out MetalWeightEntry existing)) return existing;
        MetalContext ctx = _metalCtx!;
        bool useQ8 = _useQ8Weights && (cols % Ltx2WeightQuantizer.BlockSize) == 0;
        MetalBufferSlice sW;
        GgufType wType;
        nuint wBytes;
        if (useQ8)
        {
            wBytes = (nuint)Ltx2WeightQuantizer.GetEncodedByteSize(rows, cols, Ltx2WeightPrecision.Q8_0);
            byte[] q8 = new byte[(int)wBytes];
            Ltx2WeightQuantizer.QuantizeFloatToQ8_0(wF32, q8, rows, cols);
            sW = ctx.AllocateSlice(wBytes);
            q8.AsSpan().CopyTo(new Span<byte>((void*)sW.ContentsPtr, q8.Length));
            wType = GgufType.Q8_0;
        }
        else
        {
            wBytes = (nuint)((long)rows * cols * sizeof(float));
            sW = ctx.AllocateSlice(wBytes);
            wF32.AsSpan().CopyTo(new Span<float>((void*)sW.ContentsPtr, wF32.Length));
            wType = GgufType.F32;
        }
        _metalAllocs.Add(sW.ContentsPtr);
        WeightCacheBytes += wBytes;

        MetalBufferSlice sB = default;
        if (bias != null)
        {
            nuint bBytes = (nuint)((long)bias.Length * sizeof(float));
            sB = ctx.AllocateSlice(bBytes);
            bias.AsSpan().CopyTo(new Span<float>((void*)sB.ContentsPtr, bias.Length));
            _metalAllocs.Add(sB.ContentsPtr);
            WeightCacheBytes += bBytes;
        }

        UpdatePeak();
        var entry = new MetalWeightEntry(sW, sB, wType, rows, cols);
        _metalCache[key] = entry;
        return entry;
    }

    public void RunGemm(object key, float[] wF32, float[]? bias, float[] hostX, float[] hostY, int batch, int rows, int cols)
    {
        if (batch <= 0) return;

        if (_gpu != null && _gpuHeadroomOk)
        {
            MediaGpuRuntime gpu = _gpu;
            bool useFp16TensorCore = !_useQ8Weights && _fnGemmF16Async != IntPtr.Zero && _fnF32ToF16 != IntPtr.Zero && batch >= 16 && (cols & 31) == 0;
            const int MaxBatchChunk = 32768;
            int chunkBatch = Math.Min(batch, MaxBatchChunk);
            nuint xChunkBytes = checked((nuint)((long)chunkBatch * cols * sizeof(float)));
            nuint yChunkBytes = checked((nuint)((long)chunkBatch * rows * sizeof(float)));
            if (_dColCap < xChunkBytes) { if (_dCol != IntPtr.Zero) gpu.FreeDevice(_dCol); _dCol = gpu.AllocateDevice(xChunkBytes); _dColCap = xChunkBytes; }
            if (_dYCap < yChunkBytes) { if (_dY != IntPtr.Zero) gpu.FreeDevice(_dY); _dY = gpu.AllocateDevice(yChunkBytes); _dYCap = yChunkBytes; }
            if (useFp16TensorCore)
            {
                nuint x16Bytes = checked((nuint)((long)chunkBatch * cols * sizeof(ushort)));
                if (_dCol16Cap < x16Bytes) { if (_dCol16 != IntPtr.Zero) gpu.FreeDevice(_dCol16); _dCol16 = gpu.AllocateDevice(x16Bytes); _dCol16Cap = x16Bytes; }
            }
            UpdatePeak();

            if (useFp16TensorCore)
            {
                fixed (float* px = hostX) fixed (float* py = hostY)
                {
                    for (int b0 = 0; b0 < batch; b0 += MaxBatchChunk)
                    {
                        int cur = Math.Min(MaxBatchChunk, batch - b0);
                        nuint curXBytes = checked((nuint)((long)cur * cols * sizeof(float)));
                        nuint curYBytes = checked((nuint)((long)cur * rows * sizeof(float)));
                        CopyHtoDAsync(_dCol, px + (long)b0 * cols, curXBytes);
                        LaunchF32ToF16(_dCol, _dCol16, cur * cols);
                        LaunchGemmF16Async(_dCol16, _dY, IntPtr.Zero, key, wF32, bias, cur, rows, cols);
                        CopyDtoHAsync(py + (long)b0 * rows, _dY, curYBytes);
                        SyncStream();
                    }
                }
                return;
            }

            var entry = GetOrUploadGpuWeight(key, wF32, bias, rows, cols);

            fixed (float* px = hostX) fixed (float* py = hostY)
            {
                for (int b0 = 0; b0 < batch; b0 += MaxBatchChunk)
                {
                    int cur = Math.Min(MaxBatchChunk, batch - b0);
                    nuint curXBytes = checked((nuint)((long)cur * cols * sizeof(float)));
                    nuint curYBytes = checked((nuint)((long)cur * rows * sizeof(float)));
                    float* pCurX = px + (long)b0 * cols;
                    float* pCurY = py + (long)b0 * rows;
                    if (_ownsStream)
                    {
                        gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(_dCol, (IntPtr)pCurX, curXBytes, _stream), "HtoD(musetalk x)");
                        gpu.LaunchMatMulBatch(entry.Type, entry.DW, entry.DB, _dCol, _dY, cols, rows, cur, stream: _stream, allowMmaQ8: entry.Type == GgufType.Q8_0, allowWmma: false);
                        gpu.Driver.Check(gpu.Driver.MemcpyDtoHAsync((IntPtr)pCurY, _dY, curYBytes, _stream), "DtoH(musetalk y)");
                        gpu.Driver.Check(gpu.Driver.StreamSynchronize(_stream), "Sync(musetalk gemm)");
                    }
                    else
                    {
                        gpu.CopyToDevice(_dCol, (IntPtr)pCurX, curXBytes);
                        gpu.LaunchMatMulBatch(entry.Type, entry.DW, entry.DB, _dCol, _dY, cols, rows, cur, allowMmaQ8: entry.Type == GgufType.Q8_0, allowWmma: false);
                        gpu.Driver.Synchronize();
                        gpu.CopyToHost((IntPtr)pCurY, _dY, curYBytes);
                    }
                }
            }
            return;
        }

        if (IsMetalAccelerated)
        {
            MetalContext ctx = _metalCtx!;
            MetalInferenceKernels inf = _metalInf!;
            var entry = GetOrUploadMetalWeight(key, wF32, bias, rows, cols);
            nuint xBytes = checked((nuint)((long)batch * cols * sizeof(float)));
            nuint yBytes = checked((nuint)((long)batch * rows * sizeof(float)));
            if (_sColCap < xBytes) { if (!_sCol.IsEmpty) ctx.FreeDevice(_sCol.ContentsPtr); _sCol = ctx.AllocateSlice(xBytes); _sColCap = xBytes; }
            if (_sYCap < yBytes) { if (!_sY.IsEmpty) ctx.FreeDevice(_sY.ContentsPtr); _sY = ctx.AllocateSlice(yBytes); _sYCap = yBytes; }
            UpdatePeak();
            hostX.AsSpan(0, batch * cols).CopyTo(new Span<float>((void*)_sCol.ContentsPtr, batch * cols));
            ctx.BeginBatch();
            try
            {
                inf.LinearGemm(entry.Type, entry.SW, _sCol, entry.SB, _sY,
                    (uint)batch, (uint)rows, (uint)cols, hasBias: bias != null, accumulate: false, scale: 1.0f, useFp16TensorCore: true);
                ctx.EndBatchAndWait();
            }
            catch { ctx.CancelBatch(); throw; }
            new ReadOnlySpan<float>((void*)_sY.ContentsPtr, batch * rows).CopyTo(hostY.AsSpan(0, batch * rows));
            return;
        }

        // SIMD CPU fallback: Y[b, r] = bias[r] + dot(X[b, :], W[r, :])
        Parallel.For(0, batch, b =>
        {
            int xOff = b * cols;
            int yOff = b * rows;
            for (int r = 0; r < rows; r++)
            {
                int wOff = r * cols;
                float acc = bias != null ? bias[r] : 0f;
                int c = 0;
                if (Vector.IsHardwareAccelerated)
                {
                    int step = Vector<float>.Count;
                    var vAcc = Vector<float>.Zero;
                    for (; c <= cols - step; c += step)
                        vAcc += new Vector<float>(hostX, xOff + c) * new Vector<float>(wF32, wOff + c);
                    acc += Vector.Sum(vAcc);
                }
                for (; c < cols; c++) acc += hostX[xOff + c] * wF32[wOff + c];
                hostY[yOff + r] = acc;
            }
        });
    }

    public float[] LinearBatch(float[] x, int batch, LinearLayer layer)
    {
        var y = new float[checked(batch * layer.OutC)];
        RunGemm(layer, layer.W, layer.B, x, y, batch, layer.OutC, layer.InC);
        return y;
    }

    public (float[] Out, int OutH, int OutW) Conv2d(
        float[] x, int inC, int h, int w, Conv2dLayer conv,
        int stride = 1, int padTop = -1, int padBottom = -1, int padLeft = -1, int padRight = -1)
    {
        int kH = conv.KH, kW = conv.KW, outC = conv.OutC;
        int pt = padTop >= 0 ? padTop : kH / 2;
        int pb = padBottom >= 0 ? padBottom : kH / 2;
        int pl = padLeft >= 0 ? padLeft : kW / 2;
        int pr = padRight >= 0 ? padRight : kW / 2;

        int outH = (h + pt + pb - kH) / stride + 1;
        int outW = (w + pl + pr - kW) / stride + 1;
        int hw = h * w;
        int outHw = outH * outW;
        var y = new float[checked(outC * outHw)];

        // Direct GPU planar / NHWC Tensor-Core Conv2d fast paths (zero CPU im2col, zero WDDM VRAM syscall!)
        if (_gpu != null && _gpuHeadroomOk)
        {
            bool is3x3Pad1 = kH == 3 && kW == 3 && stride == 1 && pt == 1 && pb == 1 && pl == 1 && pr == 1;
            bool is1x1 = kH == 1 && kW == 1 && stride == 1 && pt == 0 && pb == 0 && pl == 0 && pr == 0 && _fnConv2d1x1 != IntPtr.Zero;

            if (is3x3Pad1 && !_useQ8Weights && _fnConv3dImplicit != IntPtr.Zero && _fnF32ToF16 != IntPtr.Zero && (inC & 7) == 0 && outC >= 32)
            {
                int inElems = checked(hw * inC);
                int outElems = checked(outHw * outC);
                float[] nhwcIn = RentCol(inElems);
                float[] nhwcOut = RentY(outElems);
                Parallel.For(0, hw, p =>
                {
                    int dst = p * inC;
                    for (int ch = 0; ch < inC; ch++) nhwcIn[dst + ch] = x[ch * hw + p];
                });

                nuint xBytes = checked((nuint)((long)inElems * sizeof(float)));
                nuint x16Bytes = checked((nuint)((long)inElems * sizeof(ushort)));
                nuint yBytes = checked((nuint)((long)outElems * sizeof(float)));
                if (_dColCap < xBytes) { if (_dCol != IntPtr.Zero) _gpu.FreeDevice(_dCol); _dCol = _gpu.AllocateDevice(xBytes); _dColCap = xBytes; }
                if (_dCol16Cap < x16Bytes) { if (_dCol16 != IntPtr.Zero) _gpu.FreeDevice(_dCol16); _dCol16 = _gpu.AllocateDevice(x16Bytes); _dCol16Cap = x16Bytes; }
                if (_dYCap < yBytes) { if (_dY != IntPtr.Zero) _gpu.FreeDevice(_dY); _dY = _gpu.AllocateDevice(yBytes); _dYCap = yBytes; }
                UpdatePeak();
                fixed (float* px = nhwcIn, py = nhwcOut)
                {
                    CopyHtoDAsync(_dCol, px, xBytes);
                    LaunchF32ToF16(_dCol, _dCol16, inElems);
                    LaunchConv2dImplicitF16(_dCol16, _dY, IntPtr.Zero, conv, 1, h, w);
                    CopyDtoHAsync(py, _dY, yBytes);
                    SyncStream();
                }
                Parallel.For(0, outC, oc =>
                {
                    int dst = oc * outHw;
                    for (int p = 0; p < outHw; p++) y[dst + p] = nhwcOut[p * outC + oc];
                });
                return (y, outH, outW);
            }

            if ((is3x3Pad1 && _fnConv2d3x3 != IntPtr.Zero) || is1x1)
            {
                nuint xBytes = checked((nuint)((long)inC * hw * sizeof(float)));
                nuint yBytes = checked((nuint)((long)outC * outHw * sizeof(float)));
                if (_dColCap < xBytes) { if (_dCol != IntPtr.Zero) _gpu.FreeDevice(_dCol); _dCol = _gpu.AllocateDevice(xBytes); _dColCap = xBytes; }
                if (_dYCap < yBytes) { if (_dY != IntPtr.Zero) _gpu.FreeDevice(_dY); _dY = _gpu.AllocateDevice(yBytes); _dYCap = yBytes; }
                UpdatePeak();
                fixed (float* px = x, py = y)
                {
                    CopyHtoDAsync(_dCol, px, xBytes);
                    if (is3x3Pad1) LaunchConv3x3(_dCol, _dY, conv, h, w);
                    else LaunchConv1x1(_dCol, _dY, conv.W, conv.B, inC, outC, hw);
                    CopyDtoHAsync(py, _dY, yBytes);
                    SyncStream();
                }
                return (y, outH, outW);
            }
        }

        if (kH == 1 && kW == 1 && stride == 1 && pt == 0 && pb == 0 && pl == 0 && pr == 0)
        {
            float[] col1 = RentCol(checked(outHw * inC));
            float[] yNT1 = RentY(checked(outHw * outC));
            Parallel.For(0, outHw, p =>
            {
                int row = p * inC;
                for (int ic = 0; ic < inC; ic++) col1[row + ic] = x[ic * hw + p];
            });
            RunGemm(conv, conv.W, conv.B, col1, yNT1, outHw, outC, inC);
            Parallel.For(0, outC, oc =>
            {
                int dst = oc * outHw;
                for (int p = 0; p < outHw; p++) y[dst + p] = yNT1[p * outC + oc];
            });
            return (y, outH, outW);
        }

        int kCols = inC * kH * kW;
        int chunkH = Math.Clamp((int)(MaxIm2ColFloats / Math.Max(1L, (long)outW * kCols)), 1, Math.Max(1, outH));
        int maxN = chunkH * outW;
        float[] col = RentCol(checked(maxN * kCols));
        float[] yNT = RentY(checked(maxN * outC));

        for (int y0 = 0; y0 < outH; y0 += chunkH)
        {
            int hc = Math.Min(chunkH, outH - y0);
            int n = hc * outW;
            Parallel.For(0, hc, ly =>
            {
                int oy = y0 + ly;
                int iyBase = oy * stride - pt;
                for (int ox = 0; ox < outW; ox++)
                {
                    int ixBase = ox * stride - pl;
                    int rowBase = (ly * outW + ox) * kCols;
                    int idx = 0;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        int xBase = ic * hw;
                        for (int ky = 0; ky < kH; ky++)
                        {
                            int iy = iyBase + ky;
                            if ((uint)iy >= (uint)h)
                            {
                                for (int kx = 0; kx < kW; kx++) col[rowBase + idx++] = 0f;
                                continue;
                            }
                            int xRow = xBase + iy * w;
                            for (int kx = 0; kx < kW; kx++)
                            {
                                int ix = ixBase + kx;
                                col[rowBase + idx++] = (uint)ix < (uint)w ? x[xRow + ix] : 0f;
                            }
                        }
                    }
                }
            });

            RunGemm(conv, conv.W, conv.B, col, yNT, n, outC, kCols);

            int outOff = y0 * outW;
            Parallel.For(0, outC, oc =>
            {
                int dstOff = oc * outHw + outOff;
                for (int pos = 0; pos < n; pos++)
                    y[dstOff + pos] = yNT[pos * outC + oc];
            });
        }

        return (y, outH, outW);
    }

    public static float[] GroupNorm(float[] x, int c, int h, int w, GroupNormLayer gn, bool silu = false)
    {
        int hw = h * w;
        int groups = Math.Max(1, Math.Min(gn.NumGroups, c));
        int chPerGroup = c / groups;
        int groupSize = chPerGroup * hw;
        var y = new float[x.Length];

        Parallel.For(0, groups, g =>
        {
            int c0 = g * chPerGroup;
            double sum = 0.0, sumSq = 0.0;
            int step = Vector<float>.Count;
            for (int lc = 0; lc < chPerGroup; lc++)
            {
                int off = (c0 + lc) * hw;
                int p = 0;
                if (Vector.IsHardwareAccelerated && hw >= step)
                {
                    var vSum = Vector<float>.Zero;
                    var vSq = Vector<float>.Zero;
                    for (; p <= hw - step; p += step)
                    {
                        var v = new Vector<float>(x, off + p);
                        vSum += v;
                        vSq += v * v;
                    }
                    sum += Vector.Sum(vSum);
                    sumSq += Vector.Sum(vSq);
                }
                for (; p < hw; p++)
                {
                    float v = x[off + p];
                    sum += v;
                    sumSq += (double)v * v;
                }
            }
            double mean = sum / groupSize;
            double var = Math.Max(0.0, sumSq / groupSize - mean * mean);
            float invStd = 1f / MathF.Sqrt((float)var + gn.Eps);
            float mF = (float)mean;

            for (int lc = 0; lc < chPerGroup; lc++)
            {
                int ch = c0 + lc;
                float gamma = gn.W[ch];
                float beta = gn.B[ch];
                int off = ch * hw;
                if (!silu && Vector.IsHardwareAccelerated && hw >= step)
                {
                    var vMean = new Vector<float>(mF);
                    var vScale = new Vector<float>(invStd * gamma);
                    var vBeta = new Vector<float>(beta);
                    int p = 0;
                    for (; p <= hw - step; p += step)
                    {
                        var v = new Vector<float>(x, off + p);
                        ((v - vMean) * vScale + vBeta).CopyTo(y, off + p);
                    }
                    for (; p < hw; p++)
                        y[off + p] = (x[off + p] - mF) * invStd * gamma + beta;
                }
                else
                {
                    for (int p = 0; p < hw; p++)
                    {
                        float v = (x[off + p] - mF) * invStd * gamma + beta;
                        if (silu) v /= 1f + MathF.Exp(-v);
                        y[off + p] = v;
                    }
                }
            }
        });
        return y;
    }

    public static float[] LayerNormRows(float[] x, int rows, int dim, LayerNormLayer ln)
    {
        var y = new float[x.Length];
        Parallel.For(0, rows, r =>
        {
            int off = r * dim;
            double sum = 0.0, sumSq = 0.0;
            for (int i = 0; i < dim; i++)
            {
                float v = x[off + i];
                sum += v;
                sumSq += (double)v * v;
            }
            double mean = sum / dim;
            double var = Math.Max(0.0, sumSq / dim - mean * mean);
            float invStd = 1f / MathF.Sqrt((float)var + ln.Eps);
            float mF = (float)mean;
            for (int i = 0; i < dim; i++)
                y[off + i] = (x[off + i] - mF) * invStd * ln.W[i] + ln.B[i];
        });
        return y;
    }

    public static void SiluInPlace(float[] x)
    {
        int n = x.Length;
        if (n >= 65536) { Parallel.For(0, n, i => x[i] /= 1f + MathF.Exp(-x[i])); return; }
        for (int i = 0; i < n; i++) x[i] /= 1f + MathF.Exp(-x[i]);
    }

    public static float[] GegluSplit(float[] x, int rows, int innerDim)
    {
        int srcStride = innerDim * 2;
        var y = new float[checked(rows * innerDim)];
        Parallel.For(0, rows, r =>
        {
            int sOff = r * srcStride;
            int dOff = r * innerDim;
            for (int i = 0; i < innerDim; i++)
            {
                float h = x[sOff + i];
                float g = x[sOff + innerDim + i];
                // Exact GELU via erf approximation (matches torch.nn.functional.gelu(approximate="none"))
                float gelu = 0.5f * g * (1f + ErfApprox(g * 0.7071067811865476f));
                y[dOff + i] = h * gelu;
            }
        });
        return y;
    }

    private static float ErfApprox(float x)
    {
        float sign = x < 0f ? -1f : 1f;
        float ax = MathF.Abs(x);
        float t = 1f / (1f + 0.3275911f * ax);
        float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        return sign * (1f - poly * MathF.Exp(-ax * ax));
    }

    public static void AddInPlace(float[] dst, float[] src)
    {
        int n = dst.Length;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int step = Vector<float>.Count;
            for (; i <= n - step; i += step)
                (new Vector<float>(dst, i) + new Vector<float>(src, i)).CopyTo(dst, i);
        }
        for (; i < n; i++) dst[i] += src[i];
    }

    public static void AddChannelBiasInPlace(float[] dst, float[] bias, int c, int hw)
    {
        Parallel.For(0, c, ch =>
        {
            float b = bias[ch];
            int off = ch * hw;
            for (int p = 0; p < hw; p++) dst[off + p] += b;
        });
    }

    public static float[] ConcatChannels(float[] a, int cA, float[] b, int cB, int hw)
    {
        var outArr = new float[checked((cA + cB) * hw)];
        Array.Copy(a, 0, outArr, 0, cA * hw);
        Array.Copy(b, 0, outArr, cA * hw, cB * hw);
        return outArr;
    }

    public static float[] Upsample2xNearest(float[] x, int c, int h, int w)
    {
        int outH = h * 2, outW = w * 2;
        int hw = h * w, outHw = outH * outW;
        var y = new float[checked(c * outHw)];
        Parallel.For(0, c, ch =>
        {
            int sBase = ch * hw;
            int dBase = ch * outHw;
            for (int iy = 0; iy < h; iy++)
            {
                int sr = sBase + iy * w;
                int dr0 = dBase + (iy * 2) * outW;
                int dr1 = dr0 + outW;
                for (int ix = 0; ix < w; ix++)
                {
                    float v = x[sr + ix];
                    int dx = ix * 2;
                    y[dr0 + dx] = v;
                    y[dr0 + dx + 1] = v;
                    y[dr1 + dx] = v;
                    y[dr1 + dx + 1] = v;
                }
            }
        });
        return y;
    }

    public static float[] MultiHeadAttention(
        float[] q, float[] k, float[] v, int qLen, int kvLen, int dim, int numHeads)
    {
        int headDim = dim / numHeads;
        float scale = 1f / MathF.Sqrt(headDim);
        var outArr = new float[checked(qLen * dim)];
        int step = Vector<float>.Count;
        bool useVec = Vector.IsHardwareAccelerated && headDim >= step;

        Parallel.For(0, qLen, qi =>
        {
            Span<float> scores = kvLen <= 1024 ? stackalloc float[kvLen] : new float[kvLen];
            int qRowBase = qi * dim;
            int oRowBase = qi * dim;
            for (int h = 0; h < numHeads; h++)
            {
                int hOff = h * headDim;
                int qOff = qRowBase + hOff;
                float maxS = float.NegativeInfinity;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    int kOff = ki * dim + hOff;
                    float dot = 0f;
                    int d = 0;
                    if (useVec)
                    {
                        var vDot = Vector<float>.Zero;
                        for (; d <= headDim - step; d += step)
                            vDot += new Vector<float>(q, qOff + d) * new Vector<float>(k, kOff + d);
                        dot = Vector.Sum(vDot);
                    }
                    for (; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
                    float s = dot * scale;
                    scores[ki] = s;
                    if (s > maxS) maxS = s;
                }
                float sumExp = 0f;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    float e = MathF.Exp(scores[ki] - maxS);
                    scores[ki] = e;
                    sumExp += e;
                }
                float invSum = 1f / MathF.Max(1e-12f, sumExp);
                int oOff = oRowBase + hOff;
                for (int d = 0; d < headDim; d++) outArr[oOff + d] = 0f;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    float w = scores[ki] * invSum;
                    int vOff = ki * dim + hOff;
                    int d = 0;
                    if (useVec)
                    {
                        var vw = new Vector<float>(w);
                        for (; d <= headDim - step; d += step)
                            (new Vector<float>(outArr, oOff + d) + vw * new Vector<float>(v, vOff + d)).CopyTo(outArr, oOff + d);
                    }
                    for (; d < headDim; d++)
                        outArr[oOff + d] += w * v[vOff + d];
                }
            }
        });
        return outArr;
    }

    public static float[] ChannelFirstToRowMajor(float[] x, int c, int hw)
    {
        var outArr = new float[checked(c * hw)];
        Parallel.For(0, hw, p =>
        {
            int dst = p * c;
            for (int ch = 0; ch < c; ch++) outArr[dst + ch] = x[ch * hw + p];
        });
        return outArr;
    }

    public static float[] RowMajorToChannelFirst(float[] x, int c, int hw)
    {
        var outArr = new float[checked(c * hw)];
        Parallel.For(0, c, ch =>
        {
            int dst = ch * hw;
            for (int p = 0; p < hw; p++) outArr[dst + p] = x[p * c + ch];
        });
        return outArr;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_gpu != null)
        {
            if (_ownsStream && _stream != IntPtr.Zero) _gpu.Driver.StreamDestroy(_stream);
            if (_dCol != IntPtr.Zero) _gpu.FreeDevice(_dCol);
            if (_dCol16 != IntPtr.Zero) _gpu.FreeDevice(_dCol16);
            if (_dY != IntPtr.Zero) _gpu.FreeDevice(_dY);
            foreach (var ptr in _gpuAllocs) _gpu.FreeDevice(ptr);
            _gpuAllocs.Clear();
            _gpuCache.Clear();
            _gpuF32Cache.Clear();
            _gpuF16Cache.Clear();
            _gpuConvTapF16Cache.Clear();
            _gpuRepeat4F16Cache.Clear();
            _gpu.Dispose();
            _gpu = null;
        }
        if (_metalCtx != null)
        {
            if (!_sCol.IsEmpty) _metalCtx.FreeDevice(_sCol.ContentsPtr);
            if (!_sY.IsEmpty) _metalCtx.FreeDevice(_sY.ContentsPtr);
            foreach (var ptr in _metalAllocs) _metalCtx.FreeDevice(ptr);
            _metalAllocs.Clear();
            _metalCache.Clear();
            _metalInf?.Dispose();
            _metalInf = null;
            _metalCtx.Dispose();
            _metalCtx = null;
        }
        if (_hostCol != null) { ArrayPool<float>.Shared.Return(_hostCol); _hostCol = null; }
        if (_hostY != null) { ArrayPool<float>.Shared.Return(_hostY); _hostY = null; }
    }
}
