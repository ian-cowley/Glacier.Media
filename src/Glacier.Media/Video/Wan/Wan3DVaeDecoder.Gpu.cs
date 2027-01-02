namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using Glacier.Inference.Diagnostics;

public unsafe sealed partial class Wan3DVaeDecoder
{
    private MediaGpuRuntime? _gpu;
    private IntPtr _fnConv2d3x3;
    private IntPtr _fnConv2d1x1;
    private IntPtr _fnUpsample2x;
    private IntPtr _fnTensorAdd;
    private IntPtr _fnVaeClampRgb;
    private IntPtr _fnWanRmsNormSilu;
    private IntPtr _fnWanSpatialAttn;
    private IntPtr _fnWanSpatialAttnFast;
    private IntPtr _fnConv3dImplicit;
    private IntPtr _fnGemmF16Async;
    private IntPtr _fnF32ToF16;
    private IntPtr _fnTransposeTcToCt;
    private IntPtr _fnNchwToNhwcF16;
    private IntPtr _fnNhwcToNchwF32;

    private bool HasFusedNhwcTranspose =>
        _fnNchwToNhwcF16 != IntPtr.Zero && _fnNhwcToNchwF32 != IntPtr.Zero;

    private bool UseFp16TensorCore =>
        _fnConv3dImplicit != IntPtr.Zero &&
        _fnGemmF16Async != IntPtr.Zero &&
        (HasFusedNhwcTranspose || (_fnF32ToF16 != IntPtr.Zero && _fnTransposeTcToCt != IntPtr.Zero));

    private readonly Dictionary<string, IntPtr> _gpuWeights = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (IntPtr W0, IntPtr W1, IntPtr W2)> _gpuDeinterleavedWeights = new(StringComparer.Ordinal);
    private readonly Dictionary<string, IntPtr> _gpuWeightsF16 = new(StringComparer.Ordinal);
    private readonly Dictionary<string, IntPtr> _gpuConv2dTapF16 = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (IntPtr W0, IntPtr W1, IntPtr W2)> _gpuDeinterleavedTapF16 = new(StringComparer.Ordinal);

    public bool IsGpuAccelerated => _gpu != null || IsMetalAccelerated;
    public bool IsFp16TensorCoreEnabled => _gpu != null && UseFp16TensorCore;
    public string? GpuDeviceName => _gpu?.DeviceName ?? _metalCtx?.DeviceName;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : (IsMetalAccelerated ? "Metal" : "Cpu");

    /// <summary>
    /// Maximum latent spatial tile edge (in latent cells, 8 pixels/cell) for automatic GPU spatial-temporal
    /// tiled decoding. Default <c>28</c> (224×224 pixel tiles, <c>HW = 50,176 &lt;= 65,535</c>) keeps every stage
    /// within the <c>qwen3_transpose_tc_to_ct_f32</c> gridY limit for FP16 Tensor-Core decoding while capping
    /// feature cache VRAM even at 480p and 720p. Set to <c>0</c> to disable automatic spatial tiling.
    /// </summary>
    public int MaxGpuTileLatentSize { get; set; } = 28;

    /// <summary>
    /// Minimum spatial tile overlap (in latent cells, 8 pixels/cell) blended with C¹ raised-cosine weights
    /// in continuous FP32 planar RGB space before 8-bit quantization. Default <c>8</c> (64 px).
    /// </summary>
    public int GpuTileOverlapLatent { get; set; } = 8;

    private void InitializeGpuRuntime(MediaDevicePreference devicePreference)
    {
        if (devicePreference == MediaDevicePreference.Cpu)
            return;

        MediaGpuRuntime? runtime = MediaGpuRuntime.TryAcquire(devicePreference);
        if (runtime == null)
        {
            TryInitMetal(devicePreference);
            return;
        }

        try
        {
            _gpu = runtime;
            _fnConv2d3x3 = _gpu.GetFunction("conv2d_3x3");
            _fnConv2d1x1 = _gpu.GetFunction("conv2d_1x1");
            _fnUpsample2x = _gpu.GetFunction("upsample2x_nearest");
            _fnTensorAdd = _gpu.GetFunction("tensor_add");
            _fnVaeClampRgb = _gpu.GetFunction("vae_clamp_rgb");
            _fnWanRmsNormSilu = _gpu.GetFunction("wan_rmsnorm_silu");
            _fnWanSpatialAttn = _gpu.GetFunction("wan_spatial_attention");
            _fnWanSpatialAttnFast = _gpu.TryGetFunction("wan_spatial_attention_fast");
            _fnConv3dImplicit = _gpu.TryGetFunction("conv3d_k3_implicit_f16_mma");
            _fnGemmF16Async = _gpu.TryGetFunction("gemm_f16_mma_async");
            _fnF32ToF16 = _gpu.TryGetFunction("f32_to_f16_batch");
            _fnTransposeTcToCt = _gpu.TryGetFunction("qwen3_transpose_tc_to_ct_f32");
            _fnNchwToNhwcF16 = _gpu.TryGetFunction("nchw_f32_to_nhwc_f16");
            _fnNhwcToNchwF32 = _gpu.TryGetFunction("nhwc_f32_to_nchw_f32");
            GlacierDiagnostics.LogInformation(
                $"[Wan3DVaeDecoder] Initialized {_gpu.ActiveBackend} backend on {_gpu.DeviceName} ({_gpu.ArchString}, FP16-MMA={UseFp16TensorCore}, FusedNHWC={HasFusedNhwcTranspose}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning(
                $"[Wan3DVaeDecoder] GPU init skipped [{ex.GetType().Name}]: {ex.Message}, falling back to CPU SIMD.", ex);
            _gpu?.Dispose();
            _gpu = null;
        }
    }

    private void DisposeGpuResources()
    {
        if (_gpu == null) return;

        foreach (var kvp in _gpuWeights)
        {
            if (kvp.Value != IntPtr.Zero) _gpu.FreeDevice(kvp.Value);
        }
        _gpuWeights.Clear();

        foreach (var kvp in _gpuDeinterleavedWeights)
        {
            if (kvp.Value.W0 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W0);
            if (kvp.Value.W1 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W1);
            if (kvp.Value.W2 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W2);
        }
        _gpuDeinterleavedWeights.Clear();

        foreach (var kvp in _gpuWeightsF16)
        {
            if (kvp.Value != IntPtr.Zero) _gpu.FreeDevice(kvp.Value);
        }
        _gpuWeightsF16.Clear();

        foreach (var kvp in _gpuConv2dTapF16)
        {
            if (kvp.Value != IntPtr.Zero) _gpu.FreeDevice(kvp.Value);
        }
        _gpuConv2dTapF16.Clear();

        foreach (var kvp in _gpuDeinterleavedTapF16)
        {
            if (kvp.Value.W0 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W0);
            if (kvp.Value.W1 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W1);
            if (kvp.Value.W2 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W2);
        }
        _gpuDeinterleavedTapF16.Clear();

        _gpu.Dispose();
        _gpu = null;
    }

    private sealed class GpuFrame
    {
        public IntPtr Ptr { get; private set; }
        public nuint Capacity { get; private set; }
        public int RefCount { get; private set; } = 1;
        private readonly HashSet<GpuFrame> _activeSet;

        public GpuFrame(IntPtr ptr, nuint capacity, HashSet<GpuFrame> activeSet)
        {
            Ptr = ptr;
            Capacity = capacity;
            _activeSet = activeSet;
            _activeSet.Add(this);
        }

        public GpuFrame Retain()
        {
            RefCount++;
            return this;
        }

        public void Release(MediaGpuBufferPool pool)
        {
            if (RefCount <= 0) return;
            RefCount--;
            if (RefCount == 0 && Ptr != IntPtr.Zero)
            {
                pool.Return(Ptr, Capacity);
                Ptr = IntPtr.Zero;
                Capacity = 0;
                _activeSet.Remove(this);
            }
        }

        public void ForceReturn(MediaGpuBufferPool pool)
        {
            if (Ptr != IntPtr.Zero)
            {
                pool.Return(Ptr, Capacity);
                Ptr = IntPtr.Zero;
                Capacity = 0;
            }
            RefCount = 0;
        }
    }

    private sealed class GpuCausalFeatureCache
    {
        private readonly Dictionary<string, (GpuFrame? T0, GpuFrame? T1)> _slots = new(StringComparer.Ordinal);

        public (GpuFrame? T0, GpuFrame? T1) GetPastFrames(string prefix)
            => _slots.TryGetValue(prefix, out var pair) ? pair : (null, null);

        public void MarkTimeConvRep(string prefix, MediaGpuBufferPool pool)
        {
            if (_slots.TryGetValue(prefix, out var old))
            {
                old.T0?.Release(pool);
                old.T1?.Release(pool);
            }
            _slots[prefix] = (null, null);
        }

        public void Update(string prefix, GpuFrame? t0, GpuFrame? t1, MediaGpuBufferPool pool)
        {
            t0?.Retain();
            t1?.Retain();
            if (_slots.TryGetValue(prefix, out var old))
            {
                old.T0?.Release(pool);
                old.T1?.Release(pool);
            }
            _slots[prefix] = (t0, t1);
        }

        public void Clear(MediaGpuBufferPool pool)
        {
            foreach (var kvp in _slots.Values)
            {
                kvp.T0?.Release(pool);
                kvp.T1?.Release(pool);
            }
            _slots.Clear();
        }
    }

    private static void ReleaseFrames(List<GpuFrame> frames, MediaGpuBufferPool pool)
    {
        for (int i = 0; i < frames.Count; i++)
        {
            frames[i].Release(pool);
        }
    }

    private IntPtr GetGpuWeight(string name)
    {
        if (_gpuWeights.TryGetValue(name, out var d)) return d;

        float[] data = LoadTensorFloats(_weights, name);
        nuint bytes = (nuint)((long)data.Length * sizeof(float));
        IntPtr dMem = _gpu!.AllocateDevice(bytes);
        fixed (float* p = data)
        {
            _gpu.CopyToDevice(dMem, (IntPtr)p, bytes);
        }
        _gpuWeights[name] = dMem;
        return dMem;
    }

    private IntPtr? TryGetGpuWeight(string name)
    {
        if (_gpuWeights.TryGetValue(name, out var d)) return d;
        if (!_weights.ContainsTensor(name)) return null;
        return GetGpuWeight(name);
    }

    private (IntPtr W0, IntPtr W1, IntPtr W2) GetGpuDeinterleavedWeight(string name, int outC, int inC, int spatialKernelSize)
    {
        if (_gpuDeinterleavedWeights.TryGetValue(name, out var cached)) return cached;

        float[] raw = LoadTensorFloats(_weights, name);
        int sliceLen = checked(outC * inC * spatialKernelSize);
        int expectedLen = checked(sliceLen * 3);
        if (raw.Length != expectedLen)
            throw new InvalidDataException($"Tensor '{name}' length {raw.Length} does not match expected {expectedLen} ({outC}x{inC}x3x{spatialKernelSize}).");

        float[] w0 = new float[sliceLen];
        float[] w1 = new float[sliceLen];
        float[] w2 = new float[sliceLen];

        int pairs = outC * inC;
        for (int p = 0; p < pairs; p++)
        {
            int srcBase = p * 3 * spatialKernelSize;
            int dstBase = p * spatialKernelSize;
            Array.Copy(raw, srcBase, w0, dstBase, spatialKernelSize);
            Array.Copy(raw, srcBase + spatialKernelSize, w1, dstBase, spatialKernelSize);
            Array.Copy(raw, srcBase + 2 * spatialKernelSize, w2, dstBase, spatialKernelSize);
        }

        nuint sliceBytes = (nuint)((long)sliceLen * sizeof(float));
        IntPtr d0 = _gpu!.AllocateDevice(sliceBytes);
        IntPtr d1 = IntPtr.Zero;
        IntPtr d2 = IntPtr.Zero;
        try
        {
            d1 = _gpu.AllocateDevice(sliceBytes);
            d2 = _gpu.AllocateDevice(sliceBytes);
            fixed (float* p0 = w0, p1 = w1, p2 = w2)
            {
                _gpu.CopyToDevice(d0, (IntPtr)p0, sliceBytes);
                _gpu.CopyToDevice(d1, (IntPtr)p1, sliceBytes);
                _gpu.CopyToDevice(d2, (IntPtr)p2, sliceBytes);
            }
        }
        catch
        {
            if (d0 != IntPtr.Zero) _gpu.FreeDevice(d0);
            if (d1 != IntPtr.Zero) _gpu.FreeDevice(d1);
            if (d2 != IntPtr.Zero) _gpu.FreeDevice(d2);
            throw;
        }

        var tuple = (d0, d1, d2);
        _gpuDeinterleavedWeights[name] = tuple;
        return tuple;
    }

    private static ushort ToHalfBitsClamped(float v)
        => BitConverter.HalfToUInt16Bits((Half)Math.Clamp(v, -65504.0f, 65504.0f));

    private IntPtr GetGpuWeightF16(string name)
    {
        if (_gpuWeightsF16.TryGetValue(name, out var cached)) return cached;

        float[] raw = LoadTensorFloats(_weights, name);
        ushort[] f16 = new ushort[raw.Length];
        if (raw.Length >= 65536)
            System.Threading.Tasks.Parallel.For(0, raw.Length, i => f16[i] = ToHalfBitsClamped(raw[i]));
        else
            for (int i = 0; i < raw.Length; i++) f16[i] = ToHalfBitsClamped(raw[i]);

        nuint bytes = (nuint)((long)f16.Length * sizeof(ushort));
        IntPtr dMem = _gpu!.AllocateDevice(bytes);
        fixed (ushort* p = f16)
        {
            _gpu.CopyToDevice(dMem, (IntPtr)p, bytes);
        }
        _gpuWeightsF16[name] = dMem;
        return dMem;
    }

    private IntPtr GetGpuConv2dTapWeightF16(string name, int outC, int inC)
    {
        if (_gpuConv2dTapF16.TryGetValue(name, out var cached)) return cached;

        float[] raw = LoadTensorFloats(_weights, name);
        int tapStride = checked(outC * inC);
        int expectedLen = checked(9 * tapStride);
        if (raw.Length != expectedLen)
            throw new InvalidDataException($"Tensor '{name}' length {raw.Length} does not match expected {expectedLen} ({outC}x{inC}x3x3).");

        ushort[] f16 = new ushort[expectedLen];
        System.Threading.Tasks.Parallel.For(0, outC, oc =>
        {
            for (int ic = 0; ic < inC; ic++)
            {
                int srcBase = (oc * inC + ic) * 9;
                int dstBase = oc * inC + ic;
                for (int tap = 0; tap < 9; tap++)
                    f16[tap * tapStride + dstBase] = ToHalfBitsClamped(raw[srcBase + tap]);
            }
        });

        nuint bytes = (nuint)((long)expectedLen * sizeof(ushort));
        IntPtr dMem = _gpu!.AllocateDevice(bytes);
        fixed (ushort* p = f16)
        {
            _gpu.CopyToDevice(dMem, (IntPtr)p, bytes);
        }
        _gpuConv2dTapF16[name] = dMem;
        return dMem;
    }

    private (IntPtr W0, IntPtr W1, IntPtr W2) GetGpuDeinterleavedTapWeightsF16(string name, int outC, int inC)
    {
        if (_gpuDeinterleavedTapF16.TryGetValue(name, out var cached)) return cached;

        float[] raw = LoadTensorFloats(_weights, name);
        int tapStride = checked(outC * inC);
        int sliceLen = checked(9 * tapStride);
        int expectedLen = checked(3 * sliceLen);
        if (raw.Length != expectedLen)
            throw new InvalidDataException($"Tensor '{name}' length {raw.Length} does not match expected {expectedLen} ({outC}x{inC}x3x3x3).");

        ushort[] w0 = new ushort[sliceLen];
        ushort[] w1 = new ushort[sliceLen];
        ushort[] w2 = new ushort[sliceLen];

        System.Threading.Tasks.Parallel.For(0, outC, oc =>
        {
            for (int ic = 0; ic < inC; ic++)
            {
                int pairIdx = oc * inC + ic;
                int srcBase = pairIdx * 27;
                for (int tap = 0; tap < 9; tap++)
                {
                    int dstIdx = tap * tapStride + pairIdx;
                    w0[dstIdx] = ToHalfBitsClamped(raw[srcBase + tap]);
                    w1[dstIdx] = ToHalfBitsClamped(raw[srcBase + 9 + tap]);
                    w2[dstIdx] = ToHalfBitsClamped(raw[srcBase + 18 + tap]);
                }
            }
        });

        nuint sliceBytes = (nuint)((long)sliceLen * sizeof(ushort));
        IntPtr d0 = _gpu!.AllocateDevice(sliceBytes);
        IntPtr d1 = IntPtr.Zero;
        IntPtr d2 = IntPtr.Zero;
        try
        {
            d1 = _gpu.AllocateDevice(sliceBytes);
            d2 = _gpu.AllocateDevice(sliceBytes);
            fixed (ushort* p0 = w0, p1 = w1, p2 = w2)
            {
                _gpu.CopyToDevice(d0, (IntPtr)p0, sliceBytes);
                _gpu.CopyToDevice(d1, (IntPtr)p1, sliceBytes);
                _gpu.CopyToDevice(d2, (IntPtr)p2, sliceBytes);
            }
        }
        catch
        {
            if (d0 != IntPtr.Zero) _gpu.FreeDevice(d0);
            if (d1 != IntPtr.Zero) _gpu.FreeDevice(d1);
            if (d2 != IntPtr.Zero) _gpu.FreeDevice(d2);
            throw;
        }

        var tuple = (d0, d1, d2);
        _gpuDeinterleavedTapF16[name] = tuple;
        return tuple;
    }

    private void LaunchF32ToF16(IntPtr dSrcF32, IntPtr dDstF16, int totalElems)
    {
        int n = totalElems;
        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dSrcF32;
        pArgs[1] = &dDstF16;
        pArgs[2] = &n;
        uint gridX = (uint)((((long)totalElems + 3) / 4 + 255) / 256);
        _gpu!.LaunchKernel(_fnF32ToF16, gridX, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(f32_to_f16_batch)");
    }

    private void LaunchTransposeTcToCt(IntPtr dDstPlanar, IntPtr dSrcTc, int outC, int totalOutLen, int curT)
    {
        int tStart = 0, accumulate = 0, clampAudio = 0;
        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dDstPlanar;
        pArgs[1] = &dSrcTc;
        pArgs[2] = &outC;
        pArgs[3] = &totalOutLen;
        pArgs[4] = &tStart;
        pArgs[5] = &curT;
        pArgs[6] = &accumulate;
        pArgs[7] = &clampAudio;
        uint gridX = (uint)((curT + 255) / 256);
        uint gridY = (uint)outC;
        _gpu!.LaunchKernel(_fnTransposeTcToCt, gridX, gridY, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(qwen3_transpose_tc_to_ct_f32)");
    }

    private void LaunchNchwToNhwc(IntPtr dSrcNchw, IntPtr dDstNhwc, int c, int hw)
        => LaunchTransposeTcToCt(dDstNhwc, dSrcNchw, outC: hw, totalOutLen: c, curT: c);

    private void LaunchNhwcToNchw(IntPtr dSrcNhwc, IntPtr dDstNchw, int c, int hw)
        => LaunchTransposeTcToCt(dDstNchw, dSrcNhwc, outC: c, totalOutLen: hw, curT: hw);

    private void LaunchNchwF32ToNhwcF16(IntPtr dSrcNchw, IntPtr dDstNhwcF16, int c, int hw)
    {
        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dSrcNchw; pArgs[1] = &dDstNhwcF16; pArgs[2] = &c; pArgs[3] = &hw;
        _gpu!.LaunchKernel(_fnNchwToNhwcF16, (uint)((hw + 31) / 32), (uint)((c + 31) / 32), 1, 32, 8, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "nchw_f32_to_nhwc_f16");
    }

    private void LaunchNhwcF32ToNchwF32(IntPtr dSrcNhwc, IntPtr dDstNchw, int c, int hw)
    {
        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dSrcNhwc; pArgs[1] = &dDstNchw; pArgs[2] = &c; pArgs[3] = &hw;
        _gpu!.LaunchKernel(_fnNhwcToNchwF32, (uint)((hw + 31) / 32), (uint)((c + 31) / 32), 1, 32, 8, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "nhwc_f32_to_nchw_f32");
    }

    private void LaunchConv3dImplicitF16(IntPtr dXF16, IntPtr dYF32, IntPtr dWTapF16, IntPtr dBiasF32, IntPtr dResidualF32, int inC, int outC, int h, int w)
    {
        int t = 1, flags = 4; // bit 2 = spatial_2d (9-tap 3x3 zero-pad)
        void** pArgs = stackalloc void*[11];
        pArgs[0] = &dXF16;
        pArgs[1] = &dWTapF16;
        pArgs[2] = &dYF32;
        pArgs[3] = &dBiasF32;
        pArgs[4] = &dResidualF32;
        pArgs[5] = &inC;
        pArgs[6] = &outC;
        pArgs[7] = &t;
        pArgs[8] = &h;
        pArgs[9] = &w;
        pArgs[10] = &flags;
        int totalN = h * w;
        _gpu!.LaunchKernel(
            _fnConv3dImplicit, (uint)((outC + 127) / 128), (uint)((totalN + 127) / 128), 1,
            256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(conv3d_k3_implicit_f16_mma)");
    }

    private void LaunchGemmF16Async(IntPtr dXF16, IntPtr dYF32, IntPtr dWF16, IntPtr dBiasF32, IntPtr dResidualF32, int batch, int outC, int inC)
    {
        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dYF32;
        pArgs[1] = &dXF16;
        pArgs[2] = &dWF16;
        pArgs[3] = &inC;
        pArgs[4] = &outC;
        pArgs[5] = &batch;
        pArgs[6] = &dBiasF32;
        pArgs[7] = &dResidualF32;
        _gpu!.LaunchKernel(
            _fnGemmF16Async, (uint)((outC + 127) / 128), (uint)((batch + 127) / 128), 1,
            256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(gemm_f16_mma_async)");
    }

    private void LaunchConv1x1Smart(IntPtr dSrc, IntPtr dDst, string weightName, string? biasName, int inC, int outC, int spatial)
    {
        // gemm_f16_mma_async (f16a_cp_async_tile_128x32) requires inC to be a multiple of 32 (loads 32 halves/row without k bounds check).
        bool spatialOk = HasFusedNhwcTranspose || spatial <= 65535;
        if (UseFp16TensorCore && (inC & 31) == 0 && spatialOk && outC <= 65535 && (long)spatial * inC >= 4096)
        {
            var pool = _gpu!.BufferPool;
            IntPtr dWF16 = GetGpuWeightF16(weightName);
            IntPtr dB = biasName != null ? (TryGetGpuWeight(biasName) ?? IntPtr.Zero) : IntPtr.Zero;
            int inElems = spatial * inC;
            int outElems = spatial * outC;
            var (dInF16, f16Cap) = pool.Rent((nuint)((long)inElems * sizeof(ushort)));
            var (dOutNhwc, outCap) = pool.Rent((nuint)((long)outElems * sizeof(float)));
            try
            {
                if (HasFusedNhwcTranspose)
                {
                    LaunchNchwF32ToNhwcF16(dSrc, dInF16, inC, spatial);
                    LaunchGemmF16Async(dInF16, dOutNhwc, dWF16, dB, IntPtr.Zero, spatial, outC, inC);
                    LaunchNhwcF32ToNchwF32(dOutNhwc, dDst, outC, spatial);
                }
                else
                {
                    var (dInNhwc, inCap) = pool.Rent((nuint)((long)inElems * sizeof(float)));
                    try
                    {
                        LaunchNchwToNhwc(dSrc, dInNhwc, inC, spatial);
                        LaunchF32ToF16(dInNhwc, dInF16, inElems);
                        LaunchGemmF16Async(dInF16, dOutNhwc, dWF16, dB, IntPtr.Zero, spatial, outC, inC);
                        LaunchNhwcToNchw(dOutNhwc, dDst, outC, spatial);
                    }
                    finally
                    {
                        pool.Return(dInNhwc, inCap);
                    }
                }
            }
            finally
            {
                pool.Return(dInF16, f16Cap);
                pool.Return(dOutNhwc, outCap);
            }
            return;
        }

        IntPtr dW = GetGpuWeight(weightName);
        IntPtr dBias = biasName != null ? (TryGetGpuWeight(biasName) ?? IntPtr.Zero) : IntPtr.Zero;
        LaunchConv1x1(dSrc, dDst, dW, dBias, inC, outC, spatial);
    }

    private void LaunchConv3x3Smart(IntPtr dSrc, IntPtr dDst, string weightName, string? biasName, int inC, int outC, int h, int w)
    {
        int spatial = h * w;
        bool spatialOk = HasFusedNhwcTranspose || spatial <= 65535;
        if (UseFp16TensorCore && spatialOk && outC <= 65535)
        {
            var pool = _gpu!.BufferPool;
            IntPtr dWTapF16 = GetGpuConv2dTapWeightF16(weightName, outC, inC);
            IntPtr dB = biasName != null ? (TryGetGpuWeight(biasName) ?? IntPtr.Zero) : IntPtr.Zero;
            int inElems = spatial * inC;
            int outElems = spatial * outC;
            var (dInF16, f16Cap) = pool.Rent((nuint)((long)inElems * sizeof(ushort)));
            var (dOutNhwc, outCap) = pool.Rent((nuint)((long)outElems * sizeof(float)));
            try
            {
                if (HasFusedNhwcTranspose)
                {
                    LaunchNchwF32ToNhwcF16(dSrc, dInF16, inC, spatial);
                    LaunchConv3dImplicitF16(dInF16, dOutNhwc, dWTapF16, dB, IntPtr.Zero, inC, outC, h, w);
                    LaunchNhwcF32ToNchwF32(dOutNhwc, dDst, outC, spatial);
                }
                else
                {
                    var (dInNhwc, inCap) = pool.Rent((nuint)((long)inElems * sizeof(float)));
                    try
                    {
                        LaunchNchwToNhwc(dSrc, dInNhwc, inC, spatial);
                        LaunchF32ToF16(dInNhwc, dInF16, inElems);
                        LaunchConv3dImplicitF16(dInF16, dOutNhwc, dWTapF16, dB, IntPtr.Zero, inC, outC, h, w);
                        LaunchNhwcToNchw(dOutNhwc, dDst, outC, spatial);
                    }
                    finally
                    {
                        pool.Return(dInNhwc, inCap);
                    }
                }
            }
            finally
            {
                pool.Return(dInF16, f16Cap);
                pool.Return(dOutNhwc, outCap);
            }
            return;
        }

        IntPtr dW = GetGpuWeight(weightName);
        IntPtr dBias = biasName != null ? (TryGetGpuWeight(biasName) ?? IntPtr.Zero) : IntPtr.Zero;
        LaunchConv3x3(dSrc, dDst, dW, dBias, inC, outC, h, w);
    }

    private void LaunchConv3x3(IntPtr dSrc, IntPtr dDst, IntPtr dW, IntPtr dB, int inC, int outC, int h, int w)
    {
        uint gridX = (uint)((w + 15) / 16);
        uint gridY = (uint)((h + 15) / 16);
        uint gridZ = (uint)outC;

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dW;
        pArgs[3] = &dB;
        pArgs[4] = &inC;
        pArgs[5] = &outC;
        pArgs[6] = &h;
        pArgs[7] = &w;

        _gpu!.LaunchKernel(
            _fnConv2d3x3, gridX, gridY, gridZ, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(conv2d_3x3)");
    }

    private void LaunchConv1x1(IntPtr dSrc, IntPtr dDst, IntPtr dW, IntPtr dB, int inC, int outC, int spatial)
    {
        uint gridX = (uint)((spatial + 15) / 16);
        uint gridY = (uint)((outC + 15) / 16);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dW;
        pArgs[3] = &dB;
        pArgs[4] = &inC;
        pArgs[5] = &outC;
        pArgs[6] = &spatial;

        _gpu!.LaunchKernel(
            _fnConv2d1x1, gridX, gridY, 1, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(conv2d_1x1)");
    }

    private void LaunchWanRmsNormSilu(IntPtr dSrc, IntPtr dDst, IntPtr dGamma, int channels, int spatial, bool applySilu)
    {
        uint gridX = (uint)((spatial + 255) / 256);
        int siluFlag = applySilu ? 1 : 0;

        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &dGamma;
        pArgs[3] = &channels;
        pArgs[4] = &spatial;
        pArgs[5] = &siluFlag;

        _gpu!.LaunchKernel(
            _fnWanRmsNormSilu, gridX, 1, 1, 256, 1, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(wan_rmsnorm_silu)");
    }

    private void LaunchUpsample2x(IntPtr dSrc, IntPtr dDst, int channels, int inH, int inW)
    {
        int outW = inW * 2;
        int outH = inH * 2;
        uint gridX = (uint)((outW + 15) / 16);
        uint gridY = (uint)((outH + 15) / 16);
        uint gridZ = (uint)channels;

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dSrc;
        pArgs[1] = &dDst;
        pArgs[2] = &channels;
        pArgs[3] = &inH;
        pArgs[4] = &inW;

        _gpu!.LaunchKernel(
            _fnUpsample2x, gridX, gridY, gridZ, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(upsample2x_nearest)");
    }

    private void LaunchTensorAdd(IntPtr dTarget, IntPtr dSource, int count)
    {
        uint gridX = (uint)((count + 255) / 256);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dTarget;
        pArgs[1] = &dSource;
        pArgs[2] = &count;

        _gpu!.LaunchKernel(
            _fnTensorAdd, gridX, 1, 1, 256, 1, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(tensor_add)");
    }

    private void LaunchWanSpatialAttention(IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int spatial, int channels)
    {
        if (channels > 384)
            throw new NotSupportedException($"GPU wan_spatial_attention requires channels <= 384, got {channels}.");

        float scale = 1.0f / MathF.Sqrt(channels);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dQ;
        pArgs[1] = &dK;
        pArgs[2] = &dV;
        pArgs[3] = &dOut;
        pArgs[4] = &spatial;
        pArgs[5] = &channels;
        pArgs[6] = &scale;

        if (_fnWanSpatialAttnFast != IntPtr.Zero)
        {
            _gpu!.LaunchKernel(
                _fnWanSpatialAttnFast, (uint)((spatial + 31) / 32), 1, 1, 256, 1, 1,
                0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(wan_spatial_attention_fast)");
            return;
        }

        uint gridX = (uint)spatial;
        _gpu!.LaunchKernel(
            _fnWanSpatialAttn, gridX, 1, 1, 128, 1, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(wan_spatial_attention)");
    }

    private void LaunchVaeClampRgb(IntPtr dPlanarFloat, IntPtr dPackedRgb, int h, int w)
    {
        uint gridX = (uint)((w + 15) / 16);
        uint gridY = (uint)((h + 15) / 16);

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dPlanarFloat;
        pArgs[1] = &dPackedRgb;
        pArgs[2] = &h;
        pArgs[3] = &w;

        _gpu!.LaunchKernel(
            _fnVaeClampRgb, gridX, gridY, 1, 16, 16, 1,
            0, IntPtr.Zero, (IntPtr)pArgs, "LaunchKernel(vae_clamp_rgb)");
    }

    /// <summary>
    /// Explicitly runs spatial-temporal tiled 3D causal decoding on GPU (each spatial tile runs the complete
    /// temporal causal chunk sequence with an isolated tile-scoped <see cref="GpuCausalFeatureCache"/>, and
    /// overlapping pixels are blended in continuous FP32 planar RGB via <see cref="SpatialTileBlender"/>).
    /// Falls back to CPU when GPU acceleration is disabled.
    /// </summary>
    public List<byte[]> DecodeVideoTiled(
        ReadOnlySpan<float> spatioTemporalLatents,
        int temporalLatentFrames,
        int targetFrames,
        int latentH,
        int latentW,
        int maxTileLatent = 28,
        int minOverlapLatent = 8)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_gpu != null)
        {
            return DecodeVideoGpuTiled(
                spatioTemporalLatents,
                temporalLatentFrames,
                targetFrames,
                latentH,
                latentW,
                maxTileLatent,
                minOverlapLatent);
        }

        return DecodeVideoCpu(spatioTemporalLatents, temporalLatentFrames, targetFrames, latentH, latentW);
    }

    private static float[] DenormalizeLatents(
        ReadOnlySpan<float> spatioTemporalLatents,
        int temporalLatentFrames,
        int latentH,
        int latentW)
    {
        int spatialLatent = latentH * latentW;
        int frameLatentSize = 16 * spatialLatent;
        float[] z = new float[temporalLatentFrames * frameLatentSize];
        for (int f = 0; f < temporalLatentFrames; f++)
        {
            int fOff = f * frameLatentSize;
            for (int c = 0; c < 16; c++)
            {
                float mean = LatentsMean[c];
                float std = LatentsStd[c];
                int cOff = fOff + c * spatialLatent;
                for (int s = 0; s < spatialLatent; s++)
                {
                    z[cOff + s] = spatioTemporalLatents[cOff + s] * std + mean;
                }
            }
        }
        return z;
    }

    private List<byte[]> DecodeVideoGpu(
        ReadOnlySpan<float> spatioTemporalLatents,
        int temporalLatentFrames,
        int targetFrames,
        int latentH,
        int latentW)
    {
        int effectiveTile = (HasFusedNhwcTranspose && MaxGpuTileLatentSize == 28) ? 64 : MaxGpuTileLatentSize;
        if (effectiveTile > 0 && (latentH > effectiveTile || latentW > effectiveTile))
        {
            return DecodeVideoGpuTiled(
                spatioTemporalLatents,
                temporalLatentFrames,
                targetFrames,
                latentH,
                latentW,
                effectiveTile,
                GpuTileOverlapLatent);
        }

        var gpu = _gpu!;
        var pool = gpu.BufferPool;
        gpu.MakeCurrent();

        int spatialLatent = latentH * latentW;
        int frameLatentSize = 16 * spatialLatent;
        int finalH = latentH * 8;
        int finalW = latentW * 8;
        int rgbByteCount = finalH * finalW * 3;

        float[] z = DenormalizeLatents(spatioTemporalLatents, temporalLatentFrames, latentH, latentW);

        var (dLatentTmp, latentCap) = pool.Rent((nuint)((long)frameLatentSize * sizeof(float)));
        var (dRgbDevice, rgbCap) = pool.Rent((nuint)rgbByteCount);

        var cache = new GpuCausalFeatureCache();
        var activeFrames = new HashSet<GpuFrame>();
        var outputFrames = new List<byte[]>(targetFrames);

        GpuFrame AllocFrame(int floatCount)
        {
            var (ptr, cap) = pool.Rent((nuint)((long)floatCount * sizeof(float)));
            return new GpuFrame(ptr, cap, activeFrames);
        }

        try
        {
            for (int chunkIdx = 0; chunkIdx < temporalLatentFrames; chunkIdx++)
            {
                bool firstChunk = (chunkIdx == 0);

                fixed (float* pZ = &z[chunkIdx * frameLatentSize])
                {
                    gpu.CopyToDevice(dLatentTmp, (IntPtr)pZ, (nuint)((long)frameLatentSize * sizeof(float)));
                }

                GpuFrame postQuant = AllocFrame(frameLatentSize);
                LaunchConv1x1Smart(dLatentTmp, postQuant.Ptr, "conv2.weight", "conv2.bias", 16, 16, spatialLatent);

                List<GpuFrame> decodedRgbPlanar = DecodeChunkGpu(postQuant, latentH, latentW, cache, firstChunk, AllocFrame);
                try
                {
                    for (int fIdx = 0; fIdx < decodedRgbPlanar.Count; fIdx++)
                    {
                        LaunchVaeClampRgb(decodedRgbPlanar[fIdx].Ptr, dRgbDevice, finalH, finalW);
                        gpu.Synchronize();

                        byte[] rgb = new byte[rgbByteCount];
                        fixed (byte* pRgb = rgb)
                        {
                            gpu.CopyToHost((IntPtr)pRgb, dRgbDevice, (nuint)rgbByteCount);
                        }
                        outputFrames.Add(rgb);
                        if (outputFrames.Count >= targetFrames) break;
                    }
                }
                finally
                {
                    ReleaseFrames(decodedRgbPlanar, pool);
                }

                if (outputFrames.Count >= targetFrames) break;
            }
        }
        finally
        {
            cache.Clear(pool);
            if (activeFrames.Count > 0)
            {
                foreach (var frame in activeFrames)
                {
                    frame.ForceReturn(pool);
                }
                activeFrames.Clear();
            }
            pool.Return(dLatentTmp, latentCap);
            pool.Return(dRgbDevice, rgbCap);
        }

        if (outputFrames.Count > targetFrames)
        {
            return outputFrames.GetRange(0, targetFrames);
        }
        return outputFrames;
    }

    private List<byte[]> DecodeVideoGpuTiled(
        ReadOnlySpan<float> spatioTemporalLatents,
        int temporalLatentFrames,
        int targetFrames,
        int latentH,
        int latentW,
        int maxTileLatent,
        int minOverlapLatent)
    {
        var gpu = _gpu!;
        var pool = gpu.BufferPool;
        gpu.MakeCurrent();

        int finalH = latentH * 8;
        int finalW = latentW * 8;
        int canvasSpatial = finalH * finalW;

        TileSlice[] ySlices = SpatialTileBlender.ComputeTileSlices(latentH, maxTileLatent, minOverlapLatent, alignMultiple: 4);
        TileSlice[] xSlices = SpatialTileBlender.ComputeTileSlices(latentW, maxTileLatent, minOverlapLatent, alignMultiple: 4);
        int totalTiles = ySlices.Length * xSlices.Length;

        GlacierDiagnostics.LogInformation(
            $"[Wan3DVaeDecoder] Spatial-Temporal Tiled FP32 Decode on {gpu.ActiveBackend}: {xSlices.Length}x{ySlices.Length} ({totalTiles} tiles) for {targetFrames} frames @ {finalW}x{finalH}...");

        float[] zFull = DenormalizeLatents(spatioTemporalLatents, temporalLatentFrames, latentH, latentW);
        int fullFrameLatentSize = 16 * latentH * latentW;

        // Per-frame planar float32 RGB accumulators + shared spatial weight accumulator (frame 0)
        float[][] frameCanvasAccum = new float[targetFrames][];
        for (int f = 0; f < targetFrames; f++)
            frameCanvasAccum[f] = new float[3 * canvasSpatial];

        float[] canvasWeightAccum = new float[canvasSpatial];
        float[] scratchWeightAccum = new float[canvasSpatial];
        int actualOutputFrames = 0;

        var sw = Stopwatch.StartNew();
        int tileIdx = 0;

        for (int yi = 0; yi < ySlices.Length; yi++)
        {
            TileSlice ys = ySlices[yi];
            for (int xi = 0; xi < xSlices.Length; xi++)
            {
                TileSlice xs = xSlices[xi];
                tileIdx++;

                int sliceH = ys.Length;
                int sliceW = xs.Length;
                int tileSpatialLatent = sliceH * sliceW;
                int tileFrameLatentSize = 16 * tileSpatialLatent;
                int tilePixelH = sliceH * 8;
                int tilePixelW = sliceW * 8;

                float[] tileZ = new float[tileFrameLatentSize];
                float[] tilePlanarFloat = new float[3 * tilePixelH * tilePixelW];

                var (dLatentTmp, latentCap) = pool.Rent((nuint)((long)tileFrameLatentSize * sizeof(float)));
                var cache = new GpuCausalFeatureCache();
                var activeFrames = new HashSet<GpuFrame>();

                GpuFrame AllocFrame(int floatCount)
                {
                    var (ptr, cap) = pool.Rent((nuint)((long)floatCount * sizeof(float)));
                    return new GpuFrame(ptr, cap, activeFrames);
                }

                try
                {
                    int tileFrameIdx = 0;
                    for (int chunkIdx = 0; chunkIdx < temporalLatentFrames && tileFrameIdx < targetFrames; chunkIdx++)
                    {
                        bool firstChunk = (chunkIdx == 0);
                        int srcFrameOff = chunkIdx * fullFrameLatentSize;

                        // Slice [16, sliceH, sliceW] from denormalized full latent
                        for (int c = 0; c < 16; c++)
                        {
                            int srcChan = srcFrameOff + c * latentH * latentW;
                            int dstChan = c * tileSpatialLatent;
                            for (int y = 0; y < sliceH; y++)
                            {
                                Array.Copy(zFull, srcChan + (ys.Start + y) * latentW + xs.Start, tileZ, dstChan + y * sliceW, sliceW);
                            }
                        }

                        fixed (float* pTileZ = tileZ)
                        {
                            gpu.CopyToDevice(dLatentTmp, (IntPtr)pTileZ, (nuint)((long)tileFrameLatentSize * sizeof(float)));
                        }

                        GpuFrame postQuant = AllocFrame(tileFrameLatentSize);
                        LaunchConv1x1Smart(dLatentTmp, postQuant.Ptr, "conv2.weight", "conv2.bias", 16, 16, tileSpatialLatent);

                        List<GpuFrame> decodedRgbPlanar = DecodeChunkGpu(postQuant, sliceH, sliceW, cache, firstChunk, AllocFrame);
                        try
                        {
                            nuint planarBytes = (nuint)(3L * tilePixelH * tilePixelW * sizeof(float));
                            for (int fIdx = 0; fIdx < decodedRgbPlanar.Count && tileFrameIdx < targetFrames; fIdx++)
                            {
                                fixed (float* pPlanar = tilePlanarFloat)
                                {
                                    gpu.CopyToHost((IntPtr)pPlanar, decodedRgbPlanar[fIdx].Ptr, planarBytes);
                                }

                                // Accumulate weight map once (on frame 0); frames 1..N reuse identical spatial coverage.
                                float[] wAcc = (tileFrameIdx == 0) ? canvasWeightAccum : scratchWeightAccum;
                                SpatialTileBlender.AccumulatePlanarFloatTile(
                                    tilePlanarRgb: tilePlanarFloat,
                                    tileY: ys.Start * 8,
                                    tileX: xs.Start * 8,
                                    tileH: tilePixelH,
                                    tileW: tilePixelW,
                                    overlapTop: ys.OverlapStart * 8,
                                    overlapBottom: ys.OverlapEnd * 8,
                                    overlapLeft: xs.OverlapStart * 8,
                                    overlapRight: xs.OverlapEnd * 8,
                                    canvasPlanarRgbAccum: frameCanvasAccum[tileFrameIdx],
                                    canvasWeightAccum: wAcc,
                                    canvasH: finalH,
                                    canvasW: finalW);

                                tileFrameIdx++;
                            }
                        }
                        finally
                        {
                            ReleaseFrames(decodedRgbPlanar, pool);
                        }
                    }

                    if (tileIdx == 1)
                        actualOutputFrames = tileFrameIdx;
                }
                finally
                {
                    cache.Clear(pool);
                    if (activeFrames.Count > 0)
                    {
                        foreach (var frame in activeFrames)
                            frame.ForceReturn(pool);
                        activeFrames.Clear();
                    }
                    pool.Return(dLatentTmp, latentCap);
                }
            }
        }

        sw.Stop();
        int frameCount = Math.Min(targetFrames, actualOutputFrames);
        var outputFrames = new List<byte[]>(frameCount);
        for (int f = 0; f < frameCount; f++)
        {
            byte[] rgb = new byte[canvasSpatial * 3];
            SpatialTileBlender.FinalizePlanarFloatToRgb24(frameCanvasAccum[f], canvasWeightAccum, rgb, finalH, finalW);
            outputFrames.Add(rgb);
        }

        GlacierDiagnostics.LogInformation(
            $"[Wan3DVaeDecoder] Tiled FP32 decode complete: {frameCount} frames ({totalTiles} spatial tiles, pool hits={pool.CacheHits}, misses={pool.CacheMisses}) in {sw.ElapsedMilliseconds} ms.");
        return outputFrames;
    }

    private List<GpuFrame> DecodeChunkGpu(
        GpuFrame chunkInput,
        int latentH,
        int latentW,
        GpuCausalFeatureCache cache,
        bool firstChunk,
        Func<int, GpuFrame> allocFrame)
    {
        var pool = _gpu!.BufferPool;
        int curH = latentH;
        int curW = latentW;
        int curC = 384;

        List<GpuFrame> frames;
        var initialList = new List<GpuFrame>(1) { chunkInput };
        try
        {
            frames = RunCausalConv3DGpu(initialList, 16, curC, curH, curW, "decoder.conv1", cache, allocFrame);
        }
        finally
        {
            chunkInput.Release(pool);
        }

        frames = RunResNetBlockGpu(frames, curC, curC, curH, curW, "decoder.middle.0", cache, allocFrame);
        frames = RunSpatialAttentionGpu(frames, curC, curH, curW, "decoder.middle.1", allocFrame);
        frames = RunResNetBlockGpu(frames, curC, curC, curH, curW, "decoder.middle.2", cache, allocFrame);

        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "decoder.upsamples.0", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "decoder.upsamples.1", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "decoder.upsamples.2", cache, allocFrame);

        frames = RunResample3DGpu(frames, 384, 192, ref curH, ref curW, "decoder.upsamples.3", cache, firstChunk, allocFrame);
        curC = 192;

        frames = RunResNetBlockWithShortcutGpu(frames, 192, 384, curH, curW, "decoder.upsamples.4", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "decoder.upsamples.5", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "decoder.upsamples.6", cache, allocFrame);

        frames = RunResample3DGpu(frames, 384, 192, ref curH, ref curW, "decoder.upsamples.7", cache, firstChunk, allocFrame);
        curC = 192;

        frames = RunResNetBlockGpu(frames, 192, 192, curH, curW, "decoder.upsamples.8", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 192, 192, curH, curW, "decoder.upsamples.9", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 192, 192, curH, curW, "decoder.upsamples.10", cache, allocFrame);

        frames = RunResample2DGpu(frames, 192, 96, ref curH, ref curW, "decoder.upsamples.11", allocFrame);
        curC = 96;

        frames = RunResNetBlockGpu(frames, 96, 96, curH, curW, "decoder.upsamples.12", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 96, 96, curH, curW, "decoder.upsamples.13", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 96, 96, curH, curW, "decoder.upsamples.14", cache, allocFrame);

        // Head norm + silu
        IntPtr dNormGamma = GetGpuWeight("decoder.head.0.gamma");
        int spatial = curH * curW;
        var normedFrames = new List<GpuFrame>(frames.Count);
        try
        {
            for (int i = 0; i < frames.Count; i++)
            {
                var normed = allocFrame(curC * spatial);
                LaunchWanRmsNormSilu(frames[i].Ptr, normed.Ptr, dNormGamma, curC, spatial, applySilu: true);
                normedFrames.Add(normed);
            }
        }
        finally
        {
            ReleaseFrames(frames, pool);
        }

        try
        {
            return RunCausalConv3DGpu(normedFrames, 96, 3, curH, curW, "decoder.head.2", cache, allocFrame);
        }
        finally
        {
            ReleaseFrames(normedFrames, pool);
        }
    }

    private List<GpuFrame> RunCausalConv3DGpu(
        List<GpuFrame> inputFrames,
        int inC,
        int outC,
        int H,
        int W,
        string prefix,
        GpuCausalFeatureCache cache,
        Func<int, GpuFrame> allocFrame)
    {
        var pool = _gpu!.BufferPool;
        var (cachedT0, cachedT1) = cache.GetPastFrames(prefix);
        int count = inputFrames.Count;
        int spatial = H * W;
        int outFloats = outC * spatial;
        var output = new List<GpuFrame>(count);

        if (UseFp16TensorCore && (HasFusedNhwcTranspose || spatial <= 65535) && outC <= 65535)
        {
            var (dW0, dW1, dW2) = GetGpuDeinterleavedTapWeightsF16($"{prefix}.weight", outC, inC);
            IntPtr dB = TryGetGpuWeight($"{prefix}.bias") ?? IntPtr.Zero;
            int inElems = inC * spatial;
            nuint inF32Bytes = (nuint)((long)inElems * sizeof(float));
            nuint inF16Bytes = (nuint)((long)inElems * sizeof(ushort));
            nuint outF32Bytes = (nuint)((long)outFloats * sizeof(float));

            bool fused = HasFusedNhwcTranspose;
            var (dInNhwc, inNhwcCap) = fused ? (IntPtr.Zero, (nuint)0) : pool.Rent(inF32Bytes);
            var (dOutNhwc, outNhwcCap) = pool.Rent(outF32Bytes);
            var convertedF16 = new Dictionary<IntPtr, (IntPtr Ptr, nuint Cap)>();

            IntPtr ConvertOnce(GpuFrame frame)
            {
                if (convertedF16.TryGetValue(frame.Ptr, out var existing))
                    return existing.Ptr;
                var rented = pool.Rent(inF16Bytes);
                if (fused)
                {
                    LaunchNchwF32ToNhwcF16(frame.Ptr, rented.Ptr, inC, spatial);
                }
                else
                {
                    LaunchNchwToNhwc(frame.Ptr, dInNhwc, inC, spatial);
                    LaunchF32ToF16(dInNhwc, rented.Ptr, inElems);
                }
                convertedF16[frame.Ptr] = rented;
                return rented.Ptr;
            }

            try
            {
                for (int k = 0; k < count; k++)
                {
                    GpuFrame? t0 = k == 0 ? cachedT0 : (k == 1 ? cachedT1 : inputFrames[k - 2]);
                    GpuFrame? t1 = k == 0 ? cachedT1 : inputFrames[k - 1];
                    GpuFrame t2 = inputFrames[k];

                    IntPtr f16T2 = ConvertOnce(t2);
                    GpuFrame dst = allocFrame(outFloats);
                    LaunchConv3dImplicitF16(f16T2, dOutNhwc, dW2, dB, IntPtr.Zero, inC, outC, H, W);

                    if (t1 != null)
                    {
                        IntPtr f16T1 = ConvertOnce(t1);
                        LaunchConv3dImplicitF16(f16T1, dOutNhwc, dW1, IntPtr.Zero, dOutNhwc, inC, outC, H, W);
                    }

                    if (t0 != null)
                    {
                        IntPtr f16T0 = ConvertOnce(t0);
                        LaunchConv3dImplicitF16(f16T0, dOutNhwc, dW0, IntPtr.Zero, dOutNhwc, inC, outC, H, W);
                    }

                    if (fused)
                        LaunchNhwcF32ToNchwF32(dOutNhwc, dst.Ptr, outC, spatial);
                    else
                        LaunchNhwcToNchw(dOutNhwc, dst.Ptr, outC, spatial);
                    output.Add(dst);
                }
            }
            finally
            {
                foreach (var entry in convertedF16.Values)
                    pool.Return(entry.Ptr, entry.Cap);
                if (dInNhwc != IntPtr.Zero) pool.Return(dInNhwc, inNhwcCap);
                pool.Return(dOutNhwc, outNhwcCap);
            }
        }
        else
        {
            var (dW0, dW1, dW2) = GetGpuDeinterleavedWeight($"{prefix}.weight", outC, inC, 9);
            IntPtr dB = TryGetGpuWeight($"{prefix}.bias") ?? IntPtr.Zero;
            GpuFrame? accumTmp = (cachedT0 != null || cachedT1 != null || count > 1) ? allocFrame(outFloats) : null;

            try
            {
                for (int k = 0; k < count; k++)
                {
                    GpuFrame? t0 = k == 0 ? cachedT0 : (k == 1 ? cachedT1 : inputFrames[k - 2]);
                    GpuFrame? t1 = k == 0 ? cachedT1 : inputFrames[k - 1];
                    GpuFrame t2 = inputFrames[k];

                    GpuFrame dst = allocFrame(outFloats);
                    LaunchConv3x3(t2.Ptr, dst.Ptr, dW2, dB, inC, outC, H, W);

                    if (t1 != null)
                    {
                        LaunchConv3x3(t1.Ptr, accumTmp!.Ptr, dW1, IntPtr.Zero, inC, outC, H, W);
                        LaunchTensorAdd(dst.Ptr, accumTmp.Ptr, outFloats);
                    }

                    if (t0 != null)
                    {
                        LaunchConv3x3(t0.Ptr, accumTmp!.Ptr, dW0, IntPtr.Zero, inC, outC, H, W);
                        LaunchTensorAdd(dst.Ptr, accumTmp.Ptr, outFloats);
                    }

                    output.Add(dst);
                }
            }
            finally
            {
                accumTmp?.Release(pool);
            }
        }

        if (count == 1)
        {
            cache.Update(prefix, cachedT1, inputFrames[0], pool);
        }
        else if (count >= 2)
        {
            cache.Update(prefix, inputFrames[^2], inputFrames[^1], pool);
        }

        return output;
    }

    private List<GpuFrame> RunResNetBlockGpu(
        List<GpuFrame> inputFrames,
        int inC,
        int outC,
        int H,
        int W,
        string prefix,
        GpuCausalFeatureCache cache,
        Func<int, GpuFrame> allocFrame)
    {
        var pool = _gpu!.BufferPool;
        int spatial = H * W;

        IntPtr dNorm1Gamma = GetGpuWeight($"{prefix}.residual.0.gamma");
        var norm1Frames = new List<GpuFrame>(inputFrames.Count);
        for (int i = 0; i < inputFrames.Count; i++)
        {
            var n1 = allocFrame(inC * spatial);
            LaunchWanRmsNormSilu(inputFrames[i].Ptr, n1.Ptr, dNorm1Gamma, inC, spatial, applySilu: true);
            norm1Frames.Add(n1);
        }

        List<GpuFrame> conv1Frames;
        try
        {
            conv1Frames = RunCausalConv3DGpu(norm1Frames, inC, outC, H, W, $"{prefix}.residual.2", cache, allocFrame);
        }
        finally
        {
            ReleaseFrames(norm1Frames, pool);
        }

        IntPtr dNorm2Gamma = GetGpuWeight($"{prefix}.residual.3.gamma");
        var norm2Frames = new List<GpuFrame>(conv1Frames.Count);
        try
        {
            for (int i = 0; i < conv1Frames.Count; i++)
            {
                var n2 = allocFrame(outC * spatial);
                LaunchWanRmsNormSilu(conv1Frames[i].Ptr, n2.Ptr, dNorm2Gamma, outC, spatial, applySilu: true);
                norm2Frames.Add(n2);
            }
        }
        finally
        {
            ReleaseFrames(conv1Frames, pool);
        }

        List<GpuFrame> conv2Frames;
        try
        {
            conv2Frames = RunCausalConv3DGpu(norm2Frames, outC, outC, H, W, $"{prefix}.residual.6", cache, allocFrame);
        }
        finally
        {
            ReleaseFrames(norm2Frames, pool);
        }

        int totalFloats = outC * spatial;
        for (int k = 0; k < conv2Frames.Count; k++)
        {
            LaunchTensorAdd(conv2Frames[k].Ptr, inputFrames[k].Ptr, totalFloats);
        }
        ReleaseFrames(inputFrames, pool);

        return conv2Frames;
    }

    private List<GpuFrame> RunResNetBlockWithShortcutGpu(
        List<GpuFrame> inputFrames,
        int inC,
        int outC,
        int H,
        int W,
        string prefix,
        GpuCausalFeatureCache cache,
        Func<int, GpuFrame> allocFrame)
    {
        var pool = _gpu!.BufferPool;
        int spatial = H * W;
        var shortcutFrames = new List<GpuFrame>(inputFrames.Count);
        for (int i = 0; i < inputFrames.Count; i++)
        {
            var sc = allocFrame(outC * spatial);
            LaunchConv1x1Smart(inputFrames[i].Ptr, sc.Ptr, $"{prefix}.shortcut.weight", $"{prefix}.shortcut.bias", inC, outC, spatial);
            shortcutFrames.Add(sc);
        }

        IntPtr dNorm1Gamma = GetGpuWeight($"{prefix}.residual.0.gamma");
        var norm1Frames = new List<GpuFrame>(inputFrames.Count);
        try
        {
            for (int i = 0; i < inputFrames.Count; i++)
            {
                var n1 = allocFrame(inC * spatial);
                LaunchWanRmsNormSilu(inputFrames[i].Ptr, n1.Ptr, dNorm1Gamma, inC, spatial, applySilu: true);
                norm1Frames.Add(n1);
            }
        }
        finally
        {
            ReleaseFrames(inputFrames, pool);
        }

        List<GpuFrame> conv1Frames;
        try
        {
            conv1Frames = RunCausalConv3DGpu(norm1Frames, inC, outC, H, W, $"{prefix}.residual.2", cache, allocFrame);
        }
        finally
        {
            ReleaseFrames(norm1Frames, pool);
        }

        IntPtr dNorm2Gamma = GetGpuWeight($"{prefix}.residual.3.gamma");
        var norm2Frames = new List<GpuFrame>(conv1Frames.Count);
        try
        {
            for (int i = 0; i < conv1Frames.Count; i++)
            {
                var n2 = allocFrame(outC * spatial);
                LaunchWanRmsNormSilu(conv1Frames[i].Ptr, n2.Ptr, dNorm2Gamma, outC, spatial, applySilu: true);
                norm2Frames.Add(n2);
            }
        }
        finally
        {
            ReleaseFrames(conv1Frames, pool);
        }

        List<GpuFrame> conv2Frames;
        try
        {
            conv2Frames = RunCausalConv3DGpu(norm2Frames, outC, outC, H, W, $"{prefix}.residual.6", cache, allocFrame);
        }
        finally
        {
            ReleaseFrames(norm2Frames, pool);
        }

        int totalFloats = outC * spatial;
        for (int k = 0; k < conv2Frames.Count; k++)
        {
            LaunchTensorAdd(conv2Frames[k].Ptr, shortcutFrames[k].Ptr, totalFloats);
        }
        ReleaseFrames(shortcutFrames, pool);

        return conv2Frames;
    }

    private List<GpuFrame> RunSpatialAttentionGpu(
        List<GpuFrame> inputFrames,
        int channels,
        int H,
        int W,
        string prefix,
        Func<int, GpuFrame> allocFrame)
    {
        var pool = _gpu!.BufferPool;
        int spatial = H * W;
        IntPtr dNormGamma = GetGpuWeight($"{prefix}.norm.gamma");

        var outputFrames = new List<GpuFrame>(inputFrames.Count);
        try
        {
            for (int i = 0; i < inputFrames.Count; i++)
            {
                var frame = inputFrames[i];
                var normed = allocFrame(channels * spatial);
                var qkv = allocFrame(channels * 3 * spatial);
                var attnOut = allocFrame(channels * spatial);
                var projOut = allocFrame(channels * spatial);

                try
                {
                    LaunchWanRmsNormSilu(frame.Ptr, normed.Ptr, dNormGamma, channels, spatial, applySilu: false);
                    LaunchConv1x1Smart(normed.Ptr, qkv.Ptr, $"{prefix}.to_qkv.weight", $"{prefix}.to_qkv.bias", channels, channels * 3, spatial);

                    nint planeBytes = (nint)((long)channels * spatial * sizeof(float));
                    IntPtr dQ = qkv.Ptr;
                    IntPtr dK = qkv.Ptr + planeBytes;
                    IntPtr dV = qkv.Ptr + planeBytes * 2;

                    LaunchWanSpatialAttention(dQ, dK, dV, attnOut.Ptr, spatial, channels);
                    LaunchConv1x1Smart(attnOut.Ptr, projOut.Ptr, $"{prefix}.proj.weight", $"{prefix}.proj.bias", channels, channels, spatial);
                    LaunchTensorAdd(projOut.Ptr, frame.Ptr, channels * spatial);

                    outputFrames.Add(projOut);
                }
                catch
                {
                    projOut.Release(pool);
                    throw;
                }
                finally
                {
                    normed.Release(pool);
                    qkv.Release(pool);
                    attnOut.Release(pool);
                }
            }
        }
        finally
        {
            ReleaseFrames(inputFrames, pool);
        }

        return outputFrames;
    }

    private List<GpuFrame> RunResample3DGpu(
        List<GpuFrame> inputFrames,
        int inC,
        int outC,
        ref int H,
        ref int W,
        string prefix,
        GpuCausalFeatureCache cache,
        bool firstChunk,
        Func<int, GpuFrame> allocFrame)
    {
        var gpu = _gpu!;
        var pool = gpu.BufferPool;
        var timeSlices = new List<GpuFrame>();
        int spatial = H * W;

        if (firstChunk)
        {
            cache.MarkTimeConvRep(prefix, pool);
            for (int i = 0; i < inputFrames.Count; i++)
            {
                timeSlices.Add(inputFrames[i]);
            }
        }
        else
        {
            var (cachedT0, cachedT1) = cache.GetPastFrames(prefix);
            var (dW0, dW1, dW2) = GetGpuDeinterleavedWeight($"{prefix}.time_conv.weight", inC * 2, inC, 1);
            IntPtr dB = TryGetGpuWeight($"{prefix}.time_conv.bias") ?? IntPtr.Zero;

            int outFloats = inC * 2 * spatial;
            int frameFloats = inC * spatial;
            nuint frameBytes = (nuint)((long)frameFloats * sizeof(float));
            GpuFrame? accumTmp = (cachedT0 != null || cachedT1 != null || inputFrames.Count > 1) ? allocFrame(outFloats) : null;
            GpuFrame timeConvDst = allocFrame(outFloats);

            try
            {
                for (int k = 0; k < inputFrames.Count; k++)
                {
                    GpuFrame? t0 = (k == 0) ? cachedT0 : ((k == 1) ? cachedT1 : inputFrames[k - 2]);
                    GpuFrame? t1 = (k == 0) ? cachedT1 : inputFrames[k - 1];
                    GpuFrame t2 = inputFrames[k];

                    LaunchConv1x1(t2.Ptr, timeConvDst.Ptr, dW2, dB, inC, inC * 2, spatial);
                    if (t1 != null)
                    {
                        LaunchConv1x1(t1.Ptr, accumTmp!.Ptr, dW1, IntPtr.Zero, inC, inC * 2, spatial);
                        LaunchTensorAdd(timeConvDst.Ptr, accumTmp.Ptr, outFloats);
                    }
                    if (t0 != null)
                    {
                        LaunchConv1x1(t0.Ptr, accumTmp!.Ptr, dW0, IntPtr.Zero, inC, inC * 2, spatial);
                        LaunchTensorAdd(timeConvDst.Ptr, accumTmp.Ptr, outFloats);
                    }

                    GpuFrame frame0 = allocFrame(frameFloats);
                    GpuFrame frame1 = allocFrame(frameFloats);
                    gpu.CopyDeviceToDevice(frame0.Ptr, timeConvDst.Ptr, frameBytes, "MemcpyDtoD(frame0)");
                    gpu.CopyDeviceToDevice(frame1.Ptr, timeConvDst.Ptr + (nint)frameBytes, frameBytes, "MemcpyDtoD(frame1)");
                    timeSlices.Add(frame0);
                    timeSlices.Add(frame1);
                }

                if (inputFrames.Count == 1)
                {
                    cache.Update(prefix, cachedT1, inputFrames[0], pool);
                }
                else if (inputFrames.Count >= 2)
                {
                    cache.Update(prefix, inputFrames[^2], inputFrames[^1], pool);
                }
            }
            finally
            {
                accumTmp?.Release(pool);
                timeConvDst.Release(pool);
                ReleaseFrames(inputFrames, pool);
            }
        }

        int outH = H * 2;
        int outW = W * 2;

        var result = new List<GpuFrame>(timeSlices.Count);
        try
        {
            for (int i = 0; i < timeSlices.Count; i++)
            {
                var upsampled = allocFrame(inC * outH * outW);
                var convOut = allocFrame(outC * outH * outW);
                try
                {
                    LaunchUpsample2x(timeSlices[i].Ptr, upsampled.Ptr, inC, H, W);
                    LaunchConv3x3Smart(upsampled.Ptr, convOut.Ptr, $"{prefix}.resample.1.weight", $"{prefix}.resample.1.bias", inC, outC, outH, outW);
                    result.Add(convOut);
                }
                catch
                {
                    convOut.Release(pool);
                    throw;
                }
                finally
                {
                    upsampled.Release(pool);
                }
            }
        }
        finally
        {
            ReleaseFrames(timeSlices, pool);
        }

        H = outH;
        W = outW;
        return result;
    }

    private List<GpuFrame> RunResample2DGpu(
        List<GpuFrame> inputFrames,
        int inC,
        int outC,
        ref int H,
        ref int W,
        string prefix,
        Func<int, GpuFrame> allocFrame)
    {
        var pool = _gpu!.BufferPool;
        int outH = H * 2;
        int outW = W * 2;

        var result = new List<GpuFrame>(inputFrames.Count);
        try
        {
            for (int i = 0; i < inputFrames.Count; i++)
            {
                var upsampled = allocFrame(inC * outH * outW);
                var convOut = allocFrame(outC * outH * outW);
                try
                {
                    LaunchUpsample2x(inputFrames[i].Ptr, upsampled.Ptr, inC, H, W);
                    LaunchConv3x3Smart(upsampled.Ptr, convOut.Ptr, $"{prefix}.resample.1.weight", $"{prefix}.resample.1.bias", inC, outC, outH, outW);
                    result.Add(convOut);
                }
                catch
                {
                    convOut.Release(pool);
                    throw;
                }
                finally
                {
                    upsampled.Release(pool);
                }
            }
        }
        finally
        {
            ReleaseFrames(inputFrames, pool);
        }

        H = outH;
        W = outW;
        return result;
    }
}
