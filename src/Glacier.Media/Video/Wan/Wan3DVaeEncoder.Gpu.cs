namespace Glacier.Media.Video.Wan;

using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;

public unsafe sealed partial class Wan3DVaeEncoder
{
    private MediaGpuRuntime? _gpu;
    private IntPtr _fnConv2d3x3;
    private IntPtr _fnConv2d1x1;
    private IntPtr _fnTensorAdd;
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
    private readonly Dictionary<string, (IntPtr W0, IntPtr W1, IntPtr W2)> _gpuDeinterleavedTapF16 = new(StringComparer.Ordinal);

    public bool IsGpuAccelerated => _gpu != null || IsMetalAccelerated;
    public bool IsFp16TensorCoreEnabled => _gpu != null && UseFp16TensorCore;
    public string? GpuDeviceName => _gpu?.DeviceName ?? _metalCtx?.DeviceName;
    public string ActiveBackend => _gpu != null ? _gpu.ActiveBackend : (IsMetalAccelerated ? "Metal" : "Cpu");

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
            _fnTensorAdd = _gpu.GetFunction("tensor_add");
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
                $"[Wan3DVaeEncoder] Initialized {_gpu.ActiveBackend} backend on {_gpu.DeviceName} ({_gpu.ArchString}, FP16-MMA={UseFp16TensorCore}, FusedNHWC={HasFusedNhwcTranspose}).");
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning(
                $"[Wan3DVaeEncoder] GPU init skipped [{ex.GetType().Name}]: {ex.Message}, falling back to CPU SIMD.", ex);
            _gpu?.Dispose();
            _gpu = null;
        }
    }

    private void DisposeGpuResources()
    {
        if (_gpu == null) return;

        foreach (var kvp in _gpuWeights)
            if (kvp.Value != IntPtr.Zero) _gpu.FreeDevice(kvp.Value);
        _gpuWeights.Clear();

        foreach (var kvp in _gpuDeinterleavedWeights)
        {
            if (kvp.Value.W0 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W0);
            if (kvp.Value.W1 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W1);
            if (kvp.Value.W2 != IntPtr.Zero) _gpu.FreeDevice(kvp.Value.W2);
        }
        _gpuDeinterleavedWeights.Clear();

        foreach (var kvp in _gpuWeightsF16)
            if (kvp.Value != IntPtr.Zero) _gpu.FreeDevice(kvp.Value);
        _gpuWeightsF16.Clear();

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

        public GpuFrame Retain() { RefCount++; return this; }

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
        for (int i = 0; i < frames.Count; i++) frames[i].Release(pool);
    }

    private static ushort ToHalfBitsClamped(float v)
        => BitConverter.HalfToUInt16Bits((Half)Math.Clamp(v, -65504.0f, 65504.0f));

    private IntPtr GetGpuWeight(string name)
    {
        if (_gpuWeights.TryGetValue(name, out var d)) return d;
        float[] data = LoadTensorFloats(_weights, name);
        nuint bytes = (nuint)((long)data.Length * sizeof(float));
        IntPtr dMem = _gpu!.AllocateDevice(bytes);
        fixed (float* p = data) _gpu.CopyToDevice(dMem, (IntPtr)p, bytes);
        _gpuWeights[name] = dMem;
        return dMem;
    }

    private IntPtr? TryGetGpuWeight(string name)
    {
        if (_gpuWeights.TryGetValue(name, out var d)) return d;
        if (!_weights.ContainsTensor(name)) return null;
        return GetGpuWeight(name);
    }

    private IntPtr GetGpuWeightF16(string name)
    {
        if (_gpuWeightsF16.TryGetValue(name, out var cached)) return cached;
        float[] raw = LoadTensorFloats(_weights, name);
        ushort[] f16 = new ushort[raw.Length];
        if (raw.Length >= 65536)
            Parallel.For(0, raw.Length, i => f16[i] = ToHalfBitsClamped(raw[i]));
        else
            for (int i = 0; i < raw.Length; i++) f16[i] = ToHalfBitsClamped(raw[i]);
        nuint bytes = (nuint)((long)f16.Length * sizeof(ushort));
        IntPtr dMem = _gpu!.AllocateDevice(bytes);
        fixed (ushort* p = f16) _gpu.CopyToDevice(dMem, (IntPtr)p, bytes);
        _gpuWeightsF16[name] = dMem;
        return dMem;
    }

    private (IntPtr W0, IntPtr W1, IntPtr W2) GetGpuDeinterleavedWeight(string name, int outC, int inC, int spatialKernelSize)
    {
        if (_gpuDeinterleavedWeights.TryGetValue(name, out var cached)) return cached;
        float[] raw = LoadTensorFloats(_weights, name);
        int sliceLen = checked(outC * inC * spatialKernelSize);
        int expectedLen = checked(sliceLen * 3);
        if (raw.Length != expectedLen)
            throw new InvalidDataException($"Tensor '{name}' length {raw.Length} != expected {expectedLen}.");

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
        IntPtr d1 = IntPtr.Zero, d2 = IntPtr.Zero;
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

    private (IntPtr W0, IntPtr W1, IntPtr W2) GetGpuDeinterleavedTapWeightsF16(string name, int outC, int inC)
    {
        if (_gpuDeinterleavedTapF16.TryGetValue(name, out var cached)) return cached;
        float[] raw = LoadTensorFloats(_weights, name);
        int tapStride = checked(outC * inC);
        int sliceLen = checked(9 * tapStride);
        int expectedLen = checked(3 * sliceLen);
        if (raw.Length != expectedLen)
            throw new InvalidDataException($"Tensor '{name}' length {raw.Length} != expected {expectedLen}.");

        ushort[] w0 = new ushort[sliceLen];
        ushort[] w1 = new ushort[sliceLen];
        ushort[] w2 = new ushort[sliceLen];
        Parallel.For(0, outC, oc =>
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
        IntPtr d1 = IntPtr.Zero, d2 = IntPtr.Zero;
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

    private void LaunchConv3x3(IntPtr dSrc, IntPtr dDst, IntPtr dW, IntPtr dB, int inC, int outC, int h, int w)
    {
        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dSrc; pArgs[1] = &dDst; pArgs[2] = &dW; pArgs[3] = &dB;
        pArgs[4] = &inC; pArgs[5] = &outC; pArgs[6] = &h; pArgs[7] = &w;
        _gpu!.LaunchKernel(_fnConv2d3x3, (uint)((w + 15) / 16), (uint)((h + 15) / 16), (uint)outC, 16, 16, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "conv2d_3x3");
    }

    private void LaunchConv1x1(IntPtr dSrc, IntPtr dDst, IntPtr dW, IntPtr dB, int inC, int outC, int spatial)
    {
        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dSrc; pArgs[1] = &dDst; pArgs[2] = &dW; pArgs[3] = &dB;
        pArgs[4] = &inC; pArgs[5] = &outC; pArgs[6] = &spatial;
        _gpu!.LaunchKernel(_fnConv2d1x1, (uint)((spatial + 15) / 16), (uint)((outC + 15) / 16), 1, 16, 16, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "conv2d_1x1");
    }

    private void LaunchWanRmsNormSilu(IntPtr dSrc, IntPtr dDst, IntPtr dGamma, int channels, int spatial, bool applySilu)
    {
        int siluFlag = applySilu ? 1 : 0;
        void** pArgs = stackalloc void*[6];
        pArgs[0] = &dSrc; pArgs[1] = &dDst; pArgs[2] = &dGamma;
        pArgs[3] = &channels; pArgs[4] = &spatial; pArgs[5] = &siluFlag;
        _gpu!.LaunchKernel(_fnWanRmsNormSilu, (uint)((spatial + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "wan_rmsnorm_silu");
    }

    private void LaunchTensorAdd(IntPtr dTarget, IntPtr dSource, int count)
    {
        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dTarget; pArgs[1] = &dSource; pArgs[2] = &count;
        _gpu!.LaunchKernel(_fnTensorAdd, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "tensor_add");
    }

    private void LaunchWanSpatialAttention(IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dOut, int spatial, int channels)
    {
        if (channels > 384)
            throw new NotSupportedException($"GPU wan_spatial_attention requires channels <= 384, got {channels}.");
        float scale = 1.0f / MathF.Sqrt(channels);
        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dQ; pArgs[1] = &dK; pArgs[2] = &dV; pArgs[3] = &dOut;
        pArgs[4] = &spatial; pArgs[5] = &channels; pArgs[6] = &scale;
        if (_fnWanSpatialAttnFast != IntPtr.Zero)
        {
            _gpu!.LaunchKernel(_fnWanSpatialAttnFast, (uint)((spatial + 31) / 32), 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "wan_spatial_attention_fast");
            return;
        }
        _gpu!.LaunchKernel(_fnWanSpatialAttn, (uint)spatial, 1, 1, 128, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "wan_spatial_attention");
    }

    private void LaunchF32ToF16(IntPtr dSrcF32, IntPtr dDstF16, int totalElems)
    {
        int n = totalElems;
        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dSrcF32; pArgs[1] = &dDstF16; pArgs[2] = &n;
        uint gridX = (uint)((((long)totalElems + 3) / 4 + 255) / 256);
        _gpu!.LaunchKernel(_fnF32ToF16, gridX, 1, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "f32_to_f16_batch");
    }

    private void LaunchTransposeTcToCt(IntPtr dDstPlanar, IntPtr dSrcTc, int outC, int totalOutLen, int curT)
    {
        int tStart = 0, accumulate = 0, clampAudio = 0;
        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dDstPlanar; pArgs[1] = &dSrcTc; pArgs[2] = &outC; pArgs[3] = &totalOutLen;
        pArgs[4] = &tStart; pArgs[5] = &curT; pArgs[6] = &accumulate; pArgs[7] = &clampAudio;
        _gpu!.LaunchKernel(_fnTransposeTcToCt, (uint)((curT + 255) / 256), (uint)outC, 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "qwen3_transpose_tc_to_ct_f32");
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
        pArgs[0] = &dXF16; pArgs[1] = &dWTapF16; pArgs[2] = &dYF32; pArgs[3] = &dBiasF32; pArgs[4] = &dResidualF32;
        pArgs[5] = &inC; pArgs[6] = &outC; pArgs[7] = &t; pArgs[8] = &h; pArgs[9] = &w; pArgs[10] = &flags;
        int totalN = h * w;
        _gpu!.LaunchKernel(_fnConv3dImplicit, (uint)((outC + 127) / 128), (uint)((totalN + 127) / 128), 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "conv3d_k3_implicit_f16_mma");
    }

    private void LaunchGemmF16Async(IntPtr dXF16, IntPtr dYF32, IntPtr dWF16, IntPtr dBiasF32, IntPtr dResidualF32, int batch, int outC, int inC)
    {
        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dYF32; pArgs[1] = &dXF16; pArgs[2] = &dWF16;
        pArgs[3] = &inC; pArgs[4] = &outC; pArgs[5] = &batch;
        pArgs[6] = &dBiasF32; pArgs[7] = &dResidualF32;
        _gpu!.LaunchKernel(_fnGemmF16Async, (uint)((outC + 127) / 128), (uint)((batch + 127) / 128), 1, 256, 1, 1, 0, IntPtr.Zero, (IntPtr)pArgs, "gemm_f16_mma_async");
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

    private float[] EncodePlanarVideoGpu(
        IReadOnlyList<float[]> planarFrames,
        int width,
        int height,
        int temporalLatentFrames,
        int latentH,
        int latentW)
    {
        var gpu = _gpu!;
        var pool = gpu.BufferPool;
        gpu.MakeCurrent();

        int planarLen = checked(3 * height * width);
        int latentFrameFloats = LatentChannels * latentH * latentW;
        float[] output = new float[checked(temporalLatentFrames * latentFrameFloats)];

        var cache = new GpuCausalFeatureCache();
        var activeFrames = new HashSet<GpuFrame>();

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
                int chunkCount = firstChunk ? 1 : TemporalScaleFactor;
                var chunkInputs = new List<GpuFrame>(chunkCount);

                try
                {
                    for (int k = 0; k < chunkCount; k++)
                    {
                        int srcIdx = firstChunk ? 0 : Math.Min(1 + (chunkIdx - 1) * TemporalScaleFactor + k, planarFrames.Count - 1);
                        float[] src = planarFrames[srcIdx];
                        if (src.Length < planarLen)
                            throw new ArgumentException($"Planar frame {srcIdx} length ({src.Length}) < {planarLen}.", nameof(planarFrames));

                        var gf = AllocFrame(planarLen);
                        fixed (float* pSrc = src)
                            gpu.CopyToDevice(gf.Ptr, (IntPtr)pSrc, (nuint)((long)planarLen * sizeof(float)));
                        chunkInputs.Add(gf);
                    }

                    Span<float> dstSlice = output.AsSpan(chunkIdx * latentFrameFloats, latentFrameFloats);
                    EncodeChunkGpuInto(chunkInputs, height, width, cache, firstChunk, dstSlice, latentH, latentW, AllocFrame);
                }
                finally
                {
                    ReleaseFrames(chunkInputs, pool);
                }
            }
        }
        finally
        {
            cache.Clear(pool);
            if (activeFrames.Count > 0)
            {
                foreach (var frame in activeFrames) frame.ForceReturn(pool);
                activeFrames.Clear();
            }
        }

        return output;
    }

    private void EncodeChunkGpuInto(
        List<GpuFrame> inputFrames,
        int height,
        int width,
        GpuCausalFeatureCache cache,
        bool firstChunk,
        Span<float> normalizedLatentOut,
        int latentH,
        int latentW,
        Func<int, GpuFrame> allocFrame)
    {
        var gpu = _gpu!;
        var pool = gpu.BufferPool;
        int curH = height;
        int curW = width;

        List<GpuFrame> frames = RunCausalConv3DGpu(inputFrames, 3, 96, curH, curW, "encoder.conv1", cache, allocFrame);
        // Note: inputFrames are released by caller (EncodePlanarVideoGpu).

        frames = RunResNetBlockGpu(frames, 96, 96, curH, curW, "encoder.downsamples.0", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 96, 96, curH, curW, "encoder.downsamples.1", cache, allocFrame);
        frames = RunDownsample2DGpu(frames, 96, ref curH, ref curW, "encoder.downsamples.2", allocFrame);

        frames = RunResNetBlockWithShortcutGpu(frames, 96, 192, curH, curW, "encoder.downsamples.3", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 192, 192, curH, curW, "encoder.downsamples.4", cache, allocFrame);
        frames = RunDownsample3DGpu(frames, 192, ref curH, ref curW, "encoder.downsamples.5", cache, firstChunk, allocFrame);

        frames = RunResNetBlockWithShortcutGpu(frames, 192, 384, curH, curW, "encoder.downsamples.6", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "encoder.downsamples.7", cache, allocFrame);
        frames = RunDownsample3DGpu(frames, 384, ref curH, ref curW, "encoder.downsamples.8", cache, firstChunk, allocFrame);

        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "encoder.downsamples.9", cache, allocFrame);
        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "encoder.downsamples.10", cache, allocFrame);

        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "encoder.middle.0", cache, allocFrame);
        frames = RunSpatialAttentionGpu(frames, 384, curH, curW, "encoder.middle.1", allocFrame);
        frames = RunResNetBlockGpu(frames, 384, 384, curH, curW, "encoder.middle.2", cache, allocFrame);

        // Head: RMSNorm + SiLU -> CausalConv3D (384 -> 32)
        IntPtr dHeadGamma = GetGpuWeight("encoder.head.0.gamma");
        int spatial = curH * curW;
        var normedFrames = new List<GpuFrame>(frames.Count);
        try
        {
            for (int i = 0; i < frames.Count; i++)
            {
                var normed = allocFrame(384 * spatial);
                LaunchWanRmsNormSilu(frames[i].Ptr, normed.Ptr, dHeadGamma, 384, spatial, applySilu: true);
                normedFrames.Add(normed);
            }
        }
        finally
        {
            ReleaseFrames(frames, pool);
        }

        try
        {
            frames = RunCausalConv3DGpu(normedFrames, 384, 32, curH, curW, "encoder.head.2", cache, allocFrame);
        }
        finally
        {
            ReleaseFrames(normedFrames, pool);
        }

        // Pre-quant 1x1 conv1 (32 -> 32)
        int outSpatial = latentH * latentW;
        GpuFrame moments = allocFrame(32 * outSpatial);
        try
        {
            LaunchConv1x1Smart(frames[0].Ptr, moments.Ptr, "conv1.weight", "conv1.bias", 32, 32, outSpatial);
            gpu.Synchronize();

            float[] momentsHost = new float[32 * outSpatial];
            fixed (float* pM = momentsHost)
                gpu.CopyToHost((IntPtr)pM, moments.Ptr, (nuint)((long)momentsHost.Length * sizeof(float)));

            for (int c = 0; c < LatentChannels; c++)
            {
                float mean = Wan3DVaeDecoder.LatentsMean[c];
                float invStd = 1.0f / Wan3DVaeDecoder.LatentsStd[c];
                int chOff = c * outSpatial;
                for (int s = 0; s < outSpatial; s++)
                    normalizedLatentOut[chOff + s] = (momentsHost[chOff + s] - mean) * invStd;
            }
        }
        finally
        {
            moments.Release(pool);
            ReleaseFrames(frames, pool);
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

        // Use FP16 Tensor Core implicit GEMM everywhere when fused NHWC transpose is available (no HW <= 65535 limit!)
        if (UseFp16TensorCore && (HasFusedNhwcTranspose || spatial <= 65535) && outC <= 65535)
        {
            var (dW0, dW1, dW2) = GetGpuDeinterleavedTapWeightsF16($"{prefix}.weight", outC, inC);
            IntPtr dB = TryGetGpuWeight($"{prefix}.bias") ?? IntPtr.Zero;
            int inElems = inC * spatial;
            bool fused = HasFusedNhwcTranspose;
            var (dInNhwc, inNhwcCap) = fused ? (IntPtr.Zero, (nuint)0) : pool.Rent((nuint)((long)inElems * sizeof(float)));
            var (dOutNhwc, outNhwcCap) = pool.Rent((nuint)((long)outFloats * sizeof(float)));
            var convertedF16 = new Dictionary<IntPtr, (IntPtr Ptr, nuint Cap)>();

            IntPtr ConvertOnce(GpuFrame frame)
            {
                if (convertedF16.TryGetValue(frame.Ptr, out var existing)) return existing.Ptr;
                var rented = pool.Rent((nuint)((long)inElems * sizeof(ushort)));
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
                        LaunchConv3dImplicitF16(ConvertOnce(t1), dOutNhwc, dW1, IntPtr.Zero, dOutNhwc, inC, outC, H, W);
                    if (t0 != null)
                        LaunchConv3dImplicitF16(ConvertOnce(t0), dOutNhwc, dW0, IntPtr.Zero, dOutNhwc, inC, outC, H, W);

                    if (fused)
                        LaunchNhwcF32ToNchwF32(dOutNhwc, dst.Ptr, outC, spatial);
                    else
                        LaunchNhwcToNchw(dOutNhwc, dst.Ptr, outC, spatial);
                    output.Add(dst);
                }
            }
            finally
            {
                foreach (var entry in convertedF16.Values) pool.Return(entry.Ptr, entry.Cap);
                if (dInNhwc != IntPtr.Zero) pool.Return(dInNhwc, inNhwcCap);
                pool.Return(dOutNhwc, outNhwcCap);
            }
        }
        else
        {
            // Stage 0 (e.g. 512x512 = 262,144 > 65,535): stay 100% on GPU using conv2d_3x3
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
            cache.Update(prefix, cachedT1, inputFrames[0], pool);
        else if (count >= 2)
            cache.Update(prefix, inputFrames[^2], inputFrames[^1], pool);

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
        try { conv1Frames = RunCausalConv3DGpu(norm1Frames, inC, outC, H, W, $"{prefix}.residual.2", cache, allocFrame); }
        finally { ReleaseFrames(norm1Frames, pool); }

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
        finally { ReleaseFrames(conv1Frames, pool); }

        List<GpuFrame> conv2Frames;
        try { conv2Frames = RunCausalConv3DGpu(norm2Frames, outC, outC, H, W, $"{prefix}.residual.6", cache, allocFrame); }
        finally { ReleaseFrames(norm2Frames, pool); }

        int totalFloats = outC * spatial;
        for (int k = 0; k < conv2Frames.Count; k++)
            LaunchTensorAdd(conv2Frames[k].Ptr, inputFrames[k].Ptr, totalFloats);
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
        finally { ReleaseFrames(inputFrames, pool); }

        List<GpuFrame> conv1Frames;
        try { conv1Frames = RunCausalConv3DGpu(norm1Frames, inC, outC, H, W, $"{prefix}.residual.2", cache, allocFrame); }
        finally { ReleaseFrames(norm1Frames, pool); }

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
        finally { ReleaseFrames(conv1Frames, pool); }

        List<GpuFrame> conv2Frames;
        try { conv2Frames = RunCausalConv3DGpu(norm2Frames, outC, outC, H, W, $"{prefix}.residual.6", cache, allocFrame); }
        finally { ReleaseFrames(norm2Frames, pool); }

        int totalFloats = outC * spatial;
        for (int k = 0; k < conv2Frames.Count; k++)
            LaunchTensorAdd(conv2Frames[k].Ptr, shortcutFrames[k].Ptr, totalFloats);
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
                    LaunchWanSpatialAttention(qkv.Ptr, qkv.Ptr + planeBytes, qkv.Ptr + planeBytes * 2, attnOut.Ptr, spatial, channels);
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

    private List<GpuFrame> RunDownsample2DGpu(
        List<GpuFrame> inputFrames,
        int channels,
        ref int H,
        ref int W,
        string prefix,
        Func<int, GpuFrame> allocFrame)
    {
        var gpu = _gpu!;
        var pool = gpu.BufferPool;
        int outH = H / 2;
        int outW = W / 2;
        int inLen = channels * H * W;
        int outLen = channels * outH * outW;
        float[] convW = GetW($"{prefix}.resample.1.weight");
        float[]? convB = TryGetW($"{prefix}.resample.1.bias");
        float[] hostIn = new float[inLen];
        float[] hostOut = new float[outLen];

        var result = new List<GpuFrame>(inputFrames.Count);
        try
        {
            gpu.Synchronize();
            fixed (float* pW = convW, pB = convB, pIn = hostIn, pOut = hostOut)
            {
                for (int i = 0; i < inputFrames.Count; i++)
                {
                    gpu.CopyToHost((IntPtr)pIn, inputFrames[i].Ptr, (nuint)((long)inLen * sizeof(float)));
                    Wan3DVaeDecoder.Conv2D_3x3_Stride2_AsymPad(pIn, pOut, pW, pB, channels, channels, H, W);
                    var dst = allocFrame(outLen);
                    gpu.CopyToDevice(dst.Ptr, (IntPtr)pOut, (nuint)((long)outLen * sizeof(float)));
                    result.Add(dst);
                }
            }
        }
        catch
        {
            ReleaseFrames(result, pool);
            throw;
        }
        finally
        {
            ReleaseFrames(inputFrames, pool);
        }

        H = outH;
        W = outW;
        return result;
    }

    private List<GpuFrame> RunDownsample3DGpu(
        List<GpuFrame> inputFrames,
        int channels,
        ref int H,
        ref int W,
        string prefix,
        GpuCausalFeatureCache cache,
        bool firstChunk,
        Func<int, GpuFrame> allocFrame)
    {
        var pool = _gpu!.BufferPool;
        List<GpuFrame> spatialFrames = RunDownsample2DGpu(inputFrames, channels, ref H, ref W, prefix, allocFrame);
        string timeKey = $"{prefix}.time_conv";

        if (firstChunk)
        {
            cache.Update(timeKey, null, spatialFrames[^1], pool);
            return spatialFrames;
        }

        var (_, prevLastFrame) = cache.GetPastFrames(timeKey);
        var (dW0, dW1, dW2) = GetGpuDeinterleavedWeight($"{timeKey}.weight", channels, channels, 1);
        IntPtr dB = TryGetGpuWeight($"{timeKey}.bias") ?? IntPtr.Zero;

        int spatial = H * W;
        int outCount = spatialFrames.Count / 2;
        int outLen = channels * spatial;
        var outFrames = new List<GpuFrame>(outCount);
        GpuFrame accumTmp = allocFrame(outLen);

        try
        {
            for (int o = 0; o < outCount; o++)
            {
                int startIdx = o * 2;
                GpuFrame? f0 = startIdx == 0 ? prevLastFrame : spatialFrames[startIdx - 1];
                GpuFrame f1 = spatialFrames[startIdx];
                GpuFrame f2 = spatialFrames[startIdx + 1];

                GpuFrame dst = allocFrame(outLen);
                LaunchConv1x1(f2.Ptr, dst.Ptr, dW2, dB, channels, channels, spatial);
                LaunchConv1x1(f1.Ptr, accumTmp.Ptr, dW1, IntPtr.Zero, channels, channels, spatial);
                LaunchTensorAdd(dst.Ptr, accumTmp.Ptr, outLen);
                if (f0 != null)
                {
                    LaunchConv1x1(f0.Ptr, accumTmp.Ptr, dW0, IntPtr.Zero, channels, channels, spatial);
                    LaunchTensorAdd(dst.Ptr, accumTmp.Ptr, outLen);
                }
                outFrames.Add(dst);
            }

            cache.Update(timeKey, null, spatialFrames[^1], pool);
            return outFrames;
        }
        catch
        {
            ReleaseFrames(outFrames, pool);
            throw;
        }
        finally
        {
            accumTmp.Release(pool);
            ReleaseFrames(spatialFrames, pool);
        }
    }
}
