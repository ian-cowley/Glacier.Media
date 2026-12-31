namespace Glacier.Media.Video.Ltx2;

using System;
using System.Buffers;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Format;
using Glacier.Inference.Gguf;

/// <summary>
/// Pure .NET 10 real-weight 2x spatial latent upsampler matching Lightricks
/// <c>LTX2LatentUpsamplerModel</c> (<c>latent_upsampler/diffusion_pytorch_model.safetensors</c>, BF16, 73 tensors).
/// <para>
/// Exact architecture:
/// <list type="bullet">
/// <item><c>initial_conv</c> (<c>Conv3d [1024, 128, 3, 3, 3]</c>) + <c>initial_norm</c> (<c>GroupNorm(32, 1024)</c>) + <c>SiLU</c></item>
/// <item><c>res_blocks.0..3</c>: 4x 3D ResBlocks (<c>conv1 -&gt; GroupNorm(32) -&gt; SiLU -&gt; conv2 -&gt; GroupNorm(32) -&gt; + res -&gt; SiLU</c>)</item>
/// <item><c>upsampler</c>: <c>SpatialRationalResampler(scale=2.0)</c> = <c>Conv2d [4096, 1024, 3, 3]</c> + <c>PixelShuffle(2)</c> (<c>blur_down</c> is identity when <c>stride=1</c>)</item>
/// <item><c>post_upsample_res_blocks.0..3</c>: 4x 3D ResBlocks @ 1024 channels</item>
/// <item><c>final_conv</c> (<c>Conv3d [128, 1024, 3, 3, 3]</c>)</item>
/// </list>
/// All 18 3D convolutions execute on NVIDIA CUDA / AMD ROCm/HIP via the fused Tensor Core / WMMA
/// <c>conv3d_k3_implicit_f16_mma</c> kernel (zero im2col, NHWC layout, tap-major FP16 weights) with
/// WDDM-guarded weight caching/streaming and clean CPU fallback.
/// Operates on <b>unnormalized</b> video latents (<c>denorm -&gt; upsample -&gt; renorm</c>).
/// </para>
/// </summary>
public sealed unsafe class Ltx2SpatialLatentUpscaler : IDisposable
{
    private const long MaxIm2ColFloats = 16L * 1024 * 1024;
    private const ulong MinGpuVramHeadroomBytes = 256UL * 1024 * 1024;
    private const float GroupNormEps = 1e-5f;

    private readonly Conv3dLayer _initialConv;
    private readonly GroupNormLayer _initialNorm;
    private readonly ResBlock3d[] _preBlocks;
    private readonly Conv2dLayer _upsampleConv;
    private readonly ResBlock3d[] _postBlocks;
    private readonly Conv3dLayer _finalConv;
    private readonly int _numGroups;

    private MediaGpuRuntime? _gpu;
    private IntPtr _fnConv3dImplicit;
    private IntPtr _fnF32ToF16;
    private IntPtr _fnGroupNormSiluNhwc;
    private IntPtr _fnPixelShuffle2xNhwc;
    private IntPtr _computeStream;
    private bool _disposed;

    public int InChannels => _initialConv.InC;
    public int MidChannels => _initialConv.OutC;
    public int NumGroups => _numGroups;
    public bool HasTrainedWeights => true;
    public bool IsGpuAccelerated => _gpu != null && _fnConv3dImplicit != IntPtr.Zero && _fnF32ToF16 != IntPtr.Zero;
    public bool IsFullGpuResident => IsGpuAccelerated && _fnGroupNormSiluNhwc != IntPtr.Zero && _fnPixelShuffle2xNhwc != IntPtr.Zero;
    public string ActiveBackend => IsGpuAccelerated ? _gpu!.ActiveBackend : "Cpu";
    public double LastUpsampleMilliseconds { get; private set; }
    public ulong PeakVramBytes { get; private set; }

    private sealed record Conv3dLayer(ushort[] WF16TapOutIn, float[] B, int OutC, int InC);
    private sealed record Conv2dLayer(ushort[] WF16OutIn, float[] B, int OutC, int InC, int KH, int KW, ushort[]? WF16TapOutIn = null);
    private sealed record GroupNormLayer(float[] Weight, float[] Bias);
    private sealed record ResBlock3d(Conv3dLayer Conv1, GroupNormLayer Norm1, Conv3dLayer Conv2, GroupNormLayer Norm2);

    private Ltx2SpatialLatentUpscaler(
        Conv3dLayer initialConv,
        GroupNormLayer initialNorm,
        ResBlock3d[] preBlocks,
        Conv2dLayer upsampleConv,
        ResBlock3d[] postBlocks,
        Conv3dLayer finalConv,
        int numGroups,
        MediaGpuRuntime? gpu)
    {
        _initialConv = initialConv;
        _initialNorm = initialNorm;
        _preBlocks = preBlocks;
        _upsampleConv = upsampleConv;
        _postBlocks = postBlocks;
        _finalConv = finalConv;
        _numGroups = numGroups;
        _gpu = gpu;
        if (_gpu != null)
        {
            _fnConv3dImplicit = _gpu.TryGetFunction("conv3d_k3_implicit_f16_mma");
            _fnF32ToF16 = _gpu.TryGetFunction("f32_to_f16_batch");
            _fnGroupNormSiluNhwc = _gpu.TryGetFunction("group_norm_silu_nhwc_f32");
            _fnPixelShuffle2xNhwc = _gpu.TryGetFunction("pixel_shuffle_2x_nhwc_f32");
            if (_fnConv3dImplicit == IntPtr.Zero || _fnF32ToF16 == IntPtr.Zero)
            {
                GlacierDiagnostics.LogWarning("[Ltx2SpatialLatentUpscaler] conv3d_k3_implicit_f16_mma unavailable; falling back to CPU.");
                _gpu.Dispose();
                _gpu = null;
            }
            else if (_gpu.Driver.StreamCreate(out IntPtr stream, 1u) == 0)
            {
                _computeStream = stream;
            }
        }
    }

    public static Ltx2SpatialLatentUpscaler LoadFromDirectory(
        string upscalerDir,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        int numGroups = 32)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(upscalerDir);
        if (!Directory.Exists(upscalerDir))
            throw new DirectoryNotFoundException($"LTX-2 latent upsampler directory not found: '{upscalerDir}'.");

        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);

        try
        {
            using var store = ShardedSafetensorsStore.Open(upscalerDir);

            Conv3dLayer LoadC3(string prefix)
            {
                string wKey = prefix + ".weight";
                if (!store.TryGetTensor(wKey, out SafetensorsTensorInfo wi, out byte* wPtr))
                    throw new InvalidDataException($"Missing '{wKey}' in '{upscalerDir}'.");
                int outC = (int)wi.Shape[0];
                int inC = (int)wi.Shape[1];
                ushort[] wf16 = PackConv3dF16TapOutInFromPtr(wPtr, wi.Dtype, outC, inC);
                float[] b = store.ReadAsFloat32Array(prefix + ".bias");
                return new Conv3dLayer(wf16, b, outC, inC);
            }

            Conv2dLayer LoadC2(string prefix)
            {
                string wKey = prefix + ".weight";
                if (!store.TryGetTensor(wKey, out SafetensorsTensorInfo wi, out byte* wPtr))
                    throw new InvalidDataException($"Missing '{wKey}' in '{upscalerDir}'.");
                int outC = (int)wi.Shape[0];
                int inC = (int)wi.Shape[1];
                int kH = (int)wi.Shape[2];
                int kW = (int)wi.Shape[3];
                ushort[] wf16 = PackConv2dF16OutInFromPtr(wPtr, wi.Dtype, outC, inC, kH, kW);
                ushort[]? wf16Tap = (kH == 3 && kW == 3) ? PackConv2d3x3F16TapOutIn(wf16, outC, inC) : null;
                float[] b = store.ReadAsFloat32Array(prefix + ".bias");
                return new Conv2dLayer(wf16, b, outC, inC, kH, kW, wf16Tap);
            }

            GroupNormLayer LoadGn(string prefix) => new(
                store.ReadAsFloat32Array(prefix + ".weight"),
                store.ReadAsFloat32Array(prefix + ".bias"));

            ResBlock3d LoadRes(string prefix) => new(
                LoadC3(prefix + ".conv1"),
                LoadGn(prefix + ".norm1"),
                LoadC3(prefix + ".conv2"),
                LoadGn(prefix + ".norm2"));

            var initialConv = LoadC3("initial_conv");
            var initialNorm = LoadGn("initial_norm");

            var preBlocks = new ResBlock3d[4];
            for (int i = 0; i < 4; i++)
                preBlocks[i] = LoadRes($"res_blocks.{i}");

            var upsampleConv = LoadC2("upsampler.conv");

            var postBlocks = new ResBlock3d[4];
            for (int i = 0; i < 4; i++)
                postBlocks[i] = LoadRes($"post_upsample_res_blocks.{i}");

            var finalConv = LoadC3("final_conv");

            // Note: upsampler.blur_down.kernel is intentionally unused because scale=2.0 -> stride=1 is exact identity in Lightricks BlurDownsample.
            return new Ltx2SpatialLatentUpscaler(
                initialConv, initialNorm, preBlocks, upsampleConv, postBlocks, finalConv, numGroups, gpu);
        }
        catch
        {
            gpu?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a deterministic synthetic <see cref="Ltx2SpatialLatentUpscaler"/> for unit and parity tests
    /// without external safetensors checkpoints.
    /// </summary>
    public static Ltx2SpatialLatentUpscaler CreateSyntheticForTest(
        int inChannels = 16,
        int midChannels = 32,
        int numGroups = 8,
        int numPreBlocks = 2,
        int numPostBlocks = 2,
        int seed = 42,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        var rng = new Random(seed);
        float Next(float scale) => (float)((rng.NextDouble() * 2.0 - 1.0) * scale);

        Conv3dLayer MakeC3(int outC, int inC)
        {
            float s = 0.5f / MathF.Sqrt(Math.Max(1, inC * 27));
            var w = new ushort[checked(27 * outC * inC)];
            for (int i = 0; i < w.Length; i++)
                w[i] = BitConverter.HalfToUInt16Bits((Half)Next(s));
            var b = new float[outC];
            for (int i = 0; i < outC; i++) b[i] = Next(0.02f);
            return new Conv3dLayer(w, b, outC, inC);
        }

        Conv2dLayer MakeC2(int outC, int inC, int kH, int kW)
        {
            float s = 0.5f / MathF.Sqrt(Math.Max(1, inC * kH * kW));
            var w = new ushort[checked(outC * inC * kH * kW)];
            for (int i = 0; i < w.Length; i++)
                w[i] = BitConverter.HalfToUInt16Bits((Half)Next(s));
            var b = new float[outC];
            for (int i = 0; i < outC; i++) b[i] = Next(0.02f);
            ushort[]? wTap = (kH == 3 && kW == 3) ? PackConv2d3x3F16TapOutIn(w, outC, inC) : null;
            return new Conv2dLayer(w, b, outC, inC, kH, kW, wTap);
        }

        GroupNormLayer MakeGn(int ch)
        {
            var w = new float[ch];
            var b = new float[ch];
            for (int i = 0; i < ch; i++) { w[i] = 1f + Next(0.1f); b[i] = Next(0.02f); }
            return new GroupNormLayer(w, b);
        }

        ResBlock3d MakeRes(int ch) => new(MakeC3(ch, ch), MakeGn(ch), MakeC3(ch, ch), MakeGn(ch));

        var pre = new ResBlock3d[numPreBlocks];
        for (int i = 0; i < numPreBlocks; i++) pre[i] = MakeRes(midChannels);
        var post = new ResBlock3d[numPostBlocks];
        for (int i = 0; i < numPostBlocks; i++) post[i] = MakeRes(midChannels);

        MediaGpuRuntime? gpu = devicePreference is MediaDevicePreference.Cpu or MediaDevicePreference.Metal
            ? null
            : MediaGpuRuntime.TryAcquire(devicePreference);

        return new Ltx2SpatialLatentUpscaler(
            MakeC3(midChannels, inChannels),
            MakeGn(midChannels),
            pre,
            MakeC2(midChannels * 4, midChannels, 3, 3),
            post,
            MakeC3(inChannels, midChannels),
            numGroups,
            gpu);
    }

    /// <summary>
    /// Upscales <b>unnormalized</b> video latents spatially by 2x:
    /// <c>[vFrames, vH, vW, channels] -&gt; [vFrames, vH * 2, vW * 2, channels]</c>.
    /// </summary>
    public float[] Upsample2x(ReadOnlySpan<float> unnormLatentsTHWC, int vFrames, int vH, int vW, int channels)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (channels != InChannels)
            throw new ArgumentException($"Expected {InChannels} latent channels, got {channels}.", nameof(channels));
        int expected = checked(vFrames * vH * vW * channels);
        if (unnormLatentsTHWC.Length < expected)
            throw new ArgumentException("Input latent buffer is too small.", nameof(unnormLatentsTHWC));

        var sw = Stopwatch.StartNew();
        PeakVramBytes = 0UL;

        bool useGpu = IsGpuAccelerated && CanUseGpu();
        float[] input = unnormLatentsTHWC.Slice(0, expected).ToArray();

        if (useGpu && IsFullGpuResident && _upsampleConv.WF16TapOutIn != null)
        {
            float[] gpuOut = Upsample2xGpuResident(input, vFrames, vH, vW, channels);
            LastUpsampleMilliseconds = sw.Elapsed.TotalMilliseconds;
            return gpuOut;
        }

        using var scratch = new GpuScratch(useGpu ? _gpu : null, _computeStream, _fnConv3dImplicit, _fnF32ToF16);

        // 1. initial_conv -> initial_norm -> SiLU
        float[] x = RunConv3d(input, vFrames, vH, vW, _initialConv, scratch);
        int midC = MidChannels;
        GroupNormInPlace(x, vFrames * vH * vW, midC, _numGroups, _initialNorm, applySilu: true);

        // 2. Pre-upsample 3D ResBlocks
        foreach (ResBlock3d rb in _preBlocks)
            x = RunResBlock3d(x, vFrames, vH, vW, midC, rb, scratch);

        // 3. SpatialRationalResampler(scale=2.0): Conv2d [4*midC, midC, 3, 3] -> PixelShuffle(2)
        float[] up4 = RunConv2dPerFrame(x, vFrames, vH, vW, _upsampleConv, scratch);
        int outH = vH * 2;
        int outW = vW * 2;
        x = PixelShuffle2xNhwc(up4, vFrames, vH, vW, midC);

        // 4. Post-upsample 3D ResBlocks
        foreach (ResBlock3d rb in _postBlocks)
            x = RunResBlock3d(x, vFrames, outH, outW, midC, rb, scratch);

        // 5. final_conv -> [vFrames, 2*vH, 2*vW, inC]
        float[] output = RunConv3d(x, vFrames, outH, outW, _finalConv, scratch);

        PeakVramBytes = scratch.PeakBytes;
        LastUpsampleMilliseconds = sw.Elapsed.TotalMilliseconds;
        return output;
    }

    private float[] Upsample2xGpuResident(float[] inputNhwc, int t, int h, int w, int inC)
    {
        MediaGpuRuntime gpu = _gpu!;
        IntPtr stream = _computeStream;
        gpu.MakeCurrent();

        IntPtr dX = IntPtr.Zero, dY = IntPtr.Zero, dZ = IntPtr.Zero, dTmp16 = IntPtr.Zero;
        IntPtr dW = IntPtr.Zero, dB = IntPtr.Zero, dGnW = IntPtr.Zero, dGnB = IntPtr.Zero;
        nuint xCap = 0, yCap = 0, zCap = 0, tmp16Cap = 0, wCap = 0, bCap = 0, gnWCap = 0, gnBCap = 0;
        ulong peak = 0;

        void Sync()
        {
            if (stream != IntPtr.Zero) gpu.Driver.Check(gpu.Driver.StreamSynchronize(stream), "Sync(upscalerRes)");
            else gpu.Synchronize();
        }

        IntPtr Ensure(ref IntPtr ptr, ref nuint cap, nuint need)
        {
            if (cap < need)
            {
                if (ptr != IntPtr.Zero)
                {
                    Sync();
                    gpu.FreeDevice(ptr);
                }
                ptr = gpu.AllocateDevice(need);
                cap = need;
                ulong cur = xCap + yCap + zCap + tmp16Cap + wCap + bCap + gnWCap + gnBCap;
                if (cur > peak) peak = cur;
            }
            return ptr;
        }

        void HtoD(IntPtr dst, IntPtr src, nuint bytes)
        {
            if (stream != IntPtr.Zero)
            {
                gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dst, src, bytes, stream), "HtoD(upscalerRes)");
                Sync();
            }
            else
            {
                gpu.CopyToDevice(dst, src, bytes);
            }
        }

        void CastF32ToF16(IntPtr srcF32, IntPtr dstF16, int elems)
        {
            int nArg = elems;
            void** args = stackalloc void*[3] { &srcF32, &dstF16, &nArg };
            uint grid = (uint)((((long)elems + 3) / 4 + 255) / 256);
            gpu.LaunchKernel(_fnF32ToF16, grid, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "f32_to_f16_batch");
        }

        void RunConvImplicit(IntPtr srcF32, IntPtr dstF32, int curInC, int curOutC, int tt, int hh, int ww, ushort[] wf16Tap, float[] bias, int flags)
        {
            int totalN = tt * hh * ww;
            int inElems = checked(totalN * curInC);
            IntPtr tmp16 = Ensure(ref dTmp16, ref tmp16Cap, (nuint)((long)inElems * sizeof(ushort)));
            CastF32ToF16(srcF32, tmp16, inElems);

            nuint wBytes = (nuint)((long)wf16Tap.Length * sizeof(ushort));
            nuint bBytes = (nuint)((long)bias.Length * sizeof(float));
            if (dW != IntPtr.Zero) Sync();
            IntPtr wPtr = Ensure(ref dW, ref wCap, wBytes);
            IntPtr bPtr = Ensure(ref dB, ref bCap, bBytes);
            fixed (ushort* pw = wf16Tap) HtoD(wPtr, (IntPtr)pw, wBytes);
            fixed (float* pb = bias) HtoD(bPtr, (IntPtr)pb, bBytes);

            int inCA = curInC, outCA = curOutC, tA = tt, hA = hh, wA = ww, flagsA = flags;
            IntPtr resNull = IntPtr.Zero;
            void** args = stackalloc void*[11];
            args[0] = &tmp16; args[1] = &wPtr; args[2] = &dstF32; args[3] = &bPtr; args[4] = &resNull;
            args[5] = &inCA; args[6] = &outCA; args[7] = &tA; args[8] = &hA; args[9] = &wA; args[10] = &flagsA;
            uint gx = (uint)((curOutC + 127) / 128);
            uint gy = (uint)((totalN + 127) / 128);
            gpu.LaunchKernel(_fnConv3dImplicit, gx, gy, 1, 256, 1, 1, 0, stream, (IntPtr)args, "conv3d_k3_implicit_f16_mma");
        }

        void RunGroupNorm(IntPtr xPtr, GroupNormLayer gn, IntPtr resPtr, int n, int ch, bool applySilu)
        {
            nuint gnBytes = (nuint)((long)ch * sizeof(float));
            if (dGnW != IntPtr.Zero) Sync();
            IntPtr gwPtr = Ensure(ref dGnW, ref gnWCap, gnBytes);
            IntPtr gbPtr = Ensure(ref dGnB, ref gnBCap, gnBytes);
            fixed (float* pgw = gn.Weight) HtoD(gwPtr, (IntPtr)pgw, gnBytes);
            fixed (float* pgb = gn.Bias) HtoD(gbPtr, (IntPtr)pgb, gnBytes);

            int nA = n, cA = ch, gA = _numGroups, sA = applySilu ? 1 : 0;
            float epsA = GroupNormEps;
            void** args = stackalloc void*[9] { &xPtr, &gwPtr, &gbPtr, &resPtr, &nA, &cA, &gA, &epsA, &sA };
            gpu.LaunchKernel(_fnGroupNormSiluNhwc, (uint)_numGroups, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "group_norm_silu_nhwc_f32");
        }

        void RunResBlock(int curT, int curH, int curW, int ch, ResBlock3d rb)
        {
            int n = curT * curH * curW;
            nuint actBytes = (nuint)((long)n * ch * sizeof(float));
            IntPtr yPtr = Ensure(ref dY, ref yCap, actBytes);
            IntPtr zPtr = Ensure(ref dZ, ref zCap, actBytes);
            RunConvImplicit(dX, yPtr, ch, ch, curT, curH, curW, rb.Conv1.WF16TapOutIn, rb.Conv1.B, flags: 0);
            RunGroupNorm(yPtr, rb.Norm1, IntPtr.Zero, n, ch, applySilu: true);
            RunConvImplicit(yPtr, zPtr, ch, ch, curT, curH, curW, rb.Conv2.WF16TapOutIn, rb.Conv2.B, flags: 0);
            // Fused GroupNorm2 + residual add (dX) + SiLU in-place on zPtr, then swap dX <-> dZ!
            RunGroupNorm(zPtr, rb.Norm2, dX, n, ch, applySilu: true);
            (dX, dZ) = (dZ, dX);
            (xCap, zCap) = (zCap, xCap);
        }

        try
        {
            int midC = MidChannels;
            nuint inBytes = (nuint)((long)inputNhwc.Length * sizeof(float));
            IntPtr inPtr = Ensure(ref dX, ref xCap, inBytes);
            fixed (float* px = inputNhwc) HtoD(inPtr, (IntPtr)px, inBytes);

            // 1. initial_conv -> initial_norm -> SiLU
            IntPtr y0 = Ensure(ref dY, ref yCap, (nuint)((long)t * h * w * midC * sizeof(float)));
            RunConvImplicit(dX, y0, inC, midC, t, h, w, _initialConv.WF16TapOutIn, _initialConv.B, flags: 0);
            RunGroupNorm(y0, _initialNorm, IntPtr.Zero, t * h * w, midC, applySilu: true);
            (dX, dY) = (dY, dX);
            (xCap, yCap) = (yCap, xCap);

            // 2. Pre-upsample 3D ResBlocks
            foreach (ResBlock3d rb in _preBlocks)
                RunResBlock(t, h, w, midC, rb);

            // 3. SpatialRationalResampler(scale=2.0): 2D Conv3x3 (flags=4) -> PixelShuffle(2) entirely in VRAM!
            int outH = h * 2, outW = w * 2;
            IntPtr up4Ptr = Ensure(ref dY, ref yCap, (nuint)((long)t * h * w * _upsampleConv.OutC * sizeof(float)));
            RunConvImplicit(dX, up4Ptr, midC, _upsampleConv.OutC, t, h, w, _upsampleConv.WF16TapOutIn!, _upsampleConv.B, flags: 4);

            IntPtr shufPtr = Ensure(ref dZ, ref zCap, (nuint)((long)t * outH * outW * midC * sizeof(float)));
            {
                int tA = t, hA = h, wA = w, ocA = midC;
                long totalShuf = (long)t * outH * outW * midC;
                void** pArgs = stackalloc void*[6] { &up4Ptr, &shufPtr, &tA, &hA, &wA, &ocA };
                gpu.LaunchKernel(_fnPixelShuffle2xNhwc, (uint)((totalShuf + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)pArgs, "pixel_shuffle_2x_nhwc_f32");
            }
            (dX, dZ) = (dZ, dX);
            (xCap, zCap) = (zCap, xCap);

            // 4. Post-upsample 3D ResBlocks
            foreach (ResBlock3d rb in _postBlocks)
                RunResBlock(t, outH, outW, midC, rb);

            // 5. final_conv -> D2H
            int outElems = checked(t * outH * outW * _finalConv.OutC);
            nuint outBytes = (nuint)((long)outElems * sizeof(float));
            IntPtr outPtr = Ensure(ref dY, ref yCap, outBytes);
            RunConvImplicit(dX, outPtr, midC, _finalConv.OutC, t, outH, outW, _finalConv.WF16TapOutIn, _finalConv.B, flags: 0);

            var output = new float[outElems];
            Sync();
            fixed (float* po = output) gpu.CopyToHost((IntPtr)po, outPtr, outBytes);
            PeakVramBytes = peak;
            return output;
        }
        finally
        {
            try { Sync(); } catch { /* best-effort unwind sync */ }
            if (dX != IntPtr.Zero) gpu.FreeDevice(dX);
            if (dY != IntPtr.Zero) gpu.FreeDevice(dY);
            if (dZ != IntPtr.Zero) gpu.FreeDevice(dZ);
            if (dTmp16 != IntPtr.Zero) gpu.FreeDevice(dTmp16);
            if (dW != IntPtr.Zero) gpu.FreeDevice(dW);
            if (dB != IntPtr.Zero) gpu.FreeDevice(dB);
            if (dGnW != IntPtr.Zero) gpu.FreeDevice(dGnW);
            if (dGnB != IntPtr.Zero) gpu.FreeDevice(dGnB);
        }
    }

    private static ushort[] PackConv2d3x3F16TapOutIn(ushort[] wOutIn3x3, int outC, int inC)
    {
        var dst = new ushort[checked(9 * outC * inC)];
        int tapPlane = outC * inC;
        Parallel.For(0, outC, oc =>
        {
            int srcOcBase = oc * inC * 9;
            int dstOcOff = oc * inC;
            for (int ic = 0; ic < inC; ic++)
            {
                int srcBase = srcOcBase + ic * 9;
                int dstBase = dstOcOff + ic;
                for (int tap = 0; tap < 9; tap++)
                    dst[tap * tapPlane + dstBase] = wOutIn3x3[srcBase + tap];
            }
        });
        return dst;
    }

    private bool CanUseGpu()
    {
        if (_gpu == null) return false;
        try
        {
            var headroom = _gpu.QueryVramHeadroom();
            return headroom.SafeAvailableBytes >= MinGpuVramHeadroomBytes;
        }
        catch
        {
            return false;
        }
    }

    private float[] RunResBlock3d(float[] input, int t, int h, int w, int c, ResBlock3d rb, GpuScratch scratch)
    {
        int n = t * h * w;
        float[] y = RunConv3d(input, t, h, w, rb.Conv1, scratch);
        GroupNormInPlace(y, n, c, _numGroups, rb.Norm1, applySilu: true);
        float[] z = RunConv3d(y, t, h, w, rb.Conv2, scratch);
        GroupNormInPlace(z, n, c, _numGroups, rb.Norm2, applySilu: false);
        Parallel.For(0, z.Length, i =>
        {
            float v = z[i] + input[i];
            z[i] = v / (1f + MathF.Exp(-v));
        });
        return z;
    }

    private static float[] RunConv3d(float[] xNhwc, int t, int h, int w, Conv3dLayer conv, GpuScratch scratch)
    {
        if (scratch.IsActive)
            return scratch.RunConv3d(xNhwc, t, h, w, conv);

        // CPU fallback matching c3d_tap_src_pos (causal=0 => replicate temporal pad, reflect_pad=0 => zero spatial pad)
        int inC = conv.InC, outC = conv.OutC, hw = h * w, totalN = t * hw;
        int tapPlane = outC * inC;
        var y = new float[checked(totalN * outC)];
        ushort[] wf16 = conv.WF16TapOutIn;
        float[] bias = conv.B;

        Parallel.For(0, totalN, pos =>
        {
            int ti = pos / hw;
            int rem = pos - ti * hw;
            int yi = rem / w;
            int xi = rem - yi * w;
            int yBase = pos * outC;
            for (int oc = 0; oc < outC; oc++)
                y[yBase + oc] = bias[oc];

            for (int kt = -1; kt <= 1; kt++)
            {
                int it = Math.Clamp(ti + kt, 0, t - 1);
                for (int ky = -1; ky <= 1; ky++)
                {
                    int iy = yi + ky;
                    if ((uint)iy >= (uint)h) continue;
                    for (int kx = -1; kx <= 1; kx++)
                    {
                        int ix = xi + kx;
                        if ((uint)ix >= (uint)w) continue;
                        int tap = ((kt + 1) * 3 + (ky + 1)) * 3 + (kx + 1);
                        int xOff = (it * hw + iy * w + ix) * inC;
                        int wTapOff = tap * tapPlane;
                        for (int oc = 0; oc < outC; oc++)
                        {
                            int wOff = wTapOff + oc * inC;
                            float sum = 0f;
                            for (int ic = 0; ic < inC; ic++)
                                sum += xNhwc[xOff + ic] * (float)BitConverter.UInt16BitsToHalf(wf16[wOff + ic]);
                            y[yBase + oc] += sum;
                        }
                    }
                }
            }
        });
        return y;
    }

    private static float[] RunConv2dPerFrame(float[] xNhwc, int t, int h, int w, Conv2dLayer conv, GpuScratch scratch)
    {
        int inC = conv.InC, outC = conv.OutC, kH = conv.KH, kW = conv.KW;
        int padY = (kH - 1) / 2, padX = (kW - 1) / 2;
        int hw = h * w, totalN = t * hw, kCols = inC * kH * kW;
        var y = new float[checked(totalN * outC)];

        if (scratch.IsActive)
        {
            int chunkT = Math.Clamp((int)(MaxIm2ColFloats / Math.Max(1L, (long)hw * kCols)), 1, Math.Max(1, t));
            float[] col = ArrayPool<float>.Shared.Rent(checked(chunkT * hw * kCols));
            try
            {
                for (int t0 = 0; t0 < t; t0 += chunkT)
                {
                    int tc = Math.Min(chunkT, t - t0);
                    int n = tc * hw;
                    Parallel.For(0, tc, lt =>
                    {
                        int ti = t0 + lt;
                        int tBase = ti * hw;
                        for (int yi = 0; yi < h; yi++)
                        {
                            for (int xi = 0; xi < w; xi++)
                            {
                                int rowBase = ((lt * h + yi) * w + xi) * kCols;
                                int idx = 0;
                                for (int ic = 0; ic < inC; ic++)
                                {
                                    for (int ky = 0; ky < kH; ky++)
                                    {
                                        int iy = yi + ky - padY;
                                        if ((uint)iy >= (uint)h)
                                        {
                                            for (int kx = 0; kx < kW; kx++) col[rowBase + idx++] = 0f;
                                            continue;
                                        }
                                        for (int kx = 0; kx < kW; kx++)
                                        {
                                            int ix = xi + kx - padX;
                                            col[rowBase + idx++] = (uint)ix < (uint)w
                                                ? xNhwc[(tBase + iy * w + ix) * inC + ic]
                                                : 0f;
                                        }
                                    }
                                }
                            }
                        }
                    });
                    scratch.RunConv2dGemm(col, y, t0 * hw * outC, n, outC, kCols, conv);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(col);
            }
            return y;
        }

        // CPU fallback
        ushort[] wf16 = conv.WF16OutIn;
        float[] bias = conv.B;
        Parallel.For(0, totalN, pos =>
        {
            int ti = pos / hw;
            int rem = pos - ti * hw;
            int yi = rem / w;
            int xi = rem - yi * w;
            int yBase = pos * outC;
            int tBase = ti * hw;
            for (int oc = 0; oc < outC; oc++)
            {
                float sum = bias[oc];
                int wOcBase = oc * kCols;
                for (int ic = 0; ic < inC; ic++)
                {
                    int wIcBase = wOcBase + ic * kH * kW;
                    for (int ky = 0; ky < kH; ky++)
                    {
                        int iy = yi + ky - padY;
                        if ((uint)iy >= (uint)h) continue;
                        for (int kx = 0; kx < kW; kx++)
                        {
                            int ix = xi + kx - padX;
                            if ((uint)ix < (uint)w)
                                sum += xNhwc[(tBase + iy * w + ix) * inC + ic] *
                                       (float)BitConverter.UInt16BitsToHalf(wf16[wIcBase + ky * kW + kx]);
                        }
                    }
                }
                y[yBase + oc] = sum;
            }
        });
        return y;
    }

    private static float[] PixelShuffle2xNhwc(float[] src, int t, int h, int w, int outC)
    {
        int outH = h * 2, outW = w * 2;
        int inC = outC * 4;
        var dst = new float[checked(t * outH * outW * outC)];
        Parallel.For(0, t * h, ty =>
        {
            int ti = ty / h;
            int yi = ty - ti * h;
            for (int xi = 0; xi < w; xi++)
            {
                int srcBase = ((ti * h + yi) * w + xi) * inC;
                int p00 = ((ti * outH + yi * 2) * outW + xi * 2) * outC;
                int p01 = p00 + outC;
                int p10 = p00 + outW * outC;
                int p11 = p10 + outC;
                for (int c = 0; c < outC; c++)
                {
                    int s = srcBase + c * 4;
                    dst[p00 + c] = src[s];
                    dst[p01 + c] = src[s + 1];
                    dst[p10 + c] = src[s + 2];
                    dst[p11 + c] = src[s + 3];
                }
            }
        });
        return dst;
    }

    private static void GroupNormInPlace(float[] x, int numPositions, int channels, int numGroups, GroupNormLayer gn, bool applySilu)
    {
        int groupCh = channels / numGroups;
        double count = (double)numPositions * groupCh;
        float[] gw = gn.Weight, gb = gn.Bias;

        Parallel.For(0, numGroups, g =>
        {
            int c0 = g * groupCh;
            int c1 = c0 + groupCh;
            double sum = 0.0, sumSq = 0.0;
            for (int p = 0; p < numPositions; p++)
            {
                int b = p * channels;
                for (int c = c0; c < c1; c++)
                {
                    float v = x[b + c];
                    sum += v;
                    sumSq += (double)v * v;
                }
            }
            double mean = sum / count;
            double var = Math.Max(0.0, (sumSq / count) - (mean * mean));
            float invStd = 1f / MathF.Sqrt((float)var + GroupNormEps);
            float meanF = (float)mean;

            if (applySilu)
            {
                for (int p = 0; p < numPositions; p++)
                {
                    int b = p * channels;
                    for (int c = c0; c < c1; c++)
                    {
                        float v = ((x[b + c] - meanF) * invStd) * gw[c] + gb[c];
                        x[b + c] = v / (1f + MathF.Exp(-v));
                    }
                }
            }
            else
            {
                for (int p = 0; p < numPositions; p++)
                {
                    int b = p * channels;
                    for (int c = c0; c < c1; c++)
                        x[b + c] = ((x[b + c] - meanF) * invStd) * gw[c] + gb[c];
                }
            }
        });
    }

    private sealed class GpuScratch : IDisposable
    {
        private readonly MediaGpuRuntime? _gpu;
        private readonly IntPtr _stream;
        private readonly IntPtr _fnConv3d;
        private readonly IntPtr _fnF32ToF16;
        public bool IsActive => _gpu != null;
        public ulong PeakBytes { get; private set; }

        private IntPtr _dInF32, _dInF16, _dOutF32, _dW, _dB;
        private nuint _inF32Cap, _inF16Cap, _outF32Cap, _wCap, _bCap;

        public GpuScratch(MediaGpuRuntime? gpu, IntPtr stream, IntPtr fnConv3d, IntPtr fnF32ToF16)
        {
            _gpu = gpu;
            _stream = stream;
            _fnConv3d = fnConv3d;
            _fnF32ToF16 = fnF32ToF16;
        }

        private IntPtr Ensure(ref IntPtr ptr, ref nuint cap, nuint need)
        {
            if (cap < need)
            {
                if (ptr != IntPtr.Zero)
                {
                    Sync();
                    _gpu!.FreeDevice(ptr);
                }
                ptr = _gpu!.AllocateDevice(need);
                cap = need;
                ulong cur = _inF32Cap + _inF16Cap + _outF32Cap + _wCap + _bCap;
                if (cur > PeakBytes) PeakBytes = cur;
            }
            return ptr;
        }

        private void Sync()
        {
            if (_stream != IntPtr.Zero) _gpu!.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), "Sync(upscaler)");
            else _gpu!.Synchronize();
        }

        public float[] RunConv3d(float[] xNhwc, int t, int h, int w, Conv3dLayer conv)
        {
            MediaGpuRuntime gpu = _gpu!;
            int inC = conv.InC, outC = conv.OutC;
            int totalN = t * h * w;
            int inElems = checked(totalN * inC);
            int outElems = checked(totalN * outC);

            nuint inF32Bytes = (nuint)((long)inElems * sizeof(float));
            nuint inF16Bytes = (nuint)((long)inElems * sizeof(ushort));
            nuint outF32Bytes = (nuint)((long)outElems * sizeof(float));
            nuint wBytes = (nuint)((long)conv.WF16TapOutIn.Length * sizeof(ushort));
            nuint bBytes = (nuint)((long)conv.B.Length * sizeof(float));

            IntPtr dIn32 = Ensure(ref _dInF32, ref _inF32Cap, inF32Bytes);
            IntPtr dIn16 = Ensure(ref _dInF16, ref _inF16Cap, inF16Bytes);
            IntPtr dOut32 = Ensure(ref _dOutF32, ref _outF32Cap, outF32Bytes);
            IntPtr dW = Ensure(ref _dW, ref _wCap, wBytes);
            IntPtr dB = Ensure(ref _dB, ref _bCap, bBytes);

            var y = new float[outElems];
            fixed (float* px = xNhwc) fixed (ushort* pw = conv.WF16TapOutIn) fixed (float* pb = conv.B) fixed (float* py = y)
            {
                if (_stream != IntPtr.Zero)
                {
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dIn32, (IntPtr)px, inF32Bytes, _stream), "HtoD(up X)");
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dW, (IntPtr)pw, wBytes, _stream), "HtoD(up W)");
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dB, (IntPtr)pb, bBytes, _stream), "HtoD(up B)");
                }
                else
                {
                    gpu.CopyToDevice(dIn32, (IntPtr)px, inF32Bytes);
                    gpu.CopyToDevice(dW, (IntPtr)pw, wBytes);
                    gpu.CopyToDevice(dB, (IntPtr)pb, bBytes);
                }

                int nCast = inElems;
                void** cArgs = stackalloc void*[3] { &dIn32, &dIn16, &nCast };
                uint castGrid = (uint)((((long)inElems + 3) / 4 + 255) / 256);
                gpu.LaunchKernel(_fnF32ToF16, castGrid, 1, 1, 256, 1, 1, 0, _stream, (IntPtr)cArgs, "f32_to_f16_batch");

                int inCA = inC, outCA = outC, tA = t, hA = h, wA = w, flagsA = 0; // non-causal temporal replicate, spatial zero-pad
                IntPtr resNull = IntPtr.Zero;
                void** args = stackalloc void*[11];
                args[0] = &dIn16; args[1] = &dW; args[2] = &dOut32; args[3] = &dB; args[4] = &resNull;
                args[5] = &inCA; args[6] = &outCA; args[7] = &tA; args[8] = &hA; args[9] = &wA; args[10] = &flagsA;
                uint gx = (uint)((outC + 127) / 128);
                uint gy = (uint)((totalN + 127) / 128);
                gpu.LaunchKernel(_fnConv3d, gx, gy, 1, 256, 1, 1, 0, _stream, (IntPtr)args, "conv3d_k3_implicit_f16_mma");

                if (_stream != IntPtr.Zero)
                    gpu.Driver.Check(gpu.Driver.MemcpyDtoHAsync((IntPtr)py, dOut32, outF32Bytes, _stream), "DtoH(up Y)");
                Sync();
                if (_stream == IntPtr.Zero)
                    gpu.CopyToHost((IntPtr)py, dOut32, outF32Bytes);
            }
            return y;
        }

        public void RunConv2dGemm(float[] col, float[] dstY, int dstOffset, int batch, int outC, int kCols, Conv2dLayer conv)
        {
            MediaGpuRuntime gpu = _gpu!;
            nuint xBytes = (nuint)((long)batch * kCols * sizeof(float));
            nuint yBytes = (nuint)((long)batch * outC * sizeof(float));
            nuint wBytes = (nuint)((long)conv.WF16OutIn.Length * sizeof(ushort));
            nuint bBytes = (nuint)((long)conv.B.Length * sizeof(float));

            IntPtr dX = Ensure(ref _dInF32, ref _inF32Cap, xBytes);
            IntPtr dY = Ensure(ref _dOutF32, ref _outF32Cap, yBytes);
            IntPtr dW = Ensure(ref _dW, ref _wCap, wBytes);
            IntPtr dB = Ensure(ref _dB, ref _bCap, bBytes);

            fixed (float* px = col) fixed (ushort* pw = conv.WF16OutIn) fixed (float* pb = conv.B) fixed (float* py = dstY)
            {
                float* pDst = py + dstOffset;
                if (_stream != IntPtr.Zero)
                {
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dX, (IntPtr)px, xBytes, _stream), "HtoD(up2d X)");
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dW, (IntPtr)pw, wBytes, _stream), "HtoD(up2d W)");
                    gpu.Driver.Check(gpu.Driver.MemcpyHtoDAsync(dB, (IntPtr)pb, bBytes, _stream), "HtoD(up2d B)");
                    gpu.LaunchMatMulBatch(GgufType.F16, dW, dB, dX, dY, kCols, outC, batch, stream: _stream, allowMmaQ8: false, allowWmma: false);
                    gpu.Driver.Check(gpu.Driver.MemcpyDtoHAsync((IntPtr)pDst, dY, yBytes, _stream), "DtoH(up2d Y)");
                    Sync();
                }
                else
                {
                    gpu.CopyToDevice(dX, (IntPtr)px, xBytes);
                    gpu.CopyToDevice(dW, (IntPtr)pw, wBytes);
                    gpu.CopyToDevice(dB, (IntPtr)pb, bBytes);
                    gpu.LaunchMatMulBatch(GgufType.F16, dW, dB, dX, dY, kCols, outC, batch, allowMmaQ8: false, allowWmma: false);
                    Sync();
                    gpu.CopyToHost((IntPtr)pDst, dY, yBytes);
                }
            }
        }

        public void Dispose()
        {
            if (_gpu == null) return;
            if (_stream != IntPtr.Zero)
            {
                try { _gpu.Driver.StreamSynchronize(_stream); } catch { /* best-effort unwind sync */ }
            }
            if (_dInF32 != IntPtr.Zero) _gpu.FreeDevice(_dInF32);
            if (_dInF16 != IntPtr.Zero) _gpu.FreeDevice(_dInF16);
            if (_dOutF32 != IntPtr.Zero) _gpu.FreeDevice(_dOutF32);
            if (_dW != IntPtr.Zero) _gpu.FreeDevice(_dW);
            if (_dB != IntPtr.Zero) _gpu.FreeDevice(_dB);
        }
    }

    private static float ReadElement(byte* ptr, string dtype, long index)
    {
        if (string.Equals(dtype, "BF16", StringComparison.Ordinal))
            return BitConverter.UInt32BitsToSingle((uint)((ushort*)ptr)[index] << 16);
        if (string.Equals(dtype, "F16", StringComparison.Ordinal))
            return (float)BitConverter.UInt16BitsToHalf(((ushort*)ptr)[index]);
        return ((float*)ptr)[index];
    }

    private static ushort[] PackConv3dF16TapOutInFromPtr(byte* wPtr, string dtype, int outC, int inC)
    {
        var dst = new ushort[checked(27 * outC * inC)];
        long tapPlane = (long)outC * inC;
        Parallel.For(0, outC, oc =>
        {
            long srcOcBase = (long)oc * inC * 27;
            long dstOcOff = (long)oc * inC;
            for (int ic = 0; ic < inC; ic++)
            {
                long srcBase = srcOcBase + (long)ic * 27;
                long dstBase = dstOcOff + ic;
                for (int tap = 0; tap < 27; tap++)
                {
                    float v = Math.Clamp(ReadElement(wPtr, dtype, srcBase + tap), -65504f, 65504f);
                    dst[tap * tapPlane + dstBase] = BitConverter.HalfToUInt16Bits((Half)v);
                }
            }
        });
        return dst;
    }

    private static ushort[] PackConv2dF16OutInFromPtr(byte* wPtr, string dtype, int outC, int inC, int kH, int kW)
    {
        int total = checked(outC * inC * kH * kW);
        var dst = new ushort[total];
        Parallel.For(0, total, i =>
        {
            float v = Math.Clamp(ReadElement(wPtr, dtype, i), -65504f, 65504f);
            dst[i] = BitConverter.HalfToUInt16Bits((Half)v);
        });
        return dst;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_gpu != null)
        {
            if (_computeStream != IntPtr.Zero)
            {
                try { _gpu.Driver.StreamSynchronize(_computeStream); } catch { /* ignore */ }
                _gpu.Driver.StreamDestroy(_computeStream);
                _computeStream = IntPtr.Zero;
            }
            _gpu.Dispose();
            _gpu = null;
        }
    }
}
