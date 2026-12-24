namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 zero-copy UMA Transformer decode runner for Qwen3-TTS.
/// Packs <c>Q8_0</c>/<c>BF16</c>/<c>F32</c> weights and KV caches into 64-byte-aligned
/// <c>MTLResourceStorageModeShared</c> slabs and encodes all layers + final norm + head
/// into a single <c>MTLCommandBuffer</c> per step via <see cref="MetalContext.BeginBatch"/>.
/// </summary>
internal sealed unsafe class Qwen3MetalTransformerRunner : IDisposable
{
    public readonly struct MetalLinear
    {
        public readonly GgufType Type;
        public readonly MetalBufferSlice Weight;
        public readonly MetalBufferSlice Bias;
        public readonly bool HasBias;
        public readonly int InFeatures;
        public readonly int OutFeatures;

        public MetalLinear(GgufType type, MetalBufferSlice weight, MetalBufferSlice bias, bool hasBias, int inFeatures, int outFeatures)
        {
            Type = type;
            Weight = weight;
            Bias = bias;
            HasBias = hasBias;
            InFeatures = inFeatures;
            OutFeatures = outFeatures;
        }
    }

    public readonly struct MetalLayer
    {
        public readonly MetalBufferSlice InputNorm;
        public readonly MetalBufferSlice QNorm;
        public readonly MetalBufferSlice KNorm;
        public readonly MetalBufferSlice PostAttnNorm;
        public readonly MetalLinear QProj;
        public readonly MetalLinear KProj;
        public readonly MetalLinear VProj;
        public readonly MetalLinear OProj;
        public readonly MetalLinear GateProj;
        public readonly MetalLinear UpProj;
        public readonly MetalLinear DownProj;

        public MetalLayer(
            MetalBufferSlice inputNorm,
            MetalBufferSlice qNorm,
            MetalBufferSlice kNorm,
            MetalBufferSlice postAttnNorm,
            MetalLinear qProj,
            MetalLinear kProj,
            MetalLinear vProj,
            MetalLinear oProj,
            MetalLinear gateProj,
            MetalLinear upProj,
            MetalLinear downProj)
        {
            InputNorm = inputNorm;
            QNorm = qNorm;
            KNorm = kNorm;
            PostAttnNorm = postAttnNorm;
            QProj = qProj;
            KProj = kProj;
            VProj = vProj;
            OProj = oProj;
            GateProj = gateProj;
            UpProj = upProj;
            DownProj = downProj;
        }
    }

    private sealed class SlabPacker : IDisposable
    {
        private const nuint DefaultSlabBytes = (nuint)(256UL * 1024UL * 1024UL); // 256 MiB slabs (< 1 GiB Metal limit)
        private readonly MetalContext _ctx;
        private readonly List<MetalBufferSlice> _slabs = new();
        private nuint _cursor;

        public SlabPacker(MetalContext ctx) => _ctx = ctx;

        public MetalBufferSlice Allocate(nuint bytes)
        {
            nuint aligned = (bytes + (nuint)63) & ~(nuint)63;
            if (_slabs.Count == 0 || _cursor + aligned > _slabs[^1].ByteLength)
            {
                nuint slabSize = Math.Max(aligned, DefaultSlabBytes);
                _slabs.Add(_ctx.AllocateSlice(slabSize));
                _cursor = 0;
            }
            MetalBufferSlice slice = _slabs[^1].SubSlice(_cursor, aligned);
            _cursor += aligned;
            return slice;
        }

        public MetalBufferSlice UploadBytes(byte* src, nuint bytes)
        {
            MetalBufferSlice s = Allocate(bytes);
            if (bytes > 0)
                Buffer.MemoryCopy(src, (void*)s.ContentsPtr, bytes, bytes);
            return s;
        }

        public MetalBufferSlice UploadFloats(float[] data)
        {
            nuint bytes = checked((nuint)(data.Length * sizeof(float)));
            fixed (float* p = data)
                return UploadBytes((byte*)p, bytes);
        }

        public void Dispose()
        {
            for (int i = 0; i < _slabs.Count; i++)
                _ctx.FreeDevice(_slabs[i].ContentsPtr);
            _slabs.Clear();
        }
    }

    private readonly MetalContext _ctx;
    private readonly MetalInferenceKernels _kernels;
    private readonly SlabPacker _slabPacker;
    private readonly List<MetalBufferSlice> _ownedBuffers = new();

    private readonly int _dim;
    private readonly int _nQ;
    private readonly int _nKv;
    private readonly int _headDim;
    private readonly int _qDim;
    private readonly int _kvDim;
    private readonly int _ffnDim;
    private readonly int _maxSeqLen;
    private readonly float _eps;
    private readonly float _ropeTheta;
    private readonly float _attnScale;

    private readonly MetalLayer[] _layers;
    private readonly MetalBufferSlice[] _kCaches;
    private readonly MetalBufferSlice[] _vCaches;
    private readonly MetalBufferSlice _finalNorm;

    private readonly MetalBufferSlice _sX;
    private readonly MetalBufferSlice _sNorm;
    private readonly MetalBufferSlice _sQ;
    private readonly MetalBufferSlice _sK;
    private readonly MetalBufferSlice _sV;
    private readonly MetalBufferSlice _sAttnOut;
    private readonly MetalBufferSlice _sGate;
    private readonly MetalBufferSlice _sUp;
    private readonly MetalBufferSlice _sLogits;
    private bool _disposed;

    public MetalContext Context => _ctx;
    public MetalInferenceKernels Kernels => _kernels;
    public MetalBufferSlice DeviceX => _sX;

    /// <summary>
    /// Attempts to initialize a shared Apple Silicon Metal 3/4 context and compiled MSL kernel suite.
    /// Returns <see langword="null"/> on Windows, Linux, or macOS hosts without Metal hardware.
    /// </summary>
    public static (MetalContext Context, MetalInferenceKernels Kernels)? TryCreateShared(MediaDevicePreference devicePreference)
    {
        if (!OperatingSystem.IsMacOS() || devicePreference == MediaDevicePreference.Cpu)
            return null;
        if (string.Equals(Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_CPU"), "1", StringComparison.Ordinal))
            return null;

        try
        {
            if (!MetalContext.IsSupported)
                return null;

            var ctx = new MetalContext(0);
            try
            {
                var kernels = new MetalInferenceKernels(ctx);
                GlacierDiagnostics.LogInformation(
                    $"[Qwen3TTS] Using Apple Metal UMA acceleration on {ctx.DeviceName} ({ctx.ArchString}, Metal4={ctx.SupportsMetal4}).");
                return (ctx, kernels);
            }
            catch
            {
                ctx.Dispose();
                throw;
            }
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Qwen3TTS] Metal initialization skipped: {ex.Message}", ex);
            return null;
        }
    }

    public Qwen3MetalTransformerRunner(
        MetalContext ctx,
        MetalInferenceKernels kernels,
        int numLayers,
        int dim,
        int nQ,
        int nKv,
        int headDim,
        int ffnDim,
        int maxSeqLen,
        int maxLogitDim,
        float eps,
        float ropeTheta,
        float[] finalNorm,
        (float[] InputNorm, float[] QNorm, float[] KNorm, float[] PostAttnNorm,
         Qwen3LinearWeight Q, Qwen3LinearWeight K, Qwen3LinearWeight V, Qwen3LinearWeight O,
         Qwen3LinearWeight Gate, Qwen3LinearWeight Up, Qwen3LinearWeight Down)[] layers)
    {
        _ctx = ctx;
        _kernels = kernels;
        _slabPacker = new SlabPacker(ctx);

        _dim = dim;
        _nQ = nQ;
        _nKv = nKv;
        _headDim = headDim;
        _qDim = nQ * headDim;
        _kvDim = nKv * headDim;
        _ffnDim = ffnDim;
        _maxSeqLen = maxSeqLen;
        _eps = eps;
        _ropeTheta = ropeTheta;
        _attnScale = 1.0f / MathF.Sqrt(headDim);

        try
        {
            _sX = AllocSlice((nuint)(dim * sizeof(float)));
            _sNorm = AllocSlice((nuint)(dim * sizeof(float)));
            _sQ = AllocSlice((nuint)(_qDim * sizeof(float)));
            _sK = AllocSlice((nuint)(_kvDim * sizeof(float)));
            _sV = AllocSlice((nuint)(_kvDim * sizeof(float)));
            _sAttnOut = AllocSlice((nuint)(_qDim * sizeof(float)));
            _sGate = AllocSlice((nuint)(ffnDim * sizeof(float)));
            _sUp = AllocSlice((nuint)(ffnDim * sizeof(float)));
            _sLogits = AllocSlice((nuint)(maxLogitDim * sizeof(float)));

            _finalNorm = _slabPacker.UploadFloats(finalNorm);
            _layers = new MetalLayer[numLayers];
            _kCaches = new MetalBufferSlice[numLayers];
            _vCaches = new MetalBufferSlice[numLayers];

            nuint kvBytes = checked((nuint)((long)maxSeqLen * _kvDim * sizeof(float)));
            for (int l = 0; l < numLayers; l++)
            {
                var src = layers[l];
                _kCaches[l] = AllocSlice(kvBytes);
                _vCaches[l] = AllocSlice(kvBytes);
                _layers[l] = new MetalLayer(
                    _slabPacker.UploadFloats(src.InputNorm),
                    _slabPacker.UploadFloats(src.QNorm),
                    _slabPacker.UploadFloats(src.KNorm),
                    _slabPacker.UploadFloats(src.PostAttnNorm),
                    UploadLinear(src.Q),
                    UploadLinear(src.K),
                    UploadLinear(src.V),
                    UploadLinear(src.O),
                    UploadLinear(src.Gate),
                    UploadLinear(src.Up),
                    UploadLinear(src.Down));
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public static bool CanUploadLinear(in Qwen3LinearWeight w)
        => MetalInferenceKernels.IsSupportedLinearType(w.Type, w.InFeatures) && w.CpuPtr != null;

    public MetalLinear UploadLinear(in Qwen3LinearWeight w)
    {
        if (!CanUploadLinear(w))
            throw new NotSupportedException($"Qwen3MetalTransformerRunner cannot upload linear weight type {w.Type} with inFeatures={w.InFeatures}.");

        long rowBytes = GgufTypes.GetRowBytes(w.Type, w.InFeatures);
        nuint wBytes = checked((nuint)(w.OutFeatures * rowBytes));
        MetalBufferSlice wSlice = _slabPacker.UploadBytes(w.CpuPtr, wBytes);
        MetalBufferSlice bSlice = _ctx.DummySlice;
        bool hasBias = w.Bias != null && w.Bias.Length > 0;
        if (hasBias)
            bSlice = _slabPacker.UploadFloats(w.Bias!);

        return new MetalLinear(w.Type, wSlice, bSlice, hasBias, w.InFeatures, w.OutFeatures);
    }

    public MetalBufferSlice AllocateScratchSlice(nuint bytes) => AllocSlice(bytes);

    private MetalBufferSlice AllocSlice(nuint bytes)
    {
        MetalBufferSlice s = _ctx.AllocateSlice(bytes);
        _ownedBuffers.Add(s);
        return s;
    }

    public void BeginBatch() => _ctx.BeginBatch();
    public void EndBatchAndWait() => _ctx.EndBatchAndWait();
    public void CancelBatch() => _ctx.CancelBatch();

    public void WriteInput(float* hInput)
    {
        nuint bytes = checked((nuint)(_dim * sizeof(float)));
        Buffer.MemoryCopy(hInput, (void*)_sX.ContentsPtr, bytes, bytes);
    }

    public void WriteSlice(MetalBufferSlice dst, float* hSrc, int floatCount)
    {
        nuint bytes = checked((nuint)(floatCount * sizeof(float)));
        Buffer.MemoryCopy(hSrc, (void*)dst.ContentsPtr, bytes, bytes);
    }

    public void EncodeProject(in MetalLinear proj, MetalBufferSlice src, MetalBufferSlice dst)
    {
        _kernels.LinearGemm(proj.Type, proj.Weight, src, proj.Bias, dst, 1u, (uint)proj.OutFeatures, (uint)proj.InFeatures, proj.HasBias, accumulate: false);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void EncodeAllLayers(int pos)
    {
        for (int l = 0; l < _layers.Length; l++)
            EncodeLayer(l, pos);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void EncodeLayer(int l, int pos)
    {
        MetalLayer ly = _layers[l];
        _kernels.RmsNorm(_sX, ly.InputNorm, _sNorm, 1u, (uint)_dim, _eps);
        _kernels.LinearGemm(ly.QProj.Type, ly.QProj.Weight, _sNorm, ly.QProj.Bias, _sQ, 1u, (uint)_qDim, (uint)_dim, ly.QProj.HasBias);
        _kernels.LinearGemm(ly.KProj.Type, ly.KProj.Weight, _sNorm, ly.KProj.Bias, _sK, 1u, (uint)_kvDim, (uint)_dim, ly.KProj.HasBias);
        _kernels.LinearGemm(ly.VProj.Type, ly.VProj.Weight, _sNorm, ly.VProj.Bias, _sV, 1u, (uint)_kvDim, (uint)_dim, ly.VProj.HasBias);

        // Fused per-head QK RMSNorm + NeoX RoPE + KV Cache store
        _kernels.GqaPrep(
            fp16Kv: false,
            _sQ, _sK, _sV,
            ly.QNorm, ly.KNorm,
            _kCaches[l], _vCaches[l],
            (uint)_nQ, (uint)_nKv, (uint)_headDim, (uint)_headDim,
            (uint)_maxSeqLen, (uint)pos, batchSize: 1u,
            hasQNorm: true, hasKNorm: true, neox: true,
            _eps, _ropeTheta);

        _kernels.GqaAttention(
            fp16Kv: false,
            _sQ, _kCaches[l], _vCaches[l], _sAttnOut,
            (uint)_nQ, (uint)_nKv, (uint)_headDim,
            (uint)_maxSeqLen, (uint)pos, batchSize: 1u,
            slidingWindow: 0u, _attnScale);

        // O projection + fused residual add into _sX
        _kernels.LinearGemm(ly.OProj.Type, ly.OProj.Weight, _sAttnOut, ly.OProj.Bias, _sX, 1u, (uint)_dim, (uint)_qDim, ly.OProj.HasBias, accumulate: true);

        // MLP: RMSNorm -> Gate -> Up -> SwiGLU -> Down + residual
        _kernels.RmsNorm(_sX, ly.PostAttnNorm, _sNorm, 1u, (uint)_dim, _eps);
        _kernels.LinearGemm(ly.GateProj.Type, ly.GateProj.Weight, _sNorm, ly.GateProj.Bias, _sGate, 1u, (uint)_ffnDim, (uint)_dim, ly.GateProj.HasBias);
        _kernels.LinearGemm(ly.UpProj.Type, ly.UpProj.Weight, _sNorm, ly.UpProj.Bias, _sUp, 1u, (uint)_ffnDim, (uint)_dim, ly.UpProj.HasBias);
        _kernels.Swiglu(_sGate, _sUp, _sGate, (uint)_ffnDim);
        _kernels.LinearGemm(ly.DownProj.Type, ly.DownProj.Weight, _sGate, ly.DownProj.Bias, _sX, 1u, (uint)_dim, (uint)_ffnDim, ly.DownProj.HasBias, accumulate: true);
    }

    public void EncodeFinalNormAndHead(in MetalLinear head)
    {
        _kernels.RmsNorm(_sX, _finalNorm, _sNorm, 1u, (uint)_dim, _eps);
        _kernels.LinearGemm(head.Type, head.Weight, _sNorm, head.Bias, _sLogits, 1u, (uint)head.OutFeatures, (uint)_dim, head.HasBias);
    }

    public void ReadLogitsAndPastHidden(int logitCount, float* hOutLogits, float* hOutPastHidden = null)
    {
        nuint logitBytes = checked((nuint)(logitCount * sizeof(float)));
        Buffer.MemoryCopy((void*)_sLogits.ContentsPtr, hOutLogits, logitBytes, logitBytes);
        if (hOutPastHidden != null)
        {
            nuint dimBytes = checked((nuint)(_dim * sizeof(float)));
            Buffer.MemoryCopy((void*)_sNorm.ContentsPtr, hOutPastHidden, dimBytes, dimBytes);
        }
    }

    /// <summary>
    /// Runs one single-token Talker forward pass encoded inside a single <c>MTLCommandBuffer</c>.
    /// </summary>
    public void RunStep(float* hInput, int pos, bool wantHead, in MetalLinear head, float* hOutLogits, float* hOutPastHidden = null)
    {
        WriteInput(hInput);
        _ctx.BeginBatch();
        try
        {
            EncodeAllLayers(pos);
            if (wantHead)
                EncodeFinalNormAndHead(head);
            _ctx.EndBatchAndWait();
        }
        catch
        {
            _ctx.CancelBatch();
            throw;
        }
        if (wantHead)
            ReadLogitsAndPastHidden(head.OutFeatures, hOutLogits, hOutPastHidden);
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        for (int i = 0; i < _ownedBuffers.Count; i++)
            _ctx.FreeDevice(_ownedBuffers[i].ContentsPtr);
        _ownedBuffers.Clear();
        _slabPacker.Dispose();
    }
}
