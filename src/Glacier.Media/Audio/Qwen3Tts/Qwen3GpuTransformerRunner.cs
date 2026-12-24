namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;

/// <summary>
/// Zero-mid-layer-sync GPU-resident single-token Transformer decode runner reusing existing
/// <see cref="MediaGpuRuntime"/> CUDA / AMD ROCm/HIP kernels with CUDA/HIP Graph capture support.
/// </summary>
internal sealed unsafe class Qwen3GpuTransformerRunner : IDisposable
{
    private readonly MediaGpuRuntime _gpu;
    private readonly List<IntPtr> _allocs = new();
    private readonly List<IntPtr> _capturedGraphs = new();

    private readonly IntPtr _fnRmsNorm;
    private readonly IntPtr _fnRmsNormQ8_1;
    private readonly IntPtr _fnRmsNormHeads;
    private readonly IntPtr _fnQuantQ8_1;
    private readonly IntPtr _fnGemvQ8_0Q8;
    private readonly IntPtr _fnGemvBf16;
    private readonly IntPtr _fnRope;
    private readonly IntPtr _fnRopeDpos;
    private readonly IntPtr _fnKvStore;
    private readonly IntPtr _fnKvStoreDpos;
    private readonly IntPtr _fnAttnGqa;
    private readonly IntPtr _fnAttnGqaDpos;
    private readonly IntPtr _fnSwiglu;
    private readonly IntPtr _fnVecAdd;

    private readonly int _numLayers;
    private readonly int _dim;
    private readonly int _nQ;
    private readonly int _nKv;
    private readonly int _headDim;
    private readonly int _qDim;
    private readonly int _kvDim;
    private readonly int _ffnDim;
    private readonly int _maxSeqLen;
    private readonly int _maxLogitDim;
    private readonly float _eps;
    private readonly float _ropeTheta;
    private readonly float _attnScale;

    // Dedicated non-default stream + device pos slot for graph replay
    private readonly IntPtr _stream;
    private readonly IntPtr _dPos;
    private readonly IntPtr _hPosPinned;
    private readonly bool _useGraphs;
    private bool _graphDisabled;

    // Persistent device scratch
    private readonly IntPtr _dX;
    private readonly IntPtr _dNorm;
    private readonly IntPtr _dQ;
    private readonly IntPtr _dK;
    private readonly IntPtr _dV;
    private readonly IntPtr _dAttnOut;
    private readonly IntPtr _dGate;
    private readonly IntPtr _dUp;
    private readonly IntPtr _dQ8Q;
    private readonly IntPtr _dQ8DS;
    private readonly IntPtr _dLogits;
    private readonly IntPtr[] _dKeyCache;
    private readonly IntPtr[] _dValCache;
    private readonly IntPtr _dFinalNorm;
    private readonly LayerDeviceNorms[] _layerNorms;

    // Cached Talker graph execs (dynamic position via _dPos)
    private IntPtr _graphExecWithHead;
    private IntPtr _graphExecNoHead;
    private bool _disposed;

    public bool IsAvailable { get; }
    public bool GraphsEnabled => _useGraphs && !_graphDisabled && _stream != IntPtr.Zero && _dPos != IntPtr.Zero;
    public IntPtr DeviceXPointer => _dX;
    public IntPtr Stream => _stream;

    public readonly struct LayerDeviceNorms
    {
        public readonly IntPtr InputNorm;
        public readonly IntPtr QNorm;
        public readonly IntPtr KNorm;
        public readonly IntPtr PostAttnNorm;

        public LayerDeviceNorms(IntPtr inputNorm, IntPtr qNorm, IntPtr kNorm, IntPtr postAttnNorm)
        {
            InputNorm = inputNorm;
            QNorm = qNorm;
            KNorm = kNorm;
            PostAttnNorm = postAttnNorm;
        }
    }

    public Qwen3GpuTransformerRunner(
        MediaGpuRuntime gpu,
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
        (float[] InputNorm, float[] QNorm, float[] KNorm, float[] PostAttnNorm)[] layerNormWeights)
    {
        _gpu = gpu;
        _numLayers = numLayers;
        _dim = dim;
        _nQ = nQ;
        _nKv = nKv;
        _headDim = headDim;
        _qDim = nQ * headDim;
        _kvDim = nKv * headDim;
        _ffnDim = ffnDim;
        _maxSeqLen = maxSeqLen;
        _maxLogitDim = maxLogitDim;
        _eps = eps;
        _ropeTheta = ropeTheta;
        _attnScale = 1.0f / MathF.Sqrt(headDim);

        _fnRmsNorm = gpu.TryGetFunction("rms_norm_kernel");
        _fnRmsNormQ8_1 = gpu.TryGetFunction("rms_norm_q8_1_kernel");
        _fnRmsNormHeads = gpu.TryGetFunction("rms_norm_heads_kernel");
        _fnQuantQ8_1 = gpu.TryGetFunction("quantize_q8_1_vec");
        _fnGemvQ8_0Q8 = gpu.TryGetFunction("gemv_q8_0_q8");
        _fnGemvBf16 = gpu.TryGetFunction("gemv_bf16");
        _fnRope = gpu.TryGetFunction("rope_kernel");
        _fnRopeDpos = gpu.TryGetFunction("rope_kernel_dpos");
        _fnKvStore = gpu.TryGetFunction("kv_cache_store_kernel");
        _fnKvStoreDpos = gpu.TryGetFunction("kv_cache_store_dpos");
        _fnAttnGqa = gpu.TryGetFunction("attention_gqa_kernel");
        _fnAttnGqaDpos = gpu.TryGetFunction("attention_gqa_dpos");
        _fnSwiglu = gpu.TryGetFunction("swiglu_kernel");
        _fnVecAdd = gpu.TryGetFunction("vec_add_kernel");

        _dKeyCache = new IntPtr[numLayers];
        _dValCache = new IntPtr[numLayers];
        _layerNorms = new LayerDeviceNorms[numLayers];

        bool kernelsOk =
            _fnRmsNorm != IntPtr.Zero &&
            _fnRmsNormQ8_1 != IntPtr.Zero &&
            _fnRmsNormHeads != IntPtr.Zero &&
            _fnQuantQ8_1 != IntPtr.Zero &&
            _fnGemvQ8_0Q8 != IntPtr.Zero &&
            _fnGemvBf16 != IntPtr.Zero &&
            _fnRope != IntPtr.Zero &&
            _fnKvStore != IntPtr.Zero &&
            _fnAttnGqa != IntPtr.Zero &&
            _fnSwiglu != IntPtr.Zero &&
            _fnVecAdd != IntPtr.Zero;

        if (!kernelsOk)
        {
            IsAvailable = false;
            return;
        }

        _dX = AllocBytes((nuint)(dim * sizeof(float)));
        _dNorm = AllocBytes((nuint)(dim * sizeof(float)));
        _dQ = AllocBytes((nuint)(_qDim * sizeof(float)));
        _dK = AllocBytes((nuint)(_kvDim * sizeof(float)));
        _dV = AllocBytes((nuint)(_kvDim * sizeof(float)));
        _dAttnOut = AllocBytes((nuint)(_qDim * sizeof(float)));
        _dGate = AllocBytes((nuint)(ffnDim * sizeof(float)));
        _dUp = AllocBytes((nuint)(ffnDim * sizeof(float)));

        int maxK = Math.Max(dim, Math.Max(_qDim, ffnDim));
        _dQ8Q = AllocBytes((nuint)maxK);
        _dQ8DS = AllocBytes((nuint)(((maxK + 31) >> 5) * 8L));
        _dLogits = AllocBytes((nuint)(maxLogitDim * sizeof(float)));

        nuint kvBytes = checked((nuint)((long)maxSeqLen * _kvDim * sizeof(float)));
        for (int l = 0; l < numLayers; l++)
        {
            _dKeyCache[l] = AllocBytes(kvBytes);
            _dValCache[l] = AllocBytes(kvBytes);
            _layerNorms[l] = new LayerDeviceNorms(
                UploadFloatArray(layerNormWeights[l].InputNorm),
                UploadFloatArray(layerNormWeights[l].QNorm),
                UploadFloatArray(layerNormWeights[l].KNorm),
                UploadFloatArray(layerNormWeights[l].PostAttnNorm));
        }

        _dFinalNorm = UploadFloatArray(finalNorm);

        bool noGraph = string.Equals(Environment.GetEnvironmentVariable("GLACIER_QWEN3_TTS_NO_GRAPH"), "1", StringComparison.Ordinal);
        bool hasDpos = _fnRopeDpos != IntPtr.Zero && _fnKvStoreDpos != IntPtr.Zero && _fnAttnGqaDpos != IntPtr.Zero;
        if (!noGraph && !gpu.Driver.IsMetal)
        {
            _gpu.MakeCurrent();
            if (_gpu.Driver.StreamCreate(out IntPtr s, 0) == 0 && s != IntPtr.Zero)
            {
                _stream = s;
                if (hasDpos)
                {
                    _dPos = AllocBytes(sizeof(int));
                    nuint posTableBytes = checked((nuint)(maxSeqLen * sizeof(int)));
                    if (_gpu.Driver.MemHostAlloc(out IntPtr hp, posTableBytes, 0) == 0 && hp != IntPtr.Zero)
                    {
                        int* pTable = (int*)hp;
                        for (int i = 0; i < maxSeqLen; i++)
                            pTable[i] = i;
                        _hPosPinned = hp;
                    }
                }
                _useGraphs = true;
            }
        }

        IsAvailable = true;
    }

    private IntPtr AllocBytes(nuint bytes)
    {
        IntPtr p = _gpu.AllocateDevice(bytes);
        _allocs.Add(p);
        return p;
    }

    private IntPtr UploadFloatArray(float[] data)
    {
        nuint bytes = checked((nuint)(data.Length * sizeof(float)));
        IntPtr p = AllocBytes(bytes);
        fixed (float* pSrc = data)
            _gpu.CopyToDevice(p, (IntPtr)pSrc, bytes);
        return p;
    }

    public bool SupportsQ8Linear(in Qwen3LinearWeight w)
        => w.Type == GgufType.Q8_0 && w.GpuWeightPtr != IntPtr.Zero && (w.InFeatures & 31) == 0;

    /// <summary>
    /// Enqueues a device-to-device projection (<paramref name="dSrc"/> -> <paramref name="dDst"/>) on <paramref name="stream"/>
    /// with zero host copies. Safe inside CUDA/HIP graph capture.
    /// </summary>
    public void EnqueueProject(in Qwen3LinearWeight proj, IntPtr dSrc, IntPtr dDst, IntPtr stream)
    {
        if (SupportsQ8Linear(proj))
        {
            LaunchQuantQ8_1(dSrc, proj.InFeatures, stream);
            LaunchGemvQ8(dDst, proj.GpuWeightPtr, proj.InFeatures, proj.OutFeatures, proj.GpuBiasPtr, IntPtr.Zero, stream);
        }
        else
        {
            LaunchGemvBf16(dDst, dSrc, proj.GpuWeightPtr, proj.InFeatures, proj.OutFeatures, proj.GpuBiasPtr, IntPtr.Zero, stream);
        }
    }

    /// <summary>
    /// Projects <paramref name="hInput"/> on GPU using <paramref name="proj"/> into <paramref name="dDst"/>.
    /// </summary>
    public void ProjectToDevice(in Qwen3LinearWeight proj, float* hInput, IntPtr dSrcTemp, IntPtr dDst, IntPtr stream = default)
    {
        nuint bytes = checked((nuint)(proj.InFeatures * sizeof(float)));
        if (stream != IntPtr.Zero)
            _gpu.Driver.Check(_gpu.Driver.MemcpyHtoDAsync(dSrcTemp, (IntPtr)hInput, bytes, stream), "MemcpyHtoDAsync(proj)");
        else
            _gpu.CopyToDevice(dSrcTemp, (IntPtr)hInput, bytes);
        EnqueueProject(proj, dSrcTemp, dDst, stream);
    }

    public void LoadTokenInput(float* hInput, IntPtr stream = default)
    {
        nuint bytes = checked((nuint)(_dim * sizeof(float)));
        if (stream != IntPtr.Zero)
            _gpu.Driver.Check(_gpu.Driver.MemcpyHtoDAsync(_dX, (IntPtr)hInput, bytes, stream), "MemcpyHtoDAsync(token)");
        else
            _gpu.CopyToDevice(_dX, (IntPtr)hInput, bytes);
    }

    public void AsyncCopyToDevice(IntPtr dDst, void* hSrc, nuint bytes)
    {
        _gpu.Driver.Check(_gpu.Driver.MemcpyHtoDAsync(dDst, (IntPtr)hSrc, bytes, _stream), "MemcpyHtoDAsync");
    }

    public void AsyncCopyToHostAndSync(void* hDst, IntPtr dSrc, nuint bytes)
    {
        _gpu.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)hDst, dSrc, bytes, _stream), "MemcpyDtoHAsync");
        _gpu.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), "StreamSynchronize");
    }

    public void UploadPosAsync(int pos)
    {
        if (_hPosPinned != IntPtr.Zero && (uint)pos < (uint)_maxSeqLen)
        {
            _gpu.Driver.Check(_gpu.Driver.MemcpyHtoDAsync(_dPos, _hPosPinned + (nint)pos * sizeof(int), sizeof(int), _stream), "MemcpyHtoDAsync(pos)");
        }
        else
        {
            int local = pos;
            _gpu.Driver.Check(_gpu.Driver.MemcpyHtoD(_dPos, (IntPtr)(&local), sizeof(int)), "MemcpyHtoD(pos)");
        }
    }

    /// <summary>
    /// Captures a sequence of kernel launches on <see cref="_stream"/> into a reusable CUDA/HIP GraphExec.
    /// Returns <see cref="IntPtr.Zero"/> if graph capture is disabled or fails.
    /// </summary>
    public IntPtr CaptureGraph(Action<IntPtr> enqueueKernels, string debugName)
    {
        if (!GraphsEnabled)
            return IntPtr.Zero;

        bool capturing = false;
        IntPtr exec = IntPtr.Zero;
        try
        {
            _gpu.MakeCurrent();
            _gpu.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), $"pre-capture sync({debugName})");
            _gpu.Driver.Check(_gpu.Driver.StreamBeginCapture(_stream, 0), $"StreamBeginCapture({debugName})");
            capturing = true;
            enqueueKernels(_stream);
            _gpu.Driver.Check(_gpu.Driver.StreamEndCapture(_stream, out IntPtr graph), $"StreamEndCapture({debugName})");
            capturing = false;
            try
            {
                _gpu.Driver.Check(_gpu.Driver.GraphInstantiateWithFlags(out exec, graph, 0), $"GraphInstantiate({debugName})");
            }
            finally
            {
                _gpu.Driver.GraphDestroy(graph);
            }

            if (exec != IntPtr.Zero)
                _capturedGraphs.Add(exec);
            return exec;
        }
        catch (Exception ex)
        {
            if (capturing)
            {
                if (_gpu.Driver.StreamEndCapture(_stream, out IntPtr aborted) == 0 && aborted != IntPtr.Zero)
                    _gpu.Driver.GraphDestroy(aborted);
            }
            GlacierDiagnostics.LogWarning($"[Qwen3TTS] GPU graph capture unavailable for {debugName} ({ex.Message}); using eager stream launches.");
            _graphDisabled = true;
            return IntPtr.Zero;
        }
    }

    public void LaunchGraph(IntPtr graphExec, string debugName)
    {
        _gpu.Driver.Check(_gpu.Driver.GraphLaunch(graphExec, _stream), $"GraphLaunch({debugName})");
    }

    /// <summary>
    /// Replays (and lazily captures) a single Talker decode step using dynamic device <c>_dPos</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void RunTalkerStepGraph(
        float* hInput,
        int pos,
        bool wantHead,
        in Qwen3LinearWeight head,
        float* hOutLogits,
        float* hOutPastHidden,
        Action<IntPtr, bool> enqueueAllLayers)
    {
        if (GraphsEnabled && _dPos != IntPtr.Zero)
        {
            ref IntPtr exec = ref (wantHead ? ref _graphExecWithHead : ref _graphExecNoHead);
            if (exec == IntPtr.Zero)
                exec = CaptureGraph(s => enqueueAllLayers(s, wantHead), wantHead ? "talker_with_head" : "talker_no_head");

            if (exec != IntPtr.Zero)
            {
                _gpu.Driver.Check(_gpu.Driver.MemcpyHtoDAsync(_dX, (IntPtr)hInput, checked((nuint)(_dim * sizeof(float))), _stream), "MemcpyHtoDAsync(talker_x)");
                UploadPosAsync(pos);
                _gpu.Driver.Check(_gpu.Driver.GraphLaunch(exec, _stream), wantHead ? "GraphLaunch(talker_head)" : "GraphLaunch(talker_nohead)");
                if (wantHead)
                {
                    _gpu.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)hOutLogits, _dLogits, checked((nuint)(head.OutFeatures * sizeof(float))), _stream), "MemcpyDtoHAsync(logits)");
                    if (hOutPastHidden != null)
                        _gpu.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)hOutPastHidden, _dNorm, checked((nuint)(_dim * sizeof(float))), _stream), "MemcpyDtoHAsync(past)");
                    _gpu.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), "StreamSynchronize(talker_head)");
                }
                return;
            }
        }

        // Eager fallback (runs on default stream 0 when graphs are unavailable)
        LoadTokenInput(hInput, _stream);
        if (_stream != IntPtr.Zero && _dPos != IntPtr.Zero)
        {
            UploadPosAsync(pos);
            enqueueAllLayers(_stream, wantHead);
            if (wantHead)
            {
                _gpu.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)hOutLogits, _dLogits, checked((nuint)(head.OutFeatures * sizeof(float))), _stream), "MemcpyDtoHAsync(logits)");
                if (hOutPastHidden != null)
                    _gpu.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)hOutPastHidden, _dNorm, checked((nuint)(_dim * sizeof(float))), _stream), "MemcpyDtoHAsync(past)");
                _gpu.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), "StreamSynchronize(talker_eager)");
            }
        }
        else
        {
            // Legacy static-pos path (used when GLACIER_QWEN3_TTS_NO_GRAPH=1 or dpos kernels missing)
            enqueueAllLayers(IntPtr.Zero, wantHead);
            if (wantHead)
            {
                _gpu.CopyToHost((IntPtr)hOutLogits, _dLogits, checked((nuint)(head.OutFeatures * sizeof(float))));
                if (hOutPastHidden != null)
                    _gpu.CopyToHost((IntPtr)hOutPastHidden, _dNorm, checked((nuint)(_dim * sizeof(float))));
            }
        }
    }

    public void SynchronizeStream()
    {
        if (_stream != IntPtr.Zero)
            _gpu.Driver.Check(_gpu.Driver.StreamSynchronize(_stream), "StreamSynchronize");
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void RunLayer(
        int l,
        int pos,
        in Qwen3LinearWeight qProj,
        in Qwen3LinearWeight kProj,
        in Qwen3LinearWeight vProj,
        in Qwen3LinearWeight oProj,
        in Qwen3LinearWeight gateProj,
        in Qwen3LinearWeight upProj,
        in Qwen3LinearWeight downProj,
        IntPtr stream = default,
        bool useDevicePos = false)
    {
        LayerDeviceNorms norms = _layerNorms[l];

        // 1. Attention norm + Q/K/V
        if (SupportsQ8Linear(qProj) && SupportsQ8Linear(kProj) && SupportsQ8Linear(vProj))
        {
            LaunchRmsNormQ8_1(_dX, norms.InputNorm, _dNorm, _dim, _eps, stream);
            LaunchGemvQ8(_dQ, qProj.GpuWeightPtr, _dim, _qDim, qProj.GpuBiasPtr, IntPtr.Zero, stream);
            LaunchGemvQ8(_dK, kProj.GpuWeightPtr, _dim, _kvDim, kProj.GpuBiasPtr, IntPtr.Zero, stream);
            LaunchGemvQ8(_dV, vProj.GpuWeightPtr, _dim, _kvDim, vProj.GpuBiasPtr, IntPtr.Zero, stream);
        }
        else
        {
            LaunchRmsNorm(_dX, norms.InputNorm, _dNorm, _dim, _eps, stream);
            LaunchGemvBf16(_dQ, _dNorm, qProj.GpuWeightPtr, _dim, _qDim, qProj.GpuBiasPtr, IntPtr.Zero, stream);
            LaunchGemvBf16(_dK, _dNorm, kProj.GpuWeightPtr, _dim, _kvDim, kProj.GpuBiasPtr, IntPtr.Zero, stream);
            LaunchGemvBf16(_dV, _dNorm, vProj.GpuWeightPtr, _dim, _kvDim, vProj.GpuBiasPtr, IntPtr.Zero, stream);
        }

        // 2. Per-head QK RMSNorm BEFORE RoPE
        LaunchRmsNormHeads(_dQ, norms.QNorm, _nQ, _headDim, _eps, stream);
        LaunchRmsNormHeads(_dK, norms.KNorm, _nKv, _headDim, _eps, stream);

        // 3. RoPE (NeoX rotate_half) + KV cache store + GQA attention
        if (useDevicePos && _dPos != IntPtr.Zero)
        {
            LaunchRopeDpos(_dQ, _dK, _dPos, stream);
            LaunchKvStoreDpos(l, _dPos, stream);
            LaunchAttentionDpos(l, _dPos, stream);
        }
        else
        {
            LaunchRope(_dQ, _dK, pos, stream);
            LaunchKvStore(l, pos, stream);
            LaunchAttention(l, pos, stream);
        }

        // 4. O projection + fused residual add into _dX (dY=Zero so residual += sum is preserved!)
        if (SupportsQ8Linear(oProj))
        {
            LaunchQuantQ8_1(_dAttnOut, _qDim, stream);
            LaunchGemvQ8(IntPtr.Zero, oProj.GpuWeightPtr, _qDim, _dim, oProj.GpuBiasPtr, _dX, stream);
        }
        else
        {
            LaunchGemvBf16(IntPtr.Zero, _dAttnOut, oProj.GpuWeightPtr, _qDim, _dim, oProj.GpuBiasPtr, _dX, stream);
        }

        // 5. MLP norm + Gate + Up + SwiGLU + Down + fused residual add into _dX
        if (SupportsQ8Linear(gateProj) && SupportsQ8Linear(upProj))
        {
            LaunchRmsNormQ8_1(_dX, norms.PostAttnNorm, _dNorm, _dim, _eps, stream);
            LaunchGemvQ8(_dGate, gateProj.GpuWeightPtr, _dim, _ffnDim, gateProj.GpuBiasPtr, IntPtr.Zero, stream);
            LaunchGemvQ8(_dUp, upProj.GpuWeightPtr, _dim, _ffnDim, upProj.GpuBiasPtr, IntPtr.Zero, stream);
        }
        else
        {
            LaunchRmsNorm(_dX, norms.PostAttnNorm, _dNorm, _dim, _eps, stream);
            LaunchGemvBf16(_dGate, _dNorm, gateProj.GpuWeightPtr, _dim, _ffnDim, gateProj.GpuBiasPtr, IntPtr.Zero, stream);
            LaunchGemvBf16(_dUp, _dNorm, upProj.GpuWeightPtr, _dim, _ffnDim, upProj.GpuBiasPtr, IntPtr.Zero, stream);
        }

        LaunchSwiglu(_dGate, _dUp, _dGate, _ffnDim, stream);

        if (SupportsQ8Linear(downProj))
        {
            LaunchQuantQ8_1(_dGate, _ffnDim, stream);
            LaunchGemvQ8(IntPtr.Zero, downProj.GpuWeightPtr, _ffnDim, _dim, downProj.GpuBiasPtr, _dX, stream);
        }
        else
        {
            LaunchGemvBf16(IntPtr.Zero, _dGate, downProj.GpuWeightPtr, _ffnDim, _dim, downProj.GpuBiasPtr, _dX, stream);
        }
    }

    public void EnqueueFinalNormAndHead(in Qwen3LinearWeight head, IntPtr stream)
    {
        if (SupportsQ8Linear(head))
        {
            LaunchRmsNormQ8_1(_dX, _dFinalNorm, _dNorm, _dim, _eps, stream);
            LaunchGemvQ8(_dLogits, head.GpuWeightPtr, _dim, head.OutFeatures, head.GpuBiasPtr, IntPtr.Zero, stream);
        }
        else
        {
            LaunchRmsNorm(_dX, _dFinalNorm, _dNorm, _dim, _eps, stream);
            LaunchGemvBf16(_dLogits, _dNorm, head.GpuWeightPtr, _dim, head.OutFeatures, head.GpuBiasPtr, IntPtr.Zero, stream);
        }
    }

    public void RunFinalNormAndHead(in Qwen3LinearWeight head, float* hOutLogits, float* hOutPastHidden = null, IntPtr stream = default)
    {
        EnqueueFinalNormAndHead(head, stream);
        if (stream != IntPtr.Zero)
        {
            _gpu.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)hOutLogits, _dLogits, checked((nuint)(head.OutFeatures * sizeof(float))), stream), "MemcpyDtoHAsync(logits)");
            if (hOutPastHidden != null)
                _gpu.Driver.Check(_gpu.Driver.MemcpyDtoHAsync((IntPtr)hOutPastHidden, _dNorm, checked((nuint)(_dim * sizeof(float))), stream), "MemcpyDtoHAsync(past)");
            _gpu.Driver.Check(_gpu.Driver.StreamSynchronize(stream), "StreamSynchronize(head)");
        }
        else
        {
            _gpu.CopyToHost((IntPtr)hOutLogits, _dLogits, checked((nuint)(head.OutFeatures * sizeof(float))));
            if (hOutPastHidden != null)
                _gpu.CopyToHost((IntPtr)hOutPastHidden, _dNorm, checked((nuint)(_dim * sizeof(float))));
        }
    }

    public IntPtr DeviceLogitsPointer => _dLogits;
    public int MaxLogitDim => _maxLogitDim;

    public void LaunchQuantQ8_1(IntPtr dX, int kCols, IntPtr stream = default)
    {
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        void** args = stackalloc void*[4];
        args[0] = &dX;
        args[1] = &dQ;
        args[2] = &dDS;
        args[3] = &kCols;
        _gpu.LaunchKernel(_fnQuantQ8_1, (uint)(((kCols >> 5) + 31) / 32), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "quantize_q8_1_vec");
    }

    public void LaunchRmsNormQ8_1(IntPtr dX, IntPtr dW, IntPtr dDst, int size, float eps, IntPtr stream = default)
    {
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        void** args = stackalloc void*[7];
        args[0] = &dX;
        args[1] = &dW;
        args[2] = &dDst;
        args[3] = &dQ;
        args[4] = &dDS;
        args[5] = &size;
        args[6] = &eps;
        _gpu.LaunchKernel(_fnRmsNormQ8_1, 1, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "rms_norm_q8_1_kernel");
    }

    public void LaunchRmsNorm(IntPtr dX, IntPtr dW, IntPtr dDst, int size, float eps, IntPtr stream = default)
    {
        void** args = stackalloc void*[5];
        args[0] = &dX;
        args[1] = &dW;
        args[2] = &dDst;
        args[3] = &size;
        args[4] = &eps;
        _gpu.LaunchKernel(_fnRmsNorm, 1, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "rms_norm_kernel");
    }

    public void LaunchRmsNormHeads(IntPtr dBuf, IntPtr dW, int nHeads, int headDim, float eps, IntPtr stream = default)
    {
        uint block = (uint)Math.Min(256, Math.Max(32, ((headDim + 31) / 32) * 32));
        void** args = stackalloc void*[5];
        args[0] = &dBuf;
        args[1] = &dW;
        args[2] = &nHeads;
        args[3] = &headDim;
        args[4] = &eps;
        _gpu.LaunchKernel(_fnRmsNormHeads, (uint)nHeads, 1, 1, block, 1, 1, 0, stream, (IntPtr)args, "rms_norm_heads_kernel");
    }

    public void LaunchGemvQ8(IntPtr dY, IntPtr dW, int kCols, int mRows, IntPtr dBias, IntPtr dResidual, IntPtr stream = default)
    {
        IntPtr dQ = _dQ8Q;
        IntPtr dDS = _dQ8DS;
        void** args = stackalloc void*[8];
        args[0] = &dY;
        args[1] = &dQ;
        args[2] = &dDS;
        args[3] = &dW;
        args[4] = &kCols;
        args[5] = &mRows;
        args[6] = &dBias;
        args[7] = &dResidual;
        _gpu.LaunchKernel(_fnGemvQ8_0Q8, (uint)((mRows + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)args, "gemv_q8_0_q8");
    }

    public void LaunchGemvBf16(IntPtr dY, IntPtr dX, IntPtr dW, int kCols, int mRows, IntPtr dBias, IntPtr dResidual, IntPtr stream = default)
    {
        void** args = stackalloc void*[7];
        args[0] = &dY;
        args[1] = &dX;
        args[2] = &dW;
        args[3] = &kCols;
        args[4] = &mRows;
        args[5] = &dBias;
        args[6] = &dResidual;
        _gpu.LaunchKernel(_fnGemvBf16, (uint)((mRows + 3) / 4), 1, 1, 128, 1, 1, 0, stream, (IntPtr)args, "gemv_bf16");
    }

    private void LaunchRope(IntPtr dQ, IntPtr dK, int pos, IntPtr stream)
    {
        int nHeadsQ = _nQ, nHeadsKv = _nKv, headDim = _headDim;
        float freqBase = _ropeTheta, freqScale = 1.0f;
        int totalHalf = (nHeadsQ + nHeadsKv) * (headDim / 2);
        void** args = stackalloc void*[8];
        args[0] = &dQ; args[1] = &dK; args[2] = &nHeadsQ; args[3] = &nHeadsKv;
        args[4] = &headDim; args[5] = &pos; args[6] = &freqBase; args[7] = &freqScale;
        _gpu.LaunchKernel(_fnRope, (uint)((totalHalf + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "rope_kernel");
    }

    private void LaunchRopeDpos(IntPtr dQ, IntPtr dK, IntPtr dPos, IntPtr stream)
    {
        int nHeadsQ = _nQ, nHeadsKv = _nKv, headDim = _headDim;
        float freqBase = _ropeTheta, freqScale = 1.0f;
        int totalHalf = (nHeadsQ + nHeadsKv) * (headDim / 2);
        void** args = stackalloc void*[8];
        args[0] = &dQ; args[1] = &dK; args[2] = &nHeadsQ; args[3] = &nHeadsKv;
        args[4] = &headDim; args[5] = &dPos; args[6] = &freqBase; args[7] = &freqScale;
        _gpu.LaunchKernel(_fnRopeDpos, (uint)((totalHalf + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "rope_kernel_dpos");
    }

    private void LaunchKvStore(int layer, int pos, IntPtr stream)
    {
        IntPtr dKC = _dKeyCache[layer], dVC = _dValCache[layer], dK = _dK, dV = _dV;
        int nHeadsKv = _nKv, headDim = _headDim, maxSeq = _maxSeqLen;
        void** args = stackalloc void*[8];
        args[0] = &dKC; args[1] = &dVC; args[2] = &dK; args[3] = &dV;
        args[4] = &nHeadsKv; args[5] = &headDim; args[6] = &maxSeq; args[7] = &pos;
        _gpu.LaunchKernel(_fnKvStore, (uint)((_kvDim + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "kv_cache_store_kernel");
    }

    private void LaunchKvStoreDpos(int layer, IntPtr dPos, IntPtr stream)
    {
        IntPtr dKC = _dKeyCache[layer], dVC = _dValCache[layer], dK = _dK, dV = _dV;
        int nHeadsKv = _nKv, headDim = _headDim, maxSeq = _maxSeqLen;
        void** args = stackalloc void*[8];
        args[0] = &dKC; args[1] = &dVC; args[2] = &dK; args[3] = &dV;
        args[4] = &nHeadsKv; args[5] = &headDim; args[6] = &maxSeq; args[7] = &dPos;
        _gpu.LaunchKernel(_fnKvStoreDpos, (uint)((_kvDim + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "kv_cache_store_dpos");
    }

    private void LaunchAttention(int layer, int pos, IntPtr stream)
    {
        IntPtr dQ = _dQ, dKC = _dKeyCache[layer], dVC = _dValCache[layer], dOut = _dAttnOut, dScores = IntPtr.Zero;
        int nHeadsQ = _nQ, nHeadsKv = _nKv, headDim = _headDim, maxSeq = _maxSeqLen;
        float attnScale = _attnScale;
        uint block = (uint)Math.Min(256, Math.Max(32, ((headDim + 31) / 32) * 32));
        void** args = stackalloc void*[11];
        args[0] = &dQ; args[1] = &dKC; args[2] = &dVC; args[3] = &dOut; args[4] = &dScores;
        args[5] = &nHeadsQ; args[6] = &nHeadsKv; args[7] = &headDim; args[8] = &maxSeq;
        args[9] = &pos; args[10] = &attnScale;
        _gpu.LaunchKernel(_fnAttnGqa, (uint)nHeadsQ, 1, 1, block, 1, 1, 0, stream, (IntPtr)args, "attention_gqa_kernel");
    }

    private void LaunchAttentionDpos(int layer, IntPtr dPos, IntPtr stream)
    {
        IntPtr dQ = _dQ, dKC = _dKeyCache[layer], dVC = _dValCache[layer], dOut = _dAttnOut, dScores = IntPtr.Zero;
        int nHeadsQ = _nQ, nHeadsKv = _nKv, headDim = _headDim, maxSeq = _maxSeqLen;
        float attnScale = _attnScale;
        uint block = (uint)Math.Min(256, Math.Max(32, ((headDim + 31) / 32) * 32));
        void** args = stackalloc void*[11];
        args[0] = &dQ; args[1] = &dKC; args[2] = &dVC; args[3] = &dOut; args[4] = &dScores;
        args[5] = &nHeadsQ; args[6] = &nHeadsKv; args[7] = &headDim; args[8] = &maxSeq;
        args[9] = &dPos; args[10] = &attnScale;
        _gpu.LaunchKernel(_fnAttnGqaDpos, (uint)nHeadsQ, 1, 1, block, 1, 1, 0, stream, (IntPtr)args, "attention_gqa_dpos");
    }

    private void LaunchSwiglu(IntPtr dGate, IntPtr dUp, IntPtr dDst, int size, IntPtr stream)
    {
        void** args = stackalloc void*[4];
        args[0] = &dGate; args[1] = &dUp; args[2] = &dDst; args[3] = &size;
        _gpu.LaunchKernel(_fnSwiglu, (uint)((size + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, "swiglu_kernel");
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        try
        {
            if (_stream != IntPtr.Zero)
                _gpu.Driver.StreamSynchronize(_stream);
        }
        catch { /* ignore teardown sync errors */ }

        for (int i = 0; i < _capturedGraphs.Count; i++)
            _gpu.Driver.GraphExecDestroy(_capturedGraphs[i]);
        _capturedGraphs.Clear();
        _graphExecWithHead = IntPtr.Zero;
        _graphExecNoHead = IntPtr.Zero;

        if (_stream != IntPtr.Zero)
            _gpu.Driver.StreamDestroy(_stream);
        if (_hPosPinned != IntPtr.Zero)
            _gpu.Driver.MemFreeHost(_hPosPinned);

        for (int i = 0; i < _allocs.Count; i++)
            _gpu.FreeDevice(_allocs[i]);
        _allocs.Clear();
    }
}
