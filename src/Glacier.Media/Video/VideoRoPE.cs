namespace Glacier.Media.Video;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

/// <summary>
/// 3D Rotary Position Embeddings (3D-RoPE) for multimodal video and spatio-temporal reasoning.
/// Decomposes head dimensions across Temporal (t), Vertical (h), and Horizontal (w) axes, with
/// precomputed inverse frequencies, cached cos/sin tables, and RIFLEx (ICML 2025) single-intrinsic-pair
/// temporal frequency extrapolation for training-free longer-horizon video generation.
/// </summary>
public sealed class VideoRoPE
{
    private readonly int _headDim;
    private readonly int _temporalDim;
    private readonly int _heightDim;
    private readonly int _widthDim;
    private readonly float _ropeTheta;

    private readonly float[] _temporalFreqs;
    private readonly float[] _heightFreqs;
    private readonly float[] _widthFreqs;

    private readonly bool _riflexEnabled;
    private readonly int _intrinsicFrequencyIndex;
    private readonly int _trainedTemporalLength;
    private readonly int _targetTemporalLength;
    private readonly float _riflexSafetyFactor;

    // Immutable per-axis cos/sin lookup snapshots for lock-free thread-safe reads
    private sealed class AxisTable(float[] cos, float[] sin, int count)
    {
        public static readonly AxisTable Empty = new(Array.Empty<float>(), Array.Empty<float>(), 0);
        public readonly float[] Cos = cos;
        public readonly float[] Sin = sin;
        public readonly int Count = count;
    }

    private readonly object _cacheLock = new();
    private volatile AxisTable _tTable = AxisTable.Empty;
    private volatile AxisTable _hTable = AxisTable.Empty;
    private volatile AxisTable _wTable = AxisTable.Empty;

    public int HeadDim => _headDim;
    public int TemporalDim => _temporalDim;
    public int HeightDim => _heightDim;
    public int WidthDim => _widthDim;
    public float RopeTheta => _ropeTheta;

    /// <summary>True when RIFLEx intrinsic temporal frequency reduction is active.</summary>
    public bool RiflexEnabled => _riflexEnabled;

    /// <summary>0-based temporal frequency pair index modified by RIFLEx (-1 if disabled).</summary>
    public int IntrinsicFrequencyIndex => _intrinsicFrequencyIndex;

    public int TrainedTemporalLength => _trainedTemporalLength;
    public int TargetTemporalLength => _targetTemporalLength;
    public float RiflexSafetyFactor => _riflexSafetyFactor;

    public ReadOnlySpan<float> TemporalFrequencies => _temporalFreqs;
    public ReadOnlySpan<float> HeightFrequencies => _heightFreqs;
    public ReadOnlySpan<float> WidthFrequencies => _widthFreqs;

    public VideoRoPE(int headDim = 64, float ropeTheta = 10000.0f)
        : this(headDim, ropeTheta, riflexEnabled: false, trainedTemporalLength: 0, targetTemporalLength: 0, intrinsicFrequencyIndex: null, safetyFactor: 0.9f)
    {
    }

    private VideoRoPE(
        int headDim,
        float ropeTheta,
        bool riflexEnabled,
        int trainedTemporalLength,
        int targetTemporalLength,
        int? intrinsicFrequencyIndex,
        float safetyFactor)
    {
        if (headDim <= 0 || headDim % 2 != 0)
            throw new ArgumentException("Head dimension must be positive and even.", nameof(headDim));
        if (!float.IsFinite(ropeTheta) || ropeTheta <= 1.0f)
            throw new ArgumentOutOfRangeException(nameof(ropeTheta), "ropeTheta must be finite and > 1.0.");

        _headDim = headDim;
        _ropeTheta = ropeTheta;

        // Partition head dimension: 25% temporal, 37.5% height, 37.5% width (rounded to even)
        _temporalDim = (headDim / 4) & ~1;
        int remaining = headDim - _temporalDim;
        _heightDim = (remaining / 2) & ~1;
        _widthDim = headDim - _temporalDim - _heightDim;

        _temporalFreqs = ComputeBaseFrequencies(_temporalDim, _ropeTheta);
        _heightFreqs = ComputeBaseFrequencies(_heightDim, _ropeTheta);
        _widthFreqs = ComputeBaseFrequencies(_widthDim, _ropeTheta);

        _trainedTemporalLength = trainedTemporalLength;
        _targetTemporalLength = targetTemporalLength;
        _riflexSafetyFactor = safetyFactor;

        if (riflexEnabled && _temporalFreqs.Length > 0)
        {
            if (trainedTemporalLength <= 0)
                throw new ArgumentOutOfRangeException(nameof(trainedTemporalLength), "trainedTemporalLength must be positive.");
            if (targetTemporalLength <= 0)
                throw new ArgumentOutOfRangeException(nameof(targetTemporalLength), "targetTemporalLength must be positive.");
            if (!float.IsFinite(safetyFactor) || safetyFactor <= 0f || safetyFactor >= 1.0f)
                throw new ArgumentOutOfRangeException(nameof(safetyFactor), "RIFLEx safetyFactor must be in (0, 1).");

            int k = intrinsicFrequencyIndex ?? SelectIntrinsicFrequencyIndex(_temporalFreqs, trainedTemporalLength);
            if (k < 0 || k >= _temporalFreqs.Length)
                throw new ArgumentOutOfRangeException(nameof(intrinsicFrequencyIndex), $"Intrinsic index {k} must be in [0, {_temporalFreqs.Length}).");

            _intrinsicFrequencyIndex = k;
            if (targetTemporalLength > trainedTemporalLength)
            {
                // RIFLEx (Zhao et al., ICML 2025): theta'_k = (2 * pi * s) / L_target
                // Guarantees total phase across extrapolated length L_target stays <= 2*pi*s < 2*pi (no temporal wraparound/repetition).
                float riflexFreq = (2.0f * MathF.PI * safetyFactor) / targetTemporalLength;
                if (riflexFreq < _temporalFreqs[k])
                {
                    _temporalFreqs[k] = riflexFreq;
                }
                _riflexEnabled = true;
            }
            else
            {
                _riflexEnabled = false;
            }
        }
        else
        {
            _riflexEnabled = false;
            _intrinsicFrequencyIndex = -1;
        }
    }

    /// <summary>
    /// Creates a <see cref="VideoRoPE"/> instance with RIFLEx (ICML 2025) single-intrinsic-pair temporal extrapolation.
    /// Adjusts ONLY the single intrinsic temporal frequency <c>k</c> to <c>2 * pi * s / targetTemporalLength</c>
    /// while leaving all other temporal pairs and all spatial (H, W) frequencies untouched.
    /// </summary>
    public static VideoRoPE CreateWithRiflex(
        int headDim = 64,
        float ropeTheta = 10000.0f,
        int trainedTemporalLength = 21,
        int targetTemporalLength = 42,
        int? intrinsicFrequencyIndex = null,
        float safetyFactor = 0.9f)
        => new(headDim, ropeTheta, riflexEnabled: true, trainedTemporalLength, targetTemporalLength, intrinsicFrequencyIndex, safetyFactor);

    /// <summary>
    /// Identifies the intrinsic temporal frequency pair index <c>k</c> whose natural period <c>2*pi / theta_k</c>
    /// is closest in log-scale to <paramref name="trainedTemporalLength"/> (RIFLEx, ICML 2025).
    /// </summary>
    public static int SelectIntrinsicFrequencyIndex(ReadOnlySpan<float> temporalFreqs, int trainedTemporalLength)
    {
        if (temporalFreqs.IsEmpty) return -1;
        if (trainedTemporalLength <= 0) throw new ArgumentOutOfRangeException(nameof(trainedTemporalLength));

        double targetLogPeriod = Math.Log(trainedTemporalLength);
        int bestIdx = 0;
        double bestDist = double.PositiveInfinity;
        for (int i = 0; i < temporalFreqs.Length; i++)
        {
            double period = (2.0 * Math.PI) / Math.Max(temporalFreqs[i], 1e-12);
            double dist = Math.Abs(Math.Log(period) - targetLogPeriod);
            if (dist < bestDist)
            {
                bestDist = dist;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    /// <summary>
    /// Precomputes cached cos/sin lookup tables for all coordinates in <c>[0, maxT) x [0, maxH) x [0, maxW)</c>
    /// so subsequent <see cref="Apply3DRoPE"/> and <see cref="Apply3DRoPEBatch"/> calls perform zero trig math and zero allocations.
    /// </summary>
    public void PrecomputeTables(int maxT, int maxH, int maxW)
    {
        if (maxT < 0 || maxH < 0 || maxW < 0)
            throw new ArgumentOutOfRangeException(nameof(maxT), "Table extents must be non-negative.");

        lock (_cacheLock)
        {
            _tTable = EnsureAxisTableLocked(_temporalFreqs, maxT, _tTable);
            _hTable = EnsureAxisTableLocked(_heightFreqs, maxH, _hTable);
            _wTable = EnsureAxisTableLocked(_widthFreqs, maxW, _wTable);
        }
    }

    /// <summary>
    /// Applies 3D-RoPE in-place to a single head vector given spatio-temporal coordinates (t, h, w).
    /// Uses cached cos/sin tables for non-negative coordinates (growing once per max extent) and falls back cleanly for negative coordinates.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public unsafe void Apply3DRoPE(Span<float> vector, int t, int h, int w)
    {
        if (vector.Length < _headDim)
            throw new ArgumentException($"Vector length ({vector.Length}) must be >= HeadDim ({_headDim}).", nameof(vector));

        EnsureCoordinateCached(t, h, w);
        AxisTable tTab = _tTable;
        AxisTable hTab = _hTable;
        AxisTable wTab = _wTable;

        fixed (float* pVec = vector)
        {
            int offset = 0;
            ApplyAxis(pVec + offset, _temporalDim, _temporalFreqs, tTab, t);
            offset += _temporalDim;

            ApplyAxis(pVec + offset, _heightDim, _heightFreqs, hTab, h);
            offset += _heightDim;

            ApplyAxis(pVec + offset, _widthDim, _widthFreqs, wTab, w);
        }
    }

    /// <summary>
    /// Applies 3D-RoPE in-place to a contiguous batch of head vectors across a spatio-temporal grid
    /// <c>[gridT * gridH * gridW, numHeads, HeadDim]</c> using precomputed cos/sin tables.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public unsafe void Apply3DRoPEBatch(Span<float> vectors, int gridT, int gridH, int gridW, int numHeads)
    {
        if (gridT <= 0 || gridH <= 0 || gridW <= 0 || numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(gridT), "Grid dimensions and numHeads must be positive.");

        int totalTokens = checked(gridT * gridH * gridW);
        int hiddenDim = checked(numHeads * _headDim);
        if (vectors.Length < checked(totalTokens * hiddenDim))
            throw new ArgumentException("vectors buffer too small for gridT * gridH * gridW * numHeads * HeadDim.", nameof(vectors));

        PrecomputeTables(gridT, gridH, gridW);
        AxisTable tTab = _tTable;
        AxisTable hTab = _hTable;
        AxisTable wTab = _wTable;

        int tHalf = _temporalFreqs.Length;
        int hHalf = _heightFreqs.Length;
        int wHalf = _widthFreqs.Length;

        fixed (float* pBase = vectors)
        fixed (float* pTCos = tTab.Cos)
        fixed (float* pTSin = tTab.Sin)
        fixed (float* pHCos = hTab.Cos)
        fixed (float* pHSin = hTab.Sin)
        fixed (float* pWCos = wTab.Cos)
        fixed (float* pWSin = wTab.Sin)
        {
            int tokenIdx = 0;
            for (int t = 0; t < gridT; t++)
            {
                float* tc = pTCos + t * tHalf;
                float* ts = pTSin + t * tHalf;
                for (int h = 0; h < gridH; h++)
                {
                    float* hc = pHCos + h * hHalf;
                    float* hs = pHSin + h * hHalf;
                    for (int w = 0; w < gridW; w++)
                    {
                        float* wc = pWCos + w * wHalf;
                        float* ws = pWSin + w * wHalf;
                        float* tokPtr = pBase + (long)tokenIdx * hiddenDim;

                        for (int head = 0; head < numHeads; head++)
                        {
                            float* headPtr = tokPtr + head * _headDim;
                            RotateSubspaceWithTable(headPtr, tHalf, tc, ts);
                            RotateSubspaceWithTable(headPtr + _temporalDim, hHalf, hc, hs);
                            RotateSubspaceWithTable(headPtr + _temporalDim + _heightDim, wHalf, wc, ws);
                        }

                        tokenIdx++;
                    }
                }
            }
        }
    }

    private void EnsureCoordinateCached(int t, int h, int w)
    {
        bool needT = t >= 0 && t >= _tTable.Count && _temporalFreqs.Length > 0;
        bool needH = h >= 0 && h >= _hTable.Count && _heightFreqs.Length > 0;
        bool needW = w >= 0 && w >= _wTable.Count && _widthFreqs.Length > 0;
        if (!needT && !needH && !needW) return;

        lock (_cacheLock)
        {
            if (t >= 0 && t >= _tTable.Count)
                _tTable = EnsureAxisTableLocked(_temporalFreqs, NextCapacity(t + 1), _tTable);
            if (h >= 0 && h >= _hTable.Count)
                _hTable = EnsureAxisTableLocked(_heightFreqs, NextCapacity(h + 1), _hTable);
            if (w >= 0 && w >= _wTable.Count)
                _wTable = EnsureAxisTableLocked(_widthFreqs, NextCapacity(w + 1), _wTable);
        }
    }

    private static int NextCapacity(int minRequired)
    {
        int cap = 32;
        while (cap < minRequired) cap <<= 1;
        return cap;
    }

    private static AxisTable EnsureAxisTableLocked(float[] freqs, int minPositions, AxisTable existing)
    {
        int halfDim = freqs.Length;
        if (halfDim == 0 || minPositions <= existing.Count) return existing;

        float[] newCos = new float[checked(minPositions * halfDim)];
        float[] newSin = new float[checked(minPositions * halfDim)];

        if (existing.Count > 0)
        {
            Array.Copy(existing.Cos, newCos, existing.Count * halfDim);
            Array.Copy(existing.Sin, newSin, existing.Count * halfDim);
        }

        for (int pos = existing.Count; pos < minPositions; pos++)
        {
            int rowOff = pos * halfDim;
            for (int i = 0; i < halfDim; i++)
            {
                float angle = pos * freqs[i];
                (float s, float c) = MathF.SinCos(angle);
                newCos[rowOff + i] = c;
                newSin[rowOff + i] = s;
            }
        }

        return new AxisTable(newCos, newSin, minPositions);
    }

    private static float[] ComputeBaseFrequencies(int dim, float theta)
    {
        int halfDim = dim / 2;
        if (halfDim <= 0) return Array.Empty<float>();

        float[] freqs = new float[halfDim];
        for (int i = 0; i < halfDim; i++)
        {
            freqs[i] = 1.0f / MathF.Pow(theta, (float)(2 * i) / dim);
        }
        return freqs;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ApplyAxis(
        float* pSubspace,
        int dim,
        float[] freqs,
        AxisTable table,
        int position)
    {
        int halfDim = dim / 2;
        if (halfDim == 0) return;

        if ((uint)position < (uint)table.Count)
        {
            fixed (float* pCos = table.Cos)
            fixed (float* pSin = table.Sin)
            {
                RotateSubspaceWithTable(pSubspace, halfDim, pCos + position * halfDim, pSin + position * halfDim);
            }
            return;
        }

        // Fallback for negative coordinates
        for (int i = 0; i < halfDim; i++)
        {
            float angle = position * freqs[i];
            (float sin, float cos) = MathF.SinCos(angle);
            float x0 = pSubspace[i];
            float x1 = pSubspace[i + halfDim];
            pSubspace[i] = x0 * cos - x1 * sin;
            pSubspace[i + halfDim] = x0 * sin + x1 * cos;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void RotateSubspaceWithTable(float* pSubspace, int halfDim, float* cosPtr, float* sinPtr)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && halfDim >= 16)
        {
            for (; i <= halfDim - 16; i += 16)
            {
                var x0 = Vector512.Load(pSubspace + i);
                var x1 = Vector512.Load(pSubspace + halfDim + i);
                var c = Vector512.Load(cosPtr + i);
                var s = Vector512.Load(sinPtr + i);
                (x0 * c - x1 * s).Store(pSubspace + i);
                Vector512.FusedMultiplyAdd(x0, s, x1 * c).Store(pSubspace + halfDim + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= halfDim - 8)
        {
            for (; i <= halfDim - 8; i += 8)
            {
                var x0 = Vector256.Load(pSubspace + i);
                var x1 = Vector256.Load(pSubspace + halfDim + i);
                var c = Vector256.Load(cosPtr + i);
                var s = Vector256.Load(sinPtr + i);
                (x0 * c - x1 * s).Store(pSubspace + i);
                Vector256.FusedMultiplyAdd(x0, s, x1 * c).Store(pSubspace + halfDim + i);
            }
        }
        for (; i < halfDim; i++)
        {
            float x0 = pSubspace[i];
            float x1 = pSubspace[i + halfDim];
            float c = cosPtr[i];
            float s = sinPtr[i];
            pSubspace[i] = x0 * c - x1 * s;
            pSubspace[i + halfDim] = x0 * s + x1 * c;
        }
    }
}
