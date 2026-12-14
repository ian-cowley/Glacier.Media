namespace Glacier.Media.Audio.Dsp;

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

/// <summary>
/// High-performance pure-C# SIMD FFT, Real-FFT, STFT, and Inverse STFT (iSTFT) processor.
/// Supports both power-of-2 transforms (via half-size Real-FFT unpack) and arbitrary composite sizes
/// such as OpenAI Whisper's <c>N_FFT = 400</c> via Bluestein's chirp-Z algorithm over AVX-512/AVX2 FFT kernels.
/// </summary>
public sealed unsafe class StftProcessor
{
    public int NFft { get; }
    public int HopLength { get; }
    public int WinLength { get; }
    public int FftBins => NFft / 2 + 1;
    public bool CenterPad { get; }
    public bool IsPowerOfTwo { get; }

    private readonly float[] _window;

    // Power-of-2 complex FFT tables (size = NFft for complex, or NFft/2 for real-FFT, or M >= 2*N-1 for Bluestein)
    private readonly int _coreSize;
    private readonly int[] _bitReverse;
    private readonly float[] _stageCos;
    private readonly float[] _stageSin;

    // Half-size real-FFT unpack twiddles (used when IsPowerOfTwo && NFft >= 4)
    private readonly float[]? _rfftCos;
    private readonly float[]? _rfftSin;

    // Bluestein chirp tables (used when !IsPowerOfTwo)
    private readonly float[]? _chirpCos;
    private readonly float[]? _chirpSin;
    private readonly float[]? _bFftReal;
    private readonly float[]? _bFftImag;

    public StftProcessor(
        int nFft,
        int hopLength,
        int? winLength = null,
        bool centerPad = true,
        bool periodicHann = true)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(nFft, 2);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hopLength);

        int wLen = winLength ?? nFft;
        if (wLen <= 0 || wLen > nFft)
            throw new ArgumentOutOfRangeException(nameof(winLength), $"winLength ({wLen}) must be in [1, {nFft}].");

        NFft = nFft;
        HopLength = hopLength;
        WinLength = wLen;
        CenterPad = centerPad;
        IsPowerOfTwo = BitOperations.IsPow2(nFft);

        _window = BuildHannWindow(wLen, periodicHann);

        if (IsPowerOfTwo)
        {
            _coreSize = nFft >= 4 ? nFft >> 1 : nFft;
            BuildPow2Tables(_coreSize, out _bitReverse, out _stageCos, out _stageSin);

            if (nFft >= 4)
            {
                int half = nFft >> 1;
                _rfftCos = new float[half];
                _rfftSin = new float[half];
                for (int k = 0; k < half; k++)
                {
                    double angle = -2.0 * Math.PI * k / nFft;
                    _rfftCos[k] = (float)Math.Cos(angle);
                    _rfftSin[k] = (float)Math.Sin(angle);
                }
            }
        }
        else
        {
            // Bluestein chirp-Z over power-of-2 M >= 2*N - 1
            int m = (int)BitOperations.RoundUpToPowerOf2((uint)(2 * nFft - 1));
            _coreSize = m;
            BuildPow2Tables(m, out _bitReverse, out _stageCos, out _stageSin);

            _chirpCos = new float[nFft];
            _chirpSin = new float[nFft];
            _bFftReal = new float[m];
            _bFftImag = new float[m];

            for (int n = 0; n < nFft; n++)
            {
                // Reduce n^2 mod (2*N) in integer arithmetic for exact precision
                long n2Mod = ((long)n * n) % (2L * nFft);
                double angle = -Math.PI * n2Mod / nFft;
                float c = (float)Math.Cos(angle);
                float s = (float)Math.Sin(angle);
                _chirpCos[n] = c;
                _chirpSin[n] = s;

                // b[n] = conj(W_n) = (c, -s)
                _bFftReal[n] = c;
                _bFftImag[n] = -s;
                if (n > 0)
                {
                    _bFftReal[m - n] = c;
                    _bFftImag[m - n] = -s;
                }
            }

            fixed (float* pBr = _bFftReal, pBi = _bFftImag)
            fixed (int* pBitRev = _bitReverse)
            fixed (float* pSc = _stageCos, pSs = _stageSin)
            {
                ComputeComplexFftPow2(pBr, pBi, pBitRev, pSc, pSs, m);
            }
        }
    }

    public ReadOnlySpan<float> Window => _window;

    /// <summary>
    /// Computes the number of STFT frames for an audio buffer of length <paramref name="audioLength"/>.
    /// </summary>
    public int GetFrameCount(int audioLength)
    {
        if (audioLength <= 0) return 0;
        if (CenterPad)
        {
            int paddedLen = audioLength + NFft; // NFft/2 reflect-pad on each side
            return (paddedLen - NFft) / HopLength + 1;
        }
        return audioLength < WinLength ? 0 : (audioLength - WinLength) / HopLength + 1;
    }

    /// <summary>
    /// Computes single-frame Real-to-Complex FFT (0..NFft/2 inclusive) using zero heap allocations.
    /// Input <paramref name="realInput"/> has length <see cref="NFft"/>; outputs have length <see cref="FftBins"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ComputeRealFft(ReadOnlySpan<float> realInput, Span<float> outReal, Span<float> outImag)
    {
        if (realInput.Length < NFft)
            throw new ArgumentException($"Input length ({realInput.Length}) must be >= NFft ({NFft}).", nameof(realInput));
        if (outReal.Length < FftBins || outImag.Length < FftBins)
            throw new ArgumentException($"Output spans must be >= FftBins ({FftBins}).");

        fixed (float* pIn = realInput, pOutR = outReal, pOutI = outImag)
        {
            ComputeRealFftPtr(pIn, pOutR, pOutI);
        }
    }

    /// <summary>
    /// Computes single-frame Complex-to-Real Inverse FFT from one-sided spectrum [0..NFft/2] back to length <see cref="NFft"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ComputeInverseRealFft(ReadOnlySpan<float> specReal, ReadOnlySpan<float> specImag, Span<float> outReal)
    {
        if (specReal.Length < FftBins || specImag.Length < FftBins)
            throw new ArgumentException($"Spectrum spans must be >= FftBins ({FftBins}).");
        if (outReal.Length < NFft)
            throw new ArgumentException($"Output span length ({outReal.Length}) must be >= NFft ({NFft}).", nameof(outReal));

        using var workR = AudioScratchPool.Rent(NFft);
        using var workI = AudioScratchPool.Rent(NFft);
        Span<float> r = workR.Span;
        Span<float> im = workI.Span;

        // Reconstruct Hermitian conjugate-symmetric full spectrum and take conjugate for IFFT via forward FFT:
        // IFFT(X) = (1/N) * conj(FFT(conj(X)))
        r[0] = specReal[0];
        im[0] = -specImag[0];
        int half = NFft / 2;
        for (int k = 1; k < half; k++)
        {
            r[k] = specReal[k];
            im[k] = -specImag[k];
            r[NFft - k] = specReal[k];
            im[NFft - k] = specImag[k];
        }
        if ((NFft & 1) == 0)
        {
            r[half] = specReal[half];
            im[half] = -specImag[half];
        }
        else
        {
            r[half] = specReal[half];
            im[half] = -specImag[half];
            r[NFft - half] = specReal[half];
            im[NFft - half] = specImag[half];
        }

        ComputeComplexFft(r, im);

        float invN = 1.0f / NFft;
        fixed (float* pR = r, pOut = outReal)
        {
            int i = 0;
            if (Vector512.IsHardwareAccelerated && NFft >= 16)
            {
                var vInv = Vector512.Create(invN);
                for (; i <= NFft - 16; i += 16)
                    (Vector512.Load(pR + i) * vInv).Store(pOut + i);
            }
            if (Vector256.IsHardwareAccelerated && i <= NFft - 8)
            {
                var vInv = Vector256.Create(invN);
                for (; i <= NFft - 8; i += 8)
                    (Vector256.Load(pR + i) * vInv).Store(pOut + i);
            }
            for (; i < NFft; i++) pOut[i] = pR[i] * invN;
        }
    }

    /// <summary>
    /// Computes forward STFT into frame-major buffers <c>[numFrames, FftBins]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int Forward(ReadOnlySpan<float> audio, Span<float> outReal, Span<float> outImag)
    {
        int nFrames = GetFrameCount(audio.Length);
        if (nFrames <= 0) return 0;

        int required = checked(nFrames * FftBins);
        if (outReal.Length < required || outImag.Length < required)
            throw new ArgumentException($"STFT output buffers require at least {required} floats.");

        int padLeft = CenterPad ? NFft / 2 : 0;
        int winOffset = (NFft - WinLength) / 2;

        using var frameBuf = AudioScratchPool.Rent(NFft, clear: true);
        Span<float> frame = frameBuf.Span;

        for (int f = 0; f < nFrames; f++)
        {
            frame.Clear();
            int srcStart = f * HopLength - padLeft;
            FillWindowedFrame(audio, srcStart, frame, winOffset, _window, CenterPad);
            ComputeRealFft(frame, outReal.Slice(f * FftBins, FftBins), outImag.Slice(f * FftBins, FftBins));
        }

        return nFrames;
    }

    /// <summary>
    /// Computes Inverse STFT with Hann overlap-add COLA window normalization from frame-major buffers <c>[numFrames, FftBins]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] Inverse(ReadOnlySpan<float> specReal, ReadOnlySpan<float> specImag, int numFrames, int? expectedLength = null)
    {
        if (numFrames <= 0) return Array.Empty<float>();
        int required = checked(numFrames * FftBins);
        if (specReal.Length < required || specImag.Length < required)
            throw new ArgumentException($"STFT input buffers require at least {required} floats.");

        int fullLen = (numFrames - 1) * HopLength + NFft;
        using var accBuf = AudioScratchPool.Rent(fullLen, clear: true);
        using var normBuf = AudioScratchPool.Rent(fullLen, clear: true);
        using var timeBuf = AudioScratchPool.Rent(NFft);

        Span<float> acc = accBuf.Span;
        Span<float> norm = normBuf.Span;
        Span<float> time = timeBuf.Span;
        int winOffset = (NFft - WinLength) / 2;

        for (int f = 0; f < numFrames; f++)
        {
            ComputeInverseRealFft(
                specReal.Slice(f * FftBins, FftBins),
                specImag.Slice(f * FftBins, FftBins),
                time);

            int dstBase = f * HopLength + winOffset;
            for (int n = 0; n < WinLength; n++)
            {
                float w = _window[n];
                acc[dstBase + n] += time[winOffset + n] * w;
                norm[dstBase + n] += w * w;
            }
        }

        int padLeft = CenterPad ? NFft / 2 : 0;
        int outLen = expectedLength ?? Math.Max(0, fullLen - 2 * padLeft);
        float[] output = new float[outLen];

        for (int i = 0; i < outLen; i++)
        {
            int idx = padLeft + i;
            if ((uint)idx < (uint)fullLen)
            {
                float denom = norm[idx];
                output[i] = denom > 1e-8f ? acc[idx] / denom : 0.0f;
            }
        }

        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void ComputeRealFftPtr(float* pIn, float* pOutReal, float* pOutImag)
    {
        if (IsPowerOfTwo && NFft >= 4)
        {
            int half = NFft >> 1;
            float* bufR = stackalloc float[half <= 2048 ? half : 0];
            float* bufI = stackalloc float[half <= 2048 ? half : 0];
            PooledFloatBuffer rentedR = default, rentedI = default;
            if (half > 2048)
            {
                rentedR = AudioScratchPool.Rent(half);
                rentedI = AudioScratchPool.Rent(half);
            }

            try
            {
                fixed (float* pRentR = rentedR.RawArray, pRentI = rentedI.RawArray)
                fixed (int* pBitRev = _bitReverse)
                fixed (float* pStageCos = _stageCos, pStageSin = _stageSin)
                fixed (float* pRfftCos = _rfftCos, pRfftSin = _rfftSin)
                {
                    float* zR = half <= 2048 ? bufR : pRentR;
                    float* zI = half <= 2048 ? bufI : pRentI;

                    // Pack real[2k] + i * real[2k+1] into N/2 complex vector
                    for (int k = 0; k < half; k++)
                    {
                        zR[k] = pIn[2 * k];
                        zI[k] = pIn[2 * k + 1];
                    }

                    ComputeComplexFftPow2(zR, zI, pBitRev, pStageCos, pStageSin, half);

                    // Unpack DC & Nyquist
                    float z0R = zR[0], z0I = zI[0];
                    pOutReal[0] = z0R + z0I;
                    pOutImag[0] = 0.0f;
                    pOutReal[half] = z0R - z0I;
                    pOutImag[half] = 0.0f;

                    // Unpack k = 1 .. half - 1
                    for (int k = 1; k < half; k++)
                    {
                        int nk = half - k;
                        float ar = zR[k], ai = zI[k];
                        float br = zR[nk], bi = zI[nk];

                        float evenR = 0.5f * (ar + br);
                        float evenI = 0.5f * (ai - bi);
                        float oddR = 0.5f * (ai + bi);
                        float oddI = -0.5f * (ar - br);

                        float c = pRfftCos[k];
                        float s = pRfftSin[k];
                        float twR = oddR * c - oddI * s;
                        float twI = oddR * s + oddI * c;

                        pOutReal[k] = evenR + twR;
                        pOutImag[k] = evenI + twI;
                    }
                }
            }
            finally
            {
                rentedR.Dispose();
                rentedI.Dispose();
            }
            return;
        }

        if (NFft == 2)
        {
            pOutReal[0] = pIn[0] + pIn[1];
            pOutImag[0] = 0.0f;
            pOutReal[1] = pIn[0] - pIn[1];
            pOutImag[1] = 0.0f;
            return;
        }

        // Bluestein Chirp-Z FFT for arbitrary non-power-of-2 NFft (e.g., Whisper N_FFT = 400)
        ComputeBluesteinRealFftPtr(pIn, pOutReal, pOutImag);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ComputeBluesteinRealFftPtr(float* pIn, float* pOutReal, float* pOutImag)
    {
        int n = NFft;
        int m = _coreSize;
        int bins = FftBins;

        float* aRStack = stackalloc float[m <= 2048 ? m : 0];
        float* aIStack = stackalloc float[m <= 2048 ? m : 0];
        PooledFloatBuffer rentedR = default, rentedI = default;
        if (m > 2048)
        {
            rentedR = AudioScratchPool.Rent(m);
            rentedI = AudioScratchPool.Rent(m);
        }

        try
        {
            fixed (float* pRentR = rentedR.RawArray, pRentI = rentedI.RawArray)
            fixed (float* pChirpCos = _chirpCos, pChirpSin = _chirpSin)
            fixed (float* pBR = _bFftReal, pBI = _bFftImag)
            fixed (int* pBitRev = _bitReverse)
            fixed (float* pStageCos = _stageCos, pStageSin = _stageSin)
            {
                float* aR = m <= 2048 ? aRStack : pRentR;
                float* aI = m <= 2048 ? aIStack : pRentI;

                // Multiply real input by chirp W_k and zero-pad [n..m)
                int i = 0;
                if (Vector512.IsHardwareAccelerated && n >= 16)
                {
                    for (; i <= n - 16; i += 16)
                    {
                        var vx = Vector512.Load(pIn + i);
                        (vx * Vector512.Load(pChirpCos + i)).Store(aR + i);
                        (vx * Vector512.Load(pChirpSin + i)).Store(aI + i);
                    }
                }
                if (Vector256.IsHardwareAccelerated && i <= n - 8)
                {
                    for (; i <= n - 8; i += 8)
                    {
                        var vx = Vector256.Load(pIn + i);
                        (vx * Vector256.Load(pChirpCos + i)).Store(aR + i);
                        (vx * Vector256.Load(pChirpSin + i)).Store(aI + i);
                    }
                }
                for (; i < n; i++)
                {
                    float x = pIn[i];
                    aR[i] = x * pChirpCos[i];
                    aI[i] = x * pChirpSin[i];
                }
                new Span<float>(aR + n, m - n).Clear();
                new Span<float>(aI + n, m - n).Clear();

                // Forward FFT(a)
                ComputeComplexFftPow2(aR, aI, pBitRev, pStageCos, pStageSin, m);

                // Pointwise multiply by FFT(b), then conjugate for IFFT via forward FFT:
                // conj(A * B) = (ar*br - ai*bi) - i*(ar*bi + ai*br)
                int j = 0;
                if (Vector512.IsHardwareAccelerated && m >= 16)
                {
                    for (; j <= m - 16; j += 16)
                    {
                        var ar = Vector512.Load(aR + j);
                        var ai = Vector512.Load(aI + j);
                        var br = Vector512.Load(pBR + j);
                        var bi = Vector512.Load(pBI + j);
                        (ar * br - ai * bi).Store(aR + j);
                        (-(ar * bi + ai * br)).Store(aI + j);
                    }
                }
                if (Vector256.IsHardwareAccelerated && j <= m - 8)
                {
                    for (; j <= m - 8; j += 8)
                    {
                        var ar = Vector256.Load(aR + j);
                        var ai = Vector256.Load(aI + j);
                        var br = Vector256.Load(pBR + j);
                        var bi = Vector256.Load(pBI + j);
                        (ar * br - ai * bi).Store(aR + j);
                        (-(ar * bi + ai * br)).Store(aI + j);
                    }
                }
                for (; j < m; j++)
                {
                    float ar = aR[j], ai = aI[j], br = pBR[j], bi = pBI[j];
                    aR[j] = ar * br - ai * bi;
                    aI[j] = -(ar * bi + ai * br);
                }

                // IFFT via forward FFT + conjugate/scale
                ComputeComplexFftPow2(aR, aI, pBitRev, pStageCos, pStageSin, m);

                float invM = 1.0f / m;
                for (int k = 0; k < bins; k++)
                {
                    float cr = aR[k] * invM;
                    float ci = -aI[k] * invM;
                    float wc = pChirpCos[k];
                    float ws = pChirpSin[k];
                    pOutReal[k] = cr * wc - ci * ws;
                    pOutImag[k] = cr * ws + ci * wc;
                }
            }
        }
        finally
        {
            rentedR.Dispose();
            rentedI.Dispose();
        }
    }

    /// <summary>
    /// Computes general complex-to-complex forward DFT of length <see cref="NFft"/> in place.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ComputeComplexFft(Span<float> real, Span<float> imag)
    {
        if (real.Length < NFft || imag.Length < NFft)
            throw new ArgumentException($"Complex FFT buffers must have length >= {NFft}.");

        if (IsPowerOfTwo)
        {
            BuildPow2Tables(NFft, out int[] bitRev, out float[] stageCos, out float[] stageSin);
            fixed (float* pR = real, pI = imag, pSc = stageCos, pSs = stageSin)
            fixed (int* pBr = bitRev)
            {
                ComputeComplexFftPow2(pR, pI, pBr, pSc, pSs, NFft);
            }
            return;
        }

        // Bluestein complex-to-complex DFT
        int n = NFft;
        int m = _coreSize;
        using var aRBuf = AudioScratchPool.Rent(m, clear: true);
        using var aIBuf = AudioScratchPool.Rent(m, clear: true);

        fixed (float* pR = real, pI = imag, pAR = aRBuf.RawArray, pAI = aIBuf.RawArray)
        fixed (float* pCc = _chirpCos, pCs = _chirpSin, pBR = _bFftReal, pBI = _bFftImag)
        fixed (int* pBitRev = _bitReverse)
        fixed (float* pSc = _stageCos, pSs = _stageSin)
        {
            for (int k = 0; k < n; k++)
            {
                float xr = pR[k], xi = pI[k], wc = pCc[k], ws = pCs[k];
                pAR[k] = xr * wc - xi * ws;
                pAI[k] = xr * ws + xi * wc;
            }

            ComputeComplexFftPow2(pAR, pAI, pBitRev, pSc, pSs, m);

            for (int j = 0; j < m; j++)
            {
                float ar = pAR[j], ai = pAI[j], br = pBR[j], bi = pBI[j];
                pAR[j] = ar * br - ai * bi;
                pAI[j] = -(ar * bi + ai * br);
            }

            ComputeComplexFftPow2(pAR, pAI, pBitRev, pSc, pSs, m);

            float invM = 1.0f / m;
            for (int k = 0; k < n; k++)
            {
                float cr = pAR[k] * invM;
                float ci = -pAI[k] * invM;
                float wc = pCc[k], ws = pCs[k];
                pR[k] = cr * wc - ci * ws;
                pI[k] = cr * ws + ci * wc;
            }
        }
    }

    internal static void FillWindowedFrame(
        ReadOnlySpan<float> audio,
        int srcStart,
        Span<float> dstFrame,
        int winOffset,
        ReadOnlySpan<float> window,
        bool reflectPad)
    {
        int audioLen = audio.Length;
        int winLen = window.Length;

        // Fast interior contiguous SIMD path
        if (srcStart >= 0 && srcStart + winLen <= audioLen)
        {
            fixed (float* pAudio = audio, pWin = window, pDst = dstFrame)
            {
                float* s = pAudio + srcStart;
                float* d = pDst + winOffset;
                int i = 0;
                if (Vector512.IsHardwareAccelerated && winLen >= 16)
                {
                    for (; i <= winLen - 16; i += 16)
                        (Vector512.Load(s + i) * Vector512.Load(pWin + i)).Store(d + i);
                }
                if (Vector256.IsHardwareAccelerated && i <= winLen - 8)
                {
                    for (; i <= winLen - 8; i += 8)
                        (Vector256.Load(s + i) * Vector256.Load(pWin + i)).Store(d + i);
                }
                for (; i < winLen; i++) d[i] = s[i] * pWin[i];
            }
            return;
        }

        // Edge reflect-padding (matches PyTorch torch.nn.functional.pad(..., mode='reflect')) or zero-pad
        for (int i = 0; i < winLen; i++)
        {
            int idx = srcStart + i;
            float sample = 0.0f;
            if ((uint)idx < (uint)audioLen)
            {
                sample = audio[idx];
            }
            else if (reflectPad && audioLen > 1)
            {
                int refl = idx;
                int maxIdx = audioLen - 1;
                while (refl < 0 || refl > maxIdx)
                {
                    if (refl < 0) refl = -refl;
                    if (refl > maxIdx) refl = 2 * maxIdx - refl;
                }
                sample = audio[refl];
            }
            else if (reflectPad && audioLen == 1)
            {
                sample = audio[0];
            }
            dstFrame[winOffset + i] = sample * window[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ComputeComplexFftPow2(float* real, float* imag, int* bitRev, float* stageCos, float* stageSin, int n)
    {
        for (int i = 0; i < n; i++)
        {
            int j = bitRev[i];
            if (i < j)
            {
                float tr = real[i]; real[i] = real[j]; real[j] = tr;
                float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
            }
        }

        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            float* twCos = stageCos + half;
            float* twSin = stageSin + half;

            if (Vector512.IsHardwareAccelerated && half >= 16)
            {
                for (int i = 0; i < n; i += len)
                {
                    for (int k = 0; k < half; k += 16)
                    {
                        int uIdx = i + k;
                        int vIdx = uIdx + half;
                        var vc = Vector512.Load(twCos + k);
                        var vs = Vector512.Load(twSin + k);
                        var vr = Vector512.Load(real + vIdx);
                        var vi = Vector512.Load(imag + vIdx);

                        var tr = vr * vc - vi * vs;
                        var ti = vr * vs + vi * vc;

                        var ur = Vector512.Load(real + uIdx);
                        var ui = Vector512.Load(imag + uIdx);

                        (ur + tr).Store(real + uIdx);
                        (ui + ti).Store(imag + uIdx);
                        (ur - tr).Store(real + vIdx);
                        (ui - ti).Store(imag + vIdx);
                    }
                }
            }
            else if (Vector256.IsHardwareAccelerated && half >= 8)
            {
                for (int i = 0; i < n; i += len)
                {
                    for (int k = 0; k < half; k += 8)
                    {
                        int uIdx = i + k;
                        int vIdx = uIdx + half;
                        var vc = Vector256.Load(twCos + k);
                        var vs = Vector256.Load(twSin + k);
                        var vr = Vector256.Load(real + vIdx);
                        var vi = Vector256.Load(imag + vIdx);

                        var tr = vr * vc - vi * vs;
                        var ti = vr * vs + vi * vc;

                        var ur = Vector256.Load(real + uIdx);
                        var ui = Vector256.Load(imag + uIdx);

                        (ur + tr).Store(real + uIdx);
                        (ui + ti).Store(imag + uIdx);
                        (ur - tr).Store(real + vIdx);
                        (ui - ti).Store(imag + vIdx);
                    }
                }
            }
            else
            {
                for (int i = 0; i < n; i += len)
                {
                    for (int k = 0; k < half; k++)
                    {
                        float c = twCos[k];
                        float s = twSin[k];
                        int uIdx = i + k;
                        int vIdx = uIdx + half;
                        float vr = real[vIdx], vi = imag[vIdx];
                        float tr = vr * c - vi * s;
                        float ti = vr * s + vi * c;
                        float ur = real[uIdx], ui = imag[uIdx];
                        real[uIdx] = ur + tr;
                        imag[uIdx] = ui + ti;
                        real[vIdx] = ur - tr;
                        imag[vIdx] = ui - ti;
                    }
                }
            }
        }
    }

    private static void BuildPow2Tables(int n, out int[] bitReverse, out float[] stageCos, out float[] stageSin)
    {
        int bits = BitOperations.Log2((uint)n);
        bitReverse = new int[n];
        for (int i = 0; i < n; i++)
        {
            int rev = 0;
            int val = i;
            for (int b = 0; b < bits; b++)
            {
                rev = (rev << 1) | (val & 1);
                val >>= 1;
            }
            bitReverse[i] = rev;
        }

        stageCos = new float[n];
        stageSin = new float[n];
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            for (int k = 0; k < half; k++)
            {
                double angle = -2.0 * Math.PI * k / len;
                stageCos[half + k] = (float)Math.Cos(angle);
                stageSin[half + k] = (float)Math.Sin(angle);
            }
        }
    }

    internal static float[] BuildHannWindow(int length, bool periodic = true)
    {
        var win = new float[length];
        if (length == 1)
        {
            win[0] = 1.0f;
            return win;
        }
        double denom = periodic ? length : (length - 1);
        double factor = 2.0 * Math.PI / denom;
        for (int i = 0; i < length; i++)
        {
            win[i] = (float)(0.5 * (1.0 - Math.Cos(factor * i)));
        }
        return win;
    }
}
