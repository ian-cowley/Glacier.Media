namespace Glacier.Media.Audio;

using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Streaming;

/// <summary>
/// Pure C# low-latency audio playback controller using Win32 <c>winmm.dll</c> with safe pinned async memory management,
/// instant <see cref="Stop"/> barge-in support, and double-buffered <see cref="WaveOutAudioSink"/> streaming playback.
/// Safely no-ops on non-Windows platforms.
/// </summary>
public static partial class AudioPlayer
{
    private const uint SND_SYNC = 0x0000;
    private const uint SND_ASYNC = 0x0001;
    private const uint SND_NODEFAULT = 0x0002;
    private const uint SND_MEMORY = 0x0004;
    private const uint SND_FILENAME = 0x00020000;

    private static readonly object s_asyncLock = new();
    private static GCHandle s_pinnedAsyncBuffer;
    private static byte[]? s_activeAsyncBytes;

    [LibraryImport("winmm.dll", EntryPoint = "PlaySoundW", StringMarshalling = StringMarshalling.Utf16)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool PlaySound(string? pszSound, IntPtr hmod, uint fdwSound);

    [LibraryImport("winmm.dll", EntryPoint = "PlaySoundW")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool PlaySoundMemory(byte* pData, IntPtr hmod, uint fdwSound);

    /// <summary>
    /// Returns <see langword="true"/> when an async in-memory buffer is currently pinned for playback.
    /// </summary>
    internal static bool HasPinnedAsyncBuffer
    {
        get
        {
            lock (s_asyncLock)
            {
                return s_pinnedAsyncBuffer.IsAllocated && s_activeAsyncBytes != null;
            }
        }
    }

    /// <summary>
    /// Immediately stops any active playback and releases any pinned async audio buffer safely.
    /// </summary>
    public static void Stop()
    {
        lock (s_asyncLock)
        {
            if (OperatingSystem.IsWindows())
            {
                PlaySound(null, IntPtr.Zero, 0);
            }
            ReleasePinnedAsyncBufferNoLock();
        }
    }

    /// <summary>
    /// Plays a WAV file through the default system audio output.
    /// </summary>
    public static bool PlayFile(string wavFilePath, bool wait = true)
    {
        if (OperatingSystem.IsWindows() && File.Exists(wavFilePath))
        {
            lock (s_asyncLock)
            {
                // Stop any prior SND_MEMORY async sound before releasing its pinned buffer
                PlaySound(null, IntPtr.Zero, 0);
                ReleasePinnedAsyncBufferNoLock();
            }

            uint flags = SND_FILENAME | SND_NODEFAULT | (wait ? SND_SYNC : SND_ASYNC);
            return PlaySound(wavFilePath, IntPtr.Zero, flags);
        }
        return false;
    }

    /// <summary>
    /// Plays in-memory floating point audio samples directly through the speakers.
    /// Safely pins memory across <c>SND_ASYNC</c> playback until <see cref="Stop"/> or the next playback call.
    /// </summary>
    public static unsafe bool Play(ReadOnlySpan<float> samples, int sampleRate = 24000, bool wait = true)
    {
        if (!OperatingSystem.IsWindows() || samples.IsEmpty || sampleRate <= 0)
            return false;

        byte[] wavBytes = WavWriter.ToPcm16Bytes(samples, sampleRate, 1);

        if (wait)
        {
            lock (s_asyncLock)
            {
                PlaySound(null, IntPtr.Zero, 0);
                ReleasePinnedAsyncBufferNoLock();
            }

            fixed (byte* p = wavBytes)
            {
                uint flags = SND_MEMORY | SND_NODEFAULT | SND_SYNC;
                return PlaySoundMemory(p, IntPtr.Zero, flags);
            }
        }

        // Async playback: pin the buffer on the GC heap and keep it pinned until Stop() or next Play()
        lock (s_asyncLock)
        {
            PlaySound(null, IntPtr.Zero, 0);
            ReleasePinnedAsyncBufferNoLock();

            GCHandle handle = GCHandle.Alloc(wavBytes, GCHandleType.Pinned);
            try
            {
                byte* ptr = (byte*)handle.AddrOfPinnedObject();
                uint flags = SND_MEMORY | SND_NODEFAULT | SND_ASYNC;
                bool ok = PlaySoundMemory(ptr, IntPtr.Zero, flags);
                if (ok)
                {
                    s_pinnedAsyncBuffer = handle;
                    s_activeAsyncBytes = wavBytes;
                    return true;
                }

                handle.Free();
                return false;
            }
            catch
            {
                if (handle.IsAllocated) handle.Free();
                throw;
            }
        }
    }

    /// <summary>
    /// Creates a streaming <see cref="IAudioOutputSink"/> using Win32 <c>waveOut</c> on Windows
    /// or a safe no-op sink on non-Windows platforms.
    /// </summary>
    public static IAudioOutputSink CreateOutputSink(int sampleRate = 24000)
        => new WaveOutAudioSink(sampleRate);

    private static void ReleasePinnedAsyncBufferNoLock()
    {
        if (s_pinnedAsyncBuffer.IsAllocated)
        {
            s_pinnedAsyncBuffer.Free();
        }
        s_activeAsyncBytes = null;
    }
}

/// <summary>
/// Double-buffered streaming PCM16 audio output sink using Win32 <c>waveOut</c> APIs on Windows
/// with instant <see cref="Stop"/> barge-in reset and safe no-op fallback on non-Windows OSes.
/// </summary>
public sealed unsafe partial class WaveOutAudioSink : IAudioOutputSink
{
    private const uint WAVE_MAPPER = 0xFFFFFFFF;
    private const uint WHDR_DONE = 0x00000001;
    private const uint WHDR_PREPARED = 0x00000002;
    private const uint MMSYSERR_NOERROR = 0;

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    private struct WAVEFORMATEX
    {
        public ushort wFormatTag;
        public ushort nChannels;
        public uint nSamplesPerSec;
        public uint nAvgBytesPerSec;
        public ushort nBlockAlign;
        public ushort wBitsPerSample;
        public ushort cbSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WAVEHDR
    {
        public IntPtr lpData;
        public uint dwBufferLength;
        public uint dwBytesRecorded;
        public IntPtr dwUser;
        public uint dwFlags;
        public uint dwLoops;
        public IntPtr lpNext;
        public IntPtr reserved;
    }

    [LibraryImport("winmm.dll", EntryPoint = "waveOutOpen")]
    private static partial uint WaveOutOpen(
        out IntPtr phwo,
        uint uDeviceID,
        ref WAVEFORMATEX pwfx,
        IntPtr dwCallback,
        IntPtr dwInstance,
        uint fdwOpen);

    [LibraryImport("winmm.dll", EntryPoint = "waveOutPrepareHeader")]
    private static partial uint WaveOutPrepareHeader(IntPtr hwo, WAVEHDR* pwh, uint cbwh);

    [LibraryImport("winmm.dll", EntryPoint = "waveOutUnprepareHeader")]
    private static partial uint WaveOutUnprepareHeader(IntPtr hwo, WAVEHDR* pwh, uint cbwh);

    [LibraryImport("winmm.dll", EntryPoint = "waveOutWrite")]
    private static partial uint WaveOutWrite(IntPtr hwo, WAVEHDR* pwh, uint cbwh);

    [LibraryImport("winmm.dll", EntryPoint = "waveOutReset")]
    private static partial uint WaveOutReset(IntPtr hwo);

    [LibraryImport("winmm.dll", EntryPoint = "waveOutClose")]
    private static partial uint WaveOutClose(IntPtr hwo);

    private readonly object _gate = new();
    private IntPtr _hWaveOut;
    private bool _disposed;
    private bool _openAttempted;

    public int SampleRate { get; }
    public bool IsDeviceOpen => _hWaveOut != IntPtr.Zero;

    public WaveOutAudioSink(int sampleRate = 24000)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        SampleRate = sampleRate;
    }

    private bool EnsureOpen()
    {
        if (!OperatingSystem.IsWindows())
            return false;

        lock (_gate)
        {
            if (_disposed) return false;
            if (_hWaveOut != IntPtr.Zero) return true;
            if (_openAttempted) return false;
            _openAttempted = true;

            var fmt = new WAVEFORMATEX
            {
                wFormatTag = 1, // PCM
                nChannels = 1,
                nSamplesPerSec = (uint)SampleRate,
                wBitsPerSample = 16,
                nBlockAlign = 2,
                nAvgBytesPerSec = (uint)(SampleRate * 2),
                cbSize = 0
            };

            uint res = WaveOutOpen(out IntPtr handle, WAVE_MAPPER, ref fmt, IntPtr.Zero, IntPtr.Zero, 0);
            if (res == MMSYSERR_NOERROR)
            {
                _hWaveOut = handle;
                return true;
            }
            return false;
        }
    }

    public async ValueTask WriteAsync(ReadOnlyMemory<float> samples, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (samples.IsEmpty || !EnsureOpen())
            return;

        int byteLen = checked(samples.Length * sizeof(short));
        byte* nativeBuf = null;
        WAVEHDR* hdr = null;
        bool prepared = false;
        try
        {
            nativeBuf = (byte*)NativeMemory.Alloc((nuint)byteLen);
            hdr = (WAVEHDR*)NativeMemory.AllocZeroed((nuint)sizeof(WAVEHDR));
            SimdAudioMath.Float32ToInt16(samples.Span, new Span<short>(nativeBuf, samples.Length));

            hdr->lpData = (IntPtr)nativeBuf;
            hdr->dwBufferLength = (uint)byteLen;

            IntPtr hwo;
            lock (_gate)
            {
                if (_disposed || _hWaveOut == IntPtr.Zero) return;
                hwo = _hWaveOut;
                if (WaveOutPrepareHeader(hwo, hdr, (uint)sizeof(WAVEHDR)) != MMSYSERR_NOERROR)
                    return;
                prepared = true;
                if (WaveOutWrite(hwo, hdr, (uint)sizeof(WAVEHDR)) != MMSYSERR_NOERROR)
                {
                    WaveOutUnprepareHeader(hwo, hdr, (uint)sizeof(WAVEHDR));
                    prepared = false;
                    return;
                }
            }

            try
            {
                while ((Volatile.Read(ref hdr->dwFlags) & WHDR_DONE) == 0)
                {
                    if (cancellationToken.IsCancellationRequested)
                    {
                        Stop();
                        break;
                    }
                    await Task.Delay(5, cancellationToken).ConfigureAwait(false);
                }
            }
            catch (OperationCanceledException)
            {
                Stop();
                throw;
            }
        }
        finally
        {
            if (prepared && hdr != null)
            {
                lock (_gate)
                {
                    if (_hWaveOut != IntPtr.Zero)
                    {
                        if ((Volatile.Read(ref hdr->dwFlags) & WHDR_DONE) == 0)
                        {
                            WaveOutReset(_hWaveOut);
                        }
                        if ((Volatile.Read(ref hdr->dwFlags) & WHDR_PREPARED) != 0)
                        {
                            WaveOutUnprepareHeader(_hWaveOut, hdr, (uint)sizeof(WAVEHDR));
                        }
                    }
                }
            }
            if (hdr != null) NativeMemory.Free(hdr);
            if (nativeBuf != null) NativeMemory.Free(nativeBuf);
        }
    }

    public void Stop()
    {
        if (!OperatingSystem.IsWindows()) return;
        lock (_gate)
        {
            if (_hWaveOut != IntPtr.Zero)
            {
                WaveOutReset(_hWaveOut);
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            if (OperatingSystem.IsWindows() && _hWaveOut != IntPtr.Zero)
            {
                WaveOutReset(_hWaveOut);
                WaveOutClose(_hWaveOut);
                _hWaveOut = IntPtr.Zero;
            }
        }
    }
}
