namespace Glacier.Media.Video;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Glacier.Media.Image;

/// <summary>
/// Video codec sample entry format written inside ISO-BMFF MP4 <c>stsd</c> boxes by <see cref="Mp4Muxer"/>.
/// </summary>
public enum Mp4VideoCodec
{
    /// <summary>ISO/IEC 14496-1 Motion-JPEG (<c>mp4v</c> with <c>esds</c> objectTypeIndication <c>0x6C</c>).</summary>
    Mjpeg = 0,
    /// <summary>QuickTime Photo-JPEG (<c>jpeg</c> visual sample entry).</summary>
    PhotoJpeg = 1,
    /// <summary>H.264 / AVC raw NAL passthrough (<c>avc1</c> + <c>avcC</c> decoder configuration record).</summary>
    H264Avc1 = 2,
    /// <summary>H.265 / HEVC raw NAL passthrough (<c>hvc1</c> + <c>hvcC</c> decoder configuration record).</summary>
    HevcHvc1 = 3
}

/// <summary>
/// Pure C# .NET 10 Native AOT ISO-BMFF (ISO/IEC 14496-12) MP4 container muxer.
/// Writes standards-compliant progressive fast-start (<c>ftyp</c> + <c>moov</c> + <c>mdat</c>) and
/// fragmented MP4 (<c>ftyp</c> + <c>moov/mvex</c> + <c>moof/mdat</c>) containers supporting:
/// <list type="bullet">
///   <item><description>MJPEG (<c>mp4v</c> / <c>jpeg</c>) encoded in parallel via pure-C# SIMD <see cref="MjpegEncoder"/>.</description></item>
///   <item><description>Raw H.264/AVC (<c>avc1</c>/<c>avcC</c>) and HEVC (<c>hvc1</c>/<c>hvcC</c>) Annex-B or length-prefixed NAL passthrough.</description></item>
///   <item><description>Zero external dependencies, zero reflection, 100% Native AOT compatible.</description></item>
/// </list>
/// </summary>
public static class Mp4Muxer
{
    private const uint DefaultTimescale = 90_000;

    /// <summary>
    /// Encodes a sequence of 24-bit RGB frames with <see cref="MjpegEncoder"/> and saves a fast-start MP4 file.
    /// </summary>
    public static void SaveMjpegMp4(
        string filePath,
        IReadOnlyList<byte[]> rgbFrames,
        int width,
        int height,
        int fps = 16,
        int quality = 90,
        Mp4VideoCodec codec = Mp4VideoCodec.Mjpeg)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        WriteMjpegMp4(fs, rgbFrames, width, height, fps, quality, codec);
    }

    /// <summary>
    /// Encodes a sequence of 24-bit RGB frames with <see cref="MjpegEncoder"/> into an in-memory fast-start MP4 buffer.
    /// </summary>
    public static byte[] EncodeMjpegMp4(
        IReadOnlyList<byte[]> rgbFrames,
        int width,
        int height,
        int fps = 16,
        int quality = 90,
        Mp4VideoCodec codec = Mp4VideoCodec.Mjpeg)
    {
        using var ms = new MemoryStream();
        WriteMjpegMp4(ms, rgbFrames, width, height, fps, quality, codec);
        return ms.ToArray();
    }

    /// <summary>
    /// Encodes a sequence of 24-bit RGB frames with <see cref="MjpegEncoder"/> and writes a fast-start MP4 to <paramref name="destination"/>.
    /// </summary>
    public static void WriteMjpegMp4(
        Stream destination,
        IReadOnlyList<byte[]> rgbFrames,
        int width,
        int height,
        int fps = 16,
        int quality = 90,
        Mp4VideoCodec codec = Mp4VideoCodec.Mjpeg)
    {
        ArgumentNullException.ThrowIfNull(destination);
        ValidateFramesAndDims(rgbFrames, width, height);
        if (codec is not (Mp4VideoCodec.Mjpeg or Mp4VideoCodec.PhotoJpeg))
            throw new ArgumentException("WriteMjpegMp4 requires Mp4VideoCodec.Mjpeg or Mp4VideoCodec.PhotoJpeg.", nameof(codec));

        byte[][] jpegFrames = EncodeFramesParallel(rgbFrames, width, height, quality);
        WriteProgressiveMp4(destination, jpegFrames, width, height, fps, codec, codecConfigBox: null, syncSampleIndices: null);
    }

    /// <summary>
    /// Encodes 24-bit RGB frames as MJPEG and writes a Fragmented MP4 (<c>ftyp</c> + <c>moov/mvex</c> + <c>moof/mdat</c>...)
    /// suitable for streaming/MSE playback.
    /// </summary>
    public static byte[] EncodeFragmentedMjpegMp4(
        IReadOnlyList<byte[]> rgbFrames,
        int width,
        int height,
        int fps = 16,
        int quality = 90,
        int framesPerFragment = 2,
        Mp4VideoCodec codec = Mp4VideoCodec.Mjpeg)
    {
        ValidateFramesAndDims(rgbFrames, width, height);
        byte[][] jpegFrames = EncodeFramesParallel(rgbFrames, width, height, quality);
        using var ms = new MemoryStream();
        WriteFragmentedMp4(ms, jpegFrames, width, height, fps, codec, framesPerFragment, codecConfigBox: null);
        return ms.ToArray();
    }

    /// <summary>
    /// Muxes raw H.264 Annex-B access units (each containing one or more <c>00 00 01</c> / <c>00 00 00 01</c> NAL units)
    /// into a standards-compliant progressive <c>avc1</c>/<c>avcC</c> MP4 stream, extracting SPS (NAL 7) and PPS (NAL 8)
    /// automatically or using explicitly provided SPS/PPS records.
    /// </summary>
    public static byte[] MuxH264AnnexB(
        IReadOnlyList<byte[]> annexBAccessUnits,
        int width,
        int height,
        int fps = 30,
        byte[]? explicitSps = null,
        byte[]? explicitPps = null,
        bool fragmented = false,
        int framesPerFragment = 1)
    {
        ValidateFramesAndDims(annexBAccessUnits, width, height);

        byte[]? sps = explicitSps;
        byte[]? pps = explicitPps;
        var avccSamples = new List<byte[]>(annexBAccessUnits.Count);
        var syncIndices = new List<int>();
        Span<byte> lenPrefix = stackalloc byte[4];

        for (int i = 0; i < annexBAccessUnits.Count; i++)
        {
            var nals = SplitAnnexBNals(annexBAccessUnits[i]);
            bool isIdr = false;
            using var sampleMs = new MemoryStream();

            foreach (var nal in nals)
            {
                if (nal.Length == 0) continue;
                int nalType = nal[0] & 0x1F;
                if (nalType == 7)
                {
                    sps ??= nal;
                    continue;
                }
                if (nalType == 8)
                {
                    pps ??= nal;
                    continue;
                }
                if (nalType == 5) isIdr = true;

                BinaryPrimitives.WriteUInt32BigEndian(lenPrefix, (uint)nal.Length);
                sampleMs.Write(lenPrefix);
                sampleMs.Write(nal);
            }

            if (isIdr || i == 0) syncIndices.Add(i + 1); // 1-based sample number for stss
            avccSamples.Add(sampleMs.ToArray());
        }

        if (sps == null || sps.Length < 4 || pps == null || pps.Length < 1)
            throw new ArgumentException("H.264 muxing requires valid SPS (NAL type 7, >= 4 bytes) and PPS (NAL type 8) either embedded in Annex-B stream or supplied explicitly.");

        byte[] avcC = BuildAvcCBox(sps, pps);
        using var outMs = new MemoryStream();
        if (fragmented)
            WriteFragmentedMp4(outMs, avccSamples, width, height, fps, Mp4VideoCodec.H264Avc1, framesPerFragment, avcC);
        else
            WriteProgressiveMp4(outMs, avccSamples, width, height, fps, Mp4VideoCodec.H264Avc1, avcC, syncIndices);
        return outMs.ToArray();
    }

    /// <summary>
    /// Muxes raw H.265/HEVC Annex-B access units into a standards-compliant <c>hvc1</c>/<c>hvcC</c> MP4 container,
    /// extracting VPS (NAL 32), SPS (NAL 33), and PPS (NAL 34) automatically or using explicit parameter sets.
    /// </summary>
    public static byte[] MuxHevcAnnexB(
        IReadOnlyList<byte[]> annexBAccessUnits,
        int width,
        int height,
        int fps = 30,
        byte[]? explicitVps = null,
        byte[]? explicitSps = null,
        byte[]? explicitPps = null,
        bool fragmented = false,
        int framesPerFragment = 1)
    {
        ValidateFramesAndDims(annexBAccessUnits, width, height);

        byte[]? vps = explicitVps;
        byte[]? sps = explicitSps;
        byte[]? pps = explicitPps;
        var hvccSamples = new List<byte[]>(annexBAccessUnits.Count);
        var syncIndices = new List<int>();
        Span<byte> lenPrefix = stackalloc byte[4];

        for (int i = 0; i < annexBAccessUnits.Count; i++)
        {
            var nals = SplitAnnexBNals(annexBAccessUnits[i]);
            bool isIdr = false;
            using var sampleMs = new MemoryStream();

            foreach (var nal in nals)
            {
                if (nal.Length < 2) continue;
                int nalType = (nal[0] >> 1) & 0x3F;
                if (nalType == 32) { vps ??= nal; continue; }
                if (nalType == 33) { sps ??= nal; continue; }
                if (nalType == 34) { pps ??= nal; continue; }
                if (nalType is 19 or 20 or 21) isIdr = true;

                BinaryPrimitives.WriteUInt32BigEndian(lenPrefix, (uint)nal.Length);
                sampleMs.Write(lenPrefix);
                sampleMs.Write(nal);
            }

            if (isIdr || i == 0) syncIndices.Add(i + 1);
            hvccSamples.Add(sampleMs.ToArray());
        }

        if (vps == null || sps == null || pps == null)
            throw new ArgumentException("HEVC muxing requires valid VPS (NAL 32), SPS (NAL 33), and PPS (NAL 34).");

        byte[] hvcC = BuildHvcCBox(vps, sps, pps);
        using var outMs = new MemoryStream();
        if (fragmented)
            WriteFragmentedMp4(outMs, hvccSamples, width, height, fps, Mp4VideoCodec.HevcHvc1, framesPerFragment, hvcC);
        else
            WriteProgressiveMp4(outMs, hvccSamples, width, height, fps, Mp4VideoCodec.HevcHvc1, hvcC, syncIndices);
        return outMs.ToArray();
    }

    /// <summary>
    /// Writes a complete progressive fast-start MP4 (<c>ftyp</c> -&gt; <c>moov</c> -&gt; <c>mdat</c>) from pre-encoded frame payloads.
    /// </summary>
    public static void WriteProgressiveMp4(
        Stream destination,
        IReadOnlyList<byte[]> samples,
        int width,
        int height,
        int fps,
        Mp4VideoCodec codec,
        byte[]? codecConfigBox = null,
        IReadOnlyList<int>? syncSampleIndices = null)
    {
        ArgumentNullException.ThrowIfNull(destination);
        ValidateFramesAndDims(samples, width, height);

        int clampedFps = Math.Clamp(fps, 1, 240);
        uint timescale = DefaultTimescale;
        uint sampleDelta = Math.Max(1u, timescale / (uint)clampedFps);
        uint totalDuration = checked(sampleDelta * (uint)samples.Count);

        byte[] ftyp = BuildFtypBox(codec, fragmented: false);
        byte[] moov = BuildProgressiveMoovBox(
            samples, width, height, timescale, sampleDelta, totalDuration,
            codec, codecConfigBox, syncSampleIndices, out int stcoChunkOffsetPos);

        long totalPayloadBytes = 0;
        for (int i = 0; i < samples.Count; i++) totalPayloadBytes += samples[i].Length;

        uint mdatDataOffset = checked((uint)(ftyp.Length + moov.Length + 8));
        BinaryPrimitives.WriteUInt32BigEndian(moov.AsSpan(stcoChunkOffsetPos, 4), mdatDataOffset);

        destination.Write(ftyp);
        destination.Write(moov);

        // mdat header + contiguous frame samples
        Span<byte> mdatHeader = stackalloc byte[8];
        BinaryPrimitives.WriteUInt32BigEndian(mdatHeader, checked((uint)(8 + totalPayloadBytes)));
        "mdat"u8.CopyTo(mdatHeader.Slice(4));
        destination.Write(mdatHeader);

        for (int i = 0; i < samples.Count; i++)
        {
            destination.Write(samples[i]);
        }
    }

    /// <summary>
    /// Writes a Fragmented MP4 (<c>ftyp</c> + <c>moov/mvex</c> + sequence of <c>moof</c> + <c>mdat</c> segments).
    /// </summary>
    public static void WriteFragmentedMp4(
        Stream destination,
        IReadOnlyList<byte[]> samples,
        int width,
        int height,
        int fps,
        Mp4VideoCodec codec,
        int framesPerFragment = 1,
        byte[]? codecConfigBox = null)
    {
        ArgumentNullException.ThrowIfNull(destination);
        ValidateFramesAndDims(samples, width, height);
        int fragLen = Math.Max(1, framesPerFragment);

        int clampedFps = Math.Clamp(fps, 1, 240);
        uint timescale = DefaultTimescale;
        uint sampleDelta = Math.Max(1u, timescale / (uint)clampedFps);

        byte[] ftyp = BuildFtypBox(codec, fragmented: true);
        byte[] moov = BuildFragmentedInitMoovBox(width, height, timescale, sampleDelta, codec, codecConfigBox);
        destination.Write(ftyp);
        destination.Write(moov);

        uint seqNum = 1;
        ulong baseDecodeTime = 0;
        Span<byte> mdatHeader = stackalloc byte[8];
        "mdat"u8.CopyTo(mdatHeader.Slice(4));

        for (int start = 0; start < samples.Count; start += fragLen)
        {
            int count = Math.Min(fragLen, samples.Count - start);
            byte[] moof = BuildMoofBox(seqNum++, baseDecodeTime, sampleDelta, samples, start, count, out int trunDataOffsetPos);

            // default-base-is-moof => data_offset = moof.Length + 8 (exact start of following mdat payload)
            BinaryPrimitives.WriteInt32BigEndian(moof.AsSpan(trunDataOffsetPos, 4), moof.Length + 8);
            destination.Write(moof);

            long fragPayload = 0;
            for (int k = 0; k < count; k++) fragPayload += samples[start + k].Length;

            BinaryPrimitives.WriteUInt32BigEndian(mdatHeader, checked((uint)(8 + fragPayload)));
            destination.Write(mdatHeader);

            for (int k = 0; k < count; k++)
            {
                destination.Write(samples[start + k]);
            }

            baseDecodeTime += (ulong)count * sampleDelta;
        }
    }

    private static byte[][] EncodeFramesParallel(IReadOnlyList<byte[]> rgbFrames, int width, int height, int quality)
    {
        int expectedBytes = checked(width * height * 3);
        var encoded = new byte[rgbFrames.Count][];
        Parallel.For(0, rgbFrames.Count, i =>
        {
            byte[] frame = rgbFrames[i];
            if (frame.Length < expectedBytes)
                throw new ArgumentException($"Frame {i} RGB buffer length ({frame.Length}) < {expectedBytes}.");
            encoded[i] = MjpegEncoder.EncodeFrame(frame.AsSpan(0, expectedBytes), width, height, quality, subsample420: true);
        });
        return encoded;
    }

    private static void ValidateFramesAndDims(IReadOnlyList<byte[]> frames, int width, int height)
    {
        if (frames == null || frames.Count == 0)
            throw new ArgumentException("At least one video frame is required.", nameof(frames));
        if (width <= 0 || width > 65535 || height <= 0 || height > 65535)
            throw new ArgumentOutOfRangeException(nameof(width), $"MP4 dimensions ({width}x{height}) must be in [1, 65535].");
    }

    private static byte[] BuildFtypBox(Mp4VideoCodec codec, bool fragmented)
    {
        string major = fragmented ? "iso5" : (codec == Mp4VideoCodec.PhotoJpeg ? "qt  " : "isom");
        string[] compat = codec switch
        {
            Mp4VideoCodec.H264Avc1 => fragmented ? ["iso5", "iso6", "mp41", "avc1"] : ["isom", "iso2", "avc1", "mp41"],
            Mp4VideoCodec.HevcHvc1 => fragmented ? ["iso5", "iso6", "mp41", "hvc1"] : ["isom", "iso2", "hvc1", "mp41"],
            Mp4VideoCodec.PhotoJpeg => ["qt  ", "isom", "mp41"],
            _ => fragmented ? ["iso5", "iso6", "mp41", "isom"] : ["isom", "iso2", "mp41"]
        };

        using var ms = new MemoryStream();
        WriteFourCc(ms, major);
        WriteUInt32Be(ms, 0x00000200u);
        foreach (string brand in compat) WriteFourCc(ms, brand);
        return WrapBox("ftyp", ms.ToArray());
    }

    private static byte[] BuildProgressiveMoovBox(
        IReadOnlyList<byte[]> samples,
        int width,
        int height,
        uint timescale,
        uint sampleDelta,
        uint totalDuration,
        Mp4VideoCodec codec,
        byte[]? codecConfigBox,
        IReadOnlyList<int>? syncSampleIndices,
        out int stcoChunkOffsetPosInMoov)
    {
        byte[] mvhd = BuildMvhdBox(timescale, totalDuration);
        byte[] tkhd = BuildTkhdBox(width, height, totalDuration);
        byte[] mdhd = BuildMdhdBox(timescale, totalDuration);
        byte[] hdlr = BuildHdlrBox();
        byte[] vmhd = BuildVmhdBox();
        byte[] dinf = BuildDinfBox();

        byte[] stsd = BuildStsdBox(width, height, codec, codecConfigBox);
        byte[] stts = BuildSttsBox((uint)samples.Count, sampleDelta);
        byte[] stsc = BuildStscBox((uint)samples.Count);
        byte[] stsz = BuildStszBox(samples);
        byte[] stco = BuildStcoBox(0u); // patched once total moov length is known
        byte[]? stss = (syncSampleIndices is { Count: > 0 }) ? BuildStssBox(syncSampleIndices) : null;

        // Assemble stbl and track exact byte offset of the 4-byte chunk offset inside stco
        using var stblPayload = new MemoryStream();
        stblPayload.Write(stsd);
        stblPayload.Write(stts);
        stblPayload.Write(stsc);
        stblPayload.Write(stsz);
        int stcoOffsetInStblPayload = (int)stblPayload.Position;
        stblPayload.Write(stco);
        if (stss != null) stblPayload.Write(stss);
        byte[] stbl = WrapBox("stbl", stblPayload.ToArray());

        // Assemble minf -> mdia -> trak -> moov tracking exact offset
        using var minfPayload = new MemoryStream();
        minfPayload.Write(vmhd);
        minfPayload.Write(dinf);
        int stblOffsetInMinfPayload = (int)minfPayload.Position;
        minfPayload.Write(stbl);
        byte[] minf = WrapBox("minf", minfPayload.ToArray());

        using var mdiaPayload = new MemoryStream();
        mdiaPayload.Write(mdhd);
        mdiaPayload.Write(hdlr);
        int minfOffsetInMdiaPayload = (int)mdiaPayload.Position;
        mdiaPayload.Write(minf);
        byte[] mdia = WrapBox("mdia", mdiaPayload.ToArray());

        using var trakPayload = new MemoryStream();
        trakPayload.Write(tkhd);
        int mdiaOffsetInTrakPayload = (int)trakPayload.Position;
        trakPayload.Write(mdia);
        byte[] trak = WrapBox("trak", trakPayload.ToArray());

        using var moovPayload = new MemoryStream();
        moovPayload.Write(mvhd);
        int trakOffsetInMoovPayload = (int)moovPayload.Position;
        moovPayload.Write(trak);
        byte[] moov = WrapBox("moov", moovPayload.ToArray());

        // Inside stco box: 8 (box hdr) + 4 (version/flags) + 4 (entry_count) = 16 -> offset to first chunk_offset uint32
        stcoChunkOffsetPosInMoov =
            8 + trakOffsetInMoovPayload +
            8 + mdiaOffsetInTrakPayload +
            8 + minfOffsetInMdiaPayload +
            8 + stblOffsetInMinfPayload +
            8 + stcoOffsetInStblPayload +
            16;

        return moov;
    }

    private static byte[] BuildFragmentedInitMoovBox(
        int width, int height, uint timescale, uint sampleDelta, Mp4VideoCodec codec, byte[]? codecConfigBox)
    {
        byte[] mvhd = BuildMvhdBox(timescale, 0u);
        byte[] tkhd = BuildTkhdBox(width, height, 0u);
        byte[] mdhd = BuildMdhdBox(timescale, 0u);
        byte[] hdlr = BuildHdlrBox();
        byte[] vmhd = BuildVmhdBox();
        byte[] dinf = BuildDinfBox();

        byte[] stsd = BuildStsdBox(width, height, codec, codecConfigBox);
        byte[] stts = BuildFullBox("stts", 0, 0, new byte[4]); // entry_count = 0
        byte[] stsc = BuildFullBox("stsc", 0, 0, new byte[4]);
        byte[] stsz = BuildFullBox("stsz", 0, 0, new byte[8]); // sample_size=0, sample_count=0
        byte[] stco = BuildFullBox("stco", 0, 0, new byte[4]);

        byte[] stbl = WrapBox("stbl", Concat(stsd, stts, stsc, stsz, stco));
        byte[] minf = WrapBox("minf", Concat(vmhd, dinf, stbl));
        byte[] mdia = WrapBox("mdia", Concat(mdhd, hdlr, minf));
        byte[] trak = WrapBox("trak", Concat(tkhd, mdia));

        // mvex -> trex (default track fragment values)
        using var trexMs = new MemoryStream();
        WriteUInt32Be(trexMs, 1u);          // track_ID
        WriteUInt32Be(trexMs, 1u);          // default_sample_description_index
        WriteUInt32Be(trexMs, sampleDelta); // default_sample_duration
        WriteUInt32Be(trexMs, 0u);          // default_sample_size
        WriteUInt32Be(trexMs, 0u);          // default_sample_flags
        byte[] trex = BuildFullBox("trex", 0, 0, trexMs.ToArray());
        byte[] mvex = WrapBox("mvex", trex);

        return WrapBox("moov", Concat(mvhd, trak, mvex));
    }

    private static byte[] BuildMoofBox(
        uint sequenceNumber,
        ulong baseDecodeTime,
        uint sampleDelta,
        IReadOnlyList<byte[]> samples,
        int startIndex,
        int count,
        out int trunDataOffsetPosInMoof)
    {
        // mfhd
        using var mfhdMs = new MemoryStream();
        WriteUInt32Be(mfhdMs, sequenceNumber);
        byte[] mfhd = BuildFullBox("mfhd", 0, 0, mfhdMs.ToArray());

        // tfhd: flags = 0x020008 (default-base-is-moof | default-sample-duration-present)
        using var tfhdMs = new MemoryStream();
        WriteUInt32Be(tfhdMs, 1u);          // track_ID
        WriteUInt32Be(tfhdMs, sampleDelta); // default_sample_duration
        byte[] tfhd = BuildFullBox("tfhd", 0, 0x020008u, tfhdMs.ToArray());

        // tfdt (version 1, 64-bit baseMediaDecodeTime)
        using var tfdtMs = new MemoryStream();
        WriteUInt64Be(tfdtMs, baseDecodeTime);
        byte[] tfdt = BuildFullBox("tfdt", 1, 0u, tfdtMs.ToArray());

        // trun: flags = 0x000201 (data-offset-present | sample-size-present)
        using var trunMs = new MemoryStream();
        WriteUInt32Be(trunMs, (uint)count); // sample_count
        WriteInt32Be(trunMs, 0);            // data_offset placeholder (at payload offset 4 -> box offset 16)
        for (int k = 0; k < count; k++)
        {
            WriteUInt32Be(trunMs, (uint)samples[startIndex + k].Length);
        }
        byte[] trun = BuildFullBox("trun", 0, 0x000201u, trunMs.ToArray());

        using var trafPayload = new MemoryStream();
        trafPayload.Write(tfhd);
        trafPayload.Write(tfdt);
        int trunOffsetInTrafPayload = (int)trafPayload.Position;
        trafPayload.Write(trun);
        byte[] traf = WrapBox("traf", trafPayload.ToArray());

        using var moofPayload = new MemoryStream();
        moofPayload.Write(mfhd);
        int trafOffsetInMoofPayload = (int)moofPayload.Position;
        moofPayload.Write(traf);
        byte[] moof = WrapBox("moof", moofPayload.ToArray());

        // trun: 8 (hdr) + 4 (ver/flags) + 4 (sample_count) = 16 -> offset to int32 data_offset
        trunDataOffsetPosInMoof = 8 + trafOffsetInMoofPayload + 8 + trunOffsetInTrafPayload + 16;
        return moof;
    }

    private static byte[] BuildMvhdBox(uint timescale, uint duration)
    {
        using var ms = new MemoryStream(96);
        WriteUInt32Be(ms, 0u);          // creation_time
        WriteUInt32Be(ms, 0u);          // modification_time
        WriteUInt32Be(ms, timescale);
        WriteUInt32Be(ms, duration);
        WriteUInt32Be(ms, 0x00010000u); // rate = 1.0
        WriteUInt16Be(ms, 0x0100);      // volume = 1.0
        WriteZeros(ms, 10);             // reserved
        WriteIdentityMatrix(ms);
        WriteZeros(ms, 24);             // pre_defined
        WriteUInt32Be(ms, 2u);          // next_track_ID
        return BuildFullBox("mvhd", 0, 0, ms.ToArray());
    }

    private static byte[] BuildTkhdBox(int width, int height, uint duration)
    {
        using var ms = new MemoryStream(80);
        WriteUInt32Be(ms, 0u);          // creation_time
        WriteUInt32Be(ms, 0u);          // modification_time
        WriteUInt32Be(ms, 1u);          // track_ID
        WriteUInt32Be(ms, 0u);          // reserved
        WriteUInt32Be(ms, duration);
        WriteZeros(ms, 8);              // reserved[2]
        WriteUInt16Be(ms, 0);           // layer
        WriteUInt16Be(ms, 0);           // alternate_group
        WriteUInt16Be(ms, 0);           // volume (0 for video)
        WriteUInt16Be(ms, 0);           // reserved
        WriteIdentityMatrix(ms);
        WriteUInt32Be(ms, (uint)width << 16);
        WriteUInt32Be(ms, (uint)height << 16);
        return BuildFullBox("tkhd", 0, 0x000003u, ms.ToArray()); // track_enabled | track_in_movie
    }

    private static byte[] BuildMdhdBox(uint timescale, uint duration)
    {
        using var ms = new MemoryStream(20);
        WriteUInt32Be(ms, 0u);
        WriteUInt32Be(ms, 0u);
        WriteUInt32Be(ms, timescale);
        WriteUInt32Be(ms, duration);
        WriteUInt16Be(ms, 0x55C4); // ISO-639-2/T "und"
        WriteUInt16Be(ms, 0);      // pre_defined
        return BuildFullBox("mdhd", 0, 0, ms.ToArray());
    }

    private static byte[] BuildHdlrBox()
    {
        using var ms = new MemoryStream();
        WriteUInt32Be(ms, 0u);
        WriteFourCc(ms, "vide");
        WriteZeros(ms, 12);
        ms.Write(Encoding.ASCII.GetBytes("Glacier VideoHandler\0"));
        return BuildFullBox("hdlr", 0, 0, ms.ToArray());
    }

    private static byte[] BuildVmhdBox()
    {
        using var ms = new MemoryStream(8);
        WriteZeros(ms, 8); // graphicsmode(2) + opcolor(6)
        return BuildFullBox("vmhd", 0, 1u, ms.ToArray());
    }

    private static byte[] BuildDinfBox()
    {
        byte[] url = BuildFullBox("url ", 0, 1u, Array.Empty<byte>()); // self-contained
        using var drefMs = new MemoryStream();
        WriteUInt32Be(drefMs, 1u);
        drefMs.Write(url);
        byte[] dref = BuildFullBox("dref", 0, 0u, drefMs.ToArray());
        return WrapBox("dinf", dref);
    }

    private static byte[] BuildStsdBox(int width, int height, Mp4VideoCodec codec, byte[]? codecConfigBox)
    {
        string fourCc = codec switch
        {
            Mp4VideoCodec.PhotoJpeg => "jpeg",
            Mp4VideoCodec.H264Avc1 => "avc1",
            Mp4VideoCodec.HevcHvc1 => "hvc1",
            _ => "mp4v"
        };

        string compressor = codec switch
        {
            Mp4VideoCodec.PhotoJpeg => "Photo - JPEG",
            Mp4VideoCodec.H264Avc1 => "Glacier H.264",
            Mp4VideoCodec.HevcHvc1 => "Glacier HEVC",
            _ => "Glacier MJPEG"
        };

        using var entryMs = new MemoryStream();
        WriteZeros(entryMs, 6);               // reserved
        WriteUInt16Be(entryMs, 1);            // data_reference_index
        WriteZeros(entryMs, 16);              // pre_defined + reserved + pre_defined[3]
        WriteUInt16Be(entryMs, (ushort)width);
        WriteUInt16Be(entryMs, (ushort)height);
        WriteUInt32Be(entryMs, 0x00480000u);  // horizresolution 72 dpi
        WriteUInt32Be(entryMs, 0x00480000u);  // vertresolution 72 dpi
        WriteUInt32Be(entryMs, 0u);           // reserved
        WriteUInt16Be(entryMs, 1);            // frame_count
        // 32-byte Pascal compressorname
        byte[] compBytes = Encoding.ASCII.GetBytes(compressor);
        int nameLen = Math.Min(31, compBytes.Length);
        entryMs.WriteByte((byte)nameLen);
        entryMs.Write(compBytes, 0, nameLen);
        WriteZeros(entryMs, 31 - nameLen);
        WriteUInt16Be(entryMs, 0x0018);       // depth = 24-bit color
        WriteUInt16Be(entryMs, 0xFFFF);       // pre_defined = -1

        if (codecConfigBox != null && codecConfigBox.Length > 0)
        {
            entryMs.Write(codecConfigBox);
        }
        else if (codec == Mp4VideoCodec.Mjpeg)
        {
            entryMs.Write(BuildMjpegEsdsBox());
        }

        byte[] sampleEntry = WrapBox(fourCc, entryMs.ToArray());

        using var stsdMs = new MemoryStream();
        WriteUInt32Be(stsdMs, 1u); // entry_count
        stsdMs.Write(sampleEntry);
        return BuildFullBox("stsd", 0, 0, stsdMs.ToArray());
    }

    private static byte[] BuildMjpegEsdsBox()
    {
        // ISO/IEC 14496-1 ES_Descriptor signaling JPEG (objectTypeIndication = 0x6C)
        byte[] esdsPayload =
        [
            0x03, 0x15,             // ES_DescrTag, length 21
            0x00, 0x01,             // ES_ID = 1
            0x00,                   // flags
            0x04, 0x0D,             // DecoderConfigDescrTag, length 13
            0x6C,                   // objectTypeIndication = 0x6C (ISO/IEC 10918-1 JPEG)
            0x15,                   // streamType = 0x04 (Visual) << 2 | upstream=0 | reserved=1
            0x00, 0x00, 0x00,       // bufferSizeDB
            0x00, 0x0F, 0x42, 0x40, // maxBitrate = 1,000,000
            0x00, 0x0F, 0x42, 0x40, // avgBitrate = 1,000,000
            0x06, 0x01, 0x02        // SLConfigDescrTag, length 1, predefined = 2 (MP4)
        ];
        return BuildFullBox("esds", 0, 0, esdsPayload);
    }

    private static byte[] BuildAvcCBox(byte[] sps, byte[] pps)
    {
        using var ms = new MemoryStream();
        ms.WriteByte(1);                        // configurationVersion
        ms.WriteByte(sps[1]);                   // AVCProfileIndication
        ms.WriteByte(sps[2]);                   // profile_compatibility
        ms.WriteByte(sps[3]);                   // AVCLevelIndication
        ms.WriteByte(0xFF);                     // reserved(6 bits=1) | lengthSizeMinusOne=3 (4-byte NAL length)
        ms.WriteByte(0xE1);                     // reserved(3 bits=1) | numOfSequenceParameterSets=1
        WriteUInt16Be(ms, (ushort)sps.Length);
        ms.Write(sps);
        ms.WriteByte(1);                        // numOfPictureParameterSets=1
        WriteUInt16Be(ms, (ushort)pps.Length);
        ms.Write(pps);
        return WrapBox("avcC", ms.ToArray());
    }

    private static byte[] BuildHvcCBox(byte[] vps, byte[] sps, byte[] pps)
    {
        using var ms = new MemoryStream();
        ms.WriteByte(1);       // configurationVersion
        ms.WriteByte(0x01);    // general_profile_space(0) | tier(0) | profile_idc(1 Main)
        WriteUInt32Be(ms, 0x60000000u); // general_profile_compatibility_flags
        WriteZeros(ms, 6);     // general_constraint_indicator_flags
        ms.WriteByte(93);      // general_level_idc (Level 3.1)
        WriteUInt16Be(ms, 0xF000); // min_spatial_segmentation_idc
        ms.WriteByte(0xFC);    // parallelismType
        ms.WriteByte(0xFD);    // chromaFormat = 4:2:0 (1)
        ms.WriteByte(0xF8);    // bitDepthLumaMinus8 = 0
        ms.WriteByte(0xF8);    // bitDepthChromaMinus8 = 0
        WriteUInt16Be(ms, 0);  // avgFrameRate
        ms.WriteByte(0x0F);    // constantFrameRate=0, numTemporalLayers=1, temporalIdNested=1, lengthSizeMinusOne=3
        ms.WriteByte(3);       // numOfArrays (VPS, SPS, PPS)

        WriteHevcArray(ms, 32, vps);
        WriteHevcArray(ms, 33, sps);
        WriteHevcArray(ms, 34, pps);
        return WrapBox("hvcC", ms.ToArray());

        static void WriteHevcArray(MemoryStream dst, byte nalType, byte[] data)
        {
            dst.WriteByte((byte)(0x80 | (nalType & 0x3F))); // array_completeness=1 | nal_unit_type
            WriteUInt16Be(dst, 1);                          // numNalus = 1
            WriteUInt16Be(dst, (ushort)data.Length);
            dst.Write(data);
        }
    }

    private static byte[] BuildSttsBox(uint sampleCount, uint sampleDelta)
    {
        using var ms = new MemoryStream(12);
        WriteUInt32Be(ms, 1u);
        WriteUInt32Be(ms, sampleCount);
        WriteUInt32Be(ms, sampleDelta);
        return BuildFullBox("stts", 0, 0, ms.ToArray());
    }

    private static byte[] BuildStscBox(uint samplesPerChunk)
    {
        using var ms = new MemoryStream(16);
        WriteUInt32Be(ms, 1u);
        WriteUInt32Be(ms, 1u);              // first_chunk
        WriteUInt32Be(ms, samplesPerChunk); // samples_per_chunk
        WriteUInt32Be(ms, 1u);              // sample_description_index
        return BuildFullBox("stsc", 0, 0, ms.ToArray());
    }

    private static byte[] BuildStszBox(IReadOnlyList<byte[]> samples)
    {
        using var ms = new MemoryStream(8 + samples.Count * 4);
        WriteUInt32Be(ms, 0u);
        WriteUInt32Be(ms, (uint)samples.Count);
        for (int i = 0; i < samples.Count; i++)
        {
            WriteUInt32Be(ms, (uint)samples[i].Length);
        }
        return BuildFullBox("stsz", 0, 0, ms.ToArray());
    }

    private static byte[] BuildStcoBox(uint chunkOffset)
    {
        using var ms = new MemoryStream(8);
        WriteUInt32Be(ms, 1u);
        WriteUInt32Be(ms, chunkOffset);
        return BuildFullBox("stco", 0, 0, ms.ToArray());
    }

    private static byte[] BuildStssBox(IReadOnlyList<int> syncIndices)
    {
        using var ms = new MemoryStream(4 + syncIndices.Count * 4);
        WriteUInt32Be(ms, (uint)syncIndices.Count);
        for (int i = 0; i < syncIndices.Count; i++)
        {
            WriteUInt32Be(ms, (uint)syncIndices[i]);
        }
        return BuildFullBox("stss", 0, 0, ms.ToArray());
    }

    private static List<byte[]> SplitAnnexBNals(byte[] data)
    {
        var nals = new List<byte[]>();
        int i = 0;
        int n = data.Length;

        while (i < n)
        {
            int startCodeLen = GetStartCodeLength(data, i);
            if (startCodeLen == 0)
            {
                i++;
                continue;
            }

            int nalStart = i + startCodeLen;
            int nalEnd = nalStart;
            while (nalEnd < n && GetStartCodeLength(data, nalEnd) == 0)
            {
                nalEnd++;
            }

            if (nalEnd > nalStart)
            {
                byte[] nal = new byte[nalEnd - nalStart];
                Buffer.BlockCopy(data, nalStart, nal, 0, nal.Length);
                nals.Add(nal);
            }
            i = nalEnd;
        }

        // If no Annex-B start codes were present, treat entire payload as a single raw NAL unit
        if (nals.Count == 0 && data.Length > 0)
        {
            nals.Add(data);
        }

        return nals;

        static int GetStartCodeLength(byte[] buf, int pos)
        {
            if (pos + 3 <= buf.Length && buf[pos] == 0 && buf[pos + 1] == 0)
            {
                if (buf[pos + 2] == 1) return 3;
                if (pos + 4 <= buf.Length && buf[pos + 2] == 0 && buf[pos + 3] == 1) return 4;
            }
            return 0;
        }
    }

    private static byte[] WrapBox(string fourCc, byte[] payload)
    {
        byte[] box = new byte[8 + payload.Length];
        BinaryPrimitives.WriteUInt32BigEndian(box.AsSpan(0, 4), (uint)box.Length);
        Encoding.ASCII.GetBytes(fourCc, box.AsSpan(4, 4));
        Buffer.BlockCopy(payload, 0, box, 8, payload.Length);
        return box;
    }

    private static byte[] BuildFullBox(string fourCc, byte version, uint flags, byte[] payload)
    {
        byte[] box = new byte[12 + payload.Length];
        BinaryPrimitives.WriteUInt32BigEndian(box.AsSpan(0, 4), (uint)box.Length);
        Encoding.ASCII.GetBytes(fourCc, box.AsSpan(4, 4));
        uint verFlags = ((uint)version << 24) | (flags & 0x00FFFFFFu);
        BinaryPrimitives.WriteUInt32BigEndian(box.AsSpan(8, 4), verFlags);
        Buffer.BlockCopy(payload, 0, box, 12, payload.Length);
        return box;
    }

    private static byte[] Concat(params byte[][] arrays)
    {
        int total = 0;
        for (int i = 0; i < arrays.Length; i++) total += arrays[i].Length;
        byte[] dst = new byte[total];
        int pos = 0;
        for (int i = 0; i < arrays.Length; i++)
        {
            Buffer.BlockCopy(arrays[i], 0, dst, pos, arrays[i].Length);
            pos += arrays[i].Length;
        }
        return dst;
    }

    private static void WriteFourCc(Stream s, string fourCc)
    {
        Span<byte> b = stackalloc byte[4];
        Encoding.ASCII.GetBytes(fourCc, b);
        s.Write(b);
    }

    private static void WriteUInt16Be(Stream s, ushort v)
    {
        Span<byte> b = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16BigEndian(b, v);
        s.Write(b);
    }

    private static void WriteUInt32Be(Stream s, uint v)
    {
        Span<byte> b = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(b, v);
        s.Write(b);
    }

    private static void WriteInt32Be(Stream s, int v)
    {
        Span<byte> b = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(b, v);
        s.Write(b);
    }

    private static void WriteUInt64Be(Stream s, ulong v)
    {
        Span<byte> b = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64BigEndian(b, v);
        s.Write(b);
    }

    private static void WriteZeros(Stream s, int count)
    {
        for (int i = 0; i < count; i++) s.WriteByte(0);
    }

    private static void WriteIdentityMatrix(Stream s)
    {
        WriteUInt32Be(s, 0x00010000u); WriteUInt32Be(s, 0u); WriteUInt32Be(s, 0u);
        WriteUInt32Be(s, 0u); WriteUInt32Be(s, 0x00010000u); WriteUInt32Be(s, 0u);
        WriteUInt32Be(s, 0u); WriteUInt32Be(s, 0u); WriteUInt32Be(s, 0x40000000u);
    }
}

/// <summary>
/// Pure C# .NET 10 Native AOT structural ISO-BMFF MP4 parser for inspecting progressive (<c>moov</c>/<c>stbl</c>)
/// and fragmented (<c>moof</c>/<c>trun</c>) MP4 files and extracting raw or MJPEG-decoded video samples.
/// </summary>
public sealed class Mp4Reader
{
    private readonly byte[] _data;
    private readonly List<string> _topLevelBoxes = [];
    private readonly List<(long Offset, int Size)> _sampleLocations = [];

    public string MajorBrand { get; private set; } = string.Empty;
    public int Width { get; private set; }
    public int Height { get; private set; }
    public uint Timescale { get; private set; }
    public ulong Duration { get; private set; }
    public int Fps { get; private set; }
    public string CodecFourCc { get; private set; } = string.Empty;
    public byte[]? CodecConfigBox { get; private set; }
    public string? CodecConfigBoxType { get; private set; }
    public bool IsFragmented { get; private set; }
    public int FragmentCount { get; private set; }
    public int SampleCount => _sampleLocations.Count;
    public IReadOnlyList<string> TopLevelBoxes => _topLevelBoxes;

    private Mp4Reader(byte[] data)
    {
        _data = data ?? throw new ArgumentNullException(nameof(data));
        Parse();
    }

    public static Mp4Reader Open(string filePath) => new(File.ReadAllBytes(filePath));
    public static Mp4Reader Parse(ReadOnlySpan<byte> mp4Bytes) => new(mp4Bytes.ToArray());

    /// <summary>
    /// Extracts every encoded video frame sample in presentation order.
    /// </summary>
    public List<byte[]> ReadAllSamples()
    {
        var result = new List<byte[]>(_sampleLocations.Count);
        foreach (var (offset, size) in _sampleLocations)
        {
            if (offset < 0 || size < 0 || offset > _data.Length || size > _data.Length - offset)
                throw new InvalidDataException($"MP4 sample span [{offset}..{offset + size}) exceeds file size ({_data.Length}).");

            byte[] sample = new byte[size];
            Buffer.BlockCopy(_data, (int)offset, sample, 0, size);
            result.Add(sample);
        }
        return result;
    }

    /// <summary>
    /// Decodes all MJPEG (<c>mp4v</c>/<c>jpeg</c>) samples via pure-C# <see cref="JpegDecoder"/> into 24-bit RGB frames.
    /// </summary>
    public List<byte[]> DecodeAllMjpegFrames()
    {
        var samples = ReadAllSamples();
        var frames = new List<byte[]>(samples.Count);
        foreach (byte[] sample in samples)
        {
            var (rgb, _, _) = JpegDecoder.Decode(sample);
            frames.Add(rgb);
        }
        return frames;
    }

    private void Parse()
    {
        var stszSizes = new List<int>();
        var stcoOffsets = new List<long>();
        var stscEntries = new List<(uint FirstChunk, uint SamplesPerChunk)>();
        uint sampleDelta = 0;

        long pos = 0;
        while (pos + 8 <= _data.Length)
        {
            if (!TryReadBoxHeader(pos, _data.Length, out string type, out long boxStart, out long payloadStart, out long boxEnd))
                break;

            _topLevelBoxes.Add(type);

            if (type == "ftyp" && payloadStart + 4 <= boxEnd)
            {
                MajorBrand = Encoding.ASCII.GetString(_data, (int)payloadStart, 4);
            }
            else if (type == "moov")
            {
                ParseContainer(payloadStart, boxEnd, stszSizes, stcoOffsets, stscEntries, ref sampleDelta, depth: 0);
            }
            else if (type == "moof")
            {
                IsFragmented = true;
                FragmentCount++;
                ParseMoof(boxStart, payloadStart, boxEnd);
            }

            pos = boxEnd;
        }

        if (!IsFragmented && stszSizes.Count > 0 && stcoOffsets.Count > 0)
        {
            // Expand stsc + stco + stsz into exact per-sample byte offsets
            int sampleIdx = 0;
            for (int chunkIdx = 0; chunkIdx < stcoOffsets.Count && sampleIdx < stszSizes.Count; chunkIdx++)
            {
                uint chunkNum1Based = (uint)(chunkIdx + 1);
                uint countInChunk = (uint)stszSizes.Count;
                for (int e = stscEntries.Count - 1; e >= 0; e--)
                {
                    if (stscEntries[e].FirstChunk <= chunkNum1Based)
                    {
                        countInChunk = stscEntries[e].SamplesPerChunk;
                        break;
                    }
                }

                long curOff = stcoOffsets[chunkIdx];
                for (uint k = 0; k < countInChunk && sampleIdx < stszSizes.Count; k++)
                {
                    int sz = stszSizes[sampleIdx++];
                    _sampleLocations.Add((curOff, sz));
                    curOff += sz;
                }
            }
        }

        if (Timescale > 0 && sampleDelta > 0)
        {
            Fps = Math.Max(1, (int)Math.Round((double)Timescale / sampleDelta));
        }
    }

    private const int MaxBoxDepth = 32;
    private const uint MaxSampleCount = 10_000_000u;

    private void ParseContainer(
        long start, long end,
        List<int> stszSizes, List<long> stcoOffsets,
        List<(uint FirstChunk, uint SamplesPerChunk)> stscEntries,
        ref uint sampleDelta,
        int depth)
    {
        if (depth > MaxBoxDepth)
            throw new InvalidDataException($"MP4 container nesting exceeds maximum depth ({MaxBoxDepth}).");

        long pos = start;
        while (pos + 8 <= end)
        {
            if (!TryReadBoxHeader(pos, end, out string type, out _, out long pStart, out long boxEnd))
                break;

            switch (type)
            {
                case "trak":
                case "mdia":
                case "minf":
                case "stbl":
                case "mvex":
                    if (type == "mvex") IsFragmented = true;
                    ParseContainer(pStart, boxEnd, stszSizes, stcoOffsets, stscEntries, ref sampleDelta, depth + 1);
                    break;
                case "mdhd":
                    if (pStart + 20 <= boxEnd)
                    {
                        byte ver = _data[pStart];
                        if (ver == 0 && pStart + 24 <= boxEnd)
                        {
                            Timescale = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 12, 4));
                            Duration = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 16, 4));
                        }
                    }
                    break;
                case "trex":
                    if (pStart + 24 <= boxEnd)
                    {
                        uint defDelta = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 12, 4));
                        if (defDelta > 0) sampleDelta = defDelta;
                    }
                    break;
                case "stsd":
                    ParseStsd(pStart, boxEnd);
                    break;
                case "stts":
                    if (pStart + 16 <= boxEnd)
                    {
                        uint cnt = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 4, 4));
                        if (cnt > 0 && pStart + 16 <= boxEnd)
                            sampleDelta = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 12, 4));
                    }
                    break;
                case "stsc":
                    if (pStart + 8 <= boxEnd)
                    {
                        uint cnt = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 4, 4));
                        long p = pStart + 8;
                        for (uint i = 0; i < cnt && p + 12 <= boxEnd; i++, p += 12)
                        {
                            uint first = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)p, 4));
                            uint spc = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)p + 4, 4));
                            stscEntries.Add((first, spc));
                        }
                    }
                    break;
                case "stsz":
                    if (pStart + 12 <= boxEnd)
                    {
                        uint uniform = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 4, 4));
                        uint cnt = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 8, 4));
                        if (cnt > MaxSampleCount)
                            throw new InvalidDataException($"MP4 stsz sample count {cnt} exceeds limit ({MaxSampleCount}).");
                        if (uniform > 0)
                        {
                            if (uniform > _data.Length)
                                throw new InvalidDataException($"MP4 stsz uniform sample size {uniform} exceeds file size ({_data.Length}).");
                            if ((long)uniform * cnt > (long)_data.Length * 4L)
                                throw new InvalidDataException("MP4 stsz uniform sample table exceeds plausible file bounds.");
                            for (uint i = 0; i < cnt; i++) stszSizes.Add((int)uniform);
                        }
                        else
                        {
                            long p = pStart + 12;
                            for (uint i = 0; i < cnt && p + 4 <= boxEnd; i++, p += 4)
                                stszSizes.Add((int)BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)p, 4)));
                        }
                    }
                    break;
                case "stco":
                    if (pStart + 8 <= boxEnd)
                    {
                        uint cnt = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 4, 4));
                        long p = pStart + 8;
                        for (uint i = 0; i < cnt && p + 4 <= boxEnd; i++, p += 4)
                            stcoOffsets.Add(BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)p, 4)));
                    }
                    break;
                case "co64":
                    if (pStart + 8 <= boxEnd)
                    {
                        uint cnt = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 4, 4));
                        long p = pStart + 8;
                        for (uint i = 0; i < cnt && p + 8 <= boxEnd; i++, p += 8)
                            stcoOffsets.Add((long)BinaryPrimitives.ReadUInt64BigEndian(_data.AsSpan((int)p, 8)));
                    }
                    break;
            }

            pos = boxEnd;
        }
    }

    private void ParseStsd(long pStart, long boxEnd)
    {
        if (pStart + 8 > boxEnd) return;
        uint entryCount = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pStart + 4, 4));
        if (entryCount == 0) return;

        long entryPos = pStart + 8;
        if (!TryReadBoxHeader(entryPos, boxEnd, out string codecFourCc, out _, out long epStart, out long epEnd))
            return;

        CodecFourCc = codecFourCc;
        // VisualSampleEntry: width @ +24 from payloadStart (+32 from boxStart), height @ +26
        if (epStart + 78 <= epEnd)
        {
            Width = BinaryPrimitives.ReadUInt16BigEndian(_data.AsSpan((int)epStart + 24, 2));
            Height = BinaryPrimitives.ReadUInt16BigEndian(_data.AsSpan((int)epStart + 26, 2));

            long childPos = epStart + 78;
            if (childPos + 8 <= epEnd &&
                TryReadBoxHeader(childPos, epEnd, out string cfgType, out long cfgStart, out _, out long cfgEnd))
            {
                CodecConfigBoxType = cfgType;
                CodecConfigBox = new byte[cfgEnd - cfgStart];
                Buffer.BlockCopy(_data, (int)cfgStart, CodecConfigBox, 0, CodecConfigBox.Length);
            }
        }
    }

    private void ParseMoof(long moofBoxStart, long pStart, long boxEnd)
    {
        long pos = pStart;
        while (pos + 8 <= boxEnd)
        {
            if (!TryReadBoxHeader(pos, boxEnd, out string type, out _, out long subStart, out long subEnd))
                break;

            if (type == "traf")
            {
                long tPos = subStart;
                while (tPos + 8 <= subEnd)
                {
                    if (!TryReadBoxHeader(tPos, subEnd, out string tType, out _, out long tpStart, out long tpEnd))
                        break;

                    if (tType == "trun" && tpStart + 8 <= tpEnd)
                    {
                        uint verFlags = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)tpStart, 4));
                        uint flags = verFlags & 0x00FFFFFFu;
                        uint sampleCount = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)tpStart + 4, 4));
                        if (sampleCount > MaxSampleCount)
                            throw new InvalidDataException($"MP4 trun sample count {sampleCount} exceeds limit ({MaxSampleCount}).");
                        long p = tpStart + 8;

                        int dataOffset = 0;
                        if ((flags & 0x000001u) != 0 && p + 4 <= tpEnd)
                        {
                            dataOffset = BinaryPrimitives.ReadInt32BigEndian(_data.AsSpan((int)p, 4));
                            p += 4;
                        }
                        if ((flags & 0x000004u) != 0) p += 4; // first_sample_flags

                        bool hasDur = (flags & 0x000100u) != 0;
                        bool hasSize = (flags & 0x000200u) != 0;
                        bool hasFlags = (flags & 0x000400u) != 0;
                        bool hasCto = (flags & 0x000800u) != 0;

                        long curSampleOff = moofBoxStart + dataOffset;
                        int entrySize = (hasDur ? 4 : 0) + (hasSize ? 4 : 0) + (hasFlags ? 4 : 0) + (hasCto ? 4 : 0);
                        for (uint i = 0; i < sampleCount; i++)
                        {
                            if (entrySize > 0 && p > tpEnd - entrySize)
                                break;
                            if (hasDur) p += 4;
                            int sz = 0;
                            if (hasSize)
                            {
                                uint szU = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)p, 4));
                                if (szU > int.MaxValue)
                                    throw new InvalidDataException($"MP4 trun sample size {szU} exceeds supported limit.");
                                sz = (int)szU;
                                p += 4;
                            }
                            if (hasFlags) p += 4;
                            if (hasCto) p += 4;

                            if (sz > 0)
                            {
                                if (curSampleOff < 0 || curSampleOff > _data.Length || sz > _data.Length - curSampleOff)
                                    throw new InvalidDataException("MP4 trun sample offset exceeds file bounds.");
                                _sampleLocations.Add((curSampleOff, sz));
                                curSampleOff += sz;
                            }
                        }
                    }

                    tPos = tpEnd;
                }
            }

            pos = subEnd;
        }
    }

    private bool TryReadBoxHeader(
        long pos, long limit, out string type, out long boxStart, out long payloadStart, out long boxEnd)
    {
        type = string.Empty;
        boxStart = pos;
        payloadStart = pos + 8;
        boxEnd = pos;

        if (pos + 8 > limit) return false;
        uint size32 = BinaryPrimitives.ReadUInt32BigEndian(_data.AsSpan((int)pos, 4));
        type = Encoding.ASCII.GetString(_data, (int)pos + 4, 4);

        long size;
        if (size32 == 1)
        {
            if (pos + 16 > limit) return false;
            size = (long)BinaryPrimitives.ReadUInt64BigEndian(_data.AsSpan((int)pos + 8, 8));
            payloadStart = pos + 16;
        }
        else if (size32 == 0)
        {
            size = limit - pos;
        }
        else
        {
            size = size32;
        }

        if (size < payloadStart - pos || size > limit - pos) return false;
        boxEnd = pos + size;
        return true;
    }
}
