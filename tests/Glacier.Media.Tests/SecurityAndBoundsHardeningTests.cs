using System.Buffers.Binary;
using System.Text;
using Glacier.Media.Audio.Dsp;
using Glacier.Media.Audio.Kitten;
using Glacier.Media.Audio.Whisper;
using Glacier.Media.Video;
using Xunit;

namespace Glacier.Media.Tests;

public class SecurityAndBoundsHardeningTests
{
    [Fact]
    public void KittenTextPreprocess_LongMinValue_DoesNotStackOverflow()
    {
        string words = KittenTextPreprocess.NumberToWords(long.MinValue);
        Assert.StartsWith("negative nine quintillion", words);

        string ordinal = KittenTextPreprocess.OrdinalToWords(long.MinValue);
        Assert.StartsWith("negative nine quintillion", ordinal);
    }

    [Fact]
    public void VideoFrameSampler_SingleKeyframe_ReturnsIndexZero()
    {
        int[] indices = VideoFrameSampler.SampleUniformIndices(10, 1);
        Assert.Equal([0], indices);
    }

    [Fact]
    public void WhisperTokenizer_ExcessiveTokenId_ThrowsInvalidDataException()
    {
        string json = """{"model":{"vocab":{"a":2000000}}}""";
        Assert.Throws<InvalidDataException>(() => WhisperTokenizer.FromJson(json, new WhisperConfig()));
    }

    [Fact]
    public void Y4mReader_ExcessiveDimensions_ThrowsInvalidDataException()
    {
        byte[] header = Encoding.ASCII.GetBytes("YUV4MPEG2 W65535 H65535 F30:1 C420\n");
        using var ms = new MemoryStream(header);
        Assert.Throws<InvalidDataException>(() => new Y4mReader(ms));
    }

    [Fact]
    public void Mp4Reader_UniformStszBomb_ThrowsInvalidDataException()
    {
        // ftyp + moov(stsz with uniform=1024, count=100_000_000)
        byte[] mp4 = new byte[8 + 8 + 20];
        // moov box (size = 36)
        BinaryPrimitives.WriteUInt32BigEndian(mp4.AsSpan(0, 4), (uint)mp4.Length);
        Encoding.ASCII.GetBytes("moov", mp4.AsSpan(4, 4));
        // stsz box inside moov (size = 28)
        BinaryPrimitives.WriteUInt32BigEndian(mp4.AsSpan(8, 4), 28u);
        Encoding.ASCII.GetBytes("stsz", mp4.AsSpan(12, 4));
        BinaryPrimitives.WriteUInt32BigEndian(mp4.AsSpan(16, 4), 0u); // version/flags
        BinaryPrimitives.WriteUInt32BigEndian(mp4.AsSpan(20, 4), 1024u); // uniform size
        BinaryPrimitives.WriteUInt32BigEndian(mp4.AsSpan(24, 4), 100_000_000u); // count bomb

        Assert.Throws<InvalidDataException>(() => Mp4Reader.Parse(mp4));
    }

    [Fact]
    public void Mp4Reader_DeeplyNestedBoxes_ThrowsInvalidDataException()
    {
        const int depth = 40;
        byte[] mp4 = new byte[depth * 8];
        for (int i = 0; i < depth; i++)
        {
            int off = i * 8;
            int rem = mp4.Length - off;
            BinaryPrimitives.WriteUInt32BigEndian(mp4.AsSpan(off, 4), (uint)rem);
            string tag = i == 0 ? "moov" : "trak";
            Encoding.ASCII.GetBytes(tag, mp4.AsSpan(off + 4, 4));
        }

        Assert.Throws<InvalidDataException>(() => Mp4Reader.Parse(mp4));
    }

    [Fact]
    public void KittenTensorOps_ShortSpans_ThrowArgumentException()
    {
        float[] a = [1f, 2f, 3f, 4f];
        float[] shortArr = [1f];
        Assert.Throws<ArgumentException>(() => KittenTensorOps.Dot(a, shortArr));
        Assert.Throws<ArgumentException>(() => KittenTensorOps.Linear(shortArr, a, [], new float[2], inFeatures: 2, outFeatures: 2));
        Assert.Throws<ArgumentException>(() => KittenTensorOps.BatchLinear(shortArr, a, [], new float[4], seqLen: 2, inFeatures: 2, outFeatures: 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => KittenTensorOps.Conv1D(a, a, [], a, inChannels: 1, outChannels: 1, length: 4, kernelSize: 3, stride: 0));
    }

    [Fact]
    public void SimdAudioMath_SnakeInPlace_ShortSpans_ThrowArgumentException()
    {
        float[] x = new float[4];
        float[] alpha = [1f];
        Assert.Throws<ArgumentException>(() => SimdAudioMath.SnakeInPlace(x, alpha, channels: 2, time: 2));
        Assert.Throws<ArgumentException>(() => SimdAudioMath.SnakeInPlace(new float[2], [1f, 1f], channels: 2, time: 2));
    }

    [Fact]
    public void SpatialTileBlender_OutOfBounds_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            SpatialTileBlender.AccumulatePlanarFloatTile(new float[12], tileY: 3, tileX: 0, tileH: 2, tileW: 2, 0, 0, 0, 0, new float[48], new float[16], canvasH: 4, canvasW: 4));
        Assert.Throws<ArgumentException>(() =>
            SpatialTileBlender.FinalizePlanarFloatToRgb24(new float[3], new float[4], new byte[12], canvasH: 2, canvasW: 2));
    }

    [Fact]
    public void PngFilterPrimitives_NegativeBytesPerPixel_Throws()
    {
        byte[] row = [1, 2, 3, 4];
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            PngFilterPrimitives.SelectAndApplyBestFilter(row, [], -1, new byte[5], new byte[16]));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            PngFilterPrimitives.UnfilterScanline(1, row, [], new byte[4], -1));
    }

    [Fact]
    public void MediaKernels_ShortRowBuffers_Throw()
    {
        Assert.Throws<ArgumentException>(() =>
            MediaKernels.ConvertRgbToBgrRow(new byte[3], new byte[12], width: 4, rowStride: 12));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            MediaKernels.ConvertRgbToBgrRow(new byte[12], new byte[4], width: 4, rowStride: 4));
    }
}
