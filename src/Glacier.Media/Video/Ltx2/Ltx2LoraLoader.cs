namespace Glacier.Media.Video.Ltx2;

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;

/// <summary>
/// Target linear projection inside a dual-stream LTX-2 transformer block for runtime LoRA hot-swapping.
/// </summary>
public enum Ltx2LoraTarget
{
    VAttn1Q, VAttn1K, VAttn1V, VAttn1O,
    VAttn2Q, VAttn2K, VAttn2V, VAttn2O,
    AAttn1Q, AAttn1K, AAttn1V, AAttn1O,
    AAttn2Q, AAttn2K, AAttn2V, AAttn2O,
    A2VQ, A2VK, A2VV, A2VO,
    V2AQ, V2AK, V2AV, V2AO,
    VFf0, VFf2,
    AFf0, AFf2,
}

/// <summary>
/// Low-rank additive adapter pair <c>ΔW = (alpha / rank) * (Up @ Down)</c> where
/// <c>Down</c> has shape <c>[Rank, Cols]</c> and <c>Up</c> has shape <c>[Rows, Rank]</c>.
/// </summary>
public sealed class Ltx2LoraMatrixPair
{
    public float[] Down { get; }
    public float[] Up { get; }
    public int Rows { get; }
    public int Cols { get; }
    public int Rank { get; }
    public float Scale { get; }

    public Ltx2LoraMatrixPair(float[] down, float[] up, int rows, int cols, int rank, float scale = 1.0f)
    {
        ArgumentNullException.ThrowIfNull(down);
        ArgumentNullException.ThrowIfNull(up);
        if (rows <= 0 || cols <= 0 || rank <= 0)
            throw new ArgumentOutOfRangeException(nameof(rank), "LoRA dimensions must be positive.");
        if (down.Length != checked(rank * cols))
            throw new ArgumentException($"LoRA Down length {down.Length} does not match [rank={rank}, cols={cols}].", nameof(down));
        if (up.Length != checked(rows * rank))
            throw new ArgumentException($"LoRA Up length {up.Length} does not match [rows={rows}, rank={rank}].", nameof(up));

        Down = down;
        Up = up;
        Rows = rows;
        Cols = cols;
        Rank = rank;
        Scale = scale;
    }

    /// <summary>
    /// Computes <c>y += (strength * Scale) * (x @ Down^T @ Up^T)</c> using SIMD <see cref="Vector{T}"/>
    /// without modifying or re-quantizing base model weights.
    /// </summary>
    public void ApplyDelta(ReadOnlySpan<float> x, Span<float> y, int batch, float strength, float[]? scratchHidden = null)
    {
        float coeff = strength * Scale;
        if (batch <= 0 || MathF.Abs(coeff) < 1e-8f)
            return;
        if (x.Length < checked(batch * Cols))
            throw new ArgumentException("Input span too small for LoRA ApplyDelta.", nameof(x));
        if (y.Length < checked(batch * Rows))
            throw new ArgumentException("Output span too small for LoRA ApplyDelta.", nameof(y));

        int hiddenLen = checked(batch * Rank);
        float[] hArr = scratchHidden != null && scratchHidden.Length >= hiddenLen
            ? scratchHidden
            : new float[hiddenLen];
        Span<float> h = hArr.AsSpan(0, hiddenLen);

        // h[b, r] = dot(x[b, :], Down[r, :])
        for (int b = 0; b < batch; b++)
        {
            ReadOnlySpan<float> xRow = x.Slice(b * Cols, Cols);
            int hBase = b * Rank;
            for (int r = 0; r < Rank; r++)
            {
                h[hBase + r] = DotSimd(xRow, Down.AsSpan(r * Cols, Cols));
            }
        }

        // y[b, o] += coeff * dot(h[b, :], Up[o, :])
        for (int b = 0; b < batch; b++)
        {
            ReadOnlySpan<float> hRow = h.Slice(b * Rank, Rank);
            Span<float> yRow = y.Slice(b * Rows, Rows);
            for (int o = 0; o < Rows; o++)
            {
                yRow[o] += coeff * DotSimd(hRow, Up.AsSpan(o * Rank, Rank));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int i = 0;
        int len = a.Length;
        float sum = 0f;
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            int vecLen = Vector<float>.Count;
            Vector<float> acc = Vector<float>.Zero;
            for (; i <= len - vecLen; i += vecLen)
                acc += new Vector<float>(a.Slice(i, vecLen)) * new Vector<float>(b.Slice(i, vecLen));
            sum = Vector.Sum(acc);
        }
        for (; i < len; i++)
            sum += a[i] * b[i];
        return sum;
    }
}

/// <summary>
/// Native AOT-safe runtime LoRA adapter collection for hot-swapping style/motion LoRAs
/// directly on top of quantized <c>.ltx2q4k</c> LTX-2 base weights.
/// </summary>
public sealed class Ltx2LoraWeights
{
    private readonly Dictionary<(int Layer, Ltx2LoraTarget Target), Ltx2LoraMatrixPair> _entries;

    public string? SourcePath { get; }
    public int Count => _entries.Count;
    public long TotalParameters { get; }

    public Ltx2LoraWeights(
        Dictionary<(int Layer, Ltx2LoraTarget Target), Ltx2LoraMatrixPair> entries,
        string? sourcePath = null)
    {
        ArgumentNullException.ThrowIfNull(entries);
        _entries = entries;
        SourcePath = sourcePath;
        long total = 0;
        foreach (var pair in entries.Values)
            total += pair.Down.LongLength + pair.Up.LongLength;
        TotalParameters = total;
    }

    public bool TryGet(int layer, Ltx2LoraTarget target, out Ltx2LoraMatrixPair pair) =>
        _entries.TryGetValue((layer, target), out pair!);

    public bool HasAnyForLayer(int layer)
    {
        foreach (var key in _entries.Keys)
            if (key.Layer == layer) return true;
        return false;
    }

    /// <summary>
    /// Loads a Hugging Face / Diffusers / Kohya / Glacier <c>.safetensors</c> LoRA checkpoint
    /// (supporting <c>lora_A/lora_B</c> and <c>lora_down/lora_up</c> naming, optional <c>.alpha</c>,
    /// and <c>F32</c>/<c>F16</c>/<c>BF16</c> tensors). Zero reflection, 100% Native AOT compatible.
    /// </summary>
    public static Ltx2LoraWeights LoadFromSafetensors(string path, float defaultAlphaScale = 1.0f)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path))
            throw new FileNotFoundException($"LTX-2 LoRA safetensors file not found: '{path}'.", path);

        using var store = ShardedSafetensorsStore.Open(path);
        var downs = new Dictionary<(int Layer, Ltx2LoraTarget Target), (string Key, int Rank, int Cols)>();
        var ups = new Dictionary<(int Layer, Ltx2LoraTarget Target), (string Key, int Rows, int Rank)>();
        var alphas = new Dictionary<(int Layer, Ltx2LoraTarget Target), float>();

        foreach (string name in store.TensorNames)
        {
            if (TryParseLoraTensorName(name, out int layer, out Ltx2LoraTarget target, out LoraPart part))
            {
                var info = store.GetTensorInfo(name);
                if (part == LoraPart.Down && info.Shape.Length == 2)
                {
                    downs[(layer, target)] = (name, (int)info.Shape[0], (int)info.Shape[1]);
                }
                else if (part == LoraPart.Up && info.Shape.Length == 2)
                {
                    ups[(layer, target)] = (name, (int)info.Shape[0], (int)info.Shape[1]);
                }
                else if (part == LoraPart.Alpha)
                {
                    float[] a = store.ReadAsFloat32Array(name);
                    if (a.Length > 0 && float.IsFinite(a[0]) && a[0] > 0f)
                        alphas[(layer, target)] = a[0];
                }
            }
        }

        var entries = new Dictionary<(int Layer, Ltx2LoraTarget Target), Ltx2LoraMatrixPair>();
        foreach (var (key, dInfo) in downs)
        {
            if (!ups.TryGetValue(key, out var uInfo))
                continue;
            if (dInfo.Rank != uInfo.Rank || dInfo.Rank <= 0)
                throw new InvalidDataException($"LoRA rank mismatch for layer {key.Layer} {key.Target}: Down rank={dInfo.Rank}, Up rank={uInfo.Rank}.");

            float[] down = store.ReadAsFloat32Array(dInfo.Key);
            float[] up = store.ReadAsFloat32Array(uInfo.Key);
            float scale = alphas.TryGetValue(key, out float alpha)
                ? alpha / dInfo.Rank
                : defaultAlphaScale;

            entries[key] = new Ltx2LoraMatrixPair(down, up, uInfo.Rows, dInfo.Cols, dInfo.Rank, scale);
        }

        return new Ltx2LoraWeights(entries, path);
    }

    private enum LoraPart { Down, Up, Alpha }

    private static bool TryParseLoraTensorName(string rawName, out int layer, out Ltx2LoraTarget target, out LoraPart part)
    {
        layer = -1;
        target = default;
        part = default;

        ReadOnlySpan<char> s = rawName.AsSpan();
        // Strip common prefixes
        ReadOnlySpan<string> prefixes =
        [
            "diffusion_model.",
            "model.diffusion_model.",
            "transformer.",
            "model.",
        ];
        foreach (string p in prefixes)
        {
            if (s.StartsWith(p, StringComparison.Ordinal))
            {
                s = s[p.Length..];
                break;
            }
        }

        const string blkPrefix = "transformer_blocks.";
        if (!s.StartsWith(blkPrefix, StringComparison.Ordinal))
            return false;
        s = s[blkPrefix.Length..];

        int dot = s.IndexOf('.');
        if (dot <= 0 || !int.TryParse(s[..dot], out layer) || layer < 0)
            return false;
        s = s[(dot + 1)..];

        if (s.EndsWith(".lora_A.weight", StringComparison.Ordinal))
        {
            part = LoraPart.Down;
            s = s[..^".lora_A.weight".Length];
        }
        else if (s.EndsWith(".lora_A.default.weight", StringComparison.Ordinal))
        {
            part = LoraPart.Down;
            s = s[..^".lora_A.default.weight".Length];
        }
        else if (s.EndsWith(".lora_down.weight", StringComparison.Ordinal))
        {
            part = LoraPart.Down;
            s = s[..^".lora_down.weight".Length];
        }
        else if (s.EndsWith(".lora_B.weight", StringComparison.Ordinal))
        {
            part = LoraPart.Up;
            s = s[..^".lora_B.weight".Length];
        }
        else if (s.EndsWith(".lora_B.default.weight", StringComparison.Ordinal))
        {
            part = LoraPart.Up;
            s = s[..^".lora_B.default.weight".Length];
        }
        else if (s.EndsWith(".lora_up.weight", StringComparison.Ordinal))
        {
            part = LoraPart.Up;
            s = s[..^".lora_up.weight".Length];
        }
        else if (s.EndsWith(".alpha", StringComparison.Ordinal))
        {
            part = LoraPart.Alpha;
            s = s[..^".alpha".Length];
        }
        else
        {
            return false;
        }

        return s switch
        {
            "attn1.to_q" => SetTarget(Ltx2LoraTarget.VAttn1Q, out target),
            "attn1.to_k" => SetTarget(Ltx2LoraTarget.VAttn1K, out target),
            "attn1.to_v" => SetTarget(Ltx2LoraTarget.VAttn1V, out target),
            "attn1.to_out.0" => SetTarget(Ltx2LoraTarget.VAttn1O, out target),
            "attn2.to_q" => SetTarget(Ltx2LoraTarget.VAttn2Q, out target),
            "attn2.to_k" => SetTarget(Ltx2LoraTarget.VAttn2K, out target),
            "attn2.to_v" => SetTarget(Ltx2LoraTarget.VAttn2V, out target),
            "attn2.to_out.0" => SetTarget(Ltx2LoraTarget.VAttn2O, out target),
            "audio_attn1.to_q" => SetTarget(Ltx2LoraTarget.AAttn1Q, out target),
            "audio_attn1.to_k" => SetTarget(Ltx2LoraTarget.AAttn1K, out target),
            "audio_attn1.to_v" => SetTarget(Ltx2LoraTarget.AAttn1V, out target),
            "audio_attn1.to_out.0" => SetTarget(Ltx2LoraTarget.AAttn1O, out target),
            "audio_attn2.to_q" => SetTarget(Ltx2LoraTarget.AAttn2Q, out target),
            "audio_attn2.to_k" => SetTarget(Ltx2LoraTarget.AAttn2K, out target),
            "audio_attn2.to_v" => SetTarget(Ltx2LoraTarget.AAttn2V, out target),
            "audio_attn2.to_out.0" => SetTarget(Ltx2LoraTarget.AAttn2O, out target),
            "audio_to_video_attn.to_q" => SetTarget(Ltx2LoraTarget.A2VQ, out target),
            "audio_to_video_attn.to_k" => SetTarget(Ltx2LoraTarget.A2VK, out target),
            "audio_to_video_attn.to_v" => SetTarget(Ltx2LoraTarget.A2VV, out target),
            "audio_to_video_attn.to_out.0" => SetTarget(Ltx2LoraTarget.A2VO, out target),
            "video_to_audio_attn.to_q" => SetTarget(Ltx2LoraTarget.V2AQ, out target),
            "video_to_audio_attn.to_k" => SetTarget(Ltx2LoraTarget.V2AK, out target),
            "video_to_audio_attn.to_v" => SetTarget(Ltx2LoraTarget.V2AV, out target),
            "video_to_audio_attn.to_out.0" => SetTarget(Ltx2LoraTarget.V2AO, out target),
            "ff.net.0.proj" => SetTarget(Ltx2LoraTarget.VFf0, out target),
            "ff.net.2" => SetTarget(Ltx2LoraTarget.VFf2, out target),
            "audio_ff.net.0.proj" => SetTarget(Ltx2LoraTarget.AFf0, out target),
            "audio_ff.net.2" => SetTarget(Ltx2LoraTarget.AFf2, out target),
            _ => false,
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool SetTarget(Ltx2LoraTarget t, out Ltx2LoraTarget target)
    {
        target = t;
        return true;
    }
}
