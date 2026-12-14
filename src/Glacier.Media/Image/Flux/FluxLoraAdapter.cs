namespace Glacier.Media.Image.Flux;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using Glacier.Inference.Format;

/// <summary>
/// Single decoupled low-rank adaptation pair <c>(A_down [Rank, InDim], B_up [OutDim, Rank])</c>
/// targeting a canonical FLUX.1 linear projection (or an output slice inside a fused QKV/MLP projection).
/// </summary>
public sealed class FluxLoraLayer
{
    private readonly float[] _downWeight; // [Rank, InDim] row-major
    private readonly float[] _upWeight;   // [OutDim, Rank] row-major

    /// <summary>Canonical FLUX GGUF projection key (e.g., <c>double_blocks.0.img_attn.qkv</c>, <c>single_blocks.0.linear1</c>).</summary>
    public string TargetKey { get; }

    /// <summary>Original tensor prefix as stored in the source Safetensors file.</summary>
    public string SourcePrefix { get; }

    public int Rank { get; }
    public int InDim { get; }
    public int OutDim { get; }

    /// <summary>
    /// Output channel offset inside a fused projection (0 for full projections,
    /// <c>0 / OutDim / 2*OutDim</c> for split Diffusers Q/K/V into fused QKV, or <c>3*InDim</c> for <c>proj_mlp</c>).
    /// </summary>
    public int OutOffset { get; }

    public float Alpha { get; }

    /// <summary>Intrinsic LoRA scale factor <c>Alpha / Rank</c> before dynamic stack strength multiplication.</summary>
    public float BaseScale => Alpha / Rank;

    public ReadOnlyMemory<float> DownWeight => _downWeight;
    public ReadOnlyMemory<float> UpWeight => _upWeight;

    internal float[] DownWeightArray => _downWeight;
    internal float[] UpWeightArray => _upWeight;

    public FluxLoraLayer(
        string targetKey,
        string sourcePrefix,
        int rank,
        int inDim,
        int outDim,
        int outOffset,
        float alpha,
        float[] downWeightRowMajor,
        float[] upWeightRowMajor)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(targetKey);
        ArgumentNullException.ThrowIfNull(sourcePrefix);
        ArgumentNullException.ThrowIfNull(downWeightRowMajor);
        ArgumentNullException.ThrowIfNull(upWeightRowMajor);
        if (rank <= 0) throw new ArgumentOutOfRangeException(nameof(rank));
        if (inDim <= 0) throw new ArgumentOutOfRangeException(nameof(inDim));
        if (outDim <= 0) throw new ArgumentOutOfRangeException(nameof(outDim));
        if (outOffset < 0) throw new ArgumentOutOfRangeException(nameof(outOffset));
        if (!float.IsFinite(alpha)) throw new ArgumentOutOfRangeException(nameof(alpha));
        if (downWeightRowMajor.Length != checked(rank * inDim))
            throw new ArgumentException($"downWeight length ({downWeightRowMajor.Length}) != rank * inDim ({rank * inDim}).", nameof(downWeightRowMajor));
        if (upWeightRowMajor.Length != checked(outDim * rank))
            throw new ArgumentException($"upWeight length ({upWeightRowMajor.Length}) != outDim * rank ({outDim * rank}).", nameof(upWeightRowMajor));

        TargetKey = targetKey;
        SourcePrefix = sourcePrefix;
        Rank = rank;
        InDim = inDim;
        OutDim = outDim;
        OutOffset = outOffset;
        Alpha = alpha;
        _downWeight = downWeightRowMajor;
        _upWeight = upWeightRowMajor;
    }
}

/// <summary>
/// Pure-C# .NET 10 NativeAOT FLUX.1 LoRA adapter loader supporting official <c>.safetensors</c> weights
/// across Kohya (<c>lora_down</c>/<c>lora_up</c>/<c>alpha</c>), Diffusers/PEFT (<c>lora_A</c>/<c>lora_B</c>),
/// and BFL/ComfyUI naming conventions in <c>F32</c>, <c>F16</c>, and <c>BF16</c> precision.
/// </summary>
public sealed unsafe partial class FluxLoraAdapter : IDisposable
{
    private static readonly string[] DownSuffixes =
    [
        ".lora_down.weight",
        ".lora_A.weight",
        ".lora_A.default.weight",
        ".lora.down.weight"
    ];

    private static readonly string[] UpSuffixes =
    [
        ".lora_up.weight",
        ".lora_B.weight",
        ".lora_B.default.weight",
        ".lora.up.weight"
    ];

    private static readonly string[] WrapperPrefixes =
    [
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "unet."
    ];

    [GeneratedRegex(@"^double_blocks_(\d+)_(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex KohyaDoubleBlockRegex();

    [GeneratedRegex(@"^single_blocks_(\d+)_(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex KohyaSingleBlockRegex();

    [GeneratedRegex(@"^transformer_blocks_(\d+)_(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex KohyaDiffusersDoubleRegex();

    [GeneratedRegex(@"^single_transformer_blocks_(\d+)_(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex KohyaDiffusersSingleRegex();

    [GeneratedRegex(@"^transformer_blocks\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex DiffusersDoubleRegex();

    [GeneratedRegex(@"^single_transformer_blocks\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex DiffusersSingleRegex();

    private readonly FluxLoraLayer[] _layers;
    private readonly Dictionary<string, FluxLoraLayer[]> _byTarget;
    private bool _disposed;

    public string Name { get; }
    public IReadOnlyList<FluxLoraLayer> Layers => _layers;
    public int LayerCount => _layers.Length;
    public IReadOnlyCollection<string> TargetKeys => _byTarget.Keys;

    private FluxLoraAdapter(string name, FluxLoraLayer[] layers)
    {
        Name = name;
        _layers = layers;

        var grouped = new Dictionary<string, List<FluxLoraLayer>>(StringComparer.Ordinal);
        foreach (FluxLoraLayer layer in layers)
        {
            if (!grouped.TryGetValue(layer.TargetKey, out var list))
            {
                list = new List<FluxLoraLayer>(3);
                grouped[layer.TargetKey] = list;
            }
            list.Add(layer);
        }

        _byTarget = new Dictionary<string, FluxLoraLayer[]>(grouped.Count, StringComparer.Ordinal);
        foreach (var kvp in grouped)
        {
            _byTarget[kvp.Key] = kvp.Value.ToArray();
        }
    }

    /// <summary>Loads a FLUX.1 LoRA adapter from a Hugging Face / Kohya / BFL <c>.safetensors</c> file.</summary>
    public static FluxLoraAdapter Open(string safetensorsPath, string? name = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        using var st = SafetensorsFile.Open(safetensorsPath);
        string adapterName = string.IsNullOrWhiteSpace(name)
            ? Path.GetFileNameWithoutExtension(safetensorsPath)
            : name;
        return FromSafetensors(st, adapterName);
    }

    /// <summary>Parses a FLUX.1 LoRA adapter from an already-opened <see cref="SafetensorsFile"/>.</summary>
    public static FluxLoraAdapter FromSafetensors(SafetensorsFile safetensors, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(safetensors);
        string adapterName = string.IsNullOrWhiteSpace(name)
            ? Path.GetFileNameWithoutExtension(safetensors.FilePath)
            : name;

        var downs = new Dictionary<string, SafetensorsTensorInfo>(StringComparer.Ordinal);
        var ups = new Dictionary<string, SafetensorsTensorInfo>(StringComparer.Ordinal);
        var alphas = new Dictionary<string, SafetensorsTensorInfo>(StringComparer.Ordinal);

        foreach (var kvp in safetensors.Tensors)
        {
            string key = kvp.Key;
            SafetensorsTensorInfo info = kvp.Value;

            if (TryStripAnySuffix(key, DownSuffixes, out string prefix))
            {
                downs[prefix] = info;
                continue;
            }
            if (TryStripAnySuffix(key, UpSuffixes, out prefix))
            {
                ups[prefix] = info;
                continue;
            }
            if (key.EndsWith(".alpha", StringComparison.Ordinal))
            {
                alphas[key[..^".alpha".Length]] = info;
            }
            else if (key.EndsWith(".lora_alpha", StringComparison.Ordinal))
            {
                alphas[key[..^".lora_alpha".Length]] = info;
            }
        }

        var layers = new List<FluxLoraLayer>(downs.Count);
        foreach (var kvp in downs)
        {
            string prefix = kvp.Key;
            if (!ups.TryGetValue(prefix, out SafetensorsTensorInfo? upInfo))
                continue;

            SafetensorsTensorInfo downInfo = kvp.Value;
            if (downInfo.Shape.Length != 2 || upInfo.Shape.Length != 2)
            {
                throw new InvalidDataException(
                    $"FLUX LoRA pair '{prefix}' must have 2D tensors [rank, inDim] and [outDim, rank], got ranks {downInfo.Shape.Length} and {upInfo.Shape.Length}.");
            }

            int rank = checked((int)downInfo.Shape[0]);
            int inDim = checked((int)downInfo.Shape[1]);
            int outDim = checked((int)upInfo.Shape[0]);
            int upRank = checked((int)upInfo.Shape[1]);

            if (rank <= 0 || upRank != rank)
            {
                throw new InvalidDataException(
                    $"FLUX LoRA pair '{prefix}' rank mismatch: down=[{rank}, {inDim}], up=[{outDim}, {upRank}].");
            }

            float alpha = rank;
            if (alphas.TryGetValue(prefix, out SafetensorsTensorInfo? alphaInfo))
            {
                alpha = DecodeScalar(safetensors, alphaInfo);
            }

            float[] downData = DecodeToFloatArray(safetensors, downInfo);
            float[] upData = DecodeToFloatArray(safetensors, upInfo);

            var (canonicalKey, outOffset) = NormalizeTargetKey(prefix, inDim, outDim);
            layers.Add(new FluxLoraLayer(
                targetKey: canonicalKey,
                sourcePrefix: prefix,
                rank: rank,
                inDim: inDim,
                outDim: outDim,
                outOffset: outOffset,
                alpha: alpha,
                downWeightRowMajor: downData,
                upWeightRowMajor: upData));
        }

        if (layers.Count == 0)
            throw new InvalidDataException($"No valid LoRA down/up weight pairs found in '{safetensors.FilePath}'.");

        layers.Sort(static (a, b) =>
        {
            int cmp = StringComparer.Ordinal.Compare(a.TargetKey, b.TargetKey);
            return cmp != 0 ? cmp : a.OutOffset.CompareTo(b.OutOffset);
        });

        return new FluxLoraAdapter(adapterName, layers.ToArray());
    }

    /// <summary>Creates an in-memory <see cref="FluxLoraAdapter"/> from explicit layers.</summary>
    public static FluxLoraAdapter CreateInMemory(string name, IReadOnlyList<FluxLoraLayer> layers)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(layers);
        if (layers.Count == 0)
            throw new ArgumentException("At least one FluxLoraLayer is required.", nameof(layers));

        var copy = new FluxLoraLayer[layers.Count];
        for (int i = 0; i < layers.Count; i++)
            copy[i] = layers[i] ?? throw new ArgumentNullException(nameof(layers));
        return new FluxLoraAdapter(name, copy);
    }

    public bool TryGetLayers(string targetKey, out IReadOnlyList<FluxLoraLayer> layers)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_byTarget.TryGetValue(targetKey, out FluxLoraLayer[]? arr))
        {
            layers = arr;
            return true;
        }
        layers = Array.Empty<FluxLoraLayer>();
        return false;
    }

    internal bool TryGetLayersArray(string targetKey, out FluxLoraLayer[] layers)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_byTarget.TryGetValue(targetKey, out FluxLoraLayer[]? arr))
        {
            layers = arr;
            return true;
        }
        layers = Array.Empty<FluxLoraLayer>();
        return false;
    }

    /// <summary>
    /// Maps Kohya, Diffusers/PEFT, and BFL/ComfyUI FLUX LoRA prefixes into canonical <see cref="FluxDiT"/>
    /// tensor target keys plus fused-projection output channel offsets.
    /// </summary>
    public static (string CanonicalKey, int OutOffset) NormalizeTargetKey(string rawPrefix, int inDim, int outDim)
    {
        string s = rawPrefix.Trim().TrimEnd('.');
        if (s.EndsWith(".weight", StringComparison.Ordinal))
            s = s[..^".weight".Length];

        bool stripped = true;
        while (stripped)
        {
            stripped = false;
            foreach (string w in WrapperPrefixes)
            {
                if (s.StartsWith(w, StringComparison.Ordinal))
                {
                    s = s[w.Length..];
                    stripped = true;
                    break;
                }
            }
        }

        // 1. Kohya / sd-scripts underscore prefixes
        if (s.StartsWith("lora_unet_", StringComparison.Ordinal))
            s = s["lora_unet_".Length..];
        else if (s.StartsWith("lora_transformer_", StringComparison.Ordinal))
            s = s["lora_transformer_".Length..];

        Match m = KohyaDoubleBlockRegex().Match(s);
        if (m.Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            string tail = m.Groups[2].Value;
            return tail switch
            {
                "img_attn_qkv" => ($"double_blocks.{idx}.img_attn.qkv", 0),
                "img_attn_proj" => ($"double_blocks.{idx}.img_attn.proj", 0),
                "txt_attn_qkv" => ($"double_blocks.{idx}.txt_attn.qkv", 0),
                "txt_attn_proj" => ($"double_blocks.{idx}.txt_attn.proj", 0),
                "img_mlp_0" => ($"double_blocks.{idx}.img_mlp.0", 0),
                "img_mlp_2" => ($"double_blocks.{idx}.img_mlp.2", 0),
                "txt_mlp_0" => ($"double_blocks.{idx}.txt_mlp.0", 0),
                "txt_mlp_2" => ($"double_blocks.{idx}.txt_mlp.2", 0),
                "img_mod_lin" => ($"double_blocks.{idx}.img_mod.lin", 0),
                "txt_mod_lin" => ($"double_blocks.{idx}.txt_mod.lin", 0),
                _ => ($"double_blocks.{idx}.{tail}", 0)
            };
        }

        m = KohyaSingleBlockRegex().Match(s);
        if (m.Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            string tail = m.Groups[2].Value;
            return tail switch
            {
                "linear1" => ($"single_blocks.{idx}.linear1", 0),
                "linear2" => ($"single_blocks.{idx}.linear2", 0),
                "modulation_lin" => ($"single_blocks.{idx}.modulation.lin", 0),
                _ => ($"single_blocks.{idx}.{tail}", 0)
            };
        }

        m = KohyaDiffusersDoubleRegex().Match(s);
        if (m.Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            return MapDiffusersDoubleTail(idx, m.Groups[2].Value.Replace('_', '.'), outDim);
        }

        m = KohyaDiffusersSingleRegex().Match(s);
        if (m.Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            return MapDiffusersSingleTail(idx, m.Groups[2].Value.Replace('_', '.'), inDim, outDim);
        }

        // 2. Hugging Face Diffusers / Ostris AI-Toolkit dot prefixes
        m = DiffusersDoubleRegex().Match(s);
        if (m.Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            return MapDiffusersDoubleTail(idx, m.Groups[2].Value, outDim);
        }

        m = DiffusersSingleRegex().Match(s);
        if (m.Success)
        {
            int idx = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            return MapDiffusersSingleTail(idx, m.Groups[2].Value, inDim, outDim);
        }

        // 3. Top-level prelude / final aliases or canonical BFL dot keys
        return s switch
        {
            "x_embedder" or "img_in" => ("img_in", 0),
            "context_embedder" or "txt_in" => ("txt_in", 0),
            "proj_out" or "final_layer_linear" or "final_layer.linear" => ("final_layer.linear", 0),
            _ => (s, 0)
        };
    }

    private static (string CanonicalKey, int OutOffset) MapDiffusersDoubleTail(int idx, string tail, int outDim)
    {
        return tail switch
        {
            "attn.to_q" or "attn.to.q" => ($"double_blocks.{idx}.img_attn.qkv", 0),
            "attn.to_k" or "attn.to.k" => ($"double_blocks.{idx}.img_attn.qkv", outDim),
            "attn.to_v" or "attn.to.v" => ($"double_blocks.{idx}.img_attn.qkv", outDim * 2),
            "attn.add_q_proj" or "attn.add.q.proj" => ($"double_blocks.{idx}.txt_attn.qkv", 0),
            "attn.add_k_proj" or "attn.add.k.proj" => ($"double_blocks.{idx}.txt_attn.qkv", outDim),
            "attn.add_v_proj" or "attn.add.v.proj" => ($"double_blocks.{idx}.txt_attn.qkv", outDim * 2),
            "attn.to_out.0" or "attn.to.out.0" => ($"double_blocks.{idx}.img_attn.proj", 0),
            "attn.to_add_out" or "attn.to.add.out" => ($"double_blocks.{idx}.txt_attn.proj", 0),
            "ff.net.0.proj" => ($"double_blocks.{idx}.img_mlp.0", 0),
            "ff.net.2" => ($"double_blocks.{idx}.img_mlp.2", 0),
            "ff_context.net.0.proj" or "ff.context.net.0.proj" => ($"double_blocks.{idx}.txt_mlp.0", 0),
            "ff_context.net.2" or "ff.context.net.2" => ($"double_blocks.{idx}.txt_mlp.2", 0),
            "norm1.linear" => ($"double_blocks.{idx}.img_mod.lin", 0),
            "norm1_context.linear" or "norm1.context.linear" => ($"double_blocks.{idx}.txt_mod.lin", 0),
            _ => ($"double_blocks.{idx}.{tail}", 0)
        };
    }

    private static (string CanonicalKey, int OutOffset) MapDiffusersSingleTail(int idx, string tail, int inDim, int outDim)
    {
        return tail switch
        {
            "attn.to_q" or "attn.to.q" => ($"single_blocks.{idx}.linear1", 0),
            "attn.to_k" or "attn.to.k" => ($"single_blocks.{idx}.linear1", outDim),
            "attn.to_v" or "attn.to.v" => ($"single_blocks.{idx}.linear1", outDim * 2),
            "proj_mlp" or "proj.mlp" => ($"single_blocks.{idx}.linear1", inDim * 3),
            "proj_out" or "proj.out" => ($"single_blocks.{idx}.linear2", 0),
            "norm.linear" => ($"single_blocks.{idx}.modulation.lin", 0),
            _ => ($"single_blocks.{idx}.{tail}", 0)
        };
    }

    private static bool TryStripAnySuffix(string key, string[] suffixes, out string prefix)
    {
        for (int i = 0; i < suffixes.Length; i++)
        {
            string sfx = suffixes[i];
            if (key.EndsWith(sfx, StringComparison.Ordinal))
            {
                prefix = key[..^sfx.Length];
                return true;
            }
        }
        prefix = string.Empty;
        return false;
    }

    private static float DecodeScalar(SafetensorsFile st, SafetensorsTensorInfo info)
    {
        long count = info.Shape.Length == 0 ? 1 : info.ElementCount;
        if (count < 1)
            throw new InvalidDataException($"LoRA scalar tensor '{info.Name}' is empty.");

        byte* raw = st.GetTensorPointer(info.Name);
        return info.Dtype switch
        {
            "F32" => *(float*)raw,
            "F16" => (float)BitConverter.UInt16BitsToHalf(*(ushort*)raw),
            "BF16" => BitConverter.UInt32BitsToSingle((uint)(*(ushort*)raw) << 16),
            "F64" => (float)(*(double*)raw),
            "I32" => *(int*)raw,
            "I64" => *(long*)raw,
            _ => throw new NotSupportedException($"Unsupported LoRA alpha dtype '{info.Dtype}' on tensor '{info.Name}'.")
        };
    }

    private static float[] DecodeToFloatArray(SafetensorsFile st, SafetensorsTensorInfo info)
    {
        int count = checked((int)info.ElementCount);
        var result = new float[count];
        byte* raw = st.GetTensorPointer(info.Name);

        switch (info.Dtype)
        {
            case "F32":
                fixed (float* dst = result)
                    Buffer.MemoryCopy(raw, dst, (long)count * sizeof(float), (long)count * sizeof(float));
                break;

            case "F16":
            {
                ushort* src = (ushort*)raw;
                for (int i = 0; i < count; i++)
                    result[i] = (float)BitConverter.UInt16BitsToHalf(src[i]);
                break;
            }

            case "BF16":
            {
                ushort* src = (ushort*)raw;
                for (int i = 0; i < count; i++)
                    result[i] = BitConverter.UInt32BitsToSingle((uint)src[i] << 16);
                break;
            }

            default:
                throw new NotSupportedException(
                    $"FluxLoraAdapter supports F32, F16, and BF16 tensors, but '{info.Name}' has dtype '{info.Dtype}'.");
        }

        return result;
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
