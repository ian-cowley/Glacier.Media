namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Glacier.Inference.Tokenizer;

/// <summary>
/// AOT-safe Qwen2/Qwen3 byte-level BPE tokenizer loader supporting Hugging Face
/// <c>vocab.json</c>, <c>merges.txt</c>, and <c>tokenizer_config.json</c> (<c>added_tokens_decoder</c>).
/// Guarantees atomic special-token encoding for <c>&lt;|im_start|&gt;</c> and <c>&lt;|im_end|&gt;</c> prompt framing.
/// </summary>
public sealed class Qwen3TtsTokenizer
{
    private readonly BpeTokenizer _bpe;
    private readonly Dictionary<string, int> _specialTokens = new(StringComparer.Ordinal);
    private readonly KeyValuePair<string, int>[] _orderedSpecials;

    public int VocabSize => _bpe.VocabSize;
    public int ImStartTokenId { get; }
    public int ImEndTokenId { get; }

    private Qwen3TtsTokenizer(
        BpeTokenizer bpe,
        Dictionary<string, int> specialTokens,
        int imStartTokenId,
        int imEndTokenId)
    {
        _bpe = bpe;
        _specialTokens = specialTokens;
        ImStartTokenId = imStartTokenId;
        ImEndTokenId = imEndTokenId;

        var arr = new List<KeyValuePair<string, int>>(specialTokens);
        arr.Sort(static (a, b) =>
        {
            int cmp = b.Key.Length.CompareTo(a.Key.Length);
            return cmp != 0 ? cmp : string.CompareOrdinal(a.Key, b.Key);
        });
        _orderedSpecials = arr.ToArray();
    }

    public static Qwen3TtsTokenizer LoadFromDirectory(string modelDirectory, int imStartTokenId = 151644, int imEndTokenId = 151645)
    {
        string vocabPath = Path.Combine(modelDirectory, "vocab.json");
        string mergesPath = Path.Combine(modelDirectory, "merges.txt");
        string tokConfigPath = Path.Combine(modelDirectory, "tokenizer_config.json");

        if (!File.Exists(vocabPath))
            throw new FileNotFoundException($"Qwen3-TTS vocab.json not found at '{vocabPath}'.", vocabPath);
        if (!File.Exists(mergesPath))
            throw new FileNotFoundException($"Qwen3-TTS merges.txt not found at '{mergesPath}'.", mergesPath);

        string vocabJson = File.ReadAllText(vocabPath);
        var merges = new List<string>(160_000);
        foreach (string line in File.ReadLines(mergesPath))
        {
            if (string.IsNullOrEmpty(line) || line.StartsWith("#version", StringComparison.Ordinal))
                continue;
            merges.Add(line);
        }

        string? tokCfgJson = File.Exists(tokConfigPath) ? File.ReadAllText(tokConfigPath) : null;
        return Create(vocabJson, merges, tokCfgJson, imStartTokenId, imEndTokenId);
    }

    public static Qwen3TtsTokenizer Create(
        string vocabJson,
        IEnumerable<string>? merges,
        string? tokenizerConfigJson = null,
        int imStartTokenId = 151644,
        int imEndTokenId = 151645)
    {
        var tokenEntries = new List<(string Token, int Id)>(160_000);
        int maxId = -1;

        using (var vocabDoc = JsonDocument.Parse(vocabJson))
        {
            foreach (var prop in vocabDoc.RootElement.EnumerateObject())
            {
                if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out int id) && id >= 0)
                {
                    tokenEntries.Add((prop.Name, id));
                    if (id > maxId) maxId = id;
                }
            }
        }

        var specials = new Dictionary<string, int>(StringComparer.Ordinal);
        if (!string.IsNullOrWhiteSpace(tokenizerConfigJson))
        {
            using var cfgDoc = JsonDocument.Parse(tokenizerConfigJson);
            if (cfgDoc.RootElement.TryGetProperty("added_tokens_decoder", out var atd) && atd.ValueKind == JsonValueKind.Object)
            {
                foreach (var prop in atd.EnumerateObject())
                {
                    if (!int.TryParse(prop.Name, out int id) || id < 0)
                        continue;
                    if (prop.Value.ValueKind == JsonValueKind.Object &&
                        prop.Value.TryGetProperty("content", out var contentEl) &&
                        contentEl.ValueKind == JsonValueKind.String)
                    {
                        string? content = contentEl.GetString();
                        if (!string.IsNullOrEmpty(content))
                        {
                            tokenEntries.Add((content, id));
                            specials[content] = id;
                            if (id > maxId) maxId = id;
                        }
                    }
                }
            }
        }

        if (maxId < Math.Max(imStartTokenId, imEndTokenId))
        {
            // Keep synthetic unit-test vocabs compact unless real IDs are present.
            maxId = Math.Max(maxId, 0);
        }

        var vocab = new string[maxId + 1];
        for (int i = 0; i < vocab.Length; i++)
            vocab[i] = string.Empty;

        foreach (var (token, id) in tokenEntries)
            vocab[id] = token;

        // Always guarantee chat-template special delimiters are registered if present in vocab.
        if (!specials.ContainsKey("<|im_start|>") && imStartTokenId >= 0 && imStartTokenId < vocab.Length && vocab[imStartTokenId] == "<|im_start|>")
            specials["<|im_start|>"] = imStartTokenId;
        if (!specials.ContainsKey("<|im_end|>") && imEndTokenId >= 0 && imEndTokenId < vocab.Length && vocab[imEndTokenId] == "<|im_end|>")
            specials["<|im_end|>"] = imEndTokenId;

        if (specials.TryGetValue("<|im_start|>", out int resolvedStart))
            imStartTokenId = resolvedStart;
        if (specials.TryGetValue("<|im_end|>", out int resolvedEnd))
            imEndTokenId = resolvedEnd;

        int eosId = specials.TryGetValue("<|endoftext|>", out int eot) ? eot : imEndTokenId;
        var bpe = new BpeTokenizer(
            vocab,
            merges,
            isSentencePiece: false,
            eosTokenId: eosId,
            bosTokenId: imStartTokenId,
            addSpacePrefix: false);

        return new Qwen3TtsTokenizer(bpe, specials, imStartTokenId, imEndTokenId);
    }

    public int[] Encode(string text)
    {
        if (string.IsNullOrEmpty(text))
            return [];

        if (_orderedSpecials.Length == 0)
            return _bpe.Encode(text);

        var ids = new List<int>(text.Length + 8);
        int pos = 0;
        while (pos < text.Length)
        {
            int nextSpecialPos = -1;
            int nextSpecialId = -1;
            int nextSpecialLen = 0;

            for (int s = 0; s < _orderedSpecials.Length; s++)
            {
                var kv = _orderedSpecials[s];
                int found = text.IndexOf(kv.Key, pos, StringComparison.Ordinal);
                if (found >= 0 && (nextSpecialPos < 0 || found < nextSpecialPos || (found == nextSpecialPos && kv.Key.Length > nextSpecialLen)))
                {
                    nextSpecialPos = found;
                    nextSpecialId = kv.Value;
                    nextSpecialLen = kv.Key.Length;
                    if (nextSpecialPos == pos)
                        break; // longest-first ordering guarantees earliest max match at pos
                }
            }

            if (nextSpecialPos < 0)
            {
                EncodeSpan(text[pos..], ids);
                break;
            }

            if (nextSpecialPos > pos)
            {
                EncodeSpan(text[pos..nextSpecialPos], ids);
            }

            ids.Add(nextSpecialId);
            pos = nextSpecialPos + nextSpecialLen;
        }

        return ids.ToArray();
    }

    private void EncodeSpan(string segment, List<int> destination)
    {
        int[] encoded = _bpe.Encode(segment);
        for (int i = 0; i < encoded.Length; i++)
            destination.Add(encoded[i]);
    }

    /// <summary>
    /// Exact upstream Qwen3-TTS assistant text chat framing:
    /// <c>&lt;|im_start|&gt;assistant\n{text}&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\n</c>.
    /// </summary>
    public int[] TokenizeAssistantText(string text)
        => Encode($"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");

    /// <summary>
    /// Exact upstream Qwen3-TTS VoiceDesign instruction framing:
    /// <c>&lt;|im_start|&gt;user\n{instruct}&lt;|im_end|&gt;\n</c>.
    /// </summary>
    public int[] TokenizeInstructText(string instruct)
        => Encode($"<|im_start|>user\n{instruct}<|im_end|>\n");
}
