namespace Glacier.Media.Audio.Whisper;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using Glacier.Inference.Gguf;

/// <summary>
/// Pure-C# Native AOT GPT-2 byte-level BPE tokenizer and special/timestamp/language token decoder for OpenAI Whisper.
/// Parses 20 ms resolution Whisper timestamp tokens into structured <see cref="TranscriptionSegment"/> lists
/// without Python or native tokenizer libraries.
/// </summary>
public sealed class WhisperTokenizer
{
    public const double TimestampResolutionSeconds = 0.02;

    // Canonical OpenAI Whisper language ordering (99 languages in v1/v2 + "yue" #100 in v3/turbo)
    private static readonly string[] s_languages =
    [
        "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
        "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
        "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
        "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
        "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
        "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
        "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
        "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
        "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
        "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue"
    ];

    private static readonly char[] s_byteToUnicode;
    private static readonly Dictionary<char, byte> s_unicodeToByte;

    static WhisperTokenizer()
    {
        s_byteToUnicode = new char[256];
        s_unicodeToByte = new Dictionary<char, byte>(256);

        bool[] direct = new bool[256];
        for (int b = 33; b <= 126; b++) direct[b] = true;
        for (int b = 161; b <= 172; b++) direct[b] = true;
        for (int b = 174; b <= 255; b++) direct[b] = true;

        int nextExtra = 256;
        for (int b = 0; b < 256; b++)
        {
            char mapped = direct[b] ? (char)b : (char)(nextExtra++);
            s_byteToUnicode[b] = mapped;
            s_unicodeToByte[mapped] = (byte)b;
        }
    }

    private readonly string[] _idToToken;
    private readonly Dictionary<string, int> _tokenToId;
    private readonly Dictionary<string, int> _languageToTokenId;
    private readonly Dictionary<int, string> _tokenIdToLanguage;

    public WhisperConfig Config { get; }
    public int VocabSize => _idToToken.Length;
    public int EotTokenId => Config.EotTokenId;
    public int SotTokenId => Config.SotTokenId;
    public int TranslateTokenId => Config.TranslateTokenId;
    public int TranscribeTokenId => Config.TranscribeTokenId;
    public int NoSpeechTokenId => Config.NoSpeechTokenId;
    public int NoTimestampsTokenId => Config.NoTimestampsTokenId;
    public int TimestampBeginTokenId => Config.TimestampBeginTokenId;

    private WhisperTokenizer(string[] idToToken, WhisperConfig config)
    {
        _idToToken = idToToken;
        Config = config;
        _tokenToId = new Dictionary<string, int>(idToToken.Length, StringComparer.Ordinal);
        for (int i = 0; i < idToToken.Length; i++)
        {
            if (!string.IsNullOrEmpty(idToToken[i]) && !_tokenToId.ContainsKey(idToToken[i]))
                _tokenToId[idToToken[i]] = i;
        }

        _languageToTokenId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        _tokenIdToLanguage = new Dictionary<int, string>();
        int langCount = Math.Min(config.NumLanguages, s_languages.Length);
        for (int i = 0; i < langCount; i++)
        {
            int langId = config.SotTokenId + 1 + i;
            if (langId >= 0 && langId < idToToken.Length)
            {
                _languageToTokenId[s_languages[i]] = langId;
                _tokenIdToLanguage[langId] = s_languages[i];
            }
        }
    }

    /// <summary>
    /// Creates a tokenizer directly from an ordered vocabulary list (ideal for deterministic tests and custom checkpoints).
    /// </summary>
    public static WhisperTokenizer CreateFromTokens(IReadOnlyList<string> vocab, WhisperConfig config)
    {
        ArgumentNullException.ThrowIfNull(vocab);
        ArgumentNullException.ThrowIfNull(config);

        int size = Math.Max(vocab.Count, config.VocabSize);
        string[] table = new string[size];
        for (int i = 0; i < vocab.Count; i++)
            table[i] = vocab[i] ?? string.Empty;
        FillMissingSpecialTokens(table, config);
        return new WhisperTokenizer(table, config);
    }

    /// <summary>
    /// Creates a minimal byte-level fallback tokenizer when no external <c>vocab.json</c> / GGUF token table is provided.
    /// </summary>
    public static WhisperTokenizer CreateDefault(WhisperConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        string[] table = new string[config.VocabSize];
        int byteCount = Math.Min(256, config.EotTokenId);
        for (int b = 0; b < byteCount; b++)
            table[b] = s_byteToUnicode[b].ToString();
        FillMissingSpecialTokens(table, config);
        return new WhisperTokenizer(table, config);
    }

    /// <summary>
    /// Loads Whisper vocabulary tokens from a GGUF file's <c>tokenizer.ggml.tokens</c> metadata array.
    /// Falls back to <see cref="CreateDefault"/> when the GGUF file carries no token table.
    /// </summary>
    public static WhisperTokenizer FromGguf(GgufFile file, WhisperConfig config)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(config);

        if (file.Metadata.TryGetValue("tokenizer.ggml.tokens", out object? obj) && obj is List<object> rawList && rawList.Count > 0)
        {
            int size = Math.Max(rawList.Count, config.VocabSize);
            string[] table = new string[size];
            for (int i = 0; i < rawList.Count; i++)
                table[i] = rawList[i] as string ?? string.Empty;
            FillMissingSpecialTokens(table, config);
            return new WhisperTokenizer(table, config);
        }

        return CreateDefault(config);
    }

    /// <summary>
    /// Loads a HuggingFace <c>vocab.json</c> or <c>tokenizer.json</c> file using reflection-free Native AOT <see cref="JsonDocument"/>.
    /// </summary>
    public static WhisperTokenizer FromJsonFile(string jsonPath, WhisperConfig config)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(jsonPath);
        ArgumentNullException.ThrowIfNull(config);
        if (!File.Exists(jsonPath))
            throw new FileNotFoundException($"Whisper tokenizer JSON not found: {jsonPath}", jsonPath);

        return FromJson(File.ReadAllText(jsonPath), config);
    }

    /// <summary>
    /// Parses a HuggingFace <c>vocab.json</c> or <c>tokenizer.json</c> string.
    /// </summary>
    public static WhisperTokenizer FromJson(string json, WhisperConfig config)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        ArgumentNullException.ThrowIfNull(config);

        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;

        var entries = new Dictionary<int, string>();
        int maxId = config.VocabSize - 1;

        if (root.TryGetProperty("model", out var modelObj) &&
            modelObj.ValueKind == JsonValueKind.Object &&
            modelObj.TryGetProperty("vocab", out var modelVocab) &&
            modelVocab.ValueKind == JsonValueKind.Object)
        {
            ReadVocabObject(modelVocab, entries, ref maxId);
            if (root.TryGetProperty("added_tokens", out var added) && added.ValueKind == JsonValueKind.Array)
            {
                foreach (var tok in added.EnumerateArray())
                {
                    if (tok.TryGetProperty("id", out var idProp) && idProp.TryGetInt32(out int id) &&
                        tok.TryGetProperty("content", out var contentProp) && contentProp.ValueKind == JsonValueKind.String)
                    {
                        entries[id] = contentProp.GetString() ?? string.Empty;
                        if (id > maxId) maxId = id;
                    }
                }
            }
        }
        else if (root.ValueKind == JsonValueKind.Object)
        {
            ReadVocabObject(root, entries, ref maxId);
        }

        const int MaxVocabSize = 1_048_576;
        if (config.VocabSize <= 0 || config.VocabSize > MaxVocabSize)
            throw new InvalidDataException($"Whisper vocab size {config.VocabSize} is out of allowed range [1..{MaxVocabSize}].");
        if (maxId < -1 || maxId >= MaxVocabSize)
            throw new InvalidDataException($"Whisper tokenizer max token ID {maxId} exceeds limit ({MaxVocabSize - 1}).");

        string[] table = new string[Math.Max(config.VocabSize, maxId + 1)];
        foreach (var (id, tok) in entries)
        {
            if ((uint)id < (uint)table.Length)
                table[id] = tok;
        }
        FillMissingSpecialTokens(table, config);
        return new WhisperTokenizer(table, config);
    }

    public bool IsSpecialToken(int tokenId) => tokenId >= Config.EotTokenId;

    public bool IsTimestampToken(int tokenId)
        => tokenId >= Config.TimestampBeginTokenId && tokenId < VocabSize;

    public double TimestampToSeconds(int tokenId)
    {
        if (!IsTimestampToken(tokenId))
            throw new ArgumentOutOfRangeException(nameof(tokenId), $"Token {tokenId} is not a Whisper timestamp token.");
        return (tokenId - Config.TimestampBeginTokenId) * TimestampResolutionSeconds;
    }

    public int SecondsToTimestampToken(double seconds)
    {
        int maxIdx = Math.Max(0, VocabSize - 1 - Config.TimestampBeginTokenId);
        int idx = Math.Clamp((int)Math.Round(seconds / TimestampResolutionSeconds), 0, maxIdx);
        return Config.TimestampBeginTokenId + idx;
    }

    public bool TryGetLanguageTokenId(string? languageCode, out int tokenId)
    {
        if (!string.IsNullOrWhiteSpace(languageCode) && _languageToTokenId.TryGetValue(languageCode.Trim(), out tokenId))
            return true;
        tokenId = -1;
        return false;
    }

    public bool TryGetLanguageCode(int tokenId, out string languageCode)
        => _tokenIdToLanguage.TryGetValue(tokenId, out languageCode!);

    public bool TryGetTokenId(string tokenText, out int tokenId)
        => _tokenToId.TryGetValue(tokenText, out tokenId);

    public string GetTokenString(int tokenId)
        => (uint)tokenId < (uint)_idToToken.Length ? _idToToken[tokenId] : string.Empty;

    /// <summary>
    /// Builds the Whisper decoder prefix token sequence: <c>[SOT, &lt;|lang|&gt;, &lt;|transcribe|translate|&gt;, (&lt;|notimestamps|&gt;)]</c>.
    /// </summary>
    public int[] BuildInitialPromptTokens(
        string? language = "en",
        bool translate = false,
        bool includeTimestamps = true)
    {
        var prompt = new List<int>(4) { Config.SotTokenId };

        if (TryGetLanguageTokenId(language ?? "en", out int langId))
            prompt.Add(langId);

        int taskId = translate ? Config.TranslateTokenId : Config.TranscribeTokenId;
        if (taskId >= 0 && taskId < VocabSize && taskId != Config.SotTokenId)
            prompt.Add(taskId);

        if (!includeTimestamps && Config.NoTimestampsTokenId >= 0 && Config.NoTimestampsTokenId < VocabSize)
            prompt.Add(Config.NoTimestampsTokenId);

        return prompt.ToArray();
    }

    /// <summary>
    /// Encodes raw UTF-8 bytes into GPT-2 byte-level BPE printable characters (e.g., <c>' ' -&gt; 'Ġ'</c>).
    /// </summary>
    public static string EncodeBytesToGpt2Bpe(ReadOnlySpan<byte> utf8Bytes)
    {
        if (utf8Bytes.IsEmpty) return string.Empty;
        char[] chars = new char[utf8Bytes.Length];
        for (int i = 0; i < utf8Bytes.Length; i++)
            chars[i] = s_byteToUnicode[utf8Bytes[i]];
        return new string(chars);
    }

    /// <summary>
    /// Encodes a UTF-8 string into its GPT-2 byte-level BPE representation.
    /// </summary>
    public static string EncodeTextToGpt2Bpe(string text)
        => string.IsNullOrEmpty(text) ? string.Empty : EncodeBytesToGpt2Bpe(Encoding.UTF8.GetBytes(text));

    /// <summary>
    /// Decodes a sequence of Whisper token IDs into UTF-8 text using exact GPT-2 byte-level BPE decoding.
    /// </summary>
    public string Decode(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens = true)
    {
        if (tokenIds.IsEmpty) return string.Empty;

        var bytes = new List<byte>(tokenIds.Length * 4);
        var sb = new StringBuilder(tokenIds.Length * 4);

        for (int i = 0; i < tokenIds.Length; i++)
        {
            int id = tokenIds[i];
            if ((uint)id >= (uint)_idToToken.Length) continue;

            if (IsSpecialToken(id))
            {
                if (skipSpecialTokens) continue;
                FlushBytes(bytes, sb);
                sb.Append(_idToToken[id]);
                continue;
            }

            string tok = _idToToken[id];
            if (string.IsNullOrEmpty(tok)) continue;

            for (int c = 0; c < tok.Length; c++)
            {
                char ch = tok[c];
                if (s_unicodeToByte.TryGetValue(ch, out byte b))
                {
                    bytes.Add(b);
                }
                else
                {
                    FlushBytes(bytes, sb);
                    sb.Append(ch);
                }
            }
        }

        FlushBytes(bytes, sb);
        return sb.ToString();
    }

    /// <summary>
    /// Parses Whisper token sequences containing 20 ms timestamp tokens into structured <see cref="TranscriptionSegment"/> items
    /// and a combined trimmed transcript string.
    /// </summary>
    public (string FullText, IReadOnlyList<TranscriptionSegment> Segments) ParseSegments(
        ReadOnlySpan<int> tokenIds,
        double timeOffsetSeconds = 0.0,
        double? fallbackDurationSeconds = null)
    {
        var segments = new List<TranscriptionSegment>();
        var currentTokens = new List<int>();
        double? segStart = null;
        int nextId = 0;

        for (int i = 0; i < tokenIds.Length; i++)
        {
            int id = tokenIds[i];
            if (id == Config.EotTokenId)
                break;

            if (IsTimestampToken(id))
            {
                double ts = timeOffsetSeconds + TimestampToSeconds(id);
                if (segStart == null)
                {
                    segStart = ts;
                }
                else if (currentTokens.Count > 0)
                {
                    string segText = Decode(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(currentTokens), skipSpecialTokens: true).Trim();
                    if (segText.Length > 0)
                    {
                        double end = Math.Max(segStart.Value, ts);
                        segments.Add(new TranscriptionSegment(nextId++, segStart.Value, end, segText));
                    }
                    currentTokens.Clear();
                    // If the next token is also a timestamp, it will open the next segment; otherwise treat ts as next start.
                    segStart = (i + 1 < tokenIds.Length && IsTimestampToken(tokenIds[i + 1])) ? null : ts;
                }
                else
                {
                    segStart = ts;
                }
                continue;
            }

            if (!IsSpecialToken(id))
            {
                currentTokens.Add(id);
            }
        }

        if (currentTokens.Count > 0)
        {
            string tailText = Decode(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(currentTokens), skipSpecialTokens: true).Trim();
            if (tailText.Length > 0)
            {
                double start = segStart ?? timeOffsetSeconds;
                double end = fallbackDurationSeconds.HasValue
                    ? Math.Max(start, timeOffsetSeconds + fallbackDurationSeconds.Value)
                    : start;
                segments.Add(new TranscriptionSegment(nextId, start, end, tailText));
            }
        }

        string fullText = segments.Count > 0
            ? string.Join(' ', segments.ConvertAll(s => s.Text))
            : Decode(tokenIds, skipSpecialTokens: true).Trim();

        return (fullText, segments);
    }

    private static void FlushBytes(List<byte> bytes, StringBuilder sb)
    {
        if (bytes.Count == 0) return;
        sb.Append(Encoding.UTF8.GetString(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(bytes)));
        bytes.Clear();
    }

    private static void ReadVocabObject(JsonElement obj, Dictionary<int, string> entries, ref int maxId)
    {
        foreach (var prop in obj.EnumerateObject())
        {
            if (prop.Value.TryGetInt32(out int id))
            {
                entries[id] = prop.Name;
                if (id > maxId) maxId = id;
            }
        }
    }

    private static void FillMissingSpecialTokens(string[] table, WhisperConfig cfg)
    {
        void SetIfEmpty(int id, string label)
        {
            if ((uint)id < (uint)table.Length && string.IsNullOrEmpty(table[id]))
                table[id] = label;
        }

        SetIfEmpty(cfg.EotTokenId, "<|endoftext|>");
        SetIfEmpty(cfg.SotTokenId, "<|startoftranscript|>");
        int langCount = Math.Min(cfg.NumLanguages, s_languages.Length);
        for (int i = 0; i < langCount; i++)
            SetIfEmpty(cfg.SotTokenId + 1 + i, $"<|{s_languages[i]}|>");
        SetIfEmpty(cfg.TranslateTokenId, "<|translate|>");
        SetIfEmpty(cfg.TranscribeTokenId, "<|transcribe|>");
        SetIfEmpty(cfg.StartOfLmTokenId, "<|startoflm|>");
        SetIfEmpty(cfg.StartOfPrevTokenId, "<|startofprev|>");
        SetIfEmpty(cfg.NoSpeechTokenId, "<|nospeech|>");
        SetIfEmpty(cfg.NoTimestampsTokenId, "<|notimestamps|>");

        for (int id = cfg.TimestampBeginTokenId; id < table.Length; id++)
        {
            double sec = (id - cfg.TimestampBeginTokenId) * TimestampResolutionSeconds;
            SetIfEmpty(id, $"<|{sec:0.00}|>");
        }
    }
}
