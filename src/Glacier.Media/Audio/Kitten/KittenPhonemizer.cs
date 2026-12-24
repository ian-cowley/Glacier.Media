namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;
using Glacier.Inference.Diagnostics;

/// <summary>
/// Grapheme-to-Phoneme (G2P) converter that maps English words to International Phonetic Alphabet (IPA) strings
/// compatible with StyleTTS 2 / KittenTTS.
/// Backed by CMUDict (115,000+ words) and an advanced phonetic rule-based transcriber.
/// </summary>
public static class KittenPhonemizer
{
    private static readonly Dictionary<string, string> CmuDict = LoadCmuDict();

    private static readonly Dictionary<string, string> SpecialTokens = new(StringComparer.OrdinalIgnoreCase)
    {
        ["c#"] = "sˈiː ʃˈɑːp",
        ["c-sharp"] = "sˈiː ʃˈɑːp",
        ["c++"] = "sˈiː plˈʌs plˈʌs",
        ["f#"] = "ˈɛf ʃˈɑːp",
        ["f-sharp"] = "ˈɛf ʃˈɑːp",
        [".net"] = "dˈɒt nˈɛt",
        ["dotnet"] = "dˈɒt nˈɛt",
        ["glacier"] = "ɡlˈeɪʃə",
        ["polaris"] = "pəlˈɑːɹɪs",
        ["malé"] = "mɑːlˈeɪ",
        ["male"] = "meɪl",
        ["sculta"] = "skˈʌltə",
        ["baku"] = "bˈɑːkuː",
        ["gerstner"] = "ɡˈɜːstnə",
        ["dhoni"] = "dˈoʊni",
        ["dhonis"] = "dˈoʊniz",
        ["qwen"] = "kwˈɛn",
        ["lora"] = "lˈɔːɹə",
        ["pytorch"] = "pˈaɪtɔːtʃ",
        ["vram"] = "vˈiː ɹˈæm",
        ["gguf"] = "dʒˈiː dʒˈiː jˈuː ˈɛf",
        ["parquet"] = "pɑːkˈeɪ",
        ["sqlite"] = "ˈɛs kjˈuː ˈɛl lˈaɪt",
        ["sql"] = "ˈɛs kjˈuː ˈɛl",
        ["cuda"] = "kjˈuːdə",
        ["rocm"] = "ɹˈɒkəm",
        ["vulkan"] = "vˈʌlkən",
        ["directml"] = "daɪɹˈɛkt ˈɛm ˈɛl",
        ["coreml"] = "kˈɔːɹ ˈɛm ˈɛl",
        ["metal"] = "mˈɛtəl",
        ["vector512"] = "vˈɛktə fˈaɪv twˈɛlv",
        ["vector256"] = "vˈɛktə tˈuː fˈɪfti sˈɪks",
        ["littlebit"] = "lˈɪtəl bˈɪt",
        ["q4_k_m"] = "kjˈuː fˈɔː kˈeɪ ˈɛm",
        ["q8_0"] = "kjˈuː ˈeɪt zˈɪəɹəʊ",
        ["fp16"] = "ˈɛf pˈiː sɪkstˈiːn",
        ["fp32"] = "ˈɛf pˈiː θˈɜːti tˈuː",
        ["fp8"] = "ˈɛf pˈiː ˈeɪt",
        ["bf16"] = "bˈiː ˈɛf sɪkstˈiːn",
        ["swiglu"] = "swˈɪɡluː",
        ["rope"] = "ɹˈəʊp",
        ["gqa"] = "dʒˈiː kjˈuː ˈeɪ",
        ["moe"] = "ˈɛm ˈəʊ ˈiː",
        ["uma"] = "jˈuː ˈɛm ˈeɪ",
        ["wasm"] = "wˈɒzəm",
        ["nativeaot"] = "nˈeɪtɪv ˈeɪ ˈəʊ tˈiː",
        ["avx512"] = "ˈeɪ vˈiː ˈɛks fˈaɪv twˈɛlv",
        ["xdna"] = "ˈɛks dˈiː ˈɛn ˈeɪ",
        ["npu"] = "ˈɛn pˈiː jˈuː",
        ["onnx"] = "ˈɒnɪks",
        ["safetensors"] = "sˈeɪf tˈɛnsəz",
        ["procrustes"] = "pɹəʊkɹˈʌstiːz",
        ["frobenius"] = "fɹəʊbˈiːniəs",
        ["bézier"] = "bˈɛzieɪ",
        ["bezier"] = "bˈɛzieɪ",
        ["evo"] = "ˈiːvəʊ",
        ["gauntlet"] = "ɡˈɔːntlɪt",
        ["ai"] = "ˈeɪ ˈaɪ",
        ["api"] = "ˈeɪ pˈiː ˈaɪ",
        ["http"] = "ˈeɪtʃ tˈiː tˈiː pˈiː",
        ["json"] = "dʒˈeɪsən",
        ["ui"] = "jˈuː ˈaɪ",
        ["cli"] = "sˈiː ˈɛl ˈaɪ",
        ["simd"] = "sˈɪmd",
        ["avx"] = "ˌeɪ vˈiː ˈɛks",
        ["tts"] = "tˈiː tˈiː ˈɛs",
        ["stt"] = "ˈɛs tˈiː tˈiː",
        ["gpu"] = "dʒˈiː pˈiː jˈuː",
        ["cpu"] = "sˈiː pˈiː jˈuː"
    };

    private static readonly Dictionary<string, string> BritishRpOverrides = new(StringComparer.OrdinalIgnoreCase)
    {
        ["glacier"] = "ɡlˈeɪʃə",
        ["data"] = "dˈeɪtə",
        ["schedule"] = "ʃˈɛdjuːl",
        ["better"] = "bˈɛtə",
        ["water"] = "wˈɔːtə",
        ["module"] = "mˈɒdjuːl",
        ["process"] = "pɹˈəʊsɛs",
        ["fast"] = "fˈɑːst",
        ["pass"] = "pˈɑːs",
        ["path"] = "pˈɑːθ",
        ["class"] = "klˈɑːs",
        ["half"] = "hˈɑːf",
        ["ask"] = "ˈɑːsk",
        ["last"] = "lˈɑːst",
        ["task"] = "tˈɑːsk",
        ["example"] = "ɪɡzˈɑːmpəl",
        ["architecture"] = "ˈɑːkɪtɛktʃə",
        ["performance"] = "pəfˈɔːməns",
        ["hardware"] = "hˈɑːdwɛə",
        ["software"] = "sˈɒftwɛə",
        ["polaris"] = "pəlˈɑːɹɪs"
    };

    private static Dictionary<string, string> LoadCmuDict()
    {
        var dict = new Dictionary<string, string>(120000, StringComparer.OrdinalIgnoreCase);

        string[] searchPaths =
        [
            Path.Combine(AppContext.BaseDirectory, "models", "kitten", "cmudict.bin.gz"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "models", "kitten", "cmudict.bin.gz"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "Glacier.Inference", "models", "kitten", "cmudict.bin.gz"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "..", "Glacier.Inference", "models", "kitten", "cmudict.bin.gz"),
            Path.GetFullPath("models/kitten/cmudict.bin.gz"),
            Path.GetFullPath("../models/kitten/cmudict.bin.gz"),
            Path.GetFullPath("Glacier.Inference/models/kitten/cmudict.bin.gz"),
            Path.GetFullPath("../Glacier.Inference/models/kitten/cmudict.bin.gz")
        ];

        string? foundPath = null;
        foreach (var p in searchPaths)
        {
            if (File.Exists(p))
            {
                foundPath = p;
                break;
            }
        }

        if (foundPath != null)
        {
            try
            {
                using var fs = File.OpenRead(foundPath);
                using var gz = new GZipStream(fs, CompressionMode.Decompress);
                using var reader = new StreamReader(gz, Encoding.UTF8);

                string? line;
                while ((line = reader.ReadLine()) != null)
                {
                    int tabIdx = line.IndexOf('\t');
                    if (tabIdx > 0)
                    {
                        string word = line.Substring(0, tabIdx);
                        string ipa = line.Substring(tabIdx + 1);
                        dict.TryAdd(word, ipa);
                    }
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
            {
                GlacierDiagnostics.LogWarning($"Failed to load KittenTTS CMUDict '{foundPath}', using rule-based G2P fallback: {ex.Message}", ex);
            }
        }

        return dict;
    }

    /// <summary>
    /// Determines whether British Received Pronunciation (RP) rules should apply based on explicit locale or voice ID prefix (<c>bm_</c>/<c>bf_</c>).
    /// </summary>
    public static bool IsBritishVoice(string? voice, string? locale)
    {
        if (!string.IsNullOrWhiteSpace(locale))
        {
            string loc = locale.Trim().ToLowerInvariant();
            if (loc.StartsWith("en-gb", StringComparison.Ordinal)
                || loc.StartsWith("en_gb", StringComparison.Ordinal)
                || loc is "gb" or "uk")
            {
                return true;
            }
            if (loc.StartsWith("en-us", StringComparison.Ordinal)
                || loc.StartsWith("en_us", StringComparison.Ordinal)
                || loc is "us")
            {
                return false;
            }
        }

        if (!string.IsNullOrWhiteSpace(voice))
        {
            string v = voice.Trim();
            if (v.StartsWith("bm_", StringComparison.OrdinalIgnoreCase)
                || v.StartsWith("bf_", StringComparison.OrdinalIgnoreCase)
                || v.StartsWith("bm", StringComparison.OrdinalIgnoreCase) && v.Length >= 4 && char.IsUpper(v[2])
                || v.StartsWith("bf", StringComparison.OrdinalIgnoreCase) && v.Length >= 4 && char.IsUpper(v[2]))
            {
                return true;
            }
        }

        return false;
    }

    public static string Phonemize(string text) => TextToIpa(text, britishRp: false);

    public static string Phonemize(string text, bool britishRp) => TextToIpa(text, britishRp);

    public static string TextToIpa(string text) => TextToIpa(text, britishRp: false);

    public static string TextToIpa(string text, bool britishRp)
    {
        string normalized = KittenTextPreprocess.Normalize(text);
        if (string.IsNullOrEmpty(normalized)) return string.Empty;

        var sb = new StringBuilder();
        var rawWords = normalized.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var words = new List<string>(rawWords.Length);
        foreach (string rw in rawWords)
        {
            char trailPunct = '\0';
            string body = rw;
            if (body.Length > 1 && (body.EndsWith('.') || body.EndsWith(',') || body.EndsWith('!') || body.EndsWith('?') || body.EndsWith(';') || body.EndsWith(':')))
            {
                trailPunct = body[^1];
                body = body[..^1];
            }

            if (body.Contains('-')
                && !(britishRp && BritishRpOverrides.ContainsKey(body))
                && !SpecialTokens.ContainsKey(body)
                && !CmuDict.ContainsKey(body))
            {
                string[] parts = body.Split('-', StringSplitOptions.RemoveEmptyEntries);
                for (int pi = 0; pi < parts.Length; pi++)
                {
                    if (pi == parts.Length - 1 && trailPunct != '\0')
                        words.Add(parts[pi] + trailPunct);
                    else
                        words.Add(parts[pi]);
                }
            }
            else
            {
                words.Add(rw);
            }
        }

        for (int i = 0; i < words.Count; i++)
        {
            string w = words[i];

            // Extract trailing punctuation
            char punct = '\0';
            if (w.Length > 1 && (w.EndsWith('.') || w.EndsWith(',') || w.EndsWith('!') || w.EndsWith('?') || w.EndsWith(';') || w.EndsWith(':')))
            {
                punct = w[^1];
                w = w[..^1];
            }

            string clean = w.Trim().ToLowerInvariant();
            string ipa;

            if (britishRp && BritishRpOverrides.TryGetValue(clean, out string? rpIpa))
            {
                ipa = rpIpa;
            }
            else if (SpecialTokens.TryGetValue(clean, out string? specialIpa))
            {
                ipa = specialIpa;
            }
            else if (CmuDict.TryGetValue(clean, out string? cmuIpa))
            {
                ipa = britishRp ? ApplyBritishRpTransform(cmuIpa) : cmuIpa;
            }
            else
            {
                string ruleIpa = RuleBasedG2p(clean);
                ipa = britishRp ? ApplyBritishRpTransform(ruleIpa) : ruleIpa;
            }

            sb.Append(ipa);

            if (punct != '\0')
            {
                sb.Append(' ');
                sb.Append(punct);
            }

            if (i < words.Count - 1)
            {
                sb.Append(' ');
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Converts US-rhotic IPA tokens to non-rhotic British RP equivalents using strictly valid <see cref="KittenPhonemeMap"/> symbols.
    /// Preserves stressed NURSE vowels (ˈɚ -> ˈɜː), prevocalic linking r (mˈɛmɚiː -> mˈɛməɹiː),
    /// and drops non-prevocalic coda rhotics after long vowels (fˈɔːɹtiː -> fˈɔːtiː).
    /// </summary>
    public static string ApplyBritishRpTransform(string ipa)
    {
        if (string.IsNullOrEmpty(ipa)) return ipa;

        var sb = new StringBuilder(ipa.Length + 4);
        for (int i = 0; i < ipa.Length; i++)
        {
            char prev = i > 0 ? ipa[i - 1] : '\0';
            char c = ipa[i];
            char next = i + 1 < ipa.Length ? ipa[i + 1] : '\0';

            if (c == 'ɚ')
            {
                if (prev is 'ˈ' or 'ˌ')
                    sb.Append("ɜː");
                else if (IsIpaVowel(next))
                    sb.Append("əɹ");
                else
                    sb.Append('ə');
                continue;
            }
            if (c == 'ɝ')
            {
                sb.Append("ɜː");
                continue;
            }
            if (c == 'o' && next == 'ʊ')
            {
                sb.Append("əʊ");
                i++;
                continue;
            }

            // Drop non-prevocalic coda rhotic after long-vowel mark (e.g. fˈɔːɹtiː -> fˈɔːtiː, skˈɔːɹz -> skˈɔːz)
            if (c == 'ː' && (next == 'ɹ' || next == 'r'))
            {
                char afterR = i + 2 < ipa.Length ? ipa[i + 2] : '\0';
                sb.Append('ː');
                if (!IsIpaVowel(afterR))
                    i++; // drop coda r
                continue;
            }

            // Non-prevocalic coda rhotic drop after short vowels (e.g. ɑɹ -> ɑː, ɔɹ -> ɔː, ɛɹ -> ɛə, ɪɹ -> ɪə, ʊɹ -> ʊə)
            if (next == 'ɹ' || next == 'r')
            {
                char afterR = i + 2 < ipa.Length ? ipa[i + 2] : '\0';
                bool isPrevocalic = IsIpaVowel(afterR);
                if (!isPrevocalic && c is 'ɑ' or 'ɔ' or 'ɛ' or 'ɪ' or 'ʊ' or 'ə')
                {
                    if (afterR == 'ː')
                    {
                        sb.Append(c);
                        continue;
                    }
                    switch (c)
                    {
                        case 'ɑ':
                            sb.Append("ɑː");
                            i++;
                            continue;
                        case 'ɔ':
                            sb.Append("ɔː");
                            i++;
                            continue;
                        case 'ɛ':
                            sb.Append("ɛə");
                            i++;
                            continue;
                        case 'ɪ':
                            sb.Append("ɪə");
                            i++;
                            continue;
                        case 'ʊ':
                            sb.Append("ʊə");
                            i++;
                            continue;
                        case 'ə':
                            sb.Append('ə');
                            i++;
                            continue;
                    }
                }
            }

            sb.Append(c);
        }

        return sb.ToString();
    }

    private static bool IsIpaVowel(char c) =>
        c is 'a' or 'e' or 'i' or 'o' or 'u' or 'ɑ' or 'ɐ' or 'ɒ' or 'æ' or 'ɔ' or 'ə' or 'ɘ' or 'ɚ' or 'ɛ' or 'ɜ' or 'ɝ' or 'ɪ' or 'ʊ' or 'ʌ' or 'ᵻ';

    /// <summary>
    /// Advanced English phonetic rule-based G2P with syllabification, silent 'e', and vowel diphthong modeling.
    /// </summary>
    private static string RuleBasedG2p(string word)
    {
        var sb = new StringBuilder();
        int len = word.Length;
        int i = 0;

        // Mark primary stress at beginning of word
        sb.Append('ˈ');

        while (i < len)
        {
            // Suffix rules
            if (i == len - 4 && word.EndsWith("tion"))
            {
                sb.Append("ʃən");
                break;
            }
            if (i == len - 4 && word.EndsWith("sion"))
            {
                sb.Append("ʒən");
                break;
            }
            if (i == len - 3 && word.EndsWith("ing"))
            {
                sb.Append("ɪŋ");
                break;
            }
            if (i == len - 4 && word.EndsWith("ment"))
            {
                sb.Append("mənt");
                break;
            }
            if (i == len - 4 && word.EndsWith("able"))
            {
                sb.Append("əbəl");
                break;
            }
            if (i == len - 4 && word.EndsWith("ible"))
            {
                sb.Append("ɪbəl");
                break;
            }

            // Digraph rules
            if (i + 1 < len)
            {
                string two = word.Substring(i, 2);
                switch (two)
                {
                    case "th":
                        sb.Append(i == 0 && len <= 4 ? 'ð' : 'θ');
                        i += 2;
                        continue;
                    case "sh":
                        sb.Append('ʃ');
                        i += 2;
                        continue;
                    case "ch":
                        sb.Append("tʃ");
                        i += 2;
                        continue;
                    case "ph":
                        sb.Append('f');
                        i += 2;
                        continue;
                    case "wh":
                        sb.Append('w');
                        i += 2;
                        continue;
                    case "ee":
                    case "ea":
                        sb.Append("iː");
                        i += 2;
                        continue;
                    case "oo":
                        sb.Append("uː");
                        i += 2;
                        continue;
                    case "ai":
                    case "ay":
                        sb.Append("eɪ");
                        i += 2;
                        continue;
                    case "oa":
                        sb.Append("oʊ");
                        i += 2;
                        continue;
                    case "oi":
                    case "oy":
                        sb.Append("ɔɪ");
                        i += 2;
                        continue;
                    case "ou":
                    case "ow":
                        sb.Append("aʊ");
                        i += 2;
                        continue;
                    case "au":
                    case "aw":
                        sb.Append("ɔː");
                        i += 2;
                        continue;
                    case "ck":
                        sb.Append('k');
                        i += 2;
                        continue;
                    case "ng":
                        sb.Append('ŋ');
                        i += 2;
                        continue;
                    case "qu":
                        sb.Append("kw");
                        i += 2;
                        continue;
                }
            }

            char c = word[i];

            // Silent 'e' at end of word
            if (c == 'e' && i == len - 1 && i > 1)
            {
                i++;
                continue;
            }

            switch (c)
            {
                case 'a':
                    // Magic 'e' pattern (e.g. bare, care, make)
                    if (i + 2 < len && !IsVowel(word[i + 1]) && word[i + 2] == 'e' && i + 2 == len - 1)
                    {
                        if (word[i + 1] == 'r') sb.Append('ɛ');
                        else sb.Append("eɪ");
                    }
                    else
                    {
                        sb.Append('æ');
                    }
                    break;
                case 'e':
                    sb.Append('ɛ');
                    break;
                case 'i':
                    if (i + 2 < len && !IsVowel(word[i + 1]) && word[i + 2] == 'e' && i + 2 == len - 1)
                        sb.Append("aɪ");
                    else
                        sb.Append('ɪ');
                    break;
                case 'o':
                    if (i + 2 < len && !IsVowel(word[i + 1]) && word[i + 2] == 'e' && i + 2 == len - 1)
                        sb.Append("oʊ");
                    else
                        sb.Append("ɑː");
                    break;
                case 'u':
                    if (i + 2 < len && !IsVowel(word[i + 1]) && word[i + 2] == 'e' && i + 2 == len - 1)
                        sb.Append("uː");
                    else
                        sb.Append('ʌ');
                    break;
                case 'y':
                    if (i == 0) sb.Append('j');
                    else sb.Append('i');
                    break;
                case 'r':
                    sb.Append('ɹ');
                    break;
                case 'j':
                    sb.Append("dʒ");
                    break;
                case 'g':
                    if (i + 1 < len && (word[i + 1] == 'e' || word[i + 1] == 'i' || word[i + 1] == 'y'))
                        sb.Append("dʒ");
                    else
                        sb.Append('ɡ');
                    break;
                case 'c':
                    if (i + 1 < len && (word[i + 1] == 'e' || word[i + 1] == 'i' || word[i + 1] == 'y'))
                        sb.Append('s');
                    else
                        sb.Append('k');
                    break;
                case 's':
                    if (i == len - 1 && i > 0 && (IsVowel(word[i - 1]) || word[i - 1] == 'd' || word[i - 1] == 'g' || word[i - 1] == 'm' || word[i - 1] == 'n'))
                        sb.Append('z');
                    else
                        sb.Append('s');
                    break;
                case 'x':
                    sb.Append("ks");
                    break;
                default:
                    if (c >= 'a' && c <= 'z') sb.Append(c);
                    break;
            }
            i++;
        }

        return sb.ToString();
    }

    private static bool IsVowel(char c) => c is 'a' or 'e' or 'i' or 'o' or 'u' or 'y';
}
