namespace Glacier.Media.Audio.Kitten;

using System;
using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;

/// <summary>
/// High-speed Native AOT text normalization and preprocessor for KittenTTS and Kokoro-82M.
/// Uses compile-time <see cref="GeneratedRegexAttribute"/> patterns to expand numbers, decimals,
/// currencies, ordinals, years, percentages, and common English abbreviations into pronounceable words.
/// </summary>
public static partial class KittenTextPreprocess
{
    private static readonly string[] Ones =
    [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"
    ];

    private static readonly string[] Tens =
    [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    ];

    private static readonly Dictionary<string, string> OrdinalIrregulars = new(StringComparer.OrdinalIgnoreCase)
    {
        ["one"] = "first",
        ["two"] = "second",
        ["three"] = "third",
        ["five"] = "fifth",
        ["eight"] = "eighth",
        ["nine"] = "ninth",
        ["twelve"] = "twelfth"
    };

    [GeneratedRegex(@"([\$£€])(\d+)\.(\d{1,2})\b")]
    private static partial Regex CurrencyDecimalRegex();

    [GeneratedRegex(@"\$(\d+)")]
    private static partial Regex DollarIntRegex();

    [GeneratedRegex(@"£(\d+)")]
    private static partial Regex PoundIntRegex();

    [GeneratedRegex(@"€(\d+)")]
    private static partial Regex EuroIntRegex();

    [GeneratedRegex(@"\b(\d+)(st|nd|rd|th)\b", RegexOptions.IgnoreCase)]
    private static partial Regex OrdinalRegex();

    [GeneratedRegex(@"\b(\d+)\.(\d+)\b")]
    private static partial Regex DecimalRegex();

    [GeneratedRegex(@"\b(19[0-9]{2}|20[0-9]{2})\b")]
    private static partial Regex YearRegex();

    [GeneratedRegex(@"\b\d+\b")]
    private static partial Regex StandaloneIntRegex();

    [GeneratedRegex(@"\b(Mr|Mrs|Ms|Dr|Prof|St|vs|etc)\.", RegexOptions.IgnoreCase)]
    private static partial Regex AbbreviationRegex();

    [GeneratedRegex(@"\s+")]
    private static partial Regex WhitespaceRegex();

    public static string NumberToWords(long n)
    {
        if (n == 0) return "zero";
        if (n == long.MinValue)
            return "negative nine quintillion two hundred twenty-three quadrillion three hundred seventy-two trillion thirty-six billion eight hundred fifty-four million seven hundred seventy-five thousand eight hundred eight";
        if (n < 0) return "negative " + NumberToWords(-n);

        var sb = new StringBuilder();

        if (n >= 1_000_000_000_000)
        {
            sb.Append(NumberToWords(n / 1_000_000_000_000)).Append(" trillion ");
            n %= 1_000_000_000_000;
        }
        if (n >= 1_000_000_000)
        {
            sb.Append(NumberToWords(n / 1_000_000_000)).Append(" billion ");
            n %= 1_000_000_000;
        }
        if (n >= 1_000_000)
        {
            sb.Append(NumberToWords(n / 1_000_000)).Append(" million ");
            n %= 1_000_000;
        }
        if (n >= 1_000)
        {
            sb.Append(NumberToWords(n / 1_000)).Append(" thousand ");
            n %= 1_000;
        }
        if (n >= 100)
        {
            sb.Append(NumberToWords(n / 100)).Append(" hundred ");
            n %= 100;
        }
        if (n >= 20)
        {
            sb.Append(Tens[n / 10]);
            if (n % 10 > 0) sb.Append('-').Append(Ones[n % 10]);
        }
        else if (n > 0)
        {
            sb.Append(Ones[n]);
        }

        return sb.ToString().Trim();
    }

    public static string OrdinalToWords(long n)
    {
        string cardinal = NumberToWords(n);
        int sep = Math.Max(cardinal.LastIndexOf(' '), cardinal.LastIndexOf('-'));
        string prefix = sep >= 0 ? cardinal[..(sep + 1)] : string.Empty;
        string tail = sep >= 0 ? cardinal[(sep + 1)..] : cardinal;

        if (OrdinalIrregulars.TryGetValue(tail, out string? irreg))
            return prefix + irreg;
        if (tail.EndsWith('y'))
            return prefix + tail[..^1] + "ieth";
        return prefix + tail + "th";
    }

    public static string YearToWords(int year)
    {
        if (year >= 2000 && year <= 2009)
            return NumberToWords(year);

        int hi = year / 100;
        int lo = year % 100;
        if (lo == 0)
            return NumberToWords(hi) + " hundred";
        if (lo < 10)
            return $"{NumberToWords(hi)} oh {Ones[lo]}";
        return $"{NumberToWords(hi)} {NumberToWords(lo)}";
    }

    public static string Normalize(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return string.Empty;

        // Expand common abbreviations cleanly
        text = AbbreviationRegex().Replace(text, m => m.Groups[1].Value.ToLowerInvariant() switch
        {
            "mr" => "mister",
            "mrs" => "missus",
            "ms" => "miz",
            "dr" => "doctor",
            "prof" => "professor",
            "st" => "saint",
            "vs" => "versus",
            "etc" => "et cetera",
            _ => m.Value
        });

        // Currency with decimals ($3.50 -> three dollars and fifty cents)
        text = CurrencyDecimalRegex().Replace(text, m =>
        {
            string sym = m.Groups[1].Value;
            long whole = long.Parse(m.Groups[2].Value);
            string fracStr = m.Groups[3].Value;
            long cents = fracStr.Length == 1 ? long.Parse(fracStr) * 10 : long.Parse(fracStr);
            (string unit, string subUnit) = sym switch
            {
                "$" => (whole == 1 ? "dollar" : "dollars", cents == 1 ? "cent" : "cents"),
                "£" => (whole == 1 ? "pound" : "pounds", cents == 1 ? "penny" : "pence"),
                "€" => (whole == 1 ? "euro" : "euros", cents == 1 ? "cent" : "cents"),
                _ => ("dollars", "cents")
            };
            return cents > 0
                ? $"{NumberToWords(whole)} {unit} and {NumberToWords(cents)} {subUnit}"
                : $"{NumberToWords(whole)} {unit}";
        });

        // Whole currencies
        text = DollarIntRegex().Replace(text, "$1 dollars");
        text = PoundIntRegex().Replace(text, "$1 pounds");
        text = EuroIntRegex().Replace(text, "$1 euros");

        // Symbols
        text = text.Replace("%", " percent");
        text = text.Replace("&", " and ");
        text = text.Replace("@", " at ");

        // Ordinals (1st, 2nd, 23rd)
        text = OrdinalRegex().Replace(text, m =>
            long.TryParse(m.Groups[1].Value, out long val) ? OrdinalToWords(val) : m.Value);

        // Decimals (3.14 -> three point one four)
        text = DecimalRegex().Replace(text, m =>
        {
            if (!long.TryParse(m.Groups[1].Value, out long whole))
                return m.Value;
            var sb = new StringBuilder(NumberToWords(whole));
            sb.Append(" point");
            foreach (char d in m.Groups[2].Value)
                sb.Append(' ').Append(Ones[d - '0']);
            return sb.ToString();
        });

        // 4-digit years (1999 -> nineteen ninety-nine, 2026 -> twenty twenty-six)
        text = YearRegex().Replace(text, m =>
            int.TryParse(m.Value, out int y) ? YearToWords(y) : m.Value);

        // Remaining standalone integers
        text = StandaloneIntRegex().Replace(text, m =>
            long.TryParse(m.Value, out long val) ? NumberToWords(val) : m.Value);

        // Clean extra whitespace
        text = WhitespaceRegex().Replace(text, " ").Trim();
        return text;
    }
}
