namespace Glacier.Media.Audio;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using Glacier.Media.Audio.Kitten;

/// <summary>
/// Streaming sentence/clause text chunker (strictly bounded below ALBERT's 512-token positional limit)
/// and equal-power cosine-squared overlap-add (OLA) audio crossfader for low-TTFA streaming TTS.
/// </summary>
public static class TextChunker
{
    public const int DefaultMaxPhonemes = 400;
    public const int DefaultMaxCharacters = 280;

    /// <summary>
    /// Splits arbitrary-length text into natural clause/sentence chunks whose phonemized token length
    /// stays safely within <paramref name="maxPhonemes"/> (default 400 &lt; ALBERT's 512 max positions).
    /// </summary>
    public static List<string> SplitIntoChunks(string text, int maxPhonemes = DefaultMaxPhonemes)
    {
        var result = new List<string>();
        if (string.IsNullOrWhiteSpace(text))
            return result;

        int phonemeLimit = Math.Clamp(maxPhonemes, 24, 500);
        // Conservative char budget derived from phoneme limit, further verified via actual phonemizer length
        int charBudget = Math.Max(40, (int)(phonemeLimit * 0.72f));

        // 1. Split into sentence-like segments at . ! ? and line breaks
        var rawSentences = SplitOnBoundaries(text, isPrimarySentence: true);

        // 2. Pack or subdivide so every chunk respects phonemeLimit
        var current = new StringBuilder();
        foreach (string sentence in rawSentences)
        {
            string trimmed = sentence.Trim();
            if (trimmed.Length == 0) continue;

            if (ExceedsBudget(trimmed, phonemeLimit, charBudget))
            {
                FlushCurrent(current, result);
                SubdivideLongSegment(trimmed, phonemeLimit, charBudget, result);
                continue;
            }

            if (current.Length > 0)
            {
                string candidate = current.ToString() + " " + trimmed;
                if (ExceedsBudget(candidate, phonemeLimit, charBudget))
                {
                    FlushCurrent(current, result);
                    current.Append(trimmed);
                }
                else
                {
                    current.Append(' ').Append(trimmed);
                }
            }
            else
            {
                current.Append(trimmed);
            }
        }

        FlushCurrent(current, result);
        return result;
    }

    /// <summary>
    /// Accumulates an LLM token stream (<see cref="IAsyncEnumerable{T}"/>) into complete speakable clauses/sentences
    /// for low-latency streaming conversational TTS.
    /// </summary>
    public static async IAsyncEnumerable<string> AccumulateStreamAsync(
        IAsyncEnumerable<string> tokenStream,
        int minClauseChars = 24,
        int maxPhonemes = DefaultMaxPhonemes,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tokenStream);
        int phonemeLimit = Math.Clamp(maxPhonemes, 24, 500);
        int softCharLimit = Math.Max(48, (int)(phonemeLimit * 0.65f));
        var buffer = new StringBuilder();

        await foreach (string token in tokenStream.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            if (string.IsNullOrEmpty(token))
                continue;

            buffer.Append(token);

            while (TryExtractReadyClause(buffer, minClauseChars, softCharLimit, out string clause))
            {
                foreach (string chunk in SplitIntoChunks(clause, phonemeLimit))
                    yield return chunk;
            }
        }

        string tail = buffer.ToString().Trim();
        if (tail.Length > 0)
        {
            foreach (string chunk in SplitIntoChunks(tail, phonemeLimit))
                yield return chunk;
        }
    }

    /// <summary>
    /// Concatenates audio chunks using equal-power cosine-squared overlap-add crossfade at chunk seams
    /// to eliminate click/pop discontinuities without energy dips.
    /// </summary>
    public static float[] ConcatenateWithCrossfade(IReadOnlyList<float[]> chunks, int sampleRate, float crossfadeMs = 20.0f)
    {
        if (chunks == null || chunks.Count == 0)
            return Array.Empty<float>();

        if (chunks.Count == 1)
            return chunks[0];

        int fadeSamples = Math.Max(0, (int)MathF.Round(sampleRate * crossfadeMs / 1000.0f));
        if (fadeSamples == 0)
        {
            int total = 0;
            for (int i = 0; i < chunks.Count; i++) total += chunks[i].Length;
            float[] flat = new float[total];
            int pos = 0;
            for (int i = 0; i < chunks.Count; i++)
            {
                chunks[i].CopyTo(flat.AsSpan(pos));
                pos += chunks[i].Length;
            }
            return flat;
        }

        // Compute exact output length after overlaps
        int totalLen = chunks[0].Length;
        for (int i = 1; i < chunks.Count; i++)
        {
            int overlap = Math.Min(fadeSamples, Math.Min(totalLen, chunks[i].Length));
            totalLen += chunks[i].Length - overlap;
        }

        float[] output = new float[totalLen];
        chunks[0].CopyTo(output.AsSpan(0));
        int writeCursor = chunks[0].Length;

        for (int c = 1; c < chunks.Count; c++)
        {
            float[] next = chunks[c];
            if (next.Length == 0) continue;

            int overlap = Math.Min(fadeSamples, Math.Min(writeCursor, next.Length));
            int seamStart = writeCursor - overlap;

            // Cosine-squared complementary crossfade: w_out(u) = cos^2(pi/2 * u), w_in(u) = sin^2(pi/2 * u)
            // Guarantees smooth C1 continuity AND w_out + w_in == 1.0 (zero DC/gain bump, minimal first-difference)
            for (int i = 0; i < overlap; i++)
            {
                float u = (float)(i + 1) / (overlap + 1);
                float angle = 0.5f * MathF.PI * u;
                float s = MathF.Sin(angle);
                float cVal = MathF.Cos(angle);
                float wIn = s * s;
                float wOut = cVal * cVal;
                output[seamStart + i] = output[seamStart + i] * wOut + next[i] * wIn;
            }

            int remain = next.Length - overlap;
            if (remain > 0)
            {
                next.AsSpan(overlap, remain).CopyTo(output.AsSpan(writeCursor, remain));
                writeCursor += remain;
            }
        }

        return output;
    }

    private static bool TryExtractReadyClause(StringBuilder buffer, int minClauseChars, int softCharLimit, out string clause)
    {
        clause = string.Empty;
        if (buffer.Length < minClauseChars)
            return false;

        int splitIdx = -1;
        for (int i = minClauseChars - 1; i < buffer.Length; i++)
        {
            char ch = buffer[i];
            bool isSentenceEnd = ch is '.' or '!' or '?' or '\n';
            bool isClauseEnd = ch is ';' or ':' or ',';
            bool followedBySpaceOrEnd = (i + 1 >= buffer.Length) || char.IsWhiteSpace(buffer[i + 1]);

            if (isSentenceEnd && followedBySpaceOrEnd)
            {
                splitIdx = i + 1;
                break;
            }
            if (isClauseEnd && followedBySpaceOrEnd && i >= Math.Max(minClauseChars, 48))
            {
                splitIdx = i + 1;
                break;
            }
        }

        if (splitIdx < 0 && buffer.Length >= softCharLimit)
        {
            // Force split at last whitespace before softCharLimit
            for (int i = Math.Min(buffer.Length - 1, softCharLimit); i >= minClauseChars; i--)
            {
                if (char.IsWhiteSpace(buffer[i]))
                {
                    splitIdx = i + 1;
                    break;
                }
            }
            if (splitIdx < 0) splitIdx = softCharLimit;
        }

        if (splitIdx <= 0)
            return false;

        clause = buffer.ToString(0, splitIdx).Trim();
        buffer.Remove(0, splitIdx);
        return clause.Length > 0;
    }

    private static void SubdivideLongSegment(string segment, int phonemeLimit, int charBudget, List<string> output)
    {
        // Try splitting on secondary clause punctuation (, ; : —)
        var clauses = SplitOnBoundaries(segment, isPrimarySentence: false);
        var current = new StringBuilder();

        foreach (string clause in clauses)
        {
            string trimmed = clause.Trim();
            if (trimmed.Length == 0) continue;

            if (ExceedsBudget(trimmed, phonemeLimit, charBudget))
            {
                FlushCurrent(current, output);
                SplitByWords(trimmed, phonemeLimit, charBudget, output);
                continue;
            }

            if (current.Length > 0)
            {
                string candidate = current.ToString() + " " + trimmed;
                if (ExceedsBudget(candidate, phonemeLimit, charBudget))
                {
                    FlushCurrent(current, output);
                    current.Append(trimmed);
                }
                else
                {
                    current.Append(' ').Append(trimmed);
                }
            }
            else
            {
                current.Append(trimmed);
            }
        }

        FlushCurrent(current, output);
    }

    private static void SplitByWords(string text, int phonemeLimit, int charBudget, List<string> output)
    {
        string[] words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var current = new StringBuilder();

        foreach (string word in words)
        {
            if (current.Length == 0)
            {
                if (ExceedsBudget(word, phonemeLimit, charBudget))
                {
                    // Pathological single giant word: hard slice by charBudget
                    for (int pos = 0; pos < word.Length; pos += charBudget)
                        output.Add(word.Substring(pos, Math.Min(charBudget, word.Length - pos)));
                }
                else
                {
                    current.Append(word);
                }
            }
            else
            {
                string candidate = current.ToString() + " " + word;
                if (ExceedsBudget(candidate, phonemeLimit, charBudget))
                {
                    FlushCurrent(current, output);
                    current.Append(word);
                }
                else
                {
                    current.Append(' ').Append(word);
                }
            }
        }

        FlushCurrent(current, output);
    }

    private static bool ExceedsBudget(string text, int phonemeLimit, int charBudget)
    {
        if (text.Length > charBudget * 2) return true;
        if (text.Length <= Math.Min(charBudget / 2, 48)) return false;

        string ipa = KittenPhonemizer.Phonemize(text);
        int[] ids = KittenPhonemeMap.Map(ipa);
        return ids.Length > phonemeLimit;
    }

    private static List<string> SplitOnBoundaries(string text, bool isPrimarySentence)
    {
        var list = new List<string>();
        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            bool isBreak = isPrimarySentence
                ? (c is '.' or '!' or '?' or '\n' or '\r')
                : (c is ',' or ';' or ':' or '—');

            if (!isBreak) continue;

            // Avoid splitting decimal numbers like 3.14
            if (c == '.' && i > 0 && i + 1 < text.Length && char.IsDigit(text[i - 1]) && char.IsDigit(text[i + 1]))
                continue;

            int end = i + 1;
            string piece = text.Substring(start, end - start).Trim();
            if (piece.Length > 0) list.Add(piece);
            start = end;
        }

        if (start < text.Length)
        {
            string tail = text.Substring(start).Trim();
            if (tail.Length > 0) list.Add(tail);
        }

        return list;
    }

    private static void FlushCurrent(StringBuilder sb, List<string> result)
    {
        if (sb.Length == 0) return;
        string s = sb.ToString().Trim();
        if (s.Length > 0) result.Add(s);
        sb.Clear();
    }
}
