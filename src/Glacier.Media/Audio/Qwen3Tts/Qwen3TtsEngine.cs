namespace Glacier.Media.Audio.Qwen3Tts;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

/// <summary>
/// Pure-C# .NET 10 NativeAOT <see cref="ISpeechSynthesizer"/> for <c>Qwen3-TTS-12Hz-1.7B</c>
/// (<c>VoiceDesign</c> and <c>CustomVoice</c>), running across Windows, Linux, and macOS
/// on NVIDIA CUDA, AMD ROCm/HIP, Apple M-series ARM64 NEON, and x64 AVX-512/AVX2 CPUs.
/// </summary>
public sealed class Qwen3TtsEngine : ISpeechSynthesizer
{
    private const string DefaultBritishRpNarrator =
        "A warm, authoritative British male documentary narrator in his late thirties with crisp Received Pronunciation, " +
        "rich baritone resonance, poised unhurried pacing, natural breathing, and studio condenser microphone clarity.";

    private const string BritishRpAnchorPrefix =
        "British male documentary narrator, late thirties, warm baritone Received Pronunciation, studio microphone clarity. Delivery: ";

    private readonly Qwen3TtsConfig _config;
    private readonly Qwen3TtsTokenizer _tokenizer;
    private readonly Qwen3TalkerModel _talker;
    private readonly Qwen3SpeechDecoder _decoder;
    private readonly float[]? _defaultSpeakerEmbed;
    private readonly string[] _availableVoices;
    private readonly Lock _synthLock = new();
    private bool _disposed;

    public Qwen3TtsConfig Config => _config;
    public int SampleRate => _decoder.SampleRate;
    public bool IsNeural => true;
    public bool SupportsVoiceCloning => _talker.HasSpeakerEncoder;
    public string ActiveBackend => _talker.ActiveBackend;
    public string DecoderBackend => _decoder.ActiveBackend;
    public string ModelId => _config.ModelId;
    public IReadOnlyCollection<string> AvailableVoices => _availableVoices;

    public Qwen3TtsEngine(
        string modelDirectory,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto,
        string? defaultReferenceWavPath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        string fullDir = Path.GetFullPath(modelDirectory);
        _config = Qwen3TtsConfig.LoadFromDirectory(fullDir);
        _tokenizer = Qwen3TtsTokenizer.LoadFromDirectory(fullDir, _config.ImStartTokenId, _config.ImEndTokenId);

        string modelPath = Path.Combine(fullDir, "model.safetensors");
        string speechTokPath = Path.Combine(fullDir, "speech_tokenizer", "model.safetensors");
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Qwen3-TTS model.safetensors not found at '{modelPath}'.", modelPath);
        if (!File.Exists(speechTokPath))
            throw new FileNotFoundException($"Qwen3-TTS speech_tokenizer/model.safetensors not found at '{speechTokPath}'.", speechTokPath);

        _talker = new Qwen3TalkerModel(modelPath, _config, devicePreference, enableGpu: true);
        try
        {
            _decoder = new Qwen3SpeechDecoder(
                speechTokPath,
                _config.SpeechDecoder,
                devicePreference,
                enableGpu: true,
                sharedMetalCtx: _talker.SharedMetalContext,
                sharedMetalKernels: _talker.SharedMetalKernels);
        }
        catch
        {
            _talker.Dispose();
            throw;
        }

        if (!string.IsNullOrWhiteSpace(defaultReferenceWavPath) && File.Exists(defaultReferenceWavPath) && _talker.SpeakerEncoder != null)
        {
            byte[] wavBytes = File.ReadAllBytes(defaultReferenceWavPath);
            _defaultSpeakerEmbed = _talker.SpeakerEncoder.ExtractEmbeddingFromWavCached(wavBytes);
        }

        var voices = new List<string>(
        [
            "glacier_rp_narrator",
            "bm_george",
            "bm_lewis",
            "bm_daniel",
            "bm_fable"
        ]);
        foreach (string spk in _config.Talker.SpkId.Keys)
        {
            if (!voices.Contains(spk, StringComparer.OrdinalIgnoreCase))
                voices.Add(spk);
        }
        _availableVoices = voices.ToArray();
    }

    public Qwen3TtsEngine(
        Qwen3TtsConfig config,
        Qwen3TtsTokenizer tokenizer,
        Qwen3TalkerModel talker,
        Qwen3SpeechDecoder decoder)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
        _talker = talker ?? throw new ArgumentNullException(nameof(talker));
        _decoder = decoder ?? throw new ArgumentNullException(nameof(decoder));
        _availableVoices = ["glacier_rp_narrator", "bm_george", "bm_lewis", "bm_daniel", "bm_fable"];
    }

    public float[] Synthesize(string text, string voice = "glacier_rp_narrator", float speed = 1.0f)
        => Synthesize(text, new TtsSynthesisOptions { Voice = voice, Speed = speed });

    public float[] Synthesize(string text, TtsSynthesisOptions options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(options);
        if (string.IsNullOrWhiteSpace(text))
            return [];

        string cleanText = text.Trim();
        if (cleanText.Length <= 360)
            return SynthesizeSingle(cleanText, options, CancellationToken.None);

        List<string> chunks = SplitLongText(cleanText, maxChars: 320);
        if (chunks.Count == 1)
            return SynthesizeSingle(chunks[0], options, CancellationToken.None);

        var audioChunks = new List<float[]>(chunks.Count);
        foreach (string chunk in chunks)
        {
            float[] pcm = SynthesizeSingle(chunk, options, CancellationToken.None);
            if (pcm.Length > 0)
                audioChunks.Add(pcm);
        }
        return TextChunker.ConcatenateWithCrossfade(audioChunks, SampleRate, Math.Max(20.0f, options.CrossfadeMs));
    }

    private const int StreamFirstChunkFrames = 8;
    private const int StreamChunkFrames = 16;
    private const int BatchFirstChunkFrames = 32;
    private const int BatchChunkFrames = 48;

    // Tighter sampling in x-vector-only voice-clone mode prevents rare General American
    // accent drift from the wide temperature=0.9 / top_p=1.0 / top_k=50 defaults.
    private const float VoiceCloneTemperature = 0.62f;
    private const float VoiceCloneTopP = 0.85f;
    private const int VoiceCloneTopK = 25;

    public async IAsyncEnumerable<ReadOnlyMemory<float>> SynthesizeStreamAsync(
        string text,
        TtsSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            yield break;

        TtsSynthesisOptions opts = options ?? new TtsSynthesisOptions { Voice = "glacier_rp_narrator" };
        float gain = Math.Abs(opts.EnergyScale - 1.0f) > 0.01f ? Math.Clamp(opts.EnergyScale, 0.1f, 3.0f) : 1.0f;

        List<string> chunks = SplitLongText(text.Trim(), maxChars: 280);
        foreach (string chunk in chunks)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var (assistantIds, instructIds, language, speaker, speakerEmbed, maxFrames) = PrepareSynthesisInputs(chunk, opts);
            var codeChannel = Channel.CreateBounded<int[,]>(new BoundedChannelOptions(4)
            {
                SingleWriter = true,
                SingleReader = true,
                FullMode = BoundedChannelFullMode.Wait
            });

            using var session = _decoder.CreateStreamSession();
            using var prodCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            CancellationToken prodToken = prodCts.Token;

            // GPU path: run Talker + stateful GPU SpeechDecoder sequentially per chunk on the same worker
            // inside _synthLock and publish decoded PCM to an unbounded channel (zero lock-ordering deadlock,
            // zero cross-thread CUDA/Metal stream contention, and zero extra Task.Run hop per chunk).
            if (_decoder.IsGpuActive)
            {
                var pcmChannel = Channel.CreateUnbounded<float[]>(new UnboundedChannelOptions
                {
                    SingleWriter = true,
                    SingleReader = true
                });

                Task gpuProducer = Task.Run(() =>
                {
                    try
                    {
                        lock (_synthLock)
                        {
                            ObjectDisposedException.ThrowIf(_disposed, this);
                            _talker.GenerateCodesStreaming(
                                assistantInputIds: assistantIds,
                                instructIds: instructIds,
                                onChunk: (sub, _) =>
                                {
                                    float[] pcm = DecodeSessionChunk(session, sub, gain);
                                    if (pcm.Length > 0)
                                        pcmChannel.Writer.TryWrite(pcm);
                                },
                                chunkFrames: StreamChunkFrames,
                                leftContextFrames: 0,
                                language: language,
                                speaker: speaker,
                                speakerEmbed: speakerEmbed,
                                maxNewTokens: maxFrames,
                                temperature: speakerEmbed != null ? VoiceCloneTemperature : null,
                                topK: speakerEmbed != null ? VoiceCloneTopK : null,
                                topP: speakerEmbed != null ? VoiceCloneTopP : null,
                                firstChunkFrames: StreamFirstChunkFrames,
                                cancellationToken: prodToken);
                        }
                        pcmChannel.Writer.TryComplete();
                    }
                    catch (Exception ex)
                    {
                        pcmChannel.Writer.TryComplete(ex);
                        throw;
                    }
                }, prodToken);

                bool gpuCompleted = false;
                try
                {
                    await foreach (float[] pcmChunk in pcmChannel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                        yield return pcmChunk;
                    gpuCompleted = true;
                }
                finally
                {
                    prodCts.Cancel();
                    try
                    {
                        await gpuProducer.ConfigureAwait(false);
                    }
                    catch (OperationCanceledException) when (gpuCompleted || !cancellationToken.IsCancellationRequested)
                    {
                        // Expected on early consumer break.
                    }
                    catch when (!gpuCompleted)
                    {
                        // Preserve original reader exception if already unwinding.
                    }
                }
                continue;
            }

            Task producer = Task.Run(() =>
            {
                try
                {
                    lock (_synthLock)
                    {
                        ObjectDisposedException.ThrowIf(_disposed, this);
                        _talker.GenerateCodesStreaming(
                            assistantInputIds: assistantIds,
                            instructIds: instructIds,
                            onChunk: (sub, _) =>
                            {
                                if (!codeChannel.Writer.TryWrite(sub))
                                    codeChannel.Writer.WriteAsync(sub, prodToken).AsTask().GetAwaiter().GetResult();
                            },
                            chunkFrames: StreamChunkFrames,
                            leftContextFrames: 0,
                            language: language,
                            speaker: speaker,
                            speakerEmbed: speakerEmbed,
                            maxNewTokens: maxFrames,
                            temperature: speakerEmbed != null ? VoiceCloneTemperature : null,
                            topK: speakerEmbed != null ? VoiceCloneTopK : null,
                            topP: speakerEmbed != null ? VoiceCloneTopP : null,
                            firstChunkFrames: StreamFirstChunkFrames,
                            cancellationToken: prodToken);
                    }
                    codeChannel.Writer.TryComplete();
                }
                catch (Exception ex)
                {
                    codeChannel.Writer.TryComplete(ex);
                    throw;
                }
            }, prodToken);

            bool completedCleanly = false;
            try
            {
                await foreach (int[,] subCodes in codeChannel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                {
                    float[] pcmChunk = await Task.Run(() => DecodeSessionChunk(session, subCodes, gain), cancellationToken).ConfigureAwait(false);
                    if (pcmChunk.Length > 0)
                        yield return pcmChunk;
                }
                completedCleanly = true;
            }
            finally
            {
                prodCts.Cancel();
                try
                {
                    await producer.ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (completedCleanly || !cancellationToken.IsCancellationRequested)
                {
                    // Expected on early consumer break.
                }
                catch when (!completedCleanly)
                {
                    // Preserve original reader exception if already unwinding.
                }
            }
        }
    }

    private static float[] DecodeSessionChunk(Qwen3SpeechDecoder.Qwen3SpeechDecoderSession session, int[,] subCodes, float gain)
    {
        float[] slice = session.DecodeNextChunk(subCodes);
        if (slice.Length > 0 && Math.Abs(gain - 1.0f) > 0.01f)
        {
            for (int i = 0; i < slice.Length; i++)
                slice[i] = Math.Clamp(slice[i] * gain, -1.0f, 1.0f);
        }
        return slice;
    }

    private (int[] AssistantIds, int[]? InstructIds, string? Language, string? Speaker, float[]? SpeakerEmbed, int MaxFrames)
        PrepareSynthesisInputs(string text, TtsSynthesisOptions options)
    {
        string? language = ResolveLanguage(options.Locale, options.Voice);
        string? speaker = ResolveSpeaker(options.Voice);
        float[]? speakerEmbed = ResolveSpeakerEmbed(options);
        bool isBaseModel = string.Equals(_config.TtsModelType, "base", StringComparison.OrdinalIgnoreCase);

        // Base voice-clone model is not instruction-tuned for VoiceDesign user prompts; omit instructIds.
        string? instruct = (isBaseModel || speakerEmbed != null) ? null : ResolveInstructions(options);

        int[] assistantIds = _tokenizer.TokenizeAssistantText(text);
        int[]? instructIds = !string.IsNullOrWhiteSpace(instruct)
            ? _tokenizer.TokenizeInstructText(instruct)
            : null;

        // Safe upper bound: ~12.5 frames/sec. English speaks ~13-16 chars/sec (~1.0 frame/char);
        // allocate generous headroom while preventing runaway generation.
        int maxFrames = Math.Clamp(Math.Max(150, text.Length * 3 + 48), 150, 900);
        return (assistantIds, instructIds, language, speaker, speakerEmbed, maxFrames);
    }

    private float[] SynthesizeSingle(string text, TtsSynthesisOptions options, CancellationToken cancellationToken)
    {
        var (assistantIds, instructIds, language, speaker, speakerEmbed, maxFrames) = PrepareSynthesisInputs(text, options);
        float gain = Math.Abs(options.EnergyScale - 1.0f) > 0.01f ? Math.Clamp(options.EnergyScale, 0.1f, 3.0f) : 1.0f;

        // When SpeechDecoder runs on GPU (CUDA/HIP/Metal), full-batch decode is < 200 ms and shares the GPU context:
        // keep execution strictly single-threaded inside _synthLock with zero chunk overhead.
        if (_decoder.IsGpuActive)
        {
            int[,] codes;
            float[] wav;
            lock (_synthLock)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                codes = _talker.GenerateCodes(
                    assistantInputIds: assistantIds,
                    instructIds: instructIds,
                    language: language,
                    speaker: speaker,
                    speakerEmbed: speakerEmbed,
                    maxNewTokens: maxFrames,
                    temperature: speakerEmbed != null ? VoiceCloneTemperature : null,
                    topK: speakerEmbed != null ? VoiceCloneTopK : null,
                    topP: speakerEmbed != null ? VoiceCloneTopP : null,
                    cancellationToken: cancellationToken);
                if (codes.GetLength(1) == 0)
                    return [];
                wav = _decoder.DecodeChunked(codes);
            }
            if (Math.Abs(gain - 1.0f) > 0.01f)
            {
                for (int i = 0; i < wav.Length; i++)
                    wav[i] = Math.Clamp(wav[i] * gain, -1.0f, 1.0f);
            }
            return wav;
        }

        // CPU SpeechDecoder fallback: overlap GPU Talker and zero-redundancy stateful CPU decoder via bounded channel.
        var codeChannel = Channel.CreateBounded<int[,]>(new BoundedChannelOptions(4)
        {
            SingleWriter = true,
            SingleReader = true,
            FullMode = BoundedChannelFullMode.Wait
        });

        using var session = _decoder.CreateStreamSession();
        var pcmSlices = new List<float[]>();
        int totalSamples = 0;
        Task decoderTask = Task.Run(async () =>
        {
            await foreach (int[,] subCodes in codeChannel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                float[] slice = DecodeSessionChunk(session, subCodes, gain);
                if (slice.Length > 0)
                {
                    pcmSlices.Add(slice);
                    totalSamples += slice.Length;
                }
            }
        }, cancellationToken);

        Exception? prodEx = null;
        try
        {
            lock (_synthLock)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                _talker.GenerateCodesStreaming(
                    assistantInputIds: assistantIds,
                    instructIds: instructIds,
                    onChunk: (sub, _) =>
                    {
                        if (!codeChannel.Writer.TryWrite(sub))
                            codeChannel.Writer.WriteAsync(sub, cancellationToken).AsTask().GetAwaiter().GetResult();
                    },
                    chunkFrames: BatchChunkFrames,
                    leftContextFrames: 0,
                    language: language,
                    speaker: speaker,
                    speakerEmbed: speakerEmbed,
                    maxNewTokens: maxFrames,
                    temperature: speakerEmbed != null ? VoiceCloneTemperature : null,
                    topK: speakerEmbed != null ? VoiceCloneTopK : null,
                    topP: speakerEmbed != null ? VoiceCloneTopP : null,
                    firstChunkFrames: BatchFirstChunkFrames,
                    cancellationToken: cancellationToken);
            }
            codeChannel.Writer.TryComplete();
        }
        catch (Exception ex)
        {
            prodEx = ex;
            codeChannel.Writer.TryComplete(ex);
            throw;
        }
        finally
        {
            try
            {
                decoderTask.GetAwaiter().GetResult();
            }
            catch when (prodEx != null)
            {
                // Keep original producer exception when unwinding.
            }
        }

        if (totalSamples == 0)
            return [];
        if (pcmSlices.Count == 1)
            return pcmSlices[0];

        var result = new float[totalSamples];
        int offset = 0;
        for (int i = 0; i < pcmSlices.Count; i++)
        {
            float[] s = pcmSlices[i];
            Array.Copy(s, 0, result, offset, s.Length);
            offset += s.Length;
        }
        return result;
    }

    private float[]? ResolveSpeakerEmbed(TtsSynthesisOptions options)
    {
        if (options.ReferenceAudioWav != null && options.ReferenceAudioWav.Length > 0 && _talker.SpeakerEncoder != null)
            return _talker.SpeakerEncoder.ExtractEmbeddingFromWavCached(options.ReferenceAudioWav);
        return _defaultSpeakerEmbed;
    }

    private string? ResolveSpeaker(string? voice)
    {
        if (string.IsNullOrWhiteSpace(voice))
            return null;
        if (_config.Talker.SpkId.Count == 0)
            return null;
        return _config.Talker.SpkId.ContainsKey(voice.Trim()) ? voice.Trim() : null;
    }

    private static string ResolveLanguage(string? locale, string? voice)
    {
        if (!string.IsNullOrWhiteSpace(locale))
        {
            string l = locale.Trim().ToLowerInvariant();
            if (l.StartsWith("en", StringComparison.Ordinal)) return "english";
            if (l.StartsWith("fr", StringComparison.Ordinal)) return "french";
            if (l.StartsWith("de", StringComparison.Ordinal)) return "german";
            if (l.StartsWith("es", StringComparison.Ordinal)) return "spanish";
            if (l.StartsWith("it", StringComparison.Ordinal)) return "italian";
            if (l.StartsWith("pt", StringComparison.Ordinal)) return "portuguese";
            if (l.StartsWith("ru", StringComparison.Ordinal)) return "russian";
            if (l.StartsWith("ja", StringComparison.Ordinal)) return "japanese";
            if (l.StartsWith("ko", StringComparison.Ordinal)) return "korean";
            if (l.StartsWith("zh", StringComparison.Ordinal)) return "chinese";
        }
        _ = voice;
        return "english";
    }

    private string? ResolveInstructions(TtsSynthesisOptions options)
    {
        // VoiceDesign always benefits from a rich narrator instruction; CustomVoice uses it when supplied.
        string? raw = options.Instructions?.Trim();
        if (string.IsNullOrWhiteSpace(raw))
        {
            if (string.Equals(_config.TtsModelType, "custom_voice", StringComparison.OrdinalIgnoreCase))
                return null;

            string voice = (options.Voice ?? "").Trim().ToLowerInvariant();
            return voice switch
            {
                "bm_daniel" => "A deep, resonant British male theatrical documentary narrator with crisp Received Pronunciation, measured gravitas, and warm studio clarity.",
                "bm_fable" => "An engaging, articulate British male storyteller in his thirties with warm Received Pronunciation, lively cadence, and crisp studio clarity.",
                "bm_lewis" => "A friendly, clear British male technical presenter in his thirties with modern Received Pronunciation, natural rhythm, and warm vocal tone.",
                _ => DefaultBritishRpNarrator
            };
        }

        string low = raw.ToLowerInvariant();
        if (low.Contains("microphone", StringComparison.Ordinal) ||
            low.Contains("baritone", StringComparison.Ordinal) ||
            low.Contains("female", StringComparison.Ordinal) ||
            low.Contains("thirties", StringComparison.Ordinal) ||
            low.Contains("forties", StringComparison.Ordinal) ||
            low.Contains("twenties", StringComparison.Ordinal))
        {
            return raw;
        }

        return BritishRpAnchorPrefix + raw;
    }

    private static List<string> SplitLongText(string text, int maxChars)
    {
        var result = new List<string>();
        if (text.Length <= maxChars)
        {
            result.Add(text);
            return result;
        }

        int pos = 0;
        while (pos < text.Length)
        {
            int remaining = text.Length - pos;
            if (remaining <= maxChars)
            {
                string tail = text[pos..].Trim();
                if (tail.Length > 0) result.Add(tail);
                break;
            }

            int cut = -1;
            int searchEnd = pos + maxChars;
            for (int i = searchEnd; i > pos + maxChars / 3; i--)
            {
                char ch = text[i];
                if (ch is '.' or '!' or '?' && (i + 1 >= text.Length || char.IsWhiteSpace(text[i + 1])))
                {
                    cut = i + 1;
                    break;
                }
            }
            if (cut < 0)
            {
                for (int i = searchEnd; i > pos + maxChars / 2; i--)
                {
                    if (text[i] is ';' or ':' or ',')
                    {
                        cut = i + 1;
                        break;
                    }
                }
            }
            if (cut < 0)
            {
                cut = text.LastIndexOf(' ', searchEnd, maxChars / 2);
                if (cut <= pos) cut = searchEnd;
            }

            string chunk = text[pos..cut].Trim();
            if (chunk.Length > 0) result.Add(chunk);
            pos = cut;
        }
        return result;
    }

    public void Dispose()
    {
        lock (_synthLock)
        {
            if (!_disposed)
            {
                _disposed = true;
                _talker.Dispose();
                _decoder.Dispose();
            }
        }
    }
}
