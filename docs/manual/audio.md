# Glacier.Media — Audio Manual (Local STT, Neural TTS, Vocoder, VAD & Barge-In)

`Glacier.Media.Audio` provides local neural speech synthesis (`KittenTtsEngine` supporting both KittenTTS Nano and Kokoro-82M, plus `VocosVocoder`), local SafeTensors/GGUF Whisper speech recognition (`WhisperModel`, `WhisperStreamingSession`, `WhisperEngine`), zero-weight procedural speech (`ProceduralFormantTtsEngine`), on-device VAD and barge-in (`SileroVadEngine`, `SpectralVadEngine`, `SpeechEndpointDetector`, `StreamingVoiceSession`), Whisper-exact DSP (`MelSpectrogram`, `StftProcessor`, `AudioResampler`), and an AOT-safe OpenAI-compatible STT fallback client (`OpenAiWhisperClient`).

---

## 1. Unified Neural TTS (`KittenTtsEngine` — KittenTTS Nano & Kokoro-82M)

`Glacier.Media.Audio.Kitten.KittenTtsEngine` implements `ISpeechSynthesizer` and executes StyleTTS 2 graphs (`AlbertEncoder`, `KittenTextEncoder`, `KittenPredictor`, and iSTFTNet `KittenDecoder`) directly in C# from SafeTensors weights. Tensor shapes are inferred from the checkpoint, so the same engine runs both KittenTTS Nano (`KittenConfig.CreateNano()`) and Kokoro-82M v1.0 (`KittenConfig.CreateKokoro82M()`), including `F16`/`BF16` weights, PyTorch WeightNorm fusion (`g * v / ||v||`), and PyTorch `i,f,c,o` BiLSTM gate reordering.

```csharp
using Glacier.Media.Audio;
using Glacier.Media.Audio.Kitten;

// Auto-discover KittenTTS Nano under models/kitten or Glacier.Inference/models/kitten:
using var tts = KittenTtsEngine.CreateDefault();

// Or load Kokoro-82M v1.0 explicitly (enables F16/BF16 weights and PyTorch LSTM layout):
// using var kokoro = new KittenTtsEngine("kokoro-v1.0.safetensors", "voices.safetensors", KittenConfig.CreateKokoro82M());

var options = new TtsSynthesisOptions
{
    Voice = "bella",
    Speed = 1.0f,
    PitchScale = 1.05f,
    EnergyScale = 1.0f,
    MaxChunkPhonemes = 250,
    CrossfadeMs = 20.0f
};

float[] pcm = tts.Synthesize("Long passages automatically chunk below ALBERT's 512-token limit.", options);
WavWriter.WritePcm16("output.wav", pcm, tts.SampleRate, channels: 1);
```

### Streaming Synthesis & Voice Blending
- `SynthesizeStreamAsync(text, options, ct)` splits text at sentence/clause boundaries via `TextChunker` and yields `ReadOnlyMemory<float>` chunks as each clause completes (`1,036.5 ms` TTFA across 2 chunks on real `kitten-nano.safetensors` on Zen 5 CPU).
- Batch `Synthesize` joins multi-chunk output with complementary cosine-squared overlap-add crossfades (`TextChunker.ConcatenateWithCrossfade`) so seams avoid clicks and energy dips.
- Supply `options.VoiceBlend = [("bella", 0.6f), ("luna", 0.4f)]` to interpolate speaker embeddings, or call `tts.RegisterVoice(name, styleVector)` for custom `[256]` / `[400, 256]` embeddings.
- On CPU (`AMD Ryzen AI 9 HX 370`, AVX-512), `KittenTtsEngine` runs real `kitten-nano.safetensors` at **6.59x real-time** (`1,872.9 ms` for `12.35 s` @ 24 kHz, `RTF = 0.152`) with **4.21 MiB** steady-state per-utterance allocation (**-97.0%** vs `141.68 MiB` unpooled) via `AudioScratchPool`.

---

## 2. Fourier Neural Vocoder (`VocosVocoder`)

`Glacier.Media.Audio.Vocoders.VocosVocoder` implements the ICLR 2024 Vocos architecture (ConvNeXt1D backbone + iSTFT Fourier synthesis head) in pure Native AOT C#. Depthwise convolutions are transposed to `[KernelSize, Dim]` once at load time so the hot loop runs in contiguous frame-major `[T, Dim]` AVX-512 FMA, pointwise MLPs delegate to `QuantKernels.SgemmNT`, intermediate tensors come from `AudioScratchPool`, and waveform reconstruction runs through `StftProcessor`.

```csharp
using Glacier.Media.Audio;
using Glacier.Media.Audio.Vocoders;

// Dimensions are inferred automatically from SafeTensors (F32, F16, or BF16):
using var vocoder = new VocosVocoder("models/vocos-mel-24khz.safetensors");
float[] pcm = vocoder.Synthesize(melChannelFirst, numFrames);
WavWriter.WritePcm16("vocos.wav", pcm, vocoder.SampleRate, channels: 1);
```

- `VocosConfig.CreateMel24kHz()` provides the `charactr/vocos-mel-24khz` preset (`100` mels, `512` dim, `8` ConvNeXt blocks, `n_fft = 1024`, `hop = 256`, `24 kHz`), and `VocosConfig.FromSafetensors(file)` infers custom dimensions directly from any SafeTensors checkpoint.
- Measured on Zen 5 CPU: `1.99 s` of 24 kHz audio synthesizes in **`42.1 ms` (`47.32x` real-time, `RTF = 0.0211`)**, with `F32` vs `F16` waveform cosine `1.000000`.

---

## 3. Speech-to-Text: Local `WhisperModel`, `WhisperStreamingSession` & `WhisperEngine`

`Glacier.Media.Audio.Whisper` executes full Whisper encoder-decoder models locally in managed Native AOT C# with zero external runtimes, while `WhisperEngine` bridges both local decoding and remote OpenAI-compatible HTTP/NPU endpoints under `ISpeechRecognizer`.

### Local In-Process Decoding (`WhisperModel`, `WhisperConfig`, `WhisperTokenizer`)
- **`WhisperConfig`**: Presets for `Tiny`, `Base`, `Small`, `Medium`, `LargeV3`, and `LargeV3Turbo` (`32` encoder / `4` decoder layers, `128` mels), plus AOT-safe `Load`/`ParseJson`, `FromGguf`, and `FromSafetensors`.
- **`WhisperTokenizer`**: AOT GPT-2 byte-level BPE supporting 100 languages (`en` through `yue`), 20 ms timestamp tokens, `FromGguf`, `FromJsonFile`, and `ParseSegments`.
- **`WhisperModel`**: Loads HuggingFace `.safetensors` (`F32`/`F16`/`BF16`) and `whisper.cpp` `.gguf` (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) checkpoints. Quantized GGUF weights run directly from mmap pointers via `QuantKernels.MatMulBatch` without expanding to F32. Cross-attention K/V projections are precomputed once per audio window, and the clonable `WhisperDecoderKvCache` supports greedy and beam search with an n-gram repetition guard (`MaxAbsDiff = 0.000` KV-cache parity against uncached decoding across SafeTensors F32/F16 and GGUF Q8_0/Q4_K; `F32 vs F16 MaxLogitDiff = 1.732e-4`).

```csharp
using Glacier.Media.Audio;
using Glacier.Media.Audio.Whisper;

// Option A: Local WhisperModel directly (production, non-experimental)
using var model = WhisperModel.Open("models/ggml-large-v3-turbo-q8_0.gguf");
TranscriptionResult result = model.Transcribe(audio16kHz, sampleRate: 16000, new WhisperDecodeOptions
{
    Language = "en",
    IncludeTimestamps = true,
    BeamSize = 1
});

// Option B: Local Whisper via WhisperEngine (ISpeechRecognizer)
#pragma warning disable GLACIER_EXP001
using var localStt = WhisperEngine.OpenLocal("models/ggml-base-q8_0.gguf");
// localStt.SupportsLocalDecoding == true, localStt.RequiresRemoteEndpoint == false
TranscriptionResult detailed = await localStt.TranscribeDetailedAsync(audio16kHz, sampleRate: 16000);
#pragma warning restore GLACIER_EXP001
```

### Rolling-Window Streaming (`WhisperStreamingSession`)
`WhisperStreamingSession` pairs **LocalAgreement-2** prefix consensus across consecutive overlapping windows (`MinAgreementCount = 2`) with **AlignAtt** cross-attention frame-horizon gating (`AlignAttFrameHorizon = 4`, 20 ms per encoder frame) so tokens attending near the unfinished right edge of live speech stay tentative until subsequent audio stabilizes them.

```csharp
using var stream = new WhisperStreamingSession(model, new WhisperStreamingOptions
{
    MinAgreementCount = 2,
    EnableAlignAtt = true,
    AlignAttFrameHorizon = 4
});
// Feed live PCM chunks continuously; committed text never rewrites:
// WhisperStreamingUpdate update = stream.PushAudio(pcmChunk, sampleRate: 16000);
```

### Remote HTTP / NPU Sidecar Fallback (`OpenAiWhisperClient` & `WhisperEngine`)
When constructed without a `ModelPath` or `WhisperModel`, `WhisperEngine` (`[Experimental("GLACIER_EXP001")]`) acts as an HTTP client proxy (`SupportsLocalDecoding == false`, `RequiresRemoteEndpoint == true`), posting WAV audio to an OpenAI-compatible `POST /v1/audio/transcriptions` endpoint or auto-discovered local NPU sidecar via `OpenAiWhisperClient`. Loopback URIs (`127.0.0.1`, `localhost`, `[::1]`) bypass corporate `HTTP_PROXY` settings automatically (`UseProxy = false`), and `WhisperEngine` throws `NotSupportedException` if neither local weights nor a reachable endpoint is configured. Public AOT JSON DTOs (`OpenAiSpeechRequest`, `OpenAiTranscriptionResponse`, `OpenAiAudioJsonContext`) live in `MediaJsonContext.cs` for `Glacier.Serve` and `Glacier.Agent` callers.

---

## 4. On-Device VAD, Endpointing & Full-Duplex Barge-In

`Glacier.Media.Audio.Vad` and `Glacier.Media.Audio.Streaming` provide low-latency conversational voice primitives without external native runtimes:

- **`SileroVadEngine`**: Loads Silero VAD v5/v6 SafeTensors (`16 kHz`, 512-sample / 32 ms chunks) and runs stateful inference with **0 B/chunk** heap allocations. Call `Reset()` between turns to restore exact initial LSTM/context state.
- **`SpectralVadEngine`**: Zero-weight harmonic/spectral energy VAD fallback when no Silero SafeTensors weights are deployed.
- **`SpeechEndpointDetector`**: Wraps any `IVoiceActivityDetector` with dual-threshold hysteresis (`SpeechStartThreshold` / `SpeechEndThreshold`), configurable hangover silence, a circular pre-roll buffer (`PreRollMs = 300` default so leading consonants are preserved), and instant `BargeInTriggered` signaling (`BargeInMinChunks = 2`).
- **`AudioRingBuffer`**: Lock-free SPSC power-of-2 PCM ring buffer. `Write(span)` returns the partial count written without inflating `DroppedSamples` (for backpressure/retry loops); `WriteOrDrop(span)` counts discarded overflow samples for real-time audio callbacks.
- **`StreamingVoiceSession`**: Links `SpeechEndpointDetector`, `ISpeechRecognizer`, a streaming LLM token generator (`Func<string, CancellationToken, IAsyncEnumerable<string>>`), `TextChunker.AccumulateStreamAsync`, `ISpeechSynthesizer`, and `IAudioOutputSink`. User speech onset cancels the active LLM stream and calls `IAudioOutputSink.Stop()` in `< 250 ms`.

```csharp
using Glacier.Media.Audio.Streaming;
using Glacier.Media.Audio.Vad;

using var vad = new SpectralVadEngine(sampleRate: 16000, chunkSamples: 512);
using var endpoint = new SpeechEndpointDetector(vad, new SpeechEndpointOptions { PreRollMs = 300, BargeInMinChunks = 2 });
using var session = new StreamingVoiceSession(endpoint, recognizer, synthesizer, outputSink, StreamLlmTokensAsync);

session.OnBargeIn += () => Console.WriteLine("User interrupted assistant.");
// Feed 512-sample 16 kHz mic chunks continuously:
// session.PushAudioChunk(micChunk);
```

---

## 5. Procedural Formant TTS (`ProceduralFormantTtsEngine` & `KokoroTtsEngine`)

When neural SafeTensors weights are absent, `ProceduralFormantTtsEngine` and `KokoroTtsEngine` (`IsNeural == false`) synthesize 24 kHz mono speech via a Liljencrants-Fant glottal source, biquad vocal-tract filters (`VocalTractSynthesizer`), and rule-based US/UK G2P (`PhonemeEngine`):

```csharp
using Glacier.Media.Audio;

using var engine = new KokoroTtsEngine();
float[] samples = engine.Synthesize("All subsystems nominal.", KokoroVoice.BmGeorge, speed: 1.0f);
WavWriter.WritePcm16("status.wav", samples, engine.SampleRate, channels: 1);
```

Sixteen presets (`AfHeart`, `AfBella`, `AfSarah`, `AfSky`, `AmAdam`, `AmMichael`, `AmEcho`, `AmEric`, `BfEmma`, `BfIsabella`, `BfAlice`, `BfLily`, `BmGeorge`, `BmLewis`, `BmDaniel`, `BmFable`) select American or British RP formant profiles. Both classes also implement `ISpeechSynthesizer` (including `SynthesizeStreamAsync`).

---

## 6. DSP, Spectrograms, Resampling & `WavWriter`

- **`MelSpectrogram`**: Whisper-exact log-mel frontend (`N=400` via Bluestein arbitrary-N FFT, `hop=160`, Slaney mel filterbanks, exact `3,000` frames for 30 s @ 16 kHz in `1.115 ms`, supporting both 80-mel and 128-mel Large-v3/Turbo configs).
- **`StftProcessor`**: Forward STFT and overlap-add inverse STFT supporting both radix-2 FFT and arbitrary-length Bluestein transforms.
- **`AudioResampler`**: Anti-aliased windowed-sinc polyphase resampler (`16 kHz <-> 24 kHz <-> 44.1 kHz <-> 48 kHz`).
- **`WavWriter`**: NaN-safe SIMD PCM16 (`WritePcm16`, `ToPcm16Bytes`), interleaved multi-channel PCM16 (`ToInterleavedPcm16Bytes`), IEEE 32-bit float WAV, and streaming `WavStreamWriter` with header patching on dispose.
- **`VoicePipeline` (`[Experimental("GLACIER_EXP001")]`)**: Pairs `WhisperEngine` with `KittenTtsEngine` (routed when `tryLoadKittenTts: true`) or `KokoroTtsEngine` fallback.
- **`AudioPlayer`**: Desktop PCM/WAV playback with pinned managed buffers across async `waveOutWrite` completion.
