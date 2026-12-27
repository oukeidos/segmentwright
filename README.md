# Segmentwright

Segmentwright generates **SRT subtitles** from audio and video on the command
line or in an optional [desktop app](#desktop-app).
It combines **forced alignment**, **speaker diarization** and **dependency parsing**
to turn a transcript into timed subtitles. Analyze a recording once, then
generate two-line subtitles or single-line captions from the same analysis.

**Transcript segmentation and alignment run entirely on your machine** with
the default `speech-syntax` engine. Use `--asr cohere` for local speech recognition
or `--transcript FILE` for an existing transcript. After setup, both work
offline on an NVIDIA GPU or CPU without an API key.

## Source languages

Generate subtitles in any of these **10 languages**. Output stays in the spoken language.

| Language | Code | Language | Code |
| --- | --- | --- | --- |
| Korean | `ko` | French | `fr` |
| Japanese | `ja` | Spanish | `es` |
| Mandarin Chinese | `zh` | Italian | `it` |
| English | `en` | Portuguese | `pt` |
| German | `de` | Dutch | `nl` |

[Install](#installation) · [Generate subtitles](#generate-srt-subtitles) · [Align a transcript](#transcribe-once-and-reuse-the-text) · [How it works](#automatic-subtitle-segmentation) · [Change the layout](#subtitle-styles-and-reading-speed) · [Diagnostics](#diagnostics-and-automation)

## Japanese subtitle demo

https://github.com/user-attachments/assets/c9cc33a3-57ee-42a9-8a89-3944161ceba1

<p align="center">
  <sub>The scrolling text is a manually reviewed Japanese transcript without punctuation or timestamps. The subtitles below show Segmentwright’s original output, including line breaks and timing.</sub>
</p>

<p align="center">
  <sub>Audio excerpt from <a href="https://www.youtube.com/watch?v=4kEzR6UpPFc&amp;t=112s">【WBC】大谷翔平の打順は何番？井端監督も必ず悩む”特別枠もう1人招集したいあの選手は？”高木豊が考える2026年WBCスタメンを発表！</a> by 高木 豊 Takagi Yutaka (<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>). Sourced via <a href="https://huggingface.co/datasets/espnet/yodas3.1">YODAS v3.1</a> (<a href="https://www.isca-archive.org/interspeech_2026/chen26d_interspeech.html">Chen et al., 2026</a>, dataset under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). Converted to mono, resampled, amplified, faded out and subtitled.</sub>
</p>

## Installation

On **Linux x86_64**, install [uv](https://docs.astral.sh/uv/) and FFmpeg. Make sure `ffmpeg` and `ffprobe` are on your `PATH`. The installer uses Python 3.12 and downloads public models for all ten languages. Allow about 11.2 GB for models plus space for Python packages and caches.

```bash
git clone https://github.com/oukeidos/segmentwright.git
cd segmentwright
```

Choose one installation command.

| Hardware | Install | Run |
| --- | --- | --- |
| NVIDIA GPU with CUDA and native bfloat16 | `./install` | Use the GPU examples as written. |
| CPU only | `./install --device cpu` | Add `--device cpu` to each transcription or subtitle job. |

Model downloads use Hugging Face by default. To fetch the same verified files
from [ModelScope](docs/INSTALLATION.md#model-download-source), run
`./install --model-source modelscope`. Add `--device cpu` on CPU-only machines.
Python packages and the pinned Transformers build still use their usual sources.

Activate the environment from the checkout in each new shell.

```bash
source .venv/bin/activate
```

<details>
<summary>Install selected languages, add a language or verify model files</summary>

For an English and Japanese installation, use the following in place of `./install`. Add Korean later without reinstalling the shared models.

```bash
./install --language en --language ja
source .venv/bin/activate
segmentwright setup --language ko
segmentwright doctor --language ko
segmentwright models list
segmentwright models verify
```

On CPU, add `--device cpu` to `./install`, `setup` and `doctor`. Inventory and checksum commands work offline on either device.

- Preview components and estimated model downloads with `./install --dry-run`.
- `models list` checks file sizes. `models verify` checks SHA-256 for shared models and installed language packs. Use `--all` to require all ten.
- `doctor` checks the runtime and models without installing anything. Rerun `setup` with the required languages after resolving any reported errors.

See the [installation guide](docs/INSTALLATION.md) for cache locations, manual installation and additional models.

</details>

## Desktop app

After the [standard installation](#installation), add the Qt bindings to the
active environment and launch the app. This works with both CPU and CUDA installs.

```bash
uv pip install 'PySide6-Essentials==6.12.1'
segmentwright gui
```

The `gui` extra also includes these bindings and the speech dependencies.
Use `segmentwright gui interview.mp4` to preselect a file.

1. Click **+** or drop a recording onto the window. **Ctrl+O** opens the file
   chooser and **Esc** clears the selection.
2. Choose a local recognizer, Gemini or an OpenRouter model at the top.
   **Use transcript** imports an existing JSON transcript and skips recognition.
3. Choose the spoken language and output at the bottom. Select **Standard subtitles**,
   **Compact subtitles** or **Transcript only (JSON)** for a
   [reusable transcript](#transcribe-once-and-reuse-the-text).
4. Check the output name below the recording. Click it to change the destination.
   **Create subtitles** or **Transcribe** starts the job. If the default name is
   taken, the app suggests a numbered filename.

Open **Settings** with **Ctrl+,** to adjust the job.

| Page | Settings |
| --- | --- |
| Transcription | Choose the source, ASR model, spoken language and [API key file](docs/INSTALLATION.md#api-key-files). |
| Gemini | Adjust prompts and generation settings when using Gemini. |
| Output | Choose SRT or JSON. For SRT, choose segmentation and adjust the supported layout and timing options. |
| Processing | Select the local device, batch sizes and audio chunk lengths. Choose **CPU** on a CPU-only machine with a compatible recognizer. |

OpenRouter presets supply the model ID and request options. **Custom model**
opens an editable **Model ID** field, initially set to `microsoft/mai-transcribe-2.5`.
Use an audio-capable model in the form `provider/model`. This mode skips preset
options even when the ID matches a preset. **Check key** checks local availability
without contacting the provider. The app asks before sending audio. Charges may
apply. Creating SRT still requires local subtitle models.

The ring shows chunk progress for the current stage or elapsed time. The info
button shows job details. **Stop** cancels the job. The app remembers the recognizer,
custom OpenRouter ID, spoken language, device, output style, speaker markers and
theme. It keeps prompts and key file paths in memory for the session.

## Generate SRT subtitles

### Convert MP4 to SRT with local speech recognition

Choose a recognizer with `--asr` and set `--language` to the [spoken language](#source-languages). Run `segmentwright --list-asr` to see which languages each recognizer supports.

```bash
segmentwright interview.mp4 interview.srt --asr cohere --language en
```

To convert a Japanese podcast from MP3 to SRT on CPU, run the following.

```bash
segmentwright podcast.mp3 podcast.srt --asr cohere --language ja --device cpu
```

The default job writes a single SubRip (`.srt`) file. Supported inputs are `.mp4`, `.mkv`, `.mov`, `.webm`, `.mp3`, `.m4a` and `.wav`.

<details>
<summary>Choose a local ASR model or reduce GPU memory use</summary>

Automatic speech recognition (ASR) supplies the transcript. The default installation includes Cohere. Use `setup` to add a recognizer and `--asr` to select it on a job.

| Local model | Languages | Device |
| --- | --- | --- |
| `cohere` | All ten | CUDA or CPU |
| `granite` | `ja en de fr es it pt` | CUDA |
| `haas-ja` | `ja` | CUDA |
| `kanaria` | `ja` | CPU |

```bash
segmentwright --list-asr
segmentwright setup --asr granite
segmentwright lecture.mkv lecture.srt --asr granite --language de
```

Granite detects the language for transcription. Specify the matching `--language` for subtitle processing. Kanaria transcribes on CPU even if the subtitle engine uses CUDA. An unsupported local language stops the job without switching providers.

On CUDA, the default engine runs model workers in sequence. To lower peak VRAM use, reduce the initial Cohere batch and the batches used for MOSS and short audio checks separately.

```bash
segmentwright talk.mp4 talk.srt --asr cohere --language en \
  --cohere-batch-size 2 --speech-batch-size 2
```

A smaller batch leaves chunk lengths unchanged. If one long imported chunk still exceeds memory, split its time range and the corresponding text. See [batch sizes and memory](docs/SPEECH_SYNTAX.md#memory-and-batch-sizes).

</details>

<details>
<summary>Use Gemini or OpenRouter for transcription and process the transcript locally</summary>

These providers receive audio and may charge for requests. Set up the [API key file](docs/INSTALLATION.md#api-key-files) first. After transcription, the default engine performs segmentation, speaker analysis and timing locally. Cloud transcription still requires the local subtitle models when generating SRT.

```bash
segmentwright lecture.mp4 lecture.srt --asr gemini --language fr
segmentwright panel.wav panel.srt --asr openrouter --language es
```

| Provider | Selection and controls |
| --- | --- |
| Gemini | `--asr gemini` uses `gemini-4-helium` by default. Select a model with `--gemini-model ID`. |
| OpenRouter | `--asr openrouter` uses `microsoft/mai-transcribe-2.5` by default. Set `--openrouter-model ID` for another model. |
| OpenRouter presets | Use `--asr` with `mai-transcribe-2.5`, `scribe-v2`, `qwen-audio-3.1-asr-flash`, `astra` or `qwen-3.8-omni-flash`. |

Gemini accepts `--prompt-preset plain-transcript` or `subtitle-lines`, a custom `--prompt-file` or `--prompt-text`, and `--response-format plain_text` or `json_lines`. Its target and maximum chunk lengths default to 180 seconds. Use `--target-chunk-sec` and `--max-chunk-sec` to change them.

Use the same `--cache-dir DIR` across jobs to reuse Gemini transcripts when switching segmentation engines. Switching engines can change the default prompt and response format. Set both explicitly to keep the request identical for the same audio chunks, language, model and generation settings.

Only Gemini supports transcription retries triggered by alignment quality checks. Use `--max-retries` for retry passes and `--max-retry-work-items` for additional chunks. OpenRouter uses `--max-request-retries` for request failures. Language support depends on the provider and model.

</details>

### Transcribe once and reuse the text

Export a timed transcript, correct any words in the JSON, then **align the transcript to the original audio**. This is useful for interviews with names, numbers or technical terms that need manual correction.

```bash
segmentwright interview.mp4 interview.json --asr cohere --language en --transcribe-only
segmentwright interview.mp4 corrected.srt --transcript interview.json
```

`--transcribe-only` stops after writing JSON. If you already have a transcript in this format, run just the second command. `--transcript` skips initial transcription but still requires the recording and local Cohere worker for alignment and boundary verification.

<details>
<summary>Import a transcript from another ASR tool or a manually edited script</summary>

Supply UTF-8 JSON with chunk times in seconds from the start of the media. You only need timestamps for each chunk. Segmentwright computes word timing and subtitle boundaries within it.

```json
{
  "version": 1,
  "language": "en",
  "chunks": [
    {
      "id": "part-1",
      "start": 0.0,
      "end": 4.5,
      "text": "Did you send the revised schedule? Yes, this morning."
    }
  ]
}
```

- Set `language` in the file or pass `--language`. If both are present they must match.
- Provide at least one chunk. Use increasing, non-overlapping time ranges within the media. Optional IDs must be unique. Use `"text": ""` for silence.
- The default engine can move line breaks. It trims lines and joins them with a space except in Japanese and Mandarin, where it joins them directly. It keeps spaces within lines.
- Very short or dense chunks may need a contiguous neighbor. The importer can merge them before analysis and records those changes with `--artifacts DIR`. The input file stays intact.
- `--transcript-chunk-warning-sec` sets the long-chunk warning threshold (180 seconds by default). `--strict-transcript-chunks` turns validation warnings into errors.

For plain text covering a short clip, put the text in one chunk with the clip's actual duration. For a long recording, use timed sections to bound alignment memory. Changing the chunk boundaries can change the resulting cues.

</details>

## Automatic subtitle segmentation

The default `--segmentation speech-syntax` engine separates **speaker changes** from **screen changes**. It locates utterances and speaker turns in the transcript before applying line width, reading speed or duration limits. You can change those limits without changing which words belong to each turn.

A **cue** is one block of text with a start and end time. A line break keeps two lines visible together. A cue boundary replaces the text.

### From speech to subtitle boundaries

The eight rows follow the progress messages for a new analysis.

| Stage | Evidence | How it affects subtitles |
| --- | --- | --- |
| 1. Forced alignment | FireRedVAD speech activity and Cohere Transcribe 2.0 word timings | Match the supplied words to the audio. Check whether a gap between aligned words contains speech. |
| 2. Speaker diarization | NVIDIA Nemotron estimates speaker activity frame by frame | Locate possible speaker changes, including those with little or no pause. |
| 3. Speaker attribution | MOSS produces timed, speaker-labelled transcripts in overlapping windows | Associate speaker changes with specific words, including short replies. |
| 4. Punctuation prediction | Horizon Small scores punctuation at eligible token boundaries across the chunk | Rank possible phrase breaks even in unpunctuated text. Predicted punctuation stays out of the SRT. |
| 5. Boundary verification | Cohere retranscribes short excerpts around selected boundaries | Compare the recognized fragments with the original words to refine the split position and timing. |
| 6. Speech boundaries | Aligned intervals, speaker activity and rechecked words | Fix required separations and distinguish marked turns from unlabelled breaks. |
| 7. Dependency parsing | UDMono identifies words and grammatical dependencies within the established speech boundaries | Detect breaks inside a word or between closely related words. |
| 8. Global layout and timing | Speaker evidence, syntax and display limits | Optimize timed cues across the chunk, then adjust their times together to keep speech visible. |

**The transcript supplies the words.** The engine preserves the parsed text in order. A short retranscription can move a boundary but cannot insert a reply missing from the transcript. Correct missing or misrecognized words in the JSON before alignment.

The final check requires complete text coverage, non-overlapping timestamps and a line or cue boundary at every required split. The engine reports a failure if it cannot fit the text within the mandatory limits.

<details>
<summary>How the engine resolves conflicting audio and text evidence</summary>

A speaker can pause inside a name or answer a question without a pause. Those cases need different boundaries even when a silence detector suggests the opposite.

- **Time and text.** The [audio workers](src/segmentwright/speech_syntax/audio_worker.py) process 16 kHz mono audio. Cohere aligns the chunk's supplied words. Character times within a word are estimates. Nemotron supplies frame-level activity. MOSS supplies timed speech segments in windows of up to 24 seconds, normally spaced 12 seconds apart. The engine compares speaker labels within each window.
- **Break probabilities.** [Horizon Small](src/segmentwright/speech_syntax/text_horizon.py) uses text on both sides of a candidate, independently of acoustic cuts. The engine [ranks the probabilities within each chunk](src/segmentwright/speech_syntax/_solver/punctuation.py). A likely punctuation mark can support a line break without implying a speaker change.
- **Short replies.** The engine checks both edges of a possible reply, [reuses identical audio excerpts](src/segmentwright/speech_syntax/worker.py) within the chunk and maps the results back to transcript positions. A required separation can remain unmarked when evidence for a change of speaker is insufficient.
- **Speaker continuity.** The [speaker model](src/segmentwright/speech_syntax/_solver/speaker_cost.py) compares possible speaker sequences across the chunk. When a local reply check and the sequence both support a turn, the stronger cost applies once. This can favor a separate cue without adding a dialogue marker.
- **Global layout.** The editor [scores line breaks](src/segmentwright/speech_syntax/_solver/screen_graph.py) within each possible cue. It keeps the cheapest break for each span with the same timing conditions. [Dynamic programming](src/segmentwright/speech_syntax/_solver/screen.py) then compares sequences of cues across the chunk, including the timing consequences of each transition.
- **Joint timing.** With the text and line breaks fixed, a [linear program](src/segmentwright/speech_syntax/_solver/fit_timing.py) can move adjacent cue times together to cover the start or end of speech. It protects existing coverage and limits how much reading time consecutive cues can lose.

The [pipeline](src/segmentwright/speech_syntax/runner.py) uses the same stages in all ten languages. The [language profiles](src/segmentwright/languages.py) set spacing, parser packs, line width and reading time. See the [technical guide](docs/SPEECH_SYNTAX.md) for model requirements and per-language settings.

</details>

### Speaker changes in dialogue

For example, suppose a second speaker says “Yes, this morning.” A confirmed speaker change must stay at a line or cue boundary. Here are two possible layouts for the same exchange, with illustrative timings.

**Two lines in one cue**

```srt
1
00:00:00,000 --> 00:00:04,500
- Did you send the revised schedule?
- Yes, this morning.
```

**One line per cue**

```srt
1
00:00:00,000 --> 00:00:02,700
Did you send the revised schedule?

2
00:00:02,700 --> 00:00:04,500
Yes, this morning.
```

Segmentwright adds `- ` to both lines when two speakers share a cue. Separate cues need no added marker. The engine detects local speaker changes without assigning a persistent name to each voice. Overlapping speech and very short replies can still be ambiguous.

<details>
<summary>Hide dialogue markers or inspect individual speaker changes</summary>

```bash
segmentwright interview.mp4 review.srt --transcript interview.json \
  --no-speaker-markers --artifacts review
```

Hiding markers changes only SRT formatting. Layout still reserves space for them. In `review/speakers.json`, `display_marker` records the two-speaker decision even when the prefixes are hidden. A null `speaker_count` leaves the number of speakers unspecified.

</details>

## Subtitle styles and reading speed

Use `--subtitle-style` for a preset or set individual limits. These controls apply to `speech-syntax`.

| Style | Lines per cue | Characters per line (`ko`, `ja`, `zh`) | Characters per line (others) | Cue duration |
| --- | ---: | ---: | ---: | ---: |
| `standard` (default) | 1–2 | 16 | 42 | 0.5–7 s |
| `compact` | 1 | 20 | 48 | 0.5–4 s |

### Generate multiple SRT files from one analysis

Save the analysis while generating a standard subtitle track. Then generate single-line captions or a narrower layout for the same recording.

```bash
segmentwright talk.mp4 standard.srt --asr cohere --language en --save-analysis talk.sw.gz
segmentwright render talk.sw.gz compact.srt --subtitle-style compact
segmentwright render talk.sw.gz narrow.srt --subtitle-style compact --max-chars-per-line 36
```

`render` runs on CPU without the media, model weights, API keys or a GPU. It reuses the transcript, speaker decisions, timing evidence and dependency parse. It recomputes line breaks, cue grouping and display times. Each render starts from `standard` unless you select another style.

<details>
<summary>Set line width, line count, characters per second and cue duration</summary>

```bash
segmentwright render talk.sw.gz broadcast.srt \
  --max-chars-per-line 38 --max-lines 2 --max-cps 17 \
  --min-cue-duration 0.8 --max-cue-duration 6 --strict-cps
```

You can use the same options during the initial job. Explicit limits override the preset in any argument order.

| Option | Rule |
| --- | --- |
| `--max-chars-per-line` | 1–255 Unicode code points, including spaces and speaker markers. A player may wrap the text further. |
| `--max-lines` | 1 or 2. A required speaker change starts a new cue in single-line mode. |
| `--max-cps` | Target maximum characters per second. Counts source characters, including spaces, excluding added speaker prefixes. |
| `--strict-cps` | Require the speed limit. Without it, the editor can relax the target for dense chunks or shorten individual cues to keep speech visible. Both trigger a warning. |
| `--min-cue-duration`, `--max-cue-duration` | Seconds from 0.001 to 60 in whole millisecond steps. |

Both styles budget 100 ms per character for Japanese and Mandarin, 83 ms for Korean and 50 ms for the other languages. Width, line count and duration are mandatory. If a chunk cannot fit, try a wider line, two lines or a shorter minimum duration. See [layout constraints](docs/SPEECH_SYNTAX.md#layout-options).

</details>

<details>
<summary>Choose between transcript JSON and saved analysis</summary>

| Save | Contents | Reuse when |
| --- | --- | --- |
| `--transcribe-only` → `.json` | Editable text, chunk times and source metadata | You need to correct words or try a different segmentation engine. Supply the original recording with `--transcript`. |
| `--save-analysis FILE` → `.sw.gz` | Transcript, short retranscriptions, audio timing, speaker decisions, punctuation scores and syntax | You want another layout for the same words and recording. Run `segmentwright render`. |

Keep both files private. The analysis is compressed JSON Lines and contains no recorded audio. Changes to the recording, language or transcript require a new analysis.

</details>

## Other segmentation engines

Use `--segmentation` to select an alternative to [`speech-syntax`](#automatic-subtitle-segmentation). See the [optional engines guide](docs/SEGMENTATION.md) for setup, parameters and examples.

| Engine | Use it to |
| --- | --- |
| [`keep-lines`](docs/SEGMENTATION.md#keep-existing-lines) | Align subtitle-sized lines you have already split. |
| [`llm`](docs/SEGMENTATION.md#split-with-a-local-llm) | Request line breaks from a configured Ollama server before forced alignment. |
| [`ja-classic`](docs/SEGMENTATION.md#classic-japanese-editor) | Use the Japanese film and TV models with CUDA and the private model bundle. |

## Diagnostics and automation

Progress goes to standard error. A normal subtitle job writes only the SRT. Use `--artifacts DIR` to keep intermediate files for review. They can include audio and transcript text.

<details>
<summary>Track progress, inspect timing and resume after a failure</summary>

```bash
segmentwright meeting.webm meeting.srt --asr cohere --language en \
  --artifacts meeting-run --cache-dir transcript-cache
```

Local transcription reports chunk or batch progress and elapsed time. The default engine then reports eight processing steps. Use `--verbose` for additional logs.

| File under `meeting-run/` | What to check |
| --- | --- |
| `asr/transcript_chunks.json` | The local transcript and chunk times before segmentation. |
| `speech-syntax.json` | Chosen boundaries, timings, chunk-level `reading_time_relaxation` and per-cue `reading_shortfalls_ms` when applicable. |
| `speakers.json` | Original lines, marker decisions, absolute times in milliseconds and timing warnings. |
| `external_transcript/speech-syntax_merges.json` | Imported chunks combined before analysis. |
| `final_assembly.json` | Final cue timing checks. |
| `errors.json` | Failure details when available. |

If segmentation fails after the transcript was saved, fix the reported issue and resume with the same recording.

```bash
segmentwright meeting.webm resumed.srt \
  --transcript meeting-run/asr/transcript_chunks.json --artifacts resumed-run
```

Use a fresh output name and artifacts directory for each run. `--overwrite` permits replacement.

The desktop app and CLI enable the transcript cache by default. It lets matching audio and recognition settings reuse a transcription. By default the cache lives in the temporary job folder, which is removed when the job finishes. This is separate from installed models. On the command line, `--cache-dir DIR` keeps results for future jobs, `--artifacts DIR` keeps the job folder including its default cache, and `--no-cache` disables transcript caching.

</details>

<details>
<summary>Batch convert a folder of MP4 files on Linux</summary>

This Bash loop processes one file at a time and skips existing subtitles. It stops on the first failed job. Change the language for your recordings.

```bash
(
  mkdir -p subtitles || exit 1
  for media in ./*.mp4; do
    [ -f "$media" ] || continue
    name=${media##*/}
    output="subtitles/${name%.mp4}.srt"
    [ -e "$output" ] && continue
    segmentwright "$media" "$output" --asr cohere --language en || exit 1
  done
)
```

</details>

<details>
<summary>Find commands, defaults and machine-readable outputs</summary>

```bash
segmentwright --help
segmentwright --list-asr
segmentwright setup --help
segmentwright doctor --help
segmentwright models --help
segmentwright render --help
```

For automation, pass an explicit source and language, check the exit status and read the requested file. Use the [transcript schema](src/segmentwright/transcript_chunks.py) for editable JSON and the [analysis format](src/segmentwright/speech_syntax/analysis_store.py) for layout reuse.

</details>

## License and third-party components

Segmentwright and the integrated Scribe code use the [MIT License](LICENSE).
The bundled [Haas-ASR source](src/segmentwright/scribe/haas/vendor/ORIGIN.json)
retains its [Apache-2.0 license](src/segmentwright/scribe/haas/vendor/LICENSE).
Model weights are installed separately. See [third-party notices](THIRD_PARTY_NOTICES.md)
for licenses, attribution and distribution terms and [usage notes](DISCLAIMER.md) for
media rights and remote services.
