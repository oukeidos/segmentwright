# Segmentwright

Create SRT subtitles in ten source languages from audio, video or an existing transcript.

An accurate transcript doesn't always make good subtitles. Speech recognizers can split phrases in awkward places, combine different speakers’ lines, and provide rough timestamps or none at all.

Segmentwright separates transcription from subtitle layout and timing. Choose a recognizer for its text accuracy, then let Segmentwright split and align the subtitles locally against the recording.

https://github.com/user-attachments/assets/20a19610-ba92-49d0-846f-fe860eecf832

<p align="center">
  <sub>The scrolling text is a manually reviewed Japanese transcript without punctuation or timestamps. The subtitles below show Segmentwright’s original output, including line breaks and timing.</sub>
</p>

<p align="center">
  <sub>Audio excerpt from <a href="https://www.youtube.com/watch?v=4kEzR6UpPFc&amp;t=112s">【WBC】大谷翔平の打順は何番？井端監督も必ず悩む”特別枠もう1人招集したいあの選手は？”高木豊が考える2026年WBCスタメンを発表！</a> by 高木 豊 Takagi Yutaka (<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>). Sourced via <a href="https://huggingface.co/datasets/espnet/yodas3.1">YODAS v3.1</a> (<a href="https://www.isca-archive.org/interspeech_2026/chen26d_interspeech.html">Chen et al., 2026</a>, dataset under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). Converted to mono, resampled, amplified, faded out and subtitled.</sub>
</p>

The default [speech and syntax editor](docs/SPEECH_SYNTAX.md) uses publicly available models for all ten languages. It checks speaker changes and grammatical boundaries to decide which words belong on each line, when to change screens and how long to show each cue. By default, you get a single SRT file.

[Installation](#installation) · [Usage](#usage) · [Segmentation and alignment](#segmentation-and-alignment) · [Tips](#tips)

## Source languages

Use `--language` to identify the speech in the recording. Segmentwright keeps
subtitles in that language. Use `zh` for Mandarin Chinese. Script choice follows
the transcript. The default is Japanese. When importing JSON, Segmentwright
uses the language in the file. If you specify `--language`, it must match that
language or supply a missing one.

| Source | Code | Local transcription |
| --- | --- | --- |
| Korean | `ko` | Cohere |
| Japanese | `ja` | Cohere, Granite, Haas-ja, Kanaria |
| Mandarin Chinese | `zh` | Cohere |
| English | `en` | Cohere, Granite |
| German | `de` | Cohere, Granite |
| French | `fr` | Cohere, Granite |
| Spanish | `es` | Cohere, Granite |
| Italian | `it` | Cohere, Granite |
| Portuguese | `pt` | Cohere, Granite |
| Dutch | `nl` | Cohere |

The [default editor](docs/SPEECH_SYNTAX.md) needs the matching syntax pack
even with saved transcripts. After setup, add one or more languages to an
existing installation with the following commands.

```bash
python -m segmentwright.speech_syntax.text_models --language ko --language zh
segmentwright recording.wav korean.srt --asr cohere --language ko
```

Run `segmentwright --list-asr` to see the accepted source codes and how each
preset uses them. Granite detects the language itself, so select the actual
source language for editing. Gemini and OpenRouter support depends on the
provider and selected model. No fallback to another service occurs for an
unsupported local language.


## Installation

Install Python 3.12, [uv](https://docs.astral.sh/uv/) and FFmpeg. Check that `ffmpeg` and `ffprobe` are on your `PATH`. For a CPU-only installation, use the [CPU instructions](docs/SPEECH_SYNTAX.md#1-install-the-main-environment) in place of the GPU setup below. For the default CUDA setup, run these commands from a Linux shell.

```bash
git clone https://github.com/oukeidos/segmentwright.git
cd segmentwright
uv sync --locked --extra ja
source .venv/bin/activate
segmentwright --list-asr
```

The `ja` extra supplies shared dependencies for **all ten languages**. Keep it when resyncing the environment. Activate the environment again in each new shell. Before generating subtitles, set up the engine you plan to use.

- **Default for every language** — Follow the [speech and syntax setup guide](docs/SPEECH_SYNTAX.md) to install and verify the public audio and text models. Use Linux x86_64 with a CUDA GPU supporting native bfloat16, or choose `--device cpu`. Install the full local Scribe Cohere worker even for a saved transcript. This engine works without Ollama or the private Japanese bundle.
- **Standalone alignment or local LLM** — Set up the [standalone aligner](#standalone-alignment) for `keep-lines` or `llm`.
- **Classic Japanese editor** — Follow the [Japanese installation guide](docs/JAPANESE.md#install-on-linux). Only this engine needs a private bundle.

Choose how to provide the transcript. With `--transcribe-only`, you can skip the subtitle engine setup.

- **Gemini** is the default. Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in `~/.segmentwright/.env`. Gemini and OpenRouter send audio to a provider and may incur charges.
- **Saved transcript** users can skip API keys with `--transcript FILE`.
- **Local transcription** needs a [worker](#local-transcription).

<details>
<summary>API key files and OpenRouter settings</summary>

To create an API key file on Linux or macOS, run the following once. Edit the file to add your key.

```bash
mkdir -p ~/.segmentwright
test -e ~/.segmentwright/.env || cp .env.example ~/.segmentwright/.env
chmod 600 ~/.segmentwright/.env
```

On Windows PowerShell use the following commands.

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.segmentwright"
if (-not (Test-Path "$env:USERPROFILE\.segmentwright\.env")) {
    Copy-Item .env.example "$env:USERPROFILE\.segmentwright\.env"
}
```

On shared machines, restrict this file to your user account with your operating system's normal file
permission tools.

OpenRouter sends audio to the selected provider and may incur charges. The CLI queries
model metadata to select transcription or chat. Set `OPENROUTER_API_KEY` in your shell or
`~/.segmentwright/.env`. The shell wins, followed by that file and then the previous
`~/.segmentwright-scribe/.env`. An explicit `--env-file` replaces both default files.
Use `--openrouter-api-key-env NAME` for a different variable name. Keep keys out of command
arguments. `--openrouter-base-url` changes the destination of both credentials and audio.

</details>

## Usage

Choose one command. The first two use Gemini. The third works offline once the models are installed.

```bash
segmentwright input.mp4 japanese.srt
segmentwright input.mkv english.srt --language en
segmentwright input.wav aligned.srt --transcript transcript.json
```

| Option | When to use it |
| --- | --- |
| `--asr NAME` | List sources with `--list-asr`. Gemini defaults to `gemini-4-hydrogen`. |
| `--transcribe-only` | Save a transcript as JSON and stop before segmentation and alignment. |
| `--transcript FILE` | Load a transcript for the words. The file supplies the language unless specified. The default editor still checks short audio excerpts locally. |
| `--segmentation ENGINE` | Choose `speech-syntax` (default), `llm`, `keep-lines` or Japanese-only `ja-classic`. |
| `--artifacts DIR` | Keep intermediate audio, text and diagnostics. The two editors include `DIR/speakers.json`. Temporary files are otherwise removed. |
| `--overwrite` | Replace existing output or reuse a nonempty artifacts directory. |

### Local transcription

For local subtitles in any supported language, follow the [speech and syntax setup](docs/SPEECH_SYNTAX.md). The default editor and Cohere use CUDA unless you request CPU inference.

```bash
segmentwright input.mp4 english.srt --language en --asr cohere
segmentwright input.mp4 japanese.srt --language ja --asr cohere --device cpu
```

Progress appears on standard error by default. Each local preset reports model loading, the
active chunk or batch, and each completed chunk with its audio time range and elapsed time.
Cohere and Haas process chunks in batches, so several completion lines can appear together.
Retries keep the original chunk number. A cache hit skips decoding and reports the number of
reused chunks. The default editor then reports eight steps from alignment through final validation.

For Japanese CPU transcription with the [standalone aligner](#standalone-alignment), install the Kanaria worker.

```bash
segmentwright models asr install kanaria
segmentwright models asr doctor kanaria
segmentwright input.mp4 local.srt --asr kanaria --segmentation keep-lines --device cpu
```

For CUDA transcription use `--asr cohere`, `--asr granite` or `--asr haas-ja` with `--device auto` or `--device cuda`.

<details>
<summary>All transcript sources and examples</summary>

| Source | Behavior |
| --- | --- |
| Omitted or `--asr gemini` | Gemini uses `gemini-4-hydrogen` by default. `--gemini-model` alone overrides it. |
| `--transcript FILE` | Use the text and language in the JSON. The default editor still needs the local Scribe Cohere worker. |
| `--asr openrouter` | Standard `microsoft/mai-transcribe-2.5` request. Set `--openrouter-model ID` for a different audio model. |
| `--asr mai-transcribe-2.5` | MAI with verbatim transcription, speaker detection and one line per returned segment. |
| `--asr scribe-v2` | Scribe v2 with line breaks at speaker changes. |
| `--asr qwen-audio-3.1-asr-flash` | Plain ASR text, retaining empty chunks for no-speech responses. |
| `--asr astra`, `--asr qwen-3.8-omni-flash` | Subtitle lines from an OpenRouter chat model. |
| `--asr granite` | Local automatic language detection with selective gap repair on CUDA. Supports `ja en de fr es it pt`. |
| `--asr cohere` | Local transcription in all ten languages with one retry for repeated speech. CUDA by default, CPU with `--device cpu`. |
| `--asr haas-ja` | Local Japanese with speaker detection. Requires CUDA. |
| `--asr kanaria` | Local Japanese on CPU. |

`--asr` and `--transcript` are mutually exclusive. With `keep-lines` and `llm`, select the transcription and alignment
models independently. For example, `--asr granite --segmentation keep-lines --alignment-model cohere` uses Granite to
recognize speech and Cohere to time the subtitles. Only Gemini supports transcription retries triggered by alignment QA. A failed provider never switches to another provider automatically.

```bash
segmentwright input.mp4 output.srt --gemini-model gemini-3.5-flash-lite
segmentwright input.mp4 output.srt --asr mai-transcribe-2.5 --segmentation llm
segmentwright input.mp4 output.srt --asr astra --segmentation keep-lines
segmentwright input.mp4 output.srt --asr cohere --language en
segmentwright input.mp4 transcript.json --asr kanaria --transcribe-only
```

To share verified weights from existing installations, run `segmentwright models asr share cohere` or `segmentwright models asr share haas-ja`.
The worker directory is `~/.local/share/segmentwright-scribe/local` (or
`SEGMENTWRIGHT_SCRIBE_LOCAL_HOME`). Use `--device auto` to combine CPU Kanaria with
GPU alignment. A CPU transcription preset makes no guarantee about the alignment device.

</details>

## Segmentation and alignment

A **cue** is one screen of subtitles. A line break shows both lines at once. A cue change replaces the text.

| Engine | What happens | Requirements |
| --- | --- | --- |
| `speech-syntax` (default) | Choose lines, cues, times and speaker changes from the audio and transcript. Input line breaks can move. | CUDA or CPU and [public audio and text models](docs/SPEECH_SYNTAX.md) |
| `llm` | A local LLM adds breaks before alignment. Existing line breaks are preserved by default. | Ollama and a standalone aligner |
| `keep-lines` | Align the supplied lines. Use when they are already subtitle-sized. | Standalone aligner |
| `ja-classic` | Use the [classic Japanese editor](#japanese-subtitle-editor) for Japanese speech. | CUDA and the private Japanese model bundle |

All transcript sources use `speech-syntax` unless you choose another engine on the command line. If a required model or device is unavailable, the job stops. Both editors use Cohere alignment and their own timing rules.

Gemini requests plain text for `speech-syntax` and `llm`, and JSON lines for `keep-lines`, `ja-classic` and `--transcribe-only`. You can override the prompt and response format.

### Reuse speech analysis for different subtitle layouts

With the default `speech-syntax` editor, save the analysis once and generate a
separate SRT for each layout. Choose a style with `--subtitle-style`.

| Style | Lines per cue | Characters per line (ko, ja, zh) | Characters per line (other languages) | Cue duration |
| --- | ---: | ---: | ---: | --- |
| `standard` (default) | 1–2 | 16 | 42 | 0.5–7 s |
| `compact` | 1 | 20 | 48 | 0.5–4 s |

Both styles use the same reading speed target for each language. Compact
keeps the subtitle on one line, so cues may change more often in fast dialogue.

```bash
segmentwright talk.mp4 standard.srt --language en --asr cohere --save-analysis talk.sw.gz
segmentwright render talk.sw.gz compact.srt --subtitle-style compact
segmentwright render talk.sw.gz narrow.srt --subtitle-style compact --max-chars-per-line 36
```

You can pass the same flags to the initial subtitle job. Individual [layout
options](docs/SPEECH_SYNTAX.md#layout-options) override the style in any order.
Each render defaults to `standard`, so repeat any style and custom settings
you want to keep. The CPU recalculates line
breaks, cue grouping and display times. It reuses the transcript, speaker
decisions, timing evidence and syntax. Rendering needs the installed editor
libraries but no media file, model weights, API key or GPU.

**Keep this file private.** It contains the transcript, short retranscriptions
and speech analysis, including speaker boundaries. It contains no audio.
Use `--artifacts DIR` for diagnostics, or `--overwrite` to replace an existing
output. A [transcript JSON](#transcribe-once-and-reuse-the-text) saves text and
chunk times only and still requires the media and analysis models.

### Standalone alignment

For `keep-lines` and `llm`, install the default Cohere worker from the checkout.

```bash
uv venv --allow-existing --python 3.12 .venv/alignment-runtimes/cohere
uv pip install --python .venv/alignment-runtimes/cohere/bin/python -r requirements-cohere.txt
```

For `llm`, also install [Ollama](https://ollama.com/) and run `ollama pull gemma4:12b`. Segmentwright can start the local server if needed. It only downloads an Ollama model on request.

For `keep-lines` and `llm`, forced alignment finds where the supplied words occur in the recording. Cohere Transcribe 2.0 is the default for all ten languages. Timing repair checks suspect edges and can delay a premature start when speech resumes after a pause. Use `--no-repair` to skip those corrections. Model decoding and SRT stabilization still run.

<details>
<summary>Alignment backends, downloads and upgrades</summary>

| Language | Code | Default alignment model | Legacy Parakeet |
| --- | --- | --- | --- |
| Japanese | `ja` | Cohere Transcribe 2.0 2B | `nvidia/parakeet-tdt_ctc-0.6b-ja` |
| English | `en` | Cohere Transcribe 2.0 2B | `nvidia/parakeet-ctc-0.6b` |
| Other supported languages | `ko zh de fr es it pt nl` | Cohere Transcribe 2.0 2B | Unavailable |

Legacy Parakeet is limited to Japanese and English. It derives line times from CTC token spans. Cohere and the experimental Nemotron Ultra V2 aligner also estimate boundaries with a learned model. Select with `--alignment-model cohere`, `parakeet` or `nemotron`.

For an existing Cohere worker, rerun only the install command with that worker's interpreter.
The pinned [Transformers revision](https://github.com/huggingface/transformers/commit/7e9e270f4cc745639346a7a334924d672c1866fd)
restores characters encoded as multiple byte tokens during Japanese alignment. Workers on
Transformers 5.27.0 need this update even after you run `uv sync` in the main environment.

For the experimental Nemotron backend, install its companion runtime in a second worker environment.

```bash
uv venv --python 3.12 .venv/alignment-runtimes/nemotron
uv pip install --python .venv/alignment-runtimes/nemotron/bin/python fugashi unidic-lite 'https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2/resolve/9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1/companion/dist/nemotron_fa_ultra-0.7.0-py3-none-any.whl'
```

`SEGMENTWRIGHT_COHERE_PYTHON` and `SEGMENTWRIGHT_NEMOTRON_PYTHON` can select existing worker
interpreters. The corresponding `_MODEL` variables accept local checkpoint directories.
Parakeet runs in the main environment with NeMo. All three backends use the selected device.

The FireRedVAD model files are also downloaded automatically by default from Hugging Face
(`FireRedTeam/FireRedVAD`) to `~/.cache/segmentwright/FireRedVAD/VAD`. Use
`--no-firered-vad-auto-download` to disable this, or `--firered-vad-model-dir` to use a prepared
local model directory.

</details>

## Japanese subtitle editor

The optional `ja-classic` editor models film and TV subtitling conventions. It drafts cues, listens again when a reply seems to belong to the wrong speaker, then replays the exchange to check the neighboring lines. The parsed transcript stays intact.

```mermaid
flowchart TD
  T["Transcript and original audio"] --> A["Align words and analyze speech and language"]
  A --> D["Draft screens, line breaks and times"]
  T --> M["Analyze speakers across the recording"]
  M --> E["Match turns to text and edit nearby cues"]
  D --> E
  E --> C["Optimize neighboring display times"]
  C --> K["Listen again to selected short exchanges"]
  K --> V["Review changes, revert damage and retime"]
  V --> S["Check text and times, write SRT"]
```

| An editor would… | Segmentwright uses |
| --- | --- |
| Check what was said and when | The chosen transcript for the words, Cohere for alignment, speech and voice activity for context |
| Fit the dialogue on screen | Language and acoustic models to choose one or two lines of up to 16 characters each |
| Listen for a short answer from someone else | MOSS across the recording, then Kanaria on selected excerpts to test the proposed split |
| Replay the result | Joint timing and local checks for lost speech, early replies and damage to adjacent cues |

Two speakers can share a marked cue or appear on separate screens. If a voice is missing from the transcript, the editor cannot add its words.

You need a CUDA GPU with bfloat16 support and access to `ja-integrated` v1.0.2. After [installation and verification](docs/JAPANESE.md#install-on-linux), run the following from the checkout.

```bash
.venv/bin/segmentwright input.mp4 output.srt --transcript transcript.json --segmentation ja-classic
```

[Architecture and examples](docs/JAPANESE.md#how-the-editor-works) · [Speaker diagnostics](docs/JAPANESE.md#review-the-output) · [Training guide](docs/ja-training.md)

## Tips

### Transcribe once and reuse the text

```bash
segmentwright input.mkv transcript.json --transcribe-only
segmentwright input.mkv auto.srt --transcript transcript.json
segmentwright input.mkv lines.srt --transcript transcript.json --segmentation keep-lines
segmentwright input.mkv split.srt --transcript transcript.json --segmentation llm
```

The JSON keeps chunk times and line breaks. Export skips segmentation, alignment and SRT generation. Use `--cache-dir DIR` to reuse matching transcripts or `--artifacts DIR` to keep diagnostics, including Gemini token usage.

<details>
<summary>Transcript JSON format and chunk limits</summary>

Use a saved Scribe v1 transcript or generate the same JSON format with another ASR tool.
The original JSON is preserved. The default editor may merge a nonempty chunk
shorter than 500 ms with a contiguous neighbor. It joins input lines without a
separator for Japanese and Mandarin and with a space for the other languages.
It records merges in
`external_transcript/speech-syntax_merges.json` with `--artifacts DIR`. The classic
Japanese editor has its own [reading limits](docs/JAPANESE.md#short-imported-chunks).

Scribe 0.7.1 and later can [share verified model weights](docs/JAPANESE.md#shared-external-weights)
with Segmentwright. The default Cohere aligner can reuse the shared weights when no
explicit or runtime-local model is configured.

For built-in Gemini transcription, Segmentwright plans chunks at 180 seconds by default
(`--target-chunk-sec 180`, `--max-chunk-sec 180`). External transcript JSON uses the chunk times you
provide. Very long chunks can increase forced-alignment VRAM use, so keep external transcript
chunks reasonably sized for your GPU. If alignment runs out of memory, split the transcript into
shorter chunks.

```json
{
  "version": 1,
  "language": "ja",
  "chunks": [
    {
      "id": "chunk_0001",
      "start": 0.0,
      "end": 4.0,
      "text": "窓を開けてもいい？\nどうぞ。"
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `version` | Format version. Use `1`. |
| `language` | A [source language code](#source-languages). |
| `chunks` | Ordered transcript chunks. |
| `start` | Chunk start time in media seconds. |
| `end` | Chunk end time in media seconds. |
| `text` | Transcript text for that chunk. Empty text is allowed for no-speech chunks. |

Optional chunk fields such as `source`, `confidence`, or `notes` may be present. Segmentwright keeps
only the fields it needs.

</details>

<details>
<summary>Upgrading existing commands</summary>

### Choosing the engine

The default is now `speech-syntax` for all ten languages with Gemini, a compatible Scribe
source or `--transcript`. Saved per-language engine settings in the environment and API
key file are ignored. Keep your API keys in place. Use `--segmentation` for each job
that needs a different engine. The previous engine names are no longer accepted.

If a script reads `episode.speakers.json` next to `episode.srt`, add `--artifacts run`
and read `run/speakers.json` instead. Segmentwright leaves existing files at the old
location untouched, even with `--overwrite`.

| If you used | Use now |
| --- | --- |
| Gemini with the previous default or `direct` | `--segmentation keep-lines` |
| Scribe or imported JSON with the previous default, `gemma` or `resegmentation` | `--segmentation llm` |
| `integrated` or a saved selection of the Japanese editor | `--segmentation ja-classic` |
| `--integrated-model-dir DIR` | `--segmentation ja-classic --ja-classic-model-dir DIR` |

For 0.2.x commands remove `--preset`. Use `--segmentation keep-lines` for the former
`quality-baseline` behavior. To reproduce `lite-experimental`, specify
`--gemini-model gemini-3.5-flash-lite --segmentation llm`.

### Upgrading from Scribe 0.7.1

Run `uv sync --locked --extra ja` in the Segmentwright checkout. Keep any standalone Scribe environment separate
to avoid overlapping console scripts. Both commands ship with Segmentwright 0.5.1.
The compatibility command still reads the original Scribe env file and writes JSON by default.

| Scribe command | Unified command |
| --- | --- |
| `segmentwright-scribe in.wav out.json` | `segmentwright in.wav out.json --asr openrouter --transcribe-only` |
| `segmentwright-scribe in.wav out.json --model ID` | `segmentwright in.wav out.json --asr openrouter --openrouter-model ID --transcribe-only` |
| `segmentwright-scribe in.wav out.json --preset NAME` | `segmentwright in.wav out.json --asr NAME --transcribe-only` |
| `segmentwright-scribe local doctor --preset NAME` | `segmentwright models asr doctor NAME` |

</details>

<details>
<summary>Transcription-only environment without the alignment packages</summary>

For a separate source-only transcription environment without NeMo or the alignment packages,
use the locked `transcription` dependency group. It installs dependencies only. Run the
module from the checkout with Python 3.12 and FFmpeg installed.

```bash
UV_PROJECT_ENVIRONMENT=.venv-transcription uv sync --locked --only-group transcription
PYTHONPATH=src .venv-transcription/bin/python -m segmentwright.cli input.wav out.json --asr openrouter --transcribe-only
```

</details>

<details>
<summary>Diagnostics, recovery and timing records</summary>

Use the same `--cache-dir` to reuse matching transcripts. Gemini cache keys include the
engine choice. To reuse the text across different engines, export a transcript first.
With `--artifacts run`, a Scribe
subtitle job retains `run/asr/transcript_chunks.json` before segmentation. If alignment fails,
resume with `--transcript run/asr/transcript_chunks.json` and the same media in a new work
directory. For example, use `--segmentation keep-lines` to skip resegmentation. Without
`--artifacts`, temporary files are removed even on failure.

Important preserved artifact files include `run_config.json`, `run_summary.json`,
`chunk_manifest.json`, `transcripts.json`, `token_usage.json`, `alignment.json`, `qa_report.json`,
`retry_trace.json`, and `errors.json` when a run fails. Check `run_config.json` for retry settings,
`retry_trace.json` for scheduling decisions and budget skips, and `run_summary.json` for totals.

For `keep-lines` and `llm`, Segmentwright joins punctuation-only lines to neighboring text in
the same chunk, even with `--no-repair`. For example, separate lines `青い鳥!` and `?`
become one cue, `青い鳥!?`. Opening brackets and leading punctuation attach to the
following line when possible. A chunk containing only punctuation produces a warning
and no timed cue. The original transcript remains in `transcripts.json`.

In `alignment.json`, `punctuation` maps each detached mark's source line to its
alignment line, or to null when there is no text. Source lines are numbered from 1
within the chunk after segmentation and before joining punctuation. Alignment errors
include the model backend, chunk ID and time range. When the backend identifies
specific lines, the console shows the first one and `errors.json` lists all of them
under `error.alignment.failed_lines`.

In `alignment.json`, Cohere and Nemotron store `token_spans` on each entry in `records`.
Parakeet stores them on each entry in `line_spans`. These are the original alignment units
in seconds from the start of the source media. Timing repair may move a subtitle boundary
past an original unit. Unit sizes vary by model and language. A null score means the
aligner supplied no unit score.

`final_assembly.json` records the final onset decisions under `onset_repair`. With
`--repair`, the last speech region overlapping a cue becomes a candidate if it
starts at least 400 ms after the cue starts. The `corrections` and `holds` lists
give the one-based SRT cue number, original start, corrected or proposed start
and reason for each decision. For example, `short_first_unit` means the first
alignment unit lasted less than 500 ms and the original start was kept. The final
`qa_report.json` uses the assembled subtitle times. Chunk diagnostics retain the
alignment results from before the final onset check.

</details>

<details>
<summary>Command-line reference</summary>

### Main Options

| Flag | Description |
| --- | --- |
| `INPUT` | Input audio or video file. Supported extensions: `.mp4`, `.mkv`, `.mov`, `.webm`, `.mp3`, `.m4a`, `.wav`. |
| `OUTPUT` | Output `.srt` path or `.json` with `--transcribe-only`. |
| `--transcribe-only` | Export the selected ASR result as version 1 JSON for later use with `--transcript`. |
| `--version` | Print the installed version and exit. |
| `--env-file` | Read API keys from this file. Defaults to `~/.segmentwright/.env`. |
| `--language` | Use a [source language code](#source-languages). Defaults to `ja` unless the transcript provides a language. |
| `--overwrite` | Replace an existing output file, and allow reuse of a non-empty explicit artifacts directory. |
| `--verbose` | Show detailed Segmentwright and third-party model logs in the terminal. |
| `--device` | Choose `cuda` (default for `speech-syntax` and Cohere) or `cpu`. The `auto` setting follows each engine’s default. `ja-classic` requires CUDA. |
| `--cohere-batch-size N` | Initial Cohere transcription batch size. Defaults to 8 on CUDA or 1 on CPU. |
| `--speech-batch-size N` | Limit MOSS and Cohere verification batches in `speech-syntax`. |

### Scribe transcription

See [sources](#usage) for `--asr`, `--list-asr` and OpenRouter options.

| Flag | Purpose |
| --- | --- |
| `--timeout-sec` | Per-request or worker timeout in seconds. |
| `--max-request-retries` | OpenRouter request retries, default 3. |
| `--haas-batch-size` | Haas batch size, default 4. |
| `--no-haas-speaker-split` | Use FireRedVAD alone for Haas chunks. |

Haas targets 25 seconds with a 29.5 second limit. Cohere and Kanaria default to a
32 second limit. Granite uses its own 17 second target and 20 second maximum.

### Gemini Transcription

These flags apply only to the Gemini source.

| Flag | Description |
| --- | --- |
| `--gemini-model` | Select the Gemini transcription model. Defaults to `gemini-4-hydrogen`. |
| `--prompt-preset` | Built-in prompt: `subtitle-lines` or `plain-transcript`. |
| `--prompt-file` | Read a custom UTF-8 prompt from a file. Mutually exclusive with `--prompt-text`. |
| `--prompt-text` | Use a custom prompt string. Mutually exclusive with `--prompt-file`. |
| `--response-format` | Gemini response format: `json_lines` or `plain_text`. |
| `--gemini-thinking-level`, `--thinking-level` | Optional Gemini thinking level: `minimal`, `low`, `medium`, or `high`. |
| `--gemini-temperature`, `--temperature` | Optional Gemini sampling temperature. Valid range: `0.0` to `2.0`. |

### External Transcript Input

| Flag | Description |
| --- | --- |
| `--transcript` | Use a pre-generated chunk-level transcript JSON and skip Gemini. |
| `--strict-transcript-chunks` | Treat transcript chunk validation warnings as errors. |
| `--transcript-chunk-warning-sec` | Warn when an imported transcript chunk is longer than this many seconds. Default: same as `--max-chunk-sec`. |

### Segmentation and Ollama

With `speech-syntax` and `ja-classic`, each line of a marked two-speaker cue gets a
`- ` prefix. Use `--no-speaker-markers` to disable this formatting. The editor still
checks speaker changes. For a per-cue record of those decisions, use
`--artifacts DIR` and open `DIR/speakers.json`.

| Flag | Description |
| --- | --- |
| `--segmentation` | Choose `speech-syntax` (default), `llm`, `keep-lines` or `ja-classic` (Japanese only). |
| `--save-analysis FILE` | Save reusable speech and syntax data along with a successful SRT job. Use [`segmentwright render`](#reuse-speech-analysis-for-different-subtitle-layouts) for subsequent layouts. |
| `--subtitle-style` | Choose `standard` (default) or `compact` for single-line subtitles. |
| `--max-chars-per-line N` | Maximum source characters per displayed line, including spaces and dialogue markers. |
| `--max-lines N` | Override the style's line limit with one or two lines per cue. |
| `--max-cps CPS` | Target maximum source characters per second. Fast speech can trigger a warning and a faster rate for that chunk. |
| `--strict-cps` | Stop if the reading rate cannot be met. |
| `--min-cue-duration SEC`, `--max-cue-duration SEC` | Override the style's minimum and maximum cue duration in seconds. |
| `--ja-classic-model-dir` | Use a verified local Japanese bundle at this path with `--segmentation ja-classic`. |
| `--speaker-markers`, `--no-speaker-markers` | Enable or disable two-speaker prefixes in the two editors’ SRT output. Enabled by default. |
| `--resegmentation-model`, `--ollama-model` | Ollama model for local resegmentation. Default: `gemma4:12b`. |
| `--resegmentation-ollama-url` | Ollama base URL. Default: `http://localhost:11434`. |
| `--resegmentation-prompt` | Local segmentation prompt: `short`, `medium`, `long`, or `full`. Default: `medium`. |
| `--no-resegmentation-preserve-line-breaks` | Allow local resegmentation to merge across existing line boundaries. By default, original line boundaries are mandatory and the local LLM can only add splits within them. |
| `--resegmentation-max-retries` | Maximum local resegmentation retries after a quality-gate failure. Default: `3`. |
| `--ollama-auto-pull` | Pull the configured Ollama model automatically if it is missing. |
| `--ollama-start-timeout-sec` | Seconds to wait for an auto-started Ollama server. Default: `30`. |

Analysis export and the layout controls require `speech-syntax`. See
[layout options](docs/SPEECH_SYNTAX.md#layout-options) for units and limits.

With `--segmentation llm`, Segmentwright sends `think=false` and `num_ctx=4096` to Ollama. For
`gemma3:4b-it-qat` and `gemma3:12b-it-qat`, it also sends `temperature=0.0`. Other sampling
settings are left to the selected model defaults.

### Forced Alignment

The following choices apply to `llm` and `keep-lines`. Both editors use built-in Cohere alignment and handle timing internally.

| Flag | Description |
| --- | --- |
| `--repair` / `--no-repair` | Enable or skip timing correction (default on). Cohere and Nemotron verify suspect edges locally. Parakeet uses the token-gap guard. All three share the final onset check. Model decoding and SRT stabilization run in both modes. |
| `--alignment-model` | `cohere` (default), `parakeet` (legacy, ja/en only), or `nemotron` (experimental). Full checkpoint IDs are accepted and custom legacy IDs use the Parakeet loader. |

### VAD and Chunk Planning

| Flag | Description |
| --- | --- |
| `--target-chunk-sec` | Target chunk duration in seconds. Default: `180`. |
| `--max-chunk-sec` | Maximum chunk duration in seconds. Default: `180`. |
| `--min-retry-split-sec` | Minimum chunk length used when splitting a retry item. Default: `30`. |
| `--firered-vad-model-dir` | Local FireRedVAD model directory. Default: `~/.cache/segmentwright/FireRedVAD/VAD`. |
| `--no-firered-vad-auto-download` | Disable automatic FireRedVAD model download. |

### QA and Retry

| Flag | Description |
| --- | --- |
| `--long-omission-sec` | Long omission threshold in seconds. Default: `60`. |
| `--coverage-gap-merge-sec` | Merge nearby uncovered gaps within this many seconds. Default: `2`. |
| `--max-retries` | Maximum Gemini retry passes for flagged chunks. Default: `1`. |
| `--max-split-depth` | Maximum split depth for retry chunks. Default: `2`. |
| `--max-retry-work-items` | Optional limit on additional retry children. Initial chunks do not count and default: unlimited. |

### Artifacts, Cache, and Logging

| Flag | Description |
| --- | --- |
| `--artifacts DIR` | Preserve diagnostics and intermediate files in DIR, including `speakers.json` for `speech-syntax` and `ja-classic`. By default the working directory is temporary. |
| `--cache-dir` | Store transcript cache entries outside the temporary workdir. |
| `--no-cache` | Disable transcript cache reads and writes. |
| `--force-gemini` | Force fresh Gemini calls even when cached transcripts exist. |

</details>

<details>
<summary>Troubleshooting</summary>

### FFmpeg is missing

Install FFmpeg and make sure both `ffmpeg` and `ffprobe` are available on `PATH`.

### Gemini key is missing

Check that `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set in `~/.segmentwright/.env`, or pass a
different file with `--env-file`. `--transcript` mode does not need a Gemini key.

### Ollama model is missing

Pull the model before using `--segmentation llm`.

```bash
ollama pull gemma4:12b
```

Or let Segmentwright pull it.

```bash
.venv/bin/segmentwright input.mkv output.srt --segmentation llm --ollama-auto-pull
```

### Local resegmentation runs out of RAM or VRAM

Use a smaller Ollama model.

```bash
.venv/bin/segmentwright input.mkv output.srt \
  --segmentation llm \
  --ollama-model gemma3:4b-it-qat
```

You can also use `--segmentation keep-lines` to skip local resegmentation when your transcript already
has acceptable line breaks.

### Forced alignment runs out of VRAM

For the default editor, reduce the inference batches first. This preserves the requested transcription chunk limits.

```bash
segmentwright input.mkv output.srt --asr cohere --cohere-batch-size 2 --speech-batch-size 2
```

Omit `--cohere-batch-size` with a saved transcript or other ASR. For long audio windows during Gemini transcription, you can also reduce the chunk limits.

```bash
.venv/bin/segmentwright input.mkv output.srt \
  --target-chunk-sec 60 \
  --max-chunk-sec 60
```

To keep the default editor, follow the [CPU setup](docs/SPEECH_SYNTAX.md) and use `--device cpu`. To keep supplied line breaks instead, use the [standalone aligner](#standalone-alignment).

```bash
.venv/bin/segmentwright input.mkv output.srt --segmentation keep-lines --device cpu
```

CPU alignment is usually slower.

### First run is slow

The first run may download FireRedVAD and selected alignment model files. Later runs reuse local caches unless
you change cache locations or remove the downloaded files.

### Output file or artifacts directory already exists

Pass `--overwrite` if you want Segmentwright to replace an existing output file or reuse a non-empty
explicit artifacts directory.

</details>

## License and third-party components

Segmentwright and the integrated Scribe code use the [MIT License](LICENSE).
The bundled [Haas-ASR source](src/segmentwright/scribe/haas/vendor/ORIGIN.json)
retains its [Apache-2.0 license](src/segmentwright/scribe/haas/vendor/LICENSE).
Model weights are installed separately. Public access to this repository does
not grant access to the private Japanese bundle or permission to redistribute it.

See [third-party notices](THIRD_PARTY_NOTICES.md) for component licenses,
attribution and distribution guidance. See [usage notes](DISCLAIMER.md) for
media rights, local processing and remote service considerations.
