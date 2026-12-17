# Segmentwright

Segmentwright is a subtitle pipeline that starts from speech transcripts. It can split transcript
text into subtitle segments with a local model, then uses forced alignment to assign timestamps and
write an SRT file.

Segmentwright addresses a practical gap in Gemini 3-class speech transcription: the text can be
accurate, while direct timestamp output is often unreliable for subtitles. It treats the ASR model
as a transcript generator, then uses local segmentation and forced alignment to build SRT
timestamps.

Segmentwright supports Japanese and English. Use Gemini for transcription or supply a
chunk-level JSON file with `--transcript` to skip Gemini.

## Choose a segmentation engine

Built-in transcription defaults to **`direct`**. Segmentwright aligns the subtitle lines
returned by `gemini-4-hydrogen`. Use `--gemini-model` to change the transcription model.

Imported transcripts (`--transcript`) default to **`gemma`**. Install Ollama for local
resegmentation or use `--segmentation direct` to keep existing lines.

| `--segmentation` | Built-in transcript | How subtitles are made |
| --- | --- | --- |
| `direct` | JSON lines | Align the lines supplied by Gemini or the imported transcript. No Ollama required. |
| `gemma` | Plain text | Ollama runs `gemma4:12b` with the `medium` prompt before alignment. |
| `integrated` (Japanese only) | JSON lines | A [separately installed local engine](JAPANESE.md) uses speech and text to choose screen breaks, line breaks, timing and two-line speaker labels. Requires CUDA and access to the private model bundle. |

For `integrated`, follow the [Japanese runtime setup](JAPANESE.md#install-on-linux)
first. With GitHub CLI access to the private release, run
`.venv/bin/segmentwright models install ja-integrated --github --external`.
The [installation guide](JAPANESE.md#install-the-private-model-bundle) covers
verification and offline installation. The other engines need no GitHub login.

### Per-user defaults

To use the integrated engine for Japanese and keep the English defaults, add this line to
`~/.segmentwright/.env` after installing the [Japanese bundle](JAPANESE.md).

```dotenv
SEGMENTWRIGHT_JA_SEGMENTATION=integrated
```

To change the English default separately, set `SEGMENTWRIGHT_EN_SEGMENTATION`.
A command-line `--segmentation` choice takes priority, followed by the matching process
environment variable, the selected env file and finally the input-specific default.
Each language setting applies to both input types. Use `--env-file` to replace
the default file for that run. Imported transcripts supply the language when `--language` is
omitted. Built-in transcription defaults to Japanese. A missing bundle or an unsupported
language stops the run without switching engines. `--transcribe-only` ignores engine defaults.

### Upgrading to 0.3.x

Remove `--preset` from existing commands. Use `--segmentation direct` to keep the former
`quality-baseline` behavior. To reproduce `lite-experimental`, specify
`--gemini-model gemini-3.5-flash-lite --segmentation gemma`. Replace the preview's
`auto` selection with the settings above. The old `resegmentation` spelling is an alias
for `gemma`. Prompt and response format overrides remain available.

## Pipeline Overview

Segmentwright separates transcription from timing.

```text
media
  -> normalize audio
  -> detect speech regions
  -> get transcript chunks
  -> split transcript text into subtitle segments
  -> forced-align segments to audio
  -> write SRT
```

The transcript source can be Gemini or an external JSON file. Gemini is never asked to produce final
timestamps. The selected backend aligns the supplied text to the audio locally. Legacy Parakeet
derives line boundaries from CTC token spans. Cohere Transcribe 2.0 uses CTC alignment followed by
a learned boundary head. Nemotron Ultra V2 combines CTC alignment with learned boundary estimates.
These model-level operations also run with `--no-repair`, which skips Segmentwright’s own timing
corrections.

With repair enabled, all aligners share a final check for subtitles that start too early.
The check moves the start to a later speech onset only when the first alignment unit
spans the pause and the surrounding speech supports the move. It preserves the subtitle
text and end time and requires no extra model calls.

Supported languages:

| Language | Code | Default alignment model | Legacy Parakeet |
| --- | --- | --- | --- |
| Japanese | `ja` | Cohere Transcribe 2.0 2B | `nvidia/parakeet-tdt_ctc-0.6b-ja` |
| English | `en` | Cohere Transcribe 2.0 2B | `nvidia/parakeet-ctc-0.6b` |

## Installation

Segmentwright uses Python 3.12 and `uv`.

### 1. Clone the repository

```bash
git clone https://github.com/oukeidos/segmentwright.git
cd segmentwright
```

### 2. Install Python dependencies

```bash
uv sync
```

### 3. Install FFmpeg

Install FFmpeg separately and make sure `ffmpeg` and `ffprobe` are available on `PATH`.

### 4. Configure a Gemini API key

Built-in Gemini transcription needs a Gemini API key. External transcript mode does not call Gemini
and does not need this key. If the file already exists, edit it in place to preserve your
key and language settings.

macOS or Linux:

```bash
mkdir -p ~/.segmentwright
test -e ~/.segmentwright/.env || cp .env.example ~/.segmentwright/.env
chmod 600 ~/.segmentwright/.env
```

Env file path:

```text
~/.segmentwright/.env
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.segmentwright"
if (-not (Test-Path "$env:USERPROFILE\.segmentwright\.env")) {
    Copy-Item .env.example "$env:USERPROFILE\.segmentwright\.env"
}
```

Env file path:

```text
%USERPROFILE%\.segmentwright\.env
```

On shared machines, restrict this file to your user account with your operating system's normal file
permission tools.

Set one of these values in the env file:

```text
GEMINI_API_KEY=...
GOOGLE_API_KEY=...
```

### 5. Install Ollama only if you use Gemma

Gemma resegmentation uses Ollama. Install Ollama separately, then pull a model:

```bash
ollama pull gemma4:12b
```

`gemma4:12b` is the default local resegmentation model. For lower-spec machines, use
`gemma3:4b-it-qat`:

```bash
ollama pull gemma3:4b-it-qat
```

Segmentwright can use an already-running local Ollama server. If no local server is reachable, it
starts `ollama serve` for the resegmentation stage. It does not install Ollama. It does not pull
models unless `--ollama-auto-pull` is passed.

### 6. First-run model downloads

Cohere loads its checkpoint from Hugging Face on first use. Install the Cohere worker in
the project virtual environment after `uv sync`. Its Transformers dependency is isolated from NeMo.

```bash
uv venv --python 3.12 .venv/alignment-runtimes/cohere
uv pip install --python .venv/alignment-runtimes/cohere/bin/python -r requirements-cohere.txt
```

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

## Basic Usage

### Gemini Backend

Default Japanese run:

```bash
uv run segmentwright input.mkv output.srt
```

English run:

```bash
uv run segmentwright input.mkv output.srt --language en
```

Override the saved engine for a single run. The integrated example requires the
[Japanese installation](JAPANESE.md).

```bash
uv run segmentwright input.mkv output.srt --segmentation gemma
uv run segmentwright input.mkv output.srt --segmentation direct
uv run --extra ja segmentwright input.mkv output.srt --segmentation integrated
```

Preserve diagnostic artifacts:

```bash
uv run segmentwright input.mkv output.srt --artifacts artifacts/run-001
```

Without `--artifacts`, intermediate audio chunks, transcripts, logs, and diagnostics are temporary
and are deleted after the run.

### Export a Gemini Transcript

Transcribe once and reuse the JSON with the same media:

```bash
uv run segmentwright input.mkv transcript.json --transcribe-only
uv run segmentwright input.mkv direct.srt --transcript transcript.json --segmentation direct
uv run segmentwright input.mkv resegmented.srt --transcript transcript.json --segmentation gemma
```

The first command runs media normalization, VAD, chunk planning and Gemini transcription.
It writes the version 1 JSON described below, preserving chunk times and line breaks.
Silent chunks have empty text. The output persists even without `--artifacts`.
Use `--artifacts` to keep diagnostics including `token_usage.json`, or `--cache-dir` to
reuse transcription results across runs.

Export skips Ollama, forced alignment, alignment-based retries and SRT generation.
Use `--segmentation` and `--alignment-model` on the later import command.
Direct alignment works best when the transcript already has subtitle-sized lines.

### External Transcript Scripts

You can use any external ASR script if it writes a chunk-level transcript JSON file.

```bash
uv run segmentwright input.mkv output.srt --transcript transcript.json
```

In this mode Segmentwright skips Gemini and uses the chosen engine to process the supplied
transcript chunks and write SRT. Gemma preserves line breaks by default and can add new
breaks within long paragraphs. Use `--segmentation direct` to skip resegmentation.

[Segmentwright Scribe](https://github.com/oukeidos/segmentwright-scribe) presets belong
on the transcription command. Pass the resulting v1 JSON unchanged. The Japanese
integrated engine [joins infeasible imported chunks](JAPANESE.md#short-imported-chunks)
before inference. Scribe 0.7.1 and later can [share verified model weights](JAPANESE.md#shared-external-weights)
with Segmentwright. The default Cohere aligner can reuse the shared weights when no
explicit or runtime-local model is configured.

For built-in Gemini transcription, Segmentwright plans chunks at 180 seconds by default
(`--target-chunk-sec 180`, `--max-chunk-sec 180`). External transcript JSON uses the chunk times you
provide. Very long chunks can increase forced-alignment VRAM use, so keep external transcript
chunks reasonably sized for your GPU. If alignment runs out of memory, split the transcript into
shorter chunks.

Transcript JSON format:

```json
{
  "version": 1,
  "language": "ja",
  "chunks": [
    {
      "id": "chunk_0001",
      "start": 0.0,
      "end": 145.792,
      "text": "ここにこの区間の転写テキスト..."
    }
  ]
}
```

Required fields:

| Field | Meaning |
| --- | --- |
| `version` | Format version. Use `1`. |
| `language` | `ja` or `en`. |
| `chunks` | Ordered transcript chunks. |
| `start` | Chunk start time in media seconds. |
| `end` | Chunk end time in media seconds. |
| `text` | Transcript text for that chunk. Empty text is allowed for no-speech chunks. |

Optional chunk fields such as `source`, `confidence`, or `notes` may be present. Segmentwright keeps
only the fields it needs.

## Flag Reference

### Main Options

| Flag | Description |
| --- | --- |
| `INPUT` | Input audio or video file. Supported extensions: `.mp4`, `.mkv`, `.mov`, `.webm`, `.mp3`, `.m4a`, `.wav`. |
| `OUTPUT` | Output `.srt` path or `.json` with `--transcribe-only`. |
| `--transcribe-only` | Export Gemini transcription as version 1 JSON for later use with `--transcript`. |
| `--version` | Print the installed version and exit. |
| `--env-file` | Read engine defaults and the Gemini API key from this file. Defaults to `~/.segmentwright/.env`. |
| `--language` | Source speech language: `ja` or `en`. Default: `ja`, unless `--transcript` provides a language. |
| `--overwrite` | Replace an existing output file, and allow reuse of a non-empty explicit artifacts directory. |
| `--verbose` | Show detailed Segmentwright and third-party model logs in the terminal. |
| `--device` | Local alignment device: `auto`, `cuda`, or `cpu`. Default: `auto`. |

### Gemini Transcription

These flags apply only when `--transcript` is not used.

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

Japanese integrated SRTs mark each line of a confirmed two-speaker cue with `- `.
Use `--no-speaker-markers` to disable this formatting. Speaker JSON keeps the source text.

| Flag | Description |
| --- | --- |
| `--segmentation` | Choose `direct` (built-in default), `gemma` (`--transcript` default) or `integrated` (Japanese only). |
| `--integrated-model-dir` | Use a verified local Japanese model bundle at this path. |
| `--speaker-markers`, `--no-speaker-markers` | Enable or disable two-speaker prefixes in integrated SRT output. Enabled by default. |
| `--resegmentation-model`, `--ollama-model` | Ollama model for local resegmentation. Default: `gemma4:12b`. |
| `--resegmentation-ollama-url` | Ollama base URL. Default: `http://localhost:11434`. |
| `--resegmentation-prompt` | Local segmentation prompt: `short`, `medium`, `long`, or `full`. Default: `medium`. |
| `--no-resegmentation-preserve-line-breaks` | Allow local resegmentation to merge across existing line boundaries. By default, original line boundaries are mandatory and the local LLM can only add splits within them. |
| `--resegmentation-max-retries` | Maximum local resegmentation retries after a quality-gate failure. Default: `3`. |
| `--ollama-auto-pull` | Pull the configured Ollama model automatically if it is missing. |
| `--ollama-start-timeout-sec` | Seconds to wait for an auto-started Ollama server. Default: `30`. |

For Gemma resegmentation, Segmentwright sends `think=false` and `num_ctx=4096` to Ollama. For
`gemma3:4b-it-qat` and `gemma3:12b-it-qat`, it also sends `temperature=0.0`. Other sampling
settings are left to the selected model defaults.

### Forced Alignment

| Flag | Description |
| --- | --- |
| `--repair` / `--no-repair` | Enable or skip timing correction (default on). Cohere and Nemotron verify suspect edges locally. Parakeet uses the token-gap guard. All three share the final onset check. Model decoding and SRT stabilization run in both modes. |
| `--alignment-model` | `cohere` (default), `parakeet` (legacy, chosen by language), or `nemotron` (experimental). Full checkpoint IDs are accepted; custom legacy IDs use the Parakeet loader. |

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
| `--max-retry-work-items` | Optional limit on additional retry children. Initial chunks do not count; default: unlimited. |

### Artifacts, Cache, and Logging

| Flag | Description |
| --- | --- |
| `--artifacts` | Preserve diagnostic artifacts and intermediate work files at this path. Default: temporary workdir, deleted after the run. |
| `--cache-dir` | Store transcript cache entries outside the temporary workdir. |
| `--no-cache` | Disable transcript cache reads and writes. |
| `--force-gemini` | Force fresh Gemini calls even when cached transcripts exist. |

Important preserved artifact files include `run_config.json`, `run_summary.json`,
`chunk_manifest.json`, `transcripts.json`, `token_usage.json`, `alignment.json`, `qa_report.json`,
`retry_trace.json`, and `errors.json` when a run fails. Retry configuration is recorded in
`run_config.json`; generation-level scheduling decisions and budget skips are recorded in
`retry_trace.json`; aggregate retry counts are recorded in `run_summary.json`.

Before alignment, Segmentwright joins punctuation-only lines to neighboring text in
the same chunk, even with `--no-repair`. For example, separate lines `春日君!` and `?`
become one cue, `春日君!?`. Opening brackets and leading punctuation attach to the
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

## Troubleshooting

### FFmpeg is not found

Install FFmpeg and make sure both `ffmpeg` and `ffprobe` are available on `PATH`.

### Gemini key is not found

Check that `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set in `~/.segmentwright/.env`, or pass a
different file with `--env-file`. `--transcript` mode does not need a Gemini key.

### Ollama model is missing

Pull the model before using Gemma.

```bash
ollama pull gemma4:12b
```

Or let Segmentwright pull it:

```bash
uv run segmentwright input.mkv output.srt --segmentation gemma --ollama-auto-pull
```

### Local resegmentation runs out of RAM or VRAM

Use a smaller Ollama model:

```bash
uv run segmentwright input.mkv output.srt \
  --segmentation gemma \
  --ollama-model gemma3:4b-it-qat
```

You can also use `--segmentation direct` to skip local resegmentation when your transcript already
has acceptable line breaks.

### Forced alignment runs out of VRAM

Reduce chunk size so the alignment model processes shorter audio windows:

```bash
uv run segmentwright input.mkv output.srt \
  --target-chunk-sec 60 \
  --max-chunk-sec 60
```

If GPU memory is still too small, try CPU alignment:

```bash
uv run segmentwright input.mkv output.srt --device cpu
```

CPU alignment is usually slower.

### First run is slow

The first run may download FireRedVAD and selected alignment model files. Later runs reuse local caches unless
you change cache locations or remove the downloaded files.

### Output file or artifacts directory already exists

Pass `--overwrite` if you want Segmentwright to replace an existing output file or reuse a non-empty
explicit artifacts directory.
