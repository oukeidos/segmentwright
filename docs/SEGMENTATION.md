# Optional subtitle engines

Segmentwright uses [speech and syntax](SPEECH_SYNTAX.md) by default.
Choose a different engine with `--segmentation` on each subtitle job.
A **cue** is one screen of text with a start and end time.

| If you want to… | Choose | How it sets the timing |
| --- | --- | --- |
| Time lines you have already edited | [`keep-lines`](#keep-existing-lines) | A standalone aligner matches each line to the recording. |
| Split long passages with Ollama | [`llm`](#split-with-a-local-llm) | The same aligner times each resulting segment. |
| Use the Japanese film and TV models | [`ja-classic`](#classic-japanese-editor) | The editor chooses lines, cue boundaries and display times together. |

The examples assume an [installed environment](INSTALLATION.md) with
`source .venv/bin/activate` and a recording with matching version 1
transcript JSON. In a fresh checkout, use `./install` in place of
`segmentwright setup`, then activate the environment. Setup prepares
the selected components. It leaves the default engine unchanged.

To transcribe during the job, replace `--transcript input.json` with an
[installed recognizer](INSTALLATION.md#local-recognizers) and the source
language, such as `--asr cohere --language ja`.
If you omit both `--transcript` and `--asr`,
Segmentwright sends the audio to Gemini, which may incur charges. Gemini
requests subtitle lines in JSON for `keep-lines` and `ja-classic`, and
plain text for `llm` by default.

## Keep existing lines

Use `keep-lines` when each transcript line should appear on its own screen.
The input chunk times tell the aligner where to look for the words.
Line breaks inside a chunk separate successive cues. A paragraph with
no breaks can become a single long cue.

```bash
segmentwright setup --segmentation keep-lines
segmentwright input.wav lines.srt --transcript input.json --segmentation keep-lines
```

For CPU alignment, add `--device cpu` to both commands. This engine
needs the [standalone aligner](#standalone-alignment) and works without
Ollama or syntax packs.

Both `keep-lines` and `llm` join punctuation-only lines to neighboring
text within the same chunk. For example, separate lines `Ready` and `?`
produce one cue, `Ready?`. Opening brackets and leading punctuation
attach to the next line when possible. A chunk containing only punctuation
produces a warning and no timed cue. This behavior also applies with
`--no-repair`.

## Split with a local LLM

Use `llm` for transcripts with long lines. Install [Ollama](https://ollama.com/)
separately. With the local server running, pull the model once.

```bash
segmentwright setup --segmentation llm
ollama pull gemma4:12b
segmentwright input.wav split.srt --transcript input.json --segmentation llm \
  --artifacts split-run
```

For each nonempty chunk, Segmentwright sends the transcript text to
Ollama for suggested breaks. It maps the breaks back onto the original
text, so edits proposed by the model do not replace the source words.
The aligner then matches these segments to the recording.

By default, the model can add breaks inside each line. If the original
breaks are arbitrary, allow a segment to span several input lines with
`--no-resegmentation-preserve-line-breaks`. Chunk boundaries still apply.

### Control the splits

Choose a prompt with `--resegmentation-prompt`. These are instructions
to the model. For explicit width, duration or reading speed limits, use
the [default editor's layout options](SPEECH_SYNTAX.md#layout-options).

| Prompt | Requested breaks |
| --- | --- |
| `short` | Split into small grammatical units, including at conjunctions. |
| `medium` (default) | Prefer punctuation and clear clause boundaries. |
| `long` | Keep short phrases and lists together. |
| `full` | Split only at sentence endings, even for long sentences. |

| Option | Behavior |
| --- | --- |
| `--ollama-model NAME` or `--resegmentation-model NAME` | Select a model. The default is `gemma4:12b`. |
| `--resegmentation-ollama-url URL` | Send the transcript to this server. The default is `http://localhost:11434`. |
| `--ollama-auto-pull` | Allow the job to download a missing model with the Ollama CLI. Off by default. |
| `--ollama-start-timeout-sec N` | Wait up to 30 seconds by default for a server started by Segmentwright. |
| `--resegmentation-max-retries N` | Retry a rejected suggestion up to three times by default. Set to `0` for one attempt. |

Segmentwright sends `think=false` and `num_ctx=4096`. For
`gemma3:4b-it-qat` and `gemma3:12b-it-qat`, it also sets
`temperature=0.0`. Other sampling settings follow the model defaults.

### Troubleshoot Ollama

- **Server unavailable.** Segmentwright can start a local server if
  `ollama` is on `PATH`. For a nonlocal URL, start the server yourself.
  Check the URL before sending sensitive transcripts.
- **Model missing.** Setup and `doctor` check the alignment environment.
  Manage Ollama separately. If a system service owns the installed model,
  start that service first. A server started under your account may have
  a different model directory.
- **Repeated rejections.** A suggestion that drops too much text or fails
  the source text check can trigger retries. After the last rejection,
  Segmentwright splits the source using punctuation and length. A server
  or model startup failure stops the job. Check `ollama/ollama.log`
  in the artifacts directory for startup and download output.
- **Insufficient memory.** Try a smaller model as shown below. The
  `--device` option controls local alignment independently of Ollama.

```bash
ollama pull gemma3:4b-it-qat
segmentwright input.wav small.srt --transcript input.json --segmentation llm \
  --ollama-model gemma3:4b-it-qat
```

In `split-run/resegmentation/chunk_*/`, compare `suggestions.json` with
`projected_segments.json` to see the proposed and applied breaks.
`text_edit_report.json` records differences in wording. In
`split-run/alignment.json`, each chunk's `segmentation.quality_gate`
records attempts and `fallback_used`.

## Classic Japanese editor

Use `ja-classic` for Japanese speech and a Japanese transcript. It requires
a CUDA GPU with native bfloat16 support and access to the private
`ja-integrated` v1.0.2 bundle. For installation from the pinned release,
sign in to the GitHub CLI with an authorized account.

```bash
segmentwright setup --segmentation ja-classic --github
segmentwright doctor --segmentation ja-classic
segmentwright episode.mkv episode.srt --transcript episode.json \
  --segmentation ja-classic --artifacts episode-run
```

For a local bundle, replace `--github` with `--source /path/to/ja-integrated-1.0.2`.
Omit the source for a verified installation. To select a different verified
directory for a job, use `--ja-classic-model-dir DIR`.

The editor removes input line breaks and uses built-in Cohere alignment.
Language and audio models arrange up to two lines of 16 characters each
per cue. MOSS checks speaker changes across the recording and Kanaria
checks selected short exchanges. The editor adjusts adjacent cue times
together and preserves the parsed words. It cannot restore missing dialogue.

Two speakers can appear in successive cues or share a cue with a `- `
prefix on both lines. Use `--no-speaker-markers` to hide the prefixes
while retaining the speaker checks. Inspect `episode-run/speakers.json`
for per-cue decisions and timing warnings, and `episode-run/integrated.json`
for the editing steps. See the [Japanese guide](JAPANESE.md) for
[short imported chunks](JAPANESE.md#short-imported-chunks),
[examples](JAPANESE.md#five-editing-examples) and
[output diagnostics](JAPANESE.md#review-the-output).

## Standalone alignment

With `keep-lines` and `llm`, choose transcription and forced alignment
independently. The recognizer supplies the words. The aligner uses those
words and the recording to locate each segment in time.

| `--alignment-model` | How it works |
| --- | --- |
| `cohere` (default) | Cohere Transcribe 2.0 2B estimates boundaries for all ten source languages. |
| `nemotron` | Experimental Nemotron Ultra V2 forced alignment uses a separate worker and checkpoint. |
| `parakeet` | Derives timing from CTC token spans. Japanese and English only. |

Repeat the backend choice during setup, checks and each job. For example,
to try Nemotron on the same lines, run the following commands.

```bash
segmentwright setup --segmentation keep-lines --alignment-model nemotron
segmentwright doctor --segmentation keep-lines --alignment-model nemotron
segmentwright input.wav timed.srt --transcript input.json --segmentation keep-lines \
  --alignment-model nemotron --artifacts timing-run
```

For a subtitle job, you can also pass the full checkpoint ID. Custom
IDs use the Parakeet loader. The first job may download model weights.
See [worker installation](INSTALLATION.md#standalone-alignment) and
[local paths](INSTALLATION.md#locations-and-overrides).

### Timing repair

`--repair` is on by default. Cohere and Nemotron recheck suspect
boundaries against nearby audio. Parakeet checks gaps between tokens.
All three can delay a cue that starts too early across a pause.
`--no-repair` skips these corrections. Decoding and SRT stabilization
still run, including the check for overlapping cues. The `ja-classic`
and `speech-syntax` editors handle timing internally.

The final check considers the last speech region overlapping each cue
if that region begins at least 400 ms after the cue starts. The start
moves only if the first alignment unit spans the pause and other timing
checks pass. For example, `short_first_unit` means the first unit lasted
less than 500 ms and the original start was kept.

### Inspect timing and failures

Use `--artifacts DIR` to keep the following files. Choose a fresh directory
for each run and keep it private. It can include media and transcript text.
Without this option, temporary files are removed even on failure.

| File | What to inspect |
| --- | --- |
| `transcripts.json` | Original parsed lines before splitting and punctuation handling. |
| `alignment.json` | Per-chunk alignment, punctuation mapping, timing units and skipped source lines. |
| `final_assembly.json` | Final timing checks. Under `onset_repair`, `corrections` lists moved starts and `holds` explains unchanged candidates by one-based cue number. |
| `qa_report.json` | Possible long omissions based on the final cue times. `chunk_qa.json` uses times before final assembly. |
| `errors.json` | When alignment fails, check the backend, chunk ID and time range under `error.alignment`. If available, `failed_lines` lists every affected line. |

In `alignment.json`, `punctuation` maps each detached mark to an alignment
line or to `null` when the chunk has no text to align. Source line numbers
start at 1 within each chunk after splitting and before punctuation joins.
Cohere and Nemotron store `token_spans` under `records`. Parakeet stores
them under `line_spans`. These times are in seconds from the start of the
media. They retain the original alignment even when repair moves a cue.
The units vary by model and language. A `null` score means the aligner
provided no score for that unit.

If alignment runs out of GPU memory, split long imported chunks into
shorter timed chunks with matching text. For Gemini transcription,
try `--target-chunk-sec 60 --max-chunk-sec 60`. Those options leave
imported timestamps unchanged. Another option is CPU alignment.

```bash
segmentwright setup --segmentation keep-lines --device cpu
segmentwright input.wav cpu.srt --transcript input.json --segmentation keep-lines --device cpu
```

If a Scribe job saved `run/asr/transcript_chunks.json` before alignment
failed, reuse that file with `--transcript` and the original recording.
Use a new artifacts directory to preserve the first diagnostic report.
