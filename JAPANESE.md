# Japanese integrated subtitles

Use this engine for Japanese speech with a Japanese transcript. This engine needs
a CUDA GPU, the pinned Japanese bundle and two isolated Python environments. Segmentwright v0.4.0 uses
`ja-integrated` v1.0.0. Its 13 inference files are [private release assets](https://github.com/oukeidos/segmentwright-models/releases/tag/v1.0.0).
Only accounts with repository access can download them. The public source and Python
wheel contain the inference code and SHA-256 manifest. Both `direct` and `gemma` work
without this bundle.

## Choose the engine

From the project root, after installation, try a pre-existing transcript first.

```bash
.venv/bin/segmentwright episode.mkv episode.srt --transcript episode.json --segmentation integrated
```

For paid Gemini transcription followed by local processing, omit `--transcript`.
To use an installed local ASR worker, replace `--transcript episode.json` with
`--asr haas-ja`, `--asr cohere`, `--asr granite` or `--asr kanaria`.
The engine repairs short chunks on its working copy and keeps original ASR timestamps
in `--artifacts DIR` under `asr/transcript_chunks.json`.
Built-in transcription defaults to `direct`, while `--transcript` defaults to `gemma`.
To make the integrated engine your Japanese default, add `SEGMENTWRIGHT_JA_SEGMENTATION=integrated` to
`~/.segmentwright/.env`. This also applies to imported Japanese transcripts. Explicit
`--segmentation` options override the setting for a single run.

| Selection | Japanese | English |
| --- | --- | --- |
| `integrated` | Integrated | Error |
| `gemma` | Gemma through Ollama | Gemma through Ollama |
| `direct` | Supplied lines | Supplied lines |

The language comes from `--language` or the imported document. The default for built-in
transcription is Japanese. Conflicting transcript language declarations are rejected.
Missing models cause an error without switching engines. Use `--segmentation direct`
to keep the supplied lines or `--segmentation gemma` to use Ollama for that run.

The integrated engine requests Hydrogen JSON lines by default. Each chunk's
line breaks are removed before prediction. Text is preserved after transcript parsing.
The integrated worker uses the audio and text within that chunk to choose both line breaks
and screen changes. It uses its own Cohere alignment, timing and seam protection. Standard
onset repair, custom alignment backends and Ollama options do not apply. Empty chunks
produce no cues. Chunks need enough audio for at least 500 ms per cue and 14 characters
per second. Large transcript gaps and chunks spanning long musical sections warrant review.

### Short imported chunks

With `--transcript`, the integrated engine checks the available audio before inference.
For a nonempty chunk below 500 ms or above 14 characters per second it joins the
fewest adjacent chunks needed to meet these minimums, preferring nonempty neighbors
and then shorter spans. It never crosses a gap greater than 50 ms or an intervening
empty chunk. If no feasible group exists, the error identifies the affected chunk.
Individual cue timing after decoding may still require additional time.

The original JSON and ASR cache remain unchanged. With `--artifacts DIR`,
`external_transcript/normalized.json` retains the input boundaries and
`external_transcript/integrated_merges.json` lists each group's original IDs,
timestamps and character counts. The processing manifest uses the first ID in each
group. Direct alignment, Gemma and built-in transcription keep their existing behavior.

## Install on Linux

Use the repository lock file with Python 3.12. Install FFmpeg as described in the
[main guide](README.md). Keep the audio libraries separate from the text model runtime.
Install the audio overlay into an empty target when provisioning a new machine.

```bash
uv sync --locked --extra ja
uv pip install --python .venv/bin/python --target .venv/alignment-runtimes/cohere/lib -r requirements-ja-audio.txt
uv venv --python 3.12 .venv/alignment-runtimes/ginza
uv pip install --python .venv/alignment-runtimes/ginza/bin/python -r requirements-ja-ginza.txt
```

## Install the private model bundle

Run these commands from the product checkout after setting up the runtimes. Install the
[GitHub CLI](https://cli.github.com/) and sign in with `gh auth login` if necessary.
The account must have read access to `oukeidos/segmentwright-models`.

```bash
gh auth status
.venv/bin/segmentwright models install ja-integrated --github --external
.venv/bin/segmentwright models verify ja-integrated --external
```

- `--github` uses the GitHub CLI login to fetch the exact release pinned by this product.
  It verifies file sizes and SHA-256 hashes before moving the bundle into the cache.
  A valid existing bundle is reused. An invalid one is left untouched and reported.
- `--external` also retrieves any missing pinned Cohere, Nemotron diarization and
  FireRedVAD files from Hugging Face. The private release contains none of these files.
- `models status` checks sizes. `models verify` checks SHA-256 with no downloads.
  The bundle needs about 1.98 GiB and external weights about 4.38 GiB, in addition
  to dictionaries and Python packages.

If GitHub returns 404, check which account is active and whether it can read the private
repository. A source archive contains no weights. For a manual or offline installation,
copy all 13 release assets to one directory and point `--source` at it. If the external
files are already installed, the following commands require no network access.

```bash
.venv/bin/segmentwright models install ja-integrated --source /path/to/ja-integrated-1.0.0
.venv/bin/segmentwright models verify ja-integrated --external
```

### Shared external weights

`models install --external` can seed or reuse the shared cache for Cohere and Nemotron
diarization. Existing Scribe installations can share weights through the unified CLI.
Run the matching share command for each installed preset. New installations use the cache automatically.

```bash
.venv/bin/segmentwright models install --external
.venv/bin/segmentwright models asr share cohere
.venv/bin/segmentwright models asr share haas-ja
```

The cache normally lives in `~/.cache/segmentwright/shared`. It follows `XDG_CACHE_HOME`
or an explicit `SEGMENTWRIGHT_SHARED_MODEL_DIR` set for both processes. The full SHA-256
manifest identifies each set, even across upstream revisions. Treat linked files as
read-only. Hard links save disk space on the same filesystem. If linking is unavailable,
new installations may need their own copies. Model location overrides take priority.
The private Japanese bundle, inference runtimes and Nemotron forced aligner stay separate.

## Model and runtime locations

| Location | Override |
| --- | --- |
| `~/.cache/segmentwright/models/ja-integrated/1.0.0` | `--integrated-model-dir` or `SEGMENTWRIGHT_JA_MODEL_DIR` |
| Audio overlay | `SEGMENTWRIGHT_JA_COHERE_LIB` |
| GiNZA interpreter | `SEGMENTWRIGHT_GINZA_PYTHON` |
| Cohere checkpoint | `SEGMENTWRIGHT_COHERE_MODEL` |
| Nemotron diarization snapshot | `SEGMENTWRIGHT_DIARIZATION_MODEL` |
| FireRedVAD checkpoint | `--firered-vad-model-dir` |

Once provisioned, the integrated worker runs offline. With an external transcript, Gemini
and Ollama are both skipped. Use `--no-firered-vad-auto-download` to disable the shared
front end's automatic VAD download on machines with an incomplete cache.

## Review the output

For a confirmed two-speaker cue, the integrated SRT prefixes each line with `- `.
One-speaker, single-line and uncertain cues keep their original text. The prefix is
added after layout and timing, so it does not count toward the 16-character dialogue
limit or the reading speed. Pass `--no-speaker-markers` to omit it. JSON always stores
the original dialogue without added markers.

Alongside `episode.srt`, `episode.speakers.json` records one entry per displayed cue.
Times are absolute milliseconds. For a two-line cue, `speaker_count` is 1, 2 or null
when uncertain. Check `needs_review`, `best_guess` and `two_speaker_score` before using
a guess. These are local same/different judgments, not persistent speaker identities.
A single line has no speaker-count judgment. Playback does not require the JSON.

A `timing_warning` of `no_speech_overlap` means speech detection found no overlap.
`no_lexical_target` marks a punctuation-only fallback. Neither is a reason to move
a cue automatically. Music, sound effects and missed speech can mislead the detector.
A missing warning is no guarantee of alignment. Check the audio around pauses and credits.

Pass `--artifacts DIR` to preserve diagnostics including `integrated.json`, with per-chunk
character positions, draft and connected times, and speaker details. Add the chunk's
`offset_ms` to get media time. Diagnostics may include audio and transcript text.
