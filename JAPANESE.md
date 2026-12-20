# Japanese integrated subtitles

Use this engine for Japanese speech with a Japanese transcript. This engine needs
a CUDA GPU with bfloat16 support, the pinned Japanese bundle and the local runtimes below.
This checkout requires `ja-integrated` v1.0.2. Its 15 files include the boundary
classifier's vocabulary and the settings used for initial decoding and editor
recalculation. The trained weights and 647 input dimensions are unchanged.
Keep earlier bundles for older checkouts. If you set a model directory
override, point it at the new bundle.

Only accounts with [private repository access](https://github.com/oukeidos/segmentwright-models)
can download release assets. The public source and Python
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

### What the editor does

1. Cohere alignment, Nemotron speaker activity, speech detection and the four
   ModernBERT models provide the first layout. The segmenter and F4 timing model
   retain their original weights.
2. After the first GPU worker exits, MOSS processes the continuous source once
   in overlapping 24-second windows with a 12-second stride and end alignment.
   An unfinished window at the 512-token limit contributes no speaker evidence.
   Channel IDs are local to a window. The CPU editor matches speech to the
   original text using both spelling and UniDic readings. It preserves kana
   positions and can retry a short kanji phrase when a single alternative
   reading matches uniquely. Weak matches entirely outside the chunk are
   excluded before comparing windows.
3. The editor checks possible character boundaries, including ones inside a
   line. It can move a boundary, add a break, change a marker or split a cue.
   It recomputes F4 for changed layouts, optimizes neighboring times together
   and checks for lost speech. It can withdraw a local change and solve again.
4. Kanaria runs on CPU only for selected short turns, including when it also
   supplied the initial transcript. It can support a held edit or disprove
   a split within a word. Lack of evidence alone does not cancel an edit.
5. A review of the verified layout checks for isolated replies, repeated
   endings and lost turns. It rechecks changes against the verified timeline.
6. For a marked two-line cue with an aligned pause of at least 800 ms,
   the editor compares the shared cue with two separately timed cues at
   the same speaker boundary. It recomputes F4 and joint timing and repeats
   the review. A split must reduce early disclosure of the reply, preserve
   speech coverage and limit changes to neighboring cues. Each new cue
   must last at least 850 ms and stay within 13 characters per second.

The two auxiliary transcriptions supply evidence only. The editor preserves
the original text and forced alignment.

There is one integrated path. An unavailable required worker stops the job.
A source can finish with no accepted local edits. Neither missing dialogue
nor all overlaps can be repaired by moving breaks or changing timecodes.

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
Use separate empty targets for Cohere and MOSS. A prior installation needs
the MOSS overlay and the external installation step below even if it already
has the private bundle. The MOSS worker uses the locked host Torch and
Tokenizers packages. Keep `--no-deps` on its overlay command.
The editor reuses Fugashi and UniDic from the Japanese audio overlay.
When upgrading, use a fresh MOSS target to avoid carrying over obsolete
dictionary packages. The installer does not remove existing packages.

```bash
uv sync --locked --extra ja
uv pip install --python .venv/bin/python --target .venv/alignment-runtimes/cohere/lib -r requirements-ja-audio.txt
uv pip install --python .venv/bin/python --no-deps --target .venv/alignment-runtimes/moss/lib -r requirements-ja-moss.txt
uv venv --python 3.12 .venv/alignment-runtimes/ginza
uv pip install --python .venv/alignment-runtimes/ginza/bin/python -r requirements-ja-ginza.txt
```

## Licensing and installation scope

The public package supplies the editor, model manifests and
[third-party notices](THIRD_PARTY_NOTICES.md). Keep these distinctions in mind
when setting up another machine.

- The 14 private inference files require separate access. Keep these files,
  training data and derived checkpoints out of public packages and images.
- The MOSS snapshot includes executable Python alongside the weights. The
  model card identifies Apache-2.0. The [Apache license](licenses/Apache-2.0.txt)
  is included in this repository.
- Both the initial Kanaria preset and selective review use the same Kanaria
  v1.0 ONNX files. See the [upstream notice](licenses/kanaria/NOTICE) and
  [SB Intuitions MIT terms](licenses/kanaria/LICENSE-MIT-ModernBERT-Ja-70M.txt).
  Kanaria is required for integrated generation even when the transcript
  came from another source.
- Copying a populated cache or an environment into an offline installer
  distributes additional components. Review their terms and include the
  applicable license texts and notices with that distribution.

## Install the private model bundle

Use the offline instructions below if the pinned release is not yet available.
For a published private release, run these commands from the product checkout after
setting up the runtimes. Install the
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
- `--external` installs Cohere, Nemotron diarization, FireRedVAD, MOSS and the
  isolated Kanaria worker. Existing verified installations are reused. For an
  outdated Kanaria environment run `segmentwright models asr install kanaria`.
  MOSS loads custom Python from the verified local snapshot using
  `trust_remote_code=True` offline. Keep the model cache read-only during use.
- `models status` checks sizes. `models verify` checks SHA-256 with no downloads.
  The bundle needs about 1.98 GiB and external weights about 6.08 GiB,
  plus Kanaria (about 274 MiB of models), dictionaries and Python packages.
  A completely offline machine must already have these files and the worker
  environments. Verify the weights and run a short integrated job to test the runtimes.

If GitHub returns 404, check which account is active and whether it can read the private
repository. A source archive contains no weights. For a manual or offline installation,
copy all 15 files, including `point-vocabulary.json` and `decoder-settings.json`,
to one directory and point `--source` at it. If the external files are already
installed, the following commands require no network access.

```bash
.venv/bin/segmentwright models install ja-integrated --source /path/to/ja-integrated-1.0.2
.venv/bin/segmentwright models verify ja-integrated --external
```

On POSIX systems the default Japanese cache stores new installations as read-only
files. When a sibling version has a matching read-only file with the expected
SHA-256, the installer can reuse it through a hard link. It keeps a separate
verified copy if hard linking is unavailable. Allow space for a full bundle during
installation. Never edit cached files in place. Custom destinations stay independent.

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
| `~/.cache/segmentwright/models/ja-integrated/1.0.2` | `--integrated-model-dir` or `SEGMENTWRIGHT_JA_MODEL_DIR` |
| Audio overlay | `SEGMENTWRIGHT_JA_COHERE_LIB` |
| GiNZA interpreter | `SEGMENTWRIGHT_GINZA_PYTHON` |
| Cohere checkpoint | `SEGMENTWRIGHT_COHERE_MODEL` |
| MOSS snapshot | `SEGMENTWRIGHT_MOSS_MODEL` |
| MOSS libraries | `.venv/alignment-runtimes/moss/lib` in the active environment |
| Kanaria worker | `SEGMENTWRIGHT_SCRIBE_LOCAL_HOME` |
| Nemotron diarization snapshot | `SEGMENTWRIGHT_DIARIZATION_MODEL` |
| FireRedVAD checkpoint | `--firered-vad-model-dir` |

Once provisioned, the integrated worker runs offline. With an external transcript, Gemini
and Ollama are both skipped. Use `--no-firered-vad-auto-download` to disable the shared
front end's automatic VAD download on machines with an incomplete cache.

## Review the output

The final `display_marker` decision controls the `- ` prefix on both lines.
The decision can differ from the local model vote. The prefix is
added after layout and timing, so it does not count toward the 16-character dialogue
limit or the reading speed. Pass `--no-speaker-markers` to omit it. JSON always stores
the original dialogue without added markers.

Alongside `episode.srt`, `episode.speakers.json` records one entry per displayed cue.
Times are absolute milliseconds. For a two-line cue, `speaker_count` is 1, 2 or null
when uncertain. Check `needs_review`, `best_guess` and `two_speaker_score` before using
a guess. These are local same/different judgments, not persistent speaker identities.
A single line has no speaker-count judgment. Use `display_marker` for the
editor's decision even if prefixes are disabled in the SRT. Older sidecars
without this key used a count of two and no review flag. Playback does not
require the JSON.

A `timing_warning` of `no_speech_overlap` means speech detection found no overlap.
`no_lexical_target` marks a punctuation-only fallback. Neither is a reason to move
a cue automatically. Music, sound effects and missed speech can mislead the detector.
A missing warning is no guarantee of alignment. Check the audio around pauses and credits.

Pass `--artifacts DIR` to preserve diagnostics including `integrated.json`, with per-chunk
character positions, draft and connected times, and speaker details. Add the chunk's
`offset_ms` to get media time. Diagnostics may include audio and transcript text.

The bundle version tracks the weights. The `engine.editor` field tracks the
editing path. In each nonempty chunk, `edits.original`, `proposed`, `verified`
and `reviewed` describe the initial, edited, Kanaria-checked and reviewed
timelines. The reviewed timeline precedes the final reply check.
Each row stores the start and exclusive end character offsets, the line
break (zero for none), relative start and end in milliseconds and the
speaker marker bit. The final timeline is in `clock` and `cues`.
Each entry in `edits.replies` records the start, turn and exclusive end
character offsets followed by the decision. Only `split` changes the layout.
Other decisions explain why the exchange stayed on one screen.
Inspect `checked`, `kanaria`, `review`, `rollback` and, when present,
`review_rejected` to distinguish checks from accepted changes.

## Reverting a deployment

Keep the previous installation, runtime paths and original transcript until
you have reviewed a representative job. To reproduce the previous engine,
run the prior checkout and its matching environment on that input with a
different output path. Use the private bundle pinned by that checkout.
The versioned cache keeps each bundle in a separate directory.
