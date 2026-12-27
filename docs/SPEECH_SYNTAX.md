# Speech and syntax editor

[`speech-syntax`](../README.md#automatic-subtitle-segmentation) is the default subtitle
editor for [ten languages](../README.md#source-languages). It works with Gemini, a compatible Scribe
source and saved transcript JSON. The editor uses public models. You can set it
up without a GitHub login or Ollama.

To change an existing layout from a saved analysis, skip model setup and
[render another SRT](#layout-options). The CPU search uses the main Python
environment with the `speech` extra for all ten source languages.

**Initial analysis needs the full local Scribe Cohere worker even with `--transcript`.**
The supplied transcript provides the words. The editor runs Cohere on short
audio excerpts to check proposed boundaries. Installing the standalone
alignment worker alone leaves this step unavailable.

## Install on Linux

Follow the [quick start](../README.md#installation). The checkout
installer prepares this editor, local Cohere and all ten language packs.
For an existing environment, use `segmentwright setup`. To limit the
installation to selected packs, specify each language.

```bash
segmentwright setup --language ja --language en
segmentwright doctor --language ja --language en
```

See [installation and model management](INSTALLATION.md) for CPU setup,
manual installation and individual model checks.

**CUDA is the default.** It requires an NVIDIA GPU with native bfloat16 support.
`--device auto` selects CUDA for this editor and for local Cohere transcription.
Missing GPU support stops the job. Choose `--device cpu` to run the same editor
on the CPU, including initial Cohere transcription if selected. This flag
does not configure remote services or change other ASR presets' requirements.

On CUDA, each model runs on the GPU in turn. FireRedVAD detects speech.
Cohere alignment uses the encoder and timing heads, leaving its unused decoder
in host memory. Nemotron, MOSS, Horizon Small, Cohere verification and UDMono each
release their worker before the next model starts. UDMono batches separate
utterances in FP32 and masks padding at both convolution layers. Audio preparation,
tokenization, search and Numba layout calculations still use the CPU.

Numba caches the layout calculations after the first run. The editor needs
no C++ build toolchain. For a transcription-only job, see
[`--transcribe-only`](../README.md#transcribe-once-and-reuse-the-text).

## Generate and review subtitles

For a local test, use a recording and its [version 1 transcript](../README.md#transcribe-once-and-reuse-the-text).
The examples use CUDA. For CPU inference, add `--device cpu` to each subtitle job.
The JSON supplies `language`. If it omits this field, pass the corresponding `--language` code.

```bash
segmentwright sample.wav sample.srt --transcript sample.json
```

To transcribe locally and generate English subtitles in a single run, use the
Cohere worker you installed earlier.

```bash
segmentwright input.mp4 english.srt --asr cohere --language en
```

### Memory and batch sizes

| Stage | CUDA | CPU | Control |
| --- | ---: | ---: | --- |
| Initial Cohere transcription | 8 | 1 | `--cohere-batch-size N` with `--asr cohere` |
| MOSS windows | 12 | 1 | `--speech-batch-size N` caps this stage and verification |
| Cohere verification | 8 | 2 | Same cap, including retries |

For example, use `--cohere-batch-size 2 --speech-batch-size 2` to reduce
the peak on a GPU. These options count items per batch, not seconds or
megabytes. They do not split the input chunks. A model must still fit in
memory. CPU inference uses FP32 and can require substantial host RAM.
Precision and batch shape can change recognition, timing or breaks. Initial
Cohere transcript cache keys include the device, precision and batch size.
When VAD matches the editor's device and model files, the editor reuses
the ASR result for the same audio.

The editor checks speech activity, speaker changes, punctuation probabilities
and grammatical dependencies. It can move input line breaks. It joins input
lines with a space except in Japanese and Mandarin. It preserves spaces inside
a line. By default each cue uses one or two lines and lasts between 0.5 and 7 seconds.

| Code | UDMono pack | Standard characters per line (max) | Target time per source character |
| --- | --- | ---: | ---: |
| ko | ko_kaist | 16 | 83 ms |
| ja | ja_gsd | 16 | 100 ms |
| zh | zh_gsdsimp | 16 | 100 ms |
| en | en_ewt | 42 | 50 ms |
| de | de_gsd | 42 | 50 ms |
| fr | fr_gsd | 42 | 50 ms |
| es | es_ancora | 42 | 50 ms |
| it | it_parlamint | 42 | 50 ms |
| pt | pt_bosque | 42 | 50 ms |
| nl | nl_alpino | 42 | 50 ms |

These are source transcript profiles. The [language registry](../src/segmentwright/languages.py)
defines spacing, line width, reading time and the parser pack. Width counts
Unicode code points including speaker markers. Reading time counts source
characters including spaces. The profiles use the existing Japanese and English
settings and take guidance from published [line widths](https://partnerhelp.netflixstudios.com/hc/en-us/articles/215274938-What-is-the-maximum-number-of-characters-per-line-allowed-in-Timed-Text-assets),
[Korean](https://partnerhelp.netflixstudios.com/hc/en-us/articles/216001127-Korean-Timed-Text-Style-Guide)
and [Mandarin](https://partnerhelp.netflixstudios.com/hc/en-us/articles/215986007-Chinese-Simplified-Timed-Text-Style-Guide) examples.
Specific delivery formats may have different requirements.

If fast speech leaves too little time, the editor keeps the transcript and
speaker decisions and tries the longest feasible reading time on the available
paths for that chunk. This changes the chunk budget (`reading_time_relaxation`).
Timing adjustments can also use a small part of individual cues' reading time
to avoid cutting off speech. Check the warnings and open `speech-syntax.json`
with `--artifacts DIR`. The optional `reading_shortfalls_ms` array lists the
additional milliseconds used in cue order, with zero for unaffected cues.
Review dense chunks at normal playback speed.
A chunk shorter than 500 ms may require a contiguous neighbor. If even the
minimum cue duration or line width cannot be satisfied, check the input timing.

### Layout options

Use these flags on the initial subtitle command or on `segmentwright render`.
The editor starts with the source language profile above and applies the selected
style. Individual limits override that style regardless of argument order.
Each render chooses its own style and limits, even when the original SRT used
custom settings.

- `standard` (default) allows two lines and 0.5–7 seconds per cue.
- `compact` allows one line and 0.5–4 seconds per cue. The line can hold up
  to 20 characters in Korean, Japanese and Mandarin or 48 in the other
  supported languages. Each required speaker change starts a new cue.
  This can produce frequent changes in fast exchanges.

Both styles keep the source language's reading time target. The limits apply
to the SRT text. A player can still wrap long lines to fit its display.

| Option | Accepted values | Effect |
| --- | --- | --- |
| `--subtitle-style` | `standard` or `compact` | Set the starting width, line count and duration range. |
| `--max-chars-per-line` | 1–255 | Count Unicode code points including spaces. Two-speaker layouts reserve space for the `- ` prefixes even if you hide them at export. |
| `--max-lines` | 1 or 2 | In single-line mode a required speaker change starts a separate cue. |
| `--max-cps` | 0.1–1000 | Count original characters, including spaces, without added dialogue prefixes. Round the time per character up to a whole millisecond. |
| `--strict-cps` | Flag | Require the selected speed limit or the language default. A very long word may need a break at a grapheme boundary. |
| `--min-cue-duration` | 0.001–60 seconds | Require at least this duration, in whole milliseconds. |
| `--max-cue-duration` | 0.001–60 seconds | Require at most this duration. Must be at least the minimum. |

Width, line count and duration bounds are mandatory. Only reading speed can
relax, and only without `--strict-cps`. If the editor finds no complete path,
it reports the failing chunk and leaves the SRT untouched. Try a wider line,
a second line or a shorter minimum duration. Changing these options keeps
the analyzed audio chunks and speaker decisions fixed.

For unusually long transcripts, the editor limits each chunk to two million
candidate spans and two million search states. If you reach either limit,
split the input into shorter timed chunks and repeat the analysis.

Without `--strict-cps`, the final timing adjustment can use up to 200 ms
or 10% of a cue's applied reading budget, whichever is smaller. A prior
chunk-wide reduction counts toward the 10% limit on the original target.
If the chunk already needs a larger reduction, the timing adjustment
cannot take more. Each pair and triple of consecutive cues has a combined
limit of 5% of its applied reading budget. The same 5% limit applies to
the first and last cue of each chunk. The adjustment never shortens a
subsecond cue or takes a longer cue below one second.

For example, save the default SRT and its analysis before trying tighter limits.

```bash
segmentwright lecture.wav full.srt --asr cohere --language ja --save-analysis lecture.sw.gz
segmentwright render lecture.sw.gz compact.srt --subtitle-style compact
segmentwright render lecture.sw.gz short.srt --max-chars-per-line 14 --max-cue-duration 4
segmentwright render lecture.sw.gz fixed.srt --min-cue-duration 0.6 --max-cps 12 --strict-cps
```

The saved file uses versioned gzip-compressed JSON lines. It includes source
text, short retranscriptions, speaker and alignment data, punctuation scores
and grammatical dependencies. Keep it private. It omits media samples, model
weights and API keys. Keep the file with the same editor version for
reproducibility. Changes to the transcript, input language or recording
require fresh analysis. Saving is opt-in and independent of the ASR cache.

`render` requires speech analysis v2, introduced in Segmentwright 0.7.0.
It contains the final acoustic state and speaker evidence for the global
layout engine. To render a v1 file saved by 0.6.0, use Segmentwright 0.7.0.
To create a v2 file, repeat the initial analysis with the original recording,
`--transcript` and `--save-analysis`. An editable v1 transcript JSON file
remains a valid input for `--transcript`.

`render` runs layout and timing on CPU. It does not transcribe,
open the recording, redetect speakers or call a model. It writes one SRT per
invocation. To inspect the chosen layout, pass `--artifacts DIR` and open
`speech-syntax.json` and `speakers.json`. Use a separate directory for each
layout. Run `segmentwright render --help` for the full command.

### How the editor chooses a layout

1. The editor aligns the supplied words to the audio. It checks voice activity,
   speaker changes and short Cohere retranscriptions before choosing line lengths.
   These checks can move a boundary while preserving the supplied text.
2. Horizon Small estimates punctuation probabilities independently of acoustic
   boundaries. UDMono identifies words and their dependencies. These signals
   contribute to the cost of breaking an expression.
3. The [speaker sequence](../src/segmentwright/speech_syntax/_solver/speaker_cost.py)
   uses voice activity, pauses, grammar and speaker changes observed within
   each MOSS window. An unknown state allows uncertain words to stay unassigned.
   When both a local and a sequence-level check favor a separate screen, only
   the larger penalty applies. These preferences cannot introduce a marker.
4. The [screen graph](../src/segmentwright/speech_syntax/_solver/screen_graph.py)
   scores possible line breaks for each text span, including speaker prefixes
   in the width check. It retains the cheapest layout among alternatives with
   the same timing conditions. [Dynamic programming](../src/segmentwright/speech_syntax/_solver/screen.py)
   compares complete paths through the chunk. Its state includes the text
   position, the previous cue's end time and whether it lasted under one second.
   A preliminary pass bounds the search cost without fixing any breaks.
5. The [timing optimizer](../src/segmentwright/speech_syntax/_solver/fit_timing.py)
   moves starts and ends together with a linear program. It keeps the chosen
   text spans, line breaks and speaker markers fixed. It preserves existing
   overlap with the aligned speech of each letter or digit and limits extensions
   at speech assigned to a neighboring cue. Final checks enforce text coverage,
   required breaks, duration and reading constraints.

Keep chunk boundaries and timestamps fixed when comparing two runs. A single
long imported paragraph gives the aligner different context from several
short timed chunks, even if the words are identical.

### Output and diagnostics

The first command writes only **`sample.srt`**. A `- ` prefix on both lines marks
a speaker change within the cue. `--no-speaker-markers` changes only the display.

To inspect the editor's decisions, add `--artifacts run` when generating subtitles.
The `run/` directory can contain audio and transcript text. Keep it private.

- **`run/speakers.json`** records the original lines, absolute start and end
  times in milliseconds, and the `display_marker` decision. A null speaker count
  leaves the count unspecified. Check cues with a `timing_warning` against the audio.
- See **`run/speech-syntax.json`** for layout decisions,
  `run/external_transcript/speech-syntax_merges.json` for imported chunk joins,
  and `run/final_assembly.json` for timing checks.

## Locations and overrides

See [locations and overrides](INSTALLATION.md#locations-and-overrides)
for worker paths, the shared audio cache, FireRedVAD and syntax packs.
For other engines, see [optional subtitle engines](SEGMENTATION.md).
