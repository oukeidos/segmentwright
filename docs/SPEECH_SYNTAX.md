# Speech and syntax editor

[`speech-syntax`](../README.md#segmentation-and-alignment) is the default subtitle
editor for [ten languages](../README.md#source-languages). It works with Gemini, a compatible Scribe
source and saved transcript JSON. The editor uses public models. You can set it
up without a GitHub login, the private Japanese bundle or Ollama.

To change an existing layout from a saved analysis, skip model setup and
[render another SRT](#layout-options). The CPU search uses the main Python
environment with the `ja` extra for all ten source languages.

**Initial analysis needs the full local Scribe Cohere worker even with `--transcript`.**
The supplied transcript provides the words. The editor runs Cohere on short
audio excerpts to check proposed boundaries. Installing the standalone
alignment worker alone leaves this step unavailable.

## Install on Linux

Use Linux x86_64, Python 3.12, [uv](https://docs.astral.sh/uv/),
and FFmpeg. Put `ffmpeg` and `ffprobe` on `PATH`.

**CUDA is the default.** It requires an NVIDIA GPU with native bfloat16 support.
`--device auto` selects CUDA for this editor and for local Cohere transcription.
Missing GPU support stops the job. Choose `--device cpu` to run the same editor
on the CPU, including initial Cohere transcription if selected. This flag
does not configure remote services or change other ASR presets' requirements.

On CUDA, each model runs on the GPU in turn. FireRedVAD detects speech.
Cohere alignment uses the encoder and timing heads, leaving its unused decoder
in host memory. Nemotron, MOSS, Kaname, Cohere verification and UDMono each
release their worker before the next model starts. UDMono batches separate
utterances in FP32 and masks padding at both convolution layers. Audio preparation,
tokenization, search and Numba layout calculations still use the CPU.

Run the commands below from the Segmentwright checkout. Installation downloads
packages and model files. For a transcription-only job, see
[`--transcribe-only`](../README.md#transcribe-once-and-reuse-the-text) instead.

### 1. Install the main environment

Use the `ja` extra for **all ten languages**. It pins the main text runtime.
Pick one of these two setups in a fresh checkout.

**CUDA**

```bash
export DEVICE=cuda
uv sync --locked --extra ja
source .venv/bin/activate
ffmpeg -version
ffprobe -version
python - <<'PY'
import torch
import numba

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("A CUDA GPU with native bfloat16 support is required")
print(torch.cuda.get_device_name())
print(numba.__version__)
PY
```

**CPU-only installation**. This keeps PyTorch on the CPU index. Use these
commands instead of `uv sync`, which installs the default GPU dependencies.

```bash
export DEVICE=cpu
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu \
  'torch==2.12.0' 'torchaudio==2.11.0' -e '.[ja]'
source .venv/bin/activate
python -c 'import numba, torch; print(torch.__version__); assert torch.version.cuda is None'
```

Numba caches the layout calculations after the first run. The editor needs
no C++ build toolchain. In a new shell activate the environment and export
`DEVICE=cuda` or `DEVICE=cpu` again for the installation commands below.
The CLI takes its device from `--device`.

### 2. Install the audio runtimes and public weights

Cohere alignment and Nemotron diarization use one set of libraries. MOSS uses
another. Install them into separate targets so that neither changes the main
environment's Transformers version. Use clean targets on first installation.
If you already have the matching libraries from `ja-classic`, reuse them.

```bash
uv pip install --python .venv/bin/python \
  --target .venv/alignment-runtimes/cohere/lib -r requirements-ja-audio.txt
uv pip install --python .venv/bin/python --no-deps \
  --target .venv/alignment-runtimes/moss/lib -r requirements-ja-moss.txt
```

Install the isolated Scribe worker and check inference on your device.
If `doctor` passes, skip the install command. CPU and CUDA installs share
verified weights and use separate environments. CPU execution can reuse an
existing CUDA installation when there is no dedicated CPU one.

```bash
segmentwright models asr install cohere --device "$DEVICE"
segmentwright models asr doctor cohere --device "$DEVICE"
segmentwright models install --external
```

The last command installs and verifies public Cohere, Nemotron diarization,
MOSS and FireRedVAD files. The shared installer also provisions the Kanaria
worker for the classic editor. You may see a Japanese bundle heading. Running
`install --external` alone does not fetch or require that bundle. The MOSS
snapshot includes executable model code. The worker loads its verified local
copy offline. See the [third-party notices](../THIRD_PARTY_NOTICES.md#moss-model-code-and-weights).

### 3. Install the syntax parser and text models

UDMono needs a separate Transformers version. **Upgrading from the previous
CPU parser** requires creating `udmono-cuda` for default GPU execution. Keep
`udmono` for CPU use if you already have it. CPU jobs can also use the
CUDA environment with GPU access disabled when the CPU environment is absent.
The `SEGMENTWRIGHT_UDMONO_PYTHON` override takes priority over either path.
A CPU-only PyTorch build cannot run CUDA jobs.

```bash
case "$DEVICE" in
  cuda) parser_dir=~/.cache/segmentwright/udmono-cuda; backend=cu130 ;;
  cpu)  parser_dir=~/.cache/segmentwright/udmono; backend=cpu ;;
  *) echo "Set DEVICE to cuda or cpu first"; exit 1 ;;
esac
uv venv --allow-existing --python 3.12 "$parser_dir"
uv pip install --python "$parser_dir/bin/python" \
  --torch-backend "$backend" -r requirements-speech-text.txt
.venv/bin/python -m segmentwright.speech_syntax.text_models --all
```

The [text model manifest](../src/segmentwright/speech_syntax/text_models.py)
pins Kaname's multilingual punctuation model, language-specific UDMono packs,
and the XLM-R large encoder. The installer fetches missing files and verifies SHA-256
digests. A mismatched file stops installation. Keep the model directory
structure intact so that UDMono can resolve its encoder offline.

For a smaller download, replace `--all` with one or more options such as
`--language ko --language de`. With no selection the installer keeps the original
Japanese and English default. Adding a language reuses the common encoder.
The editor uses word spans, part-of-speech tags and dependency heads. It skips
the optional lemma dictionaries. See [third-party notices](../THIRD_PARTY_NOTICES.md#speech-and-syntax-editor)
for upstream model and training data terms.

### 4. Verify locally

For a subset, use the same pack selection as above and loop over only the installed codes.
These checks use the installed public files. They do not submit media to a
transcription service. The checks verify model files, imports and device availability.
Full model allocation and peak memory are tested only when you process audio.

```bash
python -m segmentwright.speech_syntax.text_models --verify --all
python - <<'PY'
import os
from segmentwright.speech_syntax import audio, text

print(audio.runtime_paths())
from segmentwright.languages import CODES
for language in CODES:
    text.preflight(language, device=os.environ["DEVICE"])
    print(language, "ready")
PY
```

Use the checks above for this editor. The separate `models verify --external`
command also checks the private `ja-classic` bundle.

## Generate and review subtitles

For a local test, use a recording and its [version 1 transcript](../README.md#transcribe-once-and-reuse-the-text).
The JSON supplies `language`. If it omits this field, pass the corresponding `--language` code.

```bash
segmentwright sample.wav sample.srt --transcript sample.json --device "$DEVICE"
```

To transcribe locally and generate English subtitles in a single run, use the
Cohere worker you installed earlier.

```bash
segmentwright input.mp4 english.srt --asr cohere --language en --device "$DEVICE"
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
paths for that chunk. Check warnings and the `reading_time_relaxation` field
in `speech-syntax.json` with `--artifacts DIR`. Review dense chunks before use.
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

`render` runs the CPU layout and final syntax checks. It does not transcribe,
open the recording, redetect speakers or call a model. It writes one SRT per
invocation. To inspect the chosen layout, pass `--artifacts DIR` and open
`speech-syntax.json` and `speakers.json`. Use a separate directory for each
layout. Run `segmentwright render --help` for the full command.

### How the editor chooses a layout

1. The editor aligns the supplied words to the audio. It checks voice activity,
   speaker changes and short Cohere retranscriptions before choosing line lengths.
   These checks can move a boundary while preserving the supplied text.
2. Kaname scores possible breaks throughout the transcript. The editor compares
   complete cue sequences over three rounds, using the same speech evidence for
   competing layouts. The [break scores](../src/segmentwright/speech_syntax/_solver/graph.py)
   and [layout penalties](../src/segmentwright/speech_syntax/_solver/cost.py)
   are explicit rules in the source. They require no private parameter file.
3. UDMono checks word boundaries and grammatical dependencies within the
   established speech boundaries. The final check enforces text coverage,
   speaker changes, line width and reading time.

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

| Component | Default | Override |
| --- | --- | --- |
| Scribe workers | `~/.local/share/segmentwright-scribe/local` | `SEGMENTWRIGHT_SCRIBE_LOCAL_HOME` or `XDG_DATA_HOME` |
| Shared audio weights | `~/.cache/segmentwright/shared` | `SEGMENTWRIGHT_SHARED_MODEL_DIR` or `XDG_CACHE_HOME` |
| Cohere and Nemotron libraries | `.venv/alignment-runtimes/cohere/lib` | `SEGMENTWRIGHT_JA_COHERE_LIB` |
| MOSS libraries | `.venv/alignment-runtimes/moss/lib` | Relative to the active environment |
| FireRedVAD weights | `~/.cache/segmentwright/FireRedVAD/VAD` | `--firered-vad-model-dir` |
| UDMono interpreter (CUDA) | `~/.cache/segmentwright/udmono-cuda/bin/python` | `SEGMENTWRIGHT_UDMONO_PYTHON` |
| UDMono interpreter (CPU) | `~/.cache/segmentwright/udmono/bin/python` | `SEGMENTWRIGHT_UDMONO_PYTHON` |
| Text model root | `~/.cache/segmentwright/models/speech-text` | `SEGMENTWRIGHT_SPEECH_TEXT_MODELS` |
| Layout code cache | Numba default | `NUMBA_CACHE_DIR` |

Set overrides consistently in the shell during installation and use.
`SEGMENTWRIGHT_COHERE_MODEL`, `SEGMENTWRIGHT_DIARIZATION_MODEL` and
`SEGMENTWRIGHT_MOSS_MODEL` can point to verified local snapshots.
For a custom FireRedVAD location, pass `--firered-vad-model-dir DIR` to both
`models install --external` and subtitle jobs. Use `audio.runtime_paths(Path("DIR"))`
in the check above after importing `Path` from `pathlib`. The separate
`--cache-dir` option controls transcript reuse.

For the older CUDA-only Japanese editor see
[`ja-classic`](JAPANESE.md).
