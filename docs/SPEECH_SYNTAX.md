# Speech and syntax editor

[`speech-syntax`](../README.md#segmentation-and-alignment) is the default subtitle
editor for English and Japanese. It works with Gemini, every supported Scribe
source and saved transcript JSON. The editor uses public models. You can set it
up without a GitHub login, the private Japanese bundle or Ollama.

**You need the full local Scribe Cohere worker even with `--transcript`.**
The supplied transcript provides the words. The editor runs Cohere on short
audio excerpts to check proposed boundaries. Installing the standalone
alignment worker alone leaves this step unavailable.

## Install on Linux

Use Linux x86_64, Python 3.12, [uv](https://docs.astral.sh/uv/),
FFmpeg and an NVIDIA CUDA GPU with native bfloat16 support. Put `ffmpeg` and
`ffprobe` on `PATH`. The Python layout solver uses Numba on the CPU.

Run the commands below from the Segmentwright checkout. Installation downloads
packages and model files. For a transcription-only job, see
[`--transcribe-only`](../README.md#transcribe-once-and-reuse-the-text) instead.

### 1. Install the main environment

Use the `ja` extra for **both languages**. It pins the main text runtime. Keep
the extra when resyncing the environment.

```bash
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

Numba caches the layout calculations after the first run. The editor needs
no C++ build toolchain. In a new shell run `source .venv/bin/activate` again.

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

Install the isolated Scribe worker and check it on the GPU. If you already
have a working installation, start with `doctor` and skip the install command
when it passes.

```bash
segmentwright models asr install cohere
segmentwright models asr doctor cohere
segmentwright models install --external
```

The last command installs and verifies public Cohere, Nemotron diarization,
MOSS and FireRedVAD files. The shared installer also provisions the Kanaria
worker for the classic editor. You may see a Japanese bundle heading. Running
`install --external` alone does not fetch or require that bundle. The MOSS
snapshot includes executable model code. The worker loads its verified local
copy offline. See the [third-party notices](../THIRD_PARTY_NOTICES.md#moss-model-code-and-weights).

### 3. Install the CPU syntax parser and text models

UDMono requires its own Python environment and runs on CPU. Install its
dependencies there, then use the **main environment** to fetch the text models.

```bash
uv venv --python 3.12 ~/.cache/segmentwright/udmono
uv pip install --python ~/.cache/segmentwright/udmono/bin/python \
  --torch-backend cpu -r requirements-speech-text.txt
.venv/bin/python -m segmentwright.speech_syntax.text_models
```

The [text model manifest](../src/segmentwright/speech_syntax/text_models.py)
pins Kaname's multilingual punctuation model, the UDMono English and Japanese packs,
and the XLM-R large encoder. The installer fetches missing files and verifies SHA-256
digests. A mismatched file stops installation. Keep the model directory
structure intact so that UDMono can resolve its encoder offline.

### 4. Verify locally

These checks use the installed public files. They do not submit media to a
transcription service. The text runtime check loads each language in turn.

```bash
python -m segmentwright.speech_syntax.text_models --verify
python - <<'PY'
from segmentwright.speech_syntax import audio, text

print(audio.runtime_paths())
for language in ("en", "ja"):
    text.preflight(language)
    print(language, "ready")
PY
```

Use the checks above for this editor. The separate `models verify --external`
command also checks the private `ja-classic` bundle.

## Generate and review subtitles

For a local test, use a recording and its [version 1 transcript](../README.md#transcribe-once-and-reuse-the-text).
The JSON supplies `language`. If it omits this field, pass `--language en` or
`--language ja`.

```bash
segmentwright sample.wav sample.srt --transcript sample.json
```

To transcribe locally and generate English subtitles in a single run, use the
Cohere worker you installed earlier.

```bash
segmentwright input.mp4 english.srt --asr cohere --language en
```

The editor checks speech activity, speaker changes, punctuation probabilities
and grammatical dependencies. It may move input line breaks. It joins English
lines with a space and Japanese lines without a separator. Each cue uses one
or two lines and lasts between 0.5 and 7 seconds.

| Language | Maximum characters per line | Minimum display time per source character |
| --- | ---: | ---: |
| English | 42 | 50 ms |
| Japanese | 16 | 100 ms |

The width limit includes dialogue markers. Reading time counts source
characters, including spaces. For an imported chunk with too little time, the
editor can join it to a contiguous neighbor. If no feasible group exists, check
the transcript times. Segmentwright stops without switching engines.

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
| UDMono interpreter | `~/.cache/segmentwright/udmono/bin/python` | `SEGMENTWRIGHT_UDMONO_PYTHON` |
| Text model root | `~/.cache/segmentwright/models/speech-text` | `SEGMENTWRIGHT_SPEECH_TEXT_MODELS` |
| Layout code cache | Numba default | `NUMBA_CACHE_DIR` |

Set overrides consistently in the shell during installation and use.
`SEGMENTWRIGHT_COHERE_MODEL`, `SEGMENTWRIGHT_DIARIZATION_MODEL` and
`SEGMENTWRIGHT_MOSS_MODEL` can point to verified local snapshots.
For a custom FireRedVAD location, pass `--firered-vad-model-dir DIR` to both
`models install --external` and subtitle jobs. Use `audio.runtime_paths(Path("DIR"))`
in the check above after importing `Path` from `pathlib`. The separate
`--cache-dir` option controls transcript reuse.

For a CPU-only subtitle job, select [standalone alignment](../README.md#standalone-alignment)
with `--segmentation keep-lines --device cpu`. For the older Japanese editor see
[`ja-classic`](JAPANESE.md).
