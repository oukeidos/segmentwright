# Installation and model management

[Quick start](../README.md#installation) · [Model download source](#model-download-source) · [Check an installation](#check-an-installation) · [Local recognizers](#local-recognizers) · [Standalone alignment](#standalone-alignment) · [Manual installation](#manual-installation)

## Install from a checkout

Use Linux x86_64 with [uv](https://docs.astral.sh/uv/) and FFmpeg.
Both `ffmpeg` and `ffprobe` must be on `PATH`. Run the installer from
the [source checkout](../README.md#installation). It uses Python 3.12
through uv. Choose **one** command.

| Goal | Command |
| --- | --- |
| CUDA, all ten languages | `./install` |
| CPU, all ten languages | `./install --device cpu` |
| CUDA, English and Japanese only | `./install --language en --language ja` |
| CPU, Korean only | `./install --device cpu --language ko` |

The default installation prepares [speech-syntax](SPEECH_SYNTAX.md), including
the local Cohere transcription worker, shared audio models, punctuation and
syntax models. It downloads packages and model files, then checks the setup.
This path needs no private repository access, Ollama or API keys.

Use `./install --dry-run` with the same options to see the components and
estimate missing model bytes before installing. All ten packs and the shared
audio and text models together need about 11.2 GB. Allow extra disk space
for Python packages, build files and temporary downloads. The estimate uses
file sizes. Setup verifies model contents with SHA-256.

For CUDA, use an NVIDIA GPU with native bfloat16 support. For CPU inference,
include `--device cpu` on setup, diagnostic and subtitle commands. The
default editor and Cohere select CUDA with `--device auto`, even on a
machine with only CPU packages.

Activate the environment in each shell with `source .venv/bin/activate`.
You can also use `.venv/bin/segmentwright` directly. Once the CLI is
installed, use `segmentwright setup` to prepare workers and models in
that installation. The examples below assume CUDA unless shown otherwise.

## Model download source

The default is `huggingface`. Choose `modelscope` to download public model
files directly from ModelScope China (`modelscope.cn`) without an account.
Both sources use the same expected SHA-256 checksums. Setup reuses verified
files and stops on a failed download or checksum mismatch. It never switches
hosts automatically.

| Goal | Command |
| --- | --- |
| Preview the install without downloading anything | `./install --model-source modelscope --dry-run` |
| Install for CPU from a checkout | `./install --model-source modelscope --device cpu` |
| Prepare the default editor in an existing CUDA installation | `segmentwright setup --model-source modelscope` |
| Add a French syntax pack | `segmentwright setup --language fr --model-source modelscope` |

The flag applies to one invocation. To keep using ModelScope in your shell,
run `export SEGMENTWRIGHT_MODEL_SOURCE=modelscope`. An explicit
`--model-source huggingface` overrides that setting. The same option on a
subtitle job selects the source for missing FireRedVAD or standalone alignment
files. Use `setup` to install the editor and local transcription workers first.

ModelScope covers all ten `speech-syntax` languages, Cohere and Haas-ja
transcription, and the built-in standalone aligners. Granite and Kanaria
require Hugging Face for automatic installation. This also applies to
`ja-classic` setup because it requires Kanaria. Ollama models and the
private Japanese bundle have separate installation steps.

The model source setting leaves uv, PyPI, PyTorch indexes and the pinned
Transformers archive on GitHub unchanged. The optional Nemotron aligner's
companion wheel follows its checkpoint and retains its locked hash.
Some ModelScope repositories are third-party uploads. See the
[download sources and notices](../THIRD_PARTY_NOTICES.md#modelscope-downloads).

<details>
<summary>Download and verify default editor files without loading models</summary>

In the activated environment, run these commands to populate the audio
and text caches without running the hardware and worker checks in `setup`.

```bash
segmentwright models install --external --model-source modelscope
python -m segmentwright.speech_syntax.text_models --all --model-source modelscope
segmentwright models verify --all
```

For a subset of languages, replace `--all` on both lines with one or more
`--language CODE` options. Run `segmentwright setup --model-source modelscope`
when ready to prepare and test the workers. Add `--device cpu` for CPU.

</details>

## Add languages

With no language selection, `./install` and `segmentwright setup` prepare
all ten syntax packs for the default editor. To add just a few, repeat
`--language` with the [source codes](../README.md#source-languages).
Packs share one encoder. The editor uses the matching pack even with
an imported transcript.

```bash
segmentwright setup --dry-run --language fr --language pt
segmentwright setup --language fr --language pt
segmentwright doctor --language fr --language pt
segmentwright video.mp4 french.srt --asr cohere --language fr
```

Setup choices apply to installation. Each transcription job requires
`--asr` and **one** source language via `--language`. To reuse a transcript,
pass `--transcript FILE` instead of `--asr`. Specify `--language` if the
file lacks a language code.

## Check an installation

| Command | What it checks |
| --- | --- |
| `segmentwright doctor` | Default editor and local dependencies for the installed packs on CUDA. |
| `segmentwright doctor --device cpu --language en` | Require the English pack and test the CPU setup. |
| `segmentwright models list` | Local inventory of public audio, shared text files and language packs. `models status` is equivalent. |
| `segmentwright models verify` | SHA-256 checks of public audio, shared text files and installed syntax packs. |
| `segmentwright models verify --all` | Require all ten packs, including any missing ones. |
| `segmentwright models verify --language en --language ja` | Check shared files and the selected packs. |
| `segmentwright models verify --external` | Check only Cohere audio, Nemotron diarization, MOSS and FireRedVAD. |
| `segmentwright models asr doctor cohere --device cpu` | Test just the local Cohere transcription worker on CPU. |

Inventory and checksum commands work offline. A missing optional pack
in the inventory is expected after a selective install. Run `setup`
with the required language to install it. If a checksum fails, check
the reported path and restore a verified copy before retrying.
Use a representative recording to check memory use and the full pipeline.

If a download is interrupted, run the same installation command again.
Setup reuses verified files and compatible workers. It stops on an invalid
model or an explicit interpreter override that fails its checks. Fix the
reported path before retrying. Replacing a managed runtime keeps its old
directory beside the new one with a `.previous-` suffix and a unique ID.

## Local recognizers

`segmentwright setup --asr NAME` on its own installs just that recognizer.
To include an editor, add `--segmentation ENGINE`. The checkout installer
`./install` includes the default editor even when you specify a recognizer.

| Command | Device | Source languages |
| --- | --- | --- |
| `segmentwright setup --asr cohere` | CUDA, or add `--device cpu` | All ten |
| `segmentwright setup --asr granite` | CUDA | `ja en de fr es it pt` |
| `segmentwright setup --asr haas-ja` | CUDA | `ja` |
| `segmentwright setup --asr kanaria` | CPU | `ja` |

Granite detects the spoken language. Set `--language` to match it for
subtitle editing. Kanaria transcribes on CPU even when you use a GPU
for alignment. See `segmentwright --list-asr` for all transcript sources.

For example, to use Japanese Kanaria transcription with CPU alignment,
run the following in a CPU environment.

```bash
segmentwright setup --asr kanaria --segmentation keep-lines --device cpu
segmentwright input.mp4 local.srt --asr kanaria --language ja --segmentation keep-lines --device cpu
```

The [default editor](SPEECH_SYNTAX.md) always uses the full local Cohere
worker to check short excerpts. This also applies when another recognizer
provided the words or you use `--transcript`.

## Standalone alignment

Use `keep-lines` to preserve subtitle-sized lines, or `llm` to let a local
Ollama model add breaks. Both use the standalone Cohere aligner by default.
Choose the engine at setup and at run time. See [optional subtitle engines](SEGMENTATION.md)
for splitting rules, model options and timing diagnostics.

```bash
segmentwright setup --segmentation keep-lines
segmentwright input.wav aligned.srt --transcript input.json --segmentation keep-lines
```

For `llm`, install [Ollama](https://ollama.com/) separately. Setup leaves
Ollama models alone. Pull the model yourself or explicitly request
`--ollama-auto-pull` on the subtitle job. Segmentwright can start the local
server if needed.

```bash
ollama pull gemma4:12b
segmentwright setup --segmentation llm
segmentwright input.wav split.srt --transcript input.json --segmentation llm
```

Select another backend with `--alignment-model` on both commands.

```bash
segmentwright setup --segmentation keep-lines --alignment-model nemotron
segmentwright input.wav timed.srt --transcript input.json --segmentation keep-lines --alignment-model nemotron
```

| Backend | Notes |
| --- | --- |
| `cohere` | Cohere Transcribe 2.0 2B works in all ten languages. It can reuse shared Cohere weights. |
| `nemotron` | The experimental Nemotron Ultra V2 forced aligner has its own runtime and weights, separate from Nemotron diarization. |
| `parakeet` | CTC timing in the main NeMo environment. Japanese uses `nvidia/parakeet-tdt_ctc-0.6b-ja`, English uses `nvidia/parakeet-ctc-0.6b`. |

With Hugging Face, a standalone backend may download its model when first used.
ModelScope setup prepares the selected checkpoints in advance. For Parakeet,
use `--language en` or `--language ja` to select one, or omit the flag for both.
The `speech-syntax` and `ja-classic` editors use their own alignment path.

## Classic Japanese editor

This optional CUDA editor requires the private `ja-integrated` bundle.
Use an account with access to the pinned GitHub release or a local
directory containing all of its files. Choose one source.

```bash
segmentwright setup --segmentation ja-classic --github
```

```bash
segmentwright setup --segmentation ja-classic --source /path/to/ja-integrated-1.0.2
```

If the verified bundle is already installed, omit the source. See
[Japanese installation and licensing](JAPANESE.md#install-on-linux) for
GitHub authentication, manual setup and offline verification.

## Remote transcription

Gemini and OpenRouter send audio to a provider and may incur charges.
The installer leaves your credentials unchanged. For Gemini, set
`GEMINI_API_KEY` or `GOOGLE_API_KEY` in `~/.segmentwright/.env` or the file
selected with `--env-file FILE`. The Gemini client reads the key from that file.
For local Cohere or `--transcript FILE`, skip this section.

### API key files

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
`~/.segmentwright/.env`. The shell takes precedence over the file.
Use `--env-file FILE` to select a different file.
Use `--openrouter-api-key-env NAME` for a different variable name. Keep keys out of command
arguments. `--openrouter-base-url` changes the destination of both credentials and audio.

## Transcription-only environment

The standard installation includes transcription. Use `segmentwright --list-asr`
to check supported languages, then select the recognizer and spoken language.

```bash
segmentwright input.wav output.json --transcribe-only --asr cohere --language en
```

When updating older Scribe scripts, replace `--preset NAME` with `--asr NAME`.
For a custom OpenRouter model, use `--asr openrouter --openrouter-model ID`.
Use `segmentwright models asr doctor NAME` to check an installed local worker.

For a separate source-only transcription environment without NeMo or the alignment packages,
use the locked `transcription` dependency group. It installs dependencies only. Run the
module from the checkout with Python 3.12 and FFmpeg installed.

```bash
UV_PROJECT_ENVIRONMENT=.venv-transcription uv sync --locked --python 3.12 --only-group transcription
PYTHONPATH=src .venv-transcription/bin/python -m segmentwright.cli input.wav out.json --asr openrouter --language en --transcribe-only
```

## Locations and overrides

| Component | Default | Override |
| --- | --- | --- |
| Local ASR workers | `~/.local/share/segmentwright-scribe/local` | `SEGMENTWRIGHT_SCRIBE_LOCAL_HOME` or `XDG_DATA_HOME` |
| Shared audio weights | `~/.cache/segmentwright/shared` | `SEGMENTWRIGHT_SHARED_MODEL_DIR` or `XDG_CACHE_HOME` |
| Cohere and Nemotron libraries | `.venv/alignment-runtimes/cohere/lib` | `SEGMENTWRIGHT_JA_COHERE_LIB` |
| MOSS libraries | `.venv/alignment-runtimes/moss/lib` | Relative to the active environment |
| FireRedVAD weights | `~/.cache/segmentwright/FireRedVAD/VAD` | `--firered-vad-model-dir` |
| UDMono interpreter (CUDA) | `~/.cache/segmentwright/udmono-cuda/bin/python` | `SEGMENTWRIGHT_UDMONO_PYTHON` |
| UDMono interpreter (CPU) | `~/.cache/segmentwright/udmono/bin/python` | `SEGMENTWRIGHT_UDMONO_PYTHON` |
| Text model root | `~/.cache/segmentwright/models/speech-text` | `SEGMENTWRIGHT_SPEECH_TEXT_MODELS` |
| Layout code cache | Numba default | `NUMBA_CACHE_DIR` |
| Standalone aligner interpreter | `.venv/alignment-runtimes/<name>/venv/bin/python` | `SEGMENTWRIGHT_COHERE_PYTHON` or `SEGMENTWRIGHT_NEMOTRON_PYTHON` |
| GiNZA interpreter | `.venv/alignment-runtimes/ginza/bin/python` | `SEGMENTWRIGHT_GINZA_PYTHON` |

Set the same overrides during setup, checks and use. Worker paths under
`.venv` are relative to the active environment. Setup checks explicit
interpreter and overlay overrides. To let it manage a worker, unset its
override. When a standalone
Cohere environment already has a Python library tree, setup can use
`alignment-runtimes/cohere/overlay` for editor libraries.
CPU jobs can reuse a compatible CUDA UDMono interpreter when there is no
dedicated CPU interpreter. They still run the parser on CPU.

Use `SEGMENTWRIGHT_COHERE_MODEL`, `SEGMENTWRIGHT_DIARIZATION_MODEL` and
`SEGMENTWRIGHT_MOSS_MODEL` for local editor snapshots. The standalone
aligners accept `SEGMENTWRIGHT_COHERE_MODEL` and `SEGMENTWRIGHT_NEMOTRON_MODEL`.
Keep shared weights read-only. See [sharing verified files](JAPANESE.md#shared-external-weights)
for existing Scribe installations.

For a custom FireRedVAD directory, pass `--firered-vad-model-dir DIR`
to setup, checks and subtitle jobs. The normal job can fetch missing
FireRedVAD files from the [selected source](#model-download-source). Add `--no-firered-vad-auto-download`
to prevent this. The separate `--cache-dir` option controls transcript reuse.

## Manual installation

Use these steps for a custom deployment. Skip them if you used `./install`.
Start in a clean checkout. For a manual main environment followed by
automatic worker setup, complete only the first step and run
`segmentwright setup --device "$DEVICE"`.

### Main environment

Choose one of the following blocks. Keep the shell variables for the
subsequent commands. The `speech` extra provides shared dependencies for
both subtitle editors. Keep the
extra when resyncing the main environment.

**CUDA**

```bash
DEVICE=cuda
BACKEND=cu130
uv sync --locked --python 3.12 --extra speech
source .venv/bin/activate
```

**CPU**

```bash
DEVICE=cpu
BACKEND=cpu
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu --require-hashes -r requirements-cpu.lock
uv pip install --python .venv/bin/python --no-deps -e '.[speech]'
source .venv/bin/activate
```

For a CPU-only installation, repeat the CPU package installation commands
when upgrading. A default `uv sync` selects the GPU dependencies. The
variables above are shell conveniences. The CLI takes the device from
`--device`.

### Editor audio libraries

Both editors use these [runtime specifications](../src/segmentwright/runtime_specs).
Cohere alignment and Nemotron diarization share an overlay. MOSS requires
a different Transformers version and uses the main environment's PyTorch
and tokenizers. Install each set of libraries into its own empty directory.
Keep `--no-deps` on the MOSS command.

```bash
uv pip install --python .venv/bin/python --require-hashes \
  --target .venv/alignment-runtimes/cohere/lib -r src/segmentwright/runtime_specs/audio.lock
uv pip install --python .venv/bin/python --no-deps --require-hashes \
  --target .venv/alignment-runtimes/moss/lib -r src/segmentwright/runtime_specs/moss.lock
```

If a standalone Cohere environment already occupies this path,
use `segmentwright setup` to keep its libraries separate. For
`ja-classic`, continue with [GiNZA and the private bundle](JAPANESE.md#manual-runtime-setup).
For `speech-syntax`, continue below.

### Local Cohere and public audio models

```bash
segmentwright models asr install cohere --device "$DEVICE"
segmentwright models asr doctor cohere --device "$DEVICE"
segmentwright models install --external
segmentwright models verify --external
```

Skip the first command if the worker already passes its device check.
The transcription worker and standalone aligner are separate environments.
CPU and CUDA transcription workers can share verified weights.
The two `--external` commands cover only the shared public audio files.
The [MOSS snapshot](../THIRD_PARTY_NOTICES.md#moss-model-code-and-weights)
includes Python code. The worker loads the verified local copy offline.

### Syntax parser and text models

UDMono needs its own Transformers version. Use a CUDA build of PyTorch
in `udmono-cuda` for GPU jobs even if you already installed the CPU parser.
The CPU parser can stay in `udmono`.

```bash
case "$DEVICE" in
  cuda) parser_dir=~/.cache/segmentwright/udmono-cuda ;;
  cpu)  parser_dir=~/.cache/segmentwright/udmono ;;
esac
uv venv --allow-existing --python 3.12 "$parser_dir"
uv pip install --python "$parser_dir/bin/python" \
  --torch-backend "$BACKEND" --require-hashes -r "src/segmentwright/runtime_specs/udmono-$DEVICE.lock"
python -m segmentwright.speech_syntax.text_models --all
segmentwright models verify --all
segmentwright doctor --device "$DEVICE"
```

For a subset, replace `--all` in both commands with the same selection,
such as `--language ko --language de`. The low-level `text_models`
module accepts `--verify` for offline text checks. Use an explicit
selection in scripts.

The [text manifest](../src/segmentwright/speech_syntax/text_models.py)
pins Horizon Small punctuation, language-specific UDMono packs and their shared
XLM-R large encoder. Keep the directory structure intact so the parser
can find its encoder offline. The editor uses word spans, part-of-speech
tags and dependency heads. It skips optional lemma dictionaries.
See the [third-party notices](../THIRD_PARTY_NOTICES.md#speech-and-syntax-editor)
for the upstream terms.

### Standalone alignment workers

For `keep-lines` or `llm`, start from the [main environment](#main-environment).
Set `aligner=cohere` or `aligner=nemotron` and run the block below.
Parakeet uses the main environment directly.

```bash
aligner=cohere
worker=".venv/alignment-runtimes/$aligner/venv"
uv venv --allow-existing --python 3.12 "$worker"
uv pip install --python "$worker/bin/python" --torch-backend "$BACKEND" \
  --require-hashes -r "src/segmentwright/runtime_specs/$aligner-$DEVICE.lock"
segmentwright doctor --segmentation keep-lines --alignment-model "$aligner" --device "$DEVICE"
```

For an existing worker, use its own interpreter for the install command.
The pinned [Transformers revision](https://github.com/huggingface/transformers/commit/7e9e270f4cc745639346a7a334924d672c1866fd)
restores characters encoded as multiple byte tokens during Japanese
alignment.
