# Third-Party Notices

This notice accompanies the public `segmentwright` source release. It identifies the
third-party software, build-time tools, downloaded model artifacts, host runtimes, and
remote services that may be used with the current `segmentwright` product surface.

The exact third-party set varies by operating system, Python version, architecture, CUDA
availability, selected segmentation engine, selected language, and whether local resegmentation is used.

## Notice Basis

This notice reflects the current repository state based on:

- `pyproject.toml`
- `uv.lock`
- the `segmentwright` source tree, including the optional Japanese engine
- `requirements-ja-audio.txt`, `requirements-ja-ginza.txt`, and the versioned model pins

## First-Party Software

- `segmentwright` is licensed under the MIT License. See `LICENSE`.

## Direct Python Dependencies Declared By This Project

### Core Runtime

| Package | Locked Version | License | Purpose |
| --- | --- | --- | --- |
| `fireredvad` | `0.0.2` | Apache-2.0 | Provides local VAD and audio-event detection used for speech-region discovery. |
| `google-genai` | `2.7.0` | Apache-2.0 | Calls Gemini for built-in ASR transcription when `--transcript` is not used. |
| `huggingface-hub` | `0.36.2` | Apache | Downloads FireRedVAD and NeMo/Hugging Face model artifacts. |
| `nemo-toolkit[asr]` | `2.7.3` | Apache-2.0 | Loads NVIDIA NeMo ASR/CTC models for forced alignment. |
| `pydantic` | `2.13.4` | MIT | Validates external transcript JSON and structured data. |
| `python-dotenv` | `1.2.2` | BSD-3-Clause | Loads local Gemini API key configuration from env files. |
| `torch` | `2.12.0` | BSD-3-Clause | Provides the tensor runtime used by VAD and forced alignment stacks. |
| `torchaudio` | `2.11.0` | BSD-style / PyTorch project terms | Loads and resamples audio for local alignment. |
| `torchcodec` | `0.14.0` | BSD-style / PyTorch project terms | Provides media decoding support in the PyTorch ecosystem. |

### Development Tools

| Package | Locked Version | License | Purpose |
| --- | --- | --- | --- |
| `pytest` | `9.0.3` | MIT | Test runner. |
| `ruff` | `0.15.15` | MIT | Linter and formatter. |

## Locked Supporting Packages

The following packages are currently pinned in `uv.lock` as supporting dependencies of the declared
product surface. They are not all necessarily imported directly by `segmentwright`, and platform or
CUDA resolution may vary.

### Base Runtime, API, Metadata, and Network Support

- `aiohappyeyeballs 2.6.2`
- `aiohttp 3.14.0`
- `aiosignal 1.4.0`
- `annotated-types 0.7.0`
- `anyio 4.13.0`
- `attrs 26.1.0`
- `certifi 2026.5.20`
- `cffi 2.0.0`
- `charset-normalizer 3.4.7`
- `cryptography 48.0.0`
- `distro 1.9.0`
- `filelock 3.29.0`
- `frozenlist 1.8.0`
- `fsspec 2024.12.0`
- `google-auth 2.53.0`
- `h11 0.16.0`
- `hf-xet 1.5.0`
- `httpcore 1.0.9`
- `httpx 0.28.1`
- `idna 3.18`
- `multidict 6.7.1`
- `packaging 24.2`
- `propcache 0.5.2`
- `pyasn1 0.6.3`
- `pyasn1-modules 0.4.2`
- `pycparser 3.0`
- `pydantic-core 2.46.4`
- `PyYAML 6.0.3`
- `requests 2.34.2`
- `sniffio 1.3.1`
- `tenacity 9.1.4`
- `tqdm 4.67.3`
- `typing-extensions 4.15.0`
- `typing-inspection 0.4.2`
- `urllib3 2.7.0`
- `websockets 16.0`
- `yarl 1.24.2`

### Audio, VAD, ASR, Alignment, and ML Support

- `absl-py 2.4.0`
- `accelerate 1.13.0`
- `antlr4-python3-runtime 4.9.3`
- `audioread 3.1.0`
- `braceexpand 0.1.7`
- `cloudpickle 3.1.2`
- `datasets 4.8.5`
- `decorator 5.3.1`
- `dill 0.4.1`
- `editdistance 0.8.1`
- `einops 0.8.2`
- `fiddle 0.3.0`
- `graphviz 0.21`
- `hydra-core 1.3.2`
- `inflect 7.5.0`
- `jiwer 3.1.0`
- `joblib 1.5.3`
- `kaldi-native-fbank 1.22.3`
- `kaldi-python-io 1.2.2`
- `kaldialign 0.9.1`
- `kaldiio 2.18.1`
- `lazy-loader 0.5`
- `lhotse 1.33.0`
- `libcst 1.8.6`
- `librosa 0.11.0`
- `lightning 2.4.0`
- `lightning-utilities 0.15.3`
- `llvmlite 0.47.0`
- `lxml 6.1.1`
- `marshmallow 4.3.0`
- `mediapy 1.1.6`
- `ml-dtypes 0.5.4`
- `msgpack 1.1.2`
- `multiprocess 0.70.19`
- `narwhals 2.22.0`
- `networkx 3.6.1`
- `numba 0.65.1`
- `numexpr 2.13.1`
- `numpy 2.4.6`
- `omegaconf 2.3.0`
- `onnx 1.21.0`
- `optuna 4.9.0`
- `pandas 3.0.3`
- `peft 0.19.1`
- `pillow 12.2.0`
- `platformdirs 4.10.0`
- `pooch 1.9.0`
- `protobuf 5.29.6`
- `psutil 7.2.2`
- `pyannote-core 6.0.1`
- `pyannote-database 6.1.1`
- `pyannote-metrics 4.1`
- `pyarrow 24.0.0`
- `pydub 0.25.1`
- `pyloudnorm 0.2.0`
- `pytorch-lightning 2.6.5`
- `rapidfuzz 3.14.5`
- `regex 2026.5.9`
- `resampy 0.4.3`
- `ruamel-yaml 0.19.1`
- `sacrebleu 2.6.0`
- `sacremoses 0.1.1`
- `safetensors 0.7.0`
- `scikit-learn 1.9.0`
- `scipy 1.17.1`
- `sentencepiece 0.2.1`
- `soundfile 0.13.1`
- `sox 1.5.0`
- `soxr 1.1.0`
- `sympy 1.14.0`
- `tensorboard 2.20.0`
- `tensorboard-data-server 0.7.2`
- `text-unidecode 1.3`
- `textgrid 1.6.1`
- `threadpoolctl 3.6.0`
- `tokenizers 0.22.2`
- `torchmetrics 1.9.0`
- `transformers 4.57.6`
- `triton 3.7.0`
- `wandb 0.27.0`
- `webdataset 1.0.2`
- `whisper-normalizer 0.1.12`
- `wrapt 2.2.1`
- `xxhash 3.7.0`

### Optional CUDA and NVIDIA Runtime Packages

These packages may be present when CUDA-enabled PyTorch, NeMo, or CUDA toolkit wheels are installed:

- `cuda-bindings 13.3.1`
- `cuda-pathfinder 1.5.5`
- `cuda-toolkit 13.0.2`
- `nvidia-cublas 13.1.1.3`
- `nvidia-cuda-cupti 13.0.85`
- `nvidia-cuda-nvrtc 13.0.88`
- `nvidia-cuda-runtime 13.0.96`
- `nvidia-cudnn-cu13 9.20.0.48`
- `nvidia-cufft 12.0.0.61`
- `nvidia-cufile 1.15.1.6`
- `nvidia-curand 10.4.0.35`
- `nvidia-cusolver 12.0.4.66`
- `nvidia-cusparse 12.6.3.3`
- `nvidia-cusparselt-cu13 0.8.1`
- `nvidia-nccl-cu13 2.29.7`
- `nvidia-nvjitlink 13.0.88`
- `nvidia-nvshmem-cu13 3.4.5`
- `nvidia-nvtx 13.0.85`

### Source Release Build, Test, and Lint Tools

These tools are used for source packaging, verification, and local development. They are not part of
the normal end-user runtime as standalone application dependencies:

| Package | Locked Version | License |
| --- | --- | --- |
| `iniconfig` | `2.3.0` | MIT |
| `pluggy` | `1.6.0` | MIT |
| `Pygments` | `2.20.0` | BSD-2-Clause |
| `pytest` | `9.0.3` | MIT |
| `ruff` | `0.15.15` | MIT |
| `setuptools` | `81.0.0` | MIT |

## Host-Provided Build Tools, Runtimes, and Remote Services

| Component | Source | License / Terms | Notes |
| --- | --- | --- | --- |
| `ffmpeg` / `ffprobe` | User-provided host binaries | The license terms for the exact FFmpeg build installed on the host apply. FFmpeg builds are commonly LGPL-2.1-or-later or GPL, depending on build configuration. | Required for media normalization, probing, and chunk extraction. Segmentwright does not vendor FFmpeg binaries. |
| Ollama server and CLI | User-installed Ollama runtime | Ollama project license and terms apply to the installed runtime. | Used only by the Gemma resegmentation path. Segmentwright can start a local `ollama serve` process, but it does not install Ollama. |
| Google Generative Language API (`Gemini`) | Remote Google service | Google API, model, and service terms apply. | Used for built-in Gemini transcription. `--transcript` mode skips this service. No Gemini SDK model weights are redistributed by this repository. |
| Hugging Face Hub | Remote Hugging Face service | Hugging Face service and repository terms apply. | Used to download FireRedVAD model files and NeMo/Hugging Face model artifacts. |

## Downloaded Runtime, Model, and Artifact Sources

`segmentwright` does not vendor the following runtime files, model files, or derived artifacts in the
repository. They are downloaded or materialized locally when the relevant code path is used.

| Artifact | Source | License / Terms | Notes |
| --- | --- | --- | --- |
| FireRedVAD model files (`model.pth.tar`, `cmvn.ark`) | <https://huggingface.co/FireRedTeam/FireRedVAD> | Apache-2.0 according to the upstream model card | Downloaded automatically by default if the configured FireRedVAD model directory is missing. |
| Japanese forced-alignment model `nvidia/parakeet-tdt_ctc-0.6b-ja` | <https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja> | CC-BY-4.0 according to the upstream model card | Legacy Japanese alignment option. |
| English forced-alignment model `nvidia/parakeet-ctc-0.6b` | <https://huggingface.co/nvidia/parakeet-ctc-0.6b> | CC-BY-4.0 according to the upstream model card | Legacy English alignment option. |
| Default Gemma resegmentation model `gemma4:12b` | <https://ollama.com/library/gemma4:12b> | Google Gemma terms apply to the model weights; Ollama terms apply to Ollama distribution and runtime | Used with `--segmentation gemma` (also `resegmentation`). Install it separately in Ollama. |
| Lower-spec resegmentation model `gemma3:4b-it-qat` | <https://ollama.com/library/gemma3:4b-it-qat> | Google Gemma terms apply to the model weights; Ollama terms apply to Ollama distribution and runtime | Optional lower-memory local resegmentation model. |
| Conservative comparison model `gemma3:12b-it-qat` | <https://ollama.com/library/gemma3:12b-it-qat> | Google Gemma terms apply to the model weights; Ollama terms apply to Ollama distribution and runtime | Supported for older comparison runs and manual overrides. |
| Custom Gemini, Ollama, or alignment model IDs | User-selected model provider or local model source | Terms for the selected upstream model and service apply | Segmentwright exposes model override flags. The user is responsible for reviewing the terms for custom models. |

## Optional Japanese Integrated Engine

`models install --github` uses a separately installed [GitHub CLI](https://github.com/cli/cli)
to download private release assets. The CLI is not bundled with Segmentwright.

The local `ja-integrated` v1.0.0 bundle is separate from the source and wheel. It
contains four fine-tuned Japanese encoders, their shared tokenizer and configuration,
and supporting estimators, weights and inference parameters. No public distribution
of this bundle has been approved. Before any publication, review the rights to
the subtitle and audio training materials, the derived checkpoints, and the
applicable upstream attribution, license and notice requirements. The project's
source license does not establish permission to redistribute these artifacts.

### Model provenance

[Product pins](src/segmentwright/models/pins.py) record the expected sizes and
SHA-256 digests for the 13 local inference files and 32 external model files. Kanaria has a separate manifest.
The training input and intermediate research checkpoints are excluded. The
following license identifiers describe the upstream model cards.

| Component | Source and revision | License | Role |
| --- | --- | --- | --- |
| Japanese ModernBERT | [SB Intuitions modernbert-ja-130m](https://huggingface.co/sbintuitions/modernbert-ja-130m/tree/28c180b16463ba6f3fa79b48756fbf21586fe23e) | MIT | Base model for the direct, language, C5 context and two-line speaker models, plus shared tokenizer and configuration. Preserve the upstream copyright and license notice with any permitted redistribution. |
| Cohere Transcribe 2.0 | [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) | Apache-2.0 | Forced alignment and acoustic features. |
| Nemotron 3 Diarization | [NVIDIA](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) | OpenMDW-1.1 | Speaker activity. This is separate from the experimental Nemotron forced aligner. |
| FireRedVAD | [FireRedTeam](https://huggingface.co/FireRedTeam/FireRedVAD/tree/7990aaccc6b7aec1e527743bd30201f2c4a03b8c/VAD) | Apache-2.0 | Speech activity. |
| MOSS-Transcribe-Diarize | [OpenMOSS-Team](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) | Apache-2.0 | Full-source speech and speaker evidence. The pinned local snapshot includes processor and model code. |

### Optional language and audio runtimes

- The integrated editor requires the [MOSS overlay](requirements-ja-moss.txt)
  with Transformers 5.6.0 and Hugging Face Hub 1.10.2. The CPU editor uses
  [pykakasi](https://pypi.org/project/pykakasi/2.3.0/) (GPL-3.0-or-later per the installed distribution metadata) for Japanese readings.
  Review its license and those of the included dictionaries before bundling.
  These packages are installed separately. The [Kanaria worker](#optional-kanaria-worker)
  is also required for integrated generation.

- The Japanese text worker uses Transformers, Tokenizers and Safetensors
  (Apache-2.0). The separate [audio overlay](requirements-ja-audio.txt) uses a
  [pinned Transformers revision](https://github.com/huggingface/transformers/commit/7e9e270f4cc745639346a7a334924d672c1866fd),
  Tokenizers, Hugging Face Hub, Safetensors and Kernels (Apache-2.0).
- [Fugashi](https://github.com/polm/fugashi#license-and-copyright-notice) is MIT.
  Its wheels include MeCab binaries under a BSD license. The
  [unidic-lite](https://pypi.org/project/unidic-lite/1.0.8/) package offers its
  wrapper under MIT or WTFPL and distributes UniDic 2.1.2 under BSD terms.
  Retain the dictionary and bundled binary notices if packaging these wheels.
- The [parser environment](requirements-ja-ginza.txt) uses spaCy,
  [GiNZA and ja-ginza](https://github.com/megagonlabs/ginza#license) (MIT),
  SudachiPy and SudachiDict-core (Apache-2.0). The ja-ginza 5.3.0 model metadata
  lists the training and lexical sources separately, including UD Japanese BCCWJ
  and GSK2014-A. Retain the model metadata and consult the source-specific terms
  before reusing any underlying corpus.
- The estimators rely on the tested scikit-learn 1.9.0 and joblib 1.5.3
  versions (BSD-3-Clause). Only load serialized estimators whose bytes match the
  digest in the installed source. The local bundle includes no Python runtime.

## Redistribution Guidance

- If you distribute `segmentwright` source, preserve `LICENSE` and this notice.
- If you distribute an environment, container, installer, or frozen application that bundles Python
  wheels, preserve the license files and notices included in those wheels.
- If you bundle CUDA-enabled PyTorch, NeMo, CUDA, or NVIDIA runtime packages, include the applicable
  NVIDIA, PyTorch, CUDA, and package-specific notices for the exact wheels shipped.
- If you bundle FFmpeg binaries, include the license and configuration notices for the exact FFmpeg
  build shipped. Segmentwright itself does not vendor FFmpeg.
- If you bundle Ollama or an Ollama-managed model cache, include the notices and terms for Ollama and
  each bundled model.
- If you redistribute FireRedVAD or NVIDIA Parakeet model weights, preserve the applicable upstream
  model-card license and attribution material.
- If you redistribute Gemma model weights, review and comply with Google's Gemma terms for the exact
  model artifact.
- If you enable paid Gemini transcription for users, review and comply with the applicable Google API
  and model terms for your product context.
- Refresh this notice whenever `pyproject.toml`, `uv.lock`, bundled runtimes, model defaults, or
  model download sources change in a way that affects third-party obligations.

## Scribe transcription

Segmentwright Scribe 0.7.1 (MIT, copyright 2026 oukeidos) is included in this distribution.
HTTPX (BSD-3-Clause) handles OpenRouter requests. OpenRouter and the selected upstream
provider apply their own service terms. Model weights are installed separately.

## Optional local workers

The optional local installer uses separately resolved dependencies and model
weights outside the base environment. Granite Speech
5.0 TurboCTC (IBM) and FireRedVAD retain
their upstream licenses and model documentation. The installer records fixed
model revisions and file hashes and downloads available model cards/license
files. Consult those files and the worker lock files for the installed components.

## Optional Haas Japanese runtime

The bundled `src/segmentwright/scribe/haas/vendor/` contains unmodified inference
source, README, dependency project and lockfile from
[Third Intelligence Haas-ASR](https://github.com/third-intelligence/Haas-ASR),
commit `acc614f68769dcbfae9dba96b48439c4a66295af`. Its Apache-2.0 license is retained
in `vendor/LICENSE`. File hashes and source identity are in `vendor/ORIGIN.json`.
The upstream source is installed only in the optional isolated Haas environment.

The separately downloaded `third-intelligence/Haas-ja-v1.0` model is pinned to
revision `660728d39019e5e065046154beca44ac9a66a540` and declares Apache-2.0.
NeMo, flash-linear-attention, Triton, PyTorch and their dependencies retain their
own licenses. Versions and distribution hashes are recorded in the bundled
upstream `uv.lock`. The Segmentwright wheel excludes weights and dependency binaries.

## Optional Cohere worker

The opt-in Cohere preset downloads [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/8a0c7272cdf99168c6e10da85da28d532502f50c)
separately. Its model card declares Apache-2.0. The Segmentwright wheel contains a
checksum manifest and no model weights. The isolated environment uses PyTorch,
TorchAudio, Transformers, Accelerate, SoundFile and their dependencies,
including NVIDIA CUDA libraries. See `src/segmentwright/scribe/cohere/cohere.lock`
for pinned versions and the installed distributions for their license terms.

## Optional Kanaria worker

The Japanese CPU preset downloads [Parakeet-Inc/kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria/tree/f3a3e7d8d36931e281bebc41764d705b64895339/onnx/v1_0)
separately. The wheel includes a checksum manifest for the Q8 encoder, decoder,
joiner and vocabulary. The worker implements the model's filterbank and greedy
decoding protocol with ONNX Runtime, NumPy and kaldi-native-fbank. See
`src/segmentwright/scribe/kanaria/kanaria.lock` for the pinned environment and
the upstream model repository and installed distributions for applicable terms.
