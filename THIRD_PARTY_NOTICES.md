# Third-Party Notices

## What the public package contains

| Component | Included in source and wheel | Where to find its terms |
| --- | --- | --- |
| Segmentwright and integrated Segmentwright Scribe 0.7.1 | Project code, CLI, manifests and worker setup files | [MIT](LICENSE), copyright 2026 oukeidos |
| Third Intelligence Haas-ASR | Pinned inference source and supporting files, even when the worker is unused | [Apache-2.0](src/segmentwright/scribe/haas/vendor/LICENSE) and [source inventory](src/segmentwright/scribe/haas/vendor/ORIGIN.json) |
| Kanaria and MOSS | Worker integrations, manifests and notices | [Apache-2.0](licenses/Apache-2.0.txt), [Kanaria NOTICE](licenses/kanaria/NOTICE), [SB Intuitions MIT notice](licenses/kanaria/LICENSE-MIT-ModernBERT-Ja-70M.txt) |

The wheel stores this document, the project license and the `licenses/` tree
under `segmentwright-*.dist-info/licenses/`. The Haas copy also stays beside
the source at `segmentwright/scribe/haas/vendor/LICENSE`. Relative source
links in this document refer to the root of the source checkout.

Model weights, the private Japanese inference bundle, external model code
downloaded at setup, dependency wheels and host binaries are installed
separately. Each retains its own terms. A container or offline installer
that includes those files needs its own review of the actual contents.

## Notice basis

- [Project metadata](pyproject.toml) and [main lockfile](uv.lock)
- [Cohere alignment](requirements-cohere.txt), [Japanese audio](requirements-ja-audio.txt),
  [GiNZA](requirements-ja-ginza.txt) and [MOSS](requirements-ja-moss.txt) environments
- [Japanese model pins](src/segmentwright/models/pins.py) and the worker
  manifests and locks listed below

Versions and applicable terms can vary with the platform, CUDA runtime,
language and model selection. The inventory identifies upstream projects.
Use the license files shipped with the exact artifacts for redistribution.

## Direct Python Dependencies Declared By This Project

### Core Runtime

| Package | Locked Version | License | Purpose |
| --- | --- | --- | --- |
| `fireredvad` | `0.0.2` | Apache-2.0 | Provides local VAD and audio-event detection used for speech-region discovery. |
| `google-genai` | `2.7.0` | Apache-2.0 | Calls Gemini when selected for transcription. |
| `httpx` | `0.28.1` | BSD-3-Clause | Sends OpenRouter requests. |
| `huggingface-hub` | `0.36.2` | Apache-2.0 | Downloads FireRedVAD and NeMo/Hugging Face model artifacts. |
| `nemo-toolkit[asr]` | `2.7.3` | Apache-2.0 | Loads NVIDIA NeMo ASR/CTC models for forced alignment. |
| `pydantic` | `2.13.4` | MIT | Validates external transcript JSON and structured data. |
| `python-dotenv` | `1.2.2` | BSD-3-Clause | Loads local Gemini API key configuration from env files. |
| `torch` | `2.12.0` | BSD-3-Clause | Provides the tensor runtime used by VAD and forced alignment stacks. |
| `torchaudio` | `2.11.0` | BSD-2-Clause | Loads and resamples audio for local alignment. |
| `torchcodec` | `0.14.0` | BSD-3-Clause | Provides media decoding support in the PyTorch ecosystem. |

### Optional desktop app (`gui`)

| Package | Locked version | License expression from package metadata |
| --- | --- | --- |
| `PySide6-Essentials` | `6.12.1` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only |
| `shiboken6` | `6.12.1` | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only |

The bindings and Qt libraries are installed separately. The Segmentwright
wheel contains the GUI source and uses fonts available on the system.

### Speech and syntax editor and Japanese engine extra (`ja`)

| Package | Locked version | Project license |
| --- | --- | --- |
| `joblib` | `1.5.3` | BSD-3-Clause |
| `numba` | `0.65.1` | BSD-2-Clause |
| `numpy` | `2.4.6` | BSD-3-Clause |
| `regex` | `2026.5.9` | Apache-2.0 AND CNRI-Python |
| `safetensors` | `0.7.0` | Apache-2.0 |
| `scikit-learn` | `1.9.0` | BSD-3-Clause |
| `scipy` | `1.17.1` | BSD-3-Clause |
| `tokenizers` | `0.22.2` | Apache-2.0 |
| `transformers` | `4.57.6` | Apache-2.0 |

Binary packages such as NumPy and SciPy can include additional libraries
and notices. The versions here describe the main environment. The audio
and MOSS workers load different Transformers versions.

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
- `numexpr 2.13.1`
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
- `torchmetrics 1.9.0`
- `triton 3.7.0`
- `wandb 0.27.0`
- `webdataset 1.0.2`
- `whisper-normalizer 0.1.12`
- `wrapt 2.2.1`
- `xxhash 3.7.0`

### Additional transitive and platform-specific packages

- `alembic 1.18.4`
- `asttokens 3.0.1`
- `click 8.4.1`
- `colorama 0.4.6`
- `colorlog 6.10.1`
- `contourpy 1.3.3`
- `cycler 0.12.1`
- `cytoolz 1.1.0`
- `executing 2.2.1`
- `fonttools 4.63.0`
- `gitdb 4.0.12`
- `gitpython 3.1.50`
- `greenlet 3.5.1`
- `grpcio 1.81.0`
- `indic-numtowords 1.1.0`
- `intervaltree 3.2.1`
- `ipython 9.14.0`
- `ipython-pygments-lexers 1.1.1`
- `jedi 0.20.0`
- `jinja2 3.1.6`
- `kiwisolver 1.5.0`
- `mako 1.3.12`
- `markdown 3.10.2`
- `markupsafe 3.0.3`
- `matplotlib 3.10.9`
- `matplotlib-inline 0.2.2`
- `more-itertools 11.1.0`
- `mpmath 1.3.0`
- `nv-one-logger-core 2.3.1`
- `nv-one-logger-pytorch-lightning-integration 2.3.1`
- `nv-one-logger-training-telemetry 2.3.1`
- `overrides 7.7.0`
- `parso 0.8.7`
- `pexpect 4.9.0`
- `portalocker 3.2.0`
- `prompt-toolkit 3.0.52`
- `ptyprocess 0.7.0`
- `pure-eval 0.2.3`
- `pyparsing 3.3.2`
- `python-dateutil 2.9.0.post0`
- `pywin32 311`
- `sentry-sdk 2.61.1`
- `six 1.17.0`
- `smmap 5.0.3`
- `sortedcontainers 2.4.0`
- `sqlalchemy 2.0.50`
- `stack-data 0.6.3`
- `strenum 0.4.15`
- `tabulate 0.10.0`
- `toml 0.10.2`
- `toolz 1.1.0`
- `traitlets 5.15.1`
- `typeguard 4.5.2`
- `tzdata 2026.2`
- `wcwidth 0.7.0`
- `werkzeug 3.1.8`
- `wget 3.2`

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

These packages support source builds and development. Some also occur in runtime dependency trees.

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
| `ffmpeg` / `ffprobe` | User-provided host binaries | See [FFmpeg licensing](https://ffmpeg.org/legal.html) and the exact build configuration. FFmpeg builds are commonly LGPL-2.1-or-later or GPL, depending on build configuration. | Required for media normalization, probing, and chunk extraction. Segmentwright does not vendor FFmpeg binaries. |
| Ollama server and CLI | User-installed Ollama runtime | [Ollama runtime license](https://github.com/ollama/ollama/blob/main/LICENSE) and applicable service terms. | Used only with `--segmentation llm`. Segmentwright can start a local `ollama serve` process, but it does not install Ollama. |
| Google Generative Language API (`Gemini`) | Remote Google service | [Gemini API terms](https://ai.google.dev/gemini-api/terms) and applicable model terms. | Used when Gemini transcription is selected. `--transcript` mode skips this service. No Gemini SDK model weights are redistributed by this repository. |
| Hugging Face Hub | Remote Hugging Face service | [Hub terms](https://huggingface.co/terms-of-service) and each repository’s terms. | Hosts separately installed weights, model code and other artifacts. |
| ModelScope China | Optional remote model host | [ModelScope terms](https://modelscope.cn/protocol/用户协议与隐私政策) and each repository’s terms. | Supplies pinned files when selected with `--model-source modelscope`. |

## ModelScope downloads

The [download option](docs/INSTALLATION.md#model-download-source) retrieves
files on the user's machine. The upstream repositories and licenses are listed
below. The ModelScope uploader can differ from the upstream author. Segmentwright
checks file identity against pinned SHA-256 values. This check establishes
neither uploader affiliation nor redistribution rights.

| Component | ModelScope repository |
| --- | --- |
| Cohere Transcribe 2.0 | [CohereLabs/cohere-transcribe-2.0](https://modelscope.cn/models/CohereLabs/cohere-transcribe-2.0) |
| FireRedVAD | [FireRedTeam/FireRedVAD](https://modelscope.cn/models/FireRedTeam/FireRedVAD) |
| Nemotron diarization | [nv-community/Nemotron-3-Diarization](https://modelscope.cn/models/nv-community/Nemotron-3-Diarization) |
| MOSS | [openmoss/MOSS-Transcribe-Diarize](https://modelscope.cn/models/openmoss/MOSS-Transcribe-Diarize) |
| Horizon Small | [paincupid/punctuation-restoration-small](https://modelscope.cn/models/paincupid/punctuation-restoration-small) |
| XLM-R large | [FacebookAI/xlm-roberta-large](https://modelscope.cn/models/FacebookAI/xlm-roberta-large) |
| UDMono | [TurkuNLP/udmono-models](https://modelscope.cn/models/TurkuNLP/udmono-models) |
| Haas-ja | [third-intelligence/Haas-ja-v1.0](https://modelscope.cn/models/third-intelligence/Haas-ja-v1.0) |
| Parakeet English | [nv-community/parakeet-ctc-0.6b](https://modelscope.cn/models/nv-community/parakeet-ctc-0.6b) |
| Parakeet Japanese | [nv-community/parakeet-tdt_ctc-0.6b-ja](https://modelscope.cn/models/nv-community/parakeet-tdt_ctc-0.6b-ja) |
| Nemotron Ultra V2 forced aligner and companion wheel | [ayuannn/Nemotron-3.5-ForcedAligner-Ultra-V2](https://modelscope.cn/models/ayuannn/Nemotron-3.5-ForcedAligner-Ultra-V2) |

See the pinned revisions for [editor and transcription models](src/segmentwright/model_source.py)
and [standalone alignment](src/segmentwright/alignment_models.py).

## Downloaded Runtime, Model, and Artifact Sources

`segmentwright` does not vendor the following runtime files, model files, or derived artifacts in the
repository. They are downloaded or materialized locally when the relevant code path is used.

| Artifact | Source | License / Terms | Notes |
| --- | --- | --- | --- |
| FireRedVAD model files (`model.pth.tar`, `cmvn.ark`) | <https://huggingface.co/FireRedTeam/FireRedVAD> | Apache-2.0 according to the upstream model card | Downloaded automatically by default if the configured FireRedVAD model directory is missing. |
| Default forced-alignment model | [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | Apache-2.0 | The [alignment environment](requirements-cohere.txt), Japanese integrated engine and Scribe preset have separate setups. Check each snapshot independently. |
| Experimental forced-alignment model | [Nemotron-3.5-ForcedAligner-Ultra-V2](https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2/tree/9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1) | OpenMDW-1.1 per model card | The companion wheel requires separate review below. |
| Japanese forced-alignment model `nvidia/parakeet-tdt_ctc-0.6b-ja` | <https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja> | CC-BY-4.0 according to the upstream model card | Legacy Japanese alignment option. |
| English forced-alignment model `nvidia/parakeet-ctc-0.6b` | <https://huggingface.co/nvidia/parakeet-ctc-0.6b> | CC-BY-4.0 according to the upstream model card | Legacy English alignment option. |
| Default Gemma resegmentation model `gemma4:12b` | <https://ollama.com/library/gemma4:12b> | [Apache-2.0 for Gemma 4](https://huggingface.co/google/gemma-4-12B-it) | Used with `--segmentation llm`. Install it separately in Ollama. |
| Lower-spec resegmentation model `gemma3:4b-it-qat` | <https://ollama.com/library/gemma3:4b-it-qat> | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) | Optional lower-memory local resegmentation model. |
| Conservative comparison model `gemma3:12b-it-qat` | <https://ollama.com/library/gemma3:12b-it-qat> | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) | Supported for older comparison runs and manual overrides. |
| Custom Gemini, Ollama, or alignment model IDs | User-selected model provider or local model source | Terms for the selected upstream model and service apply | Segmentwright exposes model override flags. The user is responsible for reviewing the terms for custom models. |

The experimental [Nemotron companion wheel](https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2/tree/9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1/companion/dist)
(`nemotron-fa-ultra` 0.7.0) is installed separately. Six individual modules carry NVIDIA
Apache-2.0 headers. The wheel metadata gives no license for the package as a
whole. Confirm redistribution rights for the remaining code before including
the wheel in any package or image.

## Speech and syntax editor

The multilingual default editor uses separately installed weights.
See the [setup guide](docs/SPEECH_SYNTAX.md) and the
[file manifest](src/segmentwright/speech_syntax/text_models.py) for revisions
and checksums. The source distribution and wheel contain no model weights.

| Component | Upstream terms and notices |
| --- | --- |
| [Horizon Small punctuation restoration](https://huggingface.co/Horizon-Labs/punctuation-restoration-small/tree/23399c0377ed6202a3b8a79265087db6f92bafc8) | Apache-2.0. The installer keeps LICENSE and NOTICE, including the MIT notice for mmBERT-small. |
| [UDMono](https://huggingface.co/TurkuNLP/udmono-models#licenses) | The authors release the models under Apache-2.0. Review the model card's guidance for your jurisdiction and use. Source treebanks have separate licenses, listed below. |
| [XLM-R large](https://huggingface.co/FacebookAI/xlm-roberta-large) | MIT. The UDMono packs share this encoder. |

Horizon uses
the [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small#model-architecture)
tokenizer, which the base model card identifies as Gemma 2. Review the
[Gemma terms](https://ai.google.dev/gemma/terms) before redistributing tokenizer
files. Segmentwright packages contain no Horizon weights or tokenizer files.

Training corpora are separate. The pinned catalog identifies these source treebanks.

- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers [Spanish AnCora](https://universaldependencies.org/treebanks/es_ancora/).
- [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) covers [Korean KAIST](https://universaldependencies.org/treebanks/ko_kaist/), [Japanese GSD](https://universaldependencies.org/treebanks/ja_gsd/), [Chinese GSDSimp](https://universaldependencies.org/treebanks/zh_gsdsimp/), [English EWT](https://universaldependencies.org/treebanks/en_ewt/), [German GSD](https://universaldependencies.org/treebanks/de_gsd/), [French GSD](https://universaldependencies.org/treebanks/fr_gsd/), [Italian ParlaMint](https://universaldependencies.org/treebanks/it_parlamint/), [Portuguese Bosque](https://universaldependencies.org/treebanks/pt_bosque/) and [Dutch Alpino](https://universaldependencies.org/treebanks/nl_alpino/).

The [UDMono Python worker](https://pypi.org/project/udmono/) has its own
[runtime requirements](requirements-speech-text.txt). The layout and timing
solvers use Numba and SciPy from the `speech` extra. For FireRedVAD, the Cohere
aligner, Nemotron diarization and MOSS, see [model provenance](#model-provenance).
For audio rechecks see the [Cohere worker](#optional-cohere-worker).

## Optional Japanese Integrated Engine

`models install --github` uses a separately installed [GitHub CLI](https://github.com/cli/cli)
to download private release assets. The CLI is not bundled with Segmentwright.

The local `ja-integrated` v1.0.2 bundle is separate from the source and wheel. It
contains four fine-tuned Japanese encoders, their shared tokenizer and configuration,
the boundary feature vocabulary, calibrated decoder settings, supporting estimators
and weights. No public distribution
of this bundle has been approved. Before any publication, review the rights to
the subtitle and audio training materials, the derived checkpoints, and the
applicable upstream attribution, license and notice requirements. The project's
source license does not establish permission to redistribute these artifacts.

### Model provenance

[Product pins](src/segmentwright/models/pins.py) record the expected sizes and
SHA-256 digests for the 14 local inference files and 32 external model files. Kanaria has a separate manifest.
The training input and intermediate research checkpoints are excluded. The
following license identifiers describe the upstream model cards.

| Component | Source and revision | License | Role |
| --- | --- | --- | --- |
| Japanese ModernBERT | [SB Intuitions modernbert-ja-130m](https://huggingface.co/sbintuitions/modernbert-ja-130m/tree/28c180b16463ba6f3fa79b48756fbf21586fe23e) | MIT | Base model for the direct, language, C5 context and two-line speaker models, plus shared tokenizer and configuration. Preserve the upstream copyright and license notice with any permitted redistribution. |
| Cohere Transcribe 2.0 | [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) | Apache-2.0 | Forced alignment and acoustic features. |
| Nemotron 3 Diarization | [NVIDIA](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) | OpenMDW-1.1 | Speaker activity. This is separate from the experimental Nemotron forced aligner. |
| FireRedVAD | [FireRedTeam](https://huggingface.co/FireRedTeam/FireRedVAD/tree/7990aaccc6b7aec1e527743bd30201f2c4a03b8c/VAD) | Apache-2.0 | Speech activity. |
| MOSS-Transcribe-Diarize | [OpenMOSS-Team](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) | Apache-2.0 | Full-source speech and speaker evidence. The pinned local snapshot includes processor and model code. |

The [ModernBERT-Ja-130M license](https://huggingface.co/sbintuitions/modernbert-ja-130m/blob/28c180b16463ba6f3fa79b48756fbf21586fe23e/LICENSE)
at the revision above is byte-identical to the [SB Intuitions MIT notice](licenses/kanaria/LICENSE-MIT-ModernBERT-Ja-70M.txt)
provided with Kanaria. The two model sizes serve different purposes.

### MOSS model code and weights

`models install ja-integrated --external` obtains the pinned
[OpenMOSS-Team snapshot](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910)
separately. The [model card](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/10304d926740cf5a5cee05a268086e3265197910/README.md)
identifies [Apache-2.0](licenses/Apache-2.0.txt). The 17 pinned files include
three executable Python modules for configuration, processing and modeling.
The [worker](src/segmentwright/resegmentation/moss_worker.py) loads the
verified local snapshot with custom code enabled. Include those modules in
any review of a copied cache. Preserve the relevant upstream notices and
mark any modifications if redistributing them.

### Optional language and audio runtimes

- The integrated editor requires the [MOSS overlay](requirements-ja-moss.txt)
  with Transformers 5.6.0 and Hugging Face Hub 1.10.2. The CPU editor uses the
  Fugashi and UniDic installation in the Japanese audio overlay for readings.
  The [Kanaria worker](#optional-kanaria-worker)
  is also required for integrated generation.

- The MOSS overlay uses Transformers and Hugging Face Hub (Apache-2.0),
  Typer, Rich, markdown-it-py, mdurl and annotated-doc (MIT), and
  Shellingham (ISC). Consult the exact distributions
  for bundled data, subcomponents and notices.
- The Japanese text worker uses Transformers, Tokenizers and Safetensors
  (Apache-2.0). The separate [audio overlay](requirements-ja-audio.txt) uses a
  [pinned Transformers revision](https://github.com/huggingface/transformers/commit/7e9e270f4cc745639346a7a334924d672c1866fd),
  Tokenizers, Hugging Face Hub, Safetensors and Kernels (Apache-2.0).
  The standalone Cohere alignment worker uses the same Transformers revision
  and SoundFile (BSD-3-Clause). Check the separate libsndfile notices in
  SoundFile wheels that bundle the native library.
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

## Scribe transcription

Segmentwright Scribe 0.7.1 (MIT, copyright 2026 oukeidos) is included in this distribution.
HTTPX (BSD-3-Clause) handles OpenRouter requests. [OpenRouter](https://openrouter.ai/terms)
and the selected upstream provider apply their own service terms. Model weights are installed separately.

## Optional local workers

The optional local installer uses separately resolved dependencies and model
weights outside the base environment. The [Granite worker](src/segmentwright/scribe/local/runtime.py)
pins [IBM Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/tree/1dd23f46f6d4e6eae2531982ba2e33220086dd97)
and [FireRedVAD](https://huggingface.co/FireRedTeam/FireRedVAD/tree/7990aaccc6b7aec1e527743bd30201f2c4a03b8c).
Both model cards declare Apache-2.0. Consult the downloaded model documentation,
the [Granite lockfile](src/segmentwright/scribe/local/granite.lock) and the
licenses in the installed distributions.

## Optional Haas Japanese runtime

The bundled `src/segmentwright/scribe/haas/vendor/` contains unmodified inference
source, README, dependency project and lockfile from
[Third Intelligence Haas-ASR](https://github.com/third-intelligence/Haas-ASR/tree/acc614f68769dcbfae9dba96b48439c4a66295af),
commit `acc614f68769dcbfae9dba96b48439c4a66295af`. Its Apache-2.0 license is retained
in `vendor/LICENSE`. File hashes and source identity are in `vendor/ORIGIN.json`.
The worker installs this bundled source into an isolated environment when
the Haas preset is set up.

The separately downloaded [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0/tree/660728d39019e5e065046154beca44ac9a66a540) model is pinned to
revision `660728d39019e5e065046154beca44ac9a66a540` and declares Apache-2.0.
NeMo, flash-linear-attention, Triton, PyTorch and their dependencies retain their
own licenses. Versions and distribution hashes are recorded in the bundled
upstream `uv.lock`. The Segmentwright wheel excludes weights and dependency binaries.

## Optional Cohere worker

The opt-in Cohere preset downloads [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/8a0c7272cdf99168c6e10da85da28d532502f50c)
separately. Its model card declares Apache-2.0. The Segmentwright wheel contains a
checksum manifest and no model weights. The isolated environment uses PyTorch,
TorchAudio, Transformers, Accelerate, SoundFile and their dependencies,
including NVIDIA libraries for CUDA installations. See the [CUDA lockfile](src/segmentwright/scribe/cohere/cohere.lock)
or the [CPU lockfile](src/segmentwright/scribe/cohere/cohere-cpu.lock)
for pinned versions and the installed distributions for their license terms.

## Optional Kanaria worker

Kanaria is optional for standalone transcription and required for Japanese
integrated generation, including jobs with a supplied transcript. The CPU
worker uses the same [Parakeet Inc. Kanaria v1.0 ONNX files](https://huggingface.co/Parakeet-Inc/kanaria/tree/f3a3e7d8d36931e281bebc41764d705b64895339/onnx/v1_0)
for initial transcription and selective verification. The [manifest](src/segmentwright/scribe/kanaria/model.json)
pins the Q8 encoder, decoder, joiner and vocabulary. The worker downloads
these four files separately from the attribution documents.

Parakeet Inc. fine-tuned [ReazonSpeech k2 v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2)
from Reazon Human Interaction Lab and exported the result to ONNX.
One encoder branch was initialized from [ModernBERT-Ja-70M](https://huggingface.co/sbintuitions/modernbert-ja-70m),
copyright 2025 SB Intuitions. The following copies match the pinned revision.

| Upstream document | Copy supplied with Segmentwright |
| --- | --- |
| [Kanaria Apache-2.0 license](https://huggingface.co/Parakeet-Inc/kanaria/blob/f3a3e7d8d36931e281bebc41764d705b64895339/LICENSE) | [Apache-2.0.txt](licenses/Apache-2.0.txt) |
| [Model attribution](https://huggingface.co/Parakeet-Inc/kanaria/blob/f3a3e7d8d36931e281bebc41764d705b64895339/NOTICE) | [NOTICE](licenses/kanaria/NOTICE) |
| [SB Intuitions MIT terms](https://huggingface.co/Parakeet-Inc/kanaria/blob/f3a3e7d8d36931e281bebc41764d705b64895339/LICENSE-MIT-ModernBERT-Ja-70M.txt) | [LICENSE-MIT-ModernBERT-Ja-70M.txt](licenses/kanaria/LICENSE-MIT-ModernBERT-Ja-70M.txt) |

The [worker lockfile](src/segmentwright/scribe/kanaria/kanaria.lock) pins
ONNX Runtime 1.24.4 (MIT), kaldi-native-fbank 1.23.0 (Apache-2.0),
NumPy 2.5.5 (BSD-3-Clause) and supporting packages. Preserve the individual
wheel notices, including those for embedded libraries, if shipping this runtime.

## Redistribution Guidance

- For the public source or wheel, preserve the project copyright and MIT
  license, this notice, the `licenses/` tree and the Haas license and provenance.
- For Apache-2.0 components, follow [section 4](https://www.apache.org/licenses/LICENSE-2.0).
  Include the license, retain applicable attribution and source notices,
  identify modified files and reproduce applicable upstream NOTICE content.
  Keep the three documents above with any redistribution of Kanaria weights.
- Review separately downloaded models and code before distributing an offline
  cache. Exclude private Japanese assets unless publication has been cleared.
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
- Check the exact Gemma tag and its license. The Gemma 4 and Gemma 3
  artifacts listed above have different terms.
- If you enable paid Gemini transcription for users, review and comply with the applicable Google API
  and model terms for your product context.
- Refresh this notice whenever `pyproject.toml`, `uv.lock`, bundled runtimes, model defaults, or
  model download sources change in a way that affects third-party obligations.
