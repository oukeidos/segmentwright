"""Run each speech model offline, in its own process and dependency overlay."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ..languages import LANGUAGES
from ..models import verify_external
from ..setup_runtime import runtime_path
from ..worker_progress import forward
from .progress import IntegratedProgress, phase


def runtime_paths(vad_dir: Path | None = None) -> dict[str, Path]:
    """Resolve only the shared audio dependencies, including pinned MOSS code."""
    cohere = runtime_path("audio")
    moss = runtime_path("moss")
    for module in ("cohere_asr_v2", "nemotron3_diarization"):
        if not (cohere / "transformers/models" / module).is_dir():
            raise ValueError(
                f"Missing {module} at {cohere}. Run segmentwright setup "
                "(add --device cpu for CPU) or see requirements-speech-audio.txt."
            )
    if not (moss / "transformers").is_dir():
        raise ValueError(
            f"Missing MOSS libraries at {moss}. Run segmentwright setup "
            "(add --device cpu for CPU) or see requirements-speech-moss.txt."
        )
    return dict(verify_external(vad_dir), cohere_lib=cohere.absolute(), moss_lib=moss)


def prepare(
    root: Path,
    language: str,
    *,
    paths: dict[str, Path] | None = None,
    vad_dir: Path | None = None,
    device: str = "cuda",
    batch_size: int | None = None,
    progress: IntegratedProgress | None = None,
) -> None:
    """Read the input manifest and write token times, channel activity and MOSS windows.

    Pass the result of runtime_paths when these dependencies have already been
    verified in the current job. Model outputs and logs stay in the job directory.
    """
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported speech language: {language}")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported audio device: {device}")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Audio batch size must be a positive integer")
    if paths is None:
        paths = runtime_paths(vad_dir)
    root = root.resolve()
    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN"):
        env.pop(key, None)
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    log = root / "audio.log"
    with TemporaryDirectory(dir=root) as tmp, log.open("wb") as stream:
        env.update(TMPDIR=tmp, HF_MODULES_CACHE=str(Path(tmp) / "modules"))
        for name in ("cohere", "nemotron", "moss"):
            library = paths["moss_lib" if name == "moss" else "cohere_lib"]
            env["PYTHONPATH"] = os.pathsep.join((str(library), str(Path(__file__).parents[2])))
            with phase(progress, name) as receive, forward(env, receive) as fds:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "segmentwright.speech_syntax.audio_worker",
                        name,
                        paths[name],
                        root,
                        language,
                        device,
                        "" if batch_size is None else str(batch_size),
                    ],
                    env=env,
                    pass_fds=fds,
                    cwd=tmp,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                if result.returncode:
                    raise RuntimeError(
                        f"{name} audio worker exited {result.returncode}. See {log}."
                    )
