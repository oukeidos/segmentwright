"""Batch text inference. Each model lives only for the duration of its worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from ..setup_runtime import runtime_path
from . import text_models as models


def _pack(language: str) -> str:
    if language not in models.PACKS:
        raise ValueError(f"Unsupported speech text language {language!r}")
    return models.PACKS[language]


def _worker(script: str, request: dict, device: str) -> dict:
    # UDMono resolves its encoder by repository ID relative to the working
    # directory. Isolated mode keeps the cache and PYTHONPATH off sys.path.
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported speech text device {device!r}")
    request = dict(request, device=device)
    root = models.model_root()
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
    )
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN"):
        env.pop(key, None)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    python = Path(sys.executable)
    if script == "text_ud.py":
        python = runtime_path("udmono", device=device)
        if not python.is_file() or not os.access(python, os.X_OK):
            raise FileNotFoundError(
                f"Missing {device} UDMono Python at {python}. Run segmentwright setup "
                f"--device {device} or set SEGMENTWRIGHT_UDMONO_PYTHON."
            )
        models.verify(root, models.UDMONO, pack=request["pack"])
    else:
        models.verify(root, models.HORIZON)

    result = subprocess.run(
        [str(python), "-IB", str(Path(__file__).with_name(script).resolve())],
        input=json.dumps(request, ensure_ascii=False).encode(),
        cwd=root,
        env=env,
        capture_output=True,
    )
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip().splitlines()
        detail = reason[-1] if reason else f"exit {result.returncode}"
        raise RuntimeError(f"Speech text worker {script} failed: {detail}")
    data = json.loads(result.stdout)
    if not isinstance(data, dict) or data.keys() != request["texts"].keys():
        raise RuntimeError(f"Incomplete result from speech text worker {script}")
    return data


def punctuation(texts: dict[str, str], language: str, *, device: str = "cuda") -> dict[str, dict]:
    """Return raw punctuation probabilities at source code-point boundaries."""
    _pack(language)
    return _worker("text_horizon.py", {"texts": texts, "models": models.HORIZON}, device)


def dependencies(
    texts: dict[str, str], limits: dict[str, list[int]], language: str, *, device: str = "cuda"
) -> dict[str, list]:
    """Return [start, end, head, relation, UPOS] rows with zero-based word heads.

    End offsets are exclusive and a root has head -1. Each turn is parsed
    in isolation. Head indices refer to the complete document's word list.
    """
    pack = _pack(language)
    if limits.keys() != texts.keys():
        raise ValueError("Expected one set of turn limits per document")
    for key, text in texts.items():
        cuts = limits[key]
        if (
            not cuts
            or any(type(cut) is not int for cut in cuts)
            or cuts[0] != 0
            or cuts[-1] != len(text)
            or any(a >= b for a, b in zip(cuts[:-1], cuts[1:], strict=True))
        ):
            raise ValueError("Turn limits must increase strictly from zero to the text length")
    return _worker(
        "text_ud.py",
        {"texts": texts, "limits": limits, "models": models.UDMONO, "pack": pack},
        device,
    )


def preflight(
    language: str, *, device: str = "cuda", detail: Callable[[str], None] | None = None
) -> None:
    """Verify both checkpoints, runtimes and devices without loading weights twice."""
    if detail:
        detail(f"Checking UDMono ({language}, {device})...")
    dependencies({}, {}, language, device=device)
    if detail:
        detail(f"Checking Horizon Small ({device})...")
    punctuation({}, language, device=device)
