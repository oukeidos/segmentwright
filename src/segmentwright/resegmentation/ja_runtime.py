"""Parent-side contract for the Japanese worker. Keep the two Transformers versions isolated."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import AppConfig
from ..models import VERSION, require_model, verify_external
from ..vad.base import VadSegment


def flag_timing(rows: list[dict], speech: list[VadSegment]) -> int:
    """Mark displays with no overlapping speech. The reference clock is never an input."""
    intervals = sorted((round(s.start_sec * 1000), round(s.end_sec * 1000)) for s in speech)
    cursor = flagged = 0
    for row in rows:
        while cursor < len(intervals) and intervals[cursor][1] <= row["start_ms"]:
            cursor += 1
        if cursor == len(intervals) or intervals[cursor][0] >= row["end_ms"]:
            row["timing_warning"] = row.get("timing_warning") or "no_speech_overlap"
        if row.get("timing_warning"):
            flagged += 1
    return flagged


def engine_info() -> dict:
    return {
        "model": "ja-integrated",
        "version": VERSION,
        "layout": "wrap16-ctc",
        "timing": "F4+connect",
        "diarization": "nvidia/Nemotron-3-Diarization",
        "speaker": "nemo+modern-plain",
    }


def runtime_paths(config: AppConfig) -> dict[str, str]:
    model = require_model(config.integrated_model_dir)
    base = Path(sys.prefix) / "alignment-runtimes"
    cohere = Path(os.getenv("SEGMENTWRIGHT_JA_COHERE_LIB") or base / "cohere/lib").expanduser()
    ginza = Path(os.getenv("SEGMENTWRIGHT_GINZA_PYTHON") or base / "ginza/bin/python").expanduser()
    if not ginza.is_file() or not os.access(ginza, os.X_OK):
        raise ValueError(
            f"Missing Japanese parser environment at {ginza}. See requirements-ja-ginza.txt."
        )
    if not (cohere / "transformers/models/nemotron3_diarization").is_dir():
        raise ValueError(
            f"Missing integrated audio libraries at {cohere}. See requirements-ja-audio.txt."
        )
    paths = verify_external(config.firered_vad_model_dir)
    return {
        "model_dir": str(model),
        "cohere_lib": str(cohere.absolute()),
        "ginza_python": str(ginza.absolute()),
        **{f"{k}_dir": str(v) for k, v in paths.items()},
    }


def run_worker(
    paths: dict[str, str], chunks: list[dict], log_path: Path, progress: Callable[[int], None]
) -> dict:
    if not chunks:
        return {}
    env = os.environ.copy()
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN"):
        env.pop(key, None)
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ja-", dir=log_path.parent) as folder:
        request, result = Path(folder) / "input.json", Path(folder) / "output.json"
        request.write_text(json.dumps({"paths": paths, "chunks": chunks}), encoding="utf-8")
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "segmentwright.resegmentation.ja_worker",
            request,
            result,
        ]
        with (
            log_path.open("w", encoding="utf-8") as log,
            subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
            ) as proc,
        ):
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    if line.strip().isdecimal():
                        progress(int(line))
            except BaseException:
                proc.terminate()
                raise
        if proc.returncode:
            tail = log_path.read_text(encoding="utf-8", errors="replace").strip()[-600:]
            raise RuntimeError(
                f"Japanese worker exited with {proc.returncode}. {tail} ({log_path})"
            )
        predictions = json.loads(result.read_text(encoding="utf-8"))
        if set(predictions) != {c["id"] for c in chunks}:
            raise ValueError("Japanese worker returned different chunk identifiers")
        return predictions


def display_rows(pred: dict, text: str) -> list[tuple[str, int, int]]:
    """Check the complete mapping before writing subtitles or reporting speakers."""
    rows = []
    pos = previous_end = 0
    cuts, breaks = [], []
    for cue, clock in zip(pred["cues"], pred["clock"], strict=True):
        i, j, p, a, b = clock
        lines = cue["lines"]
        if (
            [cue[k] for k in ("i", "j", "p", "start_ms", "end_ms")] != clock
            or i != pos
            or not (i < j <= len(text))
            or (p and not i < p < j)
            or lines != ([text[i:p], text[p:j]] if p else [text[i:j]])
            or any(not (1 <= len(x) <= 16) for x in lines)
            or a < previous_end
            or b > pred["limit"]
            or b - a < 500
            or (j - i) * 1000 > 14 * (b - a)
        ):
            raise ValueError(f"Invalid integrated cue at character {pos}")
        if p:
            breaks.append(p)
        cuts.append(j)
        rows.append(("\n".join(lines), a, b))
        pos, previous_end = j, b
    if pos != len(text) or cuts[:-1] != pred["cuts"] or breaks != pred["lines"]:
        raise ValueError("Integrated output does not cover the source transcript exactly")
    return rows
