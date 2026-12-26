"""Parent-side contract for the Japanese worker. Keep the two Transformers versions isolated."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import AppConfig
from ..models import VERSION, require_model, verify_external
from ..setup_runtime import runtime_path
from ..subtitle_spec import Layout, resolve_spec
from ..vad.base import VadSegment
from .import_repair import reading_rate, required_ms
from .ja_progress import IntegratedProgress

EDITOR = "K+3H+J2"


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
        "timing": "F4+connect+joint",
        "editor": EDITOR,
        "diarization": "nvidia/Nemotron-3-Diarization",
        "speaker": "nemo+modern-plain",
    }


def runtime_paths(config: AppConfig) -> dict[str, str]:
    model = require_model(config.integrated_model_dir)
    cohere = runtime_path("audio")
    ginza = runtime_path("ginza")
    if not ginza.is_file() or not os.access(ginza, os.X_OK):
        raise ValueError(
            f"Missing Japanese parser environment at {ginza}. See requirements-ja-ginza.txt."
        )
    if not (
        (cohere / "transformers/models/nemotron3_diarization").is_dir()
        and (cohere / "fugashi").is_dir()
        and (cohere / "unidic_lite/dicdir/sys.dic").is_file()
    ):
        raise ValueError(
            f"Missing integrated audio libraries at {cohere}. See requirements-ja-audio.txt."
        )
    from ..scribe.kanaria.runtime import load_installation

    moss = runtime_path("moss")
    if not (moss / "transformers").is_dir():
        raise ValueError("Missing Japanese audio review runtime. See requirements-ja-moss.txt.")
    paths = verify_external(config.firered_vad_model_dir)
    return {
        "model_dir": str(model),
        "kanaria": str(load_installation()),
        "moss_lib": str(moss),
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
        paths = paths.copy()
        audio = paths.pop("audio")
        if len({c["source"] for c in chunks}) != 1:
            raise ValueError("A Japanese generation must have one continuous source")
        if len({c["id"] for c in chunks}) != len(chunks):
            raise ValueError("Duplicate Japanese chunk identifier")
        request.write_text(
            json.dumps(dict(paths=paths, chunks=chunks, audio=audio)), encoding="utf-8"
        )
        root = Path(folder)
        package = "segmentwright.resegmentation."
        windows = root / "windows.jsonl"
        base = root / "base.json"
        stages = [
            ("alignment", ["-m", package + "ja_worker", request, base], env),
            (
                "moss",
                [Path(__file__).with_name("moss_worker.py"), audio, paths["moss_dir"], windows],
                dict(env, PYTHONPATH=paths["moss_lib"], HF_MODULES_CACHE=str(root / "modules")),
            ),
            ("editing", ["-m", package + "editor_worker", request, result], env),
        ]
        status = progress if isinstance(progress, IntegratedProgress) else None
        with log_path.open("w", encoding="utf-8") as log:
            for label, args, child_env in stages:
                if status:
                    status.start(label)
                print(label, file=log, flush=True)
                with subprocess.Popen(
                    [sys.executable, "-B", *args],
                    env=child_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    start_new_session=os.name == "posix",
                    text=True,
                    encoding="utf-8",
                ) as proc:
                    try:
                        for line in proc.stdout:
                            if label == "alignment" and line.strip().isdecimal():
                                progress(int(line))
                            elif status:
                                status.receive(label, line)
                        proc.wait()
                    except BaseException:
                        if os.name == "posix":
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        else:
                            proc.kill()
                        raise
                if proc.returncode:
                    tail = log_path.read_text(encoding="utf-8", errors="replace").strip()[-600:]
                    raise RuntimeError(
                        f"Japanese {label} worker exited {proc.returncode}. {tail} ({log_path})"
                    )
                if status and label != "editing":
                    status.finish(label)
        predictions = json.loads(result.read_text(encoding="utf-8"))
        if set(predictions) != {c["id"] for c in chunks}:
            raise ValueError("Japanese worker returned different chunk identifiers")
        if status:
            status.finish("editing")
        return predictions


def display_rows(
    pred: dict,
    text: str,
    *,
    mode: str = "ja-classic",
    language: str = "ja",
    spec: Layout | None = None,
) -> list[tuple[str, int, int]]:
    """Check the complete mapping before writing subtitles or reporting speakers."""
    layout = (spec or resolve_spec(language)) if mode == "speech-syntax" else None
    rate = reading_rate(mode, language, pred.get("reading_time_relaxation"), spec=layout)
    width = layout.standard if layout else 16
    rows = []
    pos = previous_end = 0
    cuts, breaks = [], []
    losses = [0] * len(pred["clock"])
    if layout and "reading_shortfalls_ms" in pred:
        from ..speech_syntax.reading import validate_adjustments

        losses = pred["reading_shortfalls_ms"]
        validate_adjustments(pred["clock"], losses, int(1000 / rate), layout)
    for cue, clock, loss in zip(pred["cues"], pred["clock"], losses, strict=True):
        i, j, p, a, b = clock
        lines = cue["lines"]
        expected = [text[i:p], text[p:j]] if p else [text[i:j]]
        if (
            [cue[k] for k in ("i", "j", "p", "start_ms", "end_ms")] != clock
            or ("display_marker" in cue and type(cue["display_marker"]) is not bool)
            or (cue.get("display_marker") and not p)
            or i != pos
            or not (i < j <= len(text))
            or (p and not i < p < j)
            or lines != expected
            or any(not (1 <= len(x) <= width) for x in lines)
            or a < previous_end
            or b > pred["limit"]
            or b - a < max(layout.min_ms if layout else 500, required_ms(j - i, rate, 0) - loss)
            or (layout and (b - a > layout.max_ms or len(lines) > layout.max_lines))
        ):
            raise ValueError(f"Invalid {mode} cue at character {pos}")
        if p:
            breaks.append(p)
        cuts.append(j)
        rows.append(("\n".join(lines), a, b))
        pos, previous_end = j, b
    if pos != len(text) or cuts[:-1] != pred["cuts"] or breaks != pred["lines"]:
        raise ValueError(f"{mode} output does not cover the source transcript exactly")
    return rows


def export_subtitles(
    output: Path, text: str, *, speaker_report: tuple[Path, dict] | None = None
) -> None:
    """Stage each file on its destination filesystem. Publish the SRT last."""
    with TemporaryDirectory(prefix=".segmentwright-", dir=output.parent) as folder:
        srt = Path(folder) / "srt"
        srt.write_text(text, encoding="utf-8")
        if speaker_report is None:
            srt.replace(output)
            return
        speaker, payload = speaker_report
        if speaker == output:
            raise ValueError("Expected distinct subtitle and diagnostic paths")
        with TemporaryDirectory(prefix=".segmentwright-", dir=speaker.parent) as report_dir:
            meta, saved = Path(report_dir) / "meta", Path(report_dir) / "previous"
            meta.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )
            previous = speaker.exists() or speaker.is_symlink()
            if previous:
                shutil.copy2(speaker, saved, follow_symlinks=False)
            meta.replace(speaker)
            try:
                srt.replace(output)
            except BaseException:
                if previous:
                    saved.replace(speaker)
                else:
                    speaker.unlink(missing_ok=True)
                raise
