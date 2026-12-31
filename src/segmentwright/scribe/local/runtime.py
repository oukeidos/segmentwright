"""Shared helpers for isolated local transcription workers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import signal
import subprocess
import uuid
from pathlib import Path

from ...worker_progress import Receiver, forward


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def home() -> Path:
    default = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return (
        Path(
            os.environ.get(
                "SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", default / "segmentwright-scribe/local"
            )
        )
        .expanduser()
        .resolve()
    )


def atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def supported() -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Local presets currently support Linux x86_64 only.")


def clean_environment(*, offline: bool = True) -> dict[str, str]:
    allowed = {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "HF_HOME",
        "HF_HUB_CACHE",
    }
    env = {k: v for k, v in os.environ.items() if k in allowed}
    env.update(PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def execute(
    command: list[str],
    *,
    log: Path,
    timeout: float = 3600,
    offline: bool = True,
    progress: Receiver | None = None,
) -> None:
    """Bound a process group and reap it on cancellation, timeout, or failure."""
    env = clean_environment(offline=offline)
    with log.open("w", encoding="utf-8") as stream, forward(env, progress) as pass_fds:
        process = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            pass_fds=pass_fds,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if code:
        tail = log.read_text(errors="replace")[-2500:]
        raise RuntimeError(f"Local worker failed (exit {code}). Log: {log}\n{tail}")
