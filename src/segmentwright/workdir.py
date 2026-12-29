from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

TEMP_WORKDIR_PREFIX = "segmentwright-"
TEMP_WORKDIR_MARKER = ".segmentwright-workdir.json"
DEFAULT_STALE_WORKDIR_AGE_SEC = 24 * 60 * 60


@contextmanager
def exclusive_artifacts(path: Path | None, *, overwrite: bool) -> Iterator[None]:
    """Two processes must not mix intermediate audio and reports in a shared job."""
    if path is None:
        yield
        return
    path.mkdir(parents=True, exist_ok=True)
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another job is using this artifacts directory: {path}") from exc
        # The other process may have finished between validation and locking.
        if not overwrite and any(path.iterdir()):
            raise ValueError(f"Artifacts directory is not empty. Choose a new directory: {path}")
        yield
    finally:
        os.close(directory)


@contextmanager
def temporary_artifacts_dir(*, input_path: Path | None = None) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix=TEMP_WORKDIR_PREFIX) as temp_name:
        workdir = Path(temp_name)
        write_temp_workdir_marker(workdir, input_path=input_path)
        yield workdir


def cleanup_stale_temp_workdirs(
    *,
    temp_root: Path | None = None,
    max_age_sec: float = DEFAULT_STALE_WORKDIR_AGE_SEC,
    now: float | None = None,
    protected_paths: tuple[Path, ...] = (),
) -> list[Path]:
    root = temp_root or Path(tempfile.gettempdir())
    current_time = time.time() if now is None else now
    removed: list[Path] = []
    if not root.exists():
        return removed
    protected = tuple(path.resolve() for path in protected_paths)
    for candidate in root.glob(f"{TEMP_WORKDIR_PREFIX}*"):
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        marker = candidate / TEMP_WORKDIR_MARKER
        if marker.is_symlink() or not marker.is_file():
            continue
        try:
            resolved = candidate.resolve()
            if any(p.is_relative_to(resolved) or resolved.is_relative_to(p) for p in protected):
                continue
            marker_mtime = marker.stat().st_mtime
        except OSError:
            continue
        if current_time - marker_mtime < max_age_sec:
            continue
        try:
            shutil.rmtree(candidate)
        except OSError:
            continue
        removed.append(candidate)
    return removed


def write_temp_workdir_marker(workdir: Path, *, input_path: Path | None = None) -> None:
    marker = workdir / TEMP_WORKDIR_MARKER
    payload = {
        "schema": "segmentwright.temp_workdir.v1",
        "created_at_unix": time.time(),
        "pid": os.getpid(),
        "input_path_sha256": hash_path_string(input_path) if input_path is not None else None,
    }
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def hash_path_string(path: Path) -> str:
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()
