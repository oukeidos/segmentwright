"""Shared disk layout v1. Both independent products pin every file by SHA-256."""

import errno
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory


def cache_path(group: str, hashes: dict[str, str]) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache")
    root = Path(os.environ.get("SEGMENTWRIGHT_SHARED_MODEL_DIR") or base / "segmentwright/shared")
    manifest = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return root.expanduser().absolute() / group / hashlib.sha256(manifest).hexdigest()


def link_or_copy(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source.resolve(strict=True), dest)
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EMLINK, errno.EACCES}:
            raise
        shutil.copyfile(source, dest)


def verify(directory: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = directory / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Shared weight integrity check failed: {path}")


def publish(group: str, hashes: dict[str, str], source: Callable[[str], Path]) -> Path:
    """Stage a complete pinned set. A concurrent publisher must pass the same checks."""
    target = cache_path(group, hashes)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "weights"
            stage.mkdir(mode=0o700)
            for name in hashes:
                link_or_copy(source(name), stage / name)
            verify(stage, hashes)
            try:
                stage.rename(target)
                return target
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
    verify(target, hashes)
    return target
