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


def publish_ms(
    group: str,
    hashes: dict[str, str],
    repo: str,
    revision: str,
    *,
    sizes: dict[str, int] | None = None,
    snapshot: Path | None = None,
    direct: bool = False,
) -> Path:
    """Reuse local upstream files and stage missing ones beside the shared cache."""
    from .model_source import download_ms, fetch_ms

    fetch = download_ms if direct else fetch_ms
    target = cache_path(group, hashes)
    if target.exists() or target.is_symlink():
        verify(target, hashes)
        return target
    root = target.parent
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:

        def source(name: str) -> Path:
            if snapshot is not None:
                local = snapshot / name
                if local.exists() or local.is_symlink():
                    return local
            size = sizes[name] if sizes is not None else None
            return fetch(repo, revision, name, Path(tmp) / name, hashes[name], size=size)

        return publish(group, hashes, source)
