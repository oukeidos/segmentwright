"""Manage speech-syntax models and shared audio dependencies."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import model_source as hub
from ..languages import CODES
from ..shared_weights import cache_path, publish, publish_ms
from .pins import FILES, SOURCES

__all__ = [
    "cli",
    "external_paths",
    "install_cohere",
    "install_external",
    "verify_external",
]


def _snapshot(name: str) -> Path:
    repo, revision = SOURCES[name]
    base = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    hub = Path(os.getenv("HF_HOME", str(base))) / "hub"
    hub = Path(os.getenv("HF_HUB_CACHE", str(hub))).expanduser()
    return hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def _hashes(group: str) -> dict[str, str]:
    return {name: sha for name, (_, sha) in FILES[group].items()}


def shared_cohere() -> Path | None:
    """A verified alternative to downloading the default standalone aligner."""
    path = cache_path("cohere", _hashes("cohere"))
    if path.is_dir():
        _verify(path, "cohere")
        return path
    return None


def external_paths(vad_dir: Path | None = None) -> dict[str, Path]:
    """Explicit overrides win. Nemotron here is diarization, never the aligner."""
    paths = {}
    for name, variable in (
        ("cohere", "SEGMENTWRIGHT_COHERE_MODEL"),
        ("nemotron", "SEGMENTWRIGHT_DIARIZATION_MODEL"),
        ("moss", "SEGMENTWRIGHT_MOSS_MODEL"),
    ):
        shared = cache_path(name, _hashes(name))
        legacy = Path(sys.prefix) / "alignment-runtimes/cohere/model"
        if override := os.environ.get(variable):
            paths[name] = Path(override).expanduser().absolute()
        elif shared.exists() or shared.is_symlink():
            paths[name] = shared
        elif name == "cohere" and legacy.is_dir():
            paths[name] = legacy
        else:
            paths[name] = _snapshot(name)
    paths["vad"] = (
        (vad_dir or Path.home() / ".cache/segmentwright/FireRedVAD/VAD").expanduser().absolute()
    )
    return paths


def _verify(directory: Path, group: str) -> None:
    for name, (size, expected) in FILES[group].items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or wrong size: {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")


def verify_external(vad_dir: Path | None = None) -> dict[str, Path]:
    paths = external_paths(vad_dir)
    for group, directory in paths.items():
        try:
            _verify(directory, group)
        except (OSError, ValueError) as e:
            raise ValueError(
                f"Invalid {group} dependency. {e}. Check 'segmentwright models status' "
                "and use 'segmentwright models install --external' for missing dependencies."
            ) from e
    return paths


def _install(source: Path, target: Path, group: str) -> None:
    """Publish a complete verified copy, leaving any existing version untouched."""
    if target.exists() or target.is_symlink():
        _verify(target, group)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "model"
        for name, (size, _) in FILES[group].items():
            src = source / name
            if not src.is_file() or src.stat().st_size != size:
                raise ValueError(f"Missing or wrong size: {src}")
            dst = stage / name
            dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(src, dst)
        _verify(stage, group)
        stage.rename(target)


def _fetch_snapshot(name: str) -> Path:
    repo, revision = SOURCES[name]
    prefix = "VAD/" if name == "vad" else ""
    snapshot = _snapshot(name) / prefix
    missing = [
        prefix + filename
        for filename in FILES[name]
        if not (snapshot / filename).exists() and not (snapshot / filename).is_symlink()
    ]
    if missing:
        from huggingface_hub import snapshot_download

        try:
            src = snapshot_download(repo_id=repo, revision=revision, allow_patterns=missing)
        except Exception as e:
            raise RuntimeError(f"Could not download {repo}@{revision}: {e}") from e
        snapshot = Path(src) / prefix
    return snapshot


def cached_ms_vad(hashes: dict[str, str]) -> Path:
    """Reuse the same pair of pinned files for the editor, standalone VAD and ASR."""
    cache = publish_ms(
        "vad",
        {f"VAD/{name}": sha for name, sha in hashes.items()},
        *SOURCES["vad"],
        sizes={f"VAD/{name}": FILES["vad"][name][0] for name in hashes},
        snapshot=_snapshot("vad"),
    )
    return cache / "VAD"


def local_audio_source(group: str) -> Path:
    """Look for reusable files even if the ASR worker is installed before the editor."""
    local = external_paths()[group]
    return local if local.exists() else _snapshot(group)


def _install_vad(target: Path) -> None:
    if target.exists() or target.is_symlink():
        _verify(target, "vad")
    elif hub.model_source() == "modelscope":
        _install(cached_ms_vad(_hashes("vad")), target, "vad")
    else:
        _install(_fetch_snapshot("vad"), target, "vad")


def _install_audio(name: str, target: Path) -> Path:
    """Honor explicit local directories and publish a complete, verified shared copy."""
    print(f"  Preparing {SOURCES[name][0]} ...", file=sys.stderr, flush=True)
    if name == "vad":
        _install_vad(target)
        return target
    hashes = _hashes(name)
    shared = cache_path(name, hashes)
    if target == shared:
        _verify(target, name)
        return target
    snapshot = _snapshot(name)
    if target == snapshot or not (target.exists() or target.is_symlink()):
        if hub.model_source() == "modelscope":
            sizes = {file: size for file, (size, _) in FILES[name].items()}
            cached = publish_ms(name, hashes, *SOURCES[name], snapshot=snapshot, sizes=sizes)
            if target != snapshot:
                _install(cached, target, name)
            return cached
        if target == snapshot:
            target = _fetch_snapshot(name)
        else:
            _install(shared if shared.exists() else _fetch_snapshot(name), target, name)
    # publish verifies the shared files. An explicit path may override a
    # different, already published copy and must also be valid on its own.
    if shared.exists():
        _verify(target, name)
    return publish(name, hashes, target.joinpath)


def install_cohere() -> Path:
    """Prepare only the pinned standalone Cohere alignment checkpoint."""
    return _install_audio("cohere", external_paths()["cohere"])


def install_external(vad_dir: Path | None = None) -> None:
    """Install and verify shared speech audio only. Keep existing user paths intact."""
    for name, target in external_paths(vad_dir).items():
        _install_audio(name, target)


def _speech_command(args: argparse.Namespace) -> None:
    from ..speech_syntax import text_models
    from . import catalog

    languages = tuple(dict.fromkeys(args.language or CODES))
    vad = args.firered_vad_model_dir
    if args.action in ("list", "status"):
        catalog.show(languages, vad)
        return
    if not (args.language or args.all):
        languages = catalog.installed_languages()
        if not languages:
            raise ValueError("No language packs found. Run 'segmentwright setup'.")
    verify_external(vad)
    text_models.install(text_models.model_root(), languages=languages, verify_only=True)
    print(f"Verified speech-syntax audio and text SHA-256 for {', '.join(languages)}.")


def cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="segmentwright models",
        description=__doc__,
        epilog=(
            "Use 'segmentwright setup' to install speech-syntax models. "
            "For local transcription models, run 'segmentwright models asr --help'."
        ),
    )
    parser.add_argument("action", choices=("list", "status", "install", "verify"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--language", action="append", choices=CODES, help="List or verify a pack (repeatable)"
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="Select all packs (list defaults to all, verify defaults to installed packs)",
    )
    parser.add_argument(
        "--external",
        action="store_true",
        help="Install or verify shared audio only.",
    )
    parser.add_argument("--firered-vad-model-dir", type=Path)
    hub.add_model_source(parser)
    args = parser.parse_args(argv)
    if args.external and args.action not in ("install", "verify"):
        parser.error("--external requires install or verify")
    if args.model_source and not (args.external and args.action == "install"):
        parser.error("--model-source requires install --external")
    if args.action == "install" and not args.external:
        parser.error(
            "models install requires --external. Use 'segmentwright setup' for speech-syntax."
        )
    if args.external and (args.language or args.all):
        parser.error("--language and --all apply only to speech-syntax list, status or verify")
    if args.action == "install":
        try:
            with hub.using_model_source(args.model_source):
                return _run(args)
        except ValueError as e:
            parser.error(str(e))
    return _run(args)


def _run(args: argparse.Namespace) -> int:
    try:
        if args.external:
            if args.action == "install":
                install_external(args.firered_vad_model_dir)
            else:
                verify_external(args.firered_vad_model_dir)
            print("Verified Cohere, Nemotron diarization, MOSS and FireRedVAD SHA-256.")
        else:
            _speech_command(args)
    except (OSError, ValueError, RuntimeError, ImportError) as e:
        print(f"Model error: {e}", file=sys.stderr)
        return 1
    return 0
