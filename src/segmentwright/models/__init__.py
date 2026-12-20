"""Manage verified Japanese models. Only explicit installs can download files."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ..shared_weights import cache_path, publish
from .pins import FILES, MODEL, SOURCES, VERSION

GITHUB_REPO = "oukeidos/segmentwright-models"

__all__ = ["VERSION", "cli", "external_paths", "require_model", "verified_bytes", "verify_external"]


def _default_dir() -> Path:
    return Path.home() / ".cache/segmentwright/models" / MODEL / VERSION


def _model_dir(path: Path | None) -> Path:
    return (
        Path(path or os.environ.get("SEGMENTWRIGHT_JA_MODEL_DIR") or _default_dir())
        .expanduser()
        .absolute()
    )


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
        elif shared.exists():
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


def require_model(path: Path | None = None) -> Path:
    """Return a verified bundle path without downloading any files."""
    directory = _model_dir(path)
    try:
        _verify(directory, MODEL)
    except (OSError, ValueError) as e:
        raise ValueError(
            f"{MODEL} {VERSION} unavailable. {e}. Install with "
            f"'segmentwright models install {MODEL} --github' (private access required), "
            "use --source BUNDLE_DIR, "
            "or set SEGMENTWRIGHT_JA_MODEL_DIR to a verified bundle."
        ) from e
    return directory


def verified_bytes(model_dir: Path, name: str) -> bytes:
    """Check the exact bytes passed to joblib, even if a file changed since preflight."""
    size, expected = FILES[MODEL][name]
    path = model_dir / name
    with path.open("rb") as f:
        data = f.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Invalid model file: {path}")
    return data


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


def _share_cached_files(stage: Path, cache: Path) -> None:
    """Reuse only read-only files from sibling versions of the default cache."""
    versions = [
        p
        for p in cache.iterdir()
        if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", p.name) and not p.is_symlink() and p.is_dir()
    ]
    for name, (size, expected) in FILES[MODEL].items():
        new = stage / name
        if not stat.S_ISREG(new.lstat().st_mode):
            raise ValueError(f"Expected regular model file: {new}")
        new.chmod(0o400)
        for version in versions:
            old = version / name
            link = stage.parent / "candidate"
            try:
                info = old.lstat()
                if (
                    not stat.S_ISREG(info.st_mode)
                    or stat.S_IMODE(info.st_mode) != 0o400
                    or info.st_size != size
                    or info.st_uid != os.getuid()
                ):
                    continue
                os.link(old, link, follow_symlinks=False)
            except OSError:
                # Missing versions or unsupported hard links leave the verified copy intact.
                continue
            try:
                if stat.S_ISREG(link.lstat().st_mode):
                    with link.open("rb") as stream:
                        matches = hashlib.file_digest(stream, "sha256").hexdigest() == expected
                    if matches:
                        link.replace(new)
                        break
            finally:
                link.unlink(missing_ok=True)


def _publish_install(stage: Path, target: Path, group: str) -> None:
    _verify(stage, group)
    if group == MODEL and os.name == "posix" and target == _default_dir():
        _share_cached_files(stage, target.parent)
    stage.rename(target)


def _install(source: Path, target: Path, group: str) -> None:
    """Publish a complete verified copy, leaving any existing version untouched."""
    if target.exists() or target.is_symlink():
        _verify(target, group)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "bundle"
        for name, (size, _) in FILES[group].items():
            src = source / name
            if not src.is_file() or src.stat().st_size != size:
                raise ValueError(f"Missing or wrong size: {src}")
            dst = stage / name
            dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(src, dst)
        _publish_install(stage, target, group)


def _install_github(target: Path) -> None:
    """Download only the pinned release assets, then publish the verified directory."""
    if target.exists() or target.is_symlink():
        _verify(target, MODEL)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir(mode=0o700)
        tag = f"v{VERSION}"
        cmd = ["gh", "release", "download", tag, "--repo", GITHUB_REPO, "--dir", str(stage)]
        for filename in FILES[MODEL]:
            cmd.extend(["--pattern", filename])
        print(f"Downloading {GITHUB_REPO} {tag} with GitHub CLI...", flush=True)
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError as e:
            raise RuntimeError("Install GitHub CLI (gh) or use --source BUNDLE_DIR.") from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Could not download {GITHUB_REPO} {tag}. Check 'gh auth status' "
                "and private repository access, or use --source BUNDLE_DIR."
            ) from e
        if {p.name for p in stage.iterdir()} != set(FILES[MODEL]):
            raise ValueError("Downloaded files do not match the expected model bundle")
        _publish_install(stage, target, MODEL)


def _install_external(vad_dir: Path | None) -> None:
    """Only an explicit install --external can fetch pinned upstream snapshots."""
    from huggingface_hub import snapshot_download

    for name, target in external_paths(vad_dir).items():
        repo, revision = SOURCES[name]
        if not target.exists() or target == _snapshot(name):
            prefix = "VAD/" if name == "vad" else ""
            required = [prefix + filename for filename in FILES[name]]
            if not all((target / filename).is_file() for filename in FILES[name]):
                try:
                    src = snapshot_download(
                        repo_id=repo, revision=revision, allow_patterns=required
                    )
                except Exception as e:
                    raise RuntimeError(f"Could not download {repo}@{revision}: {e}") from e
                _install(Path(src) / prefix, target, name)
        if name != "vad" and target != cache_path(name, _hashes(name)):
            publish(name, _hashes(name), target.joinpath)
        else:
            _verify(target, name)


def _status(name: str, path: Path) -> None:
    entries = FILES[name]
    total = sum(size for size, _ in entries.values())
    bad = [
        n
        for n, (s, _) in entries.items()
        if not (path / n).is_file() or (path / n).stat().st_size != s
    ]
    print(
        f"{name}: {len(entries) - len(bad)}/{len(entries)} files, "
        f"{total / 2**20:.2f} MiB expected at {path}"
    )
    if bad:
        print("  Missing or wrong size: " + ", ".join(bad))


def cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="segmentwright models",
        description=__doc__,
        epilog="For local transcription models, run segmentwright models asr --help.",
    )
    parser.add_argument("action", choices=("list", "status", "install", "verify"))
    parser.add_argument("model", nargs="?", choices=(MODEL,), default=MODEL)
    parser.add_argument("--model-dir", type=Path, help="Bundle destination or installed directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="Local Japanese bundle directory to install")
    source.add_argument(
        "--github",
        action="store_true",
        help=f"Install from private {GITHUB_REPO} v{VERSION} via authenticated GitHub CLI",
    )
    parser.add_argument(
        "--external",
        action="store_true",
        help="Also verify or fetch missing third-party model weights",
    )
    parser.add_argument("--firered-vad-model-dir", type=Path)
    args = parser.parse_args(argv)
    if (args.source or args.github) and args.action != "install":
        parser.error("--source and --github require install")
    if args.external and args.action not in ("install", "verify"):
        parser.error("--external requires install or verify")
    if args.action == "install" and not (args.source or args.github or args.external):
        parser.error("install requires --github, --source BUNDLE_DIR or --external")

    path = _model_dir(args.model_dir)
    vad = args.firered_vad_model_dir
    print(f"{MODEL} {VERSION} (Japanese, local bundle)")
    try:
        if args.action in ("list", "status"):
            print("Size check only. Use 'models verify --external' for SHA-256.")
            _status(MODEL, path)
            for group, directory in external_paths(vad).items():
                _status(group, directory)
            return 0
        if args.github:
            _install_github(path)
        elif args.source:
            _install(args.source.expanduser(), path, MODEL)
        elif args.action == "verify":
            require_model(path)
        if args.github or args.source or args.action == "verify":
            print(f"Verified {MODEL} SHA-256 in {path}")
        if args.external:
            if args.action == "install":
                _install_external(vad)
            else:
                verify_external(vad)
            from ..scribe.kanaria import runtime as kanaria

            if args.action == "install" and not (kanaria.root() / "active.json").exists():
                kanaria.install()
            kanaria.load_installation()
            print("Verified Cohere, Nemotron diarization, MOSS, Kanaria and FireRedVAD SHA-256.")
    except (OSError, ValueError, RuntimeError, ImportError) as e:
        print(f"Model error: {e}", file=sys.stderr)
        return 1
    return 0
