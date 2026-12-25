"""Install and inspect isolated, versioned local workers without importing ML packages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import uuid
from pathlib import Path

from ...worker_progress import Receiver, forward

POLICY = "granite-vad20-gap-empty-v1"
MODELS = {
    "granite": (
        "ibm-granite/granite-speech-5.0-470m-turboctc",
        "1dd23f46f6d4e6eae2531982ba2e33220086dd97",
    ),
    "vad": ("FireRedTeam/FireRedVAD", "7990aaccc6b7aec1e527743bd30201f2c4a03b8c"),
}
PACKAGE = Path(__file__).parent
INSTALL_HINT = "segmentwright-scribe local install --preset granite"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


_EARLIER_WORKER = "4f3948ee8c58702ec2c6545292328e4200105a67cd47a8089c8572e015102989"


_PRE_LANGUAGE_WORKER = "90e1434a8b7e80cc8a1667bd4d04d8eb221770fcb33c83c76d9ac7b792c8484e"
_PRE_LANGUAGE_UNITS = "2e3d7c5c8abef84cf56dd5a6d1d0499c6924f6c276f91cf01500ff88a5a526f6"


def profile(
    *,
    scribe_071: bool = False,
    before_progress: bool = False,
    before_languages: bool = False,
    before_raw_cache: bool = False,
) -> str:
    files = sorted(p for p in PACKAGE.iterdir() if p.suffix in {".py", ".lock"})
    hashes = {p.name: digest(p) for p in files}
    if before_raw_cache:
        # Only the host pipeline and runtime changed, not the isolated workers.
        hashes["runtime.py"] = "5780d60053aa41acf88bcc011afc9ec22841e121e533b15b4944b3afc1e67b14"
        hashes["pipeline.py"] = "0e2f9607b9f15620ba919a910c0a4fae5c6e4e2728cafb567a7555ad23a22d32"
    if before_languages or before_progress or scribe_071:
        hashes["worker_granite.py"] = _PRE_LANGUAGE_WORKER
        hashes["worker_units.py"] = _PRE_LANGUAGE_UNITS
        hashes["runtime.py"] = "26ce7a0b9e1262bdcf4a8a5b1bc42471caf848dd45d89df3429ffff3457bf136"
        hashes["pipeline.py"] = "5afa52e660ba0ab236d906904003321a5811c9c8b46bb37d2631afeb3e91b487"
    if before_progress or scribe_071:
        hashes["worker_granite.py"] = _EARLIER_WORKER
        hashes["runtime.py"] = "b2ac6c954d06085f535f4c1fe3215396d9c3a2b9510c67a8c577437cb2197ac8"
        hashes["pipeline.py"] = "5167e55f41335fa35a6fa65123ce83d4ebbc79ebbcf216eaa78eb69153eef1d5"
    if scribe_071:
        hashes["runtime.py"] = "2f35127d377ebd8c9174d4305687307cd513a54c61928162beec4df487835101"
        hashes["pipeline.py"] = "0019920784ef135a8fa9c1e969c31aaa6e51d1e5158ca6f755d1a21c7dae2b80"
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:20]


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


def load_installation(root: Path | None = None) -> dict:
    root = root or home()
    active = root / "active.json"
    if not active.is_file():
        raise RuntimeError(f"Granite is not installed. Run: {INSTALL_HINT}")
    data = json.loads(active.read_text())
    # Scribe 0.7.1 also hashed the orchestration modules, which moved in 0.4.
    current = profile()
    current_workers = (current, profile(before_raw_cache=True))
    if data.get("profile") not in (
        *current_workers,
        profile(before_languages=True),
        profile(before_progress=True),
        profile(scribe_071=True),
    ):
        raise RuntimeError(f"Granite is outdated. Run: {INSTALL_HINT}")
    directory = Path(data["directory"])
    if not directory.resolve().is_relative_to(root / "installs"):
        raise RuntimeError("Invalid local installation path.")
    manifest = directory / "manifest.json"
    if digest(manifest) != data["manifest_sha256"]:
        raise RuntimeError(f"Granite manifest is damaged. Run: {INSTALL_HINT}")
    result = json.loads(manifest.read_text())
    if result["profile"] != data["profile"]:
        raise RuntimeError("Granite manifest identity mismatch")
    for name in ("worker_granite.py", "worker_probe.py", "worker_units.py", "worker_beam.py"):
        expected = digest(PACKAGE / name)
        if data["profile"] not in current_workers:
            # Keep verifying the original filenames and contents in the isolated
            # install. Jobs execute the current package's worker under that Python.
            if name == "worker_granite.py":
                expected = (
                    _PRE_LANGUAGE_WORKER
                    if data["profile"] == profile(before_languages=True)
                    else _EARLIER_WORKER
                )
            if name == "worker_units.py":
                expected = _PRE_LANGUAGE_UNITS
        if digest(directory / name) != expected:
            raise RuntimeError(f"Granite worker integrity check failed: {name}")
    if not (directory / "granite" / "bin/python").is_file():
        raise RuntimeError(f"Missing granite worker. Run: {INSTALL_HINT}")
    result["directory"] = str(directory)
    return result


def probe(installation: dict, output: Path) -> dict:
    directory = Path(installation["directory"])
    checks = {}
    dest = output / "granite-probe.json"
    execute(
        [
            str(directory / "granite" / "bin/python"),
            "-I",
            str(directory / "worker_probe.py"),
            "granite",
            str(dest),
        ],
        log=output / "granite-probe.log",
        timeout=180,
    )
    checks["granite"] = json.loads(dest.read_text())
    return checks


def install() -> dict:
    supported()
    from ...model_download import locked_file

    root = home()
    root.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError(
            "uv is required to install local workers. Install uv, then retry local install."
        )
    with locked_file(root / "install.lock"):
        expected_profile = profile()
        directory = root / "installs" / f"{profile()}-{uuid.uuid4().hex}"
        directory.mkdir(parents=True)
        try:
            print(
                "Installing isolated local workers. Model downloads may require several GB.",
                file=sys.stderr,
            )
            for src in PACKAGE.glob("*.py"):
                shutil.copy2(src, directory / src.name)
            print("Preparing granite environment...", file=sys.stderr)
            execute(
                [uv, "venv", "--python", "3.12", str(directory / "granite")],
                log=directory / "granite-venv.log",
                offline=False,
            )
            execute(
                [
                    uv,
                    "pip",
                    "sync",
                    "--python",
                    str(directory / "granite" / "bin/python"),
                    "--require-hashes",
                    str(PACKAGE / "granite.lock"),
                ],
                log=directory / "granite-install.log",
                offline=False,
            )
            from huggingface_hub import snapshot_download

            models = {}
            for key, (repo, revision) in MODELS.items():
                print(f"Preparing model: {repo}@{revision}", file=sys.stderr)
                target = root / "models" / key / revision
                snapshot_download(
                    repo,
                    revision=revision,
                    local_dir=target,
                    allow_patterns=(
                        ["VAD/model.pth.tar", "VAD/cmvn.ark"]
                        if key == "vad"
                        else [
                            "*.json",
                            "*.safetensors",
                            "*.txt",
                            "*.model",
                            "*.tiktoken",
                            "README.md",
                            "LICENSE*",
                        ]
                    ),
                )
                files = {
                    str(p.relative_to(target)): digest(p)
                    for p in target.rglob("*")
                    if p.is_file() and ".cache" not in p.parts
                }
                if (key == "vad" and not {"VAD/model.pth.tar", "VAD/cmvn.ark"} <= files.keys()) or (
                    key != "vad"
                    and (
                        not any(p.endswith(".safetensors") for p in files)
                        or "config.json" not in files
                    )
                ):
                    raise RuntimeError(f"Incomplete model download: {repo}")
                models[key] = {
                    "repo": repo,
                    "revision": revision,
                    "path": str(target),
                    "files": files,
                }
            installation = {
                "profile": profile(),
                "policy": POLICY,
                "models": models,
                "directory": str(directory),
                "workers": {p.name: digest(p) for p in directory.glob("*.py")},
            }
            installation["probe"] = probe(installation, directory)
            if profile() != expected_profile:
                raise RuntimeError("Package changed during installation; rerun local install.")
            atomic_json(directory / "manifest.json", installation)
            atomic_json(
                root / "active.json",
                {
                    "profile": profile(),
                    "directory": str(directory),
                    "manifest_sha256": digest(directory / "manifest.json"),
                },
            )
            return {
                "status": "ready",
                "preset": "granite",
                "profile": profile(),
                "home": str(root),
            }
        except BaseException:
            # Preserve failed logs for diagnosis; never replace the active installation.
            print(
                f"Installation failed; previous runtime is unchanged. Logs: {directory}",
                file=sys.stderr,
            )
            raise


def doctor() -> dict:
    supported()
    installation = load_installation()
    for name, expected in installation["workers"].items():
        if digest(Path(installation["directory"]) / name) != expected:
            raise RuntimeError(f"Worker integrity check failed: {name}")
    for spec in installation["models"].values():
        for name, expected in spec["files"].items():
            if digest(Path(spec["path"]) / name) != expected:
                raise RuntimeError(f"Model integrity check failed: {spec['repo']}/{name}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be available on PATH.")
    import tempfile

    with tempfile.TemporaryDirectory(prefix="scribe-local-doctor-") as directory:
        checks = probe(installation, Path(directory))
    return {
        "status": "ready",
        "preset": "granite",
        "profile": profile(),
        "checks": checks,
        "free_disk_bytes": shutil.disk_usage(home()).free,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="segmentwright-scribe local",
        description="Manage optional local transcription workers.",
    )
    parser.add_argument("command", choices=("install", "doctor"))
    args = parser.parse_args(argv)
    try:
        result = install() if args.command == "install" else doctor()
        from ..presets import asr_language_hint, asr_languages

        result.update(
            languages=asr_languages("granite"), language_hint=asr_language_hint("granite")
        )
        print(json.dumps(result, indent=2))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"segmentwright-scribe local: {exc or 'Cancelled.'}", file=sys.stderr)
        return 1
