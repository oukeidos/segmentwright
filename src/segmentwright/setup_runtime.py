"""Provision isolated worker dependencies without changing the application environment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

_SPECS = Path(__file__).with_name("runtime_specs")
_OVERRIDES = {
    "audio": "SEGMENTWRIGHT_JA_COHERE_LIB",
    "moss": None,
    "udmono": "SEGMENTWRIGHT_UDMONO_PYTHON",
    "ginza": "SEGMENTWRIGHT_GINZA_PYTHON",
    "cohere": "SEGMENTWRIGHT_COHERE_PYTHON",
    "nemotron": "SEGMENTWRIGHT_NEMOTRON_PYTHON",
}
_OVERLAYS = ("audio", "moss")
_ALIGNERS = ("cohere", "nemotron")


def _entry(name: str, directory: Path) -> Path:
    return directory if name in _OVERLAYS else directory / "bin/python"


def _target(name: str, device: str) -> Path:
    base = Path(sys.prefix) / "alignment-runtimes"
    if name == "udmono":
        folder = "udmono-cuda" if device == "cuda" else "udmono"
        return Path.home() / ".cache/segmentwright" / folder
    if name in _ALIGNERS:
        # The parent can also contain a model, an audio overlay or a legacy venv.
        return base / name / "venv"
    if name == "audio":
        lib = base / "cohere/lib"
        overlay = base / "cohere/overlay"
        # Never replace the site-packages of a legacy standalone worker.
        return overlay if overlay.exists() or any(lib.glob("python*")) else lib
    if name == "moss":
        return base / "moss/lib"
    return base / "ginza"


def runtime_path(name: str, *, device: str = "cuda") -> Path:
    """Return the effective overlay or interpreter, including explicit overrides."""
    if name not in _OVERRIDES:
        raise ValueError(f"Unknown runtime {name!r}")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported runtime device {device!r}")
    variable = _OVERRIDES[name]
    if variable and (value := os.getenv(variable)):
        return Path(value).expanduser().absolute()
    path = _entry(name, _target(name, device))
    if name == "udmono" and device == "cpu" and not path.exists():
        # A pre-existing CUDA worker can also run CPU tensors, with CUDA hidden.
        cuda = _entry(name, _target(name, "cuda"))
        if cuda.is_file():
            return cuda
    if name in _ALIGNERS and not path.is_file():
        old = path.parents[2] / "bin/python"
        if old.is_file():
            return old
    if name == "audio" and not path.is_dir():
        return path.parent / "lib"
    return path


def _probe(name: str, device: str, path: Path, wheel_url: str | None = None) -> None:
    """Run under the worker's interpreter. Import no application code or model files."""
    from importlib.metadata import distribution

    if name in _OVERLAYS:
        sys.path.insert(0, str(path))
    for line in (_SPECS / f"{name}.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if " @ " in line:
            package, url = line.split(" @ ")
            info = distribution(package.split("[")[0]).read_text("direct_url.json")
            allowed = {url}
            if (
                name == "nemotron"
                and package == "nemotron-fa-ultra"
                and wheel_url
                and wheel_url.startswith("file:///")
                and wheel_url.endswith("/" + url.rsplit("/", 1)[-1])
            ):
                allowed.add(wheel_url)
            if not info or json.loads(info)["url"] not in allowed:
                raise RuntimeError(f"Expected {line}")
        else:
            package, version = line.split("==")
            if distribution(package).version.split("+")[0] != version:
                raise RuntimeError(f"Expected {line}")

    if name == "ginza":
        import ginza  # noqa: F401
        import ja_ginza  # noqa: F401

        return
    import torch

    if name not in _OVERLAYS and device == "cuda" and not torch.version.cuda:
        raise RuntimeError("CUDA requires a CUDA-enabled build of PyTorch")
    if name == "udmono":
        from peft import LoraConfig  # noqa: F401
        from transformers import XLMRobertaModel  # noqa: F401
        from udmono import Pipeline  # noqa: F401
    elif name == "moss":
        from transformers import AutoModelForCausalLM, AutoProcessor  # noqa: F401
    else:
        import fugashi
        import regex  # noqa: F401
        import soundfile  # noqa: F401

        fugashi.Tagger()
        if name == "nemotron":
            import nemotron_fa_ultra  # noqa: F401
        else:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # noqa: F401
            from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2  # noqa: F401

            if name == "audio":
                from transformers.models import nemotron3_diarization  # noqa: F401


def _problem(name: str, device: str, path: Path) -> str | None:
    if name in _OVERLAYS:
        if not (path / "transformers").is_dir():
            return "missing Transformers overlay"
        if name == "audio" and not (path / "unidic_lite/dicdir/sys.dic").is_file():
            return "missing UniDic dictionary"
        python = sys.executable
    else:
        if not path.is_file():
            return "missing interpreter"
        python = str(path)
    args = [python, "-IB", str(Path(__file__).resolve()), name, device, str(path)]
    if name == "nemotron":
        # The isolated probe cannot import Segmentwright. Authorize just the
        # exact local URL after rechecking the cached wheel in this process.
        from .alignment_models import verified_wheel_url

        if url := verified_wheel_url():
            args.append(url)
    try:
        result = subprocess.run(
            args,
            env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    if result.returncode:
        lines = result.stderr.strip().splitlines()
        return lines[-1] if lines else f"worker exited {result.returncode}"
    return None


def runtime_ready(name: str, *, device: str = "cuda") -> bool:
    """Check pins and imports offline without loading weights or requiring uv."""
    return _problem(name, device, runtime_path(name, device=device)) is None


@contextmanager
def _requirements(name: str, lock: Path) -> Iterator[Path]:
    """Keep all locked hashes when replacing the Nemotron wheel's transport."""
    from .model_source import model_source

    if name != "nemotron" or model_source() != "modelscope":
        yield lock
        return
    from .alignment_models import download_nemotron_wheel

    requirement = next(
        line
        for line in (_SPECS / "nemotron.txt").read_text().splitlines()
        if line.startswith("nemotron-fa-ultra @ ")
    )
    spec = lock.read_text()
    if spec.count(requirement) != 1:
        raise RuntimeError(f"Unexpected Nemotron wheel requirement in {lock}")
    wheel = download_nemotron_wheel()
    with TemporaryDirectory() as tmp:
        local = Path(tmp) / lock.name
        local.write_text(spec.replace(requirement, f"nemotron-fa-ultra @ {wheel.as_uri()}"))
        yield local


def _build(name: str, device: str, directory: Path) -> None:
    flags = []
    if name in _OVERLAYS:
        python = sys.executable
        flags.extend(["--target", str(directory)])
        if name == "moss":
            flags.append("--no-deps")
    else:
        subprocess.run(
            ["uv", "venv", "--relocatable", "--python", "3.12", str(directory)], check=True
        )
        python = str(_entry(name, directory))
        if name != "ginza":
            flags.extend(["--torch-backend", "cu130" if device == "cuda" else "cpu"])
    suffix = f"-{device}" if name in (*_ALIGNERS, "udmono") else ""
    with _requirements(name, _SPECS / f"{name}{suffix}.lock") as lock:
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                *flags,
                "--require-hashes",
                "-r",
                str(lock),
            ],
            check=True,
        )
    if problem := _problem(name, device, _entry(name, directory)):
        raise RuntimeError(f"New {name} worker failed verification: {problem}")


def _install(name: str, device: str, target: Path) -> Path:
    import fcntl

    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / f".{target.name}.install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = runtime_path(name, device=device)
        if not _problem(name, device, current):
            return current
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise RuntimeError(f"Refusing to replace non-directory or symlink at {target}")
        with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as tmp:
            staged = Path(tmp) / "new"
            _build(name, device, staged)
            # Preserve pre-existing user files and keep a recovery path across interruptions.
            previous = target.with_name(f"{target.name}.previous-{uuid4().hex}")
            if target.exists():
                target.rename(previous)
            try:
                staged.rename(target)
            except BaseException:
                if previous.exists():
                    previous.rename(target)
                raise
    return _entry(name, target)


def install_runtime(name: str, *, device: str = "cuda") -> Path:
    """Reuse a compatible worker or install a verified replacement beside it."""
    current = runtime_path(name, device=device)
    variable = _OVERRIDES[name]
    if variable and os.getenv(variable):
        if problem := _problem(name, device, current):
            raise RuntimeError(f"Check {variable}={current} ({problem}) or unset it for setup.")
        return current
    try:
        return _install(name, device, _target(name, device))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not install {name} runtime: {exc}") from exc


if __name__ == "__main__":
    _probe(sys.argv[1], sys.argv[2], Path(sys.argv[3]), *sys.argv[4:])
