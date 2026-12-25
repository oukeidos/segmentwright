"""Versioned offline Cohere workers. Probe on the requested device before activation."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from ...media import require_ffmpeg
from ...model_download import FIRERED_VAD_HASHES as VAD_HASHES
from ..local.runtime import MODELS, atomic_json, digest, execute, home, supported
from ..progress import TranscriptionProgress
from ..weight_install import install_weights

PACKAGE = Path(__file__).parent
MODEL = json.loads((PACKAGE / "model.json").read_text())
MODEL_REPO = MODEL["repo"]
MODEL_REVISION = MODEL["revision"]
POLICY = "cohere-dp-r7-v2"
INSTALL = "segmentwright-scribe local install --preset cohere"


def resolve_device(device: str) -> str:
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported Cohere device: {device}")
    return "cuda" if device == "auto" else device


def _lock(device: str) -> str:
    return "cohere-cpu.lock" if resolve_device(device) == "cpu" else "cohere.lock"


def profile(
    *,
    device="cuda",
    legacy_worker=False,
    legacy_recovery=False,
    before_progress=False,
    before_languages=False,
    before_unicode=False,
):
    dependencies = ["worker.py", "contract.py", "recovery.py", _lock(device), "model.json"]
    hashes = [digest(PACKAGE / p) for p in dependencies]
    if before_unicode:
        # The installed dependencies are unchanged. Recovery runs from this package.
        hashes[2] = "f4b8a515e2526bfa439b97c09d3ce6bb20976c54b4ec8f00c1b60ffcde08cf5e"
    if before_languages or before_progress or legacy_worker:
        # Only worker and recovery changed for new languages. The old JA/EN
        # settings and all environment dependencies remain identical.
        hashes[0] = "016a327f973bdf4af8f85b5f64cb3fd7f675cdcddfc1792875f5e0ca73687890"
        hashes[2] = "dad27530157f32cc35bbda2e0c0651ee6587227dda705605b6536449149c3f00"
    if before_progress:
        hashes[0] = "1bff0092482170d9392cc4ee93a15520e9723617b5aba5d47ad41447c0b57e7e"
    if legacy_worker or legacy_recovery:
        # Older CUDA environments use the current package's worker and recovery
        # code. Their dependency lock, contract and model must still match.
        hashes[dependencies.index("worker.py")] = (
            "d4a92ba64e8790f546659ba59410a68b1169d4e254998e466750f5a8ebc8db48"
        )
    if legacy_recovery:
        hashes[dependencies.index("recovery.py")] = (
            "b317eb43fe1fe7f9026fbefac1cc204f0d3b6c56d7638f414eec8e0ad97eceb8"
        )
    return hashlib.sha256("".join(hashes).encode()).hexdigest()


def root():
    return home() / "cohere"


def _active(device: str) -> Path:
    return root() / ("active-cpu.json" if device == "cpu" else "active.json")


def installation_device(device: str) -> str:
    """An existing CUDA build of PyTorch can also run CPU tensors."""
    if resolve_device(device) == "cpu" and (
        _active("cpu").exists() or not _active("cuda").exists()
    ):
        return "cpu"
    return "cuda"


def _install_hint(build: str) -> str:
    return INSTALL + (" --device cpu" if build == "cpu" else "")


def verify(directory, *, build="cuda"):
    for folder, hashes in (("model", MODEL["sha256"]), ("vad", VAD_HASHES)):
        for name, expected in hashes.items():
            path = directory / folder / name
            if not path.is_file() or digest(path) != expected:
                raise RuntimeError(
                    f"Cohere integrity check failed for {path}. Run: {_install_hint(build)}"
                )


def load_installation(device="cuda") -> Path:
    return select_installation(device)[0]


def select_installation(device: str) -> tuple[Path, str]:
    """Pin the active build for the caller's entire job, including its cache key."""
    build = installation_device(device)
    active = _active(build)
    hint = _install_hint(build)
    if not active.is_file():
        raise RuntimeError(f"Cohere is not installed. Run: {hint}")
    data = json.loads(active.read_text())
    directory = (root() / "installs" / data["id"]).resolve()
    allowed = {
        profile(device=build),
        profile(device=build, before_unicode=True),
        profile(device=build, before_languages=True),
        profile(device=build, before_progress=True),
    }
    if build == "cuda":
        allowed.update((profile(legacy_worker=True), profile(legacy_recovery=True)))
    if directory.parent != (root() / "installs").resolve() or data["profile"] not in allowed:
        raise RuntimeError(f"Invalid or outdated Cohere installation. Run: {hint}")
    if not (directory / "env/bin/python").is_file():
        raise RuntimeError(f"Missing Cohere environment. Run: {hint}")
    verify(directory, build=build)
    return directory, build


def invoke(directory, job, output, timeout):
    request = output / "cohere-request.json"
    result = output / "cohere-result.json"
    atomic_json(request, dict(job, model_path=str(directory / "model")))
    # Keep CUDA invisible even during library imports in a reused GPU environment.
    prefix = ["/usr/bin/env", "CUDA_VISIBLE_DEVICES="] if job.get("device") == "cpu" else []
    execute(
        [
            *prefix,
            str(directory / "env/bin/python"),
            "-I",
            str(PACKAGE / "worker.py"),
            str(request),
            str(result),
        ],
        log=output / "cohere.log",
        timeout=timeout,
        progress=TranscriptionProgress("Cohere", job["bounds"])
        if "bounds" in job and not job.get("probe")
        else None,
    )
    return json.loads(result.read_text())


def probe(directory, device="cuda"):
    device = resolve_device(device)
    require_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="scribe-cohere-") as temp:
        checks = invoke(directory, {"probe": True, "device": device}, Path(temp), 300)
    if checks.get("device") != device:
        raise RuntimeError(f"Cohere {device.upper()} inference probe failed")
    return checks


def install(device="cuda"):
    device = resolve_device(device)
    supported()
    from huggingface_hub import hf_hub_download

    from ...model_download import locked_file

    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv before installing Cohere")
    root().mkdir(parents=True, exist_ok=True)
    with locked_file(root() / "install.lock"):
        signature = profile(device=device)
        directory = root() / "installs" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        print(f"Installing Cohere worker in {directory}", file=sys.stderr)
        env = directory / "env"
        execute(
            [uv, "venv", "--python", "3.12", str(env)], log=directory / "venv.log", offline=False
        )
        execute(
            [
                uv,
                "pip",
                "sync",
                "--python",
                str(env / "bin/python"),
                "--require-hashes",
                *(["--torch-backend", "cpu"] if device == "cpu" else []),
                str(PACKAGE / _lock(device)),
            ],
            log=directory / "install.log",
            offline=False,
        )
        print("Preparing Cohere Transcribe 2.0 and FireRedVAD weights...", file=sys.stderr)
        local = os.environ.get("SEGMENTWRIGHT_SCRIBE_COHERE_MODEL_DIR")
        install_weights(
            directory / "model", "cohere", MODEL["sha256"], MODEL_REPO, MODEL_REVISION, local=local
        )
        (directory / "vad").mkdir()
        repo, rev = MODELS["vad"]
        for name in VAD_HASHES:
            source = hf_hub_download(repo, f"VAD/{name}", revision=rev)
            shutil.copyfile(source, directory / "vad" / name)
        verify(directory, build=device)
        print(f"Checking {device.upper()} inference...", file=sys.stderr)
        checks = probe(directory, device)
        if profile(device=device) != signature:
            raise RuntimeError("Cohere package changed during installation. Retry install.")
        atomic_json(_active(device), dict(id=directory.name, profile=signature))
        return dict(status="ready", preset="cohere", device=device, checks=checks, home=str(root()))


def doctor(device="cuda"):
    device = resolve_device(device)
    supported()
    directory, build = select_installation(device)
    return dict(
        status="ready",
        preset="cohere",
        device=device,
        build=build,
        revision=MODEL_REVISION,
        checks=probe(directory, device),
        free_disk_bytes=shutil.disk_usage(root()).free,
    )
