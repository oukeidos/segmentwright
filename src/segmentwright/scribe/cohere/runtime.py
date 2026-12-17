"""Versioned offline Cohere worker. Activate only after a successful CUDA probe."""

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
from ..weight_install import install_weights

PACKAGE = Path(__file__).parent
MODEL = json.loads((PACKAGE / "model.json").read_text())
MODEL_REPO = MODEL["repo"]
MODEL_REVISION = MODEL["revision"]
POLICY = "cohere-dp-r7-v2"
INSTALL = "segmentwright-scribe local install --preset cohere"


def profile(*, legacy_recovery=False):
    dependencies = ["worker.py", "contract.py", "recovery.py", "cohere.lock", "model.json"]
    hashes = [digest(PACKAGE / p) for p in dependencies]
    if legacy_recovery:
        # The worker loads recovery.py from the current package, outside its installed env.
        hashes[dependencies.index("recovery.py")] = (
            "b317eb43fe1fe7f9026fbefac1cc204f0d3b6c56d7638f414eec8e0ad97eceb8"
        )
    return hashlib.sha256("".join(hashes).encode()).hexdigest()


def root():
    return home() / "cohere"


def verify(directory):
    for folder, hashes in (("model", MODEL["sha256"]), ("vad", VAD_HASHES)):
        for name, expected in hashes.items():
            path = directory / folder / name
            if not path.is_file() or digest(path) != expected:
                raise RuntimeError(f"Cohere integrity check failed for {path}. Run: {INSTALL}")


def load_installation():
    active = root() / "active.json"
    if not active.is_file():
        raise RuntimeError(f"Cohere is not installed. Run: {INSTALL}")
    data = json.loads(active.read_text())
    directory = (root() / "installs" / data["id"]).resolve()
    if directory.parent != (root() / "installs").resolve() or data["profile"] not in (
        profile(),
        profile(legacy_recovery=True),
    ):
        raise RuntimeError(f"Invalid or outdated Cohere installation. Run: {INSTALL}")
    if not (directory / "env/bin/python").is_file():
        raise RuntimeError(f"Missing Cohere environment. Run: {INSTALL}")
    verify(directory)
    return directory


def invoke(directory, job, output, timeout):
    request = output / "cohere-request.json"
    result = output / "cohere-result.json"
    atomic_json(request, dict(job, model_path=str(directory / "model")))
    execute(
        [
            str(directory / "env/bin/python"),
            "-I",
            str(PACKAGE / "worker.py"),
            str(request),
            str(result),
        ],
        log=output / "cohere.log",
        timeout=timeout,
    )
    return json.loads(result.read_text())


def probe(directory):
    require_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="scribe-cohere-") as temp:
        return invoke(directory, {"probe": True}, Path(temp), 300)


def install():
    supported()
    from huggingface_hub import hf_hub_download

    from ...model_download import locked_file

    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv before installing Cohere")
    root().mkdir(parents=True, exist_ok=True)
    with locked_file(root() / "install.lock"):
        signature = profile()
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
                str(PACKAGE / "cohere.lock"),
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
        verify(directory)
        print("Checking CUDA inference...", file=sys.stderr)
        checks = probe(directory)
        if profile() != signature:
            raise RuntimeError("Cohere package changed during installation. Retry install.")
        atomic_json(root() / "active.json", dict(id=directory.name, profile=signature))
        return dict(status="ready", preset="cohere", checks=checks, home=str(root()))


def doctor():
    supported()
    directory = load_installation()
    return dict(
        status="ready",
        preset="cohere",
        revision=MODEL_REVISION,
        checks=probe(directory),
        free_disk_bytes=shutil.disk_usage(root()).free,
    )
