"""Install hash-pinned CPU weights and activate only a working isolated environment."""

import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from ...media import require_ffmpeg
from ...model_download import FIRERED_VAD_HASHES, locked_file
from ...models.pins import SOURCES
from ..local.runtime import atomic_json, digest, execute, home
from ..progress import TranscriptionProgress

PACKAGE = Path(__file__).parent
MODEL = json.loads((PACKAGE / "model.json").read_text())
INSTALL = "segmentwright models asr install kanaria"


def root():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Kanaria currently supports Linux x86_64")
    return home() / "kanaria"


def profile(*, previous=False, before_progress=False):
    pins = [digest(PACKAGE / name) for name in ("model.json", "worker.py", "kanaria.lock")]
    if before_progress:
        pins[1] = "18762b1e1e8680a07041594669c24a1a54729bf3a1933eb522f5314bfefed7d9"
    if previous:
        # Compatible installations before the optional CPU thread argument.
        pins[1] = "285931207897ae9792cb37c319dedb099ac83a1947db67e83296fedc72a902eb"
    return hashlib.sha256(
        json.dumps([pins, SOURCES["vad"], FIRERED_VAD_HASHES]).encode()
    ).hexdigest()


def verify(directory):
    for folder, hashes in (("model", MODEL["sha256"]), ("vad", FIRERED_VAD_HASHES)):
        for name, expected in hashes.items():
            path = directory / folder / name
            if not path.is_file() or digest(path) != expected:
                raise RuntimeError(f"Kanaria integrity check failed for {path}. Run: {INSTALL}")


def load_installation():
    active = root() / "active.json"
    if not active.is_file():
        raise RuntimeError(f"Kanaria is not installed. Run: {INSTALL}")
    data = json.loads(active.read_text())
    installs = root() / "installs"
    directory = (installs / data["id"]).resolve()
    if directory.parent != installs.resolve() or data["profile"] not in (
        profile(),
        profile(previous=True),
        profile(before_progress=True),
    ):
        raise RuntimeError(f"Invalid or outdated Kanaria installation. Run: {INSTALL}")
    if not (directory / "env/bin/python").is_file():
        raise RuntimeError(f"Missing Kanaria worker. Run: {INSTALL}")
    verify(directory)
    return directory


def invoke(directory, job, output, timeout):
    request = output / "kanaria-request.json"
    result = output / "kanaria-result.json"
    atomic_json(request, dict(job, model_path=str(directory / "model")))
    execute(
        [
            str(directory / "env/bin/python"),
            "-I",
            str(PACKAGE / "worker.py"),
            str(request),
            str(result),
        ],
        log=output / "kanaria.log",
        timeout=timeout,
        progress=TranscriptionProgress("Kanaria", job["bounds"])
        if "bounds" in job and not job.get("probe")
        else None,
    )
    return json.loads(result.read_text(encoding="utf-8"))


def probe(directory):
    require_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="scribe-kanaria-") as tmp:
        checks = invoke(directory, {"probe": True}, Path(tmp), 300)
    if checks.get("provider") != ["CPUExecutionProvider"]:
        raise RuntimeError("Kanaria CPU inference probe failed")
    return dict(status="ready", preset="kanaria", revision=MODEL["revision"], checks=checks)


def install():
    from huggingface_hub import hf_hub_download

    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv before installing Kanaria")
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    with locked_file(base / "install.lock"):
        signature = profile()
        directory = base / "installs" / uuid.uuid4().hex
        env = directory / "env"
        directory.mkdir(parents=True)
        print(f"Installing Kanaria CPU worker in {directory}", file=sys.stderr)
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
                str(PACKAGE / "kanaria.lock"),
            ],
            log=directory / "install.log",
            offline=False,
        )
        local = os.environ.get("SEGMENTWRIGHT_SCRIBE_KANARIA_MODEL_DIR")
        (directory / "model").mkdir()
        for name in MODEL["sha256"]:
            src = (
                Path(local) / name
                if local
                else hf_hub_download(
                    MODEL["repo"], name, subfolder=MODEL["subdir"], revision=MODEL["revision"]
                )
            )
            shutil.copyfile(src, directory / "model" / name)
        (directory / "vad").mkdir()
        repo, rev = SOURCES["vad"]
        for name in FIRERED_VAD_HASHES:
            src = hf_hub_download(repo, f"VAD/{name}", revision=rev)
            shutil.copyfile(src, directory / "vad" / name)
        verify(directory)
        checks = probe(directory)
        if profile() != signature:
            raise RuntimeError("Kanaria package changed during installation. Retry install.")
        atomic_json(base / "active.json", dict(id=directory.name, profile=signature))
        return checks


def doctor():
    return probe(load_installation())
