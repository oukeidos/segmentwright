"""Independent, pinned Haas installation; the existing local runtime is untouched."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from ...model_download import FIRERED_VAD_HASHES
from ..local.runtime import MODELS, atomic_json, digest, execute, home, supported
from ..weight_install import install_file, install_vad, install_weights

PACKAGE = Path(__file__).parent
MODEL_REPO = "third-intelligence/Haas-ja-v1.0"
MODEL_REVISION = "660728d39019e5e065046154beca44ac9a66a540"
MODEL_FILE = "Haas-ja-v1.0.nemo"
MODEL_SHA256 = "c6ed38698300a371a86eadab4b56d5458f47623f7fc4a5f1e938b5adbe8458aa"
VAD_REVISION = MODELS["vad"][1]
POLICY = "haas-ja-nemotron-b2-v1"
DIAR_REPO = "nvidia/Nemotron-3-Diarization"
DIAR_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
DIAR_FILES = {
    "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
    "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
    "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
}
INSTALL_HINT = "segmentwright models asr install haas-ja"


def bundle_files() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


_EARLIER_WORKER = "eab27821858c152a362bdba78602500731e246992b8e02f77b9f469fc40aee7f"


def profile(
    *,
    legacy_install: bool | None = None,
    before_progress: bool = False,
    before_label_removal: bool = False,
    before_cli_removal: bool = False,
    before_model_source: bool = False,
) -> str:
    import hashlib

    hashes = {str(p.relative_to(PACKAGE)): digest(p) for p in bundle_files()}
    if before_label_removal or before_model_source or before_cli_removal:
        # Segmentwright 0.7.0 included a release label in the host output metadata.
        hashes["pipeline.py"] = "04f1a8f27a5f4c2a96c5bbfb113e1b9b6113ec551d350d2fe8bb324d09b3fcf0"
        hashes["runtime.py"] = "33fa17bca6c4b984ce3c9d1bad7a36bb2294dffa119ab78e9d36ac06efe642d2"
    if before_model_source:
        # The installer changed while the pinned weights and worker stayed the same.
        hashes["runtime.py"] = "d9aac5eaa2defaed6c3807a205365571821663c9209a7782660796eeaccc8a49"
    if before_cli_removal:
        # The installation hint changed, but the worker and its dependencies did not.
        hashes["runtime.py"] = "dbddeda4f8704812415aa8e60d3f8431f366899db849638c6237bee24076059e"
    if before_progress:
        hashes["worker.py"] = _EARLIER_WORKER
        hashes["pipeline.py"] = "78e5e4764b177b830b882dca2ce5023bb2b27bdb19b6c4cab9fb1e94d40ca8ae"
        hashes["runtime.py"] = "ed9f8362257f56c63042a98ff454b537a668d6f76ec7ab3c5ee034c19c3e0786"
    if legacy_install is None:
        for name in ("chunking.py", "vad/firered.py"):
            hashes[name] = digest(PACKAGE.parents[1] / name)
    else:
        # Recreate the released orchestrator digests, still hashing live worker/vendor files.
        hashes["runtime.py"] = (
            "807fd9255fffae336b4c013c236271065d851f2f535d0c6cb656a58b602b1e44"
            if legacy_install
            else "f51531b603b988e73086d71b466066a0c633ca7cfd8da28a1d6a193471e89dbc"
        )
        hashes["pipeline.py"] = "c8629c6d4b330cb4d8a7da442429de72cd277ec6332e568498db4269b2ab7857"
        hashes["vad.py"] = "15e182a1d69ec46eb3d47b1450a991b572d57afb5e6dd2af922400bc8c179301"
        hashes["chunking.py"] = "79d5e8d32a49e3a67db82a58611bf9bb145555174b4e84f006b3590b6d80a255"
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:20]


def root() -> Path:
    return home() / "haas-ja"


def load_installation() -> dict:
    active = root() / "active.json"
    if not active.is_file():
        raise RuntimeError(f"Haas runtime is not installed. Run: {INSTALL_HINT}")
    data = json.loads(active.read_text())
    # The released Scribe profiles also covered the former chunking/VAD module paths.
    current_workers = (
        profile(),
        profile(before_label_removal=True),
        profile(before_model_source=True),
        profile(before_cli_removal=True),
    )
    if data.get("profile") not in current_workers and data.get("profile") not in {
        profile(legacy_install=release, before_progress=True) for release in (None, False, True)
    }:
        raise RuntimeError(f"Haas runtime is outdated. Run: {INSTALL_HINT}")
    directory = Path(data["directory"])
    if not directory.resolve().is_relative_to((root() / "installs").resolve()):
        raise RuntimeError("Invalid Haas installation path")
    manifest = directory / "manifest.json"
    if digest(manifest) != data["manifest_sha256"]:
        raise RuntimeError(f"Damaged Haas manifest. Run: {INSTALL_HINT}")
    result = json.loads(manifest.read_text())
    if result["profile"] != data["profile"] or result["directory"] != str(directory):
        raise RuntimeError("Haas manifest identity mismatch")
    if not (directory / "runtime/.venv/bin/python").is_file():
        raise RuntimeError(f"Missing Haas worker environment. Run: {INSTALL_HINT}")
    worker = (
        digest(PACKAGE / "worker.py") if data["profile"] in current_workers else _EARLIER_WORKER
    )
    if result["files"].get("worker.py") != worker:
        raise RuntimeError("Haas worker identity mismatch")
    for name, expected in result["files"].items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or digest(path) != expected:
            raise RuntimeError(f"Haas integrity check failed: {name}")
    return result


def probe(installation: dict, output: Path) -> dict:
    directory = Path(installation["directory"])
    result = output / "haas-probe.json"
    execute(
        [
            str(directory / "runtime/.venv/bin/python"),
            "-I",
            str(directory / "worker.py"),
            "--probe",
            installation["model_path"],
            str(result),
        ],
        log=output / "haas-probe.log",
        timeout=300,
    )
    return json.loads(result.read_text())


def install() -> dict:
    supported()

    from ...model_download import locked_file

    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError(f"uv is required. Install uv, then run {INSTALL_HINT}")
    root().mkdir(parents=True, exist_ok=True)
    with locked_file(root() / "install.lock"):
        expected = profile()
        directory = root() / "installs" / f"{expected}-{uuid.uuid4().hex}"
        directory.mkdir(parents=True)
        try:
            print("Installing isolated Haas runtime (Python 3.13, CUDA/NeMo).", file=sys.stderr)
            shutil.copytree(PACKAGE / "vendor", directory / "runtime")
            shutil.copy2(PACKAGE / "worker.py", directory / "worker.py")
            shutil.copy2(PACKAGE / "contract.py", directory / "contract.py")
            execute(
                [
                    uv,
                    "sync",
                    "--project",
                    str(directory / "runtime"),
                    "--python",
                    "3.13",
                    "--frozen",
                    "--no-dev",
                ],
                log=directory / "install.log",
                offline=False,
            )
            model_dir = directory / "models"
            model_dir.mkdir()
            install_file(
                MODEL_REPO, MODEL_REVISION, MODEL_FILE, model_dir / MODEL_FILE, MODEL_SHA256
            )
            diar_dir = model_dir / "diarization"
            install_weights(diar_dir, "nemotron", DIAR_FILES, DIAR_REPO, DIAR_REVISION)
            vad_dir = model_dir / "VAD"
            install_vad(vad_dir, FIRERED_VAD_HASHES)
            paths = [directory / "worker.py", directory / "contract.py"]
            paths += [
                directory / "runtime" / p.relative_to(PACKAGE / "vendor")
                for p in bundle_files()
                if p.is_relative_to(PACKAGE / "vendor")
            ]
            paths += [p for p in model_dir.rglob("*") if p.is_file()]
            installation = {
                "profile": expected,
                "directory": str(directory),
                "policy": POLICY,
                "model_repo": MODEL_REPO,
                "model_revision": MODEL_REVISION,
                "model_path": str(model_dir / MODEL_FILE),
                "diar_path": str(diar_dir),
                "vad_path": str(vad_dir),
                "vad_revision": VAD_REVISION,
                "files": {str(p.relative_to(directory)): digest(p) for p in paths},
            }
            installation["probe"] = probe(installation, directory)
            if profile() != expected:
                raise RuntimeError("Package changed during installation; reinstall Haas")
            atomic_json(directory / "manifest.json", installation)
            atomic_json(
                root() / "active.json",
                {
                    "profile": expected,
                    "directory": str(directory),
                    "manifest_sha256": digest(directory / "manifest.json"),
                },
            )
            return {
                "status": "ready",
                "preset": "haas-ja",
                "home": str(root()),
                "profile": expected,
                "probe": installation["probe"],
            }
        except BaseException:
            print(
                f"Haas install failed; previous activation unchanged. Logs: {directory}",
                file=sys.stderr,
            )
            raise


def doctor() -> dict:
    supported()
    installation = load_installation()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be available on PATH")
    with tempfile.TemporaryDirectory(prefix="scribe-haas-doctor-") as directory:
        checks = probe(installation, Path(directory))
    return {
        "status": "ready",
        "preset": "haas-ja",
        "profile": installation["profile"],
        "checks": checks,
        "free_disk_bytes": shutil.disk_usage(root()).free,
    }
