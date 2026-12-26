"""File-identical ModelScope snapshots for optional standalone alignment."""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from . import model_source as source
from . import shared_weights
from .config import LEGACY_ALIGNMENT_MODELS


@dataclass(frozen=True)
class _Checkpoint:
    group: str
    repo: str
    revision: str
    files: dict[str, tuple[int, str]]

    def directory(self, *, download: bool = True) -> Path | None:
        hashes = {name: sha for name, (_, sha) in self.files.items()}
        target = shared_weights.cache_path(self.group, hashes)
        if target.exists() or target.is_symlink():
            shared_weights.verify(target, hashes)
            return target
        if not download or source.model_source() != "modelscope":
            return None
        return shared_weights.publish_ms(
            self.group,
            hashes,
            self.repo,
            self.revision,
            sizes={name: size for name, (size, _) in self.files.items()},
            direct=True,
        )


# Original nvidia checkpoints at ad09ba1cc62743fbc9814de5d2016fca9096485a (en)
# and 44edb27eea9317daf89333e75eb830db4b1cc298 (ja).
_PARAKEET = {
    LEGACY_ALIGNMENT_MODELS["en"]: _Checkpoint(
        "parakeet-en",
        "nv-community/parakeet-ctc-0.6b",
        "b27bdabb2fa9d4e6864cf3740e3f7e3eb4fd209b",
        {
            "parakeet-ctc-0.6b.nemo": (
                2436147200,
                "bc01f3f8f0098b72b6f461d36b01f45a4bc00a2973ab840bd31edab96e605fc9",
            ),
        },
    ),
    LEGACY_ALIGNMENT_MODELS["ja"]: _Checkpoint(
        "parakeet-ja",
        "nv-community/parakeet-tdt_ctc-0.6b-ja",
        "6a8a19d889dfc802422d61f20f28c06e66062c45",
        {
            "parakeet-tdt_ctc-0.6b-ja.nemo": (
                2490951680,
                "a2ed2aab9c82cce4e9b699dca669184d7525c7b5e1eb8c3f7b789421bc3637e8",
            ),
        },
    ),
}

# 17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2 at 9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1.
# This is unrelated to the editor's Nemotron diarization model.
_NEMOTRON = _Checkpoint(
    "nemotron-fa-ultra",
    "ayuannn/Nemotron-3.5-ForcedAligner-Ultra-V2",
    "a0740b66860a928115980b7b6c9a268ffdd0e45f",
    {
        "hybrid_manifest.json": (
            1294,
            "8406e02753275cf62059f8abed741f42595366e5807b20e4117ed301a392c611",
        ),
        "config.json": (439079, "671882895b3711f93b2e88149e11271f4591680e2756976a43a2967992c946c7"),
        "adaptive_fusion.pt": (
            9733,
            "0c4d57c5ebbeacc8acc165ff29cac26291413f15b12e05e1e1b08d38b1d8e169",
        ),
        "dense_boundary.pt": (
            3134693,
            "f8665ac8f696cdec449a69128f62e1cdde19f40603d7bd8ecdddbe138cb3a11d",
        ),
        "end_local_head.safetensors": (
            1665008,
            "820e7e3962601aeb49d513c7d6f59e1f4678bb7e3651697a81acc6960ca47f28",
        ),
        "model.safetensors": (
            1669272382,
            "9539a264af1316d31e9b48baca76002acc80851bc9da1d4fd0c1ddd59d5e6eeb",
        ),
        "start_local_head.safetensors": (
            10466248,
            "05b3031fabcd7a3966e8aea16a93be7d425e7882167cba494ba49088b10f6318",
        ),
    },
)
_WHEEL = "nemotron_fa_ultra-0.7.0-py3-none-any.whl"
_WHEEL_SHA = "3ebb66bbd23bb3fbfb9cdaf132d153473a6e1fb895566f20d833718eb8121569"
_WHEEL_SIZE = 69480


def _wheel_path() -> Path:
    cache = shared_weights.cache_path("nemotron-fa-ultra-wheel", {_WHEEL: _WHEEL_SHA})
    return cache / _WHEEL


def download_nemotron_wheel() -> Path:
    return source.download_ms(
        _NEMOTRON.repo,
        _NEMOTRON.revision,
        f"companion/dist/{_WHEEL}",
        _wheel_path(),
        _WHEEL_SHA,
        size=_WHEEL_SIZE,
    )


def verified_wheel_url() -> str | None:
    """Allow the exact companion wheel on offline probes, regardless of source."""
    wheel = _wheel_path()
    if not wheel.is_symlink() and wheel.is_file() and wheel.stat().st_size == _WHEEL_SIZE:
        with wheel.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == _WHEEL_SHA:
                return wheel.as_uri()
    return None


def parakeet_path(model_name: str) -> Path | None:
    checkpoint = _PARAKEET.get(model_name)
    if checkpoint is None:
        if source.model_source() == "modelscope":
            raise ValueError("ModelScope supports only the built-in Parakeet checkpoints.")
        return None
    if directory := checkpoint.directory():
        return directory / next(iter(checkpoint.files))
    return None


def nemotron_path(*, download: bool) -> Path | None:
    return _NEMOTRON.directory(download=download)


def prepare(alignment: str, languages: tuple[str, ...]) -> None:
    """Prepare only the selected standalone checkpoints during ModelScope setup."""
    if alignment == "parakeet":
        for language in languages or LEGACY_ALIGNMENT_MODELS:
            parakeet_path(LEGACY_ALIGNMENT_MODELS[language])
    elif alignment == "nemotron":
        legacy = Path(sys.prefix) / "alignment-runtimes/nemotron/model"
        if not os.environ.get("SEGMENTWRIGHT_NEMOTRON_MODEL") and not legacy.is_dir():
            nemotron_path(download=True)
