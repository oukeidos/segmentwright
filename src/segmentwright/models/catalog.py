"""Offline inventory and space estimates for speech-syntax model files."""

import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..speech_syntax import text_models as text
from . import external_paths
from .pins import FILES, SOURCES

# Bytes of the upstream files at text.REVISIONS, checked against text.FILES.
# Keep these separate from verification, which always uses the pinned hashes.
_SHARED = {
    text.HORIZON: {
        "LICENSE": 11358,
        "NOTICE": 1567,
        "config.json": 2110,
        "model.safetensors": 562589552,
        "tokenizer.json": 34363286,
        "tokenizer_config.json": 46440,
    },
    text.ENCODER: {
        "README.md": 5241,
        "config.json": 616,
        "model.safetensors": 2244817354,
        "sentencepiece.bpe.model": 5069051,
        "tokenizer.json": 9096718,
        "tokenizer_config.json": 25,
    },
    text.UDMONO: {"LICENSE": 11357, "README.md": 24567},
}


def _pack(meta: int, parser: int, vocabs: int) -> dict[str, int]:
    return {
        "parser_config.json": 194,
        "seg_config.json": 96,
        "meta.json": meta,
        "parser.safetensors": parser,
        "seg.safetensors": 77397820,
        "vocabs.json": vocabs,
    }


_PACKS = {
    "de_gsd": _pack(692, 100054200, 47443),
    "en_ewt": _pack(705, 97251460, 14776),
    "es_ancora": _pack(707, 98040676, 22663),
    "fr_gsd": _pack(703, 99438292, 24150),
    "it_parlamint": _pack(677, 95047012, 7746),
    "ja_gsd": _pack(660, 115881336, 32524),
    "ko_kaist": _pack(670, 118726524, 59678),
    "nl_alpino": _pack(695, 96426084, 13361),
    "pt_bosque": _pack(714, 96969548, 19738),
    "zh_gsdsimp": _pack(698, 119858536, 33356),
}


def installed_languages() -> tuple[str, ...]:
    """Include incomplete and broken packs so verification reports damage."""
    root = text.model_root() / text.UDMONO
    return tuple(
        code
        for code, pack in text.PACKS.items()
        if (root / pack).exists() or (root / pack).is_symlink()
    )


@dataclass(frozen=True)
class _Entry:
    name: str
    revision: str
    path: Path
    sizes: dict[str, int]

    def missing(self) -> int:
        return sum(
            size
            for name, size in self.sizes.items()
            if not (self.path / name).is_file() or (self.path / name).stat().st_size != size
        )


def _entries(languages: tuple[str, ...], vad_dir: Path | None) -> Iterator[_Entry]:
    for name, path in external_paths(vad_dir).items():
        repo, revision = SOURCES[name]
        yield _Entry(repo, revision, path, {n: size for n, (size, _) in FILES[name].items()})
    root = text.model_root()
    for repo, sizes in _SHARED.items():
        yield _Entry(repo, text.REVISIONS[repo], root / repo, sizes)
    for code in dict.fromkeys(languages):
        pack = text.PACKS[code]
        yield _Entry(
            f"UDMono {code} ({pack})",
            text.REVISIONS[text.UDMONO],
            root / text.UDMONO / pack,
            _PACKS[pack],
        )


def missing_bytes(languages: tuple[str, ...], vad_dir: Path | None = None) -> int:
    """Estimate additional model bytes by file size, excluding runtime environments."""
    return sum(entry.missing() for entry in _entries(languages, vad_dir))


def check_space(languages: tuple[str, ...], vad_dir: Path | None) -> None:
    """Check missing files on each destination filesystem, before large downloads."""
    volumes: dict[int, tuple[Path, int]] = {}
    for entry in _entries(languages, vad_dir):
        if not (size := entry.missing()):
            continue
        path = entry.path.resolve()
        while not path.exists():
            if path == path.parent:
                raise OSError(f"Cannot locate the filesystem for {entry.path}")
            path = path.parent
        device = path.stat().st_dev
        directory, required = volumes.get(device, (path, 0))
        volumes[device] = directory, required + size
    for directory, required in volumes.values():
        free = shutil.disk_usage(directory).free
        if required > free:
            raise RuntimeError(
                f"Insufficient space at {directory}. Missing model files require "
                f"~{required / 1e9:.2f} GB, {free / 1e9:.2f} GB free."
            )


def show(languages: tuple[str, ...], vad_dir: Path | None) -> None:
    print("Speech-syntax models (size check only). Use 'models verify' for SHA-256.")
    for entry in _entries(languages, vad_dir):
        size = sum(entry.sizes.values())
        missing = entry.missing()
        status = "Present" if not missing else "Missing" if missing == size else "Incomplete"
        print(f"{status:10} {entry.name}@{entry.revision}  {size / 2**20:.2f} MiB")
        print(f"           {entry.path}")
