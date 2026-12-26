"""Versioned gzip JSON lines. Only accepted chunks survive transcription retries.

This sensitive file contains speech evidence and text, never the original media
or the worker's private binary files.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

from ..languages import LANGUAGES
from ..subtitle_spec import resolve_spec
from .snapshot_codec import pack_snapshot, unpack_snapshot

_LEGACY = "segmentwright.speech-analysis.v1"
_SCHEMA = "segmentwright.speech-analysis.v2"
_HEADER_LIMIT = 8 << 20
_CHUNK_LIMIT = 160 << 20
# Three speaker decisions plus the third round's pre-realignment reference.
_STAGES = (1, 2, 3, 3)


def _line(value, limit):
    data = (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    if len(data) > limit:
        raise ValueError("Speech analysis record exceeds the file format limit")
    return gzip.compress(data, compresslevel=1, mtime=0)


def _final_folder(root, dim, key):
    return root / "layout/result" / dim / "sound/03" / key


def _folders(root, dim, key):
    folder = _final_folder(root, dim, key)
    anchor = root / "layout/anchor/16x2/sound/03" / key
    return folder, folder, folder, anchor


def capture(root: Path, key: str, dim: str, request: dict) -> bytes:
    """Export from this invocation's solver directory before cleanup."""
    from ._solver.speaker_cost import validate_evidence

    folder = _final_folder(root, dim, key)
    record = json.loads(gzip.decompress((folder / "3.json.gz").read_bytes()))
    path = folder / "3.bin.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["snapshot"]:
        raise ValueError("Speech analysis changed before export")
    evidence = json.loads((root / "speakers" / f"{key}.json").read_bytes())
    validate_evidence(evidence, len(request["text"]))
    return _line(
        dict(
            id=request["id"],
            offset_ms=request["offset_ms"],
            duration_ms=request["duration_ms"],
            text=request["text"],
            pcm=record["table"]["pcm"],
            evidence=evidence,
            words=json.loads((root / "tokens" / f"{key}.json").read_bytes()),
            snapshot=pack_snapshot(path),
        ),
        _CHUNK_LIMIT,
    )


def save(
    path: Path, language: str, duration_sec: float, speech, chunks: list[bytes], *, overwrite: bool
) -> None:
    """Publish a complete archive, without exposing a partial file."""
    header = dict(
        schema=_SCHEMA,
        language=language,
        duration_sec=duration_sec,
        speech=[[s.start_sec, s.end_sec] for s in speech],
        chunks=len(chunks),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".segmentwright-", dir=path.parent) as tmp:
        new = Path(tmp) / "analysis"
        with new.open("xb") as stream:
            new.chmod(0o600)
            stream.write(_line(header, _HEADER_LIMIT))
            for chunk in chunks:
                stream.write(chunk)
        if not overwrite and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Analysis already exists: {path}")
        new.replace(path)


def _require(condition):
    if not condition:
        raise ValueError("Inconsistent speech analysis data")


def _read(stream, limit):
    line = stream.readline(limit + 1)
    _require(len(line) <= limit and line.endswith(b"\n"))
    value = json.loads(line)
    _require(type(value) is dict)
    return value


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    path.write_bytes(gzip.compress(data, compresslevel=1) if path.suffix == ".gz" else data)


def _restore_legacy(root, key, dim, row):
    text, length, pcm = row["text"], row["duration_ms"], row["pcm"]
    _require(type(row["realigned"]) is bool)
    states = row.pop("states")
    _require(type(states) is list and len(states) == len(_STAGES))
    for folder, stage, (meta, value) in zip(_folders(root, dim, key), _STAGES, states, strict=True):
        raw = value["raw"]
        _require(raw["text"] == text and raw["D"] == length and raw["pcm"] == pcm)
        _require(len(value["ac"]) == stage and meta["table"]["pcm"] == pcm)
        _require(meta["table"]["text"] == hashlib.sha256(text.encode()).hexdigest())
        # Retries may reuse worker indices. Only locally allocated keys become paths.
        _require(meta["work"] == value["w"])
        meta["work"] = value["w"] = key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{stage}.bin.gz"
        unpack_snapshot(value, path)
        meta["snapshot"] = hashlib.sha256(path.read_bytes()).hexdigest()
        _write(folder / f"{stage}.json.gz", meta)


def _restore_chunk(root, key, dim, row, legacy):
    text, length, pcm = row["text"], row["duration_ms"], row["pcm"]
    _require(type(text) is str and text.strip() and "\n" not in text and "\r" not in text)
    _require(type(length) is int and 0 < length < 2**31)
    _require(type(row["id"]) is str and row["id"])
    if legacy:
        _restore_legacy(root, key, dim, row)
    else:
        from ._solver.speaker_cost import validate_evidence

        value = row.pop("snapshot")
        raw = value["raw"]
        _require(raw["text"] == text and raw["D"] == length and raw["pcm"] == pcm)
        _require(len(value["ac"]) == 3)
        value["w"] = key
        folder = _final_folder(root, dim, key)
        folder.mkdir(parents=True, exist_ok=True)
        unpack_snapshot(value, folder / "3.bin.gz")
        evidence = row.pop("evidence")
        validate_evidence(evidence, len(text))
        _write(root / "speakers" / f"{key}.json", evidence)
    words = row.pop("words")
    _require(type(words) is list and len(words) <= len(text))
    for a, b, parent, relation, pos in words:
        _require(type(a) is type(b) is type(parent) is int)
        _require(0 <= a < b <= len(text) and -1 <= parent < len(words))
        _require(type(relation) is type(pos) is str)
    _write(root / "tokens" / f"{key}.json", words)
    _write(root / "raw/front/preset" / f"{key}.json", {"text": text})
    _write(root / "scores/input" / f"{key}.json", {"text": text})


def restore(path: Path, root: Path, options):
    """Verify each record in a fresh private directory before launching any worker."""
    rows = {}
    seen = set()
    last_offset = -1
    try:
        with gzip.open(path, "rb") as stream:
            header = _read(stream, _HEADER_LIMIT)
            if header.get("schema") not in (_SCHEMA, _LEGACY):
                raise ValueError("Unsupported speech analysis. Use a file from --save-analysis.")
            _require(header["language"] in LANGUAGES)
            seconds, count = header["duration_sec"], header["chunks"]
            _require(type(seconds) in (float, int) and math.isfinite(seconds) and seconds >= 0)
            _require(type(count) is int and count >= 0)
            for start, end in header["speech"]:
                _require(math.isfinite(start) and math.isfinite(end) and start <= end)
            legacy = header["schema"] == _LEGACY
            layout = resolve_spec(header["language"], options)
            for i in range(1, count + 1):
                key = str(i)
                row = _read(stream, _CHUNK_LIMIT)
                _restore_chunk(root, key, layout.widths()[0], row, legacy)
                offset = row["offset_ms"]
                _require(type(offset) is int and 0 <= offset and last_offset <= offset)
                _require(offset + row["duration_ms"] <= math.ceil(seconds * 1000))
                _require(row["id"] not in seen)
                seen.add(row["id"])
                last_offset = offset
                rows[key] = row
            _require(not stream.read(1))
    except (
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
        gzip.BadGzipFile,
        EOFError,
        zlib.error,
        json.JSONDecodeError,
    ) as exc:
        raise ValueError("Invalid, incomplete or incompatible speech analysis file") from exc
    _write(
        root / "chunks.json",
        dict(
            language=header["language"],
            keys=list(rows),
            layout=layout._asdict(),
            recordings={k: [v["pcm"], v["duration_ms"]] for k, v in rows.items()},
            legacy_layout=legacy,
            realigned={k: v["realigned"] for k, v in rows.items()} if legacy else {},
        ),
    )
    header["legacy_layout"] = legacy
    return header, rows, layout
