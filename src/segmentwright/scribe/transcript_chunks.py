"""Scribe v1 writer using the common transcript reader and validator."""

import json
from pathlib import Path
from typing import Any

from ..file_output import write_text
from ..transcript_chunks import (
    TranscriptChunksError as TranscriptChunksError,
)
from ..transcript_chunks import (
    TranscriptChunksValidation,
    document_from_payload,
    load_transcript_chunks,
    validate_transcript_chunks,
)


def write_transcript_chunks(
    path: Path,
    *,
    language: str,
    metadata: dict[str, Any],
    chunks: list[dict[str, Any]],
    overwrite: bool = False,
) -> dict[str, Any]:
    payload = {
        "schema": "segmentwright.transcript_chunks.v1",
        "version": 1,
        "language": language,
        "metadata": metadata,
        "chunks": chunks,
    }
    validate_transcript_chunks_payload(
        payload,
        duration_sec=max((float(chunk["end"]) for chunk in chunks), default=0.0),
        supported_languages={language},
    )
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2), overwrite=overwrite)
    return payload


def load_transcript_chunks_payload(path: Path) -> dict[str, Any]:
    return load_transcript_chunks(path).raw


def validate_transcript_chunks_payload(
    payload: dict[str, Any],
    *,
    duration_sec: float,
    supported_languages: set[str],
    warn_chunk_sec: float = 180.0,
    strict: bool = False,
    epsilon_sec: float = 0.05,
) -> TranscriptChunksValidation:
    document = document_from_payload(payload, path=Path("transcript_chunks.json"))
    return validate_transcript_chunks(
        document,
        duration_sec=duration_sec,
        language=document.language or "",
        language_explicit=False,
        supported_languages=supported_languages,
        warn_chunk_sec=warn_chunk_sec,
        strict=strict,
        epsilon_sec=epsilon_sec,
    )
