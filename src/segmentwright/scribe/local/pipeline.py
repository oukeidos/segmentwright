"""Bounded Granite orchestration; ML dependencies live in isolated workers."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from ...cache import hash_file
from ...chunking import ChunkPlannerConfig, plan_chunks
from ...media import normalize_to_wav, probe_duration, require_ffmpeg
from ...vad import FireRedVadBackend
from ..local_dp import clean
from ..progress import TranscriptionProgress, cache_hit, detail
from ..result import ScribeResult
from ..transcript_chunks import validate_transcript_chunks_payload, write_transcript_chunks
from .runtime import POLICY, atomic_json, execute, home, load_installation, supported


def format_chunks(result: dict, language: str = "ja") -> list[dict]:
    return [{**chunk, "text": clean(chunk["text"], language)} for chunk in result["chunks"]]


def validate_coverage(chunks: list[dict], duration: float) -> None:
    if not chunks or abs(chunks[0]["start"]) > 0.001 or abs(chunks[-1]["end"] - duration) > 0.05:
        raise ValueError("Local chunks must cover the complete source duration.")
    for left, right in zip(chunks, chunks[1:], strict=False):
        if abs(left["end"] - right["start"]) > 0.001:
            raise ValueError("Local chunks must be contiguous in original source time.")


def run(config) -> ScribeResult:
    supported()
    require_ffmpeg()
    if config.device == "cpu":
        raise ValueError("--asr granite requires CUDA; use --device auto or cuda.")
    detail("Granite", "checking installed models...")
    installation = load_installation()
    # Never allow job cleanup/output writes to collide with managed installations.
    root = home()
    for path in [config.input_path, config.output_path, config.artifacts_dir, config.cache_dir]:
        resolved = path.resolve()
        if resolved.is_relative_to(root) or root.is_relative_to(resolved):
            raise ValueError(
                "Input, output, artifacts and cache must not overlap the local runtime directory."
            )
    audio = config.artifacts_dir / "source.wav"
    detail("Granite", "preparing audio...")
    normalize_to_wav(config.input_path, audio)
    duration = probe_duration(audio)
    source_id = hash_file(audio)
    key = {
        "source": source_id,
        "language": config.language,
        "profile": installation["profile"],
        "policy": POLICY,
    }

    def cache_path(settings):
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        return config.cache_dir / "local_transcripts" / f"{digest}.json"

    cache_key = dict(key, chunks="raw-v1")
    cache = cache_path(cache_key)
    # Legacy JA/EN entries lost separators during formatting.
    if config.cache_enabled and not cache.exists() and config.language not in ("ja", "en"):
        previous = cache_path(key)
        if previous.is_file():
            cache = previous
            cache_key = key
    cached = json.loads(cache.read_text()) if config.cache_enabled and cache.exists() else None
    vad_result = None
    if cached is not None:
        if cached.get("key") != cache_key:
            raise ValueError("Local cache key mismatch.")
        chunks = format_chunks(cached, config.language)
        audit = cached["audit"]
        cache_hit("Granite", len(chunks))
    else:
        vad = FireRedVadBackend(
            model_dir=Path(installation["models"]["vad"]["path"]) / "VAD", device="cpu"
        )
        detail("Granite", "detecting speech and planning chunks...")
        try:
            vad_result = vad.detect(audio)
            segments = vad_result.speech_segments
            speech = [[s.start_sec, s.end_sec] for s in segments]
        finally:
            vad.close()
        atomic_json(config.artifacts_dir / "vad.json", {"speech": speech})
        plan = plan_chunks(
            duration_sec=duration,
            speech_segments=segments,
            source_id=source_id,
            config=ChunkPlannerConfig(target_chunk_sec=17, max_chunk_sec=20, min_chunk_sec=20 / 3),
        )
        job = {
            "bounds": [[c.start_sample, c.end_sample] for c in plan.chunks],
            "audio": str(audio),
            "language": config.language,
            "models": installation["models"],
            "speech": speech,
        }
        directory = Path(installation["directory"])
        request = config.artifacts_dir / "granite-request.json"
        output = config.artifacts_dir / "granite-result.json"
        atomic_json(request, job)
        execute(
            [
                str(directory / "granite/bin/python"),
                "-I",
                str(Path(__file__).with_name("worker_granite.py")),
                str(request),
                str(output),
            ],
            log=config.artifacts_dir / "granite.log",
            progress=TranscriptionProgress("Granite", job["bounds"]),
            timeout=config.timeout_sec or 3600,
        )
        result = json.loads(output.read_text())
        chunks = format_chunks(result, config.language)
        audit = result["audit"]
        validate_transcript_chunks_payload(
            {"version": 1, "language": config.language, "chunks": chunks},
            duration_sec=duration,
            supported_languages={config.language},
        )
        validate_coverage(chunks, duration)
        if config.cache_enabled:
            atomic_json(cache, {"key": cache_key, "chunks": result["chunks"], "audit": audit})
    metadata = {
        "producer": "segmentwright-scribe",
        "backend": "granite",
        "preset": "granite",
        "policy": POLICY,
        "runtime_profile": installation["profile"],
        "source_id": source_id,
        "models": {
            k: {"repo": v["repo"], "revision": v["revision"]}
            for k, v in installation["models"].items()
        },
        "cache_hit": cached is not None,
    }
    payload = {"version": 1, "language": config.language, "chunks": chunks}
    validate_transcript_chunks_payload(
        payload, duration_sec=duration, supported_languages={config.language}
    )
    validate_coverage(chunks, duration)
    payload = write_transcript_chunks(
        config.output_path,
        language=config.language,
        metadata=metadata,
        chunks=chunks,
        overwrite=config.overwrite,
    )
    atomic_json(config.artifacts_dir / "repair-audit.json", audit)
    atomic_json(
        config.artifacts_dir / "run_summary.json",
        {
            **metadata,
            "status": "success",
            "duration_sec": duration,
            "chunk_count": len(chunks),
            "accepted_repairs": sum(a["accepted"] for a in audit),
            "candidate_count": len(audit),
        },
    )
    print(f"Granite: wrote {len(chunks)} chunks to {config.output_path}", file=sys.stderr)
    return ScribeResult(payload, audio, duration, vad_result)
