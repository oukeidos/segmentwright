"""Japanese Haas transcription with complete, bounded FireRedVAD chunks."""

from __future__ import annotations

import hashlib
import json
import sys
import wave
from dataclasses import asdict
from pathlib import Path

from ...cache import hash_file
from ...chunking import ChunkPlannerConfig, plan_chunks
from ...media import normalize_to_wav, require_ffmpeg
from ...vad import FireRedVadBackend
from ..local.runtime import atomic_json, execute, home, supported
from ..progress import TranscriptionProgress, cache_hit, detail
from ..result import ScribeResult
from ..transcript_chunks import validate_transcript_chunks_payload, write_transcript_chunks
from .contract import SAMPLE_RATE, validate_bounds
from .runtime import MODEL_REPO, MODEL_REVISION, POLICY, load_installation


def validate_texts(texts: object, count: int) -> list[str]:
    if not isinstance(texts, list) or len(texts) != count:
        raise ValueError("Haas result count does not match planned chunks")
    if any(not isinstance(t, str) for t in texts):
        raise ValueError("Haas transcript must contain only strings")
    return texts


def run(config) -> ScribeResult:
    supported()
    if config.language != "ja" or config.device == "cpu":
        raise ValueError("Haas requires Japanese and CUDA")
    if not 0 < config.target_chunk_sec <= config.max_chunk_sec <= 29.5:
        raise ValueError("Haas chunk durations must satisfy 0 < target <= maximum <=29.5")
    require_ffmpeg()
    detail("Haas", "checking installed models...")
    installation = load_installation()
    for path in (config.input_path, config.output_path, config.artifacts_dir, config.cache_dir):
        resolved = path.resolve()
        if resolved.is_relative_to(home()) or home().is_relative_to(resolved):
            raise ValueError("Job paths must not overlap the local runtime directory")
    audio = config.artifacts_dir / "source.wav"
    detail("Haas", "preparing audio...")
    normalize_to_wav(config.input_path, audio)
    with wave.open(str(audio)) as stream:
        if stream.getframerate() != SAMPLE_RATE or stream.getnchannels() != 1:
            raise ValueError("Expected normalized mono 16kHz audio")
        samples = stream.getnframes()
    duration = samples / SAMPLE_RATE
    source_id = hash_file(audio)
    vad = FireRedVadBackend(model_dir=Path(installation["vad_path"]), device="cuda")
    detail("Haas", "detecting speech and planning chunks...")
    try:
        speech = vad.detect(audio)
    finally:
        vad.close()
    atomic_json(config.artifacts_dir / "vad.json", asdict(speech))
    planner = ChunkPlannerConfig(
        target_chunk_sec=config.target_chunk_sec,
        max_chunk_sec=config.max_chunk_sec,
        min_chunk_sec=0,
    )
    if config.haas_speaker_split:
        detail("Haas", "checking speakers for chunk boundaries...")
        policy = POLICY
        directory = Path(installation["directory"])
        request = config.artifacts_dir / "speaker-request.json"
        result = config.artifacts_dir / "speaker-plan.json"
        segments = speech.speech_segments
        gaps = [
            round((left.end_sec + right.start_sec) * SAMPLE_RATE / 2)
            for left, right in zip(segments, segments[1:], strict=False)
            if right.start_sec - left.end_sec >= 0.08
        ]
        atomic_json(
            request,
            {
                "audio": str(audio),
                "model": installation["diar_path"],
                "target": max(1, round(config.target_chunk_sec * SAMPLE_RATE)),
                "maximum": max(1, round(config.max_chunk_sec * SAMPLE_RATE)),
                "gaps": gaps,
            },
        )
        execute(
            [
                str(directory / "runtime/.venv/bin/python"),
                "-I",
                str(Path(__file__).with_name("speaker.py")),
                str(request),
                str(result),
            ],
            log=config.artifacts_dir / "speaker.log",
            timeout=config.timeout_sec or 3600,
        )
        manifest = json.loads(result.read_text())
        bounds = manifest["bounds"]
    else:
        policy = "haas-ja-firered-dp-v1"
        plan = plan_chunks(
            duration_sec=duration,
            speech_segments=speech.speech_segments,
            source_id=source_id,
            config=planner,
        )
        bounds = [[c.start_sample, c.end_sample] for c in plan.chunks]
        manifest = {
            "bounds": bounds,
            "forced_count": plan.forced_count,
            "split_times": plan.split_times,
            "candidates": [asdict(c) for c in plan.candidates],
        }
    validate_bounds(bounds, samples)
    if any(b - a > round(config.max_chunk_sec * SAMPLE_RATE) for a, b in bounds):
        raise ValueError("Rounded chunk plan exceeds configured maximum")
    manifest.update(policy=policy, sample_rate=SAMPLE_RATE, planner=asdict(planner))
    atomic_json(config.artifacts_dir / "chunk_manifest.json", manifest)
    key = {
        "source": source_id,
        "profile": installation["profile"],
        "policy": policy,
        "language": "ja",
        "model": MODEL_REPO,
        "revision": MODEL_REVISION,
        "bounds": bounds,
        "planner": asdict(planner),
        "batch_size": config.haas_batch_size,
        "precision": "bfloat16",
        "vocabulary": None,
    }
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    cache = config.cache_dir / "haas_transcripts" / f"{fingerprint}.json"
    hit = config.cache_enabled and cache.exists()
    if hit:
        cached = json.loads(cache.read_text())
        if cached.get("key") != key:
            raise ValueError("Haas cache key mismatch")
        texts = validate_texts(cached.get("texts"), len(bounds))
        stats = {"cache_hit": True}
        cache_hit("Haas", len(bounds))
    else:
        directory = Path(installation["directory"])
        request = config.artifacts_dir / "haas-request.json"
        result = config.artifacts_dir / "haas-result.json"
        atomic_json(
            request,
            {
                "audio": str(audio),
                "bounds": bounds,
                "model_path": installation["model_path"],
                "batch_size": config.haas_batch_size,
            },
        )
        execute(
            [
                str(directory / "runtime/.venv/bin/python"),
                "-I",
                str(Path(__file__).with_name("worker.py")),
                str(request),
                str(result),
            ],
            log=config.artifacts_dir / "haas.log",
            progress=TranscriptionProgress("Haas", bounds),
            timeout=config.timeout_sec or 3600,
        )
        stats = json.loads(result.read_text())
        texts = validate_texts(stats.pop("texts", None), len(bounds))
        if config.cache_enabled:
            atomic_json(cache, {"key": key, "texts": texts})
    chunks = [
        {"id": str(i + 1), "start": a / SAMPLE_RATE, "end": b / SAMPLE_RATE, "text": text}
        for i, ((a, b), text) in enumerate(zip(bounds, texts, strict=True))
    ]
    payload = {"version": 1, "language": "ja", "chunks": chunks}
    validate_transcript_chunks_payload(
        payload, duration_sec=duration, supported_languages={"ja"}, warn_chunk_sec=29.5
    )
    empty = [c["id"] for c in chunks if not c["text"].strip()]
    if empty:
        print(f"Haas warning: empty transcripts for chunks {', '.join(empty)}", file=sys.stderr)
    metadata = {
        "producer": "segmentwright-scribe",
        "backend": "haas-ja",
        "preset": "haas-ja",
        "policy": policy,
        "runtime_profile": installation["profile"],
        "source_id": source_id,
        "model": MODEL_REPO,
        "revision": MODEL_REVISION,
        "batch_size": config.haas_batch_size,
        "precision": "bfloat16",
        "cache_hit": hit,
        "timing": "audio_chunk_boundaries",
    }
    payload = write_transcript_chunks(
        config.output_path,
        language="ja",
        metadata=metadata,
        chunks=chunks,
        overwrite=config.overwrite,
    )
    atomic_json(
        config.artifacts_dir / "run_summary.json",
        {
            **metadata,
            "status": "success",
            "duration_sec": duration,
            "chunk_count": len(chunks),
            "forced_count": manifest["forced_count"],
            "empty_chunks": empty,
            "worker": stats,
            "cache_fingerprint": fingerprint,
        },
    )
    print(f"Haas: wrote {len(chunks)} chunks to {config.output_path}", file=sys.stderr)
    return ScribeResult(payload, audio, samples / SAMPLE_RATE, speech)
