"""Japanese transcription via an isolated, CPU-only Kanaria worker."""

import json
import sys
import wave
from dataclasses import asdict

from ...cache import hash_file
from ...media import normalize_to_wav, require_ffmpeg
from ...vad import FireRedVadBackend
from ..local.runtime import atomic_json
from ..local_dp import plan_recording, transcript_cache, transcript_chunks
from ..progress import cache_hit, detail
from ..result import ScribeResult
from ..transcript_chunks import write_transcript_chunks
from . import runtime
from .worker import SAMPLE_RATE, validate_bounds


def run(config) -> ScribeResult:
    require_ffmpeg()
    detail("Kanaria", "checking installed models...")
    directory = runtime.load_installation()
    output = config.artifacts_dir
    audio = output / "source.wav"
    detail("Kanaria", "preparing audio...")
    normalize_to_wav(config.input_path, audio)
    with wave.open(str(audio), "rb") as source:
        samples = source.getnframes()
    source_id = hash_file(audio)
    detail("Kanaria", "detecting speech and planning chunks...")
    vad = FireRedVadBackend(model_dir=directory / "vad", device="cpu")
    try:
        speech = vad.detect(audio)
    finally:
        vad.close()
    planner, forced_count, bounds = plan_recording(
        config, samples, source_id, speech, validate_bounds
    )
    metadata = dict(
        producer="segmentwright-scribe",
        backend="kanaria",
        preset="kanaria",
        policy="kanaria-dp-greedy-v1",
        source_id=source_id,
        model=runtime.MODEL["repo"],
        revision=runtime.MODEL["revision"],
        runtime_profile=runtime.profile(),
        device="cpu",
        precision="q8",
        decoding="greedy",
        timing="audio_chunk_boundaries",
    )
    key = dict(**metadata, language=config.language, bounds=bounds, planner=asdict(planner))
    cache, key = transcript_cache(config, key, runtime.profile(before_progress=True))
    fingerprint = cache.stem
    hit = config.cache_enabled and cache.is_file()
    if hit:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("key") != key:
            raise ValueError("Kanaria cache key mismatch")
        result = cached["result"]
        metadata["runtime_profile"] = key["runtime_profile"]
        cache_hit("Kanaria", len(bounds))
    else:
        job = dict(audio=str(audio), bounds=bounds, language=config.language)
        result = runtime.invoke(directory, job, output, config.timeout_sec or 3600)
    texts = result.get("texts") if isinstance(result, dict) else None
    if (
        not isinstance(texts, list)
        or len(texts) != len(bounds)
        or not all(isinstance(t, str) for t in texts)
        or not isinstance(result.get("stats"), dict)
    ):
        raise ValueError("Invalid Kanaria worker result")
    if config.cache_enabled and not hit:
        atomic_json(cache, dict(key=key, result=result))
    atomic_json(output / "raw_transcript.json", texts)
    chunks = transcript_chunks(bounds, texts, "kanaria-local", language=config.language)
    empty = [c["id"] for c in chunks if not c["text"]]
    if empty:
        print(f"Kanaria warning: empty chunks {empty}", file=sys.stderr)
    metadata["cache_hit"] = hit
    payload = write_transcript_chunks(
        config.output_path,
        language=config.language,
        metadata=metadata,
        chunks=chunks,
        overwrite=config.overwrite,
    )
    atomic_json(
        output / "run_summary.json",
        dict(
            **metadata,
            status="warning" if empty else "success",
            duration_sec=samples / SAMPLE_RATE,
            chunk_count=len(bounds),
            forced_count=forced_count,
            empty_chunks=empty,
            worker=None if hit else result["stats"],
            cache_fingerprint=fingerprint,
        ),
    )
    return ScribeResult(payload, audio, samples / SAMPLE_RATE, speech)
