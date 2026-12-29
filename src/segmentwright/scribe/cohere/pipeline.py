"""Contiguous FireRed DP planning and one offline Cohere worker per cache miss."""

import json
import sys
import wave
from dataclasses import asdict

from ...cache import hash_file
from ...media import normalize_to_wav, require_ffmpeg
from ...vad import FireRedVadBackend
from ..local.runtime import atomic_json, supported
from ..local_dp import plan_recording, transcript_cache, transcript_chunks
from ..progress import cache_hit, detail
from ..result import ScribeResult
from ..transcript_chunks import write_transcript_chunks
from . import runtime
from .contract import SAMPLE_RATE, validate_bounds, validate_result


def run(config) -> ScribeResult:
    supported()
    require_ffmpeg()
    device = runtime.resolve_device(config.device)
    detail("Cohere", "checking installed models...")
    directory, build = runtime.select_installation(device)
    output = config.artifacts_dir
    audio = output / "source.wav"
    detail("Cohere", "preparing audio...")
    normalize_to_wav(config.input_path, audio)
    with wave.open(str(audio), "rb") as source:
        if source.getnchannels() != 1 or source.getframerate() != SAMPLE_RATE:
            raise ValueError("Expected mono 16 kHz input")
        samples = source.getnframes()
    source_id = hash_file(audio)
    detail("Cohere", "detecting speech and planning chunks...")
    vad = FireRedVadBackend(model_dir=directory / "vad", device=device)
    try:
        speech = vad.detect(audio)
    finally:
        vad.close()
    planner, forced_count, bounds = plan_recording(
        config, samples, source_id, speech, validate_bounds
    )
    metadata = dict(
        producer="segmentwright-scribe",
        backend="cohere",
        preset="cohere",
        policy=runtime.POLICY,
        runtime_profile=runtime.profile(device=build),
        source_id=source_id,
        model=runtime.MODEL_REPO,
        revision=runtime.MODEL_REVISION,
        batch_size=config.cohere_batch_size,
        device=device,
        precision="float32" if device == "cpu" else "bfloat16",
        timing="audio_chunk_boundaries",
    )
    key = dict(**metadata, bounds=bounds, planner=asdict(planner), language=config.language)
    # English retry decisions changed. Other cached results still contain the
    # unformatted text and can use the current formatter.
    previous = []
    if config.language != "en":
        previous.append(runtime.profile(device=build, before_unicode=True))
    if config.language == "ja":
        previous.extend(
            (
                runtime.profile(device=build, before_languages=True),
                runtime.profile(device=build, before_progress=True),
            )
        )
    cache, key = transcript_cache(config, key, *previous)
    fingerprint = cache.stem
    hit = config.cache_enabled and cache.is_file()
    if hit:
        cached = json.loads(cache.read_text())
        if cached.get("key") != key:
            raise ValueError("Cohere cache key mismatch")
        result = cached["result"]
        metadata["runtime_profile"] = key["runtime_profile"]
        cache_hit("Cohere", len(bounds))
    else:
        job = dict(
            audio=str(audio),
            device=device,
            bounds=bounds,
            language=config.language,
            batch_size=config.cohere_batch_size,
        )
        result = runtime.invoke(directory, job, output, config.timeout_sec or 3600)
    validate_result(result, len(bounds))
    if config.cache_enabled and not hit and not result["unresolved"]:
        atomic_json(cache, dict(key=key, result=result))
    atomic_json(output / "raw_transcript.json", result["raw"])
    atomic_json(
        output / "recovery.json", dict(attempts=result["recovery"], unresolved=result["unresolved"])
    )
    for attempt in result["recovery"]:
        if attempt["warnings"]:
            details = ", ".join(attempt["warnings"])
            print(f"Cohere: chunk {attempt['chunk']} accepted retry ({details})", file=sys.stderr)
    if result["unresolved"]:
        print(
            f"Cohere warning: repetition or limit in chunks {result['unresolved']}",
            file=sys.stderr,
        )
    chunks = transcript_chunks(bounds, result["texts"], "cohere-local", language=config.language)
    empty = [c["id"] for c in chunks if not c["text"]]
    if empty:
        print(f"Cohere warning: empty chunks {empty}", file=sys.stderr)
    metadata.update(cache_hit=hit, unresolved=result["unresolved"])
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
            status="warning" if result["unresolved"] else "success",
            duration_sec=samples / SAMPLE_RATE,
            chunk_count=len(bounds),
            forced_count=forced_count,
            empty_chunks=empty,
            retries=len(result["recovery"]),
            worker=result["stats"] if not hit else None,
            cache_fingerprint=fingerprint,
        ),
    )
    return ScribeResult(payload, audio, samples / SAMPLE_RATE, speech)
