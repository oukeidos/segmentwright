"""Shared sample-exact FireRed planning and punctuation for independent local chunks."""

import hashlib
import json
import re
from dataclasses import asdict

from ..chunking import ChunkPlannerConfig, plan_chunks
from ..languages import LANGUAGES
from .defaults import DEFAULT_SAMPLE_RATE as SAMPLE_RATE
from .local.runtime import atomic_json


def transcript_cache(config, key, *previous_profiles):
    """Allow older cache entries that used identical inference settings."""
    folder = config.cache_dir / f"{config.preset}_transcripts"

    def path(k):
        fingerprint = hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()
        return folder / f"{fingerprint}.json"

    cache = path(key)
    if config.cache_enabled and not cache.is_file():
        # The old release label was part of the key, independent of inference.
        for profile in (key["runtime_profile"], *previous_profiles):
            candidate = dict(key, runtime_profile=profile)
            for previous in (candidate, dict(candidate, beta=True)):
                prior = path(previous)
                if prior.is_file():
                    return prior, previous
    return cache, key


def clean(text, language="ja"):
    # Only replace a separator that join_text will reconstruct exactly.
    if LANGUAGES[language].spaced:
        pattern = r"(?<=[.!?。！？]) (?=\S)|\n+"
    else:
        # Keep dots inside decimal numbers and Latin initials in the same line.
        pattern = r"(?:(?<=[!?。！？])|(?<=\.)(?![A-Za-z0-9]))(?=[^\s.!?。！？])|\n+"
    return "\n".join(s.strip() for s in re.split(pattern, text) if s.strip())


def plan_recording(config, samples, source_id, speech, validate_bounds):
    output = config.artifacts_dir
    atomic_json(output / "vad.json", asdict(speech))
    planner = ChunkPlannerConfig(
        target_chunk_sec=config.target_chunk_sec,
        max_chunk_sec=config.max_chunk_sec,
        min_chunk_sec=config.min_retry_split_sec,
    )
    plan = plan_chunks(
        duration_sec=samples / SAMPLE_RATE,
        speech_segments=speech.speech_segments,
        source_id=source_id,
        config=planner,
    )
    bounds = [[c.start_sample, c.end_sample] for c in plan.chunks]
    limit = round(planner.max_chunk_sec * SAMPLE_RATE)
    forced_count = plan.forced_count
    if config.preset == "kanaria":
        # The planner rounds to milliseconds and drops cuts near EOF. Keep the
        # exact remaining samples even when the tail is shorter than one frame.
        if limit <= 0:
            raise ValueError("Kanaria chunk length is too short")
        forced_count = sum(c.cut_source == "unknown" for c in plan.chunks[1:])
        bounded = []
        for start, end in bounds:
            while end - start > limit:
                bounded.append([start, start + limit])
                start += limit
                forced_count += 1
            bounded.append([start, end])
        bounds = bounded
    validate_bounds(bounds, samples)
    if any(b - a > limit for a, b in bounds):
        raise ValueError("Local plan exceeds configured maximum")
    atomic_json(
        output / "chunk_plan.json",
        dict(
            bounds=bounds,
            planner=asdict(planner),
            forced_count=forced_count,
            sample_rate=SAMPLE_RATE,
        ),
    )
    return planner, forced_count, bounds


def transcript_chunks(bounds, texts, source, *, language="ja"):
    return [
        dict(
            id=f"chunk_{i}",
            start=a / SAMPLE_RATE,
            end=b / SAMPLE_RATE,
            text=clean(text, language),
            source=source,
        )
        for i, ((a, b), text) in enumerate(zip(bounds, texts, strict=True), 1)
    ]
