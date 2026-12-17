import hashlib
import json
from dataclasses import asdict, replace

from segmentwright.cache import TranscriptCache, TranscriptCacheKey


def test_transcript_cache_key_is_stable() -> None:
    key = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
    )

    assert key.digest() == key.digest()
    assert len(key.digest()) == 64


def test_transcript_cache_key_changes_with_prompt() -> None:
    base = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
    )
    changed = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="other",
        response_format="json_lines",
        segmentation="direct",
    )

    assert base.digest() != changed.digest()


def test_transcript_cache_key_changes_with_thinking_level() -> None:
    base = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
        gemini_thinking_level="low",
    )
    changed = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
        gemini_thinking_level="medium",
    )

    assert base.digest() != changed.digest()


def test_transcript_cache_key_changes_with_temperature() -> None:
    base = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
        gemini_temperature=None,
    )
    changed = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
        gemini_temperature=0.0,
    )

    assert base.digest() != changed.digest()


def test_transcript_cache_key_changes_with_response_format() -> None:
    base = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
    )
    changed = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="plain_text",
        segmentation="direct",
    )

    assert base.digest() != changed.digest()


def test_transcript_cache_key_changes_with_segmentation() -> None:
    base = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
    )
    changed = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="resegmentation",
    )

    assert base.digest() != changed.digest()


def test_legacy_cache_hit_requires_matching_transcription_settings(tmp_path) -> None:
    base = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
    )
    key = replace(base, segmentation="gemma")
    fields = dict(asdict(key), segmentation="resegmentation", preset="quality-baseline")
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    cache = TranscriptCache(tmp_path)
    path = cache.path_for(key).with_name(hashlib.sha256(payload.encode()).hexdigest() + ".json")
    path.parent.mkdir()
    path.write_text(json.dumps(dict(raw_json=json.dumps({"lines": [{"text": "hello"}]}))))
    assert cache.load(key).lines == ["hello"]
    assert cache.load(replace(key, prompt_hash="other")) is None
    assert cache.load(replace(key, language="en")) is None


def test_transcript_cache_key_changes_with_language() -> None:
    base = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
        language="ja",
    )
    changed = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="direct",
        language="en",
    )

    assert base.digest() != changed.digest()
