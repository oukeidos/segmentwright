import json
from dataclasses import replace

from segmentwright.cache import TranscriptCache, TranscriptCacheKey
from segmentwright.transcript import Transcript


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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
    )
    modes = ["speech-syntax", "llm", "keep-lines", "ja-classic", None]
    assert len({replace(base, segmentation=mode).digest() for mode in modes}) == len(modes)


def test_cache_hit_requires_matching_transcription_settings(tmp_path) -> None:
    key = TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_preset="subtitle-lines",
        prompt_hash="hash",
        response_format="json_lines",
        segmentation="speech-syntax",
    )
    cache = TranscriptCache(tmp_path)
    cache.save(key, Transcript(["hello"], json.dumps({"lines": [{"text": "hello"}]})), {})
    assert cache.load(key).lines == ["hello"]
    assert cache.load(replace(key, segmentation="ja-classic")) is None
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
        segmentation="keep-lines",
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
        segmentation="keep-lines",
        language="en",
    )

    assert base.digest() != changed.digest()
