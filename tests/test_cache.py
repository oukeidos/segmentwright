import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from segmentwright import pipeline
from segmentwright.cache import TranscriptCache, TranscriptCacheKey
from segmentwright.chunking import build_chunks
from segmentwright.cli import build_config, build_parser
from segmentwright.prompts import get_prompt, resolve_prompt
from segmentwright.transcript import Transcript, TranscriptionResult


@pytest.fixture
def key() -> TranscriptCacheKey:
    return TranscriptCacheKey(
        source_id="source",
        chunk_start_sec=0.0,
        chunk_end_sec=300.0,
        chunk_audio_hash="audio",
        gemini_model="gemini-3.5-flash",
        prompt_hash="hash",
        response_format="json_lines",
    )


def test_transcript_cache_key_is_stable(key) -> None:
    assert key.digest() == replace(key).digest()
    assert len(key.digest()) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"source_id": "other"},
        {"chunk_start_sec": 10.0},
        {"chunk_end_sec": 299.0},
        {"chunk_audio_hash": "other"},
        {"gemini_model": "other"},
        {"prompt_hash": "other"},
        {"response_format": "plain_text"},
        {"language": "en"},
        {"gemini_thinking_level": "low"},
        {"gemini_temperature": 0.0},
    ],
)
def test_cache_hit_requires_matching_transcription_settings(tmp_path, key, change) -> None:
    cache = TranscriptCache(tmp_path)
    cache.save(key, Transcript(["hello"], json.dumps({"lines": [{"text": "hello"}]})), {})
    assert cache.load(key).lines == ["hello"]
    assert cache.load(replace(key, **change)) is None


@pytest.mark.parametrize(
    ("engine", "preset"),
    [
        ("direct", "subtitle-lines"),
        ("integrated", "subtitle-lines"),
        ("gemma", "plain-transcript"),
        ("resegmentation", None),
        ("speech-syntax", "plain-transcript"),
        ("keep-lines", None),
        ("ja-classic", "subtitle-lines"),
        ("llm", "plain-transcript"),
        (None, "subtitle-lines"),
    ],
)
def test_read_engine_specific_cache_without_rewriting_it(tmp_path, key, engine, preset) -> None:
    # Reproduce the old filename independently of the current key implementation.
    old_key = {**asdict(key), "segmentation": engine, "prompt_preset": preset}
    encoded = json.dumps(old_key, sort_keys=True, separators=(",", ":")).encode()
    path = tmp_path / "gemini_transcripts" / f"{hashlib.sha256(encoded).hexdigest()}.json"
    path.parent.mkdir()
    saved = json.dumps(
        {
            "schema": "segmentwright.gemini_transcript_cache.v1",
            "key": old_key,
            "response_format": "json_lines",
            "raw_json": json.dumps({"lines": [{"text": "first"}]}),
        }
    )
    path.write_text(saved)
    cache = TranscriptCache(tmp_path)
    hit = cache.load_entry(key)
    assert hit.path == path
    assert hit.transcript.lines == ["first"]
    assert cache.load(replace(key, prompt_hash="other")) is None
    assert cache.load(replace(key, response_format="plain_text")) is None
    assert not cache.path_for(key).exists()

    # A later refresh must take precedence over every engine-specific entry.
    cache.save(key, Transcript(["second"], json.dumps({"lines": [{"text": "second"}]})), {})
    assert cache.load(key).lines == ["second"]
    assert path.read_text() == saved


@pytest.fixture
def transcribe(tmp_path: Path, isolated_settings):
    """Exercise real CLI defaults and chunk caching without calling Gemini."""
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"synthetic audio")
    (chunk,) = build_chunks(
        duration_sec=3.0, split_times=[], source_id="source", candidates=[], sample_rate=16000
    )
    client = Mock()

    def run(*flags):
        output = "out.json" if "--transcribe-only" in flags else "out.srt"
        args = [
            str(audio),
            str(tmp_path / output),
            "--asr",
            "gemini",
            "--language",
            "ja",
            "--cache-dir",
            str(tmp_path / "cache"),
            *flags,
        ]
        config = build_config(build_parser().parse_args(args))
        prompt = resolve_prompt(
            prompt_preset=config.prompt_preset,
            language=config.language,
            prompt_text=config.prompt_text,
            prompt_file=config.prompt_file,
        )
        text = f"sample {client.transcribe.call_count + 1}"
        raw = (
            text
            if config.response_format == "plain_text"
            else json.dumps({"lines": [{"text": text}]})
        )
        client.transcribe.return_value = TranscriptionResult(
            Transcript([text], raw), {"cache_hit": False}
        )
        result = pipeline.transcribe_one_chunk(
            config,
            replace(chunk, audio_path=audio),
            chunk.source_id,
            client,
            TranscriptCache(config.resolved_cache_dir),
            prompt_spec=prompt,
        )
        report = pipeline.build_run_config_report(config=config, prompt_spec=prompt)
        assert report["cache"]["key_fields"] == list(result.metadata["cache_key"])
        assert "segmentation" not in result.metadata["cache_key"]
        assert "prompt_preset" not in result.metadata["cache_key"]
        assert result.metadata["segmentation"] == config.segmentation
        return result

    return run, client


def test_engine_defaults_only_share_matching_requests(transcribe) -> None:
    run, client = transcribe
    plain = run("--segmentation", "speech-syntax")
    assert run("--segmentation", "llm").transcript == plain.transcript
    lines = run("--segmentation", "keep-lines")
    assert lines.transcript != plain.transcript
    assert run("--segmentation", "ja-classic").transcript == lines.transcript
    assert run("--transcribe-only").transcript == lines.transcript
    assert client.transcribe.call_count == 2


def test_same_explicit_request_across_all_engines_and_export(transcribe, tmp_path) -> None:
    run, client = transcribe
    first = run("--transcribe-only")
    for engine in ("speech-syntax", "llm", "keep-lines", "ja-classic"):
        result = run(
            "--segmentation",
            engine,
            "--response-format",
            "json_lines",
            "--prompt-text",
            get_prompt("subtitle-lines"),
        )
        assert result.metadata["cache_hit"] is True
        assert result.transcript == first.transcript
        assert result.metadata["cached_metadata"]["gemini_call_metadata"]["segmentation"] is None
    assert client.transcribe.call_count == 1
    assert len(list((tmp_path / "cache" / "gemini_transcripts").glob("*.json"))) == 1


def test_cache_bypass_and_refresh_across_engines(transcribe) -> None:
    run, client = transcribe
    first = run("--segmentation", "llm")
    assert run("--no-cache").transcript != first.transcript
    assert run().transcript == first.transcript
    refreshed = run("--force-gemini")
    assert refreshed.transcript != first.transcript
    assert run("--segmentation", "llm").transcript == refreshed.transcript
    assert client.transcribe.call_count == 3
