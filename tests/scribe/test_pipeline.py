from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from segmentwright.chunking import PlannedChunk
from segmentwright.scribe.cache import TranscriptCache
from segmentwright.scribe.config import build_config
from segmentwright.scribe.openrouter import AsrResult, OpenRouterTranscriber
from segmentwright.scribe.pipeline import timeout_for_chunk, transcribe_chunks


def make_config(tmp_path: Path):
    input_path = tmp_path / "input.wav"
    input_path.write_bytes(b"wav")
    args = argparse.Namespace(
        input=input_path,
        output=tmp_path / "out.json",
        language="ja",
        model="microsoft/mai-transcribe-2",
        artifacts=tmp_path / "artifacts",
        env_file=tmp_path / ".env",
        openrouter_api_key_env="OPENROUTER_API_KEY",
        openrouter_base_url="https://openrouter.ai/api/v1",
        target_chunk_sec=180.0,
        max_chunk_sec=180.0,
        min_retry_split_sec=30.0,
        firered_vad_model_dir=tmp_path / "FireRedVAD" / "VAD",
        no_firered_vad_auto_download=False,
        device="auto",
        timeout_sec=None,
        max_request_retries=3,
        cache_dir=None,
        no_cache=False,
        overwrite=False,
        verbose=False,
    )
    return build_config(args, now=datetime(2026, 6, 27, 1, 2, 3))


@pytest.mark.parametrize("preserve", [False, True])
def test_transcribe_chunks_writes_call_artifact_and_output_chunk(tmp_path: Path, preserve) -> None:
    config = replace(make_config(tmp_path), artifacts_explicit=preserve)
    audio_path = tmp_path / "chunk.wav"
    audio_path.write_bytes(b"audio")
    chunk = PlannedChunk(
        chunk_id="1",
        parent_id="1",
        source_id="source",
        start_sec=0.0,
        end_sec=2.0,
        start_sample=0,
        end_sample=32_000,
        depth=0,
        retry_count=0,
        original_index=0,
        cut_reason="source_start",
        cut_quality=None,
        cut_source="source_start",
        audio_path=audio_path,
    )
    transcriber = FakeTranscriber()

    output = transcribe_chunks(
        config=config,
        source_id="source",
        chunks=[chunk],
        cache=TranscriptCache(config.cache_dir),
        transcriber=transcriber,
    )

    assert output == [
        {
            "id": "chunk_0001",
            "start": 0.0,
            "end": 2.0,
            "text": "hello",
            "source": "openrouter",
            "confidence": None,
            "metadata": {
                "model": "microsoft/mai-transcribe-2",
                "preset": None,
                "call_artifact": "openrouter_calls/chunk_0001.json" if preserve else None,
                "cache_hit": False,
                "planner_chunk_id": "1",
            },
        }
    ]
    assert (config.artifacts_dir / "openrouter_calls/chunk_0001.json").exists()
    assert transcriber.requests[0].timeout_sec == 300.0


def test_timeout_for_chunk_uses_explicit_override(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config = config.__class__(**{**config.__dict__, "timeout_sec": 12.0})
    chunk = PlannedChunk(
        "1",
        "1",
        "source",
        0.0,
        100.0,
        0,
        1_600_000,
        0,
        0,
        0,
        "source_start",
        None,
        "source_start",
    )

    assert timeout_for_chunk(config, chunk) == 12.0


class FakeTranscriber:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def resolve_model(self, model, timeout_sec):
        return {"endpoint": "/audio/transcriptions", "model": {"id": model}}

    def request_profile(self, model, language, timeout_sec, preset=None):
        return "test-profile"

    def transcribe(self, request: Any) -> AsrResult:
        self.requests.append(request)
        return AsrResult(
            request_id=request.request_id,
            text="hello",
            raw_response={"text": "hello"},
            elapsed_sec=0.1,
            attempts=1,
            status_code=200,
        )


@pytest.mark.parametrize("failure", [None, RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("preserve_artifacts", [False, True])
@pytest.mark.parametrize("preserve_cache", [False, True])
def test_work_file_lifecycle(tmp_path, monkeypatch, failure, preserve_artifacts, preserve_cache):
    import segmentwright.scribe.pipeline as pipeline

    config = make_config(tmp_path)
    config = replace(
        config,
        artifacts_explicit=preserve_artifacts,
        cache_explicit=preserve_cache,
        cache_dir=tmp_path / "external-cache" if preserve_cache else config.cache_dir,
    )
    config.firered_vad_model_dir.mkdir(parents=True)
    model = config.firered_vad_model_dir / "model.pth.tar"
    model.write_bytes(b"model")
    seen = []

    def fake_run(runtime):
        seen.append(runtime)
        (runtime.artifacts_dir / "source.wav").write_bytes(b"audio")
        runtime.cache_dir.mkdir(parents=True, exist_ok=True)
        (runtime.cache_dir / "cached.json").write_text("{}")
        if failure:
            raise failure("interrupted")
        runtime.output_path.write_text("{}")

    cleanup_calls = []
    monkeypatch.setattr(
        pipeline, "cleanup_stale_temp_workdirs",
        lambda **kwargs: cleanup_calls.append(kwargs),
    )
    monkeypatch.setattr(pipeline, "transcribe", fake_run)
    if failure:
        with pytest.raises(failure):
            pipeline.run_pipeline(config)
    else:
        pipeline.run_pipeline(config)
        assert config.output_path.read_text() == "{}"
    assert len(cleanup_calls) == 1
    protected = cleanup_calls[0]["protected_paths"]
    assert (config.artifacts_dir in protected) == preserve_artifacts
    assert (config.cache_dir in protected) == preserve_cache
    runtime = seen[0]
    assert runtime.artifacts_dir.exists() == preserve_artifacts
    assert (runtime.cache_dir / "cached.json").exists() == (preserve_artifacts or preserve_cache)
    assert model.read_bytes() == b"model"
    assert config.input_path.read_bytes() == b"wav"
    if preserve_artifacts and failure is RuntimeError:
        assert (runtime.artifacts_dir / "errors.json").exists()


@pytest.mark.parametrize("use_preset", [True, False])
def test_qwen_no_words_preserves_chunk_and_continues(tmp_path, use_preset):
    name = "qwen-audio-3.1-asr-flash"
    model = f"qwen/{name}"
    config = replace(make_config(tmp_path), model=model, preset=name if use_preset else None)
    first = PlannedChunk(
        chunk_id="1",
        parent_id="1",
        source_id="source",
        start_sec=1.25,
        end_sec=3.5,
        start_sample=20000,
        end_sample=56000,
        depth=0,
        retry_count=0,
        original_index=0,
        cut_reason="silence",
        cut_quality=None,
        cut_source="vad",
        audio_path=config.input_path,
    )
    second = replace(
        first, chunk_id="2", start_sec=3.5, end_sec=5, start_sample=56000, end_sample=80000
    )
    raw = {"error": {"code": 400, "message": "HTTP 400: ASR_RESPONSE_HAVE_NO_WORDS"}}
    responses = iter(
        [httpx.Response(400, json=raw), httpx.Response(200, json={"text": "次です。"})]
    )

    def handler(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": model,
                            "architecture": {
                                "input_modalities": ["audio"],
                                "output_modalities": ["transcription"],
                            },
                        }
                    ]
                },
            )
        assert request.url.path.endswith("/audio/transcriptions")
        payload = json.loads(request.content)
        assert set(payload) == {"model", "input_audio", "language"}
        assert (payload["model"], payload["language"]) == (model, "ja")
        return next(responses)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transcriber = OpenRouterTranscriber(
            api_key="test", base_url=config.openrouter_base_url, max_retries=2, client=client
        )
        chunks = transcribe_chunks(
            config=config,
            source_id="source",
            chunks=[first, second],
            cache=TranscriptCache(config.cache_dir),
            transcriber=transcriber,
        )

    assert [(c["start"], c["end"], c["text"]) for c in chunks] == [
        (1.25, 3.5, ""),
        (3.5, 5, "次です。"),
    ]
    call = json.loads((config.artifacts_dir / "openrouter_calls/chunk_0001.json").read_text())
    assert call["http"] == {"status_code": 400, "attempts": 1}
    assert call["response"] == {"text": "", "raw": raw}
