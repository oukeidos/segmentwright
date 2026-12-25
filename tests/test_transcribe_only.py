import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import Mock

import pytest

from segmentwright import pipeline, preflight
from segmentwright.cli import build_config, build_parser, main
from segmentwright.config import SUPPORTED_LANGUAGES, validate_config
from segmentwright.gemini import GeminiTranscriptionResult
from segmentwright.transcript import Transcript
from segmentwright.transcript_chunks import load_transcript_chunks, validate_transcript_chunks
from segmentwright.vad.base import VadResult

pytestmark = pytest.mark.usefixtures("isolated_settings")


@pytest.mark.parametrize(
    ("output", "flags", "message"),
    [
        ("out.srt", [], ".json"),
        ("out.json", ["--transcript", "in.json"], "--transcript"),
        ("out.json", ["--segmentation", "keep-lines"], "--segmentation"),
        ("out.json", ["--alignment-model", "cohere"], "--alignment-model"),
        ("run_summary.json", [], "conflicts"),
    ],
)
def test_reject_invalid_export(tmp_path, output, flags, message):
    media = tmp_path / "input.wav"
    media.touch()
    args = build_parser().parse_args(
        [
            str(media),
            str(tmp_path / "run" / output),
            *([] if "--transcript" in flags else ["--asr", "gemini", "--language", "en"]),
            "--transcribe-only",
            "--artifacts",
            str(tmp_path / "run"),
            *flags,
        ]
    )
    with pytest.raises(ValueError, match=message):
        validate_config(build_config(args))


@pytest.mark.parametrize("response", ["json_lines", "plain_text"])
def test_transcribe_only_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: str
) -> None:
    media = tmp_path / "input.wav"
    media.write_bytes(b"audio")
    output = tmp_path / "transcript.json"
    artifacts = tmp_path / "run"
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=test")
    monkeypatch.setattr(preflight, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(preflight, "cuda_available", lambda: pytest.fail("unexpected CUDA check"))
    monkeypatch.setattr(preflight, "ensure_firered_vad_model", lambda config: None)
    available = {"torch", "google.genai", "fireredvad", "huggingface_hub"}
    monkeypatch.setattr(preflight, "module_available", available.__contains__)
    monkeypatch.setattr(pipeline, "normalize_to_wav", copyfile)
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 360.0)
    monkeypatch.setattr(pipeline, "run_vad_stage", lambda **kwargs: VadResult(360, [], {}))
    monkeypatch.setattr(pipeline, "split_wav", lambda *args: [media, media])
    for name in (
        "run_segmentation_stage",
        "run_alignment_stage",
        "plan_retries_for_generation",
        "write_alignment_and_srt_artifacts",
    ):
        monkeypatch.setattr(pipeline, name, Mock(side_effect=AssertionError(name)))

    def result(lines: list[str]) -> GeminiTranscriptionResult:
        raw = "\n".join(lines)
        if response == "json_lines":
            raw = json.dumps({"lines": [{"text": text} for text in lines]})
        return GeminiTranscriptionResult(Transcript(lines, raw), {})

    gemini = Mock()
    gemini.return_value.transcribe.side_effect = [
        result(["Hello", "World"]),
        result([]),
    ]
    monkeypatch.setattr(pipeline, "GeminiTranscriber", gemini)
    args = [
        str(media),
        str(output),
        "--transcribe-only",
        "--asr",
        "gemini",
        "--response-format",
        response,
        "--prompt-preset",
        "plain-transcript" if response == "plain_text" else "subtitle-lines",
        "--env-file",
        str(env),
        "--language",
        "en",
        "--artifacts",
        str(artifacts),
    ]
    assert main(args) == 0
    assert gemini.call_args.kwargs["model"] == "gemini-4-helium"
    document = load_transcript_chunks(output)
    assert document.language == "en"
    assert [(c.start_sec, c.end_sec, c.text) for c in document.chunks] == [
        (0, 180, "Hello\nWorld"),
        (180, 360, ""),
    ]
    validate_transcript_chunks(
        document,
        duration_sec=360,
        language="en",
        language_explicit=False,
        supported_languages=SUPPORTED_LANGUAGES,
        warn_chunk_sec=180,
        strict=True,
    )
    summary = json.loads((artifacts / "run_summary.json").read_text())
    assert summary["mode"] == "transcribe_only"
    assert summary["cue_count"] is None
    assert summary["alignment_model"] is None
    assert not (artifacts / "alignment.json").exists()
    assert not (artifacts / "ollama.json").exists()
    assert json.loads((artifacts / "token_usage.json").read_text())["api_call_count"] == 2
    assert main(args) == 1
    assert main([*args, "--overwrite"]) == 0
    assert gemini.return_value.transcribe.call_count == 2
    assert json.loads((artifacts / "token_usage.json").read_text())["cache_hit_count"] == 2
    assert load_transcript_chunks(output) == document
    gemini.return_value.transcribe.side_effect = RuntimeError("transcription failed")
    assert main([*args, "--overwrite", "--force-gemini"]) == 1
    assert gemini.return_value.transcribe.call_count == 3
    assert load_transcript_chunks(output) == document
