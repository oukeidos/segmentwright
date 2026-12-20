import json
from dataclasses import replace
from pathlib import Path

import pytest

from segmentwright import pipeline
from segmentwright.cli import build_config, build_parser, main
from segmentwright.config import resolve_segmentation
from segmentwright.resegmentation.ja_runtime import display_rows
from segmentwright.vad.base import VadResult

pytestmark = pytest.mark.usefixtures("isolated_settings")


def config(tmp_path, *flags):
    return build_config(
        build_parser().parse_args([str(tmp_path / "source.wav"), str(tmp_path / "out.srt"), *flags])
    )


@pytest.mark.parametrize(
    ("flags", "mode", "response"),
    [
        ([], "direct", "json_lines"),
        (["--language", "en"], "direct", "json_lines"),
        (["--segmentation", "gemma"], "gemma", "plain_text"),
        (["--segmentation", "resegmentation"], "gemma", "plain_text"),
        (["--segmentation", "direct"], "direct", "json_lines"),
        (["--segmentation", "integrated"], "integrated", "json_lines"),
    ],
)
def test_engine_transcription_defaults(tmp_path, flags, mode, response):
    actual = config(tmp_path, *flags)
    assert actual.segmentation == mode
    assert actual.response_format == response
    assert actual.prompt_preset == (
        "plain-transcript" if response == "plain_text" else "subtitle-lines"
    )
    if mode == "integrated":
        assert not actual.repair


@pytest.mark.parametrize(
    "flags",
    [
        ["--preset", "quality-baseline"],
        ["--preset", "lite-experimental"],
        ["--preset", "auto"],
        ["--segmentation", "auto"],
    ],
)
def test_removed_options(tmp_path, flags):
    with pytest.raises(SystemExit):
        config(tmp_path, *flags)


def test_language_defaults_and_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".segmentwright" / ".env"
    env.parent.mkdir()
    env.write_text(
        "SEGMENTWRIGHT_JA_SEGMENTATION=integrated\nSEGMENTWRIGHT_EN_SEGMENTATION=direct\n"
    )
    assert config(tmp_path).segmentation == "integrated"
    assert config(tmp_path, "--language", "en").segmentation == "direct"
    assert config(tmp_path, "--env-file", str(tmp_path / "empty")).segmentation == "direct"
    cfg = config(tmp_path, "--transcript", "input.json")
    assert resolve_segmentation(replace(cfg, language="en")).segmentation == "direct"
    assert resolve_segmentation(replace(cfg, language="ja")).segmentation == "integrated"
    monkeypatch.setenv("SEGMENTWRIGHT_JA_SEGMENTATION", "direct")
    assert config(tmp_path).segmentation == "direct"
    monkeypatch.setenv("SEGMENTWRIGHT_JA_SEGMENTATION", "auto")
    with pytest.raises(ValueError, match="SEGMENTWRIGHT_JA_SEGMENTATION"):
        config(tmp_path)
    assert config(tmp_path, "--segmentation", "gemma").response_format == "plain_text"
    assert config(tmp_path, "--transcribe-only").response_format == "json_lines"
    assert config(tmp_path, "--language", "en").segmentation == "direct"


@pytest.mark.parametrize(
    "flags",
    [
        ["--language", "en"],
        ["--alignment-model", "nemotron"],
        ["--device", "cpu"],
        ["--ollama-model", "gemma4:12b"],
        ["--ollama-auto-pull"],
        ["--resegmentation-max-retries", "3"],
    ],
)
def test_incompatible_integrated_options_fail_early(tmp_path, flags):
    with pytest.raises(ValueError):
        config(tmp_path, "--segmentation", "integrated", *flags)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_segmentation_defaults_by_source_and_override(tmp_path, monkeypatch, language):
    flags = ["--language", language]
    imported = [*flags, "--transcript", "input.json"]
    assert config(tmp_path, *flags).segmentation == "direct"
    assert config(tmp_path, *imported).segmentation == "gemma"
    setting = f"SEGMENTWRIGHT_{language.upper()}_SEGMENTATION"
    monkeypatch.setenv(setting, "direct")
    assert config(tmp_path, *imported).segmentation == "direct"
    assert config(tmp_path, *imported, "--segmentation", "gemma").segmentation == "gemma"
    monkeypatch.setenv(setting, "gemma")
    assert config(tmp_path, *flags).segmentation == "gemma"
    assert config(tmp_path, *flags, "--segmentation", "direct").segmentation == "direct"


def test_imported_english_bypasses_japanese_default(tmp_path, monkeypatch):
    media = tmp_path / "source.wav"
    media.touch()
    doc = tmp_path / "input.json"
    doc.write_text(
        json.dumps(dict(version=1, language="en", chunks=[dict(start=0, end=1, text="Hello")]))
    )
    monkeypatch.setenv("SEGMENTWRIGHT_JA_SEGMENTATION", "integrated")
    seen = []

    def capture(config, *, reporter, document):
        seen.append((document.language, config.language, config.segmentation))
        return 0

    monkeypatch.setattr(pipeline, "run_pipeline_from_transcript", capture)
    assert main([str(media), str(tmp_path / "out.srt"), "--transcript", str(doc)]) == 0
    assert seen == [("en", "en", "gemma")]


def prediction():
    return dict(
        cuts=[],
        lines=[2],
        clock=[[0, 4, 2, 100, 700]],
        F4=[[0, 4, 2, 100, 700]],
        limit=1000,
        fallback=False,
        cues=[
            dict(
                i=0,
                j=4,
                p=2,
                lines=["はい", "そう"],
                start_ms=100,
                end_ms=700,
                speaker_count=None,
                best_guess=2,
                needs_review=True,
                two_speaker_score=0.51,
            )
        ],
    )


@pytest.mark.parametrize("defect", ["text", "time", "width", "breaks", "lost"])
def test_reject_corrupt_worker_response(defect):
    row = prediction()
    if defect == "text":
        row["cues"][0]["lines"][0] = "いいえ"
    if defect == "time":
        row["clock"][0][-1] = row["cues"][0]["end_ms"] = 300
    if defect == "width":
        row["limit"] = 550
    if defect == "breaks":
        row["lines"] = []
    if defect == "lost":
        row["cues"] = []
    with pytest.raises(ValueError):
        display_rows(row, "はいそう")


@pytest.mark.parametrize(
    ("count", "flags", "rendered", "vote"),
    [
        (None, [], "はい\nそう", None),
        (1, [], "はい\nそう", None),
        (2, [], "- はい\n- そう", None),
        (1, [], "- はい\n- そう", True),
        (2, [], "はい\nそう", False),
        (None, ["--no-speaker-markers"], "はい\nそう", True),
        (2, ["--no-speaker-markers"], "はい\nそう", None),
    ],
)
@pytest.mark.parametrize("short_turn", [False, True])
def test_import_to_srt_and_speaker_sidecar(
    tmp_path: Path, monkeypatch, count, flags, rendered, vote, short_turn
):
    (tmp_path / "source.wav").touch()
    document = tmp_path / "input.json"
    document.write_text(
        json.dumps(
            dict(
                version=1,
                language="ja",
                chunks=[
                    dict(id="empty", start=0, end=1, text=""),
                    *(
                        [
                            dict(id="speech", start=1, end=1.35, text="は\nい"),
                            dict(id="next", start=1.35, end=2, text="そう"),
                        ]
                        if short_turn
                        else [dict(id="speech", start=1, end=2, text="は\nいそう")]
                    ),
                ],
            )
        )
    )
    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda config: None)
    monkeypatch.setattr(pipeline, "normalize_to_wav", lambda src, dst: dst.touch())
    monkeypatch.setattr(pipeline, "extract_wav_segment", lambda source, **kw: None)
    monkeypatch.setattr(pipeline, "probe_duration", lambda *_: 2.0)
    monkeypatch.setattr(pipeline, "run_vad_stage", lambda **kw: VadResult(2.0, [], {}))
    monkeypatch.setattr(pipeline.ja_runtime, "runtime_paths", lambda cfg: {"model_dir": "fake"})

    def run_worker(paths, chunks, log, progress):
        assert len(chunks) == 1 and chunks[0]["text"] == "はいそう"
        assert chunks[0]["offset_ms"] == 1000
        result = prediction()
        if vote is not None:
            result["cues"][0]["display_marker"] = vote
        if count is not None:
            result["cues"][0].update(speaker_count=count, best_guess=count, needs_review=False)
        return {"speech": result}

    monkeypatch.setattr(pipeline.ja_runtime, "run_worker", run_worker)

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected legacy segmentation, alignment, transcription or repair")

    for name in [
        "run_segmentation_stage",
        "run_alignment_stage",
        "run_transcription_stage",
        "repair_onsets",
    ]:
        monkeypatch.setattr(pipeline, name, unexpected)
    args = [
        str(tmp_path / "source.wav"),
        str(tmp_path / "out.srt"),
        "--transcript",
        str(document),
        "--env-file",
        str(tmp_path / ".env"),
        *flags,
    ]
    run = tmp_path / "run"
    if short_turn:
        args.extend(["--artifacts", str(run)])
    (tmp_path / ".env").write_text("SEGMENTWRIGHT_JA_SEGMENTATION=integrated")
    assert main(args) == 0
    assert (tmp_path / "out.srt").read_text() == f"1\n00:00:01,100 --> 00:00:01,700\n{rendered}\n"
    cues = json.loads((tmp_path / "out.speakers.json").read_text())["cues"]
    assert len(cues) == 1
    assert (cues[0]["index"], cues[0]["chunk_id"]) == (1, "speech")
    assert (cues[0]["start_ms"], cues[0]["end_ms"]) == (1100, 1700)
    assert cues[0]["speaker_count"] == count
    assert cues[0]["display_marker"] is (count == 2 if vote is None else vote)
    assert cues[0]["lines"] == ["はい", "そう"]
    assert cues[0]["best_guess"] == (count or 2) and cues[0]["needs_review"] == (count is None)
    if short_turn:
        trace = run / "external_transcript"
        original = json.loads((trace / "input.json").read_text())
        assert original == json.loads(document.read_text())
        report = json.loads((trace / "integrated_merges.json").read_text())
        assert report["original_count"] == 3 and report["effective_count"] == 2
        assert [c["id"] for c in report["merges"][0]["sources"]] == ["speech", "next"]
        del args[-2:]
    (tmp_path / "out.srt").unlink()
    assert main(args) == 1
    assert not (tmp_path / "out.srt").exists()


def test_speech_gap_check_never_changes_display_or_speaker_decision():
    from segmentwright.resegmentation.ja_runtime import flag_timing
    from segmentwright.vad.base import VadSegment

    items = [
        dict(start_ms=0, end_ms=1000, speaker_count=1),
        dict(start_ms=1000, end_ms=2000, speaker_count=2),
        dict(start_ms=3000, end_ms=4000, timing_warning="no_lexical_target"),
    ]
    assert flag_timing(items, [VadSegment(1, 1.4)]) == 2
    assert items[0] == dict(
        start_ms=0, end_ms=1000, speaker_count=1, timing_warning="no_speech_overlap"
    )
    assert items[1] == dict(start_ms=1000, end_ms=2000, speaker_count=2)
    assert items[2]["timing_warning"] == "no_lexical_target"


def test_builtin_transcript_uses_integrated_generation(tmp_path, monkeypatch):
    from shutil import copyfile
    from unittest.mock import Mock

    from segmentwright.gemini import GeminiTranscriptionResult
    from segmentwright.transcript import Transcript

    media = tmp_path / "episode.wav"
    media.write_bytes(b"audio")
    artifacts = tmp_path / "artifacts"
    out = tmp_path / "episode.srt"
    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda _: None)
    monkeypatch.setattr(pipeline, "load_gemini_api_key", lambda _: "mock")
    monkeypatch.setattr(pipeline, "normalize_to_wav", copyfile)
    monkeypatch.setattr(pipeline, "probe_duration", lambda _: 1.0)
    monkeypatch.setattr(pipeline, "run_vad_stage", lambda **kw: VadResult(1.0, [], {}))
    monkeypatch.setattr(pipeline, "split_wav", lambda *args: [media])
    gemini = Mock()
    gemini.return_value.transcribe.return_value = GeminiTranscriptionResult(
        Transcript(["は", "いそう"], json.dumps({"lines": [{"text": "は"}, {"text": "いそう"}]})),
        {},
    )
    monkeypatch.setattr(pipeline, "GeminiTranscriber", gemini)
    monkeypatch.setattr(pipeline.ja_runtime, "runtime_paths", lambda cfg: {"model_dir": "mock"})

    def run_worker(paths, chunks, log, progress):
        assert len(chunks) == 1 and chunks[0]["text"] == "はいそう"
        return {chunks[0]["id"]: prediction()}

    monkeypatch.setattr(pipeline.ja_runtime, "run_worker", run_worker)
    assert (
        main([str(media), str(out), "--segmentation", "integrated", "--artifacts", str(artifacts)])
        == 0
    )
    gemini.return_value.transcribe.assert_called_once()
    assert "はい\nそう" in out.read_text()
    run = json.loads((artifacts / "run_config.json").read_text())
    assert run["segmentation"] == "integrated" and run["requested_segmentation"] == "integrated"
    assert "preset" not in run and "preset_defaults" not in run
    assert run["resegmentation"]["model"] == "ja-integrated"
    assert run["alignment"]["repair"] is False
    assert (tmp_path / "episode.speakers.json").is_file()


def test_speaker_prefix_is_display_only_and_idempotent():
    from segmentwright.srt import SrtCue

    original = SrtCue(1, 4, "あ" * 16 + "\nはい")
    marked = original.with_speaker_markers(2, False)
    assert marked == SrtCue(1, 4, "- " + "あ" * 16 + "\n- はい")
    assert original.with_speaker_markers(2, True) == original
    assert marked.with_speaker_markers(2, False) == marked
    single = SrtCue(0, 1, "うん")
    assert single.with_speaker_markers(2, False) == single
