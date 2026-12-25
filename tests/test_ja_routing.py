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
    if "--transcript" not in flags:
        if "--asr" not in flags:
            flags = ("--asr", "gemini", *flags)
        if "--language" not in flags:
            flags = ("--language", "ja", *flags)
    return build_config(
        build_parser().parse_args([str(tmp_path / "source.wav"), str(tmp_path / "out.srt"), *flags])
    )


@pytest.mark.parametrize(
    ("flags", "mode", "response"),
    [
        ([], "speech-syntax", "plain_text"),
        (["--language", "en"], "speech-syntax", "plain_text"),
        (["--segmentation", "speech-syntax"], "speech-syntax", "plain_text"),
        (["--segmentation", "llm"], "llm", "plain_text"),
        (["--segmentation", "keep-lines"], "keep-lines", "json_lines"),
        (["--segmentation", "ja-classic"], "ja-classic", "json_lines"),
        (["--transcribe-only"], None, "json_lines"),
    ],
)
def test_engine_transcription_defaults(tmp_path, flags, mode, response):
    actual = config(tmp_path, *flags)
    assert actual.segmentation == mode
    assert actual.response_format == response
    assert actual.prompt_preset == (
        "plain-transcript" if response == "plain_text" else "subtitle-lines"
    )
    assert actual.repair == (mode not in {"speech-syntax", "ja-classic"})


@pytest.mark.parametrize(
    "flags",
    [
        ["--preset", "quality-baseline"],
        ["--preset", "lite-experimental"],
        ["--preset", "auto"],
        ["--segmentation", "auto"],
        ["--segmentation", "gemma"],
        ["--segmentation", "direct"],
        ["--segmentation", "integrated"],
        ["--segmentation", "resegmentation"],
        ["--integrated-model-dir", "model"],
    ],
)
def test_removed_options(tmp_path, flags):
    with pytest.raises(SystemExit):
        config(tmp_path, *flags)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_no_segmentation_setting_in_file_or_environment(tmp_path, monkeypatch, language):
    def unexpected(*args, **kwargs):
        pytest.fail("Engine selection tried to read an API key file")

    setting = f"SEGMENTWRIGHT_{language.upper()}_SEGMENTATION"
    env = tmp_path / ".segmentwright" / ".env"
    env.parent.mkdir()
    env.write_text(f"{setting}=llm\n")
    monkeypatch.setattr("segmentwright.env.dotenv_values", unexpected)
    assert config(tmp_path, "--language", language).segmentation == "speech-syntax"
    monkeypatch.setenv(setting, "keep-lines")
    assert config(tmp_path, "--language", language).segmentation == "speech-syntax"
    imported = config(tmp_path, "--transcript", "input.json", "--env-file", str(env))
    assert (
        resolve_segmentation(replace(imported, language=language)).segmentation == "speech-syntax"
    )
    assert config(tmp_path, "--segmentation", "llm").segmentation == "llm"
    assert config(tmp_path, "--transcribe-only").segmentation is None


@pytest.mark.parametrize("mode", ["speech-syntax", "ja-classic"])
@pytest.mark.parametrize(
    "flags",
    [
        ["--alignment-model", "nemotron"],
        ["--ollama-model", "gemma4:12b"],
        ["--ollama-auto-pull"],
        ["--resegmentation-max-retries", "3"],
    ],
)
def test_incompatible_editor_options_fail_early(tmp_path, mode, flags):
    with pytest.raises(ValueError):
        config(tmp_path, "--segmentation", mode, *flags)


def test_device_and_batch_policy(tmp_path):
    assert config(tmp_path).device == "cuda"
    assert config(tmp_path, "--device", "auto").device == "cuda"
    default = config(tmp_path, "--asr", "cohere")
    assert default.scribe.device == "cuda"
    changed = resolve_segmentation(replace(default, device="cpu"))
    assert changed.device == changed.scribe.device == "cpu"
    assert config(tmp_path, "--segmentation", "llm").device == "auto"
    cpu = config(tmp_path, "--asr", "cohere", "--device", "cpu", "--speech-batch-size", "2")
    assert cpu.device == cpu.scribe.device == "cpu"
    assert (cpu.speech_batch_size, cpu.scribe.cohere_batch_size) == (2, 1)
    with pytest.raises(ValueError, match="requires CUDA"):
        config(tmp_path, "--segmentation", "ja-classic", "--device", "cpu")
    with pytest.raises(ValueError, match="positive"):
        config(tmp_path, "--speech-batch-size", "0")
    for flags in (
        ["--segmentation", "llm"],
        ["--transcribe-only"],
        ["--segmentation", "ja-classic"],
    ):
        with pytest.raises(ValueError, match="speech-batch-size"):
            config(tmp_path, *flags, "--speech-batch-size", "2")


def test_classic_bundle_override_only_applies_to_classic(tmp_path):
    flags = ["--ja-classic-model-dir", "~/model"]
    classic = config(tmp_path, "--segmentation", "ja-classic", *flags)
    assert classic.integrated_model_dir == tmp_path / "model"
    for args in (
        [],
        ["--segmentation", "llm"],
        ["--segmentation", "keep-lines"],
        ["--transcribe-only"],
    ):
        with pytest.raises(ValueError, match="--ja-classic-model-dir"):
            config(tmp_path, *args, *flags)
    with pytest.raises(ValueError, match="Japanese"):
        config(tmp_path, "--language", "en", "--segmentation", "ja-classic")


@pytest.mark.parametrize("mode", ["speech-syntax", "ja-classic"])
def test_cannot_overwrite_input_with_speaker_metadata(tmp_path, mode):
    source = tmp_path / "source.wav"
    source.touch()
    (tmp_path / "out.speakers.json").symlink_to(source)
    assert config(tmp_path, "--segmentation", mode).speaker_path is None
    run = tmp_path / "run"
    run.mkdir()
    (run / "speakers.json").symlink_to(source)
    with pytest.raises(ValueError, match="Speaker output"):
        config(tmp_path, "--segmentation", mode, "--artifacts", str(run), "--overwrite")


def test_cannot_overwrite_imported_transcript_with_speaker_metadata(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    source = run / "speakers.json"
    source.write_text("saved transcript")
    with pytest.raises(ValueError, match="Speaker output"):
        config(tmp_path, "--transcript", str(source), "--artifacts", str(run), "--overwrite")
    assert source.read_text() == "saved transcript"


def test_speech_syntax_honors_explicit_gemini_options(tmp_path):
    explicit = config(
        tmp_path, "--prompt-preset", "subtitle-lines", "--response-format", "json_lines"
    )
    assert explicit.prompt_preset == "subtitle-lines"
    assert explicit.response_format == "json_lines"


def test_imported_english_uses_default_and_rejects_classic(tmp_path, monkeypatch):
    media = tmp_path / "source.wav"
    media.touch()
    doc = tmp_path / "input.json"
    doc.write_text(
        json.dumps(dict(version=1, language="en", chunks=[dict(start=0, end=1, text="Hello")]))
    )
    seen = []

    def capture(config, *, reporter, document):
        seen.append((document.language, config.language, config.segmentation))
        return 0

    monkeypatch.setattr(pipeline, "run_pipeline_from_transcript", capture)
    args = [str(media), str(tmp_path / "out.srt"), "--transcript", str(doc)]
    assert main(args) == 0
    assert main([*args, "--segmentation", "ja-classic"]) == 1
    assert seen == [("en", "en", "speech-syntax")]


@pytest.mark.parametrize(
    ("metadata", "options", "expected"),
    [
        ({"language": "ja"}, ["--segmentation", "ja-classic"], "ja"),
        ({}, ["--language", "ko"], "ko"),
        ({"language": "ko"}, ["--language", "ko"], "ko"),
        ({"language": "en"}, ["--language", "ko"], None),
        ({}, [], None),
    ],
)
def test_import_resolves_language_before_preflight(
    tmp_path, monkeypatch, metadata, options, expected
):
    media = tmp_path / "source.wav"
    media.touch()
    doc = tmp_path / "input.json"
    chunks = [dict(start=0, end=1, text="")]
    doc.write_text(json.dumps(dict(version=1, chunks=chunks, **metadata)))
    seen = []

    def capture(config, *, reporter, document):
        seen.append(config.language)
        return 0

    monkeypatch.setattr(pipeline, "run_pipeline_from_transcript", capture)
    args = [str(media), str(tmp_path / "out.srt"), "--transcript", str(doc), *options]
    assert main(args) == (1 if expected is None else 0)
    assert seen == ([] if expected is None else [expected])


def test_default_english_editor_uses_chunk_clock_and_word_spaces(tmp_path, monkeypatch):
    from segmentwright.speech_syntax import runtime
    from segmentwright.vad.base import VadSegment

    media = tmp_path / "source.wav"
    media.touch()
    doc = tmp_path / "input.json"
    chunks = [
        dict(id="x", start=2, end=2.2, text="Keep"),
        dict(id="y", start=2.2, end=4.02, text="the\nblue   kite."),
    ]
    doc.write_text(json.dumps(dict(version=1, language="en", chunks=chunks)))
    run = tmp_path / "run"
    out = tmp_path / "out.srt"
    # A tolerated JSON overrun and the final fractional millisecond must not extend playback.
    duration = 4 + 15 / 16_000
    speech = [VadSegment(1.8, 2.9), VadSegment(3.2, 4.1)]

    def predict(paths, requests, log, progress):
        assert paths["language"] == "en"
        assert Path(paths["audio"]).is_absolute()
        (request,) = requests
        assert request["id"] == "x"
        assert request["offset_ms"] == request["duration_ms"] == 2000
        assert request["vad_ms"] == [[0, 900], [1200, 2000]]
        assert request["text"] == "Keep the blue   kite."
        assert Path(request["wav"]).is_absolute()
        progress(1)
        data = dict(t=[[0, len(request["text"]), 150, 1900, 0]], turn=[], split=[])
        return {"x": runtime.prediction(request, paths["language"], data)}

    monkeypatch.setattr(runtime, "runtime_paths", lambda _, **kw: {})
    monkeypatch.setattr(runtime, "run_worker", predict)
    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda _: None)
    monkeypatch.setattr(pipeline, "normalize_to_wav", lambda src, dst: dst.touch())
    monkeypatch.setattr(pipeline, "extract_wav_segment", lambda *args, **kw: None)
    monkeypatch.setattr(pipeline, "probe_duration", lambda *_: duration)
    monkeypatch.setattr(pipeline, "run_vad_stage", lambda **kw: VadResult(duration, speech, {}))
    args = [str(media), str(out), "--transcript", str(doc), "--artifacts", str(run)]
    assert main(args) == 0
    assert out.read_text() == "1\n00:00:02,150 --> 00:00:03,900\nKeep the blue   kite.\n"
    assert json.loads((run / "external_transcript/input.json").read_text())["chunks"] == chunks
    assert (run / "external_transcript/speech-syntax_merges.json").is_file()
    assert (run / "speech-syntax.json").is_file()
    assert not (run / "integrated.json").exists()


@pytest.mark.parametrize("source", ["gemini", "openrouter"])
def test_default_editor_failure_stops_before_paid_asr(tmp_path, monkeypatch, source):
    from unittest.mock import Mock

    from segmentwright.scribe import pipeline as scribe
    from segmentwright.speech_syntax import runtime

    media = tmp_path / "source.wav"
    media.touch()
    check = Mock(side_effect=RuntimeError("Missing speech model"))
    monkeypatch.setattr(runtime, "runtime_paths", check)
    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda _: None)
    monkeypatch.setattr(pipeline.ja_runtime, "runtime_paths", lambda _: pytest.fail("private"))
    monkeypatch.setattr(pipeline, "normalize_to_wav", lambda *a: pytest.fail("late preflight"))
    monkeypatch.setattr(scribe, "transcribe", lambda *_: pytest.fail("unexpected ASR"))
    assert main([str(media), str(tmp_path / "out.srt"), "--asr", source, "--language", "ja"]) == 1
    check.assert_called_once()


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
@pytest.mark.parametrize(
    "engine,short_turn",
    [("speech-syntax", False), ("ja-classic", False), ("ja-classic", True)],
)
def test_import_to_srt_with_optional_speaker_report(
    tmp_path: Path, monkeypatch, capsys, count, flags, rendered, vote, engine, short_turn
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
    editor = pipeline.editor_runtime(config(tmp_path, "--segmentation", engine))
    monkeypatch.setattr(editor, "runtime_paths", lambda cfg, **kw: {"language": cfg.language})

    def run_worker(paths, chunks, log, progress):
        assert len(chunks) == 1 and chunks[0]["text"] == "はいそう"
        assert chunks[0]["offset_ms"] == 1000
        result = prediction()
        if vote is not None:
            result["cues"][0]["display_marker"] = vote
        if count is not None:
            result["cues"][0].update(speaker_count=count, best_guess=count, needs_review=False)
        return {"speech": result}

    monkeypatch.setattr(editor, "run_worker", run_worker)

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
        "--segmentation",
        engine,
        *flags,
    ]
    run = tmp_path / "run"
    out = tmp_path / "out.srt"
    legacy = tmp_path / "out.speakers.json"
    assert main(args) == 0
    expected = f"1\n00:00:01,100 --> 00:00:01,700\n{rendered}\n"
    assert out.read_text() == expected
    assert not legacy.exists() and not (tmp_path / "speakers.json").exists()
    warnings = capsys.readouterr().err
    assert "starting at cue 1" in warnings
    assert "speakers.json" not in warnings
    legacy.write_text("previous diagnostic")
    assert main([*args, "--artifacts", str(run), "--overwrite"]) == 0
    assert str(run / "speakers.json") in capsys.readouterr().err
    assert out.read_text() == expected
    assert legacy.read_text() == "previous diagnostic"
    report = json.loads((run / "speakers.json").read_text())
    assert report["schema"] == "segmentwright.speakers.v1"
    cues = report["cues"]
    assert len(cues) == 1
    assert (cues[0]["index"], cues[0]["chunk_id"]) == (1, "speech")
    assert (cues[0]["start_ms"], cues[0]["end_ms"]) == (1100, 1700)
    assert cues[0]["speaker_count"] == count
    assert cues[0]["display_marker"] is (count == 2 if vote is None else vote)
    assert cues[0]["lines"] == ["はい", "そう"]
    assert cues[0]["timing_warning"] == "no_speech_overlap"
    assert cues[0]["best_guess"] == (count or 2) and cues[0]["needs_review"] == (count is None)
    if short_turn:
        trace = run / "external_transcript"
        original = json.loads((trace / "input.json").read_text())
        assert original == json.loads(document.read_text())
        report = json.loads((trace / "integrated_merges.json").read_text())
        assert report["original_count"] == 3 and report["effective_count"] == 2
        assert [c["id"] for c in report["merges"][0]["sources"]] == ["speech", "next"]
    assert main(args) == 1
    assert out.read_text() == expected
    assert legacy.read_text() == "previous diagnostic"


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


@pytest.mark.parametrize("engine", ["speech-syntax", "ja-classic"])
def test_builtin_transcript_uses_selected_editor(tmp_path, monkeypatch, engine):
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
    raw = "は\nいそう"
    args = [
        str(media),
        str(out),
        "--asr",
        "gemini",
        "--language",
        "ja",
        "--artifacts",
        str(artifacts),
    ]
    if engine == "ja-classic":
        raw = json.dumps({"lines": [{"text": "は"}, {"text": "いそう"}]})
        args.extend(["--segmentation", "ja-classic"])
    gemini.return_value.transcribe.return_value = GeminiTranscriptionResult(
        Transcript(["は", "いそう"], raw), {}
    )
    monkeypatch.setattr(pipeline, "GeminiTranscriber", gemini)
    editor = pipeline.editor_runtime(config(tmp_path, "--segmentation", engine))
    monkeypatch.setattr(editor, "runtime_paths", lambda cfg, **kw: {"language": cfg.language})

    def run_worker(paths, chunks, log, progress):
        assert len(chunks) == 1 and chunks[0]["text"] == "はいそう"
        return {chunks[0]["id"]: prediction()}

    monkeypatch.setattr(editor, "run_worker", run_worker)
    assert main(args) == 0
    gemini.return_value.transcribe.assert_called_once()
    assert "はい\nそう" in out.read_text()
    run = json.loads((artifacts / "run_config.json").read_text())
    assert run["segmentation"] == run["requested_segmentation"] == engine
    assert "preset" not in run and "preset_defaults" not in run
    if engine == "ja-classic":
        assert run["resegmentation"]["model"] == "ja-integrated"
    else:
        assert run["resegmentation"]["model"] == "speech-syntax"
        assert "ja-integrated" not in json.dumps(run)
    assert run["alignment"]["repair"] is False
    assert (artifacts / "speakers.json").is_file()
    assert not (tmp_path / "episode.speakers.json").exists()


def test_speaker_prefix_is_display_only_and_idempotent():
    from segmentwright.srt import SrtCue

    original = SrtCue(1, 4, "あ" * 16 + "\nはい")
    marked = original.with_speaker_markers(2, False)
    assert marked == SrtCue(1, 4, "- " + "あ" * 16 + "\n- はい")
    assert original.with_speaker_markers(2, True) == original
    assert marked.with_speaker_markers(2, False) == marked
    single = SrtCue(0, 1, "うん")
    assert single.with_speaker_markers(2, False) == single
