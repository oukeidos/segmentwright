"""CLI contracts for speech-syntax settings and reusing a saved analysis."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from segmentwright import cli, subtitle_spec
from segmentwright.config import resolve_segmentation, validate_config

pytestmark = pytest.mark.usefixtures("isolated_settings")


def job(tmp_path, *flags):
    media = tmp_path / "source.wav"
    media.touch()
    args = cli.build_parser().parse_args([str(media), str(tmp_path / "out.srt"), *flags])
    return cli.build_config(args)


LAYOUT = [
    "--max-chars-per-line",
    "28",
    "--max-lines",
    "1",
    "--max-cps",
    "12.5",
    "--strict-cps",
    "--min-cue-duration",
    "0.75",
    "--max-cue-duration",
    "4.125",
]


def test_layout_and_analysis_are_opt_in(tmp_path):
    default = job(tmp_path)
    assert default.max_chars_per_line is default.max_lines is default.max_cps is None
    assert default.min_cue_duration is default.max_cue_duration is default.save_analysis is None
    assert not default.strict_cps
    config = job(tmp_path, "--asr", "cohere", "--save-analysis", "~/saved", *LAYOUT)
    assert config.save_analysis == tmp_path / "saved"
    assert config.max_chars_per_line == 28 and config.max_lines == 1
    assert config.max_cps == 12.5 and config.strict_cps
    assert config.min_cue_duration == 0.75 and config.max_cue_duration == 4.125
    validate_config(config)


@pytest.mark.parametrize("mode", ["keep-lines", "llm", "ja-classic", None])
@pytest.mark.parametrize(
    "flags", [["--strict-cps"], ["--max-lines", "1"], ["--save-analysis", "x"]]
)
def test_layout_requires_speech_syntax(tmp_path, mode, flags):
    selected = ["--segmentation", mode] if mode else ["--transcribe-only"]
    with pytest.raises(ValueError, match=flags[0] + " requires the speech-syntax editor"):
        job(tmp_path, *selected, *flags)


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-chars-per-line", "0"],
        ["--max-lines", "3"],
        ["--max-cps", "nan"],
        ["--min-cue-duration", "0.0005"],
        ["--max-cue-duration", "inf"],
        ["--min-cue-duration", "3", "--max-cue-duration", "2"],
    ],
)
def test_invalid_layout_rejected_before_inference(tmp_path, flags):
    with pytest.raises(ValueError, match=flags[0]):
        job(tmp_path, *flags)


def test_import_defers_layout_until_transcript_language_is_known(tmp_path, monkeypatch):
    (tmp_path / "text.json").touch()
    resolve = Mock(wraps=subtitle_spec.resolve_spec)
    monkeypatch.setattr(subtitle_spec, "resolve_spec", resolve)
    config = job(tmp_path, "--transcript", "~/text.json", "--max-lines", "3")
    validate_config(config)
    resolve.assert_not_called()
    effective = replace(config, language="en")
    with pytest.raises(ValueError, match="--max-lines"):
        resolve_segmentation(effective)
    resolve.assert_called_once_with("en", effective)
    with pytest.raises(ValueError, match="--max-lines"):
        validate_config(replace(effective, language_explicit=True))


def test_analysis_destination_is_protected_even_with_overwrite(tmp_path):
    run = tmp_path / "run"
    (tmp_path / "text.json").touch()
    config = job(tmp_path, "--transcript", "~/text.json", "--artifacts", "~/run", "--overwrite")
    link, alias = tmp_path / "link", tmp_path / "alias"
    link.symlink_to(tmp_path / "absent")
    alias.hardlink_to(config.input_path)
    for destination in (
        config.input_path,
        config.output_path,
        config.transcript_path,
        config.env_file,
        run,
        run / "speakers.json",
        run / "speech-syntax.json",
        run / "external_logs" / "speech-syntax-0.log",
        run / "cache" / "item",
        run / "asr" / "transcript_chunks.json",
        link,
        alias,
    ):
        with pytest.raises(ValueError, match="--save-analysis"):
            validate_config(replace(config, save_analysis=destination))
    validate_config(replace(config, save_analysis=run / "analysis.gz"))
    saved = tmp_path / "saved"
    saved.touch()
    with pytest.raises(ValueError, match="--overwrite"):
        validate_config(replace(config, save_analysis=saved, overwrite=False))
    validate_config(replace(config, save_analysis=saved))


def test_save_without_artifacts_keeps_explicit_path(tmp_path, monkeypatch):
    cleanup = Mock()
    pipeline = Mock()
    monkeypatch.setattr(cli, "cleanup_stale_temp_workdirs", cleanup)
    monkeypatch.setattr(cli, "run_pipeline", pipeline)
    (tmp_path / "source.wav").touch()
    assert cli.main(["~/source.wav", "~/out.srt", "--save-analysis", "~/saved"]) == 0
    config = pipeline.call_args.args[0]
    assert not config.artifacts_explicit
    assert config.save_analysis == tmp_path / "saved"
    assert config.save_analysis in cleanup.call_args.kwargs["protected_paths"]


@pytest.fixture
def replay(tmp_path, monkeypatch):
    (tmp_path / "saved").touch()
    render_file = Mock()
    monkeypatch.setitem(
        sys.modules, "segmentwright.speech_syntax.replay", SimpleNamespace(render_file=render_file)
    )
    monkeypatch.setattr(cli, "build_config", lambda _: pytest.fail("Unexpected media job"))
    return render_file


def test_render_uses_only_saved_analysis_and_output_options(tmp_path, replay):
    argv = ["render", "~/saved", "~/out.srt"]
    assert cli.main(argv) == 0
    assert replay.call_args.args == (tmp_path / "saved", tmp_path / "out.srt")
    default = replay.call_args.kwargs["args"]
    assert default.artifacts is None and default.speaker_markers and not default.strict_cps
    flags = ["--artifacts", "~/run", "--no-speaker-markers", "--verbose", "--overwrite"]
    assert cli.main([*argv, *flags, *LAYOUT]) == 0
    args = replay.call_args.kwargs["args"]
    assert args.verbose and args.overwrite and not args.speaker_markers
    assert args.artifacts == tmp_path / "run"
    assert subtitle_spec.resolve_spec("en", args) == (28, 80, 1, 750, 4125, True)
    with pytest.raises(SystemExit):
        cli.main([*argv, "--asr", "gemini"])


def test_render_reports_failure(tmp_path, replay, capsys):
    replay.side_effect = ValueError("Invalid analysis")
    assert cli.main(["render", "~/saved", "~/out.srt"]) == 1
    assert "segmentwright: Invalid analysis" in capsys.readouterr().err
    assert not (tmp_path / "out.srt").exists()


def test_render_checks_paths_before_replay(tmp_path, replay):
    output = tmp_path / "out.srt"
    output.touch()
    assert cli.main(["render", "~/missing", "~/new.srt"]) == 1
    assert cli.main(["render", "~/saved", "~/out.txt"]) == 1
    assert cli.main(["render", "~/saved", "~/out.srt"]) == 1
    (tmp_path / "alias.srt").hardlink_to(tmp_path / "saved")
    assert cli.main(["render", "~/saved", "~/alias.srt", "--overwrite"]) == 1
    run = tmp_path / "run"
    run.mkdir()
    (run / "speech-syntax.log").hardlink_to(tmp_path / "saved")
    args = ["render", "~/saved", "~/new.srt", "--artifacts", "~/run"]
    assert cli.main(args) == 1
    assert cli.main([*args, "--overwrite"]) == 1
    replay.assert_not_called()


def test_resolved_defaults_and_rate_rounding():
    assert subtitle_spec.resolve_spec("ja") == (16, 100, 2, 500, 7000, False)
    assert subtitle_spec.resolve_spec("ko").ms_per_char == 83
    assert subtitle_spec.resolve_spec("en").widths() == ("42x2",)
    strict = subtitle_spec.resolve_spec("ja", SimpleNamespace(max_cps=12, strict_cps=True))
    assert strict.ms_per_char == 84 and strict.strict_cps


def test_render_rejects_wrong_schema_before_starting_workers(tmp_path, monkeypatch):
    import gzip

    from segmentwright.speech_syntax import replay

    archive = tmp_path / "analysis.gz"
    archive.write_bytes(gzip.compress(b'{"schema":"unrelated"}\n'))
    output = tmp_path / "out.srt"
    output.write_text("previous result")
    monkeypatch.setattr(replay, "check_layout_runtime", lambda: None)
    monkeypatch.setattr(replay, "render_saved", lambda *a: pytest.fail("Unexpected search"))
    assert cli.main(["render", str(archive), str(output), "--overwrite"]) == 1
    assert output.read_text() == "previous result"
