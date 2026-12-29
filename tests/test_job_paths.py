"""Check path safety at the CLI boundary, before the pipeline can write anything."""

import json
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from segmentwright import cli
from segmentwright.workdir import exclusive_artifacts

pytestmark = pytest.mark.usefixtures("isolated_settings")


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "cleanup_stale_temp_workdirs", Mock())
    run = Mock()
    monkeypatch.setattr(cli, "run_pipeline", run)
    Path("job").mkdir()
    with wave.open("input.wav", "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(32000))
    chunks = [{"id": "intro", "start": 0, "end": 1, "text": ""}]
    Path("quiet.json").write_text(json.dumps({"version": 1, "language": "en", "chunks": chunks}))
    return run


@pytest.mark.parametrize(
    "reserved", ["chunks/audio_intro.wav", "source.wav", "run_summary.json", "errors.json"]
)
def test_overwrite_protects_inputs_even_from_failure_reports(pipeline, capsys, reserved):
    path = Path("job", reserved)
    path.parent.mkdir(exist_ok=True)
    media, transcript = Path("input.wav"), Path("quiet.json")
    if path.suffix == ".wav":
        media = media.rename(path)
        language = "en"
    else:
        transcript = transcript.rename(path)
        # A language mismatch would cause the pipeline to write failure reports.
        language = "ko"
    original = path.read_bytes()
    args = [str(media), "out.srt", "--transcript", str(transcript), "--language", language]
    args += ["--segmentation", "keep-lines", "--artifacts", "job", "--overwrite"]

    assert cli.main(args) == 1
    error = capsys.readouterr().err
    assert "conflicts" in error and str(path) in error
    pipeline.assert_not_called()
    assert path.read_bytes() == original
    assert not Path("out.srt").exists()


@pytest.mark.parametrize("engine", ["gemini", "cohere"])
@pytest.mark.parametrize("name", ["run_summary.json", "errors.json", "token_usage.json"])
def test_absolute_output_conflicts_with_relative_artifacts(pipeline, capsys, engine, name):
    output = Path("job", name).resolve()
    args = ["input.wav", str(output), "--asr", engine, "--language", "en"]
    args += ["--transcribe-only", "--artifacts", "job"]

    assert cli.main(args) == 1
    error = capsys.readouterr().err
    assert "conflicts" in error and name in error
    pipeline.assert_not_called()
    assert not any(output.parent.iterdir())


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_old_diagnostic_alias_cannot_redirect_writes_to_input(pipeline, capsys, link):
    media = Path("input.wav").resolve()
    original = media.read_bytes()
    chunk = Path("job/chunks/audio_intro.wav")
    chunk.parent.mkdir()
    if link == "symlink":
        chunk.symlink_to(media)
    else:
        chunk.hardlink_to(media)
    args = ["input.wav", "out.srt", "--transcript", "quiet.json", "--artifacts", "job"]

    assert cli.main([*args, "--overwrite"]) == 1
    assert str(chunk) in capsys.readouterr().err
    pipeline.assert_not_called()
    assert chunk.samefile(media) and media.read_bytes() == original


def test_overwrite_rejects_output_hardlinked_to_transcript(pipeline, capsys):
    transcript = Path("quiet.json")
    output = Path("out.srt")
    output.hardlink_to(transcript)
    original = transcript.read_bytes()
    args = ["input.wav", str(output), "--transcript", str(transcript), "--artifacts", "job"]

    assert cli.main([*args, "--overwrite"]) == 1
    error = capsys.readouterr().err
    assert "conflicts" in error and str(transcript) in error
    pipeline.assert_not_called()
    assert output.samefile(transcript) and transcript.read_bytes() == original


@pytest.mark.parametrize("option", ["--env-file", "--prompt-file"])
def test_overwrite_protects_auxiliary_inputs(pipeline, capsys, option):
    source = Path("job/media.json")
    source.write_text("synthetic")
    args = ["input.wav", "out.srt", "--asr", "gemini", "--language", "en", option, str(source)]

    assert cli.main([*args, "--artifacts", "job", "--overwrite"]) == 1
    error = capsys.readouterr().err
    assert "conflicts" in error and str(source) in error
    pipeline.assert_not_called()
    assert source.read_text() == "synthetic"


def test_reuse_asr_transcript_and_save_srt_beside_diagnostics(pipeline):
    transcript = Path("job/asr/transcript_chunks.json").resolve()
    transcript.parent.mkdir()
    Path("quiet.json").rename(transcript)
    args = ["input.wav", "job/sub.srt", "--transcript", str(transcript), "--artifacts", "job"]

    assert cli.main([*args, "--overwrite", "--save-analysis", "job/saved.sw.gz"]) == 0
    pipeline.assert_called_once()


def test_transcribe_only_allows_scribe_transcript_destination(pipeline):
    output = Path("job/asr/transcript_chunks.json").resolve()
    args = ["input.wav", str(output), "--asr", "cohere", "--language", "en"]

    assert cli.main([*args, "--transcribe-only", "--artifacts", "job"]) == 0
    pipeline.assert_called_once()


@pytest.mark.parametrize("render", [False, True])
def test_shared_artifacts_are_locked_even_with_overwrite(pipeline, monkeypatch, capsys, render):
    from segmentwright.speech_syntax import replay

    monkeypatch.setattr(replay, "render_file", pipeline)
    if render:
        Path("saved.gz").touch()
        args = ["render", "saved.gz", "out.srt"]
    else:
        args = ["input.wav", "out.srt", "--transcript", "quiet.json"]
    args += ["--artifacts", "job", "--overwrite"]
    with exclusive_artifacts(Path("job").resolve(), overwrite=False):
        assert cli.main(args) == 1
        assert "Another job" in capsys.readouterr().err
        pipeline.assert_not_called()
    assert cli.main(args) == 0
    pipeline.assert_called_once()
