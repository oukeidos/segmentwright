"""Optional runtime isolation, safe routing, and shared formatting."""

import importlib.abc
import os
import subprocess
import sys

import pytest

from segmentwright.cli import build_parser, main
from segmentwright.scribe.local.runtime import clean_environment

from .jobs import transcription_job


@pytest.mark.parametrize("args", [["--help"], ["--list-asr"], ["--version"]])
def test_public_cli_never_imports_optional_runtime(tmp_path, args):
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.startswith(("segmentwright.scribe.local", "transformers", "nemo")):
   raise AssertionError("Optional import on cloud CLI: " + fullname)
sys.meta_path.insert(0, Block())
from segmentwright.cli import main
main(sys.argv[1:])
"""
    env = dict(os.environ, SEGMENTWRIGHT_SCRIBE_LOCAL_HOME=str(tmp_path / "absent"))
    result = subprocess.run(
        [sys.executable, "-c", script, *args], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "absent").exists()


def test_missing_doctor_is_actionable_and_read_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "missing"))
    assert main(["models", "asr", "doctor", "cohere"]) == 1
    assert "segmentwright models asr install cohere" in capsys.readouterr().err
    assert not (tmp_path / "missing").exists()


def test_local_config_and_pipeline_do_not_require_cloud_key(tmp_path, monkeypatch):
    import segmentwright.scribe.cohere.pipeline as local
    import segmentwright.scribe.pipeline as pipeline

    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = transcription_job(source, tmp_path / "out.json", "cohere")
    monkeypatch.setattr(
        pipeline, "resolve_openrouter_api_key", lambda _: pytest.fail("cloud key read")
    )
    calls = []
    monkeypatch.setattr(local, "run", lambda config: calls.append(config.preset))
    pipeline.transcribe(config)
    assert calls == ["cohere"]
    assert not config.artifacts_dir.exists()


def test_cloud_transcription_with_local_runtime_blocked(tmp_path, monkeypatch):
    from segmentwright.chunking import PlannedChunk
    from segmentwright.scribe.cache import TranscriptCache
    from segmentwright.scribe.pipeline import transcribe_chunks

    from .test_pipeline import FakeTranscriber, make_config

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, *args):
            if fullname.startswith(("segmentwright.scribe.local", "transformers", "nemo")):
                raise AssertionError(fullname)

    blocker = Block()
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "uninstalled"))
    config = make_config(tmp_path)
    wav = tmp_path / "chunk.wav"
    wav.write_bytes(b"audio")
    chunk = PlannedChunk(
        "1", "1", "source", 0, 2, 0, 32000, 0, 0, 0, "source_start", None, "source_start", wav
    )
    sys.meta_path.insert(0, blocker)
    try:
        output = transcribe_chunks(
            config=config,
            source_id="source",
            chunks=[chunk],
            cache=TranscriptCache(config.cache_dir),
            transcriber=FakeTranscriber(),
        )
    finally:
        sys.meta_path.remove(blocker)
    assert output[0]["text"] == "hello"
    assert not (tmp_path / "uninstalled").exists()


def test_workers_receive_no_cloud_keys_or_python_overlay(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")
    monkeypatch.setenv("PYTHONPATH", "/unrelated/site-packages")
    monkeypatch.setenv("PYTHONHOME", "/unrelated/python")
    env = clean_environment()
    assert not {"OPENROUTER_API_KEY", "PYTHONPATH", "PYTHONHOME"} & env.keys()
    assert env["HF_HUB_OFFLINE"] == "1"


def test_runtime_collision_rejected_before_writing(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "runtime"))
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    with pytest.raises(ValueError, match="overlap"):
        transcription_job(source, tmp_path / "runtime/out.json", "cohere")
    assert not (tmp_path / "runtime").exists()


def test_local_failure_cleans_temporary_work(tmp_path, monkeypatch):
    from segmentwright import cli, pipeline
    from segmentwright.scribe.cohere import pipeline as local

    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    used = []

    def fail(config):
        used.append(config.artifacts_dir)
        (config.artifacts_dir / "audio.wav").write_bytes(b"audio")
        raise RuntimeError("Simulated worker failure")

    monkeypatch.setattr(cli, "cleanup_stale_temp_workdirs", lambda **kwargs: [])
    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda _: None)
    monkeypatch.setattr(local, "run", fail)
    assert (
        main(
            [
                str(source),
                str(tmp_path / "out.json"),
                "--asr",
                "cohere",
                "--language",
                "ja",
                "--transcribe-only",
            ]
        )
        == 1
    )
    assert used and not used[0].exists()


def test_cohere_management_and_invalid_preset(monkeypatch, capsys):
    from segmentwright.scribe.cohere import runtime

    calls = []
    for action in ("install", "doctor"):
        monkeypatch.setattr(runtime, action, lambda action=action: calls.append(action))
        assert main(["models", "asr", action, "cohere"]) == 0
    assert calls == ["install", "doctor"]
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["input.wav", "out.json", "--asr", "local"])
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(
    "language,text",
    [
        ("de", "Wert 3.14. Ende."),
        ("fr", "Un\u00a0! Deux.\u00a0Voilà."),
        ("ko", "하나.  둘. 셋."),
        ("zh", "测试。OK？ OK! 3.2。"),
    ],
)
def test_local_format_does_not_introduce_or_remove_spaces(language, text):
    from segmentwright.languages import join_text
    from segmentwright.scribe.local_dp import clean

    assert join_text(clean(text, language).splitlines(), language) == text


def test_all_local_profiles_preserve_source_separators():
    from segmentwright.languages import LANGUAGES, join_text
    from segmentwright.scribe.local_dp import clean, transcript_chunks

    for language in LANGUAGES:
        for text in (
            "7.35. Finish!",
            "E.U. policy",
            'Done?" Wait.',
            "A.  B.",
            "A.\tB.",
            "A.\u00a0B.",
            "東京。 Hello!",
            "日本語。次です。",
            "What?! Yes.",
        ):
            line = transcript_chunks([[0, 16000]], [text], "local", language=language)[0]["text"]
            assert join_text(line.splitlines(), language) == text
            assert clean(line, language) == line
            assert "7.\n35" not in line and "E.\nU" not in line
    assert clean("Go. Stop.", "en") == "Go.\nStop."
    assert clean("行こう。次へ。", "ja") == "行こう。\n次へ。"
