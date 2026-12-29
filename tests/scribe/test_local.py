"""Optional runtime isolation, safe routing, and repair regression tests."""

import hashlib
import importlib.abc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from segmentwright.cli import build_parser, main
from segmentwright.scribe.local.pipeline import format_chunks
from segmentwright.scribe.local.runtime import atomic_json, clean_environment, load_installation
from segmentwright.scribe.local.worker_units import in_core, units_from_ids

from .jobs import transcription_job


@pytest.mark.parametrize("args", [["--help"], ["--list-asr"], ["--version"]])
def test_public_cli_never_imports_optional_runtime(tmp_path, args):
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.startswith(("segmentwright.scribe.local", "transformers", "qwen_asr", "nemo")):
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
    assert main(["models", "asr", "doctor", "granite"]) == 1
    assert "segmentwright models asr install granite" in capsys.readouterr().err
    assert not (tmp_path / "missing").exists()


def test_local_config_and_pipeline_do_not_require_cloud_key(tmp_path, monkeypatch):
    import segmentwright.scribe.local.pipeline as local
    import segmentwright.scribe.pipeline as pipeline

    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = transcription_job(source, tmp_path / "out.json", "granite")
    monkeypatch.setattr(
        pipeline, "resolve_openrouter_api_key", lambda _: pytest.fail("cloud key read")
    )
    calls = []
    monkeypatch.setattr(local, "run", lambda config: calls.append(config.preset))
    pipeline.transcribe(config)
    assert calls == ["granite"]
    assert not config.artifacts_dir.exists()


def test_cloud_transcription_with_local_runtime_blocked(tmp_path, monkeypatch):
    from segmentwright.chunking import PlannedChunk
    from segmentwright.scribe.cache import TranscriptCache
    from segmentwright.scribe.pipeline import transcribe_chunks

    from .test_pipeline import FakeTranscriber, make_config

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, *args):
            if fullname.startswith(
                ("segmentwright.scribe.local", "qwen_asr", "transformers", "nemo")
            ):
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


def test_old_profile_is_not_silently_used(tmp_path):
    atomic_json(tmp_path / "active.json", {"profile": "obsolete"})
    with pytest.raises(RuntimeError, match="outdated"):
        load_installation(tmp_path)


def test_lexical_timing_excludes_distant_punctuation_and_silent_interior():
    def decode(ids):
        return "".join({1: "Come", 2: ".", 3: "hel", 4: "lo", 5: ""}[i] for i in ids)

    full, units, error = units_from_ids([1] + [0] * 112 + [2], decode, "en", 0)
    assert full == "Come." and not error
    assert units[0]["end"] == 0.08 and not in_core(units[0], 3, 6)
    _, units, _ = units_from_ids([3] + [0] * 10 + [4], decode, "en", 0)
    assert not in_core(units[0], 0.3, 0.7)
    _, units, _ = units_from_ids([5, 0, 0, 1], decode, "en", 0)
    assert units[0]["start"] == 0.24


def test_granite_format_preserves_chunk_times_and_empty_chunks():
    chunks = [
        {"start": 0, "end": 1, "text": " 本当？ そう。"},
        {"start": 1, "end": 2, "text": ""},
    ]
    formatted = format_chunks({"chunks": chunks})
    assert formatted == [dict(chunks[0], text="本当？ そう。"), chunks[1]]


def test_install_failure_keeps_active_manifest(tmp_path, monkeypatch):
    import segmentwright.scribe.local.runtime as runtime

    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "supported", lambda: None)
    monkeypatch.setattr(runtime.shutil, "which", lambda _: "/fake/uv")
    original = {"profile": "old", "directory": "old-directory"}
    atomic_json(tmp_path / "active.json", original)

    def fail(*args, **kwargs):
        raise RuntimeError("Simulated package installation failure")

    monkeypatch.setattr(runtime, "execute", fail)
    with pytest.raises(RuntimeError, match="Simulated"):
        runtime.install()
    assert json.loads((tmp_path / "active.json").read_text()) == original


def test_partial_coverage_is_not_accepted_as_full_transcript():
    from segmentwright.scribe.local.pipeline import validate_coverage

    with pytest.raises(ValueError, match="complete"):
        validate_coverage([{"start": 0, "end": 2}], 3)
    with pytest.raises(ValueError, match="contiguous"):
        validate_coverage([{"start": 0, "end": 1}, {"start": 2, "end": 3}], 3)
    validate_coverage([{"start": 0, "end": 1}, {"start": 1, "end": 3}], 3)


def test_runtime_collision_rejected_before_writing(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "runtime"))
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    with pytest.raises(ValueError, match="overlap"):
        transcription_job(source, tmp_path / "runtime/out.json", "granite")
    assert not (tmp_path / "runtime").exists()


@pytest.mark.parametrize("language", ["ja", "en", "de"])
def test_local_cache_hit_skips_all_workers(tmp_path, monkeypatch, language):
    import segmentwright.scribe.local.pipeline as local

    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    config = transcription_job(
        source,
        tmp_path / "out.json",
        "granite",
        "--overwrite",
        "--artifacts",
        str(tmp_path / "artifacts"),
        "--cache-dir",
        str(tmp_path / "cache"),
        language=language,
    )
    config.artifacts_dir.mkdir(parents=True)
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(tmp_path / "runtime"))
    monkeypatch.setattr(local, "supported", lambda: None)
    monkeypatch.setattr(local, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(local, "normalize_to_wav", lambda _, p: p.write_bytes(b"normalized"))
    monkeypatch.setattr(local, "probe_duration", lambda _: 2.0)
    installation = {
        "profile": "test",
        "directory": str(tmp_path / "workers"),
        "models": {"vad": {"path": str(tmp_path / "vad"), "repo": "vad", "revision": "rev"}},
    }
    monkeypatch.setattr(local, "load_installation", lambda: installation)

    class VAD:
        def __init__(self, **kwargs):
            pass

        def detect(self, audio):
            from segmentwright.vad import VadResult

            return VadResult(2, [], {})

        def close(self):
            pass

    monkeypatch.setattr(local, "FireRedVadBackend", VAD)
    # Seed a formatted entry from before the raw cache. Affected languages
    # must decode again. Other languages can still use their formatted data.
    key = dict(
        source=hashlib.sha256(b"normalized").hexdigest(),
        language=language,
        profile="test",
        policy=local.POLICY,
    )
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    folder = config.cache_dir / "local_transcripts"
    folder.mkdir(parents=True)
    legacy = dict(id="chunk_1", start=0, end=2, text="old", source="local")
    atomic_json(folder / f"{fingerprint}.json", dict(key=key, chunks=[legacy], audit=[]))
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        assert Path(command[2]).name == "worker_granite.py"
        assert json.loads(Path(command[-2]).read_text())["bounds"] == [[0, 32000]]
        result = {
            "chunks": [dict(legacy, text="7.35. Done.")],
            "audit": [],
        }
        Path(command[-1]).write_text(json.dumps(result))

    monkeypatch.setattr(local, "execute", execute)
    local.run(config)
    assert len(calls) == (0 if language == "de" else 1)
    if calls:
        (raw,) = [json.loads(p.read_text()) for p in folder.glob("*.json") if p.stem != fingerprint]
        assert raw["chunks"][0]["text"] == "7.35. Done."
    monkeypatch.setattr(local, "execute", lambda *a, **k: pytest.fail("worker on cache hit"))
    monkeypatch.setattr(local, "FireRedVadBackend", lambda **k: pytest.fail("VAD on cache hit"))
    local.run(config)
    data = json.loads(config.output_path.read_text())
    metadata = data["metadata"]
    expected = {"ja": "7.35. Done.", "en": "7.35.\nDone.", "de": "old"}
    assert data["chunks"][0]["text"] == expected[language]
    assert metadata["cache_hit"]
    assert "beta" not in metadata
    assert metadata["preset"] == metadata["backend"] == "granite"


def test_local_failure_cleans_temporary_work(tmp_path, monkeypatch):
    from segmentwright import cli, pipeline
    from segmentwright.scribe.local import pipeline as local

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
                "granite",
                "--language",
                "ja",
                "--transcribe-only",
            ]
        )
        == 1
    )
    assert used and not used[0].exists()


def test_ctc_prefix_beam_matches_exhaustive_paths():
    from segmentwright.scribe.local.worker_beam import test

    test()


def test_utf8_and_blank_separated_repeats_are_preserved():
    full, units, error = units_from_ids(
        [1, 0, 2], lambda ids: ("全" if len(ids) == 2 else "\ufffd") if ids else "", "ja", 0
    )
    assert full == "全" and not error and len(units) == 1 and units[0]["start"] == 0
    full, units, error = units_from_ids([1, 1, 0, 1], lambda ids: "あ" * len(ids), "ja", 0)
    assert full == "ああ" and len(units) == 2 and not error


def test_granite_management_and_removed_name(monkeypatch, capsys):
    from segmentwright.scribe.local import runtime

    calls = []
    for action in ("install", "doctor"):
        monkeypatch.setattr(runtime, action, lambda action=action: calls.append(action))
        assert main(["models", "asr", action, "granite"]) == 0
        with pytest.raises(SystemExit) as error:
            main(["models", "asr", action, "granite-qwen"])
        assert error.value.code == 2
    assert calls == ["install", "doctor"]
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["input.wav", "out.json", "--asr", "local"])
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("lang", ["de", "fr", "es", "it", "pt"])
def test_granite_keeps_contractions_and_accents_together(lang):
    from segmentwright.scribe.local.worker_units import join_units

    def decode(ids):
        return "".join({1: "L’", 2: "é", 3: "té", 4: " à", 5: " Köln"}[i] for i in ids)

    full, units, error = units_from_ids([1, 2, 3, 4, 5], decode, lang, 0)
    assert error is None and join_units(units, lang) == full
    assert [u["text"] for u in units] == ["L’été", "à", "Köln"]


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


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (dict(before_raw_cache=True), "fc8bdfe756de7b7acbb7"),
        (dict(before_label_removal=True), "9e62c4810cb21da320a9"),
        (dict(before_cli_removal=True), "239dc1d88eae48932ba0"),
    ],
)
def test_previous_granite_install_still_checks_its_workers(tmp_path, options, expected):
    from segmentwright.scribe.local import runtime

    profile = runtime.profile(**options)
    assert profile == expected
    directory = tmp_path / "installs" / "old"
    python = directory / "granite/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    for name in ("worker_granite.py", "worker_probe.py", "worker_units.py", "worker_beam.py"):
        shutil.copyfile(runtime.PACKAGE / name, directory / name)
    manifest = directory / "manifest.json"
    atomic_json(manifest, dict(profile=profile))
    atomic_json(
        tmp_path / "active.json",
        dict(profile=profile, directory=str(directory), manifest_sha256=runtime.digest(manifest)),
    )
    assert load_installation(tmp_path)["profile"] == profile
    (directory / "worker_units.py").write_text("changed")
    with pytest.raises(RuntimeError, match="integrity"):
        load_installation(tmp_path)
