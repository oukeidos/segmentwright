"""Haas routing, hard input bounds, cache isolation and offline lifecycle."""

import json
import shutil
import subprocess
import sys
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from segmentwright.cli import main
from segmentwright.scribe.haas.contract import validate_bounds
from segmentwright.scribe.haas.pipeline import validate_texts

from .jobs import transcription_job


def config(tmp_path, *extra):
    source = tmp_path / "audio.wav"
    if not source.exists():
        with wave.open(str(source), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(b"\0\0" * 16000 * 61)
    job = transcription_job(
        source,
        tmp_path / "out.json",
        "haas-ja",
        "--overwrite",
        "--artifacts",
        str(tmp_path / "artifacts"),
        *extra,
    )
    job.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return job


def test_haas_defaults(tmp_path):
    c = config(tmp_path)
    assert (c.target_chunk_sec, c.max_chunk_sec, c.haas_batch_size) == (25, 29.5, 4)


@pytest.mark.parametrize(
    "args",
    [
        ["--language", "en"],
        ["--device", "cpu"],
        ["--max-chunk-sec", "30"],
        ["--target-chunk-sec", "30"],
        ["--haas-batch-size", "0"],
        ["--target-chunk-sec", "nan"],
        ["--max-chunk-sec", "inf"],
    ],
)
def test_reject_invalid_haas_before_execution(tmp_path, args):
    with pytest.raises(ValueError):
        config(tmp_path, *args)


@pytest.mark.parametrize(
    "bounds,total",
    [
        ([[0, 472001]], 472001),
        ([[0, 10], [11, 20]], 20),
        ([[0, 10], [9, 20]], 20),
        ([[0, 10]], 20),
        ([[0, 0]], 0),
        ([[0, 10.0]], 10),
        ([[False, 10]], 10),
    ],
)
def test_worker_contract_rejects_gaps_overlap_excess_and_noninteger(bounds, total):
    with pytest.raises(ValueError):
        validate_bounds(bounds, total)


def test_worker_contract_accepts_exact_cap_and_tail():
    validate_bounds([[0, 472000], [472000, 472001]], 472001)


@pytest.mark.parametrize("texts", [[], [None], "hello", ["one", "two"]])
def test_result_contract(texts):
    with pytest.raises(ValueError):
        validate_texts(texts, 1)


def test_haas_cloud_isolation_and_cache(tmp_path, monkeypatch):
    import segmentwright.scribe.haas.pipeline as hp
    import segmentwright.scribe.pipeline as pipeline
    from segmentwright.vad import VadResult, VadSegment

    c = config(tmp_path, "--no-haas-speaker-split")
    install = {
        "profile": "test",
        "directory": str(tmp_path / "install"),
        "model_path": "unused.nemo",
        "vad_path": "unused-vad",
    }
    monkeypatch.setattr(hp, "load_installation", lambda: install)
    monkeypatch.setattr(hp, "normalize_to_wav", lambda src, dest: shutil.copyfile(src, dest))
    monkeypatch.setattr(pipeline, "resolve_openrouter_api_key", lambda _: pytest.fail("cloud key"))

    class VAD:
        def __init__(self, **kwargs):
            pass

        def detect(self, audio):
            return VadResult(61, [VadSegment(1, 19), VadSegment(21, 39), VadSegment(42, 60)], {})

        def close(self):
            pass

    monkeypatch.setattr(hp, "FireRedVadBackend", VAD)
    calls = []

    def execute(cmd, **kwargs):
        job = json.loads(Path(cmd[-2]).read_text())
        validate_bounds(job["bounds"], 61 * 16000)
        calls.append(job)
        Path(cmd[-1]).write_text(json.dumps({"texts": ["日本語"] * len(job["bounds"])}))

    monkeypatch.setattr(hp, "execute", execute)
    pipeline.transcribe(c)
    pipeline.transcribe(c)
    assert len(calls) == 1
    assert json.loads((c.artifacts_dir / "run_summary.json").read_text())["cache_hit"]
    assert "beta" not in json.loads(c.output_path.read_text())["metadata"]
    pipeline.transcribe(replace(c, haas_batch_size=1))
    assert len(calls) == 2
    install["profile"] = "other-model-runtime"
    pipeline.transcribe(c)
    assert len(calls) == 3
    assert {job["batch_size"] for job in calls} == {1, 4}
    output = json.loads(c.output_path.read_text())
    assert output["chunks"][0]["start"] == 0
    assert output["chunks"][-1]["end"] == 61


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (dict(before_label_removal=True), "ad2e439c713a5cbd1e7e"),
        (dict(before_cli_removal=True), "0aa1bbe01602745f2050"),
        (dict(before_model_source=True), "614cbfc8ba4dbd5ee4f7"),
    ],
)
def test_previous_haas_install_still_checks_its_worker(tmp_path, monkeypatch, options, expected):
    from segmentwright.scribe.haas import runtime

    monkeypatch.setattr(runtime, "root", lambda: tmp_path)
    profile = runtime.profile(**options)
    assert profile == expected
    directory = tmp_path / "installs" / "previous"
    python = directory / "runtime/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    worker = directory / "worker.py"
    shutil.copyfile(runtime.PACKAGE / worker.name, worker)
    identity = dict(profile=profile, directory=str(directory))
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps(dict(**identity, files={worker.name: runtime.digest(worker)})))
    (tmp_path / "active.json").write_text(
        json.dumps(dict(**identity, manifest_sha256=runtime.digest(manifest)))
    )
    assert runtime.load_installation()["profile"] == profile
    worker.write_text("changed")
    with pytest.raises(RuntimeError, match="integrity"):
        runtime.load_installation()


def test_missing_haas_doctor_read_only(tmp_path, monkeypatch, capsys):
    root = tmp_path / "runtime"
    monkeypatch.setenv("SEGMENTWRIGHT_SCRIBE_LOCAL_HOME", str(root))
    assert main(["models", "asr", "doctor", "haas-ja"]) == 1
    assert "models asr install haas-ja" in capsys.readouterr().err
    assert not root.exists()


def test_haas_cli_help_does_not_load_optional_packages():
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, name, *args):
  if name.startswith(("segmentwright.scribe.haas", "nemo", "haas_asr", "triton")):
   raise AssertionError(name)
sys.meta_path.insert(0, Block())
from segmentwright.cli import main
main(["--list-asr"])
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "haas-ja" in result.stdout


def test_speaker_turn_threshold_and_midpoint(tmp_path):
    import numpy as np

    from segmentwright.scribe.haas.speaker import speaker_bounds

    assert config(tmp_path).haas_speaker_split
    assert not config(tmp_path, "--no-haas-speaker-split").haas_speaker_split
    probs = np.zeros((70, 8))
    probs[:20, 0] = 0.85
    probs[21:36, 1] = 0.9
    probs[40:60, 2] = 0.8
    assert speaker_bounds(probs, 11200, [], 400000, 472000)["bounds"] == [[0, 4800], [4800, 11200]]
