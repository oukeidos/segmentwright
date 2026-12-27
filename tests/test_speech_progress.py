"""Exercise live editor progress with synthetic data and isolated model stand-ins."""

import io
import os
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from segmentwright.logging_utils import ConsoleReporter
from segmentwright.speech_syntax import audio, progress, runner, runtime


def _console(tmp_path, chunks=2):
    stream = io.StringIO()
    reporter = ConsoleReporter(verbose=False, artifacts_dir=tmp_path, stream=stream)
    reporter.stage_start("Editor")
    return stream, reporter, runtime.IntegratedProgress(reporter, "Editor", chunks)


def test_editor_reports_jobs_as_they_finish_and_keeps_source_order(tmp_path, monkeypatch):
    stream, reporter, status = _console(tmp_path)
    requests = [dict(id=key, duration_ms=1000, text="Hi") for key in ("a", "b")]
    texts = dict.fromkeys(("1", "2"), "Hi")
    paths = dict(language="en", device="cpu", batch_size="", cohere_host="unused", audio="")
    paths.update(dict.fromkeys(("cohere_lib", "moss_lib", "cohere", "moss", "nemotron"), "."))

    def inputs(root, *args):
        (root / "raw/front").mkdir(parents=True)
        return texts

    monkeypatch.setattr(runner, "_inputs", inputs)
    monkeypatch.setattr(runner, "_limits", lambda *args: {})
    monkeypatch.setattr(runner.text, "punctuation", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner.text, "dependencies", lambda *args, **kwargs: {})
    first_done = Event()
    report = reporter.stage_progress

    def on_chunk(stage, current, total):
        report(stage, current, total)
        first_done.set()

    monkeypatch.setattr(reporter, "stage_progress", on_chunk)
    run = subprocess.run

    def launch(args, **kwargs):
        stage, key = args[4], args[6]
        if stage in ("cohere", "nemotron", "moss", "observe"):
            code = """
import sys
from segmentwright.worker_progress import emit
stage = sys.argv[1]
print("worker log only", flush=True)
emit("unrelated", 0, 2)
if stage == "moss":
    emit("windows", 0, 7)
if stage == "observe":
    emit("checks", 3, 5)
emit(stage, 1, 2)
emit(stage, 2, 2)
"""
            return run([sys.executable, "-B", "-c", code, stage], **kwargs)
        if stage == "syntax":
            if key == "1":
                # Chunk two must be validated and reported before chunk one can finish.
                assert first_done.wait(timeout=5)
            data = dict(t=[[0, 2, int(key), 900, 0]], turn=[], split=[])
            runner._write(kwargs["cwd"] / "result" / f"{key}.json", data)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", launch)
    log = tmp_path / "worker.log"
    result = runner.run(paths, requests, log, status)
    reporter.stage_end("Editor")
    assert list(result) == ["a", "b"]
    assert [row["cues"][0]["start_ms"] for row in result.values()] == [1, 2]
    assert len(reporter.stage_records) == 1
    output = stream.getvalue()
    assert output.count("completed in") == 8
    assert "worker log only" in log.read_text()
    assert "worker log only" not in output and "unrelated" not in output
    if os.name == "posix":
        assert "Cohere speech alignment: 1/2 chunks complete" in output
        assert "Nemotron speaker analysis: 2/2 chunks complete" in output
        assert "MOSS chunk 1/2, windows 0/7" in output
        assert "Cohere chunk 1/2, re-listening to 2 windows" in output
        assert "Cohere re-listening: 2/2 chunks complete" in output
    assert output.index("Horizon Small") < output.index("Cohere re-listening")
    assert output.index("Acoustic timing: 2/2 chunks complete") < output.index(
        "Speaker boundaries: 2/2 chunks complete"
    )
    assert output.index("UDMono") < output.index("Global layout and timing")
    assert "  chunk 1/2\n  chunk 2/2\n" in output


def test_no_completion_for_failed_audio_worker(tmp_path, monkeypatch):
    stream, _, status = _console(tmp_path, chunks=1)
    paths = {"cohere": tmp_path, "cohere_lib": tmp_path}
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=2))
    with pytest.raises(RuntimeError, match="cohere audio worker exited 2"):
        audio.prepare(tmp_path, "ja", paths=paths, progress=status)
    assert "1/8 Cohere speech alignment" in stream.getvalue()
    assert "completed" not in stream.getvalue()
    assert "Nemotron" not in stream.getvalue()


def test_moss_windows_reset_per_chunk_and_throttle_bursts(tmp_path, monkeypatch):
    stream, _, status = _console(tmp_path)
    now = 0.0
    monkeypatch.setattr(progress, "monotonic", lambda: now)
    with progress.phase(status, "moss") as receive:
        receive("checks", 0, 4)
        receive("moss", 1, 3)
        receive("moss", 0, 2)
        for index in range(100):
            receive("windows", index, 100)
        receive("moss", 1, 2)
        receive("moss", 0, 2)
        now += 3
        receive("windows", 3, 7)
        receive("moss", 2, 2)
    output = stream.getvalue()
    assert output.count("windows") == 2
    assert "MOSS chunk 1/2, windows 0/100" in output
    assert "MOSS chunk 2/2, windows 3/7" in output
    assert output.count("MOSS audio analysis:") == 3
    assert "completed in 3.0s" in output


@pytest.mark.parametrize("duration", [None, 0, 15])
def test_overall_speed_uses_wall_time_and_preserves_success(tmp_path, monkeypatch, duration):
    stream, reporter, _ = _console(tmp_path)
    monkeypatch.setattr(ConsoleReporter, "elapsed_sec", property(lambda self: 5.0))
    reporter.source_duration_sec = duration
    reporter.run_success(output_path=tmp_path / "out", artifacts_dir=None, cue_count=1)
    text = stream.getvalue()
    assert ("Overall speed 3.00x realtime" in text) == bool(duration)
    assert text.endswith(f"Success: wrote 1 cue to {tmp_path / 'out'} in 5.0s\n")
