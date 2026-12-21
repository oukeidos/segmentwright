"""Exercise the real worker pipes and console without loading models."""

import io
import sys

import pytest

from segmentwright.logging_utils import ConsoleReporter
from segmentwright.resegmentation import ja_progress, ja_runtime


def console(tmp_path):
    stream = io.StringIO()
    reporter = ConsoleReporter(verbose=False, artifacts_dir=tmp_path, stream=stream)
    reporter.stage_start("Integrated")
    return stream, reporter, ja_progress.IntegratedProgress(reporter, "Integrated", 2)


def test_phase_details_keep_the_single_stage_and_old_chunk_lines(tmp_path, monkeypatch):
    stream, reporter, progress = console(tmp_path)
    clock = iter([1.0, 3.5, 4.0, 7.0, 8.0, 12.0])
    monkeypatch.setattr(ja_progress, "monotonic", lambda: next(clock))
    popen = ja_runtime.subprocess.Popen
    scripts = iter(
        [
            "print('ja-progress audio 0 2'); print('ja-progress audio 2 2'); "
            "print('ja-progress language 0 0'); print('ja-progress text 1 1'); "
            "print('ja-progress draft 0 0'); print(1); print(2)",
            "print('ja-progress windows 0 1'); print('ja-progress windows 1 1')",
            "print('ja-progress checks 0 0'); print('ja-progress replies 0 0')",
        ]
    )

    def start(args, **kwargs):
        code = next(scripts)
        if "segmentwright.resegmentation.editor_worker" in args:
            args[-1].write_text('{"a": {}, "b": {}}')
        return popen([sys.executable, "-c", code], **kwargs)

    monkeypatch.setattr(ja_runtime.subprocess, "Popen", start)
    ja_runtime.run_worker(
        {"audio": "src", "moss_dir": "model", "moss_lib": "lib"},
        [{"source": "src", "id": k} for k in "ab"],
        tmp_path / "worker.log",
        progress,
    )
    reporter.stage_end("Integrated")
    assert len(reporter.stage_records) == 1
    text = stream.getvalue()
    assert text.index("Speech alignment by chunk 2/2") < text.index("Releasing audio models")
    assert text.index("Releasing audio models") < text.index("ModernBERT models loaded 1/1")
    assert "  chunk 1/2\n  chunk 2/2\n" in text
    assert "1/3 Alignment and draft completed in 2.5s" in text
    assert "MOSS windows 0/1\n  MOSS windows 1/1" in text
    assert "2/3 MOSS audio analysis completed in 3.0s" in text
    assert "Kanaria checks skipped (none)" in text
    assert "J2 reply candidates skipped (none)" in text
    assert "3/3 Editing and validation completed in 4.0s" in text
    assert text.endswith("[1] Integrated: ok\n")


def test_worker_noise_cannot_leak_or_move_progress_backwards(tmp_path):
    stream, _, progress = console(tmp_path)
    progress.start("moss")
    for msg in [
        "debug",
        "ja-progress debug 0 1",
        "ja-progress checks 1 2",
        "ja-progress windows -1 4",
        "ja-progress windows 5 4",
        "ja-progress windows 2 4",
        "ja-progress windows 2 4",
        "ja-progress windows 1 4",
        "ja-progress windows 3 5",
        "ja-progress windows 3 4 debug",
        "ja-progress windows 4 4",
    ]:
        progress.receive("moss", msg)
    assert stream.getvalue().splitlines()[2:] == ["  MOSS windows 2/4", "  MOSS windows 4/4"]


def test_worker_failure_does_not_report_success(tmp_path, monkeypatch):
    stream, _, progress = console(tmp_path)
    popen = ja_runtime.subprocess.Popen

    def start(args, **kwargs):
        return popen([sys.executable, "-c", "raise SystemExit(2)"], **kwargs)

    monkeypatch.setattr(ja_runtime.subprocess, "Popen", start)
    with pytest.raises(RuntimeError, match="alignment worker exited 2"):
        ja_runtime.run_worker(
            {"audio": "src", "moss_dir": "model", "moss_lib": "lib"},
            [{"source": "src", "id": "a"}],
            tmp_path / "worker.log",
            progress,
        )
    assert "completed" not in stream.getvalue()
    assert "2/3" not in stream.getvalue()


@pytest.mark.parametrize("duration", [None, 0, 15])
def test_overall_speed_uses_wall_time_and_preserves_success(tmp_path, monkeypatch, duration):
    stream, reporter, _ = console(tmp_path)
    monkeypatch.setattr(ConsoleReporter, "elapsed_sec", property(lambda self: 5.0))
    reporter.source_duration_sec = duration
    reporter.run_success(output_path=tmp_path / "out", artifacts_dir=None, cue_count=1)
    text = stream.getvalue()
    assert ("Overall speed 3.00x realtime" in text) == bool(duration)
    assert text.endswith(f"Success: wrote 1 cue to {tmp_path / 'out'} in 5.0s\n")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptor passing")
def test_nested_progress_never_mixes_with_json_or_worker_log(tmp_path, monkeypatch):
    import os
    import subprocess

    from segmentwright.resegmentation import editor_worker

    actual = subprocess.run
    script = """
import json, os, sys
assert json.load(sys.stdin) == [[[0, 1]]]
with os.fdopen(int(sys.argv[-1]), 'w') as f:
    print('ja-progress checks 1 1', file=f)
print(json.dumps([['ok']]))
"""
    passed = []

    def run(args, **kwargs):
        assert args[1] == "-I"
        assert kwargs["timeout"] == 120
        passed.extend(kwargs["pass_fds"])
        return actual([sys.executable, "-I", "-c", script, args[-1]], **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    with (tmp_path / "progress").open("w+") as pipe:
        monkeypatch.setattr(sys, "__stdout__", pipe)
        assert editor_worker.kanaria(tmp_path, "audio", [[[0, 1]]]) == [["ok"]]
        assert editor_worker.kanaria(tmp_path, "audio", []) == []
        pipe.seek(0)
        assert pipe.read().splitlines() == [
            "ja-progress loading 0 0",
            "ja-progress checks 1 1",
            "ja-progress checks 0 0",
        ]
        assert len(passed) == 1
        with pytest.raises(OSError):
            os.fstat(passed[0])


def test_single_chunk_and_speaker_updates(tmp_path):
    stream, reporter, _ = console(tmp_path)
    progress = ja_progress.IntegratedProgress(reporter, "Integrated", 1)
    progress(1)
    progress.start("editing")
    for n in range(102):
        progress.receive("editing", f"ja-progress speaker {n} 101")
    lines = stream.getvalue().splitlines()
    assert not any(line.startswith("  chunk ") for line in lines)
    assert lines[2].endswith("0/101")
    assert lines[-1].endswith("101/101")
    assert len(lines[2:]) <= 21
