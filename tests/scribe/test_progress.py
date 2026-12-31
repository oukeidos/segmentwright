"""Observe real child-process events with synthetic bounds and no ASR weights."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from segmentwright import worker_progress
from segmentwright.scribe.local.runtime import execute
from segmentwright.scribe.local_dp import transcript_cache
from segmentwright.scribe.progress import TranscriptionProgress


@pytest.mark.skipif(os.name != "posix", reason="worker pipe uses inherited POSIX descriptors")
def test_progress_visible_while_worker_is_still_running(tmp_path, capsys):
    ack = tmp_path / "observed"
    log = tmp_path / "worker.log"
    status = TranscriptionProgress("Test", [[0, 16000], [16000, 16240]])

    def receive(*event):
        status(*event)
        if event == ("batch", 2, 2):
            ack.touch()

    # If the parent waited for exit before reading, the worker could never finish.
    code = """
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from segmentwright.worker_progress import emit
print("raw model log")
fd = int(os.environ["SEGMENTWRIGHT_PROGRESS_FD"])
os.write(fd, b'not an event\\ndecoded 9 3\\n')
emit("unknown", 1, 1)
emit("batch", 2, 2)
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
emit("decoded", 1, 2)
emit("decoded", 2, 2)
emit("retry", 1, 2)
"""
    root = Path(worker_progress.__file__).resolve().parents[1]
    execute(
        [sys.executable, "-I", "-c", code, str(root), str(ack)],
        log=log,
        timeout=10,
        progress=receive,
    )
    out, err = capsys.readouterr()
    assert not out and log.read_text().strip() == "raw model log"
    assert "raw model log" not in err and "unknown" not in err
    assert "transcribing chunks 1-2/2 together" in err
    assert "chunk 1/2 transcribed (0:00.000-0:01.000," in err
    assert "chunk 2/2 transcribed (0:01.000-0:01.015," in err
    assert err.count("transcribed") == 2
    assert "retrying chunk 1/2" in err


def test_single_chunk_and_recovery_do_not_repeat_or_invent_completions(capsys):
    status = TranscriptionProgress("Test", [[0, 16000]])
    status("start", 1, 1)
    status("decoded", 1, 2)
    status("decoded", 2, 1)
    status("decoded", 1, 1)
    status("decoded", 1, 1)
    status("gap", 1, 3)
    status("gap", 2, 3)
    err = capsys.readouterr().err
    assert "transcribing chunk 1/1..." in err
    assert err.count("transcribed") == 1
    assert "checking speech gap 2/3" in err


@pytest.mark.parametrize("preset", ["cohere", "kanaria"])
def test_reuse_before_progress_only_with_matching_settings(tmp_path, preset):
    config = SimpleNamespace(cache_dir=tmp_path, preset=preset, cache_enabled=True)
    old = dict(runtime_profile="previous", language="en", bounds=[[0, 16000]])
    new = dict(old, runtime_profile="current")
    cache, _ = transcript_cache(config, old, "earlier")
    cache.parent.mkdir()
    cache.write_text(json.dumps({"key": old}))
    assert transcript_cache(config, new, "previous") == (cache, old)
    different = dict(new, language="ja")
    assert transcript_cache(config, different, "previous")[1] == different
    config.cache_enabled = False
    current, key = transcript_cache(config, new, "previous")
    assert current != cache and key == new
    current.touch()
    config.cache_enabled = True
    assert transcript_cache(config, new, "previous") == (current, new)
