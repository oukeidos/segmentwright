"""Synthetic pipeline and overlapping re-listening examples."""

import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from segmentwright.scribe.cohere import recovery
from segmentwright.speech_syntax import relisten, runtime
from segmentwright.srt import SrtCue


def test_runtime_checks_models_without_a_compiler(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        language="en", device="cpu", speech_batch_size=2, firered_vad_model_dir=tmp_path / "vad"
    )
    monkeypatch.setenv("CXX", str(tmp_path / "missing"))
    monkeypatch.setattr(runtime.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(
        "segmentwright.scribe.cohere.runtime.load_installation", lambda device: tmp_path / device
    )
    monkeypatch.setattr(runtime.audio, "runtime_paths", lambda vad: {"vad": vad})
    calls = []
    monkeypatch.setattr(
        runtime.text, "preflight", lambda lang, device, detail: calls.append((lang, device))
    )
    assert runtime.runtime_paths(cfg) == {
        "language": "en",
        "cohere_host": str(tmp_path / "cpu"),
        "device": "cpu",
        "batch_size": "2",
        "vad": str(cfg.firered_vad_model_dir),
    }
    assert calls == [("en", "cpu")]


def test_worker_rejects_duplicate_or_mixed_chunk_ids_before_inference(tmp_path):
    item = {"source": "alpha", "id": "a"}
    assert runtime.run_worker({}, [], tmp_path, None) == {}
    with pytest.raises(ValueError, match="Duplicate"):
        runtime.run_worker({}, [item, item], tmp_path, None)
    with pytest.raises(ValueError, match="single source"):
        runtime.run_worker({}, [item, {"source": "beta", "id": "b"}], tmp_path, None)


def test_worker_passes_paths_and_rejects_a_missing_answer(monkeypatch, tmp_path):
    log = tmp_path / "logs" / "test.log"
    paths = {"language": "ja", "audio": str(tmp_path / "input.wav")}
    requests = [{"source": "alpha", "id": "a"}]
    calls = []

    def run(received, chunks, target, progress):
        assert received == paths and chunks == requests
        assert target == log and target.parent.is_dir()
        progress(len(chunks))
        return {}

    monkeypatch.setitem(sys.modules, "segmentwright.speech_syntax.runner", SimpleNamespace(run=run))
    with pytest.raises(ValueError, match="different chunk identifiers"):
        runtime.run_worker(paths, requests, log, calls.append)
    assert calls == [1]


def test_prediction_preserves_spaces_marks_only_internal_turns():
    data = dict(t=[[0, 8, 0, 500, 4], [8, 16, 550, 1200, 11]], turn=[4, 8], split=[11])
    pred = runtime.prediction(dict(text="- Go nowGo again", duration_ms=1200), "en", data)
    assert pred["clock"] == [[0, 8, 4, 0, 500], [8, 16, 11, 550, 1200]]
    assert pred["cuts"] == [8] and pred["lines"] == [4, 11]
    first, last = pred["cues"]
    assert first["lines"] == ["- Go", " now"] and first["display_marker"]
    assert last["lines"] == ["Go ", "again"] and not last["display_marker"]
    cue = SrtCue(0, 1, "\n".join(first["lines"]))
    assert cue.with_speaker_markers(first["speaker_count"], first["needs_review"]).text == (
        "- Go\n-  now"
    )
    assert last["speaker_count"] is None and last["two_speaker_score"] is None


@pytest.mark.parametrize(
    ("rows", "turn", "split"),
    [
        ([[0, 6, 0, 599, 0]], [], []),
        ([[0, 6, 0, 7001, 0]], [], []),
        ([[0, 6, 7500, 8100, 0]], [], []),
        ([[0, 3, 0, 500, 0], [3, 6, 499, 999, 0]], [], []),
        ([[0, 6, 0, 600, 6]], [], []),
        ([[0, 5, 0, 600, 0]], [], []),
        ([[0, 6, 0, 600, 2]], [3], []),
        ([[0, 6, 0, 600, 2]], [], [4]),
        ([[0, 6, 0, 600, False]], [], []),
    ],
)
def test_prediction_rejects_invalid_layout(rows, turn, split):
    with pytest.raises(ValueError):
        runtime.prediction(
            dict(text="青空時計工房", duration_ms=8000), "ja", dict(t=rows, turn=turn, split=split)
        )


@pytest.mark.parametrize(("language", "width"), [("ja", 16), ("en", 42)])
def test_display_width_counts_only_new_markers(language, width):
    data = dict(t=[[0, width + 1, 0, 3000, width]], turn=[width], split=[])
    req = dict(text="- " + "a" * (width - 1), duration_ms=3000)
    runtime.prediction(req, language, data)
    with pytest.raises(ValueError, match="line"):
        runtime.prediction(dict(req, text="a" * (width + 1)), language, data)


@pytest.mark.parametrize("loop", ["x " * 15, "café cafe\u0301 " * 5])
def test_relisten_keeps_indices_and_selectively_retries(monkeypatch, tmp_path, loop):
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "NONE"))
        wav.writeframes(bytes(3200))
    worker = SimpleNamespace(np=np, repair=recovery.repair)
    calls = []

    def decode(worker, processor, model, audio, language, retry):
        calls.append((retry, list(map(len, audio))))
        words = ["fixed"] if retry else [loop, "short", "long"]
        return [recovery.Transcript(word, True) for word in words]

    monkeypatch.setattr(relisten, "_decode", decode)
    cuts = [[0, 100], [0, 5], [90, 90], [70, 115]]
    assert relisten.request(worker, None, None, "en", str(path), cuts) == [
        "long",
        "fixed",
        "",
        "short",
    ]
    assert calls == [(False, [320, 480, 1600]), (True, [320])]
    with pytest.raises(ValueError, match="integer milliseconds"):
        relisten.request(worker, None, None, "en", str(path), [[0.0, 1]])
