"""Exercise the actual search and layout workers with synthetic model observations."""

import importlib.util
import io
import json
import subprocess
import sys
import wave
from types import SimpleNamespace

import pytest

from segmentwright.speech_syntax import runner
from segmentwright.speech_syntax.worker import Answers


def test_cohere_queries_deduplicate_and_validate(tmp_path, monkeypatch):
    updates = []
    monkeypatch.setattr(
        "segmentwright.speech_syntax.worker.emit", lambda *event: updates.append(event)
    )
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b'["ok"]\n[]\n'))
    cache = Answers(process, tmp_path / "test.wav")
    cut = (20, 430)
    assert cache.ask([cut, cut]) == cache.ask([cut]) == {cut: "ok"}
    assert json.loads(process.stdin.getvalue())[1] == [list(cut)]
    with pytest.raises(ValueError):
        cache.ask([(500, 1300)])
    assert updates == [("checks", 0, 1), ("checks", 1, 2)]


def _silence(path, ms):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(ms * 32))


def test_chunk_outside_recording(tmp_path):
    path = tmp_path / "test.wav"
    _silence(path, 1000)
    request = dict(id="last", offset_ms=500, duration_ms=800, text="Hi")
    with pytest.raises(ValueError, match="outside normalized audio"):
        runner._inputs(tmp_path, path, [request], "en")


@pytest.mark.skipif(
    not importlib.util.find_spec("numba"),
    reason="The layout worker needs Numba",
)
@pytest.mark.parametrize(
    ("language", "sample"),
    [
        ("en", "Bright clouds drift slowly over the hills."),
        ("ja", "春の雲が山の上をゆっくり流れています。"),
    ],
)
def test_search_workers(tmp_path, monkeypatch, language, sample):
    monkeypatch.setenv("CXX", str(tmp_path / "no-compiler"))
    np = pytest.importorskip("numpy")
    path = tmp_path / "test.wav"
    _silence(path, 10000)
    requests = [
        dict(
            id=f"chunk-{i}", text=sample, duration_ms=5000, offset_ms=i * 5000, vad_ms=[[100, 4700]]
        )
        for i in range(2)
    ]

    expected = "cpu" if language == "en" else "cuda"

    def audio(front, lang, paths, *, device, batch_size, progress):
        assert device == expected and batch_size == 2
        assert progress is None
        assert lang == language
        scale = len(sample)
        rows = [
            [i, i + 1, 100 + i * 4400 // scale, 100 + (i + 1) * 4400 // scale, ch]
            for i, ch in enumerate(sample)
            if not ch.isspace()
        ]
        for key in ("1", "2"):
            directory = front / "gpu" / key
            runner._write(directory / "S.align", rows)
            runner._write(directory / "moss.json", [])
            np.save(directory / "activity.npy", np.zeros((500, 8)))

    def punctuation(texts, lang, *, device):
        assert device == expected
        assert lang == language
        scores = {str(i): dict(p=None, inside=False) for i in range(1, len(sample))}
        return {key: dict(text=raw, scores=scores) for key, raw in texts.items()}

    def dependencies(texts, limits, lang, *, device):
        assert device == expected
        assert lang == language
        for key in texts:
            assert (limits[key][0], limits[key][-1]) == (0, len(sample))
        tokens = [[i, i + 1, -1, "root", "NOUN"] for i in range(len(sample))]
        return dict.fromkeys(texts, tokens)

    original_run = subprocess.run

    def worker(command, **kwargs):
        if command[3:5] == ["segmentwright.speech_syntax.worker", "observe"]:
            assert command[-2:] == [expected, "2"]
            if expected == "cpu":
                assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
            command = [
                sys.executable,
                "-B",
                "-c",
                """
from segmentwright.speech_syntax._solver import observe
class Stub:
    def ask(self, cuts):
        return {tuple(cut): "" for cut in cuts}
for key in ("1", "2"):
    observe.hear(key, Stub())
""",
            ]
        completed = original_run(command, **kwargs)
        if command[4:5] == ["syntax"]:
            assert not list(kwargs["cwd"].rglob("*speakers.json"))
            assert not list(kwargs["cwd"].rglob("*.srt"))
        return completed

    monkeypatch.setattr(runner.audio, "prepare", audio)
    monkeypatch.setattr(runner.text, "punctuation", punctuation)
    monkeypatch.setattr(runner.text, "dependencies", dependencies)
    monkeypatch.setattr(runner.subprocess, "run", worker)
    progress = []
    paths = dict(
        language=language, audio=str(path), cohere_host="unused", device=expected, batch_size="2"
    )
    result = runner.run(paths, requests, tmp_path / "solver.log", progress.append)
    assert progress == [1, 2]
    assert result["chunk-0"] == result["chunk-1"]
    cues = result["chunk-0"]["cues"]
    assert "".join(line for cue in cues for line in cue["lines"]) == sample
    assert 0 <= cues[0]["start_ms"] < cues[-1]["end_ms"] <= 5000
    assert all(not cue["display_marker"] for cue in cues)
