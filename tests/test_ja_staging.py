"""Synthetic CPU-only checks of the two passes in the Japanese draft worker."""

import io
import wave

import numpy as np
import pytest

from segmentwright.resegmentation import integrated, ja_worker
from segmentwright.resegmentation.integrated import IntegratedEngine


def test_acoustic_staging_round_trip_and_cleanup(tmp_path):
    data = dict(
        text="仮　 名 ",
        samples=8000,
        acoustic=dict(tokens=[[0, 1, 0.123456789, 0.4, "仮"]]),
        co=np.array([[1.5, -0.0], [0.125, -3]], dtype="f2"),
        p=np.arange(16, dtype="f2").reshape(2, 8),
        wave=np.arange(12, dtype="f2").reshape(4, 3),
    )
    path = tmp_path / "audio.npz"
    ja_worker.save_features(path, data)
    with pytest.raises(ValueError, match="Mismatched"):
        ja_worker.load_features(path, data["text"].strip())
    restored = ja_worker.load_features(path, data["text"])
    assert not path.exists()
    for k in ("co", "wave", "p"):
        assert restored[k].shape == data[k].shape
        assert restored[k].dtype == data[k].dtype
        assert restored[k].tobytes() == data[k].tobytes()
    assert restored["acoustic"] == data["acoustic"]
    ja_worker.save_signal(path, restored)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved) == {"meta", "p", "wave"}


def test_draft_worker_finishes_audio_before_text_and_keeps_order(monkeypatch, tmp_path):
    src = tmp_path / "example.wav"
    with wave.open(str(src), "wb") as out:
        out.setparams((1, 2, 16000, 8000, "NONE", ""))
        out.writeframes(bytes(16000))
    calls = []
    texts = ["あい", "♪", "う", "えお"]

    class Front:
        text_worker = None

        def encode(self, pcm, text):
            assert self.text_worker is None
            calls.append(("encode", text))
            return dict(acoustic=dict(tokens=[[0, 1, 0.0, 0.5, text]]))

        def release_audio(self):
            calls.append(("release",))

        def start_text(self, stack):
            if self.text_worker is None:
                calls.append(("load",))
                self.text_worker = True

        def complete(self, data):
            assert self.text_worker
            calls.append(("decode", data["text"]))
            return data

        def speaker(self, pairs):
            raise AssertionError

    class Engine(IntegratedEngine):
        def __init__(self):
            super().__init__(*[tmp_path] * 6)

        def __enter__(self):
            self.front = Front()
            self.decoder = self
            return self

        def predict(self, data, speaker, capture):
            capture(data)
            return {"text": data["text"]}

    chunks = [
        dict(id=str(i), text=t, wav=str(src), source="src", offset_ms=i * 500)
        for i, t in enumerate(texts)
    ]
    monkeypatch.setattr(integrated, "IntegratedEngine", Engine)
    monkeypatch.setattr(integrated, "finish", lambda results, groups: results)
    stream = io.StringIO()
    monkeypatch.setattr(ja_worker.sys, "__stdout__", stream)
    result = ja_worker.predict(dict(paths={}, chunks=chunks), tmp_path)
    assert list(result) == ["0", "1", "2", "3"]
    assert result["1"]["fallback"]
    assert result["2"]["F4"] == [[0, 1, 0, 0, 500]]
    assert calls == [
        ("encode", "あい"),
        ("encode", "う"),
        ("encode", "えお"),
        ("release",),
        ("load",),
        ("decode", "あい"),
        ("decode", "えお"),
    ]
    assert not list(tmp_path.glob("audio-*.npz"))
    assert {p.stem for p in tmp_path.glob("signal-*.npz")} == {"signal-0", "signal-2", "signal-3"}
    assert stream.getvalue().splitlines() == [
        *(f"ja-progress audio {i} 4" for i in range(5)),
        "ja-progress language 0 0",
        "ja-progress draft 0 0",
        "1",
        "2",
        "3",
        "4",
    ]
