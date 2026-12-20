"""Offline layout and timing checks without model downloads, audio files or a GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from segmentwright import models
from segmentwright.resegmentation.integrated import IntegratedEngine, decoder, finish
from segmentwright.resegmentation.integrated.decoder import (
    DecoderSettings,
    costs,
    path,
    point_vectorizer,
    post,
    wrap16,
)
from segmentwright.resegmentation.integrated.fusion import slots_order
from segmentwright.resegmentation.integrated.timing import connect, protect
from segmentwright.resegmentation.ja_runtime import display_rows


def test_point_vectorizer_uses_verified_bundle_order(tmp_path, monkeypatch):
    keys = [f"a{i:03}" for i in range(292)] + [f"z{i:03}" for i in range(292)]
    columns = sorted([*keys, "llm.medium"])

    def read(directory, name):
        assert directory == tmp_path
        assert name == "point-vocabulary.json"
        assert name in models.FILES[models.MODEL]
        return json.dumps(columns).encode()

    monkeypatch.setattr(models, "verified_bytes", read)
    vec = point_vectorizer(tmp_path)
    assert vec.feature_names_ == keys
    row = vec.transform([{"z000": 4, "llm.medium": 1, "a291": 2, "unknown": 7}]).toarray()
    assert row.shape == (1, 584)
    assert row.dtype == np.float32
    assert np.flatnonzero(row).tolist() == [291, 292]
    assert row[0, 291:293].tolist() == [2, 4]

    for bad in (columns[:-1], columns[::-1], [keys[1], *columns[1:]], [*keys, "zzz"]):
        columns[:] = bad
        with pytest.raises(ValueError, match="Invalid point classifier vocabulary"):
            point_vectorizer(tmp_path)


def test_verified_decoder_settings(tmp_path, monkeypatch):
    data = dict(screen_log_odds=-1.25, span_cost_scale=3.0, time_weight=2.0, time_credit=0.1)

    def read(directory, name):
        assert directory == tmp_path
        assert name == "decoder-settings.json"
        assert name in models.FILES[models.MODEL]
        return json.dumps(payload).encode()

    monkeypatch.setattr(models, "verified_bytes", read)
    payload = data
    assert DecoderSettings.load(tmp_path) == DecoderSettings(**data)
    for bad in (
        [],
        {},
        dict(data, extra=1.0),
        dict(data, screen_log_odds=float("nan")),
        dict(data, span_cost_scale=0.0),
        dict(data, time_weight=float("inf")),
        dict(data, time_weight=True),
        dict(data, time_credit=-1.0),
    ):
        payload = bad
        with pytest.raises(ValueError, match="Invalid decoder settings"):
            DecoderSettings.load(tmp_path)


def test_decoder_penalties_change_path_and_span_scores():
    scores = np.zeros((3, 3))
    base = np.zeros((3, 65))
    widths = np.zeros((65, 65))
    assert path(scores, base, widths, 1.0)[0] == []
    assert path(scores, base, widths, -1.0)[0] == [1]
    span = np.full_like(base, 4.0)
    assert np.all(costs(base + 1, np.zeros(3), span, 3.0) == 9)


def test_clock_forwards_bundle_parameters(monkeypatch):
    settings = DecoderSettings(-1.25, 3.0, 2.0, 0.1)
    record = dict(start=[0.0, 0.4], end=[0.4, 0.9], limit=1000, x=[{}, {}, {}])
    models = [SimpleNamespace(predict=lambda x: np.ones(len(x)))] * 3

    def decode(utility, line, grid, cost, end, weight, credit, only):
        assert (weight, credit) == (settings.time_weight, settings.time_credit)
        return np.array([[0, 2, 0, 0, 1000]]), 0

    monkeypatch.setattr(decoder.timing, "decode", decode)
    monkeypatch.setattr(decoder.timing, "options", lambda *args: (None, None))
    decoder.clock(record, [], [], np.zeros((1, 91)), [np.zeros((3, 1))] * 3, models, settings)


def test_width_constraints() -> None:
    d, q = np.indices((65, 65))
    hard = np.where((q > 16) | (d - q > 16), -np.inf, 0.0)
    scores = np.zeros((34, 3))
    base = np.zeros((34, 65))
    # Prefer few screens even though the first unconstrained screen is overwide.
    scores[:, 2] = -5
    cuts, lines, fallback = wrap16([], scores, base, hard, 1.0)
    assert fallback
    assert len(cuts) == 1
    assert all(1 <= v <= 16 for v in np.diff(sorted([0, *cuts, *lines, 33])))
    assert wrap16([], scores[:33], base[:33], hard, 1.0) == ([], [16], False)
    assert len(wrap16([], scores, base, hard, -6.0)[0]) == 32


def test_projection_respects_duration_floor_after_rounding() -> None:
    rows = protect([[0, 8, 0, 1, 500], [8, 16, 0, 500, 1000]], 1144)
    assert [r[4] - r[3] for r in rows] == [572, 572]
    assert rows[0][4] == rows[1][3]
    with pytest.raises(ValueError, match="14 CPS"):
        protect(rows, 1143)


def test_connect_clip_offsets_respects_media_groups() -> None:
    result = connect(
        {"a": [[0, 4, 0, 500, 2500]], "b": [[0, 4, 0, 0, 1550]], "c": [[0, 4, 0, 0, 1550]]},
        {"a": ("file1", 0, 2500), "b": ("file1", 2100, 2500), "c": ("file2", 2100, 2500)},
    )
    assert result["a"][0][4] == result["b"][0][3] + 2100
    assert result["c"][0][3] == 0


def test_single_character_uses_token_times(tmp_path) -> None:
    engine = IntegratedEngine(*[tmp_path] * 6)
    engine.front = SimpleNamespace(
        encode=lambda pcm, text: {
            "acoustic": {"tokens": [[0, 1, 0.6, 0.7, "株"], [0, 1, 0.7, 1.2, "式"]]}
        }
    )
    pred = engine.predict(np.zeros(32000, np.int16), "㍿")
    finish({"a": pred}, {"a": ("a", 0)})
    assert display_rows(pred, "㍿") == [("㍿", 600, 1200)]
    assert pred["cues"][0]["speaker_count"] is None


@pytest.mark.parametrize("text", ["…", "？！", "♪" * 18, "？" * 33])
def test_nonlexical_fallback_is_explicit_and_lossless(tmp_path, text) -> None:
    engine = IntegratedEngine(*[tmp_path] * 6)
    pred = engine.predict(np.zeros(48000, np.int16), text)
    finish({"a": pred}, {"a": ("a", 0)})
    assert pred["fallback"]
    assert all(
        c["needs_review"] and c["timing_warning"] == "no_lexical_target" for c in pred["cues"]
    )
    assert "".join(r[0].replace("\n", "") for r in display_rows(pred, text)) == text


def test_untimed_fallback_rejects_insufficient_time(tmp_path) -> None:
    with pytest.raises(ValueError, match="14 CPS"):
        IntegratedEngine(*[tmp_path] * 6).predict(np.zeros(8000, np.int16), "♪" * 8)


def test_slots_invariant_to_channel_permutation() -> None:
    frames = np.zeros((180, 8))
    frames[16:64, 3] = 1
    frames[64:112, 6] = 1
    edge = np.array([[64, 64]])
    other = frames[:, ::-1]
    assert np.array_equal(
        frames[:, slots_order(frames, edge)[0]], other[:, slots_order(other, edge)[0]]
    )


@pytest.mark.parametrize(("prob", "expected"), [(0.1, 1), (0.5, None), (0.9, 2)])
def test_two_line_speaker_review_band(prob, expected) -> None:
    key = "nemo+modern-plain"
    record = dict(start=[0.0, 0.5], end=[0.5, 1.0], text="あえ")
    params = dict(
        features=["nemo", "modern-plain"],
        mean=[0, 0.5],
        scale=[1, 1],
        coef=[0.0, 5.0],
        intercept=0.0,
    )
    lock = dict(chosen=key, thresholds={key: 0.5}, bands={key: 0.1}, params={key: params})
    row = post(record, [[0, 2, 1, 0, 1000]], np.zeros((100, 8)), [prob], lock)[0]
    assert row["speaker_count"] == expected
    assert row["needs_review"] == (expected is None)
    assert row["turn"] == (1 if expected == 2 else None)
    assert row["lines"] == ["あ", "え"]


@pytest.mark.parametrize(
    ("reply", "diagnosis"),
    [
        (b"", "complete header"),
        ((2**48).to_bytes(8, "little"), "response size"),
        ((5).to_bytes(8, "little") + b"ab", "Truncated"),
    ],
)
def test_modern_worker_rejects_bad_frame(reply, diagnosis, monkeypatch):
    import io

    from segmentwright.resegmentation.integrated import worker_io

    proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(reply))
    monkeypatch.setattr(worker_io, "response", lambda proc, name: proc.stdout)
    with pytest.raises(RuntimeError, match=diagnosis):
        worker_io.text_features(proc, "テスト")


def test_syntax_worker_reaped_on_failure(monkeypatch):
    import io

    from segmentwright.resegmentation.integrated import worker_io

    waited = []
    proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b""))
    proc.wait = lambda timeout: waited.append(timeout)
    monkeypatch.setattr(worker_io, "response", lambda proc, name: proc.stdout)
    monkeypatch.setattr(worker_io.subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(RuntimeError, match="Could not initialize"):
        with worker_io.child("python", "syntax_worker.py"):
            pytest.fail("Started a worker without receiving its handshake")
    assert proc.stdin.closed and proc.stdout.closed and waited
