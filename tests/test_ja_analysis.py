"""No weights, user dialogue or GPU required for these boundary tests."""

import pytest

from segmentwright.resegmentation.moss_worker import parse, starts


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, []),
        (1, [0]),
        (24, [0]),
        (24.5, [0, 0.5]),
        (25, [0, 1]),
        (36.5, [0, 12.5]),
        (37, [0, 12, 13]),
    ],
)
def test_window_grid(seconds, expected):
    assert starts(int(seconds * 16000)) == [int(s * 16000) for s in expected]


def test_absolute_windows_filter_broken_edges():
    seg, flags = parse(
        "[0.00][S01]声[0.45][0.40][S02]声[0.9][0.6][S01]声[2]?",
        dict(start_sample=16000, end_sample=32000),
    )
    assert [(s["channel"], s["start_ms"], s["end_ms"]) for s in seg] == [
        ("S01", 1000, 1450),
        ("S02", 1400, 1900),
    ]
    assert flags == ["invalid", "unparsed"]


def test_malformed_or_absent_channel():
    seg, flags = parse("[0][A]text[1]", dict(start_sample=0, end_sample=16000))
    assert not seg and "empty" in flags


def test_isolated_cancellation_before_inference(tmp_path):
    from segmentwright.resegmentation.ja_runtime import run_worker

    log = tmp_path / "log"
    assert run_worker({}, [], log, int) == {}
    with pytest.raises(ValueError, match="continuous"):
        run_worker({"audio": "x"}, [{"source": "a"}, {"source": "b"}], log, int)
    assert not list(tmp_path.iterdir())


def test_reject_duplicate_anchors(tmp_path):
    from segmentwright.resegmentation.ja_runtime import run_worker

    clip = {"id": "clip", "source": "recording"}
    with pytest.raises(ValueError, match="Duplicate"):
        run_worker({"audio": "x"}, [clip, clip], tmp_path / "log", int)


def test_kana_normalization_preserves_source_indices():
    from segmentwright.resegmentation.integrated.correspondence import norm, project

    assert list(norm("？ｶﾞ ん")) == [("が", 1, 3), ("ん", 4, 5)]
    assert project("ええ", ["え"], False) == [None]
    word = project("？ｶﾞ ん", ["がん"], False)[0]
    assert (word["lhs"], word["h"], word["edge"]) == (1, 5, True)
