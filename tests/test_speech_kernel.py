"""Clock proposals for the global layout search, using synthetic acoustic edges."""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    not importlib.util.find_spec("numba"), reason="The layout worker needs Numba"
)


def _options(*, prior=0, limit=550, duration=1050, minimum=500, maximum=7000):
    import numpy as np

    from segmentwright.speech_syntax._solver.screen_clock import clocks

    edge = np.asarray([0, minimum, 0, 1000, duration, 0, 1, 1], dtype=np.int64)
    meta = np.asarray([175, 0, -1, -1, -1], dtype=np.int64)
    voice = np.asarray([[0, 1000]], dtype=np.int64)
    offsets = np.asarray([0, 1], dtype=np.int64)
    options = np.empty((12, 3), dtype=np.int64)
    count = clocks(
        edge, prior, 0, limit, duration, maximum, options, meta, 0, 1, voice, offsets, 175
    )
    return options[:count].tolist()


def test_reserving_time_for_the_last_cue_allows_completion():
    # With 1050 ms for two cues, the first cannot occupy the entire 1000 ms of voice.
    assert any(start == 0 and end == 550 for start, end, _ in _options())
    assert not any(end <= 550 for _, end, _ in _options(limit=1050))


def test_impossible_duration_has_no_clock():
    assert _options(prior=551) == []
    assert _options(maximum=499) == []


def test_clock_candidates_are_distinct_and_deterministic():
    rows = _options(prior=25)
    assert rows == _options(prior=25)
    assert len({(a, b) for a, b, _ in rows}) == len(rows) > 1
    assert all(25 <= start <= end - 500 and end <= 1050 for start, end, _ in rows)
