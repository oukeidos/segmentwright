"""Exercise display limits on synthetic graphs with no models or media."""

import importlib.util
from types import SimpleNamespace

import pytest

from segmentwright.speech_syntax._solver.capacity import (
    DisplayCapacityError,
    ReadingTimeShortfall,
    tail_schedule,
)
from segmentwright.subtitle_spec import Layout

requires_numba = pytest.mark.skipif(
    not importlib.util.find_spec("numba"), reason="The display search needs Numba"
)


def test_reading_shortfall_respects_both_limits_and_strict_mode():
    screens = [(0, 3), (3, 12)]
    limits = dict(min_ms=800, max_ms=1200)
    assert tail_schedule(2000, 12, screens, 133, **limits)[0] == 3
    with pytest.raises(ReadingTimeShortfall) as error:
        tail_schedule(2200, 12, screens, 150, **limits)
    assert error.value.ms_per_char == 133
    with pytest.raises(DisplayCapacityError, match="strict CPS"):
        tail_schedule(2200, 12, screens, 150, strict_cps=True, **limits)
    with pytest.raises(DisplayCapacityError, match="minimum cue duration"):
        tail_schedule(1599, 12, screens, 150, **limits)


def _source(text, duration, *, turns=(), split=(), legal=()):
    n = len(text)
    times = [(i * duration // n, (i + 1) * duration // n) for i in range(n)]
    return SimpleNamespace(
        text=text,
        N=n,
        D=duration,
        T=times,
        voice=[[t] for t in times],
        defend={},
        surface=list(range(n + 1)),
        term=[0] * (n + 1),
        scores={},
        Z={i: dict(g=0, q=0, r=times[i][0]) for i in range(1, n)},
        cut=lambda i: 0,
        hard=set(),
        suspect=set(),
        legal=set(legal) | set(split) | set(turns),
        turns=set(turns),
        split21=set(split),
        events=[],
        obs={},
        flank={},
        join={},
        alternatives={"paths": [(0, ())]},
    )


@requires_numba
def test_timing_kernel_reuses_compiled_code_across_profiles():
    from segmentwright.speech_syntax._solver.screen import solve_screens

    for span in (350, 8100, 650):
        source = _source("AB", 2 * span, split=[1])
        layout = Layout(1, 100, max_lines=1, min_ms=span, max_ms=span)
        path, rate = solve_screens(source, [], layout, [])
        assert rate == 100
        assert path == [(0, 1, 0, span, 0), (1, 2, span, 2 * span, 0)]


@requires_numba
@pytest.mark.parametrize("required", [dict(turns=[2]), dict(split=[2])])
def test_mandatory_break_survives_global_layout_and_timing(required):
    from segmentwright.speech_syntax._solver.fit_timing import fit_timing
    from segmentwright.speech_syntax._solver.screen import solve_screens

    layout = Layout(4, 100, max_lines=1, min_ms=600, max_ms=1200, strict_cps=True)
    source = _source("ABCD", 1200, **required)
    path, rate = solve_screens(source, [], layout, [])
    assert path == [(0, 2, 0, 600, 0), (2, 4, 600, 1200, 0)]
    assert [tuple(t) for t in fit_timing(source, path, rate, layout)] == path
    # Two lines can share the screen when there is room for their dialogue prefixes.
    source = _source("ABCD", 900, **required)
    two_lines = layout._replace(max_lines=2)
    path, rate = solve_screens(source, [], two_lines, [])
    assert len(path) == 1 and path[0][4] == 2


@requires_numba
def test_duration_limits_and_graphemes_apply_to_unbroken_words():
    from segmentwright.speech_syntax._solver.screen import solve_screens

    source = _source("ABCDEFGH", 1200)
    layout = Layout(8, 150, max_lines=1, max_ms=600, strict_cps=True)
    path, rate = solve_screens(source, [], layout, [])
    assert path == [(0, 4, 0, 600, 0), (4, 8, 600, 1200, 0)]
    assert rate == 150
    path, rate = solve_screens(source, [], layout._replace(strict_cps=False), [])
    assert rate == 75 and len(path) == 1

    slow = _source("ABCD", 12000, legal=[1, 2, 3])
    path, _ = solve_screens(slow, [], Layout(8, 100, min_ms=12000, max_ms=12000), [])
    assert path == [(0, 4, 0, 12000, 0)]
    with pytest.raises(DisplayCapacityError, match="grapheme"):
        solve_screens(_source("e\u0301", 1000), [], Layout(1, 100), [])
