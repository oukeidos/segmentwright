"""Generated screen graphs. These tests do not load weights or media."""

import importlib.util
from types import SimpleNamespace

import pytest

from segmentwright.subtitle_spec import Layout

pytestmark = pytest.mark.skipif(
    not importlib.util.find_spec("numba"), reason="The layout worker needs Numba"
)


def _source(text="ABCDEF", duration=3200):
    n = len(text)
    times = [(i * duration // n, (i + 1) * duration // n) for i in range(n)]
    return SimpleNamespace(
        N=n,
        D=duration,
        text=text,
        voice=[[span] for span in times],
        T=times,
        events=[],
        flank={},
        join={},
        obs={},
        defend={},
        legal=set(range(1, n)),
        turns=set(),
        split21=set(),
        hard=set(),
        suspect=set(),
        ls=[{}],
        scores={},
        surface=list(range(n + 1)),
        term={p: 0 for p in range(1, n + 1)},
        cut=lambda p: 0,
        Z={i: dict(g=0, q=0, r=times[i][0]) for i in range(1, n)},
        alternatives={"paths": [(0, ())]},
    )


def test_break_charge_is_applied_before_compressing_rows():
    from segmentwright.speech_syntax._solver.screen_graph import screens

    x = _source()
    layout = Layout(4, 100)

    def full(words):
        _, _, _, left, ends, _, _, breaks = next(screens(x, words, layout, []))
        return [breaks[i] for i in range(ends[x.N], ends[x.N + 1]) if left[i] == 0]

    assert full([]) == [3]
    assert full([[0, 4, -1, "root", "NOUN"]]) == [4]


def test_marked_turn_needs_room_for_both_prefixes():
    from segmentwright.speech_syntax._solver.screen import solve_screens

    x = _source(duration=900)
    x.turns = {3}
    path, _ = solve_screens(x, [], Layout(5, 100), [])
    assert len(path) == 1 and path[0][4] == 3
    with pytest.raises(ValueError, match="minimum cue duration"):
        solve_screens(x, [], Layout(4, 100), [])
    x.turns.clear()
    x.split21 = {3}
    path, _ = solve_screens(x, [], Layout(4, 100), [])
    assert path[0][4] == 3


def test_same_window_and_different_positions_required_for_speaker_conflict():
    from segmentwright.speech_syntax._solver.screen_evidence import speaker_pairs

    x = _source()

    def obs(window, speaker, position):
        return dict(src="moss", ambiguous=False, window=window, speaker=speaker, indices=[position])

    x.obs = {1: obs(1, "A", 1), 2: obs(2, "B", 2), 3: obs(1, "B", 1)}
    assert not any(speaker_pairs(x))
    x.obs[4] = obs(1, "B", 3)
    assert speaker_pairs(x).tolist() == [0, 0, 0, 0, 2, 2, 2]


def test_speaker_slot_charged_once_even_with_a_break():
    from segmentwright.speech_syntax._solver.screen_graph import screens

    x = _source()

    def prices(costs):
        _, _, edges, left, ends, *_ = next(screens(x, [], Layout(4, 100), costs))
        return {
            (left[i], p): edges[i, 0]
            for p in range(1, x.N + 1)
            for i in range(ends[p], ends[p + 1])
        }

    base = prices([])
    changed = prices([(2, 3, 123)])
    assert (0, 6) in base
    for (start, end), price in base.items():
        assert changed[start, end] - price == (123 if start < 2 and end > 3 else 0)


def test_relax_only_to_fastest_required_rate_and_obey_strict_cps():
    from segmentwright.speech_syntax._solver.screen import solve_screens

    x = _source(duration=1200)
    layout = Layout(3, 300, max_lines=1)
    path, rate = solve_screens(x, [], layout, [])
    assert rate == 200
    assert path == [(0, 3, 0, 600, 0), (3, 6, 600, 1200, 0)]
    with pytest.raises(ValueError, match="strict CPS"):
        solve_screens(x, [], layout._replace(strict_cps=True), [])


def test_fallback_respects_graphemes_and_layout_limits():
    from segmentwright.speech_syntax._solver.screen import solve_screens

    x = _source("Ab\u0301CD", duration=1800)
    x.legal = set()
    path, _ = solve_screens(x, [], Layout(2, 100, max_lines=1, max_ms=700), [])
    assert all(
        end != 2 and br == 0 and 500 <= stop - start <= 700 and end - left <= 2
        for left, end, start, stop, br in path
    )
    with pytest.raises(ValueError, match="grapheme"):
        solve_screens(x, [], Layout(1, 100), [])


@pytest.mark.parametrize("width,lines,duration", [(3, 1, 2000), (3, 2, 3500), (4, 2, 4200)])
def test_global_dag_cost_equals_exhaustive_clock_search(width, lines, duration):
    import numpy as np

    from segmentwright.speech_syntax._solver.screen import _search
    from segmentwright.speech_syntax._solver.screen_clock import clock_bounds, clocks
    from segmentwright.speech_syntax._solver.screen_evidence import voice_intervals
    from segmentwright.speech_syntax._solver.screen_graph import screens

    x = _source("ABCDE", duration)
    layout = Layout(width, 100, max_lines=lines)
    voice, offsets = voice_intervals(x)
    rate, _, edges, left, ends, meta, reserve, _ = next(screens(x, [], layout, [(2, 2, 321000)]))
    data = edges, left, ends, meta, reserve, duration, layout.max_ms, voice, offsets, rate
    bounds = clock_bounds(*data)
    upper, _, _ = _search(*data, bounds, 1 << 57, True)
    cost, loss, _ = _search(*data, bounds, upper, False)

    def enumerate_costs(pos, prior, short):
        if pos == x.N:
            yield 0, 0
            return
        options = np.empty((12, 3), np.int64)
        for end in range(pos + 1, x.N + 1):
            for i in range(ends[end], ends[end + 1]):
                if left[i] != pos:
                    continue
                n = clocks(
                    edges[i],
                    prior,
                    short,
                    reserve[end],
                    duration,
                    layout.max_ms,
                    options,
                    meta[i],
                    pos,
                    end,
                    voice,
                    offsets,
                    rate,
                )
                offset, future = edges[i, 3:5]
                tail = min(duration, offset + 240, max(offset, future - 120))
                for start, stop, price in options[:n]:
                    debt = max(0, tail - max(stop, offset))
                    for next_cost, next_debt in enumerate_costs(
                        end, stop, int(stop - start < 1000)
                    ):
                        yield next_cost + price, next_debt + debt

    assert (cost, loss) == min(enumerate_costs(0, 0, 0))


def test_strict_cps_fallback_overrides_width_for_custom_windows():
    from segmentwright.speech_syntax._solver.screen import solve_screens

    x = _source("ABCDEF", duration=6000)
    x.legal = set()
    layout = Layout(255, 650, min_ms=1500, max_ms=1799, strict_cps=True)
    path, rate = solve_screens(x, [], layout, [])
    assert len(path) == 3
    assert rate == 650
    for left, right, start, end, _ in path:
        assert right - left == 2
        assert layout.min_ms <= end - start <= layout.max_ms
        assert (right - left) * rate <= end - start
    with pytest.raises(ValueError, match="one character"):
        solve_screens(x, [], layout._replace(ms_per_char=1800), [])


def test_gap_with_no_right_audio_uses_the_next_character_clock():
    from segmentwright.speech_syntax._solver.screen_evidence import speech_boundaries

    x = _source("A+", duration=800)
    x.turns = {1}
    x.Z[1]["r"] = None
    _, starts = speech_boundaries(x, [])
    assert starts[1] == x.T[1][0]


def test_oversize_search_reports_actionable_capacity_error():
    import numpy as np

    from segmentwright.speech_syntax._solver.capacity import DisplayCapacityError
    from segmentwright.speech_syntax._solver.screen import STATE_LIMIT, _expand

    with pytest.raises(DisplayCapacityError, match="shorter timed chunks"):
        _expand(np.zeros((1, 6), dtype=np.int64), STATE_LIMIT)
