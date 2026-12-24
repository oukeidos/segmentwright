"""Exercise display limits on synthetic graphs with no models or media."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import segmentwright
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


@requires_numba
def test_timing_kernel_reuses_compiled_code_across_profiles():
    from segmentwright.speech_syntax._solver.clocks import INF, Plan

    for span in (350, 8100, 650):
        times = [0, span, 2 * span]
        rows = [(0, i, i + 1, 0, times[i], times[i + 1]) for i in range(2)]
        zero = [0, 0, 0]
        plan = Plan(
            times[-1],
            rows,
            times,
            zero,
            zero,
            zero,
            [0, 1],
            [],
            rate=100,
            width=1,
            min_ms=span,
            max_ms=span,
        )
        cost, path = plan.solve(3, INF)
        assert [row[1:3] for row in path] == [[0, span], [span, 2 * span]]
        assert plan.score([0])[0] == cost
        assert plan.solve(0, cost) == (cost, path)


@requires_numba
def test_display_and_syntax_use_the_same_layout(tmp_path):
    # Profile loading is deliberately scoped to a worker's working directory.
    layout = Layout(4, 100, max_lines=1, min_ms=600, max_ms=1200, strict_cps=True)
    manifest = dict(language="en", keys=["1"], layout=layout._asdict())
    (tmp_path / "chunks.json").write_text(json.dumps(manifest))
    root = Path(segmentwright.__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve())],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(root)),
        check=True,
    )


def _screen(text, duration, *, turns=(), split=(), legal=()):
    from segmentwright.speech_syntax._solver import profile
    from segmentwright.speech_syntax._solver.graph import Graph
    from segmentwright.speech_syntax._solver.rebuild import Screen

    n = len(text)
    times = [(i * duration // n, (i + 1) * duration // n) for i in range(n)]
    source = SimpleNamespace(
        w="1",
        text=text,
        N=n,
        D=duration,
        T=times,
        voice=[[t] for t in times],
        defend={},
        surface=list(range(n + 1)),
        term=[0] * (n + 1),
        scores={},
        Z=[dict(g=0, q=0) for _ in text],
        zones=[],
        conflict={},
        cut=lambda i: 0,
        hard=set(),
        suspect=set(),
        legal=set(legal) | set(split),
        turns=set(turns),
        split21=set(split),
    )
    source.graph = Graph(source)
    return Screen(source, profile.profile("1").widths()[0], "A")


def _exercise():
    from segmentwright.speech_syntax._solver import cost_audit, plan, profile, reserve, risks
    from segmentwright.speech_syntax._solver.cue import C
    from segmentwright.speech_syntax._solver.syntax_candidates import cuespan

    for required in (dict(turns=[2]), dict(split=[2])):
        screen = _screen("ABCD", 1200, **required)
        assert screen.dim == "4x1" and set(screen.ids) == {(0, 2, 0), (2, 4, 0)}
        screen.dead30 = reserve.deadlines(screen, "chain")
        engine = plan.newplan(screen, (), screen.active, [])
        cost, route = engine.solve(3, plan.INF)
        cues = plan.path(screen, route)
        assert cues == (C(0, 2, 0, 600), C(2, 4, 600, 1200))
        assert not risks._valid(screen.x, cues, screen.dim)
        assert cuespan("1", screen.x, cues)
        assert not cuespan("1", screen.x, [C(0, 2, 0, 599)])
        assert not cuespan("1", screen.x, [C(0, 2, 0, 1201)])
        assert engine.score([route[0][0]])[0] == cost
        for cue, (idx, *_) in zip(cues, route, strict=True):
            a, z = screen.arr[idx][-2:]
            opts = cost_audit.available(screen.x, cue, a, z, screen.tim, cue.s, False, set())
            assert (cue.s, cue.e) in opts

    profile.layout = profile.layout._replace(max_lines=2)
    assert (0, 4, 2) in _screen("ABCD", 1200, turns=[2]).ids
    profile.layout = Layout(8, 150, max_lines=1, max_ms=600, strict_cps=True)
    word = _screen("ABCDEFGH", 1200)
    assert word.extra_display_points == {4}
    assert set(word.ids) == {(0, 4, 0), (4, 8, 0)}
    profile.layout = profile.layout._replace(strict_cps=False)
    unbroken = _screen("ABCDEFGH", 1200)
    assert not unbroken.extra_display_points
    with pytest.raises(ReadingTimeShortfall) as error:
        reserve.deadlines(unbroken, "chain")
    assert error.value.ms_per_char == 75
    profile.layout = Layout(8, 100, min_ms=12000, max_ms=12000)
    slow = _screen("ABCD", 12000, legal=[1, 2, 3])
    assert (0, 4) in slow.top
    assert reserve.deadlines(slow, "chain")[0] == 0
    profile.layout = Layout(1, 100)
    with pytest.raises(DisplayCapacityError, match="grapheme"):
        _screen("e\u0301", 1000)


if __name__ == "__main__":
    _exercise()
