"""Synthetic graphs for the Python subtitle timing search."""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    not importlib.util.find_spec("numba"), reason="The layout worker needs Numba"
)


def graph(reserve=False):
    from segmentwright.speech_syntax._solver.clocks import Plan, ReservePlan

    cls = ReservePlan if reserve else Plan
    screens = [(0, 0, 1, 0, 0, 1000), (0, 1, 2, 0, 1000, 1050), (0, 0, 2, 1, 0, 1050)]
    empty = [0, 0, 0]
    return cls(1050, screens, [0, 1000, 1050], empty, empty, empty, [0, 1], [], rate=175, width=8)


def test_reserving_time_for_the_last_cue_allows_completion():
    from segmentwright.speech_syntax._solver.windows import request

    assert not graph().solve(2, 1 << 60)[1]
    fallback = graph(True)
    fallback.reserve_tail([0, 550, 1050])
    cost, path = fallback.solve(2, 1 << 60)
    assert [row[0] for row in path] == [0, 1]
    assert path[0][2] <= path[1][1] <= 550
    assert fallback.score([0, 1])[0] == cost
    assert fallback.solve(0, cost) == (cost, path)
    task = (0, 0, 0, 2, 1, 0, 2, [0, 1], {})
    rows, (used, prepared) = request([fallback], [task], 20)
    assert 0 < used <= prepared
    assert any(row[11] == [2] for row in rows)
    fallback.register([2])
    assert all(not row[11] for row in request([fallback], [task], 20)[0])


def test_invalid_paths_do_not_reach_the_numeric_loops():
    plan = graph(True)
    with pytest.raises(ValueError, match="schedule"):
        plan.reserve_tail([0, 550])
    with pytest.raises(ValueError, match="Disconnected"):
        plan.score([1, 0])
    with pytest.raises(IndexError):
        plan.score([-1])
    with pytest.raises(ValueError):
        plan.score([0, 1, 0, 1])


def test_three_screens_preserve_ties_and_full_timing_trace():
    from segmentwright.speech_syntax._solver.clocks import Plan

    edges = [(0, i, i + 1, 0, i * 1500, (i + 1) * 1500 - 240) for i in range(3)]
    empty = [0] * 4
    plan = Plan(
        4500,
        edges,
        [0, 1500, 3000, 4500],
        empty,
        empty,
        empty,
        [0, 1, 2],
        [[0, 1, 2]],
        rate=100,
        width=32,
    )
    cost, path = plan.solve(3, 1 << 57)
    assert plan.solve(0, cost) == (cost, path)
    assert [entry[0] for entry in path] == [0, 1, 2]
    score = plan.score([0, 1, 2])
    assert score[0] == cost == sum(score[1:4])
    assert score[8:] == [t for row in path for t in row[1:3]]
    assert plan.score([0])[0] == plan.score([0, 1])[0] == cost
