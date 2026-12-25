"""Check timing replay separately from the subsequent search for better timings."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import segmentwright


@pytest.mark.parametrize("exercise", ["_replay_assignment", "_turn_constraints"])
def test_solver_in_worker(tmp_path, exercise):
    # The worker loads its language manifest at import.
    (tmp_path / "chunks.json").write_text(json.dumps({"language": "es", "keys": ["1"]}))
    root = Path(segmentwright.__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), exercise],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(root)),
        check=True,
    )


def _replay_assignment():
    from segmentwright.speech_syntax._solver import retime_search as search
    from segmentwright.speech_syntax._solver.observations import gz

    original = [[100, 200], [300, 400]]
    earlier = [[50, 150], [300, 400]]
    later = [[150, 250], [300, 400]]

    def offer(name, times):
        return ({"id": name, "range": [0, 1]}, {0: times[0]})

    chunk = SimpleNamespace(g={"M": original})
    state = SimpleNamespace(c=chunk, opts=[offer("selected", later)], holes=[], claims={})
    gz(search.units("1", "A"), {"times": later})
    gz(search.trace("1", "A"), {"shift": {0: "selected"}})
    gz(search.units("1", "S2"), {"times": later, "boundary": 1})

    results = {}

    def result(s, arm, times, moved, active, events, path, score, holes, info, stats):
        results[arm] = (times, moved, [item["id"] for item in active], stats["paths"])
        return {"times": times, "boundary": 1}

    search.setup_events = lambda key: state
    search.sources = search.missing = lambda *args: ([], [])
    search.proposals = lambda *args: ([offer("extra", earlier)], [])
    search.generate = search.narrow = lambda *args: []
    search.p.scoretime = lambda *args: (0,)
    search.result = result

    # Rescoring favors an unselected original option and then the new proposal.
    search.select = lambda s, es, times: ((times[0][0],), (), 1)
    search.work("1")
    assert results["S3R"] == (later, {0: "selected"}, ["selected"], 1)
    assert results["P0"] == (earlier, {0: "extra"}, ["extra"], 3)

    # A tie should preserve the original choice even when it is not first.
    search.select = lambda *args: ((0,), (), 1)
    search.work("1")
    assert results["P0"] == (later, {0: "selected"}, ["selected"], 3)

    # Check the entire reproduced result before optimizing any new proposal.
    results.clear()
    gz(search.units("1", "S2"), {"times": later, "boundary": 2})
    with pytest.raises(RuntimeError, match="replay mismatch"):
        search.work("1")
    assert set(results) == {"S3R"}

    # Equal timestamps alone do not identify which observation moved a character.
    state.opts = [offer("other", later)]
    with pytest.raises(ValueError, match="Missing"):
        search._replay_assignment(state, "1")
    state.opts = [offer("selected", earlier)]
    with pytest.raises(ValueError, match="Missing"):
        search._replay_assignment(state, "1")
    state.opts = [offer("selected", later), offer("selected", later)]
    with pytest.raises(ValueError, match="Ambiguous"):
        search._replay_assignment(state, "1")

    gz(search.units("1", "A"), {"times": original})
    gz(search.trace("1", "A"), {"shift": {}})
    assert search._replay_assignment(state, "1") == (original, {}, [])


def _turn_constraints():
    from segmentwright.speech_syntax._solver import events, ownership_search, phrases
    from segmentwright.speech_syntax._solver.seams import Speech

    chunk = Speech()
    chunk.t = "  azul claro  "
    chunk.vad = [(0, 1400)]
    chunk.ms = 1400
    times = [(100 * i, 100 * (i + 1)) for i in range(len(chunk.t))]
    boundary = chunk.t.index("claro")
    interior = chunk.t.index("u")

    def check(both, *, denied=(), available=None, **changes):
        chunk.Z = range(len(chunk.t)) if available is None else available
        chunk.denied = set(denied)
        event = dict(
            M=True,
            D=True,
            no_side=False,
            both=both,
            a=600,
            h=650,
            b=700,
            members=[],
            pool=[],
            side=[],
            same=[],
            pair=[],
            K={},
            silent=0,
            contrary=False,
            over=False,
            order=[],
        )
        event.update(changes)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(events, "observe", lambda *args: [])
            patch.setattr(events, "sites", lambda *args: [event])
            events.initial(chunk, None, None)
        # The acoustic observation can be outside the local timing window.
        event["points"] = []
        phrases.variants(chunk, event, [], phrases.endpoints(chunk, times), {})
        ownership_search.select(chunk, [event], times, {}, [])
        assert event["both"] == both
        return event

    for blocked in (
        check([interior]),
        check([boundary], denied=[boundary]),
        check([boundary], available=[interior]),
        check([1, len(chunk.t) - 1]),
    ):
        assert not blocked["hard"] and not blocked["skip"][0]
        assert not blocked["alternatives"] and blocked["selected"] is None
    for points in ([boundary], [interior, boundary]):
        turn = check(points)
        assert turn["hard"] and turn["hard_points"] == [boundary]
        assert turn["selected"]["kind"] == "turn"
        assert turn["selected"]["i"] == boundary
    assert not check([boundary], D=False)["hard"]
    assert not check([boundary], no_side=True)["hard"]


if __name__ == "__main__":
    {"_replay_assignment": _replay_assignment, "_turn_constraints": _turn_constraints}[
        sys.argv[1]
    ]()
