import runpy
from pathlib import Path

differences = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_ja_trace.py"))[
    "differences"
]


def test_stage_comparison_detects_silent_changes():
    base = {"clock": [[0, 4, 2, 0, 1000, 1]], "rollback": []}
    assert not list(differences({"a": base}, {"a": base}))
    for index in range(6):
        row = base["clock"][0].copy()
        row[index] += 1
        assert list(differences({"a": base}, {"a": dict(base, clock=[row])})) == [
            ("a", "clock[0]")
        ]
    assert list(differences({"a": base}, {"b": base})) == [("a", "missing"), ("b", "extra")]
