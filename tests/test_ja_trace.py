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
        assert list(differences({"a": base}, {"a": dict(base, clock=[row])})) == [("a", "clock[0]")]
    assert list(differences({"a": base}, {"b": base})) == [("a", "missing"), ("b", "extra")]


def test_source_and_srt_are_checked_independently():
    import pytest

    audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/audit_ja_output.py"))
    row = [0, 2, 1, 0, 500]
    final = dict(i=0, j=2, p=1, display_marker=True, lines=["あ", "い"], start_ms=0, end_ms=500)
    old = [[*row, 0]]
    edits = dict(
        original=old,
        proposed=old,
        verified=old,
        checked=[],
        kanaria=[],
        review=[],
        tokens=[],
        speech=[],
    )
    chunks = [
        dict(
            chunk_id="a",
            offset_ms=0,
            limit=500,
            cues=[final],
            clock=[row],
            edits=edits,
            cuts=[],
            lines=[1],
        )
    ]
    sidecar = [dict(final, index=1, chunk_id="a")]
    src = [dict(chunk_id="a", lines=["あい"])]
    srt = "1\n00:00:00,000 --> 00:00:00,500\n- あ\n- い\n"
    counts, trace = audit["inspect"](chunks, sidecar, srt, src)
    assert counts["H_marked"] == 1 and trace["a"]["K"] == old
    with pytest.raises(ValueError, match="SRT"):
        audit["inspect"](chunks, sidecar, srt.replace("- ", ""), src)
    with pytest.raises(ValueError, match="Source text"):
        audit["inspect"](chunks, sidecar, srt, [dict(chunk_id="a", lines=["あ い"])])


def test_loss_and_lead_counters_distinguish_k_and_final():
    audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/audit_ja_output.py"))
    chunk = {"edits": {"tokens": [[0, 1, 1000, 1350]], "speech": [[1000, 1350]]}}
    original = [[0, 1, 0, 900, 1400, 0]]
    paths = {"O": original, "K": [[0, 1, 0, 0, 500, 0]], "H": original}
    loss, lead = audit["warnings"](chunk, paths)
    assert loss == {"O": set(), "K": {(0, 1)}, "H": set()}
    assert lead == {"O": set(), "K": {0}, "H": set()}


def test_reply_trace_checks_the_exact_reviewed_turn():
    import pytest

    audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/audit_ja_output.py"))
    old = [[0, 4, 2, 0, 3000, 1]]
    edits = dict(
        original=old, proposed=old, verified=old, reviewed=old, replies=[[0, 2, 4, "split"]]
    )
    chunk = dict(
        edits=edits,
        clock=[[0, 2, 0, 0, 1000], [2, 4, 0, 1800, 3000]],
        cues=[dict(display_marker=False), dict(display_marker=False)],
    )
    paths = audit["stages"](chunk)
    assert paths["H"] == old and paths["J2"] == [[*r, 0] for r in chunk["clock"]]
    edits["replies"][0][-1] = "reading"
    with pytest.raises(ValueError, match="Reply decisions"):
        audit["stages"](chunk)
