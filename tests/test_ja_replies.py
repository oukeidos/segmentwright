from dataclasses import replace

import pytest

from segmentwright.resegmentation.integrated import reassess, replies
from segmentwright.resegmentation.ja_runtime import display_rows, engine_info


def conversation(*durations):
    text = "はい え" * len(durations)
    tokens, y = [], []
    for n in range(len(durations)):
        i, t = 4 * n, 4000 * n
        y.append([i, i + 4, i + 3, t, t + 3000, 1])
        tokens.extend(
            [[i, i + 2, t + 100, t + 600, "はい"], [i + 3, i + 4, t + 1800, t + 2600, "え"]]
        )

    def clock(key, form):
        draft, mix = [], []
        for i, j, p, _ in form:
            t = 4000 * (i // 4)
            start = t + 1700 if i % 4 else t
            end = t + (durations[i // 4] if j % 4 else 3000)
            draft.append([i, j, p, start, end])
            mix.append([(end - start) / 1000, start / 1000, end / 1000, 0, 0])
        return dict(draft=draft, mix=mix)

    form = [r[:3] + [r[-1]] for r in y]
    return dict(
        text=text,
        off=0,
        origin=0,
        limit=4000 * len(durations),
        zz=[],
        y=y,
        tokens=tokens,
        vad=[r[2:4] for r in tokens],
        original=dict(form=form, **clock("clip", form)),
    ), clock


def test_existing_turns_are_split_in_source_order_and_exported():
    x, clock = conversation(1000, 1000)
    calls = []

    def recalc(k, form):
        calls.append(form)
        return clock(k, form)

    result = reassess.process({"clip": x}, recalc, lambda k: [], lambda jobs: [])
    assert engine_info()["editor"] == "K+3H+J2"
    assert result["checks"] == 0
    assert result["reviewed"]["path"]["clip"] == x["y"]
    assert result["exchanges"] == [["clip", 0, 3, 4, "split"], ["clip", 4, 7, 8, "split"]]
    assert [len(form) for form in calls] == [3, 4]
    final = result["final"]
    out = reassess.assemble(
        dict(cues=[], limit=x["limit"]),
        x["text"],
        final["path"]["clip"],
        final["draft"]["clip"],
        None,
    )
    assert out["cuts"] == [3, 4, 7] and out["lines"] == []
    assert not any(c["display_marker"] for c in out["cues"])
    assert [row[:3] for row in out["F4"]] == [row[:3] for row in out["clock"]]
    assert [r[0] for r in display_rows(out, x["text"])] == ["はい ", "え", "はい ", "え"]


def test_short_question_does_not_revert_an_earlier_accepted_split():
    x, clock = conversation(1000, 801)
    result = reassess.process({"clip": x}, clock, lambda k: [], lambda jobs: [])
    assert [v[-1] for v in result["exchanges"]] == ["split", "reading"]
    assert result["final"]["path"]["clip"][-1] == x["y"][-1]
    assert len(result["final"]["draft"]["clip"]) == 3


def test_only_marked_lines_with_a_supported_pause_are_candidates():
    x, _ = conversation(1000)
    x["tokens"][1][2] = 1400
    assert list(replies.candidates({"clip": x}, {"clip": x["y"]}))
    for marked, onset in [(0, 1400), (1, 1399)]:
        x["y"][0][-1] = marked
        x["tokens"][1][2] = onset
        assert not list(replies.candidates({"clip": x}, {"clip": x["y"]}))
    x["tokens"].pop()
    assert not list(replies.candidates({"clip": x}, {"clip": x["y"]}))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(shortest=849), "reading"),
        (dict(fastest=13.01), "reading"),
        (dict(lost=1), "coverage"),
        (dict(lead=121), "margins"),
        (dict(linger=241), "margins"),
        (dict(cost=700.01), "gain"),
    ],
)
def test_quality_guards(change, reason):
    before = replies.Exposure(0, 0, 0, 800, 2200, 4, 1000)
    after = replies.Exposure(0, 0, 0, 0, 850, 13, 700)
    assert replies.decision(before, after, 0) == "split"
    assert replies.decision(before, replace(after, **change), 0) == reason
    assert replies.decision(before, replace(after, cost=0), 161) == "neighbors"


def test_reply_progress_counts_accepted_and_rejected_trials():
    data, clock = conversation(1000, 801)
    events = []
    result = reassess.process(
        {"clip": data}, clock, lambda k: [], lambda jobs: [], progress=lambda *v: events.append(v)
    )
    assert [v[-1] for v in result["exchanges"]] == ["split", "reading"]
    assert events == [
        ("joint",),
        ("review",),
        ("replies", 0, 2),
        ("replies", 1, 2),
        ("replies", 2, 2),
    ]
