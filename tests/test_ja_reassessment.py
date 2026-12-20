from segmentwright.resegmentation.integrated import reassess as editor
from segmentwright.resegmentation.integrated.decoder import cue
from segmentwright.resegmentation.integrated.refinement import review
from segmentwright.resegmentation.ja_runtime import display_rows


def test_confirm_only_with_unambiguous_support():
    assert editor.assess("ありがとう", "ね", ["とう", "ね"] * 3, False) == "mark"
    assert editor.assess("あ", "い", ["あ", "い"] + ["", ""] * 2, False) is None
    assert editor.assess("あ", "りがとう", ["あ", "ありがとう"] * 3, True) == "undo"
    assert editor.assess("あ", "りがとう", [], True) is None


def test_offscreen_response_and_tail():
    x = dict(
        text="はいそう",
        y=[[0, 4, 0, 4000, 5200, 0]],
        zz=[dict(u=2, gap=3200)],
        tokens=[[0, 2, 100, 800], [2, 4, 4000, 4800]],
    )
    assert list(editor.reassess(x, [[0, 4, 2, 4000, 5200, 1]])) == [
        (0, 4, ["away"], [[0, 2, 0, 0], [2, 4, 0, 0]])
    ]
    x["zz"][0]["gap"] = 2000
    assert list(editor.reassess(x, [[0, 4, 2, 4000, 5200, 1]]))[0][-1] == [[0, 4, 0, 0]]
    x = dict(
        text="ありがとありがと",
        y=[[0, 4, 0, 0, 1200, 0], [4, 8, 0, 1300, 2200, 0]],
        zz=[dict(u=3, gap=220)],
        tokens=[],
    )
    assert list(editor.reassess(x, [[0, 4, 3, 0, 1200, 1], x["y"][1]]))[0][2] == ["echo"]


def test_supported_break_preserved_after_move():
    z = dict(u=2, raw=[dict(turn=True, match=[2, 2])] * 2)
    x = dict(text="そうはいえうん", y=[[0, 5, 2, 0, 1000, 0], [5, 7, 0, 1000, 2000, 0]], zz=[z])
    rows = [[0, 4, 0, 0, 900, 0], [4, 7, 0, 900, 2000, 0]]
    assert list(editor.reassess(x, rows))[0][2] == ["erased"]
    z["raw"].pop()
    assert not list(editor.reassess(x, rows))


def test_model_vote_does_not_replace_mark():
    t = "あ い"
    row = [0, 3, 1, 0, 1000]

    def score(rows):
        assert rows == [row]
        return [dict(cue(t, *row), speaker_count=1, needs_review=False)]

    out = editor.assemble(dict(cues=[], limit=1500), t, [[*row, 1]], [row], score)
    assert display_rows(out, t) == [("あ\n い", 0, 1000)]
    assert out["cues"][0]["display_marker"]
    assert out["cues"][0]["speaker_count"] == 1


def test_infeasible_reedit_falls_back_without_masking_other_errors():
    from segmentwright.resegmentation.integrated.refinement import solve

    def clock(key, form):
        p = [[i, j, wrap, 400 * i, 400 * j] for i, j, wrap, _ in form]
        return dict(draft=p, mix=[[0.4, 0, 0.4, 0, 0]] * len(p))

    form = [[0, 2, 0, 0]]
    orig = dict(form=form, **clock("x", form))
    data = {
        "x": dict(
            text="ええ",
            off=0,
            origin=0,
            limit=800,
            tokens=[],
            vad=[],
            original=orig,
            y=[[0, 2, 0, 0, 800, 0]],
            zz=[],
            mapped=[],
        )
    }
    result = solve(data, {"x": [[0, 1, 0, 0], [1, 2, 0, 0]]}, clock, lambda k: [], {})
    assert result["path"]["x"] == data["x"]["y"]
    assert result["rollback"] == [[("x", 0, 2), "duration"]]


def test_review_flags_only_new_loss_of_voiced_tokens():
    data = {"clip": dict(tokens=[[0, 1, 1000, 1350, "あ"]], vad=[[1000, 1350]])}
    covered = {"clip": [[0, 1, 0, 900, 1400, 0]]}
    early = {"clip": [[0, 1, 0, 0, 500, 0]]}
    assert list(review(data, covered, early)) == [["clip", 0, 1, 1000, 1350, 0, 350]]
    assert not list(review(data, early, covered))
    assert not list(review(data, early, {"clip": [[0, 1, 0, 100, 600, 0]]}))
    data["clip"]["vad"] = []
    assert not list(review(data, covered, early))


def test_review_retry_keeps_unrelated_edits_and_original_k(monkeypatch):
    original = [[0, 2, 1, 0, 800, 1], [2, 4, 3, 800, 1600, 1]]
    data = {"x": dict(y=original, origin=0)}
    verified = {"path": {"x": original}}

    def propose(x, rows):
        assert rows == original
        for i in (0, 2):
            yield i, i + 2, ["echo"], [[i, i + 2, 0, 0]]

    def solve(data, plans, *args):
        path = [[i, j, p, 400 * i, 400 * j, mark] for i, j, p, mark in plans["x"]]
        return dict(path={"x": path}, rollback=[])

    def damage(data, before, after):
        if not after["x"][0][2]:
            yield ["x", 0, 1, 0, 500, 0, 500]

    monkeypatch.setattr(editor, "reassess", propose)
    monkeypatch.setattr(editor, "solve", solve)
    monkeypatch.setattr(editor, "review", damage)
    result, changes, rejected = editor.apply_reviews(data, verified, None, None, {})
    assert result["path"]["x"] == [original[0], [2, 4, 0, 800, 1600, 0]]
    assert changes == [["x", 2, 4, ["echo"]]]
    assert rejected == [["x", 0, 2, ["echo"], "coverage"]]
    assert verified["path"]["x"][1][-1] == 1
