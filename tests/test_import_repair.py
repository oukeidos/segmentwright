import json

import pytest

from segmentwright.resegmentation.import_repair import repair_import
from segmentwright.transcript_chunks import TranscriptChunksError, load_transcript_chunks


def document(tmp_path, rows, language="ja"):
    path = tmp_path / "input.json"
    chunks = [dict(id=str(i), start=a, end=b, text=t) for i, (a, b, t) in enumerate(rows)]
    path.write_text(json.dumps(dict(version=1, language=language, chunks=chunks)))
    return load_transcript_chunks(path)


def test_haas_short_answer_joins_shorter_feasible_neighbor(tmp_path):
    rows = [(0, 12.805, "あ" * 35), (12.805, 13.155, "はい"), (13.155, 20.875, "い" * 37)]
    doc = document(tmp_path, rows)
    out, joins = repair_import(doc, 20.875)
    assert out.chunks[0] is doc.chunks[0]
    assert out.chunks[1].start_sec == 12.805 and out.chunks[1].end_sec == 20.875
    assert out.chunks[1].text == "はい\n" + "い" * 37
    assert [(s["id"], s["infeasible"]) for s in joins[0]["sources"]] == [("1", True), ("2", False)]
    assert doc.chunks[1].text == "はい" and doc.raw == json.loads(doc.path.read_text())


def test_dense_chunk_preserves_original_boundaries_and_normalized_text(tmp_path):
    doc = document(tmp_path, [(0, 1, "一"), (1, 1.5, " 1234\n5678 "), (1.5, 2.5, "12345678901234")])
    out, joins = repair_import(doc, 2.5)
    assert [c.text for c in out.chunks] == ["一\n12345678", "12345678901234"]
    assert joins[0]["sources"][1]["required_ms"] == 572


def test_chained_short_turns_only_combine_when_required(tmp_path):
    doc = document(
        tmp_path, [(0, 0.2, "一"), (0.2, 0.5, "二"), (0.5, 1, "三"), (1, 1.1, ""), (1.1, 1.7, "四")]
    )
    out, joins = repair_import(doc, 1.7)
    assert len(joins) == 1 and [c.text for c in out.chunks] == ["一\n二", "三", "", "四"]


def test_short_neighbor_is_not_reserved_for_wrong_side(tmp_path):
    # Both dense chunks need slack, and the first can take it from either neighbor.
    doc = document(tmp_path, [(0, 2, "a"), (2, 3, "b" * 20), (3, 4, "c" * 4), (4, 5, "d" * 21)])
    out, joins = repair_import(doc, 5)
    assert [(c.start_sec, c.end_sec) for c in out.chunks] == [(0, 3), (3, 5)]
    assert len(joins) == 2


def test_minimum_viable_and_empty_inputs_are_unchanged(tmp_path):
    doc = document(
        tmp_path, [(0, 0.5, "あ" * 7), (0.5, 0.56, ""), (0.56, 0.9, " "), (0.9, 1.9, "字" * 14)]
    )
    out, joins = repair_import(doc, 1.9)
    assert out is doc and not joins


@pytest.mark.parametrize(
    "rows",
    [
        [(0, 0.35, "はい")],
        [(0, 1, "あ" * 15)],
        [(0, 0.25, "い"), (3, 4, "う")],
        [(0, 0.3, "一"), (0.3, 0.6, "二" * 9)],
        [(0, 0.2, "一"), (0.2, 0.3, ""), (0.3, 3, "三")],
    ],
)
def test_impossible_input_reports_chunk_without_crossing_silence(tmp_path, rows):
    with pytest.raises(TranscriptChunksError, match="ja-classic chunk .*14 CPS"):
        repair_import(document(tmp_path, rows), rows[-1][1])


def test_english_merge_requires_one_minimum_duration_cue(tmp_path):
    rows = [(0, 0.2, "Green"), (0.2, 0.499, "light")]
    options = dict(mode="speech-syntax", language="en")
    with pytest.raises(TranscriptChunksError, match="speech-syntax chunk .*500 ms minimum"):
        repair_import(document(tmp_path, rows, "en"), 0.499, **options)

    rows[1] = (0.2, 0.5, "light")
    joined, merges = repair_import(document(tmp_path, rows, "en"), 0.5, **options)
    assert len(merges) == 1
    assert [chunk.text for chunk in joined.chunks] == ["Green\nlight"]


def test_speech_reading_budget_does_not_change_chunk_ownership(tmp_path):
    doc = document(tmp_path, [(0, 0.5, "あ" * 8), (0.5, 1.0, "い")])
    assert repair_import(doc, 1.0, mode="speech-syntax") == (doc, [])
    joined, merges = repair_import(doc, 1.0, mode="ja-classic")
    assert len(merges) == len(joined.chunks) == 1


@pytest.mark.parametrize(("language", "capacity"), [("ko", 32), ("zh", 32), ("fr", 84)])
def test_speech_import_reserves_minimum_duration_per_screen(tmp_path, language, capacity):
    options = dict(mode="speech-syntax", language=language)
    exact = document(tmp_path, [(0, 0.5, "a" * capacity)], language)
    assert repair_import(exact, 0.5, **options) == (exact, [])
    text = "a" * (capacity + 1)
    short = document(tmp_path, [(0, 0.9, text)], language)
    with pytest.raises(TranscriptChunksError, match="needs at least 1000 ms"):
        repair_import(short, 0.9, **options)

    adjacent = document(tmp_path, [(0, 0.9, text), (0.9, 1.5, "b")], language)
    joined, merges = repair_import(adjacent, 1.5, **options)
    assert [chunk.text for chunk in joined.chunks] == [text + "\nb"]
    assert [row["required_ms"] for row in merges[0]["sources"]] == [1000, 500]


def test_speech_import_counts_boundary_space_in_merged_screen_capacity(tmp_path):
    rows = [(0, 0.2, "a" * 16), (0.2, 0.9, "b" * 16)]
    ko = document(tmp_path, rows, "ko")
    with pytest.raises(TranscriptChunksError, match="No feasible contiguous neighbor"):
        repair_import(ko, 0.9, mode="speech-syntax", language="ko")
    zh = document(tmp_path, rows, "zh")
    merged, _ = repair_import(zh, 0.9, mode="speech-syntax", language="zh")
    assert len(merged.chunks) == 1
