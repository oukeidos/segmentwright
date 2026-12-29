import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from segmentwright.aligners.base import LineSpan, TokenSpan
from segmentwright.pipeline import write_alignment_and_srt_artifacts
from segmentwright.qa.onset_repair import OnsetCorrection, repair_onsets
from segmentwright.vad.base import VadResult, VadSegment


def early_line(first_start=10.0, first_end=10.65):
    return LineSpan(
        "Hello there!",
        10.0,
        11.2,
        [TokenSpan("Hello", first_start, first_end), TokenSpan("there", first_end, 11.2)],
    )


def test_moves_only_the_start_and_keeps_original_alignment():
    line = early_line()
    speech = [VadSegment(10.5, 11.3)]
    output, changes = repair_onsets([line], speech)
    assert changes == [OnsetCorrection(1, 10.0, 10.5, 10.65)]
    assert output == [replace(line, start_sec=10.5)]
    assert output[0].token_spans[0].start_sec == 10.0
    assert repair_onsets(output, speech) == (output, [])


def test_held_candidate_records_the_reason_without_changing_the_line():
    line = early_line(first_end=10.15)
    holds = []
    assert repair_onsets([line], [VadSegment(10.5, 11.2)], holds=holds) == ([line], [])
    assert len(holds) == 1
    assert holds[0].cue_number == 1
    assert holds[0].candidate_sec == 10.5
    assert holds[0].reason == "short_first_unit"


def test_thresholds_are_inclusive_at_srt_precision():
    line = early_line(first_start=10.05, first_end=10.55)
    speech = [VadSegment(10.40000000001, 10.95)]
    assert repair_onsets([line], speech)[0][0].start_sec == 10.4


@pytest.mark.parametrize(
    "line",
    [
        replace(early_line(), token_spans=[]),
        replace(early_line(), token_spans=[TokenSpan("Hello", 10.0, 10.65)]),
        early_line(first_start=9.949),
        early_line(first_end=10.499),
        early_line(first_end=11.199),
        early_line(first_end=float("nan")),
        # A short interjection that VAD missed before the main utterance.
        LineSpan(
            "あ、そういえばさ",
            10,
            11.2,
            [TokenSpan("あ", 10, 10.15), TokenSpan("そういえばさ", 10.6, 11.2)],
        ),
    ],
)
def test_missing_or_contradictory_unit_evidence_keeps_start(line):
    assert repair_onsets([line], [VadSegment(10.5, 11.2)]) == ([line], [])


@pytest.mark.parametrize(
    "speech",
    [
        [],
        [(10.399, 11.2)],  # insufficient lead
        [(10.7, 11.2)],  # first unit ends before the onset
        [(10.5, 10.949)],  # too little speech
        [(10.4, 10.94)],  # stops too early
        [(10.0, 10.2), (10.5, 11.2)],  # no previous line
        [(9.1, 10.1), (10.2, 10.3), (10.5, 11.2)],  # ambiguous
    ],
)
def test_insufficient_speech_evidence_keeps_start(speech):
    lines = [early_line()]
    assert repair_onsets(lines, [VadSegment(*s) for s in speech]) == (lines, [])


@pytest.mark.parametrize(
    ("previous_end", "early_start", "early_end", "expected"),
    [
        (9.95, 9.45, 10.25, 10.5),  # exactly 50 ms separation and 250 ms pause
        (9.949, 9.0, 10.2, 10.0),
        (10.0, 9.0, 10.251, 10.0),
        (10.0, 9.501, 10.2, 10.0),
        (10.0, 10.0, 10.2, 10.0),
    ],
)
def test_previous_speech_must_belong_mostly_to_adjacent_line(
    previous_end, early_start, early_end, expected
):
    previous = LineSpan("Previous", 9.0, previous_end, [])
    speech = [VadSegment(early_start, early_end), VadSegment(10.5, 11.2)]
    output, _ = repair_onsets([previous, early_line()], speech)
    assert output[0] == previous
    assert output[1].start_sec == expected


@pytest.mark.parametrize("enabled", [True, False])
def test_final_assembly_respects_repair_and_uses_neighbors_across_chunks(tmp_path, enabled):
    def chunk(index, line):
        return SimpleNamespace(
            chunk=SimpleNamespace(
                chunk_id=str(index), parent_id=None, start_sec=line.start_sec, end_sec=line.end_sec
            ),
            line_spans=[line],
            raw_alignment={"start": line.start_sec},
            qa_report=SimpleNamespace(to_dict=dict),
        )

    config = SimpleNamespace(
        segmentation="keep-lines",
        repair=enabled,
        overwrite=False,
        artifacts_dir=tmp_path,
        output_path=tmp_path / "output.srt",
        long_omission_sec=60.0,
        coverage_gap_merge_sec=0.0,
    )
    previous = LineSpan("Previous", 9.0, 10.0, [])
    cues = write_alignment_and_srt_artifacts(
        config=config,
        vad_result=VadResult(12.0, [VadSegment(9.0, 10.2), VadSegment(10.5, 11.2)], {}),
        duration_sec=12.0,
        processed_chunks=[chunk(1, previous), chunk(2, early_line())],
        retry_trace=[],
    )
    assert cues[1].start_sec == (10.5 if enabled else 10.0)
    assert cues[1].end_sec == 11.2
    assert cues[0].end_sec == 10.0
    report = json.loads((tmp_path / "final_assembly.json").read_text())
    assert report["valid"] and report["onset_repair"]["enabled"] == enabled
    edits = report["onset_repair"]["corrections"]
    assert [e["cue_number"] for e in edits] == ([2] if enabled else [])
    assert json.loads((tmp_path / "alignment.json").read_text())["chunks"][1]["start"] == 10.0
