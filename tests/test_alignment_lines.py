import json
from io import StringIO
from types import SimpleNamespace

import pytest

from segmentwright.aligners.lines import ChunkAlignmentError, prepare_lines
from segmentwright.aligners.timestamp import TimestampBackend
from segmentwright.cli import build_config, build_parser
from segmentwright.config import COHERE_MODEL
from segmentwright.pipeline import SegmentedChunk, align_segmented_chunk

pytestmark = pytest.mark.usefixtures("isolated_settings")


@pytest.mark.parametrize(
    ("lines", "expected", "numbers"),
    [
        (["春日君!", "?"], ["春日君!?"], [[1, 2]]),
        (["嫉妬", "?", "何言ってんだ。"], ["嫉妬?", "何言ってんだ。"], [[1, 2], [3]]),
        (["「", "こんにちは", "！」"], ["「こんにちは！」"], [[1, 2, 3]]),
        (["Hello", "!", "…", "(", "OK", ")"], ["Hello!…", "(OK)"], [[1, 2, 3], [4, 5, 6]]),
        (["？", "本当", "?!"], ["？本当?!"], [[1, 2, 3]]),
        (["誰", "？", "「"], ["誰？「"], [[1, 2, 3]]),
        (["Ａ！", "１", "♪", "🐱", "é"], ["Ａ！", "１", "♪", "🐱", "é"], [[1], [2], [3], [4], [5]]),
        (["", "？", "   ", "OK"], ["？OK"], [[2, 4]]),
        (["。", "..."], [], []),
        ([], [], []),
    ],
)
def test_detached_punctuation(lines, expected, numbers):
    original = lines.copy()
    result = prepare_lines(lines)
    assert result.lines == expected
    assert result.source_numbers == numbers
    assert lines == original


def alignment_fixture(tmp_path, lines):
    config = build_config(
        build_parser().parse_args(
            [
                str(tmp_path / "i.wav"),
                str(tmp_path / "o.srt"),
                "--language",
                "ja",
                "--asr",
                "gemini",
            ]
        )
    )
    chunk = SimpleNamespace(
        chunk_id="46", parent_id="46", start_sec=10.0, end_sec=12.0, audio_path=tmp_path / "46.wav"
    )
    transcription = SimpleNamespace(transcript=SimpleNamespace(lines=lines), metadata={})
    item = SegmentedChunk(chunk, transcription, lines, {})
    return config, item


def test_punctuation_only_chunk_never_crosses_chunk_boundary(tmp_path):
    config, item = alignment_fixture(tmp_path, ["?", "！"])
    result = align_segmented_chunk(config=config, segmented=item, speech_segments=[], aligner=None)
    assert not result.line_spans
    assert result.transcript.lines == ["?", "！"]
    assert result.raw_alignment["skip_reason"] == "punctuation_only"
    assert "empty_transcript" not in result.raw_alignment
    assert all(p["alignment_line"] is None for p in result.raw_alignment["punctuation"])


def test_failure_uses_line_numbers_before_punctuation_merges(tmp_path):
    config, item = alignment_fixture(tmp_path, ["春日君!", "?", "🐱", "あ"])
    backend = TimestampBackend("cpu", COHERE_MODEL, "ja")
    backend.proc = SimpleNamespace(
        stdin=StringIO(),
        stdout=StringIO(json.dumps({"error": "Missing alignment timestamps", "indices": [1, 2]})),
    )
    with pytest.raises(ChunkAlignmentError, match="chunk 46 .*line 3") as caught:
        align_segmented_chunk(config=config, segmented=item, speech_segments=[], aligner=backend)
    assert json.loads(backend.proc.stdin.getvalue())["lines"] == ["春日君!?", "🐱", "あ"]
    assert caught.value.context["failed_lines"] == [
        {"source_lines": [3], "text": "🐱"},
        {"source_lines": [4], "text": "あ"},
    ]
    assert caught.value.context["punctuation"] == [
        {"source_line": 2, "text": "?", "alignment_line": 1}
    ]


def test_crashed_worker_reports_chunk_without_guessing_a_line(tmp_path):
    config, item = alignment_fixture(tmp_path, ["hello"])
    backend = TimestampBackend("cpu", COHERE_MODEL, "ja")
    backend.proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO())
    with pytest.raises(ChunkAlignmentError, match="chunk 46 .*without a response") as caught:
        align_segmented_chunk(config=config, segmented=item, speech_segments=[], aligner=backend)
    assert not caught.value.context["failed_lines"]
