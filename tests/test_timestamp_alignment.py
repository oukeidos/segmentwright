import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from segmentwright.aligners import timestamp
from segmentwright.aligners.base import TokenSpan
from segmentwright.config import COHERE_MODEL, NEMOTRON_MODEL


@pytest.fixture
def worker(monkeypatch):
    # The isolated worker runs as a script, with its own directory on sys.path.
    monkeypatch.syspath_prepend(str(Path(timestamp.__file__).parent))
    import timestamp_worker

    return timestamp_worker


def test_projection_uses_word_identity_even_when_times_overlap(worker):
    words = [("Go", 0.0, 0.4), ("go", 0.4, 0.8), ("go", 0.4, 0.8)]
    spans, groups = worker.project(["ＧＯ, go!", "Go."], words)
    assert spans == [[0.0, 0.8], [0.4, 0.8]]
    assert groups == [words[:2], words[2:]]


def test_projection_keeps_coverage_threshold_and_skips_unmatched_words(worker):
    words = [("ab", 0.0, 0.1), ("x", 0.1, 0.2), ("cd", 0.2, 0.3)]
    spans, groups = worker.project(["ab-cde", "missing"], words)
    assert spans == [[0.0, 0.3], [None, None]]
    assert groups == [[words[0], words[2]], []]


def test_worker_reports_all_lines_missing_times(worker, monkeypatch):
    monkeypatch.setattr(worker.sf, "read", lambda *a, **kw: (SimpleNamespace(ndim=1), 16000))
    request = dict(
        language="ja", offset=0, path="chunk.wav", lines=["a", "b", "c"], repair=True, speech=[]
    )
    engine = SimpleNamespace(align=lambda *args: ([[None, None], [0, 0.1], [None, None]], [], []))
    assert worker.process(engine, request)["indices"] == [0, 2]


def test_worker_reports_mapping_error_across_separator(worker, monkeypatch):
    monkeypatch.setattr(worker.sf, "read", lambda *a, **kw: (SimpleNamespace(ndim=1), 16000))

    def fail(*args):
        raise worker.CohereMappingError("missing", 4)

    request = dict(
        language="ja", offset=0, path="chunk.wav", lines=["はい", "嫉妬?"], repair=True, speech=[]
    )
    assert worker.process(SimpleNamespace(align=fail), request) == {
        "error": "missing",
        "indices": [1],
    }


@pytest.mark.parametrize("model", [COHERE_MODEL, NEMOTRON_MODEL])
@pytest.mark.parametrize("repair", [False, True])
def test_worker_to_backend_preserves_primary_units(worker, monkeypatch, model, repair):
    lines = ["abc", "def"]
    units = [("a", 0.25, 0.5), ("bc", 2.0, 2.5), ("def", 3.0, 3.5)]
    calls = []

    def align(audio, text, lang, offset):
        calls.append((text, lang, offset))
        spans, groups = worker.project(text, units)
        return spans, units, groups

    monkeypatch.setattr(worker.sf, "read", lambda *a, **kw: (SimpleNamespace(ndim=1), 16000))
    monkeypatch.setattr(
        worker,
        "repair_boundary",
        lambda lines, i, spans, *args: [2.0, 2.5] if i == 0 else list(spans[i]),
    )
    records = worker.process(
        SimpleNamespace(align=align),
        dict(language="en", offset=100.0, path="chunk.wav", lines=lines, repair=repair, speech=[]),
    )
    assert calls == [(lines, "en", 0)]
    backend = timestamp.TimestampBackend("cpu", model, "en")
    backend.configure(repair, [])
    backend.proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(json.dumps(records)))
    result = backend.align("chunk.wav", lines, 100.0)
    first, second = result.line_spans
    assert first.start_sec == (102.0 if repair else 100.25)
    assert first.end_sec == 102.5
    assert first.token_spans == [TokenSpan("a", 100.25, 100.5), TokenSpan("bc", 102.0, 102.5)]
    assert second.token_spans == [TokenSpan("def", 103.0, 103.5)]
    assert result.raw["records"][0]["raw"] == [100.25, 102.5]
    assert result.raw["records"][0]["token_spans"][0]["start_sec"] == 100.25
