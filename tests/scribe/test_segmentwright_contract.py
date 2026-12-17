"""No ASR or GPU. Optionally check the emitted v1 JSON in the consumer's own Python."""

import json
import os
import subprocess
import sys

import pytest

from segmentwright.scribe.presets import PRESETS
from segmentwright.scribe.transcript_chunks import write_transcript_chunks

# Representative output shapes. Each producer retains its own line breaks and timings.
EXAMPLES = {
    "astra": "はい。\nそうですか。",
    "scribe-v2": "え？\nはい",
    "mai-transcribe-2.5": "おはよう\nうん",
    "qwen-audio-3.1-asr-flash": "続きです",
    "qwen-3.8-omni-flash": "なるほど。\nそうか。",
    "kanaria": "そう。\nわかった。",
    "cohere": "はい。\n続きです。",
    "granite": "こんにちは。",
    "haas-ja": "はい",
}


@pytest.fixture
def documents(tmp_path):
    for preset, text in EXAMPLES.items():
        for language in ["ja"] if preset in {"kanaria", "haas-ja"} else ["ja", "en"]:
            path = tmp_path / f"{preset}-{language}.json"
            first = 0.35 if preset == "haas-ja" else 2.0
            chunks = [
                dict(id="a", start=0, end=first, text=text if language == "ja" else "Yes.\nHello."),
                dict(id="b", start=first, end=4.0, text="そう" if language == "ja" else "OK"),
                dict(id="c", start=4.0, end=5.0, text=""),
            ]
            write_transcript_chunks(
                path,
                language=language,
                metadata=dict(
                    producer="segmentwright-scribe", preset=preset, model=PRESETS[preset].model
                ),
                chunks=chunks,
            )
            doc = json.loads(path.read_text())
            assert doc["schema"] == "segmentwright.transcript_chunks.v1" and doc["version"] == 1
            assert doc["language"] == language and doc["chunks"] == chunks
    return tmp_path


def test_all_presets_export_v1(documents):
    assert EXAMPLES.keys() == PRESETS.keys()
    assert len(list(documents.glob("*.json"))) == 16


def test_segmentwright_import(documents):
    code = """
import sys
from pathlib import Path
from segmentwright.transcript_chunks import load_transcript_chunks, validate_transcript_chunks
from segmentwright.resegmentation.import_repair import repair_import

for path in Path(sys.argv[1]).glob('*.json'):
    doc = load_transcript_chunks(path)
    validate_transcript_chunks(doc, duration_sec=5.0, language=doc.language,
        language_explicit=False, supported_languages={'ja','en'}, warn_chunk_sec=180)
    if doc.language=='ja':
        repaired, merges = repair_import(doc, 5.0)
        assert bool(merges) == (doc.metadata["preset"] == "haas-ja")
        assert repaired.chunks[-1].text == ""
"""
    subprocess.run(
        [os.getenv("SEGMENTWRIGHT_TEST_PYTHON", sys.executable), "-c", code, str(documents)],
        check=True,
    )
