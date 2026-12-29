"""Follow external transcript IDs through real FFmpeg slicing and both legacy editors."""

import json
import shutil
import wave
from contextlib import nullcontext
from pathlib import Path

import pytest

from segmentwright import pipeline
from segmentwright.aligners.base import AlignmentResult, LineSpan
from segmentwright.cli import main
from segmentwright.ollama import OllamaRuntimeStatus
from segmentwright.resegmentation.projection import ResegmentationSuggestion
from segmentwright.vad import VadResult


@pytest.mark.usefixtures("isolated_settings")
@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires FFmpeg"
)
@pytest.mark.parametrize("engine", ["keep-lines", "llm"])
def test_import_preserves_chunk_audio_and_artifact_identity(tmp_path, monkeypatch, engine):
    # Three IDs collide after punctuation replacement. The last exceeds a filename.
    ids = ["part.1", "part_1", "part 1", "긴識別子" * 100]
    texts = ["Red", "Blue", "Green", "Orange"]
    chunks = [{"id": key, "start": i, "end": i + 1, "text": texts[i]} for i, key in enumerate(ids)]
    transcript = tmp_path / "input.json"
    transcript.write_text(json.dumps({"version": 1, "language": "en", "chunks": chunks}))
    media = tmp_path / "input.wav"
    signals = [sample.to_bytes(2, "little") * 16000 for sample in (100, 200, 300, 400)]
    with wave.open(str(media), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"".join(signals))

    received = []

    def align(self, path, lines, offset):
        with wave.open(str(path), "rb") as wav:
            received.append((path, lines, offset, wav.readframes(wav.getnframes())))
        return AlignmentResult([LineSpan(lines[0], offset, offset + 0.9, [])], {})

    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda *_: None)
    monkeypatch.setattr(pipeline, "run_vad_stage", lambda **kw: VadResult(len(ids), [], {}))
    monkeypatch.setattr(pipeline.TimestampBackend, "load", lambda self: None)
    monkeypatch.setattr(pipeline.TimestampBackend, "align", align)
    monkeypatch.setattr(
        pipeline,
        "ManagedOllamaServer",
        lambda **kw: nullcontext(OllamaRuntimeStatus(True, "test", "test")),
    )
    monkeypatch.setattr(
        pipeline,
        "call_ollama_resegmentation",
        lambda text, **kw: ResegmentationSuggestion(lines=[text]),
    )
    job = tmp_path / "job"
    output = tmp_path / "result.srt"
    args = [
        str(media),
        str(output),
        "--transcript",
        str(transcript),
        "--strict-transcript-chunks",
        "--segmentation",
        engine,
        "--device",
        "cpu",
        "--artifacts",
        str(job),
    ]
    assert main(args) == 0
    assert output.read_text(encoding="utf-8").splitlines()[2::4] == texts
    manifest = json.loads((job / "chunk_manifest.json").read_text(encoding="utf-8"))["chunks"]
    transcripts = json.loads((job / "transcripts.json").read_text(encoding="utf-8"))["chunks"]
    alignments = json.loads((job / "alignment.json").read_text(encoding="utf-8"))["chunks"]
    for records in (manifest, transcripts, alignments):
        assert [record["chunk_id"] for record in records] == ids
    assert len(list((job / "chunks").glob("*.wav"))) == len(ids)
    assert len(list((job / "external_transcript").glob("chunk_*.json"))) == len(ids)
    if engine == "llm":
        assert len(list((job / "resegmentation").glob("chunk_*"))) == len(ids)
    assert len(received) == len(ids)
    for i, key in enumerate(ids):
        audio = Path(manifest[i]["audio_path"])
        assert received[i] == (audio, [texts[i]], i, signals[i])
        metadata_path = Path(transcripts[i]["transcription_metadata_path"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["chunk"]["chunk_id"] == key
        assert metadata["chunk"]["audio_path"] == str(audio)
        assert metadata["text"] == texts[i]
        if engine == "llm":
            folder = Path(alignments[i]["segmentation"]["artifact_dir"])
            assert (folder / "input.txt").read_text(encoding="utf-8") == texts[i]
            projected = json.loads((folder / "projected_segments.json").read_text(encoding="utf-8"))
            assert [segment["text"] for segment in projected["segments"]] == [texts[i]]
