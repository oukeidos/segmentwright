"""Synthetic FFmpeg segment manifests shared by both cloud transcription paths."""

from pathlib import Path

import pytest

from segmentwright import media


@pytest.mark.parametrize("normalize", [True, False])
def test_ffmpeg_never_truncates_an_existing_link(tmp_path, monkeypatch, normalize):
    source = tmp_path / "input.wav"
    source.write_bytes(b"original")
    target = tmp_path / "job/source.wav"
    target.parent.mkdir()
    target.hardlink_to(source)

    def convert(args):
        Path(args[-1]).write_bytes(b"converted")

    monkeypatch.setattr(media, "run_command", convert)
    if normalize:
        media.normalize_to_wav(source, target)
    else:
        media.extract_wav_segment(source, start_sec=0, end_sec=1, output_path=target)
    assert source.read_bytes() == b"original"
    assert target.read_bytes() == b"converted"


@pytest.mark.parametrize("count", [999, 1000, 1001, 1002, 1003])
def test_split_wav_returns_audio_in_timeline_order(tmp_path, monkeypatch, count):
    def split(args):
        for index in reversed(range(count)):
            Path(args[-1] % index).touch()

    monkeypatch.setattr(media, "run_command", split)
    paths = media.split_wav(tmp_path / "input.wav", list(range(1, count)), tmp_path / "chunks")
    assert [int(path.stem.removeprefix("audio_")) for path in paths] == list(range(count))


def test_split_wav_rejects_missing_index_even_when_file_count_matches(tmp_path, monkeypatch):
    def split(args):
        for index in (0, 2, 3):
            Path(args[-1] % index).touch()

    monkeypatch.setattr(media, "run_command", split)
    with pytest.raises(RuntimeError, match="audio_001.wav"):
        media.split_wav(tmp_path / "input.wav", [1, 2], tmp_path / "chunks")


@pytest.mark.parametrize("splits", [[], [1]])
def test_split_wav_publishes_only_current_segments(tmp_path, monkeypatch, splits):
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    for name in ("audio_000.wav", "audio_002.wav", "audio_intro.wav"):
        (chunks / name).write_bytes(b"previous")

    def split(args):
        for index in range(len(splits) + 1):
            path = Path(args[-1] % index) if splits else Path(args[-1])
            path.write_bytes(b"current")

    monkeypatch.setattr(media, "run_command", split)
    paths = media.split_wav(tmp_path / "input.wav", splits, chunks)
    assert paths == [chunks / f"audio_{i:03d}.wav" for i in range(len(splits) + 1)]
    assert all(path.read_bytes() == b"current" for path in paths)
    assert (chunks / "audio_002.wav").read_bytes() == b"previous"
    assert (chunks / "audio_intro.wav").read_bytes() == b"previous"


def test_split_wav_never_fills_a_missing_segment_from_a_previous_run(tmp_path, monkeypatch):
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    for index in range(2):
        (chunks / f"audio_{index:03d}.wav").write_bytes(b"previous")

    def incomplete_split(args):
        Path(args[-1] % 0).write_bytes(b"partial")

    monkeypatch.setattr(media, "run_command", incomplete_split)
    with pytest.raises(RuntimeError, match="count mismatch"):
        media.split_wav(tmp_path / "input.wav", [1], chunks)
    for index in range(2):
        assert (chunks / f"audio_{index:03d}.wav").read_bytes() == b"previous"
