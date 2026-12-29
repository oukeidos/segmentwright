import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from segmentwright import cli, file_output, pipeline, transcript_chunks
from segmentwright.scribe import transcript_chunks as scribe
from segmentwright.speech_syntax import analysis_store, output, replay

pytestmark = pytest.mark.usefixtures("isolated_settings")


def write_result(kind, path, *, overwrite):
    chunk = dict(start=0, end=1, text="one")
    if kind == "scribe":
        scribe.write_transcript_chunks(
            path, language="en", chunks=[chunk], metadata={}, overwrite=overwrite
        )
    elif kind == "gemini":
        transcript_chunks.write_transcript_chunks(
            path,
            language="en",
            chunks=[transcript_chunks.TranscriptChunkModel(**chunk)],
            overwrite=overwrite,
        )
    elif kind == "editor":
        output.export_subtitles(path, "one", overwrite=overwrite)
    else:
        file_output.write_text(path, "one", overwrite=overwrite)


@pytest.mark.parametrize("kind", ["scribe", "gemini", "editor", "text"])
@pytest.mark.parametrize("exists", [True, False])
def test_interrupted_write_never_publishes_partial_data(tmp_path, monkeypatch, kind, exists):
    dest = tmp_path / "result"
    if exists:
        dest.write_bytes(b"previous result")

    def interrupted(path, *args, **kwargs):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", interrupted)
    with pytest.raises(OSError, match="disk full"):
        write_result(kind, dest, overwrite=True)
    assert list(tmp_path.iterdir()) == ([dest] if exists else [])
    if exists:
        assert dest.read_bytes() == b"previous result"


@pytest.mark.parametrize("kind", ["scribe", "gemini", "editor", "text"])
def test_replacement_needs_consent_and_preserves_private_mode(tmp_path, kind):
    path = tmp_path / "result"
    path.write_bytes(b"private")
    path.chmod(0o600)
    with pytest.raises(FileExistsError, match="--overwrite"):
        write_result(kind, path, overwrite=False)
    assert path.read_bytes() == b"private"
    write_result(kind, path, overwrite=True)
    assert path.stat().st_mode & 0o777 == 0o600
    if kind in ("scribe", "gemini"):
        assert transcript_chunks.load_transcript_chunks(path).chunks[0].text == "one"
    else:
        assert path.read_text() == "one"


def test_only_one_subtitle_and_speaker_pair_wins(tmp_path):
    dest = tmp_path / "out.srt"
    speaker = tmp_path / "speakers.json"
    start = Barrier(2)

    def save(text):
        start.wait(timeout=10)
        try:
            output.export_subtitles(dest, text, speaker_report=(speaker, {"text": text}))
        except FileExistsError:
            return None
        return text

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, ["first", "second"]))
    assert results.count(None) == 1
    assert dest.read_text() in results
    assert json.loads(speaker.read_text())["text"] == dest.read_text()


def test_rollback_keeps_a_newer_speaker_report(tmp_path, monkeypatch):
    dest, speaker = tmp_path / "out.srt", tmp_path / "speakers.json"
    speaker.write_text("previous")

    def race(staged, destination, *, overwrite):
        if destination == dest:
            file_output.write_text(speaker, "another job", overwrite=True)
            raise PermissionError("locked")
        file_output.publish(staged, destination, overwrite=overwrite)

    monkeypatch.setattr(output, "publish", race)
    with pytest.raises(PermissionError, match="locked"):
        output.export_subtitles(dest, "new", speaker_report=(speaker, {}), overwrite=True)
    assert speaker.read_text() == "another job"
    assert not dest.exists()


@pytest.mark.parametrize("error", [PermissionError, KeyboardInterrupt])
def test_interrupted_transcript_replacement_cleans_up(tmp_path, monkeypatch, error):
    dest = tmp_path / "out.json"
    dest.write_bytes(b"previous")

    def stop(path, target):
        assert target == dest
        assert json.loads(path.read_bytes())["chunks"][0]["text"] == "one"
        raise error

    monkeypatch.setattr(Path, "replace", stop)
    with pytest.raises(error):
        write_result("scribe", dest, overwrite=True)
    assert list(tmp_path.iterdir()) == [dest]
    assert dest.read_bytes() == b"previous"


def test_archive_created_during_save_is_preserved(tmp_path, monkeypatch):
    path = tmp_path / "saved.gz"
    original = analysis_store._line

    def competing_save(*args):
        path.write_bytes(b"another archive")
        return original(*args)

    monkeypatch.setattr(analysis_store, "_line", competing_save)
    with pytest.raises(FileExistsError):
        analysis_store.save(path, "en", 1, [], [], overwrite=False)
    assert path.read_bytes() == b"another archive"


@pytest.mark.parametrize(
    "name", ["out.srt", "job/speakers.json", "job/speech-syntax.json", "job/speech-syntax.log"]
)
def test_render_protects_a_late_file_and_can_retry(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(replay, "check_layout_runtime", lambda: None)
    analysis_store.save(Path("saved.gz"), "en", 1, [], [], overwrite=False)
    original = replay.restore
    late = Path(name)

    def competing_save(*args):
        with late.open("xb") as stream:
            stream.write(b"other job")
        return original(*args)

    monkeypatch.setattr(replay, "restore", competing_save)
    args = ["render", "saved.gz", "out.srt", "--artifacts", "job"]
    assert cli.main(args) == 1
    assert late.read_bytes() == b"other job"
    for path in (Path("out.srt"), Path("job/speakers.json")):
        assert path == late or not path.exists()
    monkeypatch.setattr(replay, "restore", original)
    assert cli.main([*args, "--overwrite"]) == 0
    assert Path("out.srt").read_text().strip() == ""
    assert json.loads(Path("job/speakers.json").read_text())["cues"] == []


@pytest.mark.parametrize("name", ["speech-syntax.log", "speech-syntax.json"])
def test_render_rejects_diagnostic_hardlinks_before_writing(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    analysis_store.save(Path("saved.gz"), "en", 1, [], [], overwrite=False)
    other = Path("unrelated")
    other.write_bytes(b"keep")
    Path("job").mkdir()
    (Path("job") / name).hardlink_to(other)
    assert cli.main(["render", "saved.gz", "out.srt", "--artifacts", "job", "--overwrite"]) == 1
    assert other.read_bytes() == b"keep"
    assert not Path("out.srt").exists()


def test_failed_job_cannot_write_through_a_late_link_to_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("source.wav")
    source.write_bytes(b"keep")
    Path("input.json").write_text('{"version":1,"language":"en","chunks":[]}')

    def fail(config):
        (config.artifacts_dir / "errors.json").hardlink_to(source)
        raise ValueError("preflight failed")

    monkeypatch.setattr(pipeline, "run_preflight_checks", fail)
    assert (
        cli.main(["source.wav", "out.srt", "--transcript", "input.json", "--artifacts", "job"]) == 1
    )
    assert Path("job/errors.json").samefile(source)
    assert source.read_bytes() == b"keep"


@pytest.mark.parametrize("cache", ["out.json", "out.json/nested", "job/run_summary.json"])
def test_gemini_cache_cannot_take_a_file_path(tmp_path, monkeypatch, cache):
    monkeypatch.chdir(tmp_path)
    Path("source.wav").touch()
    monkeypatch.setattr(cli, "run_pipeline", lambda _: pytest.fail("Started transcription"))
    args = ["source.wav", "out.json", "--asr", "gemini", "--language", "en", "--transcribe-only"]
    assert cli.main([*args, "--cache-dir", cache, "--artifacts", "job"]) == 1
    assert not Path("out.json").exists()
    assert not Path("job").exists()
