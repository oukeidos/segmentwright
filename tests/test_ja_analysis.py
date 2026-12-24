"""No weights, user dialogue or GPU required for these boundary tests."""

import pytest

from segmentwright.resegmentation.moss_worker import parse, starts


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, []),
        (1, [0]),
        (24, [0]),
        (24.5, [0, 0.5]),
        (25, [0, 1]),
        (36.5, [0, 12.5]),
        (37, [0, 12, 13]),
    ],
)
def test_window_grid(seconds, expected):
    assert starts(int(seconds * 16000)) == [int(s * 16000) for s in expected]


def test_absolute_windows_filter_broken_edges():
    seg, flags = parse(
        "[0.00][S01]声[0.45][0.40][S02]声[0.9][0.6][S01]声[2]?",
        dict(start_sample=16000, end_sample=32000),
    )
    assert [(s["channel"], s["start_ms"], s["end_ms"]) for s in seg] == [
        ("S01", 1000, 1450),
        ("S02", 1400, 1900),
    ]
    assert flags == ["invalid", "unparsed"]


def test_malformed_or_absent_channel():
    seg, flags = parse("[0][A]text[1]", dict(start_sample=0, end_sample=16000))
    assert not seg and "empty" in flags


def test_isolated_cancellation_before_inference(tmp_path):
    from segmentwright.resegmentation.ja_runtime import run_worker

    log = tmp_path / "log"
    assert run_worker({}, [], log, int) == {}
    with pytest.raises(ValueError, match="continuous"):
        run_worker({"audio": "x"}, [{"source": "a"}, {"source": "b"}], log, int)
    assert not list(tmp_path.iterdir())


def test_reject_duplicate_anchors(tmp_path):
    from segmentwright.resegmentation.ja_runtime import run_worker

    clip = {"id": "clip", "source": "recording"}
    with pytest.raises(ValueError, match="Duplicate"):
        run_worker({"audio": "x"}, [clip, clip], tmp_path / "log", int)


def test_kana_normalization_preserves_source_indices():
    from segmentwright.resegmentation.integrated.correspondence import norm, project

    assert list(norm("？ｶﾞ ん")) == [("が", 1, 3), ("ん", 4, 5)]
    assert project("ええ", ["え"], False) == [None]
    word = project("？ｶﾞ ん", ["がん"], False)[0]
    assert (word["lhs"], word["h"], word["edge"]) == (1, 5, True)


@pytest.mark.parametrize("failure", ["disk", "rename"])
@pytest.mark.parametrize("exists", [True, False])
def test_failed_pair_export_restores_previous_files(tmp_path, monkeypatch, exists, failure):
    from pathlib import Path

    from segmentwright.resegmentation.ja_runtime import export_subtitles

    srt, meta = tmp_path / "clip.srt", tmp_path / "run/speakers.json"
    meta.parent.mkdir()
    if exists:
        srt.write_text("old")
        meta.write_text("old meta")
    write, replace = Path.write_text, Path.replace

    def stage(path, *args, **kwargs):
        if failure == "disk" and path.name == "meta":
            raise OSError("full")
        return write(path, *args, **kwargs)

    def publish(path, dest):
        if failure == "rename" and dest == srt:
            raise PermissionError("locked")
        return replace(path, dest)

    monkeypatch.setattr(Path, "write_text", stage)
    monkeypatch.setattr(Path, "replace", publish)
    with pytest.raises(OSError):
        export_subtitles(srt, "new", speaker_report=(meta, {"cues": []}))
    if exists:
        assert (srt.read_text(), meta.read_text()) == ("old", "old meta")
    assert set(tmp_path.iterdir()) == ({srt, meta.parent} if exists else {meta.parent})
    assert set(meta.parent.iterdir()) == ({meta} if exists else set())


def test_display_flag_independent_of_model_and_layout(tmp_path):
    from segmentwright.resegmentation.ja_runtime import display_rows

    pred = dict(
        cuts=[],
        lines=[2],
        clock=[[0, 4, 2, 0, 500]],
        limit=500,
        cues=[
            dict(
                i=0,
                j=4,
                p=2,
                start_ms=0,
                end_ms=500,
                lines=["- ", " は"],
                speaker_count=1,
                display_marker=True,
            )
        ],
    )
    assert display_rows(pred, "-  は") == [("- \n は", 0, 500)]
    pred["cues"][0]["display_marker"] = "false"
    with pytest.raises(ValueError):
        display_rows(pred, "-  は")


def test_truncated_or_unfinished_audio_review(tmp_path):
    import json
    import wave

    from segmentwright.resegmentation.editor_worker import load_windows

    src = tmp_path / "clip.wav"
    with wave.open(str(src), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(32000))
    cache = tmp_path / "windows.jsonl"
    cache.write_text("")
    with pytest.raises(ValueError):
        load_windows(src, cache)
    row = dict(start_sample=0, end_sample=16000, eos=False, segments=[{"channel": "S01"}])
    cache.write_text(json.dumps(row))
    assert load_windows(src, cache)[0]["segments"] == []
    cache.write_text(json.dumps(dict(row, end_sample=10)))
    with pytest.raises(ValueError, match="cover"):
        load_windows(src, cache)


def test_layout_does_not_strip_original_dashes_and_spaces():
    from segmentwright.srt import SrtCue, format_srt

    cue = SrtCue(0, 1, "- はい\n あ　 ").with_speaker_markers(2, False)
    assert format_srt([cue], preserve_spaces=True).endswith("\n- はい\n-  あ　 \n")
    assert format_srt([cue]).endswith("\n- はい\n-  あ\n")


@pytest.mark.parametrize("abort", ["cancel", "oom"])
def test_worker_failure_cleans_staged_data(tmp_path, monkeypatch, abort):
    import os
    import sys

    from segmentwright.resegmentation import ja_runtime

    if os.name != "posix":
        pytest.skip("POSIX process group")
    real = ja_runtime.subprocess.Popen
    procs = []

    def start(args, **kwargs):
        snippet = (
            "import time; print(1, flush=True); time.sleep(60)"
            if abort == "cancel"
            else "raise RuntimeError('CUDA out of memory')"
        )
        proc = real([sys.executable, "-c", snippet], **kwargs)
        procs.append(proc)
        return proc

    def cancel(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(ja_runtime.subprocess, "Popen", start)
    expected = KeyboardInterrupt if abort == "cancel" else RuntimeError
    log = tmp_path / "worker.log"
    with pytest.raises(expected) as caught:
        ja_runtime.run_worker(
            {"audio": "src", "moss_dir": "model", "moss_lib": "lib"},
            [{"source": "only", "id": "a"}],
            log,
            cancel,
        )
    if abort == "oom":
        assert "CUDA out of memory" in str(caught.value)
    assert len(procs) == 1 and procs[0].poll() is not None
    assert list(tmp_path.iterdir()) == [log]


def test_compact_handoff_reuses_only_the_initial_timing(tmp_path):
    import numpy as np

    from segmentwright.resegmentation.editor_worker import prepare, signal_reader
    from segmentwright.resegmentation.ja_worker import save_signal

    path = tmp_path / "signal.npz"
    data = dict(
        text="あ",
        speech=[],
        samples=16000,
        acoustic={"tokens": [[0, 1, 0.1, 0.7, "あ"]]},
        p=np.ones((100, 8), "f2"),
        direct=np.zeros((2, 3)),
        lang=np.zeros((2, 3)),
        wave=np.zeros((100, 9)),
        co=np.ones(1),
        c5=np.ones(1),
        C5=np.ones(1),
        initial_mix=np.array([[0.6, 0.1, 0.7, 0, 0]], dtype="f"),
    )
    save_signal(path, data)
    read = signal_reader({"c": path})
    assert set(read("c")) == set(data) - {"co", "c5", "C5"}
    assert read("c")["p"].dtype == np.float16
    chunk = {"id": "c", "signal": path, "text": "あ", "offset_ms": 0}
    rows = [[0, 1, 0, 100, 700]]
    pred = dict(clock=rows, F4=rows, cues=[dict(speaker_count=1)], limit=1000)
    got = prepare({"c": pred}, [chunk], read, [], None, None)
    assert got["c"]["original"]["mix"] == data["initial_mix"].tolist()
    read("c")["initial_mix"][0, 1] = np.nan
    with pytest.raises(ValueError, match="Invalid initial F4"):
        prepare({"c": pred}, [chunk], read, [], None, None)
