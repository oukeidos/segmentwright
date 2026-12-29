"""No weights, user dialogue or GPU required for these boundary tests."""

import pytest

from segmentwright.speech_syntax.moss import parse, starts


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


@pytest.mark.parametrize("failure", ["disk", "rename"])
@pytest.mark.parametrize("exists", [True, False])
def test_failed_pair_export_restores_previous_files(tmp_path, monkeypatch, exists, failure):
    from pathlib import Path

    from segmentwright.speech_syntax.output import export_subtitles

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
        export_subtitles(srt, "new", overwrite=True, speaker_report=(meta, {"cues": []}))
    if exists:
        assert (srt.read_text(), meta.read_text()) == ("old", "old meta")
    assert set(tmp_path.iterdir()) == ({srt, meta.parent} if exists else {meta.parent})
    assert set(meta.parent.iterdir()) == ({meta} if exists else set())


def test_display_flag_independent_of_model_and_layout(tmp_path):
    from segmentwright.speech_syntax.output import display_rows
    from segmentwright.subtitle_spec import resolve_spec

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
    assert display_rows(pred, "-  は", resolve_spec("ja")) == [("- \n は", 0, 500)]
    pred["cues"][0]["display_marker"] = "false"
    with pytest.raises(ValueError):
        display_rows(pred, "-  は", resolve_spec("ja"))


def test_layout_does_not_strip_original_dashes_and_spaces():
    from segmentwright.srt import SrtCue, format_srt

    cue = SrtCue(0, 1, "- はい\n あ　 ").with_speaker_markers(2, False)
    assert format_srt([cue], preserve_spaces=True).endswith("\n- はい\n-  あ　 \n")
    assert format_srt([cue]).endswith("\n- はい\n-  あ\n")
