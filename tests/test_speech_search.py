"""Exercise the actual search and layout workers with synthetic model observations."""

import gzip
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import wave
from types import SimpleNamespace

import pytest

from segmentwright.speech_syntax import runner
from segmentwright.speech_syntax._solver.unicode import units
from segmentwright.speech_syntax.worker import Answers


def test_cohere_queries_deduplicate_and_validate(tmp_path, monkeypatch):
    updates = []
    monkeypatch.setattr(
        "segmentwright.speech_syntax.worker.emit", lambda *event: updates.append(event)
    )
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(b'["ok"]\n[]\n'))
    cache = Answers(process, tmp_path / "test.wav")
    cut = (20, 430)
    assert cache.ask([cut, cut]) == cache.ask([cut]) == {cut: "ok"}
    assert json.loads(process.stdin.getvalue())[1] == [list(cut)]
    with pytest.raises(ValueError):
        cache.ask([(500, 1300)])
    assert updates == [("checks", 0, 1), ("checks", 1, 2)]


def _silence(path, ms):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(ms * 32))


def test_chunk_outside_recording(tmp_path):
    path = tmp_path / "test.wav"
    _silence(path, 1000)
    request = dict(id="last", offset_ms=500, duration_ms=800, text="Hi")
    with pytest.raises(ValueError, match="outside normalized audio"):
        runner._inputs(tmp_path, path, [request], "en")


def _synthetic_models(tmp_path, monkeypatch, language, sample):
    monkeypatch.setenv("CXX", str(tmp_path / "no-compiler"))
    np = pytest.importorskip("numpy")
    path = tmp_path / "test.wav"
    _silence(path, 10000)
    requests = [
        dict(
            id=f"chunk-{i}", text=sample, duration_ms=5000, offset_ms=i * 5000, vad_ms=[[100, 4700]]
        )
        for i in range(2)
    ]

    expected = "cuda" if language == "ja" else "cpu"

    def audio(front, lang, paths, *, device, batch_size, progress):
        assert device == expected and batch_size == 2
        assert progress is None or isinstance(progress, runner.IntegratedProgress)
        assert lang == language
        scale = len(sample)
        rows = [
            [i, i + 1, 100 + i * 4400 // scale, 100 + (i + 1) * 4400 // scale, ch]
            for i, ch in enumerate(sample)
            if not ch.isspace()
        ]
        for key in ("1", "2"):
            directory = front / "gpu" / key
            runner._write(directory / "S.align", rows)
            runner._write(directory / "moss.json", [])
            np.save(directory / "activity.npy", np.zeros((500, 8)))

    def punctuation(texts, lang, *, device):
        assert device == expected
        assert lang == language
        scores = {str(i): dict(p=None, inside=False) for i in range(1, len(sample))}
        return {key: dict(text=raw, scores=scores) for key, raw in texts.items()}

    def dependencies(texts, limits, lang, *, device):
        assert device == expected
        assert lang == language
        for key in texts:
            assert (limits[key][0], limits[key][-1]) == (0, len(sample))
        tokens = [[i, i + 1, -1, "root", "NOUN"] for i in range(len(sample))]
        return dict.fromkeys(texts, tokens)

    original_run = subprocess.run

    def worker(command, **kwargs):
        if command[3:5] == ["segmentwright.speech_syntax.worker", "observe"]:
            assert command[-2:] == [expected, "2"]
            if expected == "cpu":
                assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
            command = [
                sys.executable,
                "-B",
                "-c",
                """
from segmentwright.speech_syntax._solver import observe
class Stub:
    def ask(self, cuts):
        return {tuple(cut): "" for cut in cuts}
for key in ("1", "2"):
    observe.hear(key, Stub())
""",
            ]
        completed = original_run(command, **kwargs)
        if command[4:5] == ["syntax"]:
            assert not list(kwargs["cwd"].rglob("*speakers.json"))
            assert not list(kwargs["cwd"].rglob("*.srt"))
        return completed

    monkeypatch.setattr(runner.audio, "prepare", audio)
    monkeypatch.setattr(runner.text, "punctuation", punctuation)
    monkeypatch.setattr(runner.text, "dependencies", dependencies)
    monkeypatch.setattr(runner.subprocess, "run", worker)
    return path, requests, expected


@pytest.mark.skipif(
    not importlib.util.find_spec("numba"),
    reason="The layout worker needs Numba",
)
@pytest.mark.parametrize(
    ("language", "sample"),
    [
        ("en", "Bright clouds drift slowly over the hills."),
        ("ja", "春の雲が山の上をゆっくり流れています。"),
        ("ko", "봄의 빛이 파란 바다를 비춥니다. 좁은 길에는 꽃들이 피었습니다."),
        ("zh", "看这一片云，蓝色的光落在牆上。再看第 2 行 A12。"),
        ("de", "Wasserstoffspeicheranlageninstandhaltungsprotokoll"),
        ("fr", "L’été revient. Un petit bateau passe sous le pont. " * 2),
    ],
)
def test_search_workers(tmp_path, monkeypatch, language, sample):
    path, requests, expected = _synthetic_models(tmp_path, monkeypatch, language, sample)
    progress = []
    paths = dict(
        language=language, audio=str(path), cohere_host="unused", device=expected, batch_size="2"
    )
    result = runner.run(paths, requests, tmp_path / "solver.log", progress.append)
    assert progress == [1, 2]
    assert result["chunk-0"] == result["chunk-1"]
    cues = result["chunk-0"]["cues"]
    assert "".join(line for cue in cues for line in cue["lines"]) == sample
    assert {cue["j"] for cue in cues} | {cue["p"] for cue in cues} <= {
        0,
        *(end for _, end in units(sample)),
    }
    if language == "fr":
        assert result["chunk-0"]["reading_time_relaxation"] == {
            "standard_ms_per_character": runner.LAYOUTS["fr"][1],
            "applied_ms_per_character": 5000 // len(sample),
        }
    else:
        assert "reading_time_relaxation" not in result["chunk-0"]
    assert 0 <= cues[0]["start_ms"] < cues[-1]["end_ms"] <= 5000
    assert all(not cue["display_marker"] for cue in cues)


@pytest.mark.skipif(not importlib.util.find_spec("numba"), reason="Requires layout workers")
def test_saved_speech_renders_without_media_or_models(tmp_path, monkeypatch, capsys):
    from segmentwright import pipeline
    from segmentwright.cli import main
    from segmentwright.speech_syntax import runtime
    from segmentwright.vad.base import VadResult, VadSegment

    sample = "Bright clouds drift slowly over the hills."
    path, requests, _ = _synthetic_models(tmp_path, monkeypatch, "en", sample)
    document = tmp_path / "text.json"
    document.write_text(
        json.dumps(
            dict(
                version=1,
                language="en",
                chunks=[
                    dict(id=r["id"], text=sample, start=i * 5, end=i * 5 + 5)
                    for i, r in enumerate(requests)
                ],
            )
        )
    )
    monkeypatch.setattr(
        runtime,
        "runtime_paths",
        lambda *a, **kw: dict(cohere_host="unused", device="cpu", batch_size="2"),
    )
    monkeypatch.setattr(pipeline, "normalize_to_wav", shutil.copyfile)
    monkeypatch.setattr(pipeline, "extract_wav_segment", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "probe_duration", lambda *_: 10.0)
    monkeypatch.setattr(pipeline, "run_preflight_checks", lambda _: None)
    monkeypatch.setattr(
        pipeline, "run_vad_stage", lambda **kw: VadResult(10.0, [VadSegment(0, 10)], {})
    )
    archive = tmp_path / "saved" / "data.gz"
    output = tmp_path / "original.srt"
    flags = [
        "--subtitle-style",
        "compact",
        "--max-chars-per-line",
        "15",
        "--min-cue-duration",
        "0.25",
        "--max-cue-duration",
        "2.5",
        "--max-cps",
        "15",
        "--strict-cps",
    ]
    assert (
        main(
            [
                str(path),
                str(output),
                "--transcript",
                str(document),
                "--save-analysis",
                str(archive),
                *flags,
            ]
        )
        == 0
    )
    document.unlink()
    path.unlink()
    data = archive.read_bytes()
    raw = gzip.decompress(data)
    assert str(tmp_path).encode() not in raw
    assert b"test.wav" not in raw and b"RIFF" not in raw
    header, first, second = map(json.loads, raw.splitlines())
    assert header["language"] == "en" and header["chunks"] == 2
    assert header["schema"] == "segmentwright.speech-analysis.v2"
    assert "states" not in first and len(first["snapshot"]["ac"]) == 3
    assert isinstance(first["evidence"], list)
    assert first["text"] == second["text"] == sample
    assert second["offset_ms"] == 5000
    assert not archive.stat().st_mode & 0o077

    def unexpected(*a, **kw):
        pytest.fail("Replay must not run speech or text models")

    monkeypatch.setattr(runtime, "runtime_paths", unexpected)
    monkeypatch.setattr(runner.audio, "prepare", unexpected)
    monkeypatch.setattr(runner.text, "punctuation", unexpected)
    monkeypatch.setattr(runner.text, "dependencies", unexpected)
    original = subprocess.run

    def search_only(command, **kwargs):
        assert command[4] in {"display", "syntax"}
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert not list(kwargs["cwd"].rglob("*.wav"))
        return original(command, **kwargs)

    monkeypatch.setattr(runner.subprocess, "run", search_only)
    target = tmp_path / "other.srt"
    cmd = ["render", str(archive), str(target)]
    assert main([*cmd, *flags]) == 0
    assert output.read_bytes() == target.read_bytes()
    assert not (tmp_path / "speakers.json").exists()
    for cue in target.read_text().strip().split("\n\n"):
        _, _, text = cue.splitlines()
        assert len(text) <= 15

    compact_dir = tmp_path / "compact"
    assert (
        main([*cmd, "--overwrite", "--artifacts", str(compact_dir), "--subtitle-style", "compact"])
        == 0
    )
    compact = json.loads((compact_dir / "speech-syntax.json").read_text())
    engine = compact["engine"]
    assert engine["version"] == "2"
    assert engine["subtitle_style"] == "compact"
    assert (engine["width"], engine["max_lines"], engine["max_ms"]) == (48, 1, 4000)
    for chunk in compact["chunks"]:
        assert "".join(cue["lines"][0] for cue in chunk["cues"]) == sample
        for cue in chunk["cues"]:
            assert len(cue["lines"]) == 1 and len(cue["lines"][0]) <= 48
            assert 500 <= cue["end_ms"] - cue["start_ms"] <= 4000
    diag = tmp_path / "diag"
    assert main([*cmd, "--overwrite", "--artifacts", str(diag)]) == 0
    assert output.read_bytes() != target.read_bytes()
    info = json.loads((diag / "speech-syntax.json").read_text())
    assert info["engine"]["subtitle_style"] == "standard"
    assert info["engine"]["width"] == 42 and info["engine"]["max_lines"] == 2
    assert [c["offset_ms"] for c in info["chunks"]] == [0, 5000]
    assert (diag / "speakers.json").exists()
    previous = target.read_bytes()
    assert main([*cmd, "--overwrite", "--strict-cps", "--max-cps", "1"]) == 1
    assert "strict CPS" in capsys.readouterr().err
    assert previous == target.read_bytes()
    assert main([*cmd, "--overwrite", "--max-cps", "1"]) == 0
    assert "Reduced reading time" in capsys.readouterr().err
    assert archive.read_bytes() == data
    previous = target.read_bytes()
    first["evidence"] = [[0, len(sample), 1, 2]]
    archive.write_bytes(
        gzip.compress(b"".join(json.dumps(v).encode() + b"\n" for v in (header, first, second)))
    )
    assert main([*cmd, "--overwrite"]) == 1
    assert target.read_bytes() == previous
    assert "speaker" in capsys.readouterr().err
    archive.write_bytes(data[:-5])
    assert main([*cmd, "--overwrite"]) == 1
    assert previous == target.read_bytes()
