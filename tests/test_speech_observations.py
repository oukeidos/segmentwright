"""Exercise acoustic preparation in a worker-local manifest with synthetic observations."""

import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import segmentwright


def test_chunk_preparation_is_scoped_to_one_derivation(tmp_path):
    (tmp_path / "chunks.json").write_text(json.dumps({"language": "en", "keys": ["1", "2"]}))
    # The solver binds its manifest at import. Keep it out of the test process.
    root = Path(segmentwright.__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve())],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(root)),
        check=True,
    )


def _exercise():
    from segmentwright.speech_syntax._solver import observations, observe

    class Chunk:
        pass

    loads = []
    template_refs = []
    copies = []

    def load(key):
        loads.append(key)
        chunk = Chunk()
        template_refs.append(weakref.ref(chunk))
        chunk.raw = [{"key": key, "votes": []}]
        return chunk, [chunk.raw[0]]

    def stage(key, *args):
        chunk, group = observations.fresh(key)
        assert chunk.raw[0] is group[0]
        assert group[0] == {"key": key, "votes": []}
        group[0]["votes"].append(key)
        copies.append(chunk)

    observations._load = load
    observations.get = lambda path: {"k": path.stem, "inputs": {}}
    observations.readgz = lambda path: {}
    observations.gz = lambda path, value: None
    observe.solve9.work = observe.select14.work = observe.solve14.work = stage
    observe.clock15.work = stage
    observe.project14.correct = lambda *args: None
    observe.geometry14.measure = lambda chunk, data: (None, {})

    def package(key, chunk, data):
        assert chunk.raw == [{"key": key, "votes": []}]
        copies.append(chunk)

    observe.package = package
    for key in ("1", "1", "2"):
        observe.derive(key)
        assert template_refs[-1]() is None
    assert loads == ["1", "1", "2"]
    assert len(set(copies)) == 15

    def stop(key):
        stage(key)
        raise RuntimeError("interrupted")

    observe.select14.work = stop
    try:
        observe.derive("1")
    except RuntimeError as exc:
        assert str(exc) == "interrupted"
    else:
        raise AssertionError("Expected an interruption")
    assert template_refs[-1]() is None
    stage("1")
    assert loads == ["1", "1", "2", "1", "1"]


if __name__ == "__main__":
    _exercise()
