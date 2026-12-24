"""Synthetic worker state and the data-only acoustic archive boundary."""

import gzip
import json
import pickle
from collections import defaultdict

import pytest

from segmentwright.speech_syntax import snapshot_codec as codec


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    pytest.importorskip("regex")
    from segmentwright.speech_syntax._solver import graph

    raw = {
        "text": "A B",
        "pcm": "a" * 64,
        "input": "b" * 64,
        "origin": 0,
        "D": 2400,
        "times": [[0, 500], [500, 1000], [1000, 2000]],
        "turns": {},
        "Z": {str(i): dict(l=500, r=1000, g=500, q=0, J=0) for i in (1, 2)},
        "support": [dict(start=0, end=1, support=[[0, 500]])],
        "fixed_support": [],
        "observations": [
            dict(id="a", indices=[0, 1], ambiguous=False, src="sample", left=True, right=True)
        ],
        "events": [],
        "middle": [],
        "holes": [],
    }
    monkeypatch.setattr(graph, "read", lambda path: raw)
    x = graph.Source("1")
    x.split21, x.strong21 = {1}, set()
    x.options = {"token": "full"}
    x.scores = {i: dict(available=False, inside=0, L=None, source="sample") for i in (1, 2)}
    x.term = {1: 1, 2: 2, 3: 0}
    x.conflict, x.suspect, x.hard = {}, set(), set()
    x.flank[1].append(("a", "b", False, 500, 1000, True))
    x.phrase, x.defend, x.clash = {1: [(0, 500)]}, {0: (0, 500)}, set()
    x.surface = [0, 0.5, 1.0, 1.5]
    x.graph = graph.Graph(x)
    x.ls = [{1: {"quality": (1, 2, 3, 4)}}]
    x.tl = dict(pcm=raw["pcm"], spans=[dict(start=0, end=3, text=x.text, edge_ms=[2400, 2400])])
    x.alternatives = dict(paths=[(1, (1,)), (2, ())], sites={1: {}})
    x.ac = [dict(timeline=x.tl, alt=x.alternatives)]
    x.zones, x.pairs20, x.same20, x.continuous28 = [(1, 2)], {(1, 2)}, set(), frozenset({1})
    source = tmp_path / "generated.bin.gz"
    source.write_bytes(gzip.compress(pickle.dumps(x, protocol=5)))
    return x, codec.pack_snapshot(source)


def test_json_round_trip_restores_positions_types_and_solver_aliases(snapshot, tmp_path):
    x, packed = snapshot
    wire = json.dumps(packed, allow_nan=False)
    assert "segmentwright." not in wire and "graph" not in packed
    assert packed["raw"]["text"] == "A B"
    target = tmp_path / "replay.bin.gz"
    codec.unpack_snapshot(json.loads(wire), target)
    # Mirror the private worker consuming the newly encoded file.
    y = pickle.loads(gzip.decompress(target.read_bytes()))
    assert type(y) is type(x) and vars(y).keys() == vars(x).keys()
    for name, item in vars(x).items():
        if name != "graph":
            assert type(vars(y)[name]) is type(item)
            assert vars(y)[name] == item
    assert y.graph.x is y and y.graph.get((0, 2)) == x.graph.get((0, 2))
    assert y.tl is y.ac[-1]["timeline"] and y.alternatives is y.ac[-1]["alt"]
    assert y.obs["a"] is y.raw["observations"][0]
    assert y.join.default_factory is y.mapped.default_factory is set
    assert y.flank.default_factory is list
    assert codec.pack_snapshot(target) == packed


@pytest.mark.parametrize(
    "key,value",
    [
        ("__class__", "arbitrary"),
        ("graph", {"x": "self"}),
        ("w", "../1"),
        ("legal", [True]),
        ("T", [[0, 1]]),
        ("surface", [0, 0, float("nan"), 1]),
        ("Z", {"01": {}, "2": {}}),
        ("Z", {"1": {"q": "unexpected"}, "2": {}}),
        ("scores", {"1": {}, "2": {}}),
        ("voice", [[["unexpected", 500]], [], []]),
        ("left", {"0": 10000000, "1": 0, "2": 1}),
        ("zones", [[1, 0]]),
        ("ac", []),
        ("ls", [{"1": {"__reduce__": ["anything"]}}]),
        ("stats", {"arbitrary": defaultdict(list)}),
    ],
)
def test_invalid_fields_are_rejected_before_writing(snapshot, key, value, tmp_path):
    _, packed = snapshot
    packed[key] = value
    target = tmp_path / "invalid"
    with pytest.raises(ValueError, match="snapshot"):
        codec.unpack_snapshot(packed, target)
    assert not target.exists()


def test_replay_never_reads_pickle_or_calls_python_object_hooks(snapshot, tmp_path, monkeypatch):
    _, packed = snapshot

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected deserialization during replay")

    class Unexpected:
        __reduce__ = forbidden

    monkeypatch.setattr(codec, "_WorkerReader", forbidden)
    monkeypatch.setattr(pickle, "loads", forbidden)
    monkeypatch.setattr(pickle, "load", forbidden)
    target = tmp_path / "invalid"
    for payload in (b"pickle", Unexpected()):
        packed["raw"]["observations"][0]["payload"] = payload
        with pytest.raises(ValueError):
            codec.unpack_snapshot(packed, target)
    assert not target.exists()
    del packed["raw"]["observations"][0]["payload"]
    # Opaque strings stay ordinary text, even when they look like encoded data.
    packed["raw"]["observations"][0]["text"] = "gAVOLg=="
    codec.unpack_snapshot(packed, target)
    assert target.exists()


def test_reject_excessive_recursion_and_resource_claims(snapshot, tmp_path):
    _, packed = snapshot
    target = tmp_path / "invalid"
    nested = []
    for _ in range(100):
        nested = [nested]
    for payload in (nested, [1 << 90], [float("inf")]):
        packed["raw"]["events"] = payload
        with pytest.raises(ValueError):
            codec.unpack_snapshot(packed, target)
    assert not target.exists()


def test_export_rejects_an_unrecognized_worker_class(tmp_path):
    pytest.importorskip("regex")
    path = tmp_path / "unknown.bin.gz"
    path.write_bytes(gzip.compress(pickle.dumps(complex(1, 2))))
    with pytest.raises(ValueError, match="Unexpected class"):
        codec.pack_snapshot(path)
