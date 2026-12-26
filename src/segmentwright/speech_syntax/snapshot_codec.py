"""Translate a worker's private acoustic state to and from plain JSON data.

Only the export side ever opens a worker pickle. The archive carries no class
names, constructors, Python state protocol, or object references. On import
each field has a fixed meaning, including the few aliases used by the solver.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import pickle
import re
from collections import defaultdict
from pathlib import Path

# Resource ceilings per snapshot, independent of the search settings.
_MAX_BYTES = 32 << 20
_MAX_NODES = 1 << 20
_MAX_CHARS = 1 << 14
_FIELDS = frozenset(
    """raw w turns edges T Z legal left right voice flank join head tail mapped
    absent stats split21 strong21 options scores term conflict suspect hard phrase
    defend clash surface ls ac zones continuous28 same20 pairs20""".split()
)
_DERIVED = frozenset("text N D holes obs events middle graph alternatives tl".split())
_RAW = frozenset(
    """D Z events fixed_support holes input middle observations origin pcm
    support text times turns""".split()
)


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("Invalid acoustic snapshot")


class _WorkerReader(pickle.Unpickler):
    """Read only files produced inside this invocation's private worker tree."""

    def find_class(self, module, name):
        from ._solver.graph import Graph, Source

        for cls in (Source, Graph, defaultdict, list, set):
            if (module, name) == (cls.__module__, cls.__name__):
                return cls
        raise ValueError("Unexpected class in worker snapshot")


def _ordered(value):
    _require(type(value) in (set, frozenset))
    return sorted(value)


def read_worker_snapshot(path: Path):
    """Export a trusted worker snapshot. Never pass a user-supplied path here."""
    from ._solver.graph import Graph, Source

    with gzip.open(path, "rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    _require(len(data) <= _MAX_BYTES)
    x = _WorkerReader(io.BytesIO(data)).load()
    _require(type(x) is Source and vars(x).keys() == _FIELDS | _DERIVED)
    _require(type(x.graph) is Graph and x.graph.x is x)
    return x


def pack_snapshot(path: Path) -> dict:
    """Serialize the validated fields, without worker-specific objects."""
    x = read_worker_snapshot(path)
    # JSON converts tuples to arrays and integer position keys to strings.
    fields = {k: v for k, v in vars(x).items() if k in _FIELDS}
    encoded = json.dumps(fields, default=_ordered, ensure_ascii=False, allow_nan=False)
    _require(len(encoded.encode()) <= _MAX_BYTES)
    value = json.loads(encoded)
    # Do not save a state that would be rejected on replay.
    _check_json(value)
    _source(value)
    return value


def _check_json(value) -> None:
    """Bound the input tree before interpreting any dimensions or indices."""
    remaining = _MAX_NODES
    text_bytes = _MAX_BYTES

    def visit(v, depth):
        nonlocal remaining, text_bytes
        remaining -= 1
        _require(remaining >= 0 and depth <= 32)
        if type(v) is dict:
            for k, child in v.items():
                _require(type(k) is str and len(k) <= 256 and not k.startswith("__"))
                text_bytes -= len(k.encode())
                visit(child, depth + 1)
        elif type(v) is list:
            for child in v:
                visit(child, depth + 1)
        elif type(v) is str:
            _require(len(v) <= _MAX_BYTES)
            text_bytes -= len(v.encode())
        elif type(v) in (int, float):
            _require(abs(v) < 1 << 31 and math.isfinite(v))
        else:
            _require(v is None or type(v) is bool)
        _require(text_bytes >= 0)

    visit(value, 0)


def _array(value, length=None):
    _require(type(value) is list and (length is None or len(value) == length))
    return value


def _indexed(value, n):
    _require(type(value) is dict and len(value) <= n + 1)
    out = {}
    for k, item in value.items():
        _require(k.isascii() and k.isdecimal() and len(k) <= 5)
        pos = int(k)
        _require(str(pos) == k and pos <= n)
        out[pos] = item
    return out


def _positions(value, n):
    _require(all(type(i) is int and 0 <= i <= n for i in _array(value)))
    positions = set(value)
    _require(len(positions) == len(value))
    return positions


def _int_pair(value):
    a, b = _array(value, 2)
    _require(type(a) is type(b) is int)
    return a, b


def _pairs(value, n):
    pairs = []
    for row in _array(value):
        i, j = _int_pair(row)
        _require(0 < i < j < n)
        pairs.append((i, j))
    return pairs


def _stage(record, n, text, pcm):
    _require(type(record) is dict and record.keys() == {"timeline", "alt"})
    timeline, alt = record["timeline"], record["alt"]
    _require(type(timeline) is dict and timeline["pcm"] == pcm)
    prev = 0
    for row in _array(timeline["spans"]):
        end = row["end"]
        _require(
            type(end) is type(row["start"]) is int and prev < end <= n and row["start"] == prev
        )
        _int_pair(row["edge_ms"])
        _require(row["text"] == text[prev:end])
        prev = end
    _require(prev == n and type(alt) is dict)
    _require(alt.keys() == {"paths", "sites"} and 1 <= len(_array(alt["paths"])) <= 4)
    paths = []
    for row in alt["paths"]:
        cost, pins = _array(row, 2)
        _require(type(cost) is int and pins == sorted(_positions(pins, n)))
        _require(all(0 < p < n for p in pins))
        paths.append((cost, tuple(pins)))
    return {"timeline": timeline, "alt": {"paths": paths, "sites": _indexed(alt["sites"], n)}}


def _check_scores(x):
    n = x.N
    _require(x.Z.keys() == x.scores.keys() == set(range(1, n)))
    _require(x.term.keys() == set(range(1, n + 1)) and all(type(v) is int for v in x.term.values()))
    for z in x.Z.values():
        _require(type(z) is dict and z.keys() == {"l", "r", "q", "g", "J"})
        _require(all(type(z[k]) is int for k in ("q", "g", "J")))
        _require(all(z[k] is None or type(z[k]) is int for k in ("l", "r")))
    for s in x.scores.values():
        _require(type(s) is dict and s.keys() == {"available", "inside", "L", "source"})
        _require(type(s["available"]) is bool and type(s["inside"]) in (int, bool))
        _require(type(s["source"]) is str)
        _require(type(s["L"]) in (int, float) if s["available"] else s["L"] is None)


def _source(d):
    # graph has no dependency on the worker's current-directory profile.
    from ._solver.graph import Graph, Source

    _require(type(d) is dict and d.keys() == _FIELDS)
    raw = d["raw"]
    _require(type(raw) is dict and raw.keys() == _RAW)
    _require(re.fullmatch(r"[1-9][0-9]{0,9}", d["w"]) is not None)
    _require(type(raw["text"]) is str and 0 < len(raw["text"]) <= _MAX_CHARS)
    _require(type(raw["D"]) is int and raw["D"] > 0)
    _require(type(raw["origin"]) is int and raw["origin"] >= 0)
    _require(all(re.fullmatch(r"[0-9a-f]{64}", raw[k]) for k in ("input", "pcm")))
    x = Source.__new__(Source)
    x.w, x.raw, x.text, x.D = d["w"], raw, raw["text"], raw["D"]
    x.N = n = len(x.text)
    x.events, x.middle, x.holes = map(_array, (raw["events"], raw["middle"], raw["holes"]))
    x.obs = {}
    for o in _array(raw["observations"]):
        _require(type(o["id"]) is str and o["id"] not in x.obs)
        _require(all(type(i) is int and 0 <= i < n for i in _array(o["indices"])))
        x.obs[o["id"]] = o
    x.absent, x.stats, x.options = d["absent"], d["stats"], d["options"]
    _require(type(x.absent) is int and type(x.stats) is dict and type(x.options) is dict)
    x.legal = _positions(d["legal"], n)
    x.turns = _positions(d["turns"], n)
    x.split21 = _positions(d["split21"], n)
    x.edges = _indexed(d["edges"], n)
    _require(0 not in x.legal and n not in x.legal and x.turns | x.split21 <= x.legal)
    _require(x.turns == x.edges.keys() == _indexed(raw["turns"], n).keys())
    for pair in raw["turns"].values():
        _int_pair(pair)
    x.T = _array(d["T"], n)
    for pair in x.T:
        a, b = _int_pair(pair)
        _require(0 <= a <= b <= x.D)
    x.Z, x.scores, x.term = (_indexed(d[k], n) for k in ("Z", "scores", "term"))
    _check_scores(x)
    x.left, x.right = (_indexed(d[k], n) for k in ("left", "right"))
    for index in (x.left, x.right):
        _require(index.keys() == set(range(n)))
        _require(all(v is None or (type(v) is int and 0 <= v < n) for v in index.values()))
    x.voice = [[_int_pair(p) for p in _array(row)] for row in _array(d["voice"], n)]
    x.flank = defaultdict(list)
    for i, rows in _indexed(d["flank"], n).items():
        x.flank[i] = [tuple(_array(p, 6)) for p in _array(rows)]
    x.join = defaultdict(set, {i: set(_array(v)) for i, v in _indexed(d["join"], n).items()})
    x.mapped = defaultdict(set)
    for i, rows in _indexed(d["mapped"], n).items():
        x.mapped[i] = {tuple(_array(p, 2)) for p in _array(rows)}
    x.head, x.tail, x.defend = (
        {i: _int_pair(pair) for i, pair in _indexed(d[k], n).items()}
        for k in ("head", "tail", "defend")
    )
    x.phrase = {i: [_int_pair(p) for p in _array(v)] for i, v in _indexed(d["phrase"], n).items()}
    x.strong21, x.suspect, x.hard, x.clash, x.same20 = (
        _positions(d[k], n) for k in ("strong21", "suspect", "hard", "clash", "same20")
    )
    x.conflict = _indexed(d["conflict"], n)
    x.surface = _array(d["surface"], n + 1)
    _require(all(type(v) in (int, float) and 0 <= v <= n for v in x.surface))
    x.continuous28 = frozenset(_positions(d["continuous28"], n))
    x.pairs20, x.zones = set(_pairs(d["pairs20"], n)), _pairs(d["zones"], n)
    _require(1 <= len(_array(d["ac"])) <= 3)
    x.ac = [_stage(rec, n, x.text, raw["pcm"]) for rec in d["ac"]]
    x.ls = [_indexed(rec, n) for rec in _array(d["ls"], len(x.ac))]
    for ledger in x.ls:
        for i, entry in ledger.items():
            _require(type(entry) is dict)
            if "quality" in entry:
                ledger[i] = dict(entry, quality=tuple(_array(entry["quality"])))
    x.tl, x.alternatives = x.ac[-1]["timeline"], x.ac[-1]["alt"]
    x.graph = Graph(x)
    return x


def unpack_snapshot(value: object, path: Path) -> None:
    """Validate JSON and produce a fresh internal file in a private job directory."""
    try:
        _check_json(value)
        source = _source(value)
    except (TypeError, KeyError, IndexError, UnicodeError) as exc:
        raise ValueError("Invalid acoustic snapshot") from exc
    data = pickle.dumps(source, protocol=5)
    _require(len(data) <= _MAX_BYTES)
    path.write_bytes(gzip.compress(data, compresslevel=1, mtime=0))
