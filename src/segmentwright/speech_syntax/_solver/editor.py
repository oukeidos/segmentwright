"""Build a text-independent acoustic timeline, then a bounded display search."""

import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .profile import D, corpus, profile


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def get(f):
    return json.loads(gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes())


def sound(w):
    from . import acoustics as input41
    from . import alignment_index as obs22
    from . import graph_input as core

    k = corpus[w]["alias"]
    fr = D / "raw/front"
    bridge = D / "raw/bridge"
    path = bridge / "neutral" / ("S" + k + ".json.gz")
    proof = get(bridge / "proof" / (k + ".json"))["sha256"]
    assert sha(path) == proof["neutral/" + path.name]
    data = get(path)
    m = get(fr / "parts.json")[k]
    assert m["pcm"] == data["pcm"] and m["ms"] == data["D"]
    assert (
        data["text"]
        == get(D / "scores/input" / (w + ".json"))["text"]
        == get(fr / "preset" / (k + ".json"))["text"]
    )

    def obtain(p):
        assert p == Path("source") / (w + ".json.gz")
        return data

    def obs(x):
        assert x.text == data["text"]
        g = fr / "gpu" / k
        return (
            m["vad"],
            get(g / "S.align"),
            get(g / "moss.json"),
            {0: np.load(g / "activity.npy", allow_pickle=False)},
        )

    core.g.read = obtain
    obs22.source = obs
    fn = input41.lexical_cost
    input41.lexical_cost = lambda t, p: bool(fn(t, p))
    input41.run(w, "acoustics")


def render(w, dim):
    layout = profile(w)
    primary = layout.widths()[0]
    assert dim in layout.widths()
    from . import compose as reduced43

    time.monotonic()
    root = D / "layout"
    reduced43.render(w, dim, root, D / "acoustics/local", primary)
