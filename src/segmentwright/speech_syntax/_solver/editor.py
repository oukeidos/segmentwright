"""Build a layout-independent acoustic timeline from the job's observations."""

import numpy as np

from . import acoustics, alignment_index, graph, punctuation, relocation, speech
from .profile import D
from .unicode import View


def sound(key):
    front = D / "raw/front"
    bridge = D / "raw/bridge"
    path = bridge / "neutral" / f"S{key}.json.gz"
    proof = speech.read(bridge / "proof" / f"{key}.json")["sha256"]
    assert graph.sha(path.read_bytes()) == proof["neutral/" + path.name]
    data = speech.read(path)
    part = speech.read(front / "parts.json")[key]
    assert part["pcm"] == data["pcm"] and part["ms"] == data["D"]
    assert data["text"] == speech.read(front / "preset" / f"{key}.json")["text"]

    changes = acoustics.evidence(data)
    diag = [dict(kind="literal", changes=dict(changes))]
    x = graph.Source(key, data)
    # Preserve the source's original flank evidence before applying language rules.
    x.legal = set(View(x.text).slots.values()) | x.turns
    x.stats["legal"] = len(x.legal)
    x.split21 = set()
    x.strong21 = set()
    scores = punctuation.scores(x, speech.read(D / "scores/input" / f"{key}.json"))
    gpu = front / "gpu" / key
    observations = (
        part["vad"],
        speech.read(gpu / "S.align"),
        speech.read(gpu / "moss.json"),
        {0: np.load(gpu / "activity.npy", allow_pickle=False)},
    )
    index = alignment_index.Index(x, observations)
    moved = relocation.relocate(x, index, diag)
    graph.prepare(x, dict(direct=True, token="full", mark="full"), scores)
    x.ls = []
    x.ac = []
    x.zones = sorted(
        {
            (m["i"], m["j"])
            for m in x.middle
            if (m["paired"] or m["separate"])
            and m["i"] in x.legal
            and m["j"] in x.legal
            and m["i"] < m["j"]
        }
    )
    index.finalize(x)
    speech.run(x, index, moved, diag, D / "acoustics" / key)
