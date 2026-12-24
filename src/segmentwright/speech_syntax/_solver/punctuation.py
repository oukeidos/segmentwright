"""Center punctuation probabilities by their tied rank within the current chunk."""

import bisect
import json
import time
from pathlib import Path

from .profile import D


def transform(raw, mode):
    vals = sorted(p for p in raw.values() if p is not None)

    def value(p):
        if p is None:
            return None
        if mode == "local":
            if len(vals) < 2 or vals[0] == vals[-1]:
                return 0.0
            return (bisect.bisect_left(vals, p) + bisect.bisect_right(vals, p) - len(vals)) / len(
                vals
            )
        if mode == "linear":
            return 2 * p - 1
        if mode == "raw":
            return p
        raise ValueError(mode)

    return {i: value(p) for i, p in raw.items()}


def run(w, arm, base=D):
    from . import display as lay
    from . import speech as sound22

    boot = lay.boot21
    g = boot.g
    assert w in lay.W and arm == "local"
    root = base / arm
    assert not (root / "out/03" / w).exists()
    if arm == "local":

        def make(work):
            assert work == w
            x = g.Source(w)
            x.split21 = set()
            x.strong21 = set()
            f = D / "input" / (w + ".json")
            raw = json.loads(f.read_bytes())
            assert raw["text"] == x.text
            rows = raw["scores"]
            probs = {int(i): v["p"] for i, v in rows.items()}
            assert set(probs) == set(range(1, x.N)) and all(
                (v is None or i in x.legal for i, v in probs.items())
            )
            vs = transform(probs, arm)
            doc = dict(
                text=x.text,
                scores={
                    str(i): dict(
                        available=True, inside=rows[str(i)]["inside"], usable=v is not None, L=v
                    )
                    for i, v in vs.items()
                },
            )
            orig = g.read

            def read(p):
                assert p == Path("text") / (w + ".json.gz")
                return doc

            try:
                g.read = read
                g.prepare(x, dict(direct=True, token="full", mark="full"))
            finally:
                g.read = orig
            x.ls = []
            x.ac = []
            x.zones = sorted(
                {
                    (m["i"], m["j"])
                    for m in x.middle
                    if (m["paired"] or m["separate"])
                    and m["i"] in x.legal
                    and (m["j"] in x.legal)
                    and (m["i"] < m["j"])
                }
            )
            return x

        boot.make_source = make

        def deny(*a, **k):
            raise RuntimeError("unexpected old scores")

    src = boot.make_source

    def monitored(*args):
        x = src(*args)
        sound22.store(
            root / "state" / (w + ".json.gz"),
            dict(
                scores=x.scores,
                term=x.term,
                conflict=x.conflict,
                turns=sorted(x.turns),
                text_sha=sound22.sha(x.text.encode()),
            ),
        )
        return x

    boot.make_source = monitored
    time.monotonic()
    sound22.run(w, "03", root=root)
    lay.render(w, "03", root=root)
