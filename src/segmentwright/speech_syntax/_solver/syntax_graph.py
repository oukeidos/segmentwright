"""Reconstruct the selected path, retained alternatives and funded search steps."""

import functools
import gzip
import json

from .profile import D, profile


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes())


@functools.lru_cache(28)
def stage(p, w):
    return read(p / "layout/03" / w / (p.name + ".json.gz"))["stages"]


def shape(c):
    return (c[0], c[1], c[4])


def edges(t):
    return {k for c in t for k in [c[1], c[4]] if k}


def proc(w, d):
    from . import snapshot as z

    v = z.v
    p = root(w, d)
    q, s = z.blob(p / "sound/03" / w, 3)
    b = v.lay.Screen(q, d, "A")
    return (q, b, stage(p, w)[-1], v)


def paid(w, d):
    from . import snapshot as z

    x, b, last, v = proc(w, d)
    p = root(w, d)
    pay = {}
    r = None
    extra = set()
    n = 0
    di = read(p / "diagnostics" / (w + ".json"))["diag"]
    for k, s in enumerate(stage(p, w), 1):
        y, t = z.blob(p / "sound/03" / w, k)
        q = y if k != 3 else z.blob(p.parents[1] / "anchor/16x2/sound/03" / w, 3)[0]
        assert s["owner"] == t["owner"]
        if r is None or s["rebuild"]:
            prior = r
            r = v.lay.Screen(q, d, "A")
            if prior:
                pay = v.transfer(prior, r, pay, s["rebuild"])
                extra.intersection_update(r.points)
        else:
            r.x = q
        for m in s["requests"]:
            n += 1
            assert m["credit"] == n and m["steps"] <= 4096
            if m["op"] == "time":
                extra.add(m["site"])
                continue
            for c in m["children"]:
                assert list(r.arr[c["id"]]) == c["arc"]
            for g, *_ in m["packs"]:
                pay[tuple(g)] = n
        if k == 3 and any(z.get("kind") == "late" for z in di):
            prev = r
            r = b
            pay = v.transfer(prev, b, pay, None)
            extra.intersection_update(r.points)
        else:
            r.x = y
        assert len(pay) == s["opening"]
        for o in s["offers"]:
            assert v.witness(r, o["path"], pay, o["ids"]) is not None
        assert n == s["used"]
    assert r.ids == b.ids and r.arr == b.arr
    return (x, b, last, pay, extra)


def struct(seq):
    return tuple(shape(c) for c in seq)


def root(w, d):
    return D / "layout/result" / d


def dims(w):
    return profile(w).widths()
