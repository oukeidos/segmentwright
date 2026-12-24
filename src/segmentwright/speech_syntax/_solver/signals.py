from functools import lru_cache

import numpy as np

from . import digest as f5
from . import features
from . import geometry_api as en
from . import seams as speech5
from .inputs import get, meta6, rawdir, sha, text6, wave6
from .normalize import norm
from .profile import D

root = D / "raw/bridge"


def spec(k, v="S", dev="gpu"):
    q = wave6(k).parents[2] / "gpu" / k
    return (q / "S.align", q / "activity.npy", q / "moss.json", q / "channels.npz")


def readobs(k, v, dev="gpu"):
    tok, act, moss, chan = spec(k, v, dev)
    calls = None
    if chan.exists():
        with np.load(chan) as z:
            calls = {int(key): val for key, val in z.items()}
    return (get(tok), np.load(act), get(moss), calls)


def windows(jobs):
    return sorted({tuple(x) for j in jobs for x in j.get("cuts", []) if x})


def ident(k, v):
    return v + k if k.isdigit() else k


@lru_cache(maxsize=3)
def frames(k):
    features.wav = wave6
    return en.frames(k)


def init(k, v, dev="gpu"):
    p, n = rawdir(k)
    m = meta6(k)
    en.meta[k] = m
    c = speech5.Speech.__new__(speech5.Speech)
    c.name = ident(k, v)
    c.k = k
    c.key = v + n
    c.src = p
    c.w = wave6(k)
    c.meta = m
    c.ms = m["ms"]
    c.vad = m["vad"]
    c.pcm = m["pcm"]
    c.t = t = get(text6(k, v))["text"]
    tok, c.act, wins, c.calls = readobs(k, v, dev)
    c.g = g = en.mapgeo(k, t, tok)
    raw, bad = en.timeline(
        c.ms,
        c.vad,
        [(a, b) for i, j, a, b, s in tok],
        wins,
        frames(k),
        c.act.astype("f"),
        {i: val.astype("f") for i, val in c.calls.items()} if c.calls else None,
    )
    c.Z = Z = en.geo26(t, g, raw, tok)
    for z in Z.values():
        if z["l"] is not None:
            z["q"] = max(0, z["g"] - en.active(c.vad, z["l"], z["r"]))
    c.raw = [x for x in raw if x.get("rep") == x["id"]]
    rec, c.denied = en.attach(t, g, wins, c.raw, bad, Z)
    G = en.group(c.raw, Z)
    c.mapping = dict(windows=rec, denied=sorted(c.denied), jobs=en.jobs(G, c.vad, c.ms, wins))
    c.byid = {x["id"]: x for x in c.raw}
    c.moss = [x for x in c.raw if x["src"] == "moss"]
    c.calls = c.calls or {0: c.act}
    c.inputs = {str(f): sha(f) for f in [text6(k, v), wave6(k), *spec(k, v, dev)] if f.exists()}
    return (c, G)


__all__ = ["f5", "norm"]
