"""Align repeated recognizer observations, then resolve ownership and refine clocks."""

import gzip
import hashlib
import json
import wave
from pathlib import Path

from . import initial as old8
from . import limits as geometry14
from . import observations as env8
from . import ownership_solver as solve9
from . import phrase_clock as clock15
from . import retime_search as solve14
from . import separators as project14
from . import timeline as select14
from . import timeline_files as env14
from .observations import R as dest


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hear(k, cache):
    c, G = env8.fresh(k)
    with wave.open(str(env8.wave6(k))) as f:
        assert f.getparams()[:3] == (1, 2, 16000) and f.getnframes() == c.ms * 16
        assert hashlib.sha256(f.readframes(f.getnframes())).hexdigest() == c.pcm
    exp = old8.va.Trial(cache, c, "C", dest / "control" / k)
    base = exp.basic(G)
    old8.va.preparebase(c, G, base)
    c.probes = exp.probe(c.probes, "gaps")
    c.jobs = exp.probe(old8.va.stage4(c), "extra")
    assert not any(x["L"] for x in c.lm.values())
    cuts = sorted(((a, b) for m, a, b in exp.seen if m == "C"))
    answers = cache.ask(cuts)
    assert len(answers) == len(exp.seen) and all(isinstance(t, str) for t in answers.values())
    inp = dict(
        k=k,
        pcm=c.pcm,
        model="C",
        items=list(answers.items()),
        requests=exp.queries,
        inputs={
            str(p): digest(p) for p in [env8.wave6(k), env8.text6(k), *env8.spec(k)] if p.exists()
        },
    )
    rel = Path("input") / (k + ".json")
    env8.put(dest / rel, inp)


def package(k, c, g):
    t = env8.get(env8.text6(k))["text"]
    u = env8.readgz(env14.units(k, "P"))
    tr = env8.readgz(env14.trace(k, "P"))
    tl = u["timeline"]
    assert tl["pcm"] == c.pcm and "".join(s["text"] for s in tl["spans"]) == t == c.t
    turns = {s["end"]: s["edge_ms"] for s in tl["spans"] if s["right"]["kind"] == "turn"}
    z = {a["i"]: dict(l=a["at"][0], r=a["at"][1], q=a["q"], g=a["g"], J=a["J"]) for a in g}
    assert set(z) == set(range(1, len(t)))
    ev = []
    for e in tr["events"]:
        v = {
            key: e[key]
            for key in (
                "id",
                "both",
                "pool",
                "local",
                "M",
                "D",
                "silent",
                "contrary",
                "over",
                "a",
                "b",
            )
        }
        v["alternatives"] = [
            {key: a[key] for key in ("i", "reliable", "foreign")} for a in e["alternatives"]
        ]
        ev.append(v)
    support = [
        dict(start=i, end=i + 1, support=s["support"])
        for s in u["support"]
        for i in range(s["start"], s["end"])
    ]
    assert [s["start"] for s in support] == list(range(len(t)))
    d = dict(
        text=t,
        times=u["times"],
        support=support,
        turns=turns,
        Z=z,
        pcm=c.pcm,
        origin=int(c.meta["offset"]),
        D=c.ms,
        input=digest(env8.text6(k)),
        events=ev,
        **{key: tr[key] for key in ("fixed_support", "observations", "middle", "holes")},
    )

    def pack(group):
        rel = Path(group) / ("S" + k + ".json.gz")
        buf = json.dumps(
            d,
            ensure_ascii=False,
            sort_keys=group == "neutral",
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        data = gzip.compress(buf, 2, mtime=0)
        p = dest / rel
        p.parent.mkdir(exist_ok=True, parents=True)
        tmp = p.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.replace(p)
        return digest(p)

    pack("source")
    d = env8.readgz(dest / "source" / ("S" + k + ".json.gz"))
    T = d["times"]
    ids = [i for i, ch in enumerate(t) if env8.stack6.norm(ch)]
    geo = {a["i"]: a for a in g}
    for i in range(1, len(t)):
        if str(i) in d["turns"]:
            continue
        q = d["Z"][str(i)]
        left_index = max((a for a in ids if a < i), default=None)
        r = min((a for a in ids if a >= i), default=None)
        a = T[left_index][1] if left_index is not None else None
        b = T[r][0] if r is not None else None
        gap = max(0, b - a) if None not in (a, b) else 0
        if (a, b) != (q["l"], q["r"]):
            q["J"] = geo[i].get("old_J", 0)
        q.update(l=a, r=b, g=gap, q=max(0, gap - env8.stack6.en.active(c.vad, a, b)) if gap else 0)
    pack("neutral")
    hashes = {
        str(rel): digest(dest / rel)
        for rel in [
            Path("input") / (k + ".json"),
            Path("source") / ("S" + k + ".json.gz"),
            Path("neutral") / ("S" + k + ".json.gz"),
        ]
    }
    hashes["meta"] = hashlib.sha256(
        json.dumps(c.meta, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    env8.put(dest / "proof" / (k + ".json"), dict(k=k, sha256=hashes))


def derive(k):
    solve9.emit = emit
    inp = env8.get(dest / "input" / (k + ".json"))
    assert inp["k"] == k and all((digest(Path(f)) == z for f, z in inp["inputs"].items()))
    with env8.prepared_chunk(k):
        solve9.work(k, ["a"])
        select14.work(k)
        solve14.work(k)
        assert env8.readgz(env14.units(k, "S3R")) == env8.readgz(env14.units(k, "S2"))
        project14.correct(k, "P0")
        clock15.work(k)
        c, _ = env8.fresh(k)
    _, ledger = geometry14.measure(c, env8.readgz(env14.units(k, "P")))
    rel = Path("geometry/P") / (k + ".json.gz")
    env8.gz(dest / rel, ledger)
    package(k, c, env8.readgz(dest / rel))


def emit(k, a, v, tr, stat):
    env8.gz(env14.units(k, "A"), v)
    env8.gz(env14.trace(k, "A"), tr)
    env8.put(env14.cost(k, "A"), stat)
