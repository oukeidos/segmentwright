import json
from functools import lru_cache

from . import gap_queries as probe
from . import geometry_api as en
from . import ownership as own
from . import seams as speech5
from . import turn_queries as p5
from .signals import root


def standard(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False))


@lru_cache(maxsize=20000)
def linguistic(t):
    return {i: dict(L=0.0, inside=0, z=None, available=False) for i in range(1, len(t))}


def preparebase(c, G, base):
    c.base = base
    c.d = root / "temp" / c.name
    c.logs = en.vote(G, c.Z, c.t, c.mapping["jobs"] if base else [], base)
    c.lm = linguistic(c.t)
    c.o = standard(en.decide(G, c.Z, c.denied, c.lm, c.t))
    c.raw = standard(c.raw)
    c.byid = {x["id"]: x for x in c.raw}
    c.moss = [x for x in c.raw if x["src"] == "moss"]
    c.g = standard(c.g)
    c.mapping = standard(c.mapping)
    c.probes = standard(probe.gaps(c))


def stage4(c):
    events, ends, locks, notes = own.update(c, True)
    c.line_domains = list(ends)
    points = sorted(p for p in c.Z if speech5.legal_text(c.t, p))
    promoted = own.review(c, events, [dict(ends=points + [len(c.t)])])
    for e in events:
        if e.pop("final_line", False):
            e["acoustic_review"] = True
    c.selected = {e["selected"]: e for e in events if e["selected"]}
    c.stage = dict(
        events=events,
        ends=sorted(c.selected) + [len(c.t)],
        locks={str(k): v for k, v in locks.items()},
        decisions=notes,
        turns=promoted,
    )
    jobs = p5.generate(c)
    p5.prioritize(c, jobs)
    return jobs


def attach(jobs, cache):
    for j in jobs:
        if "cuts" in j and all(not x or cache.get(tuple(x)) is not None for x in j["cuts"]):
            j["texts"] = [cache[tuple(x)] if x else "" for x in j["cuts"]]
