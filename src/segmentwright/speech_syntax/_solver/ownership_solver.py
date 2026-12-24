import resource
import time
import unicodedata
from copy import deepcopy
from types import SimpleNamespace

from . import phrases as p
from . import signals as stack6
from .interjections import combine, middle
from .ownership_search import select
from .phrase_input import emit, inputs
from .voices import build_groups, make_event, rawpairs


def work(k, versions):
    tstart = time.perf_counter()
    c, G, full, rows, opts, claims, ambiguous, alloc, free, pending, holes, anchors, events = (
        inputs(k)
    )
    proposed, log = middle(c, events, rows, full)
    reps, duplicates = p.collapse(events)
    raw = rawpairs(c, rows)
    pos = p.letters(c)
    proxy = c
    if unicodedata.normalize("NFKC", c.t) == c.t:
        prefix = [0]
        for x in c.t:
            prefix.append(prefix[-1] + len(stack6.speech5.norm(x)))
        proxy = SimpleNamespace(t=c.t, span=lambda i, j: prefix[j] > prefix[i], ms=c.ms, g=c.g)
    start = time.perf_counter()
    for arm in versions:
        assert arm in ("audit", "a", "b", "ab")
        tick = time.perf_counter()
        groups = build_groups(reps, duplicates, "b" in arm)
        logarm = deepcopy(log)
        if "a" in arm and arm != "audit":
            combine(groups, [m for m in logarm if m["state"] == "eligible"])
        owners = p.owner_rows(groups, rows)
        scores = []
        best = None
        count = 0
        for T, moved, active in p.assignments(c, opts):
            ends = p.endpoints(c, T)
            es = [
                make_event(c, g, owners[g["id"]], ends, holes, moved, T, pos, raw, arm)
                for g in groups
            ]
            picks, score, n = select(proxy, es, T, claims, rows)
            score = p.plus(score, p.scoretime(c, T, claims, holes, moved))
            count += n
            for _e, z in picks:
                assert z["i"] not in moved or moved[z["i"]] != moved.get(z["i"] - 1)
            scores.append(
                dict(
                    score=score,
                    choices=[x["id"] for x in active],
                    state=[(v["i"], v["kind"]) for e, v in picks],
                    transitions=n,
                )
            )
            if best is None or score < best[0]:
                best = (score, es, picks, T, moved, active)
            if len(scores) % 25 == 0:
                pass
        score, es, picks, T, moved, active = best
        assert all(
            e["selected"] and e["selected"]["kind"] == "turn" and (e["selected"]["i"] in e["both"])
            for e in es
            if e["hard"]
        )
        assert not any((u["range"][0] < z["i"] < u["range"][1] for u in active for _, z in picks))
        v, sp = p.presentation(c, T, claims, ambiguous, picks, rows, holes)
        assert "".join(q["text"] for q in v["timeline"]["spans"]) == c.t
        for e in es:
            z = e["selected"]
            if z and "tail" in z:
                assert e["paired_offer"] and any(
                    q["start"] == z["i"] and q["end"] == z["tail"]["i"] for q in sp
                )
        allocated = deepcopy(alloc)
        for u in allocated:
            if u["state"] == "offered":
                u["state"] = "allocated" if u in active else "other_allocation"
        tr = dict(
            anchors=anchors,
            observations=rows,
            allocated=allocated,
            shift=moved,
            unmatched=free,
            unknown=pending,
            hypotheses=scores,
            events=es,
            duplicate=duplicates,
            spans=sp,
            score=score,
            examined=count,
            middle=logarm if "a" in arm else [],
        )
        added = [e for e in es if e.get("paired_offer")]
        local = [e for e in es if any(z["local"] for z in e.get("readings", []))]
        stat = dict(
            shared=start - tstart,
            solve=time.perf_counter() - tick,
            arm=arm,
            k=k,
            requests=len(full),
            ms=p.total(full),
            hard=sum(e["hard"] for e in es),
            blocked=score[0],
            turns=sum((z["kind"] == "turn" for _, z in picks)),
            middle=len(added),
            paired=sum(bool(e["selected"] and "tail" in e["selected"]) for e in added),
            voices=len(local),
            chosen=sum(
                bool(e["selected"] and e["selected"].get("origin") == "acoustic") for e in local
            ),
            combined=sum("coincident" in g for g in groups),
            groups=len(groups),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            observations=len(rows),
            spans=len(sp),
            choices=sum(len(e["alternatives"]) for e in es),
            transitions=count,
            paths=len(scores),
        )
        emit(k, arm, v, tr, stat)
