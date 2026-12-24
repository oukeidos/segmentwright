import time
import unicodedata
from types import SimpleNamespace

from . import phrase_input as old
from . import phrases as p
from . import signals as stack6
from . import voices as voice9


def setup_events(k):
    start = time.perf_counter()
    c, G, full, obs, opts, claims, amb, alloc, free, pending, holes, anchors, events = old.inputs(k)
    _, log = voice9.middle(c, events, obs, full)
    reps, dups = p.collapse(events)
    groups = voice9.build_groups(reps, dups, False)
    voice9.combine(groups, [z for z in log if z["state"] == "eligible"])
    owners = p.owner_rows(groups, obs)
    raw = voice9.rawpairs(c, obs)
    proxy = c
    if unicodedata.normalize("NFKC", c.t) == c.t:
        prefix = [0]
        for x in c.t:
            prefix.append(prefix[-1] + len(stack6.speech5.norm(x)))
        proxy = SimpleNamespace(t=c.t, span=lambda i, j: prefix[j] > prefix[i], ms=c.ms, g=c.g)
    return SimpleNamespace(
        c=c,
        log=log,
        rows=obs,
        opts=opts,
        claims=claims,
        amb=amb,
        alloc=alloc,
        free=free,
        pending=pending,
        holes=holes,
        anchors=anchors,
        groups=groups,
        owners=owners,
        raw=raw,
        pos=p.letters(c),
        dups=dups,
        proxy=proxy,
        shared=time.perf_counter() - start,
    )


def signature(v, src):
    return (
        v["kind"],
        v["i"],
        tuple(v["edge"]),
        tuple([src["a"], src["b"]] if src["over"] else []),
        v.get("tail", {}).get("i"),
    )


def halfopen(s, observation, holes):
    h = observation["h"]
    if any((a <= h <= b for a, b in s.holes)):
        return holes
    return [[a, b] for a, b in holes if h != b]


def one_event(s, g, ends, moved, T, holes, preserve):
    src = g["sources"][0]
    assigned = s.owners[g["id"]]
    e = voice9.make_event(
        s.c, g, assigned, ends, halfopen(s, src, holes), moved, T, s.pos, s.raw, "a"
    )
    if hasattr(s, "fixedges"):
        s.fixedges(e, ends, src)
    e["original_skip"] = list(e["skip"])
    e["retained"] = []
    if not preserve or e["hard"]:
        return e
    by = {signature(v, src): v for v in e["alternatives"]}
    for x in sorted(g["sources"][1:], key=lambda x: (x["h"], x["id"])):
        if not (x["M"] or x["D"]):
            continue
        q = voice9.enrich(s.c, x, assigned, ends, halfopen(s, x, holes), moved, T, s.pos)
        if hasattr(s, "fixedges"):
            s.fixedges(q, ends, x)
        extra = []
        for z in q["alternatives"]:
            if z["kind"] not in ("turn", "review"):
                continue
            key = signature(z, q)
            if key in by:
                ref = by[key].setdefault("duplicate_ids", [])
                if x["id"] not in ref:
                    ref.append(x["id"])
                continue
            new = dict(
                z,
                source_event=x["id"],
                source_members=x["members"],
                source_both=x["both"],
                overlap_source=[x["a"], x["b"]] if x["over"] else [],
            )
            if e.get("paired_offer") and e["middle"]["i"] < z["i"] < e["middle"]["j"]:
                new["score"][1] += 2
            extra.append(z["i"])
            e["alternatives"].append(new)
            by[key] = new
        if extra:
            e["skip"][1] = max(e["skip"][1], q["skip"][1])
        e["retained"].append(
            dict(
                id=x["id"], own_time=[x["a"], x["b"]], kind=q["claim"], skip=q["skip"], added=extra
            )
        )
    return e


def common(a, b, raw, rows):
    if (
        a["hard"]
        or b["hard"]
        or a.get("paired_offer")
        or b.get("paired_offer")
        or set(a["pair"]) & set(b["pair"])
    ):
        return
    if not (a["M"] and b["M"]):
        return
    if min(max(e["a"], e["b"]) for e in (a, b)) < max(min(e["a"], e["b"]) for e in (a, b)):
        return
    if a["both"] and b["both"] and (not set(a["both"]) & set(b["both"])):
        return

    def flanks(e):
        for name in e["members"]:
            if name not in raw:
                continue
            x, y = raw[name]
            if x["ambiguous"] or y["ambiguous"] or (not x["indices"]) or (not y["indices"]):
                continue
            left_index = x["indices"][-1] + 1
            r = y["indices"][0]
            if left_index <= r:
                yield (x["window"], left_index, r)

    for w, left_index, r in flanks(a):
        for u, f, t in flanks(b):
            if u == w or (left_index, r) != (f, t):
                continue
            if any(
                z["exact"]
                and z["indices"]
                and (left_index <= z["indices"][0] <= z["indices"][-1] < r)
                and (z["a"] < max(a["b"], b["b"]))
                and (z["b"] > min(a["a"], b["a"]))
                for z in rows
            ):
                continue
            xy = [
                {
                    v["i"]
                    for v in e["alternatives"]
                    if v["kind"] in ("turn", "review") and left_index <= v["i"] <= r
                }
                for e in (a, b)
            ]
            if all(xy):
                return dict(
                    windows=[w, u], between=[left_index, r], shared=sorted(set.intersection(*xy))
                )


def exclusive(es, s):
    for j, e in enumerate(es):
        if not e["M"]:
            continue
        for i in range(j):
            a = es[i]
            if reason := common(a, e, s.raw, s.rows):
                a.setdefault("conflict", {})[j] = reason
                e.setdefault("conflict", {})[i] = reason
    clubs = []
    for j, e in enumerate(es):
        if "conflict" not in e:
            continue
        club = next((g for g in clubs if all((i in e["conflict"] for i in g))), None)
        if club is None:
            clubs.append([j])
        else:
            club.append(j)
    for club in clubs:
        if len(club) > 1:
            debit = max(es[j]["skip"] for j in club)
            for j in club:
                es[j].update(debit=debit, club=club)


def generate(s, T, moved, holes, preserve, exclude):
    ends = p.endpoints(s.c, T)
    es = [one_event(s, g, ends, moved, T, holes, preserve) for g in s.groups]
    if exclude:
        exclusive(es, s)
    return es
