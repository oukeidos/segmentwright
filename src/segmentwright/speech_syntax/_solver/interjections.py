from bisect import bisect_left
from collections import defaultdict

from . import phrases as p
from . import signals as stack6


def valid(c, i):
    return 0 < i < len(c.t) and i in c.Z and (i not in c.denied) and p.speech5.legal_text(c.t, i)


def middle(c, events, rows, full):
    pos = p.letters(c)
    T = c.g["M"]
    start = defaultdict(list)
    stop = defaultdict(list)
    ll = defaultdict(list)
    for z in rows:
        if z["indices"] and z["strength"] >= 2:
            start[z["indices"][0]].append(z)
            stop[z["indices"][-1]].append(z)
    for i in c.Z:
        if valid(c, i) and (j := bisect_left(pos, i)) and (j < len(pos)):
            ll[pos[j]].append(i)
    gaps = defaultdict(list)
    for e in c.raw:
        if e["src"] != "moss" or e["a"] >= e["b"]:
            continue
        x, y = e.get("original_sides", [e.get("left", []), e.get("right", [])])
        for i in x:
            for j in y:
                if i < j and valid(c, i) and valid(c, j):
                    gaps[i, j].append(e)
    candidates = defaultdict(set)
    for r in rows:
        ix = r["indices"]
        if not ix or not r["exact"] or r["ambiguous"]:
            continue
        n = bisect_left(pos, ix[-1]) + 1
        if n >= len(pos):
            continue
        for i in ll[ix[0]]:
            for j in ll[pos[n]]:
                if i < j and c.span(i, j) == r["norm"]:
                    candidates[i, j].add(r["id"])
    for pair, gg in gaps.items():
        for e in gg:
            if stack6.norm(full.get((e["a"], e["b"]), "")) == c.span(*pair):
                candidates[pair].add(f"cohere{e['a']}.{e['b']}")
    index = {r["id"]: r for r in rows}
    log = []
    accepted = []
    for (i, j), ids in sorted(candidates.items()):
        u, v = (bisect_left(pos, i), bisect_left(pos, j))
        if not u or v == len(pos):
            continue
        x, y = (pos[u], pos[v - 1])
        left_index, r = (pos[u - 1], pos[v])
        lo, hi = (T[x][0], T[y][1])
        left, right = (T[left_index][1], T[r][0])
        if hi <= lo:
            continue
        active = [
            index[h]
            for h in sorted(ids)
            if h in index and p.overlap(lo, hi, index[h]["a"], index[h]["b"])
        ]
        if not active:
            continue
        L = [t for t in stop[left_index] if t["b"] <= hi and t["b"] >= left - 950 and (t["a"] < lo)]
        F = [t for t in start[r] if t["a"] >= lo and t["a"] <= right + 950 and (t["b"] > hi)]
        group = [z for z in gaps[i, j] if z["a"] - 220 <= lo < hi <= z["b"] + 220]
        order = any(a["b"] <= b["a"] for a in L for b in F)
        probes = []
        for z in group:
            a, b = (z["a"], z["b"])
            cuts = [
                (a, b),
                (max(0, a - 240), min(c.ms, b + 240)),
                (max(0, a - 2900), min(c.ms, a + 80)),
                (max(0, b - 80), min(c.ms, b + 2900)),
            ]
            core, padded, lt, rt = [stack6.norm(full.get(h, "")) for h in cuts]
            text = c.span(i, j)

            def match(a, b):
                return max([0] + [k for k in range(1, min(len(a), len(b)) + 1) if a[-k:] == b[-k:]])

            m = match(c.span(max(0, i - 16), i), lt)
            n = match(c.span(j, j + 16)[::-1], rt[::-1])
            probes.append(
                dict(
                    id=z["id"],
                    cuts=cuts,
                    matches=[m, n],
                    exact=core == text,
                    pad=text in padded,
                    confirmed=core == text
                    and (text in padded and max(m, n) >= 2 or min(m, n) >= 2),
                )
            )
        paired = any(z["confirmed"] for z in probes)
        detached = bool(group) and order and any(z["src"] == "cohere" for z in active)
        separate = order and (
            any(t["src"] == "moss" for t in active)
            and any(t["src"] == "cohere" for t in active)
            or (
                lo - left >= 320
                and right - hi >= 320
                and (p.quiet(c, left, lo) >= 180)
                and (p.quiet(c, hi, right) >= 180)
            )
        )
        if not (paired or detached or separate):
            continue
        if not group and (not separate) or lo < left - 220 or hi > right + 220:
            continue
        rec = dict(
            i=i,
            j=j,
            raw=[lo, hi],
            adjacent=[left, right],
            middle=sorted(ids),
            flanks=[sorted(t["id"] for t in L), sorted(t["id"] for t in F)],
            original=[g["id"] for g in group],
            probes=probes,
            paired=paired,
            detached=detached,
            separate=separate,
        )
        rec["state"] = "pending"
        log.append(rec)
        if any(z["ambiguous"] for z in active) and (not order):
            rec["state"] = "ambiguous"
            continue
        nearest = [e for e in events if set(e["members"]) & set(rec["original"])]
        if not nearest:
            nearest = [
                e
                for e in events
                if not e["hard"]
                and (i in e["local"] or j in e["local"])
                and (e["a"] - 220 <= lo < hi <= e["b"] + 220)
                and (e["a"] < e["b"])
                and (p.overlap(lo, hi, e["a"], e["b"]) > 0)
            ]
        if not nearest:
            rec["state"] = "no_event"
            continue
        host = min(nearest, key=lambda e: (-int(e["rest"]), abs(e["h"] - (lo + hi) // 2), e["id"]))
        rec.update(host=host["id"], state="eligible")
        accepted.append(rec)
    return (accepted, log)


def combine(groups, proposals):
    owner = {z["id"]: e for e in groups for z in e["sources"]}
    byhost = defaultdict(list)
    for w in proposals:
        e = owner[w["host"]]
        if e["hard"]:
            w["state"] = "locked"
            continue
        byhost[e["id"]].append(w)
    for e in groups:
        candidates = byhost[e["id"]]
        if not candidates:
            continue

        def rank(w):
            return (w["paired"], w["detached"], w["separate"], all(w["flanks"]))

        best = max(map(rank, candidates))
        top = [w for w in candidates if rank(w) == best]
        for w in candidates:
            if rank(w) != best:
                w["state"] = "weaker"
            elif len(top) > 1:
                w["state"] = "ambiguous"
            else:
                w["state"] = "admitted"
                e["middle"] = w


def add_middle(e, ends, moved):
    m = e.get("middle")
    if not m:
        return
    i, j = (m["i"], m["j"])
    for q in (i, j):
        if q not in ends:
            return
        u, v = ends[q][:2]
        if u in moved and moved.get(u) == moved.get(v):
            return
    left, a = ends[i][2:4]
    b, right = ends[j][2:4]
    a0 = min(left, a)
    b1 = max(b, right)
    if not 0 < a0 <= a < b <= b1:
        return

    def step(q, edge):
        return dict(
            i=q,
            edge=list(edge),
            kind="review",
            score=[0, 0, 0, 0, 0],
            reliable=True,
            pair=[],
            same_phrase=[],
            foreign=0,
            origin="independent",
            middle=[i, j],
        )

    left_index = step(i, (a0, a))
    r = step(j, (b, b1))
    for v in [left_index, r]:
        known = [
            q
            for q in e["alternatives"]
            if q["i"] == v["i"] and q["kind"] == "turn" and (q["score"][1] == 0) and q["reliable"]
        ]
        if known:
            v.update(kind="turn", pair=known[0]["pair"])
    e["alternatives"].append(dict(left_index, tail=r))
    for v in e["alternatives"][:-1]:
        if i < v["i"] < j:
            v["score"][1] += 2
    for v in [left_index, r]:
        if not any(z["i"] == v["i"] and "tail" not in z for z in e["alternatives"]):
            e["alternatives"].append(dict(v, score=[0, 1, 0, 0, 0]))
    e["skip"][1] = max(e["skip"][1], 2)
    e["paired_offer"] = True
