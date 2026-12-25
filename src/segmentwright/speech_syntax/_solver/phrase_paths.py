from bisect import bisect_left
from collections import defaultdict

from . import phrases as p
from . import signals as stack6


def timed(x, y):
    return p.overlap(x["a"], x["b"], y["a"], y["b"])


def sources(s):
    exact = [r for r in s.rows if r["exact"] and len(r["indices"]) > 1 and (not r["ambiguous"])]
    asr = [r for r in exact if r["src"] == "cohere"]
    clocks = []
    unknown = []
    for x in s.rows:
        if x["src"] != "moss":
            continue
        ix = x["indices"]
        if x["ambiguous"] and x["full"] and (not x.get("pruned")):
            mates = [r for r in exact if r["src"] == "moss" and r["window"] == x["window"]]
            lo = max((r["indices"][-1] + 1 for r in mates if r["b"] <= x["a"]), default=None)
            hi = min((r["indices"][0] for r in mates if r["a"] >= x["b"]), default=None)
            if None not in (lo, hi):
                opts = [
                    w
                    for w in x["alt"]
                    if lo <= min(w) <= max(w) < hi and s.c.span(w[0], w[-1] + 1) == x["norm"]
                ]
                if len(opts) == 1:
                    ix = opts[0]
        if len(ix) < 2 or not (x["exact"] or ix != x["indices"]):
            continue
        partners = [y["id"] for y in asr if timed(x, y) and set(ix) <= set(y["indices"])]
        if not partners:
            unknown.append(x["id"])
            continue
        clocks.append(
            dict(
                id=x["id"],
                indices=ix,
                range=[ix[0], ix[-1] + 1],
                a=x["a"],
                b=x["b"],
                partners=partners,
                ordered=bool(x["ambiguous"]),
            )
        )
    return (clocks, unknown)


def missing(s, clocks):
    intervals = []
    records = []
    unmatched = [
        z
        for z in s.rows
        if z["src"] == "cohere" and len(z["norm"]) >= 2 and (not z["indices"]) and (not z["alt"])
    ]
    protected = p.union(
        [(z["a"], z["b"]) for z in s.rows if z["src"] == "moss" and z["indices"]]
        + [(x["a"], x["b"]) for x in clocks]
    )
    text = stack6.norm(s.c.t)
    for x in s.rows:
        if x["src"] != "moss" or x["indices"] or (not x["norm"]):
            continue
        rec = dict(id=x["id"], state="unclear", range=[x["a"], x["b"]])
        records.append(rec)
        if x["alt"] or len(x["norm"]) < 2 or x["norm"] in text:
            continue
        a, b = (x["a"], x["b"])
        other = [
            y["id"]
            for y in unmatched
            if timed(x, y) and (y["norm"] in x["norm"] or x["norm"] in y["norm"])
        ]
        if not other:
            continue
        L = [q for q in clocks if q["b"] <= a]
        H = [q for q in clocks if q["a"] >= b]
        if (
            not L
            or not H
            or max(L, key=lambda q: q["b"])["range"][1] > min(H, key=lambda q: q["a"])["range"][0]
        ):
            continue
        parts = p.subtract(p.inside(s.c, a, b), protected)
        if parts:
            rec.update(state="unassigned", partners=other, parts=parts)
            intervals += parts
    return (p.union(intervals), records)


def interpolate(ix, parts, T):
    n = p.total(parts)
    m = len(ix)
    if n < m:
        return

    def at(d, end):
        for a, b in parts:
            if d < b - a or (end and d <= b - a):
                return a + d
            d -= b - a
        return parts[-1][1]

    marks = {0: 0, m: n}
    for j, i in enumerate(ix):
        a, b = T[i]
        if a >= b or not any((left_index <= a < b <= r for left_index, r in parts)):
            continue
        for k, t in ((j, a), (j + 1, b)):
            if k in marks:
                continue
            d = sum((max(0, min(r, t) - left_index) for left_index, r in parts))
            if all(((d - q) * (1 if k > h else -1) >= abs(k - h) for h, q in marks.items())):
                marks[k] = d
    interp = sorted(marks)
    for x, y in zip(interp, interp[1:], strict=False):
        for j in range(x + 1, y):
            marks[j] = marks[x] + (marks[y] - marks[x]) * (j - x) // (y - x)
    return (
        {i: [at(marks[j], False), at(marks[j + 1], True)] for j, i in enumerate(ix)},
        len(interp) == 2,
    )


def proposals(s, clocks, holes):
    opts = []
    report = []
    T = s.c.g["M"]
    seen = set()
    for z in clocks:
        ix = z["indices"]
        a, b = (z["a"], z["b"])
        far = [i for i in ix if T[i][1] < a - 320 or T[i][0] > b + 320]
        wide = any(
            (T[r][0] - T[left_index][1] >= 900 for left_index, r in zip(ix, ix[1:], strict=False))
        )
        if not (far or wide or any((p.overlap(*T[i], x, y) for i in ix for x, y in holes))):
            continue
        q = dict(
            z,
            id="phrase-" + z["id"],
            far=far,
            wide=wide,
            against=sorted(
                {r["id"] for i in ix for r in s.claims[i] if not timed(z, r) and r["strength"] >= 2}
            ),
        )
        report.append(q)
        if any(ix[0] < i <= ix[-1] for e in s.groups if e["hard"] for i in e["hard_points"]):
            q["state"] = "hard"
            continue
        f = bisect_left(s.pos, ix[0])
        h = bisect_left(s.pos, ix[-1]) + 1
        if f:
            a = max(a, T[s.pos[f - 1]][1])
        if h < len(s.pos):
            b = min(b, T[s.pos[h]][0])
        for e in s.groups:
            if not e["hard"] or not a <= e["h"] <= b:
                continue
            if max(e["hard_points"]) <= ix[0]:
                a = max(a, e["b"])
            if min(e["hard_points"]) > ix[-1]:
                b = min(b, e["a"])
        parts = p.subtract(p.inside(s.c, a, b), holes)
        match = interpolate(ix, parts, T)
        if not match:
            q["state"] = "order_or_inactive"
            continue
        m, estimated = match
        key = tuple((i, *m[i]) for i in ix)
        if key in seen or any((m == y for x, y in s.opts)):
            q["state"] = "duplicate"
            continue
        if all(list(T[i]) == m[i] for i in ix):
            q["state"] = "unchanged"
            continue
        seen.add(key)
        q.update(state="offered", support=parts, estimated=estimated)
        opts.append((q, m))
    return (opts, report)


def quality(T, clocks, unassigned):
    by = defaultdict(list)
    for z in clocks:
        ix = z["indices"]
        a, b = (z["a"], z["b"])
        n = sum(p.overlap(*T[i], a, b) for i in ix)
        outside = sum(T[i][0] > b + 320 or T[i][1] < a - 320 for i in ix)
        by[tuple(ix)].append((int(outside > 0), outside, -n))
    return (
        [min(g) for g in by.values()],
        sum((p.overlap(a, b, x, y) for a, b in T for x, y in unassigned)),
    )


def narrow(s, es, T, path, clocks, moved):
    selected = [
        (j, z)
        for j, n in path
        for v in [es[j]["alternatives"][n]]
        for z in [v] + ([v["tail"]] if "tail" in v else [])
    ]
    ends = p.endpoints(s.c, T)
    audit = []
    for j, e in enumerate(es):
        if e.get("hard"):
            continue
        known = {(v["i"], tuple(v["edge"])) for v in e["alternatives"] if v["kind"] == "pause"}
        for v in list(e["alternatives"]):
            if v["kind"] != "pause":
                continue
            i = v["i"]
            x, y = v["edge"]
            left_index, r, u, w, _ = ends[i]
            prev = max((q["edge"][1] for m, q in selected if m != j and q["i"] < i), default=0)
            nxt = min((q["edge"][0] for m, q in selected if m != j and q["i"] > i), default=s.c.ms)
            if prev < x <= y < nxt:
                continue
            rec = dict(event=e["id"], i=i, wide=[x, y], between=[prev, nxt], offers=[])
            audit.append(rec)
            left = [(q["b"], q["id"]) for q in clocks if q["indices"][-1] == left_index]
            right = [(q["a"], q["id"]) for q in clocks if q["indices"][0] == r]
            for pos, edge, out in [(left_index, u, left), (r, w, right)]:
                if not out:
                    matches = [
                        q
                        for q in s.claims[pos]
                        if q["exact"]
                        and q["indices"][-1 if pos == left_index else 0] == pos
                        and (q["a"] <= edge <= q["b"])
                    ]
                    if {q["src"] for q in matches} == {"moss", "cohere"}:
                        out.append((edge, "verified_edge"))
            rec.update(left=left, right=right)
            for a, aa in left:
                for b, bb in right:
                    if not (
                        prev < a <= b < nxt and x <= a <= b <= y and ((i, (a, b)) not in known)
                    ):
                        continue
                    z = dict(
                        v,
                        edge=[a, b],
                        narrow=[aa, bb],
                        score=v["score"][:3]
                        + [max(0, a - u - 160) + max(0, w - b - 160), v["score"][4]],
                    )
                    known.add((i, (a, b)))
                    e["alternatives"].append(z)
                    rec["offers"].append([a, b])
    return audit
