from collections import defaultdict

from .returns import Evidence
from .unicode import identity


def isolated(x):
    ev = Evidence(x)
    v = ev.view
    first = defaultdict(list)
    for o in x.obs.values():
        if (
            o["src"] != "cohere"
            or not o["indices"]
            or (not o["exact"])
            or o["ambiguous"]
            or (not o["left"])
        ):
            continue
        i = min(o["indices"])
        j = max(o["indices"])
        tail = v.pos(j)
        if (
            tail is None
            or not identity(o["text"])
            or identity(x.text[i : v.ends[tail]]) != identity(o["text"])
        ):
            continue
        p = v.at(i)
        if p is not None and v.after(p) == i:
            first[p].append(o)
    sites = sorted(ev.sites | {i for i in ev.locked if i is not None})
    for p, group in sorted(first.items()):
        if not ev.open(p):
            continue
        a, b = x.bounds(p)
        if not 320 <= b - a <= 1000 or x.Z[p]["q"] < 320:
            continue
        q = next((i for i in sites if i > p and (i in ev.locked or x.Z[i]["q"] >= 160)), None)
        if q is None or q in ev.locked:
            continue
        c, d = x.bounds(q)
        if None in (c, d) or not 0 < c - b <= 1000:
            continue
        if not any(o["a"] < c and b < o["b"] for o in group):
            continue
        if any(r["a"] < a and r["b"] > b for r in ev.rows):
            continue
        ons = [
            r
            for r in ev.rows
            if abs(b - r["a"]) <= 320
            and r["b"] >= c
            and r["indices"]
            and (not r["ambiguous"])
            and (min(r["indices"]) >= p)
        ]
        if not ons or any(min(o["indices"]) < q <= max(o["indices"]) for o in ons):
            continue
        yield dict(
            p=p,
            q=q,
            edges=[a, b, c, d],
            quiet=x.Z[p]["q"],
            moss=[r["id"] for r in ons],
            cohere=[o["id"] for o in group],
        )
