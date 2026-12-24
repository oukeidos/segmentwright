from copy import copy

from . import display as lay
from .movement import scan

# These local evidence bounds belong to acoustic reassignment. They stay
# fixed across line widths, reading rates and per-chunk timing retries.
_MAX_SPAN = 16
_MIN_SUPPORT_MS_PER_CHARACTER = 100


def candidate(x, s, p, a, b, obs):
    if not x.scores[p]["inside"]:
        return
    i, j = (s["start"], s["end"])
    if not (0 < i < p < j < x.N and i in x.legal and j in x.legal and j - i <= _MAX_SPAN):
        return
    if set(range(i + 1, j)) & (x.turns | x.same20 | x.split21):
        return
    m = [o for o in obs if o["src"] == "moss"]
    left = [o for o in m if o["a"] < a < o["b"] < b]
    right = [o for o in m if a < o["a"] < b < o["b"]]
    if not left:
        return
    if (
        len({o["window"] for o in left}) >= 2
        and len(left) == len(m)
        and all(o["exact"] and o["indices"] == list(range(i, j)) for o in left)
    ):
        if j in x.turns | x.split21 | x.same20 or x.Z[j]["q"] < 1000:
            return
        end = max(o["b"] for o in left)
        if end < x.bounds(j)[0]:
            return dict(
                method="whole",
                i=i,
                p=p,
                j=j,
                lo=p,
                hi=j,
                start=a,
                end=end,
                edge=j,
                obs=[o["id"] for o in left],
            )
    if (
        not right
        or len(left) + len(right) != len(m)
        or j not in x.turns
        or (i in x.turns | x.split21 | x.same20)
    ):
        return
    if x.Z[i]["q"] < 1000 or any(o["right"] or o["indices"][-1] >= j - 1 for o in left):
        return
    if min(o["a"] for o in right) - max(o["b"] for o in left) < 1000:
        return

    def anchored(o):
        ids = o["indices"]
        return (
            o["right"]
            and ids[-1] == j - 1
            and (ids[0] >= i)
            and (ids == list(range(ids[0], j)))
            and (abs(o["b"] - x.bounds(j)[0]) < 480)
        )

    if not all(anchored(o) for o in right):
        return
    if any(
        len(set(left_index["indices"]) & set(r["indices"])) < 3
        for left_index in left
        for r in right
    ):
        return
    coh = [o for o in obs if o["src"] == "cohere" and a < o["a"] < b < o["b"] and anchored(o)]
    if not coh:
        return
    start = max(o["a"] for o in right)
    if b - start < _MIN_SUPPORT_MS_PER_CHARACTER * (p - i):
        return
    return dict(
        method="terminal",
        i=i,
        p=p,
        j=j,
        lo=i,
        hi=p,
        start=start,
        end=b,
        edge=i,
        obs=[o["id"] for o in left + right + coh],
    )


def opportunities(x):
    for args in scan(x):
        event = candidate(x, *args)
        if event:
            yield event


def apply33(x, e):
    i, j, p = (e["lo"], e["hi"], e["p"])
    start, end = (e["start"], e["end"])
    q = e["edge"]
    assert q not in x.turns | x.split21 | x.same20
    for n in range(i, j):
        x.voice[n] = []
        x.defend[n] = (start, end)
        x.clash.discard(n)
    for n in range(min(p, q), max(p, q) + 1):
        if n == q:
            a, b = x.bounds(n)
            if q < p:
                b = start
            else:
                a = end
            x.Z[n] = dict(x.Z[n], l=a, r=b, g=b - a)
            (row,) = [r for r in x.tl["spans"] if r["end"] == q]
            assert row["relation"] == "undetermined"
            row["edge_ms"] = [a, b]
        else:
            t = end if n == j else start
            x.Z[n] = dict(x.Z[n], l=t, r=t, q=0, g=0, J=0)
    g = lay.boot21.g
    fresh = copy(x)
    orig = g.read
    doc = dict(
        text=x.text,
        scores={
            str(k): dict(available=True, usable=v["available"], inside=v["inside"], L=v["L"])
            for k, v in x.scores.items()
        },
    )
    try:
        g.read = lambda _: doc
        g.prepare(fresh, x.options)
    finally:
        g.read = orig
    for n in range(i, j + 1):
        x.term[n] = fresh.term[n]
        x.hard.discard(n)
        x.conflict.pop(n, None)
        if n in fresh.hard:
            x.hard.add(n)
        if n in fresh.conflict:
            x.conflict[n] = fresh.conflict[n]
    assert x.ac[-1]["timeline"] == x.tl
