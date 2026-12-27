from collections import defaultdict
from functools import lru_cache
from unicodedata import normalize

from .unicode import View, identity, units


@lru_cache(2048)
def _projection(text, norm):
    offsets = []
    for a, b in units(text):
        for c in normalize("NFKC", text[a:b]):
            if c.isalnum():
                offsets.append((a, b))
    if len(offsets) != len(norm):
        return ()
    return tuple(offsets)


def _links(view, o):
    if o["ambiguous"] or not o.get("matches"):
        return {}
    raw = o["text"]
    offsets = _projection(raw, o["norm"])
    out = {}
    prev = -1
    for k, i in o["matches"]:
        if not 0 <= k < len(offsets) or k in out or i <= prev:
            return {}
        prev = i
        ix = view.pos(i)
        if ix is None:
            continue
        a, b = offsets[k]
        left_index, h = view.steps[ix]
        if left_index == i and identity(raw[a:b]) == identity(view.t[left_index:h]):
            out[k] = i
    return out


def scan(x):
    v = View(x.text, x.legal)
    for p in sorted(set(x.Z) - (x.turns | x.split21 | x.same20)):
        if not 0 < p < x.N or x.Z[p]["q"] < 1000 or (not x.scores[p]["inside"]):
            continue
        a, b = x.bounds(p)
        if None in (a, b) or b - a < 1000:
            continue
        span = next((s for s in x.tl["spans"] if s["start"] < p < s["end"]), None)
        if not span:
            continue
        prev, nxt = (v.before(p), v.after(p))
        if not v.adjacent(prev, nxt) or v.ends[v.pos(prev)] > p:
            continue
        obs = [
            o
            for o in x.raw["observations"]
            if not o["ambiguous"] and {prev, nxt} <= set(o["indices"])
        ]
        yield (span, p, a, b, obs)


def candidate(x, s, p, a, b, obs):
    i, j = (s["start"], s["end"])
    fixed = x.turns | x.split21 | x.same20
    if not (0 < i < p < j < x.N and {i, j} <= x.legal and (j in x.turns)):
        return
    if i in fixed or any(i < k < j for k in fixed) or x.Z[i]["q"] < 1000:
        return
    if not x.scores[p]["inside"] or not any(
        row["end"] == i and row["relation"] == "undetermined" for row in x.tl["spans"]
    ):
        return
    v = View(x.text, x.legal)
    prev, nxt = (v.before(p), v.after(p))
    if not v.adjacent(prev, nxt) or prev < i or nxt >= j:
        return

    def crosses(o):
        links = _links(v, o)
        return any((u == prev and links.get(k + 1) == nxt for k, u in links.items()))

    def anchored(o):
        if not o["right"] or not o["indices"] or min(o["indices"]) < i:
            return False
        last = x.bounds(j)[0]
        if last is None or abs(o["b"] - last) >= 480:
            return False
        start = min(o["indices"])
        links = _links(v, o)
        expected = v.span(start, j)
        if list(links.values()) != expected or not expected:
            return False
        k = len(o["norm"]) - len(expected)
        if list(links) != list(range(k, len(o["norm"]))):
            return False
        raw = o["text"]
        left_index = _projection(raw, o["norm"])[k][0]
        return identity(raw[left_index:]) == identity(x.text[start:j])

    moss = [o for o in obs if o["src"] == "moss" and crosses(o)]
    left = [o for o in moss if o["a"] < a < o["b"] < b]
    right = [o for o in moss if a < o["a"] < b < o["b"]]
    if not left or not right or len(left) + len(right) != len(moss):
        return
    if any(o["right"] or max(o["indices"]) >= v.before(j) for o in left):
        return
    if min(o["a"] for o in right) - max(o["b"] for o in left) < 1000:
        return
    if not all(anchored(o) for o in right):
        return
    cohere = [
        o
        for o in obs
        if o["src"] == "cohere"
        and a < o["a"] < b < o["b"]
        and crosses(o)
        and o["right"]
        and (abs(o["b"] - x.bounds(j)[0]) < 480)
        and (_links(v, o).get(len(o["norm"]) - 1) == v.before(j))
        and (min(o["indices"]) >= i)
    ]
    if not cohere:
        return
    start = max(o["a"] for o in right)
    if x.bounds(i)[0] is None or not x.bounds(i)[0] <= start < b:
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
        obs=sorted(o["id"] for o in left + right + cohere),
    )


def moves(x):
    by = defaultdict(list)
    for args in scan(x):
        e = candidate(x, *args)
        if e:
            by[e["i"], e["j"]].append(e)
    for _, group in sorted(by.items()):
        if len(group) == 1:
            yield group[0]
