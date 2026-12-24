from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from unicodedata import normalize

from .unicode import View, identity, terminal, units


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


def pairs(x):
    by = defaultdict(dict)
    for o in x.obs.values():
        if o["src"] != "moss" or o.get("window") is None:
            continue
        try:
            k = int(
                next(
                    (o[key] for key in ("idx", "ordinal", "index") if o.get(key) is not None),
                    o["id"].rsplit(".", 1)[-1],
                )
            )
        except (ValueError, IndexError):
            continue
        rows = by[o["window"]]
        rows[k] = o if k not in rows else None
    for rows in by.values():
        for k, a in rows.items():
            b = rows.get(k + 1)
            if not a or not b or a["b"] > b["a"]:
                continue
            if any(o.get("speaker") in (None, "") for o in (a, b)) or a["speaker"] == b["speaker"]:
                continue
            yield (a, b, rows.get(k - 1), rows.get(k + 2))


def opportunities(x):
    v = View(x.text, x.legal)
    votes = defaultdict(set)
    for a, b, _, _ in pairs(x):

        def supports(o):
            return any(
                any((s < o["b"] and e > o["a"] for s, e in x.voice[i]))
                for i in _links(v, o).values()
            )

        if not supports(a) or not supports(b):
            continue
        low, high = (max(a["indices"]) + 1, min(b["indices"]))
        pos = [p for p in x.split21 if low <= p <= high]
        if len(pos) != 1:
            continue
        (p,) = pos
        if p in x.turns | x.same20 or v.at(p) != p:
            continue
        s, e = x.bounds(p)
        if (
            None not in (s, e)
            and s <= e
            and (abs(e - b["a"]) < 480)
            and (s - 480 < a["b"] <= e + 160)
        ):
            votes[p].add(a["window"])
    return {p for p, windows in votes.items() if len(windows) >= 2}


def mids(x):
    v = View(x.text, x.legal)
    found = defaultdict(set)
    locked = {v.at(p) for p in x.turns | x.split21 | x.same20}
    for o in x.obs.values():
        if o["src"] != "moss" or o.get("window") is None:
            continue
        links = _links(v, o)
        if not links:
            continue
        text = o["text"]
        offsets = _projection(text, o["norm"])
        for k, (a, b) in enumerate(pairwise(offsets)):
            if k not in links or k + 1 not in links or (not v.adjacent(links[k], links[k + 1])):
                continue
            if not any(terminal(text, j) for j in range(a[1], b[0])):
                continue
            p = v.at(links[k + 1])
            if p is None or p in locked:
                continue
            found[p].add(o["window"])
    return found


def _edge(v, o, links, first):
    key = 0 if first else len(o["norm"]) - 1
    pos = min(o["indices"]) if first else max(o["indices"])
    if links.get(key) != pos:
        return False
    ids = set(o["indices"])
    step = 1 if first else -1
    i = j = v.pos(pos)
    while 0 <= j + step < len(v.steps) and v.starts[j + step] in ids:
        j += step
        key += step
        if links.get(key) != v.starts[j]:
            return False
    phrase = identity(v.t[v.starts[min(i, j)] : v.ends[max(i, j)]])
    raw = identity(o["text"])
    return bool(phrase) and (raw.startswith(phrase) if first else raw.endswith(phrase))


def points(x):
    v = View(x.text, x.legal)
    support = defaultdict(lambda: [set(), set()])
    spans = mids(x)
    if not spans:
        return
    for o in x.obs.values():
        if o["src"] != "cohere" or o["ambiguous"] or (not o["indices"]):
            continue
        links = _links(v, o)
        left_index, h = (min(o["indices"]), max(o["indices"]))
        if o["left"] and _edge(v, o, links, True) and (abs(x.T[left_index][0] - o["a"]) < 480):
            support[v.at(left_index)][0].add(o["id"])
        if o["right"] and _edge(v, o, links, False) and (abs(o["b"] - x.T[h][1]) < 480):
            support[v.at(h + 1)][1].add(o["id"])
    for p in sorted(spans):
        starts, ends = support[p]
        z = x.Z[p]
        yield dict(
            p=p,
            m=len(spans[p]),
            left=len(ends),
            right=len(starts),
            q=z["q"],
            g=z["g"],
            L=x.scores[p].get("L"),
        )


def choices(x, t, m):
    if m == "unmarked":
        hits = opportunities(x)
        for i, r in enumerate(t):
            if r.b and r.b in hits:
                yield (i, i + 1, r.b, 0, 0)
    elif m == "paired":
        for row in points(x):
            if not (row["q"] > 0 and row["left"] and row["right"]):
                continue
            p = row["p"]
            for i, r in enumerate(t):
                if not (i and r.b and (r.l < p < r.b < r.r) and (not t[i - 1].b)):
                    continue
                if r.l not in x.turns | x.same20 and x.Z[r.l]["q"] < 1000:
                    yield (i - 1, i + 1, p, r.l, r.b)
                break
    else:
        raise ValueError("Only the adopted 033 modes are installed")


def actions(x, path, ops):
    result = []
    for mode in ops:
        for i, j, p, b, d in choices(x, path, mode):
            left_index, h = (path[i].l, path[j - 1].r)
            result.append(
                dict(
                    mode=mode,
                    l=left_index,
                    h=h,
                    p=p,
                    shapes=[(left_index, p, b), (p, h, d)],
                    prior=path[i:j],
                )
            )
    return result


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


def install():
    from . import apply_moves as move33

    move33.scan, move33.candidate, move33.opportunities = (scan, candidate, moves)
