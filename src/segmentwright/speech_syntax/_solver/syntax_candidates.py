import itertools

from .boundaries import blocks
from .profile import profile
from .syntax_cue import Cue
from .syntax_graph import edges


def cuespan(w, x, z):
    layout = profile(w)
    return all(
        max(layout.min_ms, layout.ms_per_char * (c.r - c.l)) <= c.e - c.s <= layout.max_ms
        for c in z
    )


def enumerate_region(w, x, graph, t, index, p):
    k = index
    c = t[k]
    wrap = p == c.b
    old = t[k : k + 1] if wrap else t[k : k + 2]
    left_index, h, s, e = (c.l, old[-1].r, c.s, old[-1].e)
    if any(left_index < v < h for v in x.turns):
        return
    breaks = {q for q in x.split21 if left_index < q < h}
    oldset = edges(old) - {h}
    frames = blocks(x)
    {u.b for u in old if u.b} & frames
    saved = oldset - {p} & frames
    layout = profile(w)

    def available(a, b):
        for price, y in graph.allcost.get((a, b), ()):
            if y == p or (y and layout.max_lines == 1):
                continue
            if max((b - y, y - a) if y else (b - a,)) > layout.standard:
                continue
            if not y and (not x.text[a:b].strip()):
                continue
            if y and (not (x.text[a:y].strip() and x.text[y:b].strip())):
                continue
            yield (y, price)

    def valid(tgt):
        new = edges(tgt) - {h}
        return (
            saved <= new and breaks <= new and (not new - oldset & x.turns) and cuespan(w, x, tgt)
        )

    def point(a):
        return (x.T[a - 1][1], x.T[a][0])

    if wrap or (
        not breaks
        and (
            not any(
                left_index < q < h and q != p and (q in frames) and (q not in oldset)
                for q in frames
            )
        )
    ):
        for y, price in available(left_index, h):
            seq = (Cue(left_index, h, s, e, y),)
            if valid(seq):
                yield (seq, price, 0)
    if wrap:
        return
    r = old[1]
    rate = layout.ms_per_char
    for j in sorted(t for t in graph.points if left_index < t < h and t != p):
        if any(min(p, j) < u < max(p, j) for u in frames):
            continue
        if abs(x.T[j][0] - x.T[p][0]) > 1000:
            continue
        a, b = point(j)
        low = s + max(layout.min_ms, rate * (j - left_index))
        high = e - max(layout.min_ms, rate * (h - j))
        if high < low:
            continue
        finish = min(high, max(low, a))
        start = min(high, max(finish, b))
        if max(abs(finish - a), abs(start - b)) > 120:
            continue
        delta = max(abs(finish - c.e), abs(start - r.s))
        for (f, v), (g, u) in itertools.product(available(left_index, j), available(j, h)):
            seq = (Cue(left_index, j, s, finish, f), Cue(j, h, start, e, g))
            if valid(seq):
                yield (seq, u + v, delta)
