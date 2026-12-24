from .syntax_cue import Cue
from .syntax_graph import shape


def coverage(x, cs):
    return {
        k: sum((max(0, min(e, b) - max(s, a)) for a, b in x.voice[k]))
        for left_index, r, s, e, _ in cs
        for k in range(left_index, r)
    }


def safe(x, cs, t):
    if cs[0].s < t[0].s or cs[-1].e > t[-1].e:
        return False
    if sum(c.e - c.s < 1000 for c in cs) > sum(c.e - c.s < 1000 for c in t):
        return False
    u = coverage(x, cs)
    v = coverage(x, t)
    if set(u) != set(v) or any((u[k] < a for k, a in v.items())):
        return False

    def dist(z):
        return {
            c.b: (max(0, x.T[c.b][0] - c.s), max(0, c.e - x.T[c.b - 1][1]))
            for c in z
            if c.b in x.split21
        }

    source = dist(t)
    if any(
        (
            key not in source or a > source[key][0] or b > source[key][1]
            for key, (a, b) in dist(cs).items()
        )
    ):
        return False
    return True


def clock(x, g, ok, blank, prior):
    if not blank:
        yield ()
        return
    c = blank[0]
    a, z = g.arr[g.ids[shape(c)]][-2:]
    opts = ok(x, c, a, z, g.tim, prior, False, g.extra)
    for s, e in sorted(opts, key=lambda q: (abs(q[0] - c.s) + abs(q[1] - c.e), q)):
        for tail in clock(x, g, ok, blank[1:], e):
            yield ((Cue(c.l, c.r, int(s), int(e), c.b),) + tail)
