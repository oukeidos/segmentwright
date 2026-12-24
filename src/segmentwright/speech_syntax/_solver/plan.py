from collections import defaultdict

from .clocks import Plan, ReservePlan
from .cue import C
from .profile import profile

INF = 1 << 57


def indexed(r):
    r.arr = [e for p in r.points for e in r.graph.get(p, ())]
    r.active = list(range(len(r.arr)))
    r.arr.extend(e for p in r.points for e in r.spare.get(p, ()))
    r.ids = {e[1:4]: k for k, e in enumerate(r.arr)}
    assert len(r.ids) == len(r.arr)
    r.by_start = defaultdict(list)
    for i, e in enumerate(r.arr):
        r.by_start[e[1]].append(i)


def newplan(r, pins, active, groups):
    x = r.x
    layout = profile(x.w)
    price = [0] * (x.N + 1)
    gap = price.copy()
    flags = price.copy()
    for p in pins:
        price[p] = 1800000 if p in r.roles else 900000
        if x.Z[p]["g"] >= 650:
            gap[p] = 900000
    for p in r.extra:
        flags[p] += 1
    for p in x.turns:
        flags[p] += 2
    reserved = getattr(r, "dead30", None)
    cls = ReservePlan if reserved is not None else Plan
    plan = cls(
        x.D,
        r.arr,
        r.tim.tolist(),
        flags,
        price,
        gap,
        active,
        groups,
        rate=layout.ms_per_char,
        width=r.max_chars,
        min_ms=layout.min_ms,
        max_ms=layout.max_ms,
    )
    if reserved is not None:
        x.dead30 = reserved
        plan.reserve_tail(reserved)
    return plan


def path(r, results):
    return tuple((C(r.arr[k][1], r.arr[k][2], s, e, r.arr[k][3]) for k, s, e, idx in results))
