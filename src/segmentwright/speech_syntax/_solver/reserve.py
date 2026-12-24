"""If the initial graph cannot finish, reserve time for the complete remaining path."""

from .capacity import tail_schedule
from .profile import profile


def deadlines(r, mode):
    assert mode == "chain"
    screens = (r.arr[i][1:3] for i in r.active)
    return tail_schedule(r.x.D, r.x.N, screens, profile(r.x.w).ms_per_char)


def add(x, left_index, h, a, z, ts, last):
    if not hasattr(x, "dead30"):
        return []
    m = max(500, profile(x.w).ms_per_char * (h - left_index))
    goal = max(1000, m)
    cap = x.dead30[h]
    if last + m > cap:
        return []
    st = max(last, min(max(0, a - 120), x.D - goal))
    future = ts[h] if h < x.N else x.D
    tail = min(x.D, z + 240, max(future - 120, z) if future >= z else x.D)
    if max(st + goal, tail) <= cap:
        return []
    s = min(st, cap - m)
    return [(int(s), int(min(cap, s + 7000, max(s + m, z))))]


def install(mode, diag):
    from . import retain as retain28
    from . import schedule as clock29
    from . import search as search
    from . import timing as clock27

    def solve(r, p, h, ps):
        v, route = p.solve(3, search.INF)
        if route:
            return (p, v, route)
        if h or hasattr(r, "dead30"):
            raise ValueError("route still infeasible or inconsistent hypothesis")
        r.dead30 = deadlines(r, mode)
        p = search.newplan(r, ps, r.active, list(r.packs))
        v, route = p.solve(3, search.INF)
        diag.append(
            dict(
                kind="reserve",
                dim=r.dim,
                round=r.level,
                mode=mode,
                feasible=bool(route),
                initial_edges=len(r.active),
                schedule=r.dead30,
            )
        )
        if not route:
            raise ValueError("no route in fixed budget")
        return (p, v, route)

    search.solve30 = solve
    prev = clock27.times

    def times(r, edge, prior):
        current = prev(r, edge, prior)
        if not hasattr(r, "dead30"):
            return current
        _, left_index, h, _, a, z = edge
        return sorted(set(current) | set(add(r.x, left_index, h, a, z, r.tim, prior)))

    clock27.times = clock29.times = retain28.times = times
