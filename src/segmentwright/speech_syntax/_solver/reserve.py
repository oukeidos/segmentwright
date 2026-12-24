"""If the initial graph cannot finish, reserve time for the complete remaining path."""

from .capacity import DisplayCapacityError, tail_schedule
from .profile import profile


def deadlines(r, mode):
    assert mode == "chain"
    screens = (r.arr[i][1:3] for i in r.active)
    layout = profile(r.x.w)
    return tail_schedule(
        r.x.D,
        r.x.N,
        screens,
        layout.ms_per_char,
        min_ms=layout.min_ms,
        max_ms=layout.max_ms,
        strict_cps=layout.strict_cps,
    )


def install(mode, diag):
    from . import search as search

    def solve(r, p, h, ps):
        v, route = p.solve(3, search.INF)
        if route:
            return (p, v, route)
        if h or hasattr(r, "dead30"):
            raise DisplayCapacityError(f"No feasible display path for {r.dim}")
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
            raise DisplayCapacityError(f"No feasible display path for {r.dim} with reserved times")
        return (p, v, route)

    search.solve30 = solve
