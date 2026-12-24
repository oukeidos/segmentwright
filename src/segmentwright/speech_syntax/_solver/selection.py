from itertools import pairwise

from . import risks as risk
from .cost_audit import timing


def price(r, cs):
    x = r.x
    if not cs or risk._valid(x, cs, r.dim):
        return None
    cost = 0
    last = 0
    short = False
    for c in cs:
        shape = (c.l, c.r, c.b)
        if shape not in r.ids:
            return None
        v, _, _, _, a, z = r.arr[r.ids[shape]]
        try:
            tm = timing(x, c, a, z, r.tim, last, short, r.extra)
        except AssertionError:
            return None
        cost += int(v) + int(tm)
        last = c.e
        short = c.e - c.s < 1000
    edges = {c.r for c in cs}
    splits = {c.b for c in cs if c.b}
    alts = []
    for h, (loss, pins) in enumerate(x.alternatives["paths"]):
        disp = cost + sum(
            900000 * int(x.Z[p]["g"] >= 650) if p in splits else 1800000 if p in r.roles else 900000
            for p in pins
            if p not in edges
        )
        alts.append((disp + loss * 450000, loss, h, disp, pins))
    joint, loss, h, v, pins = min(alts)
    return dict(idx=h, acoustic=loss, spans=pins, path=cs, display=v, joint=joint, via=[], ids=[])


def splice(r, previous, challenger, damage, priorlocks):

    def cuts(path):
        d = {(0, 0, False): 0, (r.x.N, -1, False): len(path)}
        for k, c in enumerate(path[:-1], 1):
            d[c.r, c.e, c.e - c.s < 1000] = k
        return d

    old = cuts(previous)
    new = cuts(challenger["path"])
    locked = priorlocks | lockpoints(r, challenger)
    shared = sorted(pt for pt in old.keys() & new.keys() if pt[0] not in locked)
    if len(shared) < 3:
        return None
    cs = []
    for L, U in pairwise(shared):
        revert = any((i <= U[0] and j >= L[0] for _, _, i, j in damage))
        cs.extend(previous[old[L] : old[U]] if revert else challenger["path"][new[L] : new[U]])
    out = tuple(cs)
    return out if out != previous and out != challenger["path"] else None


def lockpoints(r, v):
    return {int(r.arr[i][2]) for pack in v["via"] for i in pack[:-1]}


def decide(r, k, info, idx, previous, locks):
    x = r.x
    alts = list(info["alternatives"])
    initial = info["selected"]
    pre = None
    note = dict(kept_reason="original", winner=initial, selected=initial, previous=None)
    use = k > 0 and r.arm20 in ("G", "N", "T")
    prior = price(r, previous) if use else None
    if prior is not None:
        pre = len(alts)
        alts.append(prior)
    if use:
        q, note = risk.guard(x, idx, alts, pre, r.dim)
        if pre is not None and note["veto"][initial]:
            mixed = splice(r, previous, alts[initial], note["risks"][initial]["new"], locks)
            if mixed:
                trial = price(r, mixed)
                if trial is not None:
                    alts.append(trial)
                    q, note = risk.guard(x, idx, alts, pre, r.dim)
                    note["rollback"] = len(alts) - 1
        note["prior_valid"] = pre is not None
        note["selected"] = q
    else:
        q = initial
    win = alts[q]
    if q == pre:
        newlocks = locks
    elif q >= len(info["alternatives"]):
        newlocks = locks | lockpoints(r, alts[initial])
    else:
        newlocks = lockpoints(r, win)
    alerts = risk.inspect_path(x, idx, win["path"], previous)
    feedback = {p for p, z in alerts.items() if z["tier"] >= 2 or z.get("retry")}
    for p, z in alerts.items():
        if p in feedback:
            feedback.update(z.get("pair") or ())
    vetoed = {}
    if use and note["veto"][initial]:
        for p, z in risk.inspect_path(x, idx, alts[initial]["path"], previous).items():
            if z["new"] and z["tier"] >= 2:
                vetoed[p] = z
                feedback.update([p, *(z.get("pair") or [])])
    return (win, newlocks, note, alerts, vetoed, feedback)
