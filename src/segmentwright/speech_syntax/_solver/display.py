import gzip
import pickle
import resource
import time

from . import acoustic_source as boot21
from . import display_checks as bc
from . import offers as old
from . import risks as risk
from .alternatives import transfers
from .cost_audit import breakdown
from .graph import sha
from .profile import profile
from .rebuild import Screen
from .scope import W
from .selection import decide
from .speech import canonical, read, stamp, store, table


def render(w, arm, root=None, dim=None, dest=None, caps=None):
    if dim is None:
        dim = profile(w).widths()[0]
    dest = root if dest is None else dest
    t = time.perf_counter()
    cpu = time.process_time()
    src = root / "sound" / arm / w
    primary = True
    r = None
    alerts = {}
    locks = set()
    prev = None
    stages = []
    last = None
    readcost = audit = 0
    for k in range(3):
        st = time.perf_counter()
        ref = read(src / f"{k + 1}.json.gz")
        data = (src / f"{k + 1}.bin.gz").read_bytes()
        assert ref["snapshot"] == sha(data)
        x = pickle.loads(gzip.decompress(data))
        assert stamp(table(x)) == stamp(ref["table"])
        token = stamp([sorted(x.turns), sorted(x.split21)])
        n = (x.D + 29999) // 30000
        lim = n * (2 << k) if caps is None else caps[k][1]
        cap = caps[k][2] if caps else None
        readcost += time.perf_counter() - st
        final = x
        if k == 2:
            x = fetch(w, 3)[0]
        token = stamp([sorted(x.turns), sorted(x.split21)])
        idx = risk.catalog(x)
        changed = ref["clock_changed"] or (last is not None and token != last)
        rebuild = {}
        if r is None:
            r = Screen(x, dim, "A")
        elif changed:
            prior = r
            r = Screen(x, dim, "A")
            rebuild = transfers(prior, r)
            del prior
        else:
            r.x = x
        last = token
        r.changed20 = changed
        r.prepare20(k, alerts, cap)
        before = len(r.log)
        r.until(lim, float("inf"))
        assert len(r.log) <= lim and (not caps or r.tally["checked"] <= cap)
        if k == 2:
            x = final
            r, idx, info, (win, locks, note, alerts, vetoed, ignore) = after(
                r, x, k, idx, prev, locks, alerts, cap, primary, w
            )
        else:
            info = r.finish(exact=False)
            win, locks, note, alerts, vetoed, ignore = decide(r, k, info, idx, prev, locks)
        alerts = {**vetoed, **alerts}
        prev = win["path"]
        ta = time.perf_counter()
        assert not risk._valid(x, prev, dim)
        assert x.split21 | x.turns <= {p for c in prev for p in (c.r, c.b)}
        support = bc.support(x)
        ts = [v[0] if v else x.T[i][0] for i, v in enumerate(support)]
        static = {}
        for v in info["alternatives"]:
            breakdown(x, arm, {**v, "_extra": info["time_sites"]}, k, ts, support, static)
        bc.verify_display(x, dim, k + 1, prev)
        assert stamp(table(x)) == stamp(ref["table"])
        assert all(
            q["steps"] <= 4096 and len(q["children"]) <= 4 and (len(q.get("packs", ())) <= 4)
            for q in r.log[before:]
        )
        stages.append(
            dict(
                round=k + 1,
                owner=ref["owner"],
                audio=ref["spent"],
                used=len(r.log),
                checks=r.tally["checked"],
                opening=len(r.packs),
                prep=r.tally["prep"],
                sig=stamp(prev),
                rows=len(prev),
                marks=sum(c.b in x.turns for c in prev),
                chosen=win["idx"],
                offers=[old.summarize(v) for v in info["alternatives"]],
                risks=alerts,
                rebuild=rebuild,
                winner=prev,
                requests=[canonical(v) for v in r.log[before:]],
            )
        )
        r.paths.clear()
        r.investigations.clear()
        r.origin.clear()
        audit += time.perf_counter() - ta
    # A late rebuild can reserve time twice in the same round. Syntax must
    # replay the schedule of the final screen graph, including a fresh start.
    if hasattr(r, "dead30"):
        stages[-1]["reserved_schedule"] = r.dead30
    stat = dict(
        w=w,
        arm=arm,
        dim=dim,
        wall=time.perf_counter() - t,
        cpu=time.process_time() - cpu,
        audit=audit,
        readcost=readcost,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        audio=ref["spent"],
        screen=len(r.log),
        checks=r.tally["checked"],
        rows=len(prev),
        signature=[z["sig"] for z in stages],
    )
    store(dest / "layout" / arm / w / (dim + ".json.gz"), dict(meta=stat, stages=stages))
    return stat


fetch = after = None
__all__ = ["W", "boot21"]
