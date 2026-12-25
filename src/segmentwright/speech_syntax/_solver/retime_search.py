import time

from . import phrases as p
from .event_paths import generate, setup_events
from .observations import readgz
from .phrase_paths import missing, narrow, proposals, quality, sources
from .timeline import result, select
from .timeline_files import clean, trace, units


def _replay_assignment(s, k):
    """Recover the exact timing choice used by timeline.frozen."""
    times = readgz(units(k, "A"))["times"]
    shift = readgz(trace(k, "A"))["shift"]
    expected = {int(i): source for i, source in shift.items()}
    match = None
    for candidate in p.assignments(s.c, s.opts):
        T, moved, _ = candidate
        if moved != expected or clean(T) != times:
            continue
        if match is not None:
            raise ValueError(f"Ambiguous timing assignment for chunk {k}")
        match = candidate
    if match is None:
        raise ValueError(f"Missing timing assignment for chunk {k}")
    return match


def work(k):
    s = setup_events(k)
    c = s.c
    clocks, unk = sources(s)
    mis, audit = missing(s, clocks)
    holes = p.union(s.holes + mis)
    new, review = proposals(s, clocks, holes)
    opts = sorted(s.opts + new, key=lambda x: x[0]["range"])

    def run(arm, assignments, ref=None):
        start = time.perf_counter()
        best = None
        bestkey = None
        log = []
        count = 0
        retime = arm != "S3R"
        both = arm != "I3"
        contract = arm in ("S3", "I3", "P0")
        oldholes = holes if retime else s.holes
        if ref:
            prior = quality(ref["times"], clocks, mis)
        for T, moved, active in assignments:
            d = dict(choices=[x["id"] for x in active])
            log.append(d)
            if ref:
                items, lost = quality(T, clocks, mis)
                d.update(claims=list(map(sum, zip(*items, strict=False))), mis=lost)
                if lost > prior[1] or any((a > b for a, b in zip(items, prior[0], strict=False))):
                    d["veto"] = "source_loss"
                    continue
                priority = (*d["claims"], lost)
            else:
                priority = ()
            if best and priority > bestkey[0]:
                d["veto"] = "dominated"
                continue
            es = generate(s, T, moved, oldholes, both, both)
            sc, path, n = select(s, es, T)
            count += n
            if sc is None:
                d["veto"] = "hard"
                continue
            review_pause = []
            if contract:
                review_pause = narrow(s, es, T, path, clocks, moved)
                d["narrow"] = sum(len(r["offers"]) for r in review_pause)
                if d["narrow"]:
                    sc, path, n1 = select(s, es, T)
                    count += n1
            sc = p.plus(sc, p.scoretime(c, T, s.claims, oldholes, moved))
            d.update(score=sc, path=path, n=n)
            key = (priority, sc, int(ref is not None and clean(T) != ref["times"]))
            if best is None or key < bestkey:
                bestkey = key
                best = (T, moved, active, es, path, sc, review_pause)
        assert best is not None, (k, arm)
        T, moved, active, es, path, sc, review_pause = best
        info = dict(
            hypotheses=log,
            clocks=clocks,
            unchecked=unk,
            disputed=audit,
            unassigned=mis,
            proposals=review,
            narrow=review_pause,
        )
        return clean(
            result(
                s,
                arm,
                T,
                moved,
                active,
                es,
                path,
                sc,
                oldholes,
                info,
                dict(paths=len(log), transitions=count, solve=time.perf_counter() - start),
            )
        )

    # Boundary scoring changes after A. Only P0 may change the timing assignment.
    replay = run("S3R", [_replay_assignment(s, k)])
    if replay != readgz(units(k, "S2")):
        raise RuntimeError(f"Timing replay mismatch for chunk {k}")
    run("P0", p.assignments(c, opts), replay)
