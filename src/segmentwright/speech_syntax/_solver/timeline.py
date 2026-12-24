import resource
import time
from bisect import bisect_left

from . import phrases as p
from .event_paths import generate, setup_events
from .inputs import put
from .observations import gz, readgz
from .timeline_files import clean, cost, guard, trace, units


def step(s, e, v, state, T, byid):
    start, t, prev = state
    i = v["i"]
    x, y = v["edge"]
    keys = tuple(v["pair"]) if v["kind"] == "turn" else ()
    tail = v.get("tail")
    c = s.proxy
    if start >= i or t >= x or (not c.span(start, i)):
        return
    paired = set(keys) & set(prev)
    delta = list(v["score"])
    if paired:
        mids = [
            byid["moss" + name]
            for name in paired
            if "moss" + name in byid and byid["moss" + name]["indices"]
        ]
        if mids:
            err = min(sum(not start <= q < i for q in r["indices"]) + p.edits(r) for r in mids)
            delta[1] += err
            if not err:
                delta[2] = max(0, delta[2] - 1)
        elif not e["hard"] and (not any(s.claims[q] for q in range(start, i))):
            delta[1] += 3
    if start and x - t < 100 and (not paired) and (not e["hard"]) and (not v["reliable"]):
        return
    left_index = s.pos[bisect_left(s.pos, start)]
    r = s.pos[bisect_left(s.pos, i) - 1]
    if (
        (T[r][1] <= t or T[left_index][0] >= x)
        and (not paired)
        and (not e["hard"])
        and (not v["reliable"])
        and (i not in v.get("source_both", e["both"]))
    ):
        return
    if tail:
        assert i < tail["i"] and y < tail["edge"][0] and c.span(i, tail["i"])
        key = (tail["i"], tail["edge"][1], tuple(tail["pair"]))
    else:
        if (
            e.get("paired_offer")
            and i in (e["middle"]["i"], e["middle"]["j"])
            and (not (i == e["middle"]["j"] and start == e["middle"]["i"]))
        ):
            delta[1] += 1
        key = (i, y, keys)
    return (key, tuple(delta))


def select(s, es, T, oldskip=False, force=None, unpruned=False):
    byid = {r["id"]: r for r in s.rows}
    S = {((0, 0, ()), ()): ((0, 0, 0, 0, 0), ())}
    examined = 0
    force = force or {}
    for j, e in enumerate(es):
        if not force and (not oldskip):
            e["nstate"] = len(S)
        club = e.get("club", [j])
        debit = e.get("debit", e["skip"])
        if oldskip:
            debit = max(es[i]["original_skip"] for i in club)
        if not e["alternatives"] and (not any(debit)) and (j not in force):
            continue
        nxt = {}

        def save(key, score, path, *, nxt=nxt):
            if key not in nxt or score < nxt[key][0]:
                nxt[key] = (score, path)

        if (not e["hard"] or unpruned) and force.get(j, -1) == -1:
            for (state, blocked), (sc, path) in S.items():
                debt = debit if j == club[-1] and j not in blocked else (0,) * 5
                save((state, tuple(i for i in blocked if i > j)), p.plus(sc, debt), path)
        for num, v in enumerate(e["alternatives"]):
            if j in force and force[j] != num:
                continue
            for (state, blocked), (sc, path) in S.items():
                if j in blocked:
                    continue
                if getattr(s, "must", ()) and (not s.through(s.must, state[0], v)):
                    continue
                result = step(s, e, v, state, T, byid)
                if not result:
                    continue
                examined += 1
                key, delta = result
                bad = tuple(sorted({q for q in (*blocked, *e.get("conflict", ())) if q > j}))
                save((key, bad), p.plus(sc, delta), path + ((j, num),))
        S = nxt
    end = min(
        (
            (score, path)
            for ((q, t, _), _), (score, path) in S.items()
            if q >= max(getattr(s, "must", ()), default=0)
            and t < s.c.ms
            and s.proxy.span(q, len(s.c.t))
        ),
        default=None,
    )
    if end:
        return (*end, examined)
    return (None, (), examined)


def install(es, path):
    picks = dict(path)
    out = []
    for j, e in enumerate(es):
        e["selected"] = None
        e.pop("competing", None)
        if j not in picks:
            assert not e["hard"]
            continue
        z = e["alternatives"][picks[j]]
        e["selected"] = z
        assert not e["hard"] or (z["kind"] == "turn" and z["i"] in e["both"])
        e["competing"] = sorted(
            {
                v["i"]
                for v in e["alternatives"]
                if v["score"][:3] == z["score"][:3] and v["kind"] == z["kind"]
            }
        )
        a = e
        if "overlap_source" in z:
            ov = z["overlap_source"]
            a = dict(e, over=bool(ov), members=z["source_members"])
            if ov:
                a.update(a=ov[0], b=ov[1])
        if "middle" in z:
            a = dict(e, over=False)
        out.append((a, z))
        if "tail" in z:
            tail = z["tail"]
            out.append((dict(a, competing=[tail["i"]], selected=tail), tail))
    return out


def present(s, T, es, path, holes):
    return p.presentation(s.c, T, s.claims, s.amb, install(es, path), s.rows, holes)[0]


def result(s, a, T, moved, active, es, path, score, holes, diagnostics, stat):
    k = s.c.k
    guard(k)
    v = present(s, T, es, path, holes)
    assert not any(
        (
            u["range"][0] < z["i"] < u["range"][1] and z["i"] not in u.get("seams", [])
            for u in active
            for _, z in install(es, path)
        )
    )
    assert "".join(q["text"] for q in v["timeline"]["spans"]) == s.c.t
    tr = dict(
        anchors=s.anchors,
        observations=s.rows,
        allocated=s.alloc,
        active=active,
        shift=moved,
        holes=holes,
        unmatched=s.free,
        unknown=s.pending,
        events=es,
        duplicate=s.dups,
        spans=v["support"],
        score=score,
        middle=s.log,
        path=path,
        **diagnostics,
    )
    for e in es:
        if e["selected"] and e.get("conflict"):
            assert all(not es[i]["selected"] for i in e["conflict"])
    stat.update(
        arm=a,
        k=k,
        shared=s.shared,
        requests=len({z["id"] for z in s.rows if z["src"] == "cohere"}),
        moved=len(moved),
        hard=sum(e["hard"] for e in es),
        spans=len(v["support"]),
        turns=sum(z["relation"] == "switch" for z in v["timeline"]["spans"]),
        choices=sum(len(e["alternatives"]) for e in es),
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    gz(units(k, a), v)
    gz(trace(k, a), tr)
    put(cost(k, a), stat)
    return v


def frozen(s, k):
    v = readgz(units(k, "A"))
    ref = readgz(trace(k, "A"))
    T = v["times"]
    moved = {int(i): x for i, x in ref["shift"].items()}
    active = [u for u in ref["allocated"] if u["state"] == "allocated"]
    first = generate(s, T, moved, s.holes, False, False)
    sc, path, n = select(s, first, T)
    assert p.plus(sc, p.scoretime(s.c, T, s.claims, s.holes, moved)) == tuple(ref["score"])
    assert clean(present(s, T, first, path, s.holes)) == v
    for a in ["S2"]:
        start = time.perf_counter()
        es = generate(s, T, moved, s.holes, a != "S2D", a != "S2P")
        sc, path, n = select(s, es, T)
        assert sc is not None
        oldscore, oldpath, _ = select(s, es, T, oldskip=True)
        score = p.plus(sc, p.scoretime(s.c, T, s.claims, s.holes, moved))
        result(
            s,
            a,
            T,
            moved,
            active,
            es,
            path,
            score,
            s.holes,
            dict(unchanged_debit_path=oldpath, unchanged_debit_score=oldscore),
            dict(solve=time.perf_counter() - start, transitions=n, paths=1),
        )


def work(k):
    s = setup_events(k)
    frozen(s, k)
