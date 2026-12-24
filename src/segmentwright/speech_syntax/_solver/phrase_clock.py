import time
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from types import SimpleNamespace

from . import phrases as p
from . import separators as project14
from .event_paths import generate, setup_events
from .observations import readgz
from .phrase_paths import missing, narrow, proposals, sources
from .timeline import install, result, select
from .timeline_files import guard, trace, units


def clipped(parts, lo, hi):
    return [
        [max(lo, left_index), min(hi, r)]
        for left_index, r in parts
        if max(lo, left_index) < min(hi, r)
    ]


def covered(parts, ab):
    return any(p.overlap(*ab, *t) for t in parts)


def material(s, clocks, holes):
    groups = defaultdict(list)
    for q in clocks:
        a, b = (q["a"], q["b"])
        v = p.subtract(p.inside(s.c, a, b), holes)
        groups[tuple(q["indices"])].append((a, b, v, q["id"]))
    return groups


def quality_fn(s, groups, holes, TB):

    @lru_cache(None)
    def rank(ix, seq):
        u = p.union(seq)
        costs = []
        drop = False
        for a, b, v, _name in groups[ix]:
            if not v and any(t[2] for t in groups[ix]):
                continue
            n = sum((left_index > b + 320 or r < a - 320 for left_index, r in seq))
            costs.append((int(n > 0), n, p.total(p.subtract(v, u))))
            if any(
                (covered(v, TB[i]) and (not covered(v, t)) for i, t in zip(ix, seq, strict=False))
            ):
                drop = True
            if any(covered([TB[i] for i in ix], part) and (not covered(u, part)) for part in v):
                drop = True
        return (min(costs), drop)

    def evaluate(T):
        vals = []
        loss = False
        for ix in groups:
            q, bad = rank(ix, tuple(tuple(T[i]) for i in ix))
            vals.append(q)
            loss |= bad
        missing = 0
        if holes:
            for left_index, r in holes:
                missing += p.total(
                    p.union(
                        (max(left_index, T[i][0]), min(r, T[i][1]))
                        for i in s.pos
                        if T[i][1] > left_index and T[i][0] < r
                    )
                )
        return (vals, missing, loss)

    return evaluate


def boundary_map(tr):
    out = {}
    for e in tr["events"]:
        v = e["selected"]
        if not v:
            continue
        for z in [v] + ([v["tail"]] if "tail" in v else []):
            out[z["i"]] = dict(
                kind=z["kind"],
                edge=z["edge"],
                source=z.get("source_event", e["id"]),
                paired="tail" in v,
                over=e["over"],
            )
    return out


def assign_piece(ix, parts, TB, lock_start, lock_end):
    if not parts or not ix:
        return
    left, right = (parts[0][0], parts[-1][1])
    if lock_start:
        left = TB[ix[0]][0]
    if lock_end:
        right = TB[ix[-1]][1]
    if right <= left:
        return
    anchors = {}
    for j, i in enumerate(ix):
        a, b = TB[i]
        if left <= a < b <= right and any((x <= a and b <= y for x, y in parts)):
            anchors[j] = [a, b]
    if 0 in anchors:
        anchors[0][0] = left
    if len(ix) - 1 in anchors:
        anchors[len(ix) - 1][1] = right
    result = {}
    borders = [-1] + sorted(anchors) + [len(ix)]
    for j, ab in anchors.items():
        result[ix[j]] = ab
    for left_index, r in zip(borders, borders[1:], strict=False):
        if r - left_index <= 1:
            continue
        a = left if left_index < 0 else anchors[left_index][1]
        b = right if r == len(ix) else anchors[r][0]
        available = clipped(parts, a, b)
        n = p.total(available)
        if n < r - left_index - 1:
            return
        for t, i in enumerate(ix[left_index + 1 : r]):
            u = n * t // (r - left_index - 1)
            v = n * (t + 1) // (r - left_index - 1)
            for lo, hi in available:
                if u < hi - lo:
                    if v > hi - lo:
                        return
                    result[i] = [lo + u, lo + v]
                    break
                u -= hi - lo
                v -= hi - lo
    if any(
        result[i][0] >= result[i][1]
        or not any((a <= result[i][0] and result[i][1] <= b for a, b in parts))
        for i in ix
    ):
        return
    return result


def split_choices(s, B, oldtr, opts):
    TB = B["times"]
    known = boundary_map(oldtr)
    ends = p.endpoints(s.c, TB)
    aliases = defaultdict(list)
    for i, (x, y, *_) in ends.items():
        aliases[x, y].append(i)
    possible = set()
    for e in oldtr["events"]:
        for z in e["alternatives"]:
            if z["kind"] == "pause":
                possible.add(z["i"])
    offers = []
    summary = []
    for q, m in opts:
        ix = q["indices"]
        a, b = q["range"]
        parts = q["support"]
        rec = dict(id=q["id"], tests=[], options=[])
        summary.append(rec)
        if any(
            (
                a < i < b and (e["paired"] or e["kind"] == "turn" or e["over"])
                for i, e in known.items()
            )
        ):
            rec["reject"] = "protected"
            continue
        definite = []
        optional = []
        for x, y in zip(ix, ix[1:], strict=False):
            found = [i for i in aliases[x, y] if i in known]
            alt = [i for i in aliases[x, y] if i in possible]
            i = next(iter(found or alt or [y]))
            left_index, r = (TB[x][1], TB[y][0])
            u = [j for j, t in enumerate(parts) if covered([t], TB[x])]
            v = [j for j, t in enumerate(parts) if covered([t], TB[y])]
            grounded = False
            if left_index < r and len(u) == len(v) == 1 and (u[0] < v[0]):
                grounded = (
                    p.total(p.inside(s.c, parts[u[0]][1], parts[v[0]][0]))
                    < parts[v[0]][0] - parts[u[0]][1]
                )
            selected = known.get(i, {}).get("kind")
            status = (
                "baseline"
                if grounded and selected == "pause"
                else "option"
                if grounded and i in possible and (not selected)
                else "no_site"
                if grounded
                else "unsupported"
            )
            rec["tests"].append([i, x, y, left_index, r, status])
            if status == "baseline":
                definite.append(i)
            if status == "option":
                optional.append(i)
        if not definite:
            offers.append((q, m))
            rec["options"].append([])
        for n in range(len(optional) + 1):
            for extra in combinations(optional, n):
                seams = sorted(definite + list(extra))
                if not seams:
                    continue
                cuts = [a] + seams + [b]
                new = {}
                for left_index, r in zip(cuts, cuts[1:], strict=False):
                    sub = [i for i in ix if left_index <= i < r]
                    if not sub:
                        break
                    left = TB[sub[0]][0] if left_index > a else parts[0][0]
                    right = TB[sub[-1]][1] if r < b else parts[-1][1]
                    piece = assign_piece(
                        sub, clipped(parts, left, right), TB, left_index > a, r < b
                    )
                    if not piece:
                        break
                    new.update(piece)
                else:
                    newq = dict(
                        q,
                        seams=seams,
                        blocks=list(zip(cuts, cuts[1:], strict=False)),
                        preserved=definite,
                    )
                    offers.append((newq, new))
                    rec["options"].append(seams)
    return (offers, summary)


def side_proof(s, B, i, right):
    int(right)
    span = next((z for z in B["support"] if z["start" if right else "end"] == i), None)
    if not span:
        return []
    edge = "a" if right else "b"
    body = [
        r
        for r in s.rows
        if r["src"] == "moss"
        and r["strength"] >= 2
        and r["indices"]
        and (not r["ambiguous"])
        and (span["start"] <= r["indices"][0])
        and (r["indices"][-1] < span["end"])
    ]
    windows = defaultdict(list)
    for r in body:
        windows[r["window"]].append(r)
    out = []
    for g in windows.values():
        r = (min if right else max)(g, key=lambda z: z[edge])
        out.append((r[edge], r["id"]))
    for a, b in s.c.vad:
        if any((p.overlap(a, b, x, y) for x, y in span["support"])):
            out.append((a if right else b, "vad"))
    return out


def edge_repair(s, e, ends, src):
    cfg = s.rules
    choices = []
    for z in e["alternatives"]:
        ok = True
        for cand in [z] + ([z["tail"]] if "tail" in z else []):
            i = cand["i"]
            x, y, left_index, r, _ = ends[i]
            old = cfg.known.get(i)
            if i in cfg.required:
                if cand["kind"] not in ("pause", "turn") or (
                    cand["kind"] == "turn" and (not cand["reliable"])
                ):
                    ok = False
                    break
                if cand["kind"] == "pause":
                    cand["edge"] = [left_index, r]
                continue
            if not cfg.outer or src["over"] or (not (x in cfg.moved or y in cfg.moved)):
                continue
            if i not in cfg.bounds or "middle" in cand:
                continue
            if not old or old["source"] != src["id"] or old["kind"] != cand["kind"]:
                continue
            edge = cand["edge"].copy()
            original = edge.copy()
            why = []
            for side, (pos, t) in enumerate([(x, left_index), (y, r)]):
                if cfg.TB[pos][1 - side] != t:
                    edge[side] = t
                    why.append("retimed")
                    continue
                prior = old["edge"][side]
                proof = cfg.support(i, bool(side))
                near_prior = [name for val, name in proof if abs(prior - val) <= 320]
                near_t = [name for val, name in proof if abs(t - val) <= 320]
                if old["edge"][0] != old["edge"][1] and near_prior:
                    edge[side] = prior
                    why.append(["independent", near_prior])
                elif near_t and old["edge"][0] == old["edge"][1] and (not near_prior):
                    edge[side] = t
                    why.append(["point_to_voice", near_t])
                else:
                    edge[side] = prior
                    why.append("unchanged")
            if edge[0] > edge[1]:
                ok = False
                break
            cand.update(edge=edge, edge15=dict(before=original, reason=why))
            cand["score"][3] = max(0, edge[0] - left_index - 160) + max(0, r - edge[1] - 160)
        if ok:
            choices.append(z)
    e["alternatives"] = choices


def through(required, start, v):
    end = v.get("tail", v)["i"]
    return all(i == v["i"] or i == end or (not start < i <= end) for i in required)


def work(k):
    s = setup_events(k)
    c = s.c
    guard(k)
    B = readgz(units(k, "S2"))
    oldtr = readgz(trace(k, "S2"))
    TB = B["times"]
    clocks, unk = sources(s)
    mis, audit = missing(s, clocks)
    holes = p.union(s.holes + mis)
    new, review = proposals(s, clocks, holes)
    groups = material(s, clocks, holes)
    evaluate = quality_fn(s, groups, holes, TB)
    prior = evaluate(TB)
    assert not prior[2]
    inherited = [(dict(q, indices=sorted(m)), m) for q, m in s.opts]
    opt2, internal = split_choices(s, B, oldtr, new + inherited)
    known = boundary_map(oldtr)

    @lru_cache(None)
    def evidence(i, right):
        return side_proof(s, B, i, right)

    s.fixedges = lambda e, ends, src: edge_repair(s, e, ends, src)
    s.through = through
    prev = readgz(trace(k, "P0"))
    forced = sorted(x["id"] for x in prev["active"])
    for arm in ["P"]:
        st = time.perf_counter()
        split = arm in ("PI", "P")
        outer = arm in ("PO", "P")
        opts = sorted(opt2 if split else s.opts + new, key=lambda x: x[0]["range"])
        log = []
        pending = []
        count = 0
        for T, moved, active in p.assignments(c, opts):
            names = [q["id"] for q in active]
            d = dict(
                choices=names,
                seams=[i for q in active for i in q.get("seams", [])],
                same_assignment=sorted(names) == forced,
            )
            log.append(d)
            if len(set(names)) != len(names) or any(
                (
                    T[left_index][1] > T[r][0]
                    for left_index, r in zip(s.pos, s.pos[1:], strict=False)
                )
            ):
                d["veto"] = "order"
                continue
            vals, lost, drop = evaluate(T)
            d.update(claims=list(map(sum, zip(*vals, strict=False))), mis=lost)
            if (
                drop
                or lost > prior[1]
                or any((x > y for x, y in zip(vals, prior[0], strict=False)))
            ):
                d["veto"] = "lost_witness" if drop else "source_loss"
                continue
            pending.append(((*d["claims"], lost), T, moved, active, d))
        best = None
        bestkey = None
        for priority, T, moved, active, d in sorted(pending, key=lambda x: x[0]):
            if bestkey and priority > bestkey[0] and (not d["same_assignment"]):
                d["veto"] = "dominated"
                continue
            s.must = tuple(sorted(d["seams"]))
            split_moved = dict(moved)
            for q in active:
                if q.get("seams"):
                    for i in q["indices"]:
                        split_moved[i] = (q["id"], bisect_right(q["seams"], i))
            bounds = set()
            for x, y in zip(s.pos, s.pos[1:], strict=False):
                if moved.get(x) != moved.get(y):
                    bounds.update(range(x + 1, y + 1))
            s.rules = SimpleNamespace(
                outer=outer,
                TB=TB,
                known=known,
                required=s.must,
                moved=moved,
                bounds=bounds,
                support=evidence,
            )
            es = generate(s, T, split_moved, holes, True, True)
            sc, path, n = select(s, es, T)
            count += n
            if sc is None:
                d["veto"] = "constraints"
                continue
            before = [len(e["alternatives"]) for e in es]
            narrowlog = narrow(s, es, T, path, clocks, split_moved)
            if any(x["offers"] for x in narrowlog):
                for e, at in zip(es, before, strict=False):
                    e["alternatives"][at:] = [
                        z
                        for z in e["alternatives"][at:]
                        if z["i"] not in s.must
                        and (not (outer and z["i"] in bounds and (z["i"] in known)))
                    ]
                sc, path, n1 = select(s, es, T)
                count += n1
            sc = p.plus(sc, p.scoretime(c, T, s.claims, holes, moved))
            delta = sum((abs(x - u) + abs(y - v) for (x, y), (u, v) in zip(T, TB, strict=False)))
            d.update(score=sc, path=path, n=n, delta=delta)
            key = (priority, sc, int(delta != 0), delta, tuple(d["choices"]), tuple(d["seams"]))
            if bestkey is None or key < bestkey:
                bestkey = key
                best = (T, moved, active, es, path, sc, narrowlog, d)
        assert best, (arm, k)
        T, moved, active, es, path, sc, narrowlog, d = best
        d["winner"] = True
        assert set(d["seams"]) <= set((z["i"] for e, z in install(es, path)))
        time_changes = []
        for i in s.pos:
            q = next((x for x in active if x["id"] == moved.get(i)), None)
            if q or list(T[i]) != TB[i]:
                time_changes.append(
                    dict(
                        i=i,
                        old=TB[i],
                        new=T[i],
                        origin=moved.get(i),
                        side=[
                            "keep"
                            if T[i][j] == TB[i][j]
                            else "exterior"
                            if q and T[i][j] in (q.get("a"), q.get("b"))
                            else "projected"
                            for j in range(2)
                        ],
                    )
                )
        info = dict(
            hypotheses=log,
            clocks=clocks,
            unchecked=unk,
            disputed=audit,
            unassigned=mis,
            proposals=review,
            narrow=narrowlog,
            internal=internal,
            character_edges=time_changes,
            fixed_support=[(ix, g) for ix, g in groups.items()],
            quality_before=prior,
            quality_after=evaluate(T),
        )
        result(
            s,
            arm,
            T,
            moved,
            active,
            es,
            path,
            sc,
            holes,
            info,
            dict(paths=len(log), transitions=count, solve=time.perf_counter() - st),
        )
        project14.correct(k, arm)
