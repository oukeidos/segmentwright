import time
from collections import Counter
from itertools import pairwise


def shape(c):
    return (c.l, c.r, c.b)


def boundaries(cs):
    return {p: role for c in cs for p, role in ((c.r, 2), (c.b, 1)) if p}


def reading(x, cs):

    def speed(c):
        marks = (
            2 * sum((not x.text[a:b].startswith("- ") for a, b in c.rows)) if c.b in x.turns else 0
        )
        return (c.r - c.l + marks) * 1000 / (c.e - c.s)

    return dict(
        peak=max(map(speed, cs)),
        n=len(cs),
        short=sum(c.short for c in cs),
        under1200=sum(c.e - c.s < 1200 for c in cs),
        clusters=sum(
            (a.e - a.s < 1200 and b.e - b.s < 1200 and (b.s - a.e < 350) for a, b in pairwise(cs))
        ),
    )


def package(r, via):
    return tuple((r.packs[q], tuple(r.arr[n][1:4] for n in q)) for q in via)


def interior(packs):
    return {h for _, seq in packs for _, h, _ in seq[:-1]}


def before_packages(r, cs):
    ids = tuple(r.ids[shape(c)] for c in cs)
    end = {len(ids): ()}
    for i in reversed(range(len(ids))):
        if ids[i] < len(r.active) and i + 1 in end:
            end[i] = end[i + 1]
            continue
        for j in range(i + 1, min(len(ids), i + r.width) + 1):
            seq = ids[i:j]
            if j in end and seq in r.packs and (r.packs[seq] <= r.initial_work):
                end[i] = (seq,) + end[j]
                break
    return end.get(0)


def snapshot(r):
    x = r.x
    return dict(
        text=x.text,
        support=tuple(r.time_support),
        T=x.T,
        voice=x.voice,
        spans=tuple(
            (z["start"], z["end"], tuple(z["edge_ms"]), z["relation"]) for z in x.tl["spans"]
        ),
    )


def collect(r, info, C, raw, log):
    paths, counts = ({}, Counter())

    def remember(cs, via, h, kind, prefix=None):
        counts[kind] += 1
        if via is None:
            counts["unregistered"] += 1
            return
        pins = tuple(r.x.alternatives["paths"][h][1])
        key = (tuple(cs), package(r, via), pins, prefix)
        paths.setdefault(key, []).append((kind, h))

    for h, cs in enumerate(info["pre_paths"]):
        remember(cs, before_packages(r, cs), h, "initial")
    if raw and raw["path"] != info["path"]:
        remember(raw["path"], raw["via"], raw["idx"], "pre_clock")
    for v in info["alternatives"]:
        remember(v["path"], v["via"], v["idx"], "finished")
    for _, specs, rows in r.investigations:
        for row in rows:
            for ids, answer in (row[-4:-2], row[-2:]):
                if not ids:
                    continue
                ids = tuple(ids)
                assert len(answer) == 8 + 2 * len(ids)
                cs = tuple(
                    (
                        C(
                            r.arr[n][1],
                            r.arr[n][2],
                            answer[8 + i * 2],
                            answer[9 + i * 2],
                            r.arr[n][3],
                        )
                        for i, n in enumerate(ids)
                    )
                )
                assert (cs[-1].e, cs[-1].short) == tuple(answer[6:8])
                via = (ids,) if ids in r.packs else () if max(ids) < len(r.active) else None
                remember(cs, via, specs[row[0]][0], "response", tuple(answer[4:6]))
    log.update(recorded=dict(counts), unique_routes=len(paths))
    return (snapshot(r), paths)


def joins(cs, locked):
    return {
        (p, e, short): i
        for i, (p, e, short) in enumerate([(0, 0, False)] + [(c.r, c.e, c.short) for c in cs])
        if p not in locked
    }


def retain(r, idx, win, history, log):
    from . import risks as risk
    from .cost_audit import timing
    from .timing import times

    x, path, pins = (r.x, win["path"], set(win["spans"]))
    ts = r.tim.tolist()
    old = [c for c in path for _ in range(c.l, c.r)]
    base = boundaries(path)
    immutable = set(x.turns) | x.split21 | x.hard | x.suspect | pins | set(idx.pauses)
    immutable.update(p for pair in x.pairs20 for p in pair)
    fragile = {
        p
        for p, v in idx.evidence.items()
        if p not in immutable
        and len(v["sources"]) >= 2
        and (max(v["gap"], v["quiet"]) < 350)
        and (v["inside"] or v["lang"] is None or v["lang"] <= 0)
    }
    targets = sorted(p for p in base if p < x.N)
    locked = interior(package(r, win["via"]))
    points = joins(path, locked)
    here = snapshot(r)
    log.update(
        fragile=sorted(fragile & set(base)),
        locked=sorted(locked),
        required=sorted(x.turns | x.split21),
        rounds=[],
        candidates=[],
    )
    counters = Counter()

    def price(cs, left=None):
        fee = 0
        for c in cs:
            edge = r.arr[r.ids[shape(c)]]
            v, left_index, h, b, a, z = edge
            prev = left.e if left else 0
            counters["clock_checks"] += 1
            if (c.s, c.e) not in times(r, edge, prev):
                return None
            pause = sum(
                1800000 if p in r.roles else 900000 for p in pins if left_index < p < h and p != b
            )
            pause += 900000 * int(b in pins and x.Z[b]["g"] >= 650)
            fee += int(v + pause + timing(x, c, a, z, ts, prev, bool(left and left.short), r.extra))
            left = c
        return fee

    def test(item, snap, before_pins, packages):
        i, j = item["indices"]
        block, new = (path[i:j], item["new"])
        left_index, h = item["span"]

        def zone(s):
            return [a for a in s["spans"] if a[0] < h and left_index < a[1]]

        if snap["text"] != here["text"]:
            return "source"
        if zone(snap) != zone(here) or any(left_index <= p <= h for p in pins ^ set(before_pins)):
            return "utterance"
        if any(snap[k][left_index:h] != here[k][left_index:h] for k in ("support", "T", "voice")):
            return "changed_support"
        if any(shape(c) not in r.ids for c in new):
            return "shape"
        via, granted = ([], set())
        for credit, seq in packages:
            ids = tuple(r.ids[t] for t in seq)
            if r.packs.get(ids) != credit:
                return "expired_pack"
            via.append(ids)
            granted.update(seq)
        if any(r.ids[shape(c)] >= len(r.active) and shape(c) not in granted for c in new):
            return "not_open"
        item["via"] = via
        prior = path[i - 1] if i else None
        amount = price(new, prior)
        if amount is None:
            return "time"
        assert (new[-1].e, new[-1].short) == (block[-1].e, block[-1].short)
        item.update(
            delta=amount - price(block, prior), before=reading(x, block), after=reading(x, new)
        )
        after, before = (boundaries(new), boundaries(block))
        if any(after.get(p) != before.get(p) for p in immutable if left_index < p <= h):
            return "protected_relation"
        if any(p not in before and (p in idx.cuts or x.cut(p) >= 2) for p in after):
            return "added_cut"
        levels = {p: before.get(p, 0) - after.get(p, 0) for p in fragile if left_index < p < h}
        if min(levels.values(), default=0) < 0:
            return "worse_cut"
        item["relief"] = sorted(p for p in levels if levels[p] > 0)
        for c in new:
            if c.short and c not in block:
                return "new_short"
            if any((b - a == 1 and (a, b) not in old[a].rows for a, b in c.rows)):
                return "single"
            for p in range(c.l, c.r):
                orig = old[p]
                if p in r.release27:
                    low, high = r.release27[p]
                    if not min(low, orig.s) <= c.s <= max(high, orig.s):
                        return "release"
                a, z, tier = r.time_support[p]
                if tier and max(a, orig.s) < min(z, orig.e):
                    if c.s > max(a, orig.s) or c.e < min(z, orig.e):
                        return "lost_support"
        if item["after"]["peak"] > item["before"]["peak"]:
            return "peak"
        trial = path[:i] + new + path[j:]
        if risk._valid(x, trial, r.dim):
            return "layout"
        detail = reading(x, trial)
        if any(detail[n] > log["before"][n] for n in ("short", "under1200", "clusters")):
            return "density"
        item["clusters_removed"] = log["before"]["clusters"] - detail["clusters"]
        if not item["relief"] and (not item["clusters_removed"]):
            return "no_gain"
        _, note = risk.guard(x, idx, [win, dict(win, path=trial)], 0, r.dim)
        if note["veto"][1]:
            return "neighbor_risk"
        return "eligible"

    pool = []
    for stage, (snap, paths) in enumerate(history, 1):
        counts, instances = (Counter(), {})
        roles = {p: set() for p in targets}
        rejected = []
        for (cs, packages, previous_pins, prefix), labels in paths.items():
            forms = boundaries(cs)
            for p in targets:
                if cs[0].l < p < cs[-1].r:
                    roles[p].add(forms.get(p, 0))
            if prefix is not None:
                a = (cs[0].l, *prefix)
                b = (cs[-1].r, cs[-1].e, cs[-1].short)
                if a not in points or b not in points:
                    counts["unmatched_response"] += 1
                    rejected.append(
                        dict(
                            left=a,
                            right=b,
                            packs=[n for n, _ in packages],
                            roles=forms,
                            left_match=a in points,
                            right_match=b in points,
                        )
                    )
                    continue
                prior = {a: 0, b: len(cs)}
            else:
                prior = joins(cs, interior(packages))
            common = sorted(prior.keys() & points.keys())
            for a, b in pairwise(common):
                i, j = (points[a], points[b])
                new = cs[prior[a] : prior[b]]
                if new == path[i:j]:
                    counts["same"] += 1
                    continue
                left_index, h = (a[0], b[0])
                packs = tuple(q for q in packages if left_index <= q[1][0][0] < h)
                assert all(q[1][-1][1] <= h for q in packs)
                key = (i, j, new, packs, tuple(p for p in previous_pins if left_index <= p <= h))
                instances.setdefault(key, []).extend(labels)
        for (i, j, new, packs, ps), labels in instances.items():
            item = dict(
                source=stage,
                origins=labels,
                indices=[i, j],
                span=[new[0].l, new[-1].r],
                new=new,
                packs=[v for v, _ in packs],
            )
            log["candidates"].append(item)
            item["status"] = test(item, snap, ps, packs)
            counts[item["status"]] += 1
            if item["status"] == "eligible":
                pool.append(item)
        log["rounds"].append(
            dict(
                source=stage,
                forms={p: sorted(s) for p, s in roles.items()},
                counts=dict(counts),
                distinct=len(instances),
                unmatched=rejected,
            )
        )
    chosen = []
    for item in sorted(
        pool,
        key=lambda t: (
            -len(t["relief"]),
            -t["clusters_removed"],
            t["delta"],
            t["indices"],
            t["new"],
            t["source"],
        ),
    ):
        i, j = item["indices"]
        if any(i <= a["indices"][1] and j >= a["indices"][0] for a in chosen):
            item["status"] = "overlap"
            continue
        chosen.append(item)
        item["status"] = "selected"
    revised, via = (list(path), list(win["via"]))
    for t in sorted(chosen, key=lambda a: -a["indices"][0]):
        i, j = t["indices"]
        left_index, h = t["span"]
        revised[i:j] = t["new"]
        via = [q for q in via if not left_index <= r.arr[q[0]][1] < h] + t["via"]
    revised = tuple(revised)
    via.sort(key=lambda q: r.arr[q[0]][1])
    assert not risk._valid(x, revised, r.dim)
    assert x.turns | x.split21 <= set(boundaries(revised))
    final = boundaries(revised)
    assert all(final.get(p) == base.get(p) for p in immutable)
    assert all(
        reading(x, revised)[key] <= log["before"][key]
        for key in ("short", "under1200", "clusters", "peak")
    )
    assert not risk.guard(x, idx, [win, dict(win, path=revised)], 0, r.dim)[1]["veto"][1]
    display = price(revised)
    assert display == win["display"] + sum(t["delta"] for t in chosen)
    shapes = tuple(shape(c) for c in revised)
    granted = set()
    for q in via:
        seq = tuple(r.arr[n][1:4] for n in q)
        pos = shapes.index(seq[0])
        assert shapes[pos : pos + len(seq)] == seq and (not granted.intersection(seq))
        granted.update(seq)
    assert all(r.ids[t] < len(r.active) or t in granted for t in shapes)
    log.update(
        pricing=dict(counters),
        counts=dict(Counter(t["status"] for t in log["candidates"])),
        selected=[t["span"] for t in chosen],
    )
    if chosen:
        win.update(
            path=revised,
            display=display,
            joint=display + win["acoustic"] * 450000,
            via=via,
            ids=[r.packs[q] for q in via],
            beam=None,
            exact=None,
        )
        r.history[-1] = revised


def install(mode, lay, sound, boot, diag):
    from . import schedule as clock29

    assert mode == "retain"
    original, schedule = (lay.decide, clock29.schedule)
    history = []

    def before(mode, r, info, C, diag):
        r.pre_clock28 = info["alternatives"][info["selected"]].copy()
        schedule(mode, r, info, C, diag)

    clock29.schedule = before

    def decide(r, k, info, idx, previous, locks):
        t, cpu = (time.perf_counter(), time.process_time())
        if k == 0:
            history.clear()
        assert len(history) == k and r.arm20 == "A"
        win = info["alternatives"][info["selected"]]
        log = dict(
            mode=mode,
            kind="retain",
            stage=k + 1,
            dim=r.dim,
            paid=len(r.log),
            checked=r.tally["checked"],
            pre_cost=win["joint"],
            before=reading(r.x, win["path"]),
            added_requests=0,
            added_model_calls=0,
        )
        if k < 2:
            history.append(collect(r, info, boot.C, r.pre_clock28, log))
        else:
            retain(r, idx, win, history, log)
            info.update(path=win["path"], cost=win["joint"])
        log.update(
            final_cost=win["joint"],
            after=reading(r.x, win["path"]),
            wall=time.perf_counter() - t,
            cpu=time.process_time() - cpu,
        )
        diag.append(log)
        return original(r, k, info, idx, previous, locks)

    lay.decide = decide
