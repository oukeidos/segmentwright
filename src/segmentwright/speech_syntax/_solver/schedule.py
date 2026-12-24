import time
from collections import Counter, defaultdict
from functools import lru_cache

from .timing import release, times


def schedule(mode, r, info, C, diag):
    from .cost_audit import timing

    t0, cpu = (time.perf_counter(), time.process_time())
    x = r.x
    win = info["alternatives"][info["selected"]]
    path, pins = (win["path"], set(win["spans"]))
    pts = r.release27
    ts = r.tim.tolist()
    old = [c for c in path for _ in range(c.l, c.r)]
    early = {p: low - old[p].s for p, (low, high) in pts.items() if low > old[p].s}
    locked = {r.arr[n][2] for seq in win["via"] for n in seq[:-1]}
    extra = defaultdict(list)
    for seq in r.packs:
        if any(n >= len(r.active) for n in seq):
            extra[r.arr[seq[0]][1]].append(seq)
    touched = {p for c in path for p in (c.b, c.r)}
    endings = touched | set(pts)
    stats, expanded = (Counter(), Counter())
    log = dict(
        mode=mode,
        four_windows=[],
        skipped=[],
        locked_windows=[],
        stage=r.level,
        dim=r.dim,
        intervals=pts,
        early_ms=early,
        windows=[],
        pre_cost=win["joint"],
        acoustic=win["idx"],
        pre_beam=win["beam"],
        pre_exact=win["exact"],
        paid=len(r.log),
        checked=r.tally["checked"],
    )
    diag.append(log)

    def reading(c):
        mark = c.b in x.turns
        added = 2 * sum((not x.text[i:j].startswith("- ") for i, j in c.rows)) if mark else 0
        return (c.r - c.l + added) * 1000 / (c.e - c.s)

    def price(c, prev, few):
        v, left_index, h, b, a, z = r.arr[r.ids[c.l, c.r, c.b]]
        pause = sum(
            1800000 if p in r.roles else 900000 for p in pins if left_index < p < h and p != b
        )
        pause += 900000 * int(b in pins and x.Z[b]["g"] >= 650)
        return int(v + pause + timing(x, c, a, z, ts, prev, few, r.extra))

    def amount(cs, prior):
        total = 0
        for c in cs:
            total += price(c, prior.e if prior else 0, bool(prior and prior.short))
            prior = c
        return total

    def safe(c):
        for p in range(c.l, c.r):
            orig = old[p]
            if p in pts:
                lo, hi = pts[p]
                if c.s < lo or c.s > max(hi, orig.s):
                    return "release"
            a, z, tier = r.time_support[p]
            if tier and max(a, orig.s) < min(z, orig.e):
                if c.s > max(a, orig.s) or c.e < min(z, orig.e):
                    return "lost_support"
        return ""

    @lru_cache(None)
    def options(start):
        choices = [(i,) for i in r.by_start[start] if i < len(r.active)]
        choices.extend(extra[start])
        result = []
        for seq in choices:
            for n in seq:
                _, left_index, h, b, _, _ = r.arr[n]
                if h not in endings or (b and b not in touched and (x.cut(b) >= 2)):
                    break
                if any(
                    (
                        j - i == 1 and (i, j) not in old[i].rows
                        for i, j in (((left_index, b), (b, h)) if b else ((left_index, h),))
                    )
                ):
                    break
            else:
                result.append(seq)
        return result

    def search(i, j, *, four=False):
        assert not four or j - i == 3
        block = path[i:j]
        left, right = (block[0].l, block[-1].r)
        prior = path[i - 1] if i else None
        after = path[j] if j < len(path) else None
        peak = max(map(reading, block))
        lo, hi = (4, 4) if four else (2, 3)
        rejects, counts = (Counter(), Counter())
        best = None

        @lru_cache(None)
        def local(start):
            kept = []
            for seq in options(start):
                if r.arr[seq[-1]][2] > right:
                    continue
                for n in seq:
                    _, left_index, h, b, _, _ = r.arr[n]
                    orig = old[left_index]
                    if h > orig.r:
                        rejects["cross_shape"] += 1
                        break
                else:
                    kept.append(seq)
            return kept

        @lru_cache(None)
        def ways(start, remaining):
            if start == right:
                return int(not remaining)
            if not remaining:
                return 0
            return sum(
                ways(r.arr[q[-1]][2], remaining - len(q))
                for q in local(start)
                if len(q) <= remaining
            )

        shapes = {k: ways(left, k) for k in range(lo, hi + 1)}

        def extend(start, end, cs, packs):
            nonlocal best
            if start == right:
                if not lo <= len(cs) <= hi:
                    return
                counts["complete"] += 1
                if after:
                    a = r.arr[r.ids[after.l, after.r, after.b]]
                    if (after.s, after.e) not in times(r, a, end) or cs[-1].short != block[
                        -1
                    ].short:
                        rejects["next"] += 1
                        return
                counts["priced"] += 1
                score = amount(cs, prior)
                key = (score, len(set(cs) ^ set(block)), cs)
                if best is None or key < best[0]:
                    best = (key, packs)
                return
            if len(cs) >= hi:
                return
            for seq in local(start):
                if len(cs) + len(seq) > hi:
                    continue
                counts["bundles_tried"] += 1
                active = [cs]
                for n in seq:
                    edge = r.arr[n]
                    _, left_index, h, b, _, _ = edge
                    following = []
                    for prefix in active:
                        prev = prefix[-1].e if prefix else end
                        clock = times(r, edge, prev)
                        if not clock:
                            rejects["duration"] += 1
                        for s, e in clock:
                            counts["clock_states"] += 1
                            c = C(left_index, h, s, e, b)
                            reason = safe(c)
                            if reason:
                                rejects[reason] += 1
                            elif c.short and c not in block:
                                rejects["short"] += 1
                            elif reading(c) > peak:
                                rejects["peak"] += 1
                            else:
                                following.append(prefix + (c,))
                    active = following
                    if not active:
                        break
                for trial in active:
                    via = (
                        packs + (seq,)
                        if seq in r.packs and any(n >= len(r.active) for n in seq)
                        else packs
                    )
                    extend(trial[-1].r, trial[-1].e, trial, via)

        extend(left, prior.e if prior else 0, (), ())
        counts["windows"] += 1
        row = dict(
            indices=[i, j],
            span=[left, right],
            peak=peak,
            before=block,
            shapes=shapes,
            rejected=dict(rejects),
            counts=dict(counts),
        )
        if four:
            expanded.update(counts)
            log["four_windows"].append(row)
        else:
            stats.update(counts)
            log["windows"].append(row)
        if best is not None:
            (cost, changes, cs), packs = best
            delta = cost - amount(block, prior)
            ends = {p for c in cs for p in (c.b, c.r)}
            assert all(c.r <= old[c.l].r for c in cs)
            assert all(p in ends for p in x.split21 | x.turns if left < p <= right)

            def gaps(cues):
                chain = ([prior] if prior else []) + list(cues) + ([after] if after else [])
                out = {}
                for a, b in zip(chain, chain[1:], strict=False):
                    assert a.r == b.l and a.e <= b.s
                    out[a.r] = b.s - a.e
                return out

            before, now = (gaps(block), gaps(cs))
            assert before.keys() <= now.keys()
            row.update(gaps_before=before, gaps_after=now, next_cue=after)
            row.update(
                delta=delta,
                peak_after=max(map(reading, cs)),
                proposal=cs,
                required=sorted(p for p in x.turns | x.split21 if left < p <= right),
                markers=[c.b for c in cs if c.b in x.turns],
            )
            return (delta, changes, i, j, cs, packs)

    candidates, probes = ([], [])
    for i in range(len(path)):
        for j in (i + 2, i + 3):
            if j > len(path):
                continue
            left_index, h = (path[i].l, path[j - 1].r)
            if not any(left_index <= p < h for p in early):
                continue
            if left_index in locked or h in locked:
                log["locked_windows"].append([left_index, h])
                continue
            opt = search(i, j)
            if opt is not None:
                candidates.append(opt)
            elif j - i == 3:
                probes.append((i, j))
    chosen = []

    def compatible(i, j):
        return all((j < a or i > b for _, _, a, b, _, _ in chosen))

    for opt in sorted(candidates):
        if compatible(*opt[2:4]):
            chosen.append(opt)
    four_cpu, four_wall = (time.process_time(), time.perf_counter())
    covered = {
        p for _, _, i, j, _, _ in candidates for p in early if path[i].l <= p < path[j - 1].r
    }
    log["covered_by_shorter"] = sorted(covered)
    fallback = []
    for i, j in probes:
        unresolved = sorted(p for p in early if p not in covered and path[i].l <= p < path[j - 1].r)
        if not unresolved or not compatible(i, j):
            log["skipped"].append(
                dict(indices=[i, j], reason="shorter" if not unresolved else "neighbor")
            )
            continue
        opt = search(i, j, four=True)
        log["four_windows"][-1]["unresolved"] = unresolved
        if opt is not None:
            fallback.append(opt)
    for opt in sorted(fallback):
        if compatible(*opt[2:4]):
            chosen.append(opt)
    log.update(
        four_cpu=time.process_time() - four_cpu,
        four_wall=time.perf_counter() - four_wall,
        four_counts=dict(expanded),
        total_counts=dict(stats + expanded),
        four_selected=[[i, j] for _, _, i, j, cs, _ in chosen if len(cs) == 4],
    )
    revised = list(path)
    via = list(win["via"])
    for _delta, _changes, i, j, cs, packs in sorted(chosen, key=lambda q: -q[2]):
        left_index, h = (path[i].l, path[j - 1].r)
        via = [q for q in via if not left_index <= r.arr[q[0]][1] < h]
        via.extend(packs)
        revised[i:j] = cs
    revised = tuple(revised)
    if chosen:
        via.sort(key=lambda q: r.arr[q[0]][1])
        display = amount(revised, None)
        assert display == win["display"] + sum(a[0] for a in chosen)
        assert x.split21 | x.turns <= {p for c in revised for p in (c.b, c.r)}
        assert max(map(reading, revised)) <= max(map(reading, path))
        assert sum(c.short for c in revised) <= sum(c.short for c in path)
        win.update(
            path=revised,
            display=display,
            joint=display + win["acoustic"] * 450000,
            via=via,
            ids=[r.packs[q] for q in via],
            beam=None,
            exact=None,
        )
        info.update(path=revised, cost=win["joint"])
        r.history[-1] = revised
    assert {c.r for c in path} <= {c.r for c in revised}
    log.update(
        counts=dict(stats),
        selected=[[i, j] for _, _, i, j, _, _ in chosen],
        final_cost=win["joint"],
        peak_before=max(map(reading, path)),
        peak_after=max(map(reading, revised)),
        added_requests=0,
        added_model_calls=0,
        wall=time.perf_counter() - t0 + r.clock_wall27,
        cpu=time.process_time() - cpu + r.clock_cpu27,
    )


def install(mode, lay, sound, boot, diag):
    assert mode == "four"

    class Clock(lay.Screen):
        def prepare20(self, k, alerts, cap):
            t, cpu = (time.perf_counter(), time.process_time())
            self.release27 = release(self.x, self.time_support)
            self.clock_wall27 = time.perf_counter() - t
            self.clock_cpu27 = time.process_time() - cpu
            super().prepare20(k, alerts, cap)

        def finish(self, exact=False):
            info = super().finish(exact)
            schedule(mode, self, info, boot.C, diag)
            return info

    lay.Screen = Clock
