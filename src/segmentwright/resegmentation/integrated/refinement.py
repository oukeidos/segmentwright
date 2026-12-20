"""Optimize the edited timeline, withdrawing only edits that introduce speech loss."""

from . import attribution, joint_time, margins, reflow, timing


def blocks(k, x, plan):
    base = x["original"]["form"]
    i = 0
    for j in sorted({r[1] for r in plan} & {r[1] for r in base}):
        a = [r for r in base if i <= r[0] < j]
        b = [r for r in plan if i <= r[0] < j]
        if a != b:
            yield (k, i, j), b
        i = j


def review(d, ref, out):
    # Only high-confidence evidence. Never reward omissions already present in the reference path.
    for k, x in d.items():
        if ref[k] == out[k]:
            continue
        for i, j, a, b, _tok in x["tokens"]:
            if not 80 <= b - a <= 1200 or not any(min(v, b) - max(u, a) >= 60 for u, v in x["vad"]):
                continue

            def miss(path, k=k, a=a, b=b, i=i, j=j):
                return max(
                    0,
                    b
                    - a
                    - max(
                        [
                            max(0, min(b, t) - max(a, s))
                            for lhs, h, q, s, t, m in path[k]
                            if lhs <= i and j <= h
                        ]
                        or [b - a]
                    ),
                )

            before, after = miss(ref), miss(out)
            if after >= max(120, 0.85 * (b - a)) and before <= 0.15 * (b - a):
                yield [k, i, j, a, b, before, after]


def proposals(data):
    plans = {}
    for key, x in data.items():
        candidates = [dict(z) for z in x["zz"]]
        plan = attribution.decide(x["y"], candidates)
        for z in x.get("extra", []):
            z = dict(z)
            attribution.classify(z)
            candidates.append(z)
        plan, audit = reflow.expand(x, candidates, plan)
        plans[key] = plan
        x["decisions"] = [[z["n"], z["u"], z["reason"], z["action"]] for z in candidates]
        x["expansion"] = audit
    return plans


def timing_prior(k, x, form, clock, memo):
    """Get the same F4 priors for decoding and for scoring the resulting timeline."""
    if form == x["original"]["form"]:
        return x["original"]
    key = k, tuple(map(tuple, form))
    if key not in memo:
        memo[key] = clock(k, form)
    return memo[key]


def solve(d, plans, clock, windows, memo):
    groups = {k: (0, x["off"], x["limit"]) for k, x in d.items()}
    edits = {a: b for k, x in d.items() for a, b in blocks(k, x, plans[k])}

    def layout(active, refine=True):
        draft = {}
        signals = {}
        forms = {}
        for k, x in d.items():
            form = x["original"]["form"]
            for h, i, j in active:
                if k == h:
                    form = (
                        [r for r in form if r[1] <= i]
                        + edits[h, i, j]
                        + [r for r in form if r[0] >= j]
                    )
            forms[k] = form
            obj = timing_prior(k, x, form, clock, memo)
            draft[k] = obj["draft"]
            signals[k] = dict(tokens=x["tokens"], vad=x["vad"], mix=obj["mix"])
        c = timing.connect(draft, groups)
        v = joint_time.refine(c, groups, signals)
        v, events = margins.adjust(d, c, v, groups, signals)
        if refine:
            events += margins.onset_test(d, v, windows)
        return (
            {k: [[*r, s[-1]] for r, s in zip(v[k], forms[k], strict=True)] for k in d},
            events,
            draft,
        )

    original = {k: x["y"] for k, x in d.items()}
    if "timing_only" not in memo:
        memo["timing_only"] = layout([], False)[0]
    timing_only = memo["timing_only"]
    active = list(edits)
    rollback = []
    while True:
        try:
            path, events, draft = layout(active)
        except timing.InfeasibleTiming as exc:
            # A split can add a 500 ms floor at a tight seam. Only withdraw
            # edits touching the affected clips, then solve the chain again.
            gone = next((a for k in exc.keys for a in reversed(active) if a[0] == k), None)
            if gone is None:
                raise
            active.remove(gone)
            rollback.append([gone, "duration"])
            continue
        if not active:
            break
        defects = {tuple(r[:3]) for r in review(d, original, path)}
        damage = [r for r in review(d, timing_only, path) if tuple(r[:3]) in defects]
        # Two consistent raw observations can disprove a spurious CTC tail.
        trusted = [
            (k, u, ls[0], ls[1])
            for kind, k, u, ls, *_ in (a for a in events if a[0] == "display_only")
            if any(
                o[0] == u and o[1] > u and z[1] < o[1]
                for o in original[k]
                for z in path[k]
                if z[0] == u
            )
        ]
        damage = [
            r
            for r in damage
            if not any(
                k == r[0]
                and r[2] <= u
                and lo <= r[3] < hi
                and any(a[1] == u and a[0] <= r[1] for a in path[k])
                for k, u, lo, hi in trusted
            )
        ]
        if not damage:
            break

        def index(key, pos):
            return d[key]["origin"] + next(
                n for n, row in enumerate(original[key]) if row[0] <= pos < row[1]
            )

        h, i, *_ = damage[0]
        gone = min(active, key=lambda a: abs(index(a[0], a[1]) - index(h, i)))
        active.remove(gone)
        rollback.append([gone, damage])
    return dict(path=path, active=active, rollback=rollback, draft=draft, events=events)
