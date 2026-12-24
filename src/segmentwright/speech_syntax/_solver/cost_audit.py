from . import display_checks as bc
from .profile import profile


def timing(x, c, a, z, ts, prior, short, extra):
    left_index, r, s, e, b = c
    m = max(500, profile(x.w).ms_per_char * (r - left_index))
    goal = max(1000, m)
    head = max(0, a - 120)
    future = ts[r] if r < x.N else x.D
    tail = min(x.D, z + 240, max(future - 120, z) if future >= z else x.D)
    t = max(prior, min(head, x.D - goal))
    opts = {
        (t, min(x.D, t + 7000, max(t + goal, tail))),
        (max(t, min(a, x.D - m)), min(x.D, t + 7000, max(t + m, z))),
    }
    if r in extra or left_index in extra or (m < 1000 and z - a < 1000):
        v = max(prior, min(head, z - goal))
        opts.add((v, min(x.D, v + 7000, max(v + goal, z))))
        if r in extra:
            target = min(z + 240, future)
            opts.add((max(prior, min(head, target - goal)), min(target, x.D)))
    from .reserve import add

    opts.update(add(x, left_index, r, a, z, ts, prior))
    assert (s, e) in opts and prior <= s and (e <= x.D) and (m <= e - s <= 7000)
    d = e - s
    return (
        (4200 * max(0, ts[b] - s - 650) if b in x.turns else 0)
        + 7000 * max(0, s - a)
        + 5000 * max(0, z - e)
        + 1200 * max(0, a - s - 120)
        + 800 * max(0, e - z - 300)
        + 250 * abs(d - max(goal, z - a + 240))
        + 1400 * max(0, 850 - d)
        + 450 * max(0, d - 6000)
        + 50000000 * int(short and d < 1000)
    )


def breakdown(x, arm, meta, k, ts, support, static):
    entries = []
    loss, pins = x.ac[k]["alt"]["paths"][meta["idx"]]
    assert loss == meta["acoustic"] and pins == meta["spans"]
    prior = 0
    short = False
    cursor = 0
    extra = set(meta["_extra"])
    for c in meta["path"]:
        left_index, r, s, e, b = c
        assert left_index == cursor < r and (not b or left_index < b < r)
        assert set(range(left_index + 1, r)) & x.turns == ({b} if b in x.turns else set())
        key = (left_index, r, b)
        if key not in static:
            a = min((m[0] for m in support[left_index:r] if m), default=x.T[left_index][0])
            z = max((m[1] for m in support[left_index:r] if m), default=x.T[r - 1][1])
            L = {q: bc.line(x, *q) for q in ([(left_index, b), (b, r)] if b else [(left_index, r)])}
            vals = bc.terms(x, L, left_index, r, b, a, z, ts)
            static[key] = (
                a,
                z,
                vals["row"],
                vals["speaker"],
                sum(vals.values()) - vals["row"] - vals["speaker"],
            )
        a, z, line, suspect, layout = static[key]
        pause = sum(
            1800000 if p in x.ls[k] else 900000 for p in pins if left_index < p < r and p != b
        ) + 900000 * int(b in pins and x.Z[b]["g"] >= 650)
        v = timing(x, c, a, z, ts, prior, short, extra)
        entries.append(
            dict(
                line=line,
                layout=layout,
                suspect=suspect,
                pause=pause,
                timing=v,
                total=v + layout + line + suspect + pause,
            )
        )
        prior = e
        short = e - s < 1000
        cursor = r
    assert cursor == x.N
    display = sum(t["total"] for t in entries)
    total = display + loss * 450000
    assert (total, display) == (meta["joint"], meta["display"]), (x.w, arm, k, total, meta["joint"])
    return dict(total=total, acoustic=450000 * loss, display=display, cues=entries)


def available(x, c, a, z, ts, prior, short, extra):
    left_index, r, s, e, b = c
    m = max(500, profile(x.w).ms_per_char * (r - left_index))
    goal = max(1000, m)
    head = max(0, a - 120)
    future = ts[r] if r < x.N else x.D
    tail = min(x.D, z + 240, max(future - 120, z) if future >= z else x.D)
    t = max(prior, min(head, x.D - goal))
    opts = {
        (t, min(x.D, t + 7000, max(t + goal, tail))),
        (max(t, min(a, x.D - m)), min(x.D, t + 7000, max(t + m, z))),
    }
    if r in extra or left_index in extra or (m < 1000 and z - a < 1000):
        v = max(prior, min(head, z - goal))
        opts.add((v, min(x.D, v + 7000, max(v + goal, z))))
        if r in extra:
            target = min(z + 240, future)
            opts.add((max(prior, min(head, target - goal)), min(target, x.D)))
    from .reserve import add

    opts.update(add(x, left_index, r, a, z, ts, prior))
    return sorted(((i, j) for i, j in opts if prior <= i and j <= x.D and (m <= j - i <= 7000)))
