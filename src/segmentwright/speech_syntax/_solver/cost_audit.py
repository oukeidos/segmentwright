from . import display_checks as bc
from .timing import options


def timing(x, c, a, z, ts, prior, short, extra):
    left_index, r, s, e, b = c
    opts, goal = options(x, left_index, r, a, z, ts, prior, extra)
    assert (s, e) in opts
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
    left, right, *_ = c
    opts, _ = options(x, left, right, a, z, ts, prior, extra)
    return sorted(opts)
