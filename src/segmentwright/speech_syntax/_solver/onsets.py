from collections import defaultdict

from .pauses import pairs
from .returns import Evidence
from .unicode import identity


def isolated(x):
    ev = Evidence(x)
    v = ev.view
    first = defaultdict(list)
    for o in x.obs.values():
        if (
            o["src"] != "cohere"
            or not o["indices"]
            or (not o["exact"])
            or o["ambiguous"]
            or (not o["left"])
        ):
            continue
        i = min(o["indices"])
        j = max(o["indices"])
        tail = v.pos(j)
        if (
            tail is None
            or not identity(o["text"])
            or identity(x.text[i : v.ends[tail]]) != identity(o["text"])
        ):
            continue
        p = v.at(i)
        if p is not None and v.after(p) == i:
            first[p].append(o)
    sites = sorted(ev.sites | {i for i in ev.locked if i is not None})
    for p, group in sorted(first.items()):
        if not ev.open(p):
            continue
        a, b = x.bounds(p)
        if not 320 <= b - a <= 1000 or x.Z[p]["q"] < 320:
            continue
        q = next((i for i in sites if i > p and (i in ev.locked or x.Z[i]["q"] >= 160)), None)
        if q is None or q in ev.locked:
            continue
        c, d = x.bounds(q)
        if None in (c, d) or not 0 < c - b <= 1000:
            continue
        if not any(o["a"] < c and b < o["b"] for o in group):
            continue
        if any(r["a"] < a and r["b"] > b for r in ev.rows):
            continue
        ons = [
            r
            for r in ev.rows
            if abs(b - r["a"]) <= 320
            and r["b"] >= c
            and r["indices"]
            and (not r["ambiguous"])
            and (min(r["indices"]) >= p)
        ]
        if not ons or any(min(o["indices"]) < q <= max(o["indices"]) for o in ons):
            continue
        yield dict(
            p=p,
            q=q,
            edges=[a, b, c, d],
            quiet=x.Z[p]["q"],
            moss=[r["id"] for r in ons],
            cohere=[o["id"] for o in group],
        )


def evidence(x, tags):
    from .alignment import edge_start

    ev = Evidence(x)
    v = ev.view
    if "onset" in tags:
        starts = defaultdict(list)
        for o in ev.rows:
            p = edge_start(v, o)
            if p is not None:
                starts[p].append(o)
        for p, obs in starts.items():
            if len({o["window"] for o in obs}) < 2 or p in ev.locked or p in ev.linked:
                continue
            if any(o["indices"] and min(o["indices"]) < p <= max(o["indices"]) for o in ev.rows):
                continue
            t = min(o["a"] for o in obs)
            a, b = x.bounds(p)
            if None in (a, b) or t - a < 320 or max(o["a"] for o in obs) - t > 160:
                continue
            head = v.after(p)
            active = [left_index for left_index, h in x.voice[head] if h > left_index]
            if active and abs(t - min(active)) <= 160:
                yield (p, "onset", t)
    if "window" in tags:
        turns = defaultdict(list)
        for left_index, r, *_ in pairs(x):
            if left_index["ambiguous"] or r["ambiguous"]:
                continue
            a, b = (left_index["b"], r["a"])
            opts = []
            for p in ev.sites:
                u, h = x.bounds(p)
                if None in (u, h) or h < u or max(abs(u - a), abs(h - b)) > 160:
                    continue
                left, right = (x.T[v.before(p)], x.T[v.after(p)])
                if (
                    None in (*left, *right)
                    or max(left[0], left_index["a"]) >= min(left[1], a)
                    or max(right[0], b) >= min(right[1], r["b"])
                ):
                    continue
                opts.append((max(abs(u - a), abs(h - b)), abs(u - a) + abs(h - b), p))
            opts.sort()
            if not opts or (len(opts) > 1 and opts[0][:2] == opts[1][:2]):
                continue
            p = opts[0][-1]
            turns[p].append(
                (
                    left_index["window"],
                    b,
                    max(left_index["indices"], default=-1) < p <= min(r["indices"], default=x.N),
                )
            )
        for p, rows in turns.items():
            if (
                max((t for _, t, _ in rows)) - min((t for _, t, _ in rows)) > 160
                or len({w for w, _, _ in rows}) < 2
                or (not all((g for _, _, g in rows)))
            ):
                continue
            if p in ev.locked or p in ev.linked or x.scores[p]["inside"]:
                continue
            if not x.Z[p]["q"] and (x.scores[p].get("L") or 0) <= 0:
                continue
            yield (p, "window", min((t for _, t, _ in rows)))


def choose(raw, prior, x):
    at = defaultdict(list)
    for p, k, t in raw:
        at[p].append((k, t))
    choices = []
    for p, rows in at.items():
        c = next((c for c in prior if c.l < p < c.r), None)
        if c is None or c.b or (not any(x.voice[c.l : p])):
            continue
        first = min((t for _, t in rows))
        last = max((t for _, t in rows))
        if last - first > 160 or first - c.s < 1000 or c.e - last < 1000:
            continue
        choices.append((-(first - c.s), p, "+".join(sorted((k for k, _ in rows))), first))
    return [z[1:] for z in sorted(choices)]
