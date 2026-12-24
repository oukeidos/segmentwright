from collections import defaultdict
from itertools import chain

import regex

from . import signals as stack6

norm = stack6.norm
MARGIN = 950
MAX_EDIT_PATHS = 32


def _source(c):
    chars = []
    offsets = []
    for m in regex.finditer("\\X", c.t):
        s = norm(m[0])
        chars.append(s)
        offsets.extend([(m.start(), m.end())] * len(s))
    unknown = set(c.g["unknown"])
    times = c.g["M"]
    timing = []
    for a, b in offsets:
        real = [times[i] for i in range(a, b) if i not in unknown]
        timing.append((real[0][0], real[-1][1]) if real else (times[a][0], times[a][0]))
    return ("".join(chars), offsets, timing)


def _edits(q, s, start, end, eligible):
    n = end - start
    null = (0, ((),))
    prev = [null] * (n + 1)
    best = 0
    paths = set()
    pruned = False
    for u, char in enumerate(q):
        cur = [null]
        for k in range(n):
            v = start + k
            equal = char == s[v]
            diag = prev[k][0] + (2 if equal else -2)
            left = cur[k][0] - 2
            up = prev[k + 1][0] - 2
            score = max(diag, left, up)
            if score <= 0:
                cur.append(null)
                continue
            opts = set()
            if diag == score:
                for path in prev[k][1]:
                    opts.add(path + ((u, v),) if equal else path)
            if left == score:
                opts.update(cur[k][1])
            if up == score:
                opts.update(prev[k + 1][1])
            if len(opts) > MAX_EDIT_PATHS:
                ordered = sorted(opts)
                opts = ordered[: MAX_EDIT_PATHS // 2] + ordered[-MAX_EDIT_PATHS // 2 :]
                pruned = True
            cur.append((score, tuple(opts)))
            if not equal or score < best:
                continue
            for pairs in opts:
                if len(pairs) < 2 or not any((i in eligible for _, i in pairs)):
                    continue
                if score > best:
                    best = score
                    paths.clear()
                paths.add(pairs)
        prev = cur
    return (sorted(paths), pruned)


def _match(q, s, offsets, timing, a, b):
    near = {
        i
        for i, (left_index, r) in enumerate(timing)
        if left_index <= b + MARGIN and r >= a - MARGIN
    }
    overlap = {i for i in near if max(a, timing[i][0]) < min(b, timing[i][1])}

    def full_cluster(i, j):
        return (not i or offsets[i - 1] != offsets[i]) and (
            j == len(s) or offsets[j - 1] != offsets[j]
        )

    def candidate(pairs):
        src = [v for u, v in pairs]
        indices = sorted(set(chain.from_iterable(range(*offsets[v]) for v in src)))
        left = pairs[0][0] == 0
        right = pairs[-1][0] == len(q) - 1
        whole = len(pairs) == len(q) and src[-1] - src[0] + 1 == len(q)
        if not full_cluster(src[0], src[-1] + 1):
            return None
        ops = []
        for (u, v), (x, y) in zip(pairs, pairs[1:], strict=False):
            dq = x - u - 1
            ds = y - v - 1
            if dq or ds:
                ops.append([min(dq, ds), max(0, dq - ds), max(0, ds - dq)])
        return dict(
            indices=indices,
            left=left,
            right=right,
            full=whole,
            touch=sum(i in overlap for i in src),
            matches=[[u, offsets[v][0]] for u, v in pairs],
            substitutions=sum(x[0] for x in ops),
            insertions=sum(x[1] for x in ops),
            deletions=sum(x[2] for x in ops),
            clipped=[pairs[0][0], len(q) - 1 - pairs[-1][0]],
        )

    exact = []
    remote = []
    i = s.find(q)
    while i >= 0:
        j = i + len(q)
        if full_cluster(i, j):
            if any(v in near for v in range(i, j)):
                exact.append(candidate(tuple(enumerate(range(i, j)))))
            elif len(q) > 1:
                remote.append(i)
        i = s.find(q, i + 1)
    if exact:
        return (exact, False, [])
    partial = []
    pruned = False
    if near and len(q) >= 2:
        start = max(0, min(near) - len(q))
        end = min(len(s), max(near) + 1 + len(q))
        paths, pruned = _edits(q, s, start, end, near)
        partial = [x for path in paths if (x := candidate(path))]
    return (partial, pruned, [candidate(tuple(enumerate(range(i, i + len(q))))) for i in remote])


def _record(row, options, pruned=False):
    keys = sorted({tuple(x["indices"]) for x in options})
    row.update(
        placements=options,
        pruned=pruned,
        ambiguous=False,
        indices=[],
        exact=False,
        alt=[],
        left=False,
        right=False,
        full=False,
        matches=[],
        touch=0,
        kind="none",
    )
    if not options:
        return
    one = options[0]
    if len(options) > 1 or pruned:
        row.update(
            ambiguous=True,
            alt=[list(k) for k in keys],
            full=all(x["full"] for x in options),
            kind="repeat" if all(x["full"] for x in options) else "partial_tie",
        )
    elif not one["touch"]:
        row.update(alt=[one["indices"]], kind="near", full=one["full"], ambiguous=True)
    else:
        row.update(one)
        row.update(
            exact=one["full"],
            kind=("single" if row["single"] else "exact") if one["full"] else "partial",
        )


def _restrict(rows, groups, remote):
    for group in groups:
        seq = [rows[i] for i in group]
        strong = [(j, r) for j, r in enumerate(seq) if r["exact"] and (not r["single"])]
        for j, r in enumerate(seq):
            if not r["norm"] or r["kind"] == "invalid":
                continue
            lo = max((s["indices"][-1] + 1 for k, s in strong if k < j), default=0)
            hi = min((s["indices"][0] for k, s in strong if j < k), default=None)

            def fits(x, *, hi=hi, lo=lo):
                return lo <= x["indices"][0] and (hi is None or x["indices"][-1] < hi)

            if r["exact"]:
                continue
            valid = [x for x in r["placements"] if fits(x)]
            if valid and len(valid) < len(r["placements"]):
                r["unconstrained"] = r["placements"]
                _record(r, valid, r["pruned"])
                r["order_restricted"] = True
            if not valid and lo and (hi is not None):
                far = [x for x in remote.get(r["id"], []) if fits(x)]
                if far:
                    r["unconstrained"] = r["placements"]
                    _record(r, far)
                    r["kind"] = "remote"
                    r["order_restricted"] = True


def _conflicts(rows, groups):
    conflict = defaultdict(set)

    def mark(x, y):
        conflict[x["id"]].add(y["id"])
        conflict[y["id"]].add(x["id"])

    for group in groups:
        active = [rows[i] for i in group if rows[i]["indices"]]
        for j, x in enumerate(active):
            for y in active[j + 1 :]:
                if x["indices"][-1] >= y["indices"][0]:
                    if x["exact"] == y["exact"]:
                        mark(x, y)
                    else:
                        weak, strong = (x, y) if y["exact"] else (y, x)
                        conflict[weak["id"]].add(strong["id"])
    claims = defaultdict(list)
    for r in rows:
        if not r["exact"]:
            continue
        key = tuple(r["indices"])
        for x in claims[key]:
            if min(x["b"], r["b"]) <= max(x["a"], r["a"]):
                mark(x, r)
        claims[key].append(r)
    for r in rows:
        if r["id"] in conflict:
            r.update(
                conflict=sorted(conflict[r["id"]]),
                kind="conflict",
                ambiguous=True,
                exact=False,
                alt=[r["indices"]],
                indices=[],
                left=False,
                right=False,
                matches=[],
                touch=0,
            )


def observe(c, asr):
    s, offsets, timing = _source(c)
    rows = []
    groups = []
    remote = {}

    def add(ident, src, a, b, text, speaker=None, window=None):
        a, b = (round(a), round(b))
        text = text or ""
        q = norm(text)
        row = dict(
            id=ident,
            src=src,
            a=a,
            b=b,
            text=text,
            norm=q,
            single=len(q) == 1,
            window=window,
            speaker=speaker,
        )
        rows.append(row)
        _record(row, [])
        if not 0 <= a < b <= c.ms:
            row["kind"] = "invalid"
            return
        if not q:
            row["kind"] = "empty"
            return
        options, pruned, far = _match(q, s, offsets, timing, a, b)
        if far:
            remote[ident] = far
        _record(row, options, pruned)

    for w in c.wins:
        j = int(w["j"])
        first = len(rows)
        for i, z in enumerate(w["segments"]):
            add(f"moss{j}.{i}", "moss", z["start_ms"], z["end_ms"], z["text"], z.get("channel"), j)
        groups.append(range(first, len(rows)))
    for (a, b), text in sorted(asr.items()):
        add(f"cohere{a}.{b}", "cohere", a, b, text)
    _restrict(rows, groups, remote)
    _conflicts(rows, groups)
    assert len({x["id"] for x in rows}) == len(rows)
    return rows
