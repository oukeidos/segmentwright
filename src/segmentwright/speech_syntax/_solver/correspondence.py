from bisect import bisect_left

from . import digest as f5
from .events import letters, quiet, total
from .normalize import norm


def union(ranges):
    out = []
    for a, b in sorted(ranges):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlap(a, b, x, y):
    return max(0, min(b, y) - max(a, x))


def inside(c, a, b):
    return union(((max(a, x), min(b, y)) for x, y in c.vad if x < b and y > a))


def evidence(c, e, rows):
    h, a, b = (e["h"], e["a"], e["b"])
    adjacent = {z["id"] for z in rows if z["src"] == "moss" and z["id"] in e["members"]}
    rights = {s.rsplit(".", 1)[0] + "." + str(int(s.rsplit(".", 1)[-1]) + 1) for s in adjacent}
    left = {}
    right = {}
    cross = []
    refs = set()
    for r in rows:
        ix = r["indices"]
        if not ix or r["b"] < min(a, h) - 3200 or r["a"] > max(b, h) + 3200:
            continue
        L = r["id"] in adjacent or (r["b"] <= h and r["b"] >= min(a, h) - 1800)
        R0 = r["id"] in rights or (r["a"] >= h and r["a"] <= max(b, h) + 1800)
        if L or R0:
            refs.add(r["id"])
            dest = left if L else right
            for i in ix:
                key = (i, r["src"])
                dest[key] = max(dest.get(key, 0), r["strength"])
        elif r["a"] < h < r["b"] and r["strength"] >= 2:
            cross.append(r)
    for k in left.keys() & right.keys():
        left.pop(k)
        right.pop(k)
    L = {i for i, s in left if left[i, s] >= 2}
    U = {i for i, s in right if right[i, s] >= 2}
    strong = e["M"] and e["D"] and bool(e["both"]) and (not e["no_side"])
    Q = e["silent"]
    W = b - a
    rest = Q >= 580 or (W >= 900 and Q >= 300) or (W >= 320 and Q >= 180 and (e["J"] >= 2))
    words = bool(e["both"] or (L and U and (max(L) < min(U))))
    e.update(
        hard=strong,
        rest=rest,
        words=words,
        obs=sorted(refs),
        cross=[r["id"] for r in cross],
        left=sorted(L),
        right=sorted(U),
    )
    return (left, right, cross)


def endpoints(c, T):
    pos = letters(c)
    q = {}
    for i in c.Z:
        j = bisect_left(pos, i)
        if 0 < j < len(pos):
            x, y = pos[j - 1 : j + 1]
            left_index, r = (T[x][1], T[y][0])
            q[i] = (x, y, left_index, r, quiet(c, left_index, r))
    return q


def collapse(events):
    out = []
    duplicates = []

    def strength(e):
        return (
            e["hard"],
            bool(e["alternatives"]),
            e["skip"][1],
            bool(e["both"]),
            e["words"],
            len(e["left"]) + len(e["right"]),
        )

    def same(e, q):
        if set(e["both"]) & set(q["both"]) and abs(e["h"] - q["h"]) < 450:
            return True
        if set(e["pair"]) & set(q["pair"]):
            return False
        if abs(e["h"] - q["h"]) <= 170 and set(e["local"]) & set(q["local"]):
            return not (
                e["M"]
                and q["M"]
                and e["both"]
                and q["both"]
                and set(e["both"]).isdisjoint(q["both"])
            )
        return (
            not e["M"]
            and (not q["M"])
            and (
                overlap(e["a"], e["b"], q["a"], q["b"])
                >= max(180, 0.6 * min(e["b"] - e["a"], q["b"] - q["a"]))
            )
        )

    for e in sorted(events, key=strength, reverse=True):
        prev = next((q for q in out if same(e, q)), None)
        if prev:
            e["duplicate_of"] = prev["id"]
            duplicates.append(e)
        else:
            out.append(e)
    return (sorted(out, key=lambda x: (x["h"], x["id"])), duplicates)


def plus(x, y):
    return tuple((a + b for a, b in zip(x, y, strict=False)))


def project(c, T, claims, ambiguous, picks, rows):
    spans = []
    sound = []
    cursor = 0
    opened = 0
    for e, z in picks + [(None, dict(i=len(c.t), kind="end", edge=[c.ms, c.ms]))]:
        end = z["i"]
        kind = z["kind"]
        a, b = z["edge"]
        assert cursor < end <= len(c.t) and opened <= a <= b <= c.ms and c.span(cursor, end)
        right = dict(at=end, kind=kind, evidence=e["members"] if e else [])
        spans.append(
            dict(
                start=cursor,
                end=end,
                text=c.t[cursor:end],
                right=right,
                edge_ms=[a, b],
                relation="switch" if kind == "turn" else "end" if kind == "end" else "undetermined",
            )
        )
        ix = [i for i in range(cursor, end) if norm(c.t[i])]
        supports = union((max(opened, T[i][0]), min(a, T[i][1])) for i in ix)
        timed = union(((x, y) for left_index, r in supports for x, y in inside(c, left_index, r)))

        def bound(i, *, a=a, opened=opened):
            direct = [z for z in claims[i] if z["strength"] >= 2 and overlap(*T[i], z["a"], z["b"])]
            lo = max([z["a"] for z in direct] + [opened])
            hi = min([z["b"] for z in direct] + [a])
            return [lo, hi] if hi > lo and direct else None

        sound.append(
            dict(
                start=cursor,
                end=end,
                first_range=bound(ix[0]),
                last_range=bound(ix[-1]),
                support=timed,
                voiced_ms=total(timed),
                alignment=supports,
                weak=[i for i in ix if not claims[i]],
                uncertain=[i for i in ix if not claims[i] and ambiguous[i]],
                evidence=sorted({x["id"] for i in ix for x in claims[i]}),
                overlap=[e["b"], e["a"]] if e and e["over"] else None,
                unresolved=e["competing"] if e and len(e["competing"]) > 1 else [],
            )
        )
        cursor = end
        opened = b
    tr = dict(pcm=c.pcm, spans=spans)
    return (dict(timeline=tr, sha=f5.hashvalue(tr), times=T, locks={}, legacy=False), sound)
