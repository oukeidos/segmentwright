from bisect import bisect_left, bisect_right
from collections import defaultdict

from . import seams as speech5
from .correspondence import collapse, endpoints, evidence, plus
from .events import initial, letters, mid, quiet, total
from .recognition import observe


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


def edits(r):
    return sum(r.get(t, 0) for t in ("insertions", "deletions", "substitutions"))


def reliability(r):
    if not r["indices"]:
        return 0
    if r["single"]:
        return 1
    return 3 if r["exact"] else 2 if len(r["indices"]) >= 3 and edits(r) <= 1 else 1


def temporal(c, rows, events):
    T = c.g["M"]
    pos = letters(c)
    claims = defaultdict(list)
    ambiguous = defaultdict(list)
    for x in rows:
        x["strength"] = reliability(x)
        for i in x["indices"]:
            claims[i].append(x)
        for alt in x["alt"]:
            for i in alt:
                ambiguous[i].append(x)
    proposals = defaultdict(list)
    audit = []
    for r in rows:
        ix = r["indices"]
        if len(ix) < 2 or not r["exact"]:
            continue
        a, b = (r["a"], r["b"])
        far = [i for i in ix if T[i][0] > b + 320 or T[i][1] < a - 320]
        if not far:
            continue
        nearby = [
            x
            for x in rows
            if x["src"] != r["src"]
            and x["strength"] >= 2
            and overlap(a, b, x["a"], x["b"])
            and (len(set(ix) & set(x["indices"])) >= 2)
        ]
        active = inside(c, a, b)
        opposing = [
            x
            for i in far
            for x in claims[i]
            if x["strength"] >= 2 and (not overlap(a, b, x["a"], x["b"]))
        ]
        other = [
            x
            for i in far
            for x in ambiguous[i]
            if x["full"] and (not x["single"]) and (not overlap(a, b, x["a"], x["b"]))
        ]
        u = dict(
            id=r["id"],
            range=[min(ix), max(ix) + 1],
            far=far,
            against=sorted({x["id"] for x in opposing + other}),
            partners=[x["id"] for x in nearby],
        )
        audit.append(u)
        turns = [e for e in events if e["M"] and e["D"] and e["both"] and (not e["no_side"])]
        if any(ix[0] < p <= ix[-1] for e in turns for p in e["both"]):
            u["state"] = "across_verified_switch"
            continue
        if opposing or other or (not active):
            u["state"] = "competing_occurrence" if opposing or other else "inactive"
            continue
        moss = [x for x in nearby if x["src"] == "moss"]
        if r["src"] == "moss" and nearby:
            moss = [r]
        if moss:
            z = min(
                moss,
                key=lambda x: (
                    -len(set(x["indices"]) & set(ix)),
                    edits(x),
                    x["b"] - x["a"],
                    x["id"],
                ),
            )
            lo, hi = (z["a"], z["b"])
            if not set(far) <= set(z["indices"]):
                rivals = [
                    p
                    for p in rows
                    if p["src"] == "moss"
                    and p["norm"]
                    and (overlap(a, b, p["a"], p["b"]) >= 100)
                    and (
                        min(far) > max(z["indices"])
                        and p["a"] >= hi - 60
                        or (max(far) < min(z["indices"]) and p["b"] <= lo + 60)
                    )
                ]
                if rivals or (min(far) <= max(z["indices"]) and max(far) >= min(z["indices"])):
                    u["state"] = "voice_not_unique"
                    continue
                u["uncertain_time"] = True
        else:
            if active[0][0] <= a or active[-1][1] >= b:
                u["state"] = "single_family_unbounded"
                continue
            lo = active[0][0]
            hi = active[-1][1]
        kept = [i for i in ix if i not in far and overlap(*T[i], lo, hi)]
        if not kept:
            u["state"] = "no_common_anchor"
            continue
        if min(far) > max(kept):
            lo = max(lo, T[min(kept)][0])
        if max(far) < min(kept):
            hi = min(hi, T[max(kept)][1])
        for e in turns:
            if not lo <= e["h"] <= hi:
                continue
            if max(e["both"]) <= ix[0]:
                lo = max(lo, e["b"])
            if min(e["both"]) > ix[-1]:
                hi = min(hi, e["a"])
        left_index = bisect_left(pos, ix[0])
        h = bisect_right(pos, ix[-1])
        if left_index:
            lo = max(lo, T[pos[left_index - 1]][1])
        if h < len(pos):
            hi = min(hi, T[pos[h]][0])
        pieces = inside(c, lo, hi)
        if total(pieces) < len(ix):
            u["state"] = "no_duration"
            continue
        u.update(state="offered", support=pieces)
        (int(bool(nearby)) * len(far), len(far), len(ix), -total(pieces))

        def at(d, end=False, *, pieces=pieces):
            for left_index, h in pieces:
                if d < h - left_index or (end and d == h - left_index):
                    return left_index + d
                d -= h - left_index
            return pieces[-1][1]

        n = total(pieces)
        marks = {
            i: [at(n * j // len(ix)), at(n * (j + 1) // len(ix), True)] for j, i in enumerate(ix)
        }
        proposals[ix[0], ix[-1] + 1, tuple(map(tuple, pieces))] = (u, marks)
    return (sorted(proposals.values(), key=lambda x: x[0]["range"]), claims, ambiguous, audit)


def assignments(c, opts):

    def expand(p, limit, ts, moved, records):
        yield (ts, moved, records)
        for j in range(p, len(opts)):
            e, m = opts[j]
            a, b = e["range"]
            if a < limit:
                continue
            nt = ts.copy()
            s = moved.copy()
            for i, w in m.items():
                nt[i] = w
                s[i] = e["id"]
            yield from expand(j + 1, b, nt, s, records + [e])

    yield from expand(0, 0, c.g["M"], {}, [])


def subtract(seg, holes):
    out = []
    for a, b in seg:
        for x, y in holes:
            if b <= x:
                break
            if y <= a:
                continue
            if a < x:
                out.append([a, x])
            a = max(a, y)
        if a < b:
            out.append([a, b])
    return out


def speech_only(rows):
    claims = union((r["a"], r["b"]) for r in rows if r["indices"] and r["src"] == "moss")
    grounded = union((r["a"], r["b"]) for r in rows if r["strength"] >= 2 and r["src"] == "cohere")
    free = []
    unknown = []
    for r in rows:
        if r["src"] != "moss" or not r["norm"] or r["indices"]:
            continue
        if r["alt"]:
            unknown.append(r["id"])
            continue
        disjoint = subtract([[r["a"], r["b"]]], union(claims + grounded))
        if disjoint:
            free.append(dict(id=r["id"], range=[r["a"], r["b"]], parts=disjoint, source=[]))
        else:
            unknown.append(r["id"])
    return (free, unknown, union(s for r in free for s in r["parts"]))


def variants(c, e, rows, ends, moved):
    a, b, h = (e["a"], e["b"], e["h"])
    L, R0, cross = evidence(c, e, rows)
    M, D, hard = (e["M"], e["D"], e["hard"])
    both = set(e["both"])
    K = {i for i, n in e["K"].items() if n}
    conflict = bool(e["same"]) and M
    strong = hard or (
        M and both and (not conflict) and (not e["contrary"] or bool(K & both) or e["pair"])
    )
    support = bool(
        M
        and (not e["no_side"])
        and (
            both or (e["side"] and (K or e["words"] or D or e["pair"])) or (D and K and e["words"])
        )
    )
    independent = bool(
        D and (not M) and K and (not e["contrary"]) and (not e["same"]) and e["words"]
    )
    separated = e["rest"]
    types = []
    if hard or strong or (support and (not conflict) and (K or D or e["pair"])) or independent:
        types.append("turn")
    elif support or (M and D and e["words"]):
        types.append("review")
    if separated and (not hard):
        types.append("pause")
    skip = 0
    if types and types[0] == "turn":
        skip = 9 if hard else 6 if strong else 4
    elif "review" in types:
        skip = 2
    if separated:
        skip = max(skip, 3 if e["silent"] >= 580 else 2)
    choices = []
    e["offered"] = 0
    e["disputed"] = 0
    e["lower_bound_dropped"] = 0
    e["claim"] = (
        "switch"
        if "turn" in types
        else "possible"
        if "review" in types
        else "silence"
        if separated
        else "unassigned"
    )
    if hard:
        types = ["turn"]
    e["skip"] = [int(hard), skip, 0, 0, 0]
    e["alternatives"] = choices
    if not types:
        return e
    positions = sorted((set(e["points"]) | both) & ends.keys())
    for i in positions:
        if not speech5.legal_text(c.t, i) or i in c.denied:
            continue
        x, y, left_index, r, sil = ends[i]
        if x in moved and moved.get(x) == moved.get(y):
            continue
        if hard and i not in both:
            continue
        e["offered"] += 1
        lc = L.get((x, "cohere"), 0)
        lm = L.get((x, "moss"), 0)
        rc = R0.get((y, "cohere"), 0)
        rm = R0.get((y, "moss"), 0)
        anchored = max(lc, lm) >= 2 and max(rc, rm) >= 2
        misplaced = {(p, f) for (p, f), v in L.items() if v >= 2 and p >= i} | {
            (p, f) for (p, f), v in R0.items() if v >= 2 and p < i
        }
        foreign = len(misplaced)
        uncertain = sum(
            1
            for p in e["order"]
            if p < i
            and e["time"][p][0] > max(b, h) + 80
            and (p not in e["left"])
            or (p >= i and e["time"][p][1] < min(a, h) - 80 and (p not in e["right"]))
        )
        carried = {
            z["src"] for z in cross if z["indices"][0] < i <= z["indices"][-1] and (not edits(z))
        }
        near = abs(a - left_index) <= 360 and abs(b - r) <= 360
        for kind in types:
            turn = kind != "pause"
            loss = foreign * 2 + uncertain
            if turn:
                if both and i not in both:
                    loss += 3
                if e["side"] and i not in e["side"]:
                    loss += 1
                if not (i in both or i in e["side"] or i in K or anchored):
                    loss += 2
                if i in e["same"] and (not D):
                    loss += 2
                if e["over"] and (not (i in both or anchored)):
                    loss += 2
            else:
                if carried and (not (anchored or i in K)):
                    loss += 1
                if "turn" in types:
                    loss += 3
                if not near and (not anchored):
                    loss += 1
            if K and i not in K and (not (i in both and M)):
                loss += 1
            if not (anchored or i in both or i in K or near):
                loss += 1
            if not hard and loss > skip:
                e["lower_bound_dropped"] += 1
                continue
            if (
                i not in both
                and i not in K
                and (not anchored)
                and (left_index > max(b, h) + 480 or r < min(a, h) - 480)
            ):
                loss += 1
            if turn and (i in both or anchored):
                edge = [a, b]
            elif near:
                edge = [left_index, r]
            else:
                edge = [min(left_index, a), max(r, b)]
            if x in moved:
                edge[0] = left_index
            if y in moved:
                edge[1] = r
            if r - left_index >= 900 and (x in moved or y in moved):
                edge = [left_index, r]
            if e["over"] and turn:
                edge = [h, h]
            elif edge[0] > edge[1]:
                edge = [sum(edge) // 2] * 2
            explained = sum(z >= 2 for z in (lc, rc, lm, rm))
            score = [
                int(hard and (not turn)),
                loss,
                4 - explained,
                max(0, edge[0] - left_index - 160) + max(0, r - edge[1] - 160),
                abs(left_index - a) + abs(r - b),
            ]
            choices.append(
                dict(
                    i=i,
                    kind=kind,
                    score=score,
                    edge=edge,
                    foreign=foreign,
                    reliable=anchored,
                    same_phrase=sorted(carried),
                    pair=e["pair"],
                )
            )
    e["disputed"] = len({v["i"] for v in choices})
    if not choices:
        e["unplaced"] = "no_support" if not e["words"] else "incompatible_or_unavailable"
    return e


def scoretime(c, T, claims, unvoiced, moved):
    unavailable = bad = timed = unsupported = drift = 0
    for i in letters(c):
        a, b = T[i]
        p, q = c.g["M"][i]
        evidence = {
            src: min(
                (
                    edits(x) + int(a > x["b"] + 320 or b < x["a"] - 320)
                    for x in claims[i]
                    if x["src"] == src and x["strength"] >= 2
                ),
                default=None,
            )
            for src in ("moss", "cohere")
        }
        bad += sum(n for n in evidence.values() if n)
        timed += sum(n == 0 for n in evidence.values())
        unavailable += all(n is None for n in evidence.values())
        unsupported += sum((overlap(a, b, x, y) for x, y in unvoiced)) + quiet(c, a, b)
        drift += abs(p - a) + abs(q - b)
    return [0, bad + unavailable, -timed, unsupported, drift]


def owner_rows(events, rows):
    chosen = defaultdict(list)
    for z in rows:
        if not z["indices"]:
            continue
        edges = set()
        for left in [True, False]:
            ts = z["b"] if left else z["a"]
            q = z["id"]
            if not left and z["src"] == "moss":
                q = q.rsplit(".", 1)[0] + "." + str(int(q.rsplit(".", 1)[1]) - 1)
            pool = [
                (q not in e["members"], abs(ts - (e["a"] if left else e["b"])), e["id"])
                for e in events
                if q in e["members"]
                or (
                    (ts <= e["h"] if left else ts >= e["h"])
                    and abs(ts - (e["a"] if left else e["b"])) <= 1800
                )
            ]
            if pool:
                edges.add(min(pool)[2])
        through = [(abs(mid(z) - e["h"]), e["id"]) for e in events if z["a"] < e["h"] < z["b"]]
        if through:
            edges.add(min(through)[1])
        for ID in edges:
            chosen[ID].append(z)
    return chosen


def presentation(c, T, claims, ambiguous, picks, rows, holes):
    from .correspondence import project

    v, sp = project(c, T, claims, ambiguous, picks, rows)
    old = None
    for _j, s in enumerate(sp):
        pieces = subtract(s["support"], holes)
        ov = s["overlap"]
        for part in [old, ov]:
            if part:
                pieces = union(pieces + [part])
        s.update(support=pieces, voiced_ms=total(pieces))
        old = ov
    v["support"] = sp
    return (v, sp)


__all__ = ["collapse", "endpoints", "initial", "observe", "plus"]
