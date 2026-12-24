import collections as co
import math
import statistics as st

from .activity import active, delta, distance_to_interval
from .normalize import norm
from .source import pairs


def group(raw, Z):
    order = list(Z)
    clusters = []
    for x in sorted(raw, key=lambda x: (x["h"], x["id"])):
        if x.get("rep") != x["id"]:
            continue
        h = x["h"]
        a = x["a"]
        b = x["b"]
        left = x.get("left", [])
        right = x.get("right", [])

        def err(i, *, a=a, b=b):
            v = Z[i]
            return (abs(a - v["l"]) + abs(b - v["r"]) if v["l"] is not None else math.inf, i)

        base = min(Z, key=err, default=None)
        ns = [i for i in Z if distance_to_interval(h, Z[i]) <= 480]
        if base and Z[base]["l"] is not None:
            p = order.index(base)
            ns += order[max(0, p - 1) : p + 2]
        ns += left + right + x.get("weak", [])
        x["pool"] = sorted(set(ns))
        x["top"] = min(x.get("both") or left + right or ns, key=err, default=None)

        def near(y, *, x=x):
            return (
                abs(order.index(y["top"]) - order.index(x["top"]))
                if None not in (y["top"], x["top"])
                else 99
            )

        def compat(y, *, a=a, b=b, x=x):
            if y["b"] - y["a"] >= 1200 or b - a >= 1200:
                return False
            if y["src"] == x["src"] == "moss" and y["w"] == x["w"]:
                return False
            return not (
                x.get("call") == y.get("call")
                and x["D"]
                and y["D"]
                and (x["nem"][0][0] == y["nem"][1][0])
            )

        gs = [
            g
            for g in clusters
            if h - g[0]["h"] <= 180 and near(g[0]) <= 1 and all(compat(y) for y in g)
        ]
        if gs:
            min(gs, key=lambda g: (h - g[0]["h"], near(g[0]), g[0]["id"])).append(x)
        else:
            clusters.append([x])
    return clusters


def jobs(groups, vad, D, wins):
    V = sorted(
        list(map(tuple, vad))
        + [
            (z["start_ms"], z["end_ms"])
            for w in wins
            for z in w["segments"]
            if 0 <= z["start_ms"] < z["end_ms"] <= D
        ]
    )
    U = []
    for a, b in V:
        if U and a <= U[-1][1]:
            U[-1][1] = max(U[-1][1], b)
        else:
            U.append([a, b])
    work = []
    pairs0 = co.defaultdict(list)
    for g in groups:

        def rank(x):
            return (
                (0 if x.get("short") else 1)
                if x.get("M")
                else 2
                if x["D"]
                else 3
                if x["src"] == "align"
                else 4
            )

        v = min(map(rank, g))
        cand = [x for x in g if rank(x) == v]
        m = st.median(x["h"] for x in cand)
        x = min(cand, key=lambda x: (abs(x["h"] - m), x["h"], x["id"]))
        h = x["h"]
        a, b = (x["a"], x["b"]) if x["b"] - x["a"] >= 1200 else (h, h)
        cuts = []
        if active(U, a - 2900, a) >= 80 and active(U, b, b + 2900) >= 80:
            for s, r in [(-160, 0), (0, 65), (160, 110)]:
                left_index = [max(0, a + s - 2900), min(D, a + s + r)]
                u = [max(0, b + s - r), min(D, b + s + 2900)]
                if min(left_index[1] - left_index[0], u[1] - u[0]) >= 320:
                    cuts += [left_index, u]
        for o in g:
            o["listen"] = "budget" if cuts else "inactive_or_edge"
        if not cuts:
            continue
        pair = {p for e in g for p in e.get("pair", [])}
        short = any(e.get("short") for e in g)
        diff = any(e["D"] or e.get("M") for e in g)
        J = max(e["J"] for e in g)
        same = any(e["D"] is False or e.get("M") is False for e in g)
        conflict = diff and (same or any(e.get("conflict") for e in g))
        weak = conflict or any(e.get("M") and (not e.get("both")) for e in g)
        tier = 1 if pair or (short and weak) else 2 if weak else 3 if diff else 4 if J >= 2 else 5
        for e in g:
            e["priority"] = [tier, short, diff, J, weak, conflict]
        if tier == 5 and all(e["b"] - e["a"] < 140 for e in g):
            for e in g:
                e["listen"] = "not_eligible"
            continue
        item = dict(
            center=h,
            origin=x["id"],
            ids=[o["id"] for o in g],
            cuts=cuts,
            order=[tier, not short, not diff, -J, h, x["id"]],
            pair=sorted(pair),
            weak=bool(weak),
        )
        work.append(item)
        for p in pair:
            pairs0[p].append(item)
    todo = []
    seen = set()
    count = co.Counter()
    by = {j["origin"]: j for j in work}
    edges = {o: {v["origin"] for p in j["pair"] for v in pairs0[p]} - {o} for o, j in by.items()}

    def available(j):
        b = j["center"] // 180000
        return math.ceil(min(180000, D - b * 180000) / 5000) - count[b]

    def priority(o):
        return by[o]["order"]

    def weakfirst(o):
        return (not by[o]["weak"], by[o]["center"], o)

    for seed in sorted(by, key=priority):
        if seed in seen:
            continue
        stack = [seed]
        team = set()
        while stack:
            o = stack.pop()
            if o in team:
                continue
            team.add(o)
            stack.extend(edges[o] - team)
        seen.update(team)
        last = None
        while team:
            usable = {o for o in team if available(by[o]) > 0}
            if not usable:
                break
            near = usable & edges.get(last, set())
            ends = {o for o in usable if len(edges[o] & usable) <= 1}
            o = min(near or ends or usable, key=priority)
            b = by[o]["center"] // 180000
            if available(by[o]) == 1:
                peers = {n for n in usable if by[n]["center"] // 180000 == b}
                o = min(near & peers or peers, key=weakfirst)
            team.remove(o)
            j = by[o]
            count[b] += 1
            todo.append(j)
            last = o
    pos = {j["origin"]: n for n, j in enumerate(todo)}
    for j in todo:
        o = j["origin"]
        j["pair_status"] = {
            p: "unavailable"
            if len(pairs0[p]) != 2
            else "budget"
            if any(y["origin"] not in pos for y in pairs0[p])
            else "adjacent"
            if all(abs(pos[o] - pos[y["origin"]]) <= 1 for y in pairs0[p])
            else "overlap_conflict"
            for p in j["pair"]
        }
    return todo


def vote(G, Z, t, jobs0, cache, old=False):
    L = {j: "".join(map(norm, t[:j])) for j in Z}
    R = {j: "".join(map(norm, t[j:])) for j in Z}
    refs = {x["id"]: (x, g) for g in G for x in g}
    alljobs = []
    for job in jobs0:
        h = job["center"]
        if old:
            d, idx = min(
                ((abs(x["h"] - h), x["id"]) for x, g in refs.values()), default=(999, None)
            )
            if d > 450:
                continue
        else:
            idx = job["origin"]
        x, g = refs[idx]
        J = [
            i
            for i, v in Z.items()
            if v["l"] is not None
            and (
                abs(v["l"] - x["a"]) <= 690 and abs(v["r"] - x["b"]) <= 690
                if x["b"] - x["a"] >= 1200 and (not old)
                else max(0, v["l"] - h, h - v["r"]) <= 690
            )
        ]
        if x["b"] - x["a"] < 1200 or old:
            J = sorted(set(J + [i for y in g for i in y.get("left", []) + y.get("right", [])]))
        W = []
        pieces = [cache.get(tuple(w)) for w in job["cuts"]]
        results = []
        for left_index, r in zip(pieces[::2], pieces[1::2], strict=False):
            left_index = norm(left_index if isinstance(left_index, str) else "")
            r = norm(r if isinstance(r, str) else "")
            v = []
            for j in J:
                a = max(
                    p
                    for p in range(min(8, len(left_index)) + 1)
                    if L[j].endswith(left_index[len(left_index) - p :])
                )
                b = max(p for p in range(min(8, len(r)) + 1) if R[j].startswith(r[:p]))
                v.append((a + b, min(a, b), j, a, b))
            v.sort(reverse=True)
            valid = [p for p in v if p[0] >= 4 and p[1] >= 1]
            w = valid[0][2] if valid and (len(valid) == 1 or valid[0][:2] != valid[1][:2]) else None
            W.append(w)
            results.append(v)
        alljobs.append(dict(job=job, owner=idx, pieces=pieces, results=results, wins=W))
        for o in g:
            o["listen"] = idx
            for i, n in co.Counter(W).items():
                if i is None:
                    continue
                if i not in o["pool"]:
                    o["pool"].append(i)
                A = o.setdefault("K", {})
                A[i] = max(A.get(i, 0), min(n, 2))
    return alljobs


def classify(g, Z, deny, lm, hold=False):
    evidence = [x for x in g if not x.get("detached")]
    M = any(x.get("M") for x in evidence)
    D = any(x["D"] for x in evidence)
    S = any(x["D"] is False for x in evidence)
    C = any(x.get("M") is False and x.get("both") for x in evidence)
    J = max(x["J"] for x in g)
    over = max(x["a"] - x["b"] for x in g) > 500
    short = any(x.get("short") for x in g)
    pair = sorted({p for x in g for p in x.get("pair", [])})
    candidates = {}
    confirm = []
    review = []
    rests = []
    pending = []
    for i in sorted({i for x in g for i in x["pool"]} - deny):
        v = Z[i]
        A = v["A"]
        G = min(1, v["g"] / 400) if A else 0
        change = [x for x in evidence if x.get("M") and i in x["left"] + x["right"]]
        B = any(i in x["both"] for x in change)
        H = bool(change) and (not B)
        R = any(len({x["w"] for x in change if i in x[side]}) >= 2 for side in ("left", "right"))
        K = max(x.get("K", {}).get(i, 0) for x in g)
        same = any(x.get("M") is False and i in x["both"] for x in g)
        d = min(delta(x, v) for x in change or g)
        Q = round(
            3 * B
            + 1.35 * H
            + 0.55 * R
            + 0.8 * K
            + 0.3 * A
            + 0.55 * G
            - min(2, d / 400)
            - 0.6 * same,
            6,
        )
        E = (
            2 * M
            + 2 * D
            + 1.5 * B
            + H
            + 0.5 * R
            + 0.75 * (K == 2)
            + 0.5 * bool(pair)
            + 0.25 * (J >= 2)
            - 2 * C
            - 0.75 * S
            - 0.75 * over
        )
        row = 0
        if (
            not over
            or int(bool(change)) + int(any(x["D"] and delta(x, v) <= 480 for x in g)) + (K == 2)
            >= 2
        ):
            if C and (M or D):
                if D and B and (K == 2):
                    row = 2
            elif M and B and (not S or D or R or (K == 2)):
                row = 3
            elif M and (H and (K == 2 or (R and short and (not S))) or (D and K == 2 and A)):
                row = 4
        if not M and D and (not C) and (not S) and (K == 2) and A and (v["g"] >= 150 or J >= 2):
            row = 5
        if row:
            confirm.append((row, i))
        if M or D:
            if B or H or K == 2 or (D and A and (d <= 160)):
                pending.append(i)
            if E >= 3.5 and (B or H or K == 2) and (not C or D):
                review.append(i)
        if (
            A
            and (
                v["q"] >= 580
                or (v["g"] >= 900 and v["q"] >= 300)
                or (v["g"] >= 320 and v["q"] >= 180 and (v["J"] >= 2))
            )
            and any(abs(x["a"] - v["l"]) <= 200 and abs(x["b"] - v["r"]) <= 200 for x in g)
        ):
            rests.append(i)
        L = lm.get(i, {}).get("L", 0)
        score = round(Q + 0.55 * L, 6)
        candidates[i] = dict(
            B=B, H=H, R=R, K=K, A=A, G=G, C=same, d=d, Q=Q, E=E, row=row, L=L, score=score
        )

    def key(i):
        y = candidates[i]
        return (-y["Q"], -y["B"], -y["K"], -y["R"], y["d"], i)

    best = min(candidates, key=key, default=None)
    detached = bool(g) and (not evidence)
    no_side = all(x.get("no_side", False) for x in evidence) if evidence else False
    missing = not candidates or no_side
    reason = (
        "detached"
        if detached
        else "no_voiced_side"
        if no_side
        else "guarded"
        if not candidates and any(x["pool"] for x in g)
        else "no_position"
        if not candidates
        else None
    )
    row = (
        1
        if missing
        else min(confirm)[0]
        if confirm
        else 2
        if C and (M or D)
        else 6
        if M or D
        else 7
    )
    kind = (
        "detached"
        if detached
        else "missing_side"
        if missing
        else "turn"
        if confirm
        else "review"
        if review and (not hold)
        else "pause"
        if rests
        else "hold"
        if M or D
        else "weak"
    )
    if kind == "turn":
        choices = [
            i
            for i, y in candidates.items()
            if y["row"] == row
            or y["B"]
            or y["K"] == 2
            or (
                round(candidates[best]["Q"] - y["Q"], 6) <= 0.85
                and y["d"] <= 480
                and (y["A"] or y["H"])
            )
        ]
    else:
        choices = {"review": review, "pause": rests}.get(kind, [])
    return dict(
        kind=kind,
        reason=reason,
        row=row,
        M=M,
        D=D,
        S=S,
        C=C,
        J=J,
        over=over,
        short=short,
        pair=pair,
        choices=choices,
        points=candidates,
        top=best,
        pending=min(pending, key=key, default=None) if not confirm else None,
        h=g[0]["h"],
        ids=[x["id"] for x in g],
        rest=rests,
        review=review,
    )


def decide(G, Z, deny, lm, t, hold=False):
    grouped = []
    seen = {}
    for g in G:
        v = classify(g, Z, deny, lm, hold)
        tag = (
            v["kind"],
            v["top"],
            tuple((i for i, y in v["points"].items() if y["B"] or y["H"] or y["K"])),
        )
        p = seen.get(tag)
        if (
            p is not None
            and v["choices"]
            and (v["h"] - grouped[p][0]["h"] <= 180)
            and (not set(v["pair"]) & set(grouped[p][0]["pair"]))
            and (
                not any(
                    x.get("call") == y.get("call")
                    and x["D"]
                    and y["D"]
                    and x.get("nem")
                    and y.get("nem")
                    and (x["nem"][0][0] == y["nem"][1][0])
                    and (x["nem"][1][0] == y["nem"][0][0])
                    for x in g
                    for y in grouped[p][1]
                )
            )
            and (
                not any(
                    x.get("w") is not None and x["w"] == y.get("w")
                    for x in g
                    for y in grouped[p][1]
                )
            )
        ):
            old = grouped[p][1] + g
            grouped[p] = (classify(old, Z, deny, lm, hold), old)
        else:
            seen[tag] = len(grouped)
            grouped.append((v, g))
    events = [v for v, g in grouped]
    links = co.defaultdict(list)
    for j, (v, _g) in enumerate(grouped):
        for p in v["pair"]:
            if v["choices"]:
                links[p].append(j)
    prev = co.defaultdict(list)
    nxt = co.defaultdict(list)
    for p, ix in links.items():
        if len(ix) == 2:
            a, b = ix
            mid = {i for x in grouped[a][1] if p in x.get("pair", []) for i in x.get("mid", [])}
            if mid:
                prev[b].append((a, mid))
                nxt[a].append(b)
    dp = {(0, ()): ((0, 0, 0, 0, 0, ()), ())}
    for j, e in enumerate(events):
        if not e["choices"]:
            continue
        tab = {}
        for (last, pend), (cost, track) in dp.items():
            for i in [None] + e["choices"]:
                if i is not None and (i <= last or not t[last:i].strip() or (not t[i:].strip())):
                    continue
                live = [(a, b, v) for a, b, v in pend if b > j]
                if i is None:
                    key = (last, tuple(live))
                    val = (cost, track)
                else:
                    hits = {
                        (left_index, i)
                        for a, mid in prev[j]
                        for r, b, left_index in pend
                        if r == a and b == j and any(left_index <= q < i for q in mid)
                    }
                    live.extend((j, b, i) for b in set(nxt[j]))
                    A, B, C, D, Q, path = cost
                    key = (i, tuple(sorted(live)))
                    val = (
                        (
                            A - (e["kind"] == "turn"),
                            B - len(hits),
                            C - (e["kind"] == "review"),
                            D - (e["kind"] == "pause"),
                            Q - round(e["points"][i]["score"] * 1000000.0),
                            path + (i,),
                        ),
                        track + ((j, i),),
                    )
                if key not in tab or val < tab[key]:
                    tab[key] = val
        dp = tab
    cost, path = min(dp.values())
    picked = dict(path)
    for j, v in enumerate(events):
        v["selected"] = picked.get(j)
        v["unresolved_turn"] = v["kind"] == "turn" and j not in picked
        if v["kind"] == "review" and v["selected"] is not None:
            v["pending"] = None
        v["attention"] = (
            v["kind"] in ("hold", "missing_side")
            or (v["kind"] == "pause" and (v["M"] or v["D"]))
            or (v["kind"] == "review" and v["selected"] is None)
        )
        v["review_at"] = None
        if v["attention"]:
            v["review_at"] = (
                v["pending"]
                or v["top"]
                or min(
                    (i for i, u in Z.items() if u["l"] is not None),
                    key=lambda i: (distance_to_interval(v["h"], Z[i]), i),
                    default=None,
                )
            )
    ends = list(cost[-1]) + [len(t)] if t else []
    units = [
        dict(
            a=a,
            b=b,
            review_inside=[
                e["ids"]
                for e in events
                if e["attention"]
                and (
                    e["review_at"] is None
                    and len(ends) == 1
                    or (e["review_at"] is not None and a < e["review_at"] < b)
                )
            ],
        )
        for a, b in pairs([0] + ends)
    ]
    return dict(events=events, cost=cost, ends=ends, units=units)
