import difflib
import math

from .features import side as frame_score
from .normalize import norm
from .source import pairs


def active(v, a, b):
    return sum((max(0, min(b, y) - max(a, x)) for x, y in v))


def timeline(D, vad, times, wins, z, p, calls=None):
    raw = []
    bad = []

    def channel(a, b, p):
        y = p[max(0, round(a / 10)) : max(0, round(b / 10))]
        if not len(y):
            return (None, 0, 0, 0)
        h = y.mean(0)
        u, v = map(float, sorted(h, reverse=True)[:2])
        return (
            int(h.argmax()) if len(y) >= 10 and u >= 0.28 and (u - v >= 0.12) else None,
            len(y),
            u,
            v,
        )

    def add(a, b, src, j, **kw):
        h = a if src == "align" and b < a else round((a + b) / 2)
        scan = src == "scan"
        n = 170 if scan else 320
        origin = 0
        window = p
        if calls is not None:
            origin = next(
                (
                    s
                    for s, q in sorted(calls.items())
                    if s <= max(0, min(a, b) - n) and s + len(q) * 10 + 10 >= min(D, max(a, b) + n)
                ),
                None,
            )
            window = calls.get(origin)
        if window is None:
            x = y = (None, 0, 0, 0)
        else:
            x, y = (
                channel(a - n - origin, a - origin, window),
                channel(b - origin, b + n - origin, window),
            )
        kw["call"] = origin
        left_index, r = (frame_score(z, [a - 180, a], 0), frame_score(z, [b, b + 180], 0))
        v = [active(vad, a - 180, a), active(vad, b, b + 180)]
        J = sum(
            (
                u is not None
                and w is not None
                and ((abs(12 * math.log2(u / w)) if not i else abs(u - w)) >= m)
                for i, (u, w, m) in enumerate(zip(left_index, r, [4, 6, 0.4], strict=False))
            )
        )
        if scan and (min(v) < 60 or None in (left_index[1], r[1])):
            J = 0
        d = None if None in (x[0], y[0]) else x[0] != y[0]
        ok = (
            src == "moss"
            or d
            or J >= 2
            or (src == "align" and b - a >= 140)
            or (src == "vad" and b - a >= 160)
        )
        raw.append(
            dict(
                id=src + str(j),
                a=a,
                b=b,
                h=h,
                src=src,
                j=j,
                L=left_index,
                R=r,
                nem=[x, y],
                D=d,
                J=J,
                voiced=v,
                over=max(x[3], y[3]) >= 0.28,
                candidate=bool(ok),
                **kw,
            )
        )

    for j, ((_, a), (b, _)) in enumerate(pairs(times)):
        add(a, b, "align", j)
    for j, ((_, a), (b, _)) in enumerate(pairs(vad)):
        add(a, b, "vad", j)
    for h in range(180, D - 179, 40):
        add(h, h, "scan", h)
    for w in wins:
        W = w["j"]
        S = w["segments"]
        for j, s in enumerate(S):
            if not 0 <= s["start_ms"] < s["end_ms"] <= D:
                bad.append([W, j])
        for j, (s, t) in enumerate(pairs(S)):
            if [W, j] in bad or [W, j + 1] in bad:
                continue
            u, v = (s["channel"], t["channel"])
            a, b = (round(s["end_ms"]), round(t["start_ms"]))
            pair = []
            for left_index in (j - 1, j):
                if (
                    left_index >= 0
                    and left_index + 2 < len(S)
                    and all([W, k] not in bad for k in range(left_index, left_index + 3))
                    and (u != v)
                    and (S[left_index]["channel"] == S[left_index + 2]["channel"])
                ):
                    pair.append(f"{W}.{left_index + 1}")
            add(
                a,
                b,
                "moss",
                f"{W}.{j}",
                w=W,
                index=j,
                M=u != v,
                channels=[u, v],
                short=min(x["end_ms"] - x["start_ms"] for x in (s, t)) <= 950,
                pair=pair,
            )
    scans = []
    for x in raw:
        if x["candidate"]:
            x["rep"] = x["id"]
            if x["src"] == "scan":
                if (
                    not scans
                    or x["h"] - scans[-1][0]["h"] > 120
                    or any(
                        r["call"] == x["call"]
                        and r["D"]
                        and x["D"]
                        and (r["nem"][0][0] == x["nem"][1][0])
                        for r in scans[-1]
                    )
                ):
                    scans.append([])
                scans[-1].append(x)
    for g in scans:
        rep = min(g, key=lambda x: (not x["D"], -x["J"], x["h"]))
        for x in g:
            x["rep"] = rep["id"]
    return (raw, bad)


def geo26(t, g, raw, tok):
    M = g["M"]
    U = set(g["unknown"])
    E = [i for i, _ in g["units"] if str(i) not in g["aliases"] and i < len(t)]
    Z = {}
    A = {int(g["aliases"].get(str(v[1]), v[1])): x for x, v in zip(raw, tok[:-1], strict=False)}
    for i in E:
        a = i - 1
        b = i
        while a >= 0 and (a in U or not norm(t[a])):
            a -= 1
        while b < len(t) and (b in U or not norm(t[b])):
            b += 1
        ok = a >= 0 and b < len(t) and (not any(norm(t[j]) for j in U if a < j < b))
        left_index, r = (M[a][1], M[b][0]) if ok else (None, None)
        e = A.get(i, {}) if ok else {}
        Z[i] = dict(
            l=left_index,
            r=r,
            g=max(0, r - left_index) if ok else 0,
            q=0,
            A=int(bool(e)),
            J=e.get("J", 0),
            raw=e.get("id"),
        )
    return Z


def distance_to_interval(h, u):
    if u["l"] is None:
        return math.inf
    return max(0, u["l"] - h, h - u["r"])


def delta(x, u):
    if u["l"] is None:
        return 1000
    return (
        (abs(x["a"] - u["l"]) + abs(x["b"] - u["r"])) / 2
        if x["b"] - x["a"] >= 1200
        else max(0, u["l"] - x["h"], x["h"] - u["r"])
    )


def matches(q, s, pos, M, a, b, solo=False):
    m = len(q)
    ok = [i for i, k in enumerate(pos) if a - 950 <= sum(M[k]) / 2 <= b + 950]
    if not m or not ok:
        return []
    left_index = ok[0]
    s = s[left_index : ok[-1] + 1]
    pos = pos[left_index : ok[-1] + 1]
    out = {}

    def record(h, dist, n):
        if not h:
            return
        L = pos[h[0][1]]
        R = pos[h[-1][1]]
        c = len(h)
        if m == 1 and max(M[L][0], a) >= min(M[L][1], b) and (not solo):
            return
        left = h[0][0] == 0
        right = h[-1][0] == m - 1
        time = abs(M[L][0] - a) + abs(M[R][1] - b)
        sc = 3 * c / m - 2 * dist / max(m, n) - min(2, time / 1000) + 0.25 * (left + right)
        p = tuple(((i, pos[j]) for i, j in h))
        if p not in out or sc > out[p]["score"]:
            out[p] = dict(
                l=L,
                r=R,
                match=p,
                score=sc,
                ms=time,
                left=left,
                right=right,
                full=c == m and dist == 0,
                m=m,
                dist=dist,
                n=n,
            )

    if solo:
        h = []
        for u, v, n in difflib.SequenceMatcher(None, q, s, autojunk=False).get_matching_blocks():
            if (
                n
                and (n >= 2 or n == m == 1)
                and (s.count(q[u : u + n]) == q.count(q[u : u + n]) == 1)
            ):
                h.extend((u + j, v + j) for j in range(n))
        if len(h) >= 0.45 * m:
            record(h, 0, m)
    elif m <= 2:
        for i in range(len(s) - m + 1):
            if s.startswith(q, i):
                record([(j, i + j) for j in range(m)], 0, m)
    else:
        for i in range(len(s) - (m + 1) // 2 + 1):
            y = s[i : i + math.ceil(m * 1.5) + 1]
            N = len(y)
            row = [(j, 0, 0, (), (), ()) for j in range(N + 1)]
            for u, ch in enumerate(q):
                nex = [(u + 1, 0, 0, (), (), ())]
                for j, w in enumerate(y):
                    d, e, f, h, o, ix = row[j]
                    same = w == ch
                    diag = (
                        d + int(not same),
                        e - same,
                        f - int(same and u in (0, m - 1)),
                        h + (pos[i + j],) if same else h,
                        o + (0,),
                        ix + ((u, i + j),) if same else ix,
                    )

                    def step(x, k):
                        return (x[0] + 1, *x[1:4], x[4] + (k,), x[5])

                    nex.append(min(diag, step(row[j + 1], 1), step(nex[-1], 2)))
                row = nex
            for j in range((m + 1) // 2, N + 1):
                d, e, _, _, _, h = row[j]
                if -e >= max(2, math.ceil(0.45 * m)) and d <= math.ceil(0.55 * m):
                    record(h, d, j)
    return list(out.values())


def joint(F, solo=False):
    if solo:
        return ([0] * len(F), [[(0, 0)] for _ in F[:-1]])
    pre = [{-1: (0, 0, 0, (), ())}]

    def extend(v, h, c):
        s, n, t, path, idx = v
        return (
            (
                s - round(h["score"] * 1000000000000.0),
                n,
                t + h["ms"],
                path + ((h["l"], h["r"]),),
                idx + (c,),
            )
            if h
            else (s, n + 1, t, path, idx + (c,))
        )

    def step(d, choices_by_slot):
        r = {}
        for c in choices_by_slot:
            h = choices_by_slot[c]
            for left_index, v in d.items():
                if h and h["l"] <= left_index:
                    continue
                a = extend(v, h, c)
                b = h["r"] if h else left_index
                if b not in r or r[b] > a:
                    r[b] = a
        return r

    for row in F:
        pre.append(step(pre[-1], dict(enumerate(row))))
    best = min(pre[-1].values())
    from functools import lru_cache

    @lru_cache(None)
    def tail(i, left_index):
        if i == len(F):
            return 0
        return min(
            tail(i + 1, h["r"]) - round(h["score"] * 1000000000000.0)
            if h
            else tail(i + 1, left_index)
            for h in F[i]
            if not h or h["l"] > left_index
        )

    pairs_ok = []
    for j, (A, B) in enumerate(pairs(F)):
        opts = []
        for a, u in enumerate(A):
            d = step(pre[j], {a: u})
            for b, v in enumerate(B):
                z = step(d, {b: v})
                if not z:
                    continue
                val = min((w[0] + tail(j + 2, left_index) for left_index, w in z.items()))
                if val - best[0] <= 350000000000:
                    opts.append((a, b))
        pairs_ok.append(opts)
    return (best[-1], pairs_ok)


def attach(t, g, wins, raw, bad, Z, solo=False):
    M = g["M"]
    pos = [i for i, ch in enumerate(t) if i not in g["unknown"] for _ in norm(ch)]
    s = "".join(norm(t[i]) for i in sorted(set(pos)))
    after = dict(pairs(sorted(set(pos))))
    by = {x["id"]: x for x in raw}
    record = []
    guards = []
    paired = []
    for w in wins:
        W = w["j"]
        S = w["segments"]
        F = []
        for j, y in enumerate(S):
            opts = (
                []
                if [W, j] in bad
                else matches(norm(y["text"]), s, pos, M, y["start_ms"], y["end_ms"], solo)
            )
            F.append(opts + [None])
        choice, valid = joint(F, solo)
        record.append(dict(w=W, choices=F, best=choice, alternatives=valid))
        for j, V in enumerate(valid):
            x = by.get(f"moss{W}.{j}")
            if not x:
                continue
            x.update(both=[], left=[], right=[], weak=[], mid=[], missing=[], guards=[])
            x["unmapped_left"] = all((F[j][a] is None for a, b in V))
            x["unmapped_right"] = all((F[j + 1][b] is None for a, b in V))

            def no_voice(seg):
                return not any(
                    max(M[p][0], seg["start_ms"]) < min(M[p][1], seg["end_ms"]) for p in pos
                )

            x["no_side"] = (
                x["unmapped_left"]
                and no_voice(S[j])
                or (x["unmapped_right"] and no_voice(S[j + 1]))
            )
            for a, b in V:
                left_index, r = (F[j][a], F[j + 1][b])
                L = after.get(left_index["r"]) if left_index and left_index["right"] else None
                R = r["l"] if r and r["left"] else None
                for key, i in [("left", L), ("right", R)]:
                    if i not in Z:
                        continue
                    err = abs(
                        M[left_index["r"]][1] - x["a"] if key == "left" else M[r["l"]][0] - x["b"]
                    )
                    dest = key if err <= 850 else "weak"
                    if i not in x[dest]:
                        x[dest].append(i)
                if (
                    L == R
                    and L in Z
                    and (abs(M[left_index["r"]][1] - x["a"]) <= 850)
                    and (abs(M[r["l"]][0] - x["b"]) <= 850)
                ):
                    if L not in x["both"]:
                        x["both"].append(L)
                if left_index and r and (left_index["r"] < r["l"]):
                    paired.append((W, x, left_index, r))
                if r:
                    x["mid"] += list({v for u, v in r["match"]})
                if (a, b) == tuple(choice[j : j + 2]):
                    if not left_index and r and r["full"] and (r["m"] >= 3) and x["unmapped_left"]:
                        guards.append((x, "left", after.get(r["l"]), r, norm(S[j]["text"]), S[j]))
                    if (
                        not r
                        and left_index
                        and left_index["full"]
                        and (left_index["m"] >= 3)
                        and x["unmapped_right"]
                    ):
                        guards.append(
                            (
                                x,
                                "right",
                                left_index["r"],
                                left_index,
                                norm(S[j + 1]["text"]),
                                S[j + 1],
                            )
                        )
            x["conflict"] = len(set(x["left"] + x["right"])) > 1
            x["mid"] = sorted(set(x["mid"]))
            if x["b"] - x["a"] >= 1200:
                x["original_sides"] = [x["left"], x["right"]]
                x["weak"] = sorted(set(x["weak"] + x["left"] + x["right"]) - set(x["both"]))
                x["left"] = x["right"] = x["both"]
                x["detached"] = not x["both"]
    denied = set()
    for x, side, i, long, short, seg in guards:
        if i not in Z:
            continue
        release = []
        for w, y, left_index, r in paired:
            if w == x["w"]:
                continue
            S = next(a["segments"] for a in wins if a["j"] == w)
            other, item = (r, S[y["index"]]) if side == "left" else (left_index, S[y["index"] + 1])
            if (long["l"], long["r"]) != (other["l"], other["r"]):
                continue
            if norm(item["text"]) != short or not short:
                continue
            if max(seg["start_ms"], item["start_ms"]) >= min(seg["end_ms"], item["end_ms"]):
                continue
            release.append(y["id"])
        x["guards"].append(
            dict(
                position=i, side=side, long=[long["l"], long["r"] + 1], release=sorted(set(release))
            )
        )
        if not release:
            x["missing"].append(i)
            denied.add(i)
            if side == "left" and long["l"] == pos[0] or (side == "right" and long["r"] == pos[-1]):
                x["no_side"] = True
    for w, row in zip(wins, record, strict=True):
        row["same_runs"] = []
        if solo:
            continue
        a = b = channel = None
        for j, c in enumerate(row["best"]):
            seg = w["segments"][j]
            h = row["choices"][j][c]
            if not h or not h["full"]:
                a = b = channel = None
                continue
            if a is None or channel != seg["channel"] or after.get(b) != h["l"]:
                a = h["l"]
                row["same_runs"].append([a, None])
            b = h["r"]
            channel = seg["channel"]
            row["same_runs"][-1][1] = b + 1
    return (record, denied)
