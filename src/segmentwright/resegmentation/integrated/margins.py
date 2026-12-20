"""Refine after protected DP. Move across non-speech margins only, no retokenization."""

from copy import deepcopy

from .joint_time import _missing


def adjust(d, c, v, groups, signals):
    out = deepcopy(v)
    ev = []
    seq = []
    for k in sorted(v, key=lambda k: groups[k][1]):
        x = d[k]
        o = x["off"]
        old = {tuple(r[:2]) for r in x["y"]}
        for n, r in enumerate(out[k]):
            i, j, p, s, e = r[:5]
            own = [
                (a + o, b + o, lhs, h)
                for lhs, h, a, b, t in x["tokens"]
                if i <= lhs < h <= j and b > a
            ]

            def valid(t, o=o, x=x):
                return 60 <= t[1] - t[0] <= 1200 and any(
                    min(b + o, t[1]) - max(a + o, t[0]) >= 50 for a, b in x["vad"]
                )

            seq.append(
                dict(
                    k=k,
                    n=n,
                    o=o,
                    row=r,
                    old=(i, j) in old,
                    own=own,
                    a=own[0][0] if own and own[0][2] == i and valid(own[0]) else None,
                    b=own[-1][1] if own and own[-1][3] == j and valid(own[-1]) else None,
                    s=s + o,
                    e=e + o,
                    lo=o,
                    hi=o + x["limit"],
                )
            )

    def time(r):
        return r["o"] + r["row"][3], r["o"] + r["row"][4]

    def feasible(idx, edits):
        for h, (a, b) in edits.items():
            v = seq[h]
            s, e = time(v)
            i, j = v["row"][:2]
            if (
                a < v["lo"]
                or b > v["hi"]
                or b - a < max(min(1000, v["e"] - v["s"]), ((j - i) * 1000 + 13) // 14)
            ):
                return False
            if b - a > max(8000, e - s):
                return False
            if h > 0 and edits.get(h - 1, time(seq[h - 1]))[1] > a:
                return False
            if h + 1 < len(seq) and edits.get(h + 1, time(seq[h + 1]))[0] < b:
                return False
            if any(_missing(a, b, lhs, r) > _missing(s, e, lhs, r) for lhs, r, *_ in v["own"]):
                return False
            if (
                v["old"]
                and h != idx
                and v["e"] - v["s"] - (b - a) > min(160, (v["e"] - v["s"]) // 10)
            ):
                return False
        return True

    def commit(h, edits, kind):
        if not feasible(h, edits):
            return False
        changes = []
        for n, (a, b) in edits.items():
            r = seq[n]
            o = r["o"]
            if (a, b) != time(r):
                changes.append([r["k"], r["row"][0], *time(r), a, b])
                r["row"][3:] = [a - o, b - o]
        if changes:
            ev.append([kind, changes])
        return True

    # A new cut has no historical timing prior. Rescue the displaced interjection
    # at an exact token junction, allowing a third cue to slide inside its own silence.
    for h in range(len(seq) - 1):
        lhs, r = seq[h : h + 2]
        if (
            lhs["old"]
            or r["old"]
            or not lhs["b"]
            or not r["a"]
            or lhs["k"] != r["k"]
            or not 0 <= r["a"] - lhs["b"] <= 200
        ):
            continue
        s, e = time(lhs)
        a, b = time(r)
        if not (80 <= max(a - r["a"], lhs["b"] - e) <= 600):
            continue
        cut = min(r["a"], max(lhs["b"], e))
        start = min(s, cut - 1000)
        end = max(b, cut + min(1000, b - a))
        edits = {h: (start, cut), h + 1: (cut, end)}
        if h and start < time(seq[h - 1])[1]:
            prev = seq[h - 1]
            p, q = time(prev)
            if prev["k"] != lhs["k"] or q - start > 240 or not prev["b"] or prev["b"] > start:
                continue
            edits[h - 1] = (p - max(0, q - start - min(160, (q - p) // 10)), start)
        commit(h, edits, "layout")
    return out, ev


def onset_test(d, path, ww):
    """Two overlapping decodes are consistency checks, not independent votes.
    Only adjust display edges. Do not replace the user's transcript or CTC."""
    from .attribution import REPLY, norm

    ev = []
    for k, x in d.items():
        text = x["text"]
        local = ww(k)
        off = x["off"]
        a = path[k]
        for n, row in enumerate(a):
            if not n:
                continue
            i, j, _, s, e = row
            prev = a[n - 1]
            lhs, h = prev[3:5]
            word = norm(text[i:j])
            last = norm(text[prev[0] : i])
            echo = last == word and len(word) >= 2
            if not echo and not any(word.startswith(u) for u in REPLY if len(u) >= 2):
                continue
            obs = []
            for win in local:
                for ix, seg in enumerate(win["segments"]):
                    tok = norm(seg["text"])
                    if (
                        len(tok) < 2
                        or not word.startswith(tok)
                        or (
                            not echo
                            and tok not in REPLY
                            and not any(tok.startswith(u) for u in REPLY if len(u) >= 2)
                        )
                    ):
                        continue
                    b = round(seg["start_ms"] - off)
                    z = round(seg["end_ms"] - off)
                    if not 400 <= s - b <= 2800 or z - b < 180:
                        continue
                    if not any(
                        abs(b - u) < 160 and min(v, z) - max(b, u) >= 150 for u, v in x["vad"]
                    ):
                        continue
                    if echo:
                        if ix < 1:
                            continue
                        before = win["segments"][ix - 1]
                        if (
                            norm(before["text"]) != last
                            or before["channel"] == seg["channel"]
                            or not lhs - 350
                            <= before["start_ms"] - off
                            < before["end_ms"] - off
                            <= b
                        ):
                            continue
                    obs.append((b, z, win["id"]))
            if (
                len({m[2] for m in obs}) < 2
                or max(m[0] for m in obs) - min(m[0] for m in obs) > 100
            ):
                continue
            b = min(m[0] for m in obs)
            if echo:
                if lhs + 1000 - b > 180 or min(z for _, z, _ in obs) < lhs + 1300:
                    continue
                b = max(lhs + 1000, b)
            new = min(h, b)
            end = max(z for _, z, _ in obs) + 180 if echo else e
            if echo:
                end = min(e, max(b + 1000, end))
            if new - lhs < max(1000, ((prev[1] - prev[0]) * 1000 + 13) // 14) or end - b > max(
                e - s, 6000
            ):
                continue
            if not echo and h > b:
                # Protect the prior display and all of its non-isolated speech.
                if any(r[0] == prev[0] and r[1] == i and r[4] > b for r in x["y"]):
                    continue
                if any(
                    v > b and (v - u > 500 or not all(ch in "ー〜～…" for ch in t))
                    for lo, hi, u, v, t in x["tokens"]
                    if lo < i and hi > prev[0]
                ):
                    continue
            if echo and (not any(z[0] == i and z[1] > j for z in x["y"]) or end - b > 2200):
                continue
            ev.append(["display_only", k, i, [lhs, h], [s, e], [lhs, new], [b, end], obs])
            prev[4] = new
            row[3:5] = [b, end]
    return ev
