"""Separate the case for moving a screen boundary from speaker identity."""

import unicodedata
from collections import defaultdict

from .attribution import ENDING, FRAGILE, REPLY, norm, plain


def punct(c):
    return c.isspace() or unicodedata.category(c).startswith("P")


def expand(x, z, form):
    by = defaultdict(list)
    audit = []
    t = x["text"]
    for v in z:
        by[v["n"]].append(v)
    for n, group in by.items():
        i, j, q, _, _, mark = x["y"][n]
        base = [i, j, q, mark]
        if base not in form or mark:
            continue
        proposals = []
        for a in group:
            u = a["u"]
            v = u
            while v < j and punct(t[v]):
                v += 1
            # Explicitly attribute punctuation to its left. Never create a punctuation-only screen.
            if v != u and (a["mt"] or any(m["turn"] for m in a["raw"])):
                audit.append([n, u, "punct", v, "outer" if v == j else "inside"])
            if v >= j or not a["token"] or a["overlap"]:
                continue
            if not a["mt"] and not a["diff"] and a["gap"] < 700 and not a["raw"]:
                continue
            lhs, r = norm(t[i:v]), norm(t[v:j])
            if (
                not lhs
                or not r
                or t[v] in FRAGILE
                or ENDING.match(t[v:j])
                or a["pos"] in {"ADP", "AUX", "SCONJ", "PART"}
            ):
                continue
            if lhs[-1] == r[0] and min(len(lhs), len(r)) <= 2:
                continue
            left, right = plain(i, v, q), plain(v, j, q)
            gap = a["gap"]
            short = lhs in REPLY or r in REPLY or a["pos"] == "INTJ"
            voiced = a["left_ms"] >= 60 and a["duration"] >= 120
            edge = [m for m in a["edges"] if not m["bad"]]
            against = bool(
                a["across"] or a["mixed"] or any(m["turn"][int(m["j"] == u)] is False for m in edge)
            )
            spk = "uncertain" if a["review"] else "two" if a["vote"] == 2 else "one"
            source = (
                "contrary"
                if against
                else "supports"
                if a["mt"]
                else "weak"
                if a["edges"] or a["raw"]
                else "missing"
            )
            strong = spk == "two" and a["prod"] >= 0.8
            kind = "hold"
            if voiced and not against:
                if (
                    gap >= 2400
                    and a["mt"]
                    and min(len(lhs), len(r)) >= 2
                    and a["left_ms"] >= 240
                    and a["duration"] >= 360
                ):
                    kind = "distinct_utterances"
                elif gap >= 900 and strong and short and (len(lhs) + len(r) > 16 or a["diff"]):
                    kind = "response_pause"
                elif a["dual"] and gap >= 600 and (a["diff"] or strong) and short:
                    kind = "double_edge"
            split = left and right and [left, right]
            wrap = [[i, j, v, 0]] if max(v - i, j - v) <= 16 else None
            variants = [name for name, vv in [("split", split), ("wrap", wrap)] if vv]
            plan = split if gap >= 900 and split else wrap
            if not plan or (plan == wrap and q):
                kind = "hold"
            row = [n, u, kind, v, source, spk, gap, variants]
            audit.append(row)
            if kind != "hold":
                proposals.append((gap + 400 * a["dual"] + 200 * a["diff"], row, plan))
        if not proposals:
            continue
        proposals.sort(key=lambda v: -v[0])
        if len(proposals) > 1 and proposals[0][0] - proposals[1][0] < 240:
            continue
        _, rec, plan = proposals[0]
        a = form.index(base)
        form[a : a + 1] = plan
        rec.append("select")
    return form, audit
