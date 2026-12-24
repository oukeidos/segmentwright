import math
from collections import defaultdict
from itertools import product, zip_longest
from statistics import median

from .seams import legal_text, separator


def permitted(c, p):
    return (
        legal_text(c.t, p)
        and p in c.Z
        and (p not in c.denied)
        and (c.Z[p]["l"] is not None)
        and (str(p) not in c.g["aliases"])
        and (c.Z[p]["r"] is not None)
    )


def point_span(c, left_index, r):
    return (c.Z[left_index]["r"], c.Z[r]["l"])


def voice_time(c, e):
    xs = [c.byid[i] for i in e["ids"] if c.byid[i].get("M") and (not c.byid[i].get("detached"))]
    if not xs:
        return
    return tuple(round(median(x[k] for x in xs)) for k in "ab")


def point_features(c, p):
    z = c.Z[p]
    return z["J"] >= 2 or any(
        x["D"] and abs(x["h"] - (z["l"] + z["r"]) / 2) <= 180 for x in c.changes
    )


def prepare(c):
    c.changes = [x for x in c.raw if x["D"]]
    c.point = defaultdict(list)
    for x in c.moss:
        for p in set(x["left"] + x["right"]):
            if not x.get("detached"):
                c.point[p].append(x)
    c.legal = {p for p in c.Z if permitted(c, p)}


def movement(c, p, e):
    ab = voice_time(c, e)
    if not ab or ab[1] < ab[0]:
        return []
    a, b = ab
    old = c.Z[p]
    near = [i for i in c.legal if abs(i - p) <= 6 and i != p]
    choices = []
    for t in sorted(near):
        left_index, r = sorted([t, p])
        if not 1 <= len(c.span(left_index, r)) <= 2 or any(
            left_index <= u <= r and u != p for u in c.selected
        ):
            continue
        z = c.Z[t]
        if not z["A"]:
            continue
        lo, hi = point_span(c, left_index, r)
        if not 0 < hi - lo <= 450 or max(abs(z["l"] - a), abs(z["r"] - b)) > 450:
            continue
        other = any(i != p and abs(i - p) <= 2 for i in c.selected)
        if not (
            not old["A"] or (z["l"], z["r"]) != (old["l"], old["r"]) or other or (t in c.point)
        ):
            continue
        choices.append(t)
    return choices


def generate(c):
    prepare(c)
    rows = {}

    def add(op, left_index, r, level, source, ab, windows=(), bilat=False, options=()):
        key = (op, left_index, r)
        a, b = ab
        if key not in rows:
            rows[key] = dict(
                op=op,
                l=left_index,
                r=r,
                a=a,
                b=b,
                level=level,
                via=[],
                wins=[],
                bilat=False,
                options=[],
            )
        q = rows[key]
        q["level"] = min(level, q["level"])
        if source not in q["via"]:
            q["via"].append(source)
        q["wins"] = sorted(set(q["wins"]) | set(windows))
        q["bilat"] |= bool(bilat)
        q["options"] = sorted(set(q["options"]) | set(options))
        return q

    def mid(left_index, r, level, src, windows=(), bilat=False):
        if (
            left_index >= r
            or left_index not in c.legal
            or r not in c.legal
            or (not 1 <= len(c.span(left_index, r)) <= 6)
        ):
            return
        if left_index in c.selected and r in c.selected:
            return
        if any(left_index < i < r for i in c.selected):
            return
        return add(
            "middle", left_index, r, level, src, point_span(c, left_index, r), windows, bilat
        )

    def point(p, reason, level):
        if p not in c.legal or c.selected.get(p, {}).get("kind") == "turn":
            return
        direct = [x for x in c.point[p] if x["M"]]
        z = c.Z[p]
        add(
            "point",
            p,
            p,
            level,
            reason,
            (z["l"], z["r"]),
            [x["w"] for x in direct],
            any(p in x["both"] for x in direct),
        )

    for x in c.moss:
        left, right = x.get("original_sides", (x["left"], x["right"]))
        for left_index, r in product(left, right):
            mid(left_index, r, 0, x["id"], [x["w"]], True)
        if x["M"] and (not x.get("detached")):
            for p in set(left + right):
                point(p, x["id"], 1)
    for i, e in enumerate(c.stage["events"]):
        if e["kind"] == "turn" and e["selected"]:
            p = e["selected"]
            if p not in c.legal:
                continue
            opts = movement(c, p, e)
            if opts:
                ms = [x for x in c.point[p] if x["M"]]
                add(
                    "move",
                    p,
                    p,
                    1,
                    "turn" + str(i),
                    voice_time(c, e),
                    [x["w"] for x in ms],
                    any(p in x["both"] for x in ms),
                    opts,
                )
        elif e.get("pending") or e.get("unresolved_turn") or e["kind"] == "review":
            p = e.get("pending") or e.get("selected") or e.get("top")
            point(p, "pending" + str(i), 1)
    for x in c.stage["decisions"]:
        if x["op"] == "middle" and x["state"] == "insufficient":
            left_index, r = x["at"]
            mid(left_index, r, 0, "prior_gap")
    z = {i: c.Z[i] for i in sorted(c.legal)}
    punct = {p for p in z if separator(c.t[p - 1])}
    acoust = {p for p in z if point_features(c, p)}
    sides = {p for p in z if len({x["w"] for x in c.point[p]}) >= 2}
    tokens = {p for p in z if z[p]["A"]}
    anchors = sorted(punct | acoust | sides | tokens)
    for i, left_index in enumerate(anchors):
        for r in anchors[i + 1 :]:
            if len(c.span(left_index, r)) > 6:
                break
            if (
                (left_index not in tokens | sides | acoust or r not in tokens | sides | acoust)
                and (not {left_index, r} & (acoust | sides))
                and (not (c.point[left_index] or c.point[r]))
            ):
                continue
            if left_index in c.selected and r in c.selected:
                continue
            w = {x["w"] for x in c.point[left_index]} & {x["w"] for x in c.point[r]}
            mid(
                left_index,
                r,
                3,
                "short",
                w,
                left_index in sides and r in sides or (left_index in punct and r in punct),
            )
    for p in sorted(c.selected):
        point(p, "utterance_edge", 2)
    return sorted(rows.values(), key=lambda q: (q["level"], q["l"], q["r"], q["op"]))


def prioritize(c, rows):
    queues = defaultdict(lambda: [[] for _ in range(4)])
    for x in rows:
        a, b = (x["a"], x["b"])
        if not 0 <= a <= b <= c.ms or (x["op"] == "middle" and (not 80 <= b - a <= 2600)):
            x["skip"] = "duration"
            continue
        cuts = [(a, b), (a - 240, b + 240), (a - 2900, a + 80), (b - 80, b + 2900)]
        if x["op"] == "move":
            left_index, r = (min(x["l"], *x["options"]), max(x["l"], *x["options"]))
            s, t = point_span(c, left_index, r)
            cuts[0:2] = [(s, t), (s - 240, t + 240)]
        x["cuts"] = [
            [max(0, left_index), min(c.ms, r)]
            if r - left_index >= 80 and (j >= 2 or x["op"] != "point")
            else None
            for j, (left_index, r) in enumerate(cuts)
        ]
        x["cuts"] = [cut if cut and cut[1] - cut[0] >= 80 else None for cut in x["cuts"]]
        queues[(a + b) // 360000][x["level"]].append(x)
    for bucket, parts in sorted(queues.items()):
        count = 0
        for part in parts:
            part.sort(
                key=lambda z: (
                    len(z["wins"]) < 2,
                    not z["bilat"],
                    z["b"] - z["a"],
                    z["a"],
                    z["l"],
                    z["r"],
                    z["op"],
                )
            )
        for step in zip_longest(*parts):
            for x in step:
                if x is None:
                    continue
                if count >= math.ceil(min(180000, c.ms - 180000 * bucket) / 6000):
                    x["skip"] = "budget"
                    x.pop("cuts")
                    continue
                x["rank"] = [bucket, count]
                count += 1
