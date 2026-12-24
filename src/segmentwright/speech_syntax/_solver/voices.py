from bisect import bisect_left

from . import phrases as p
from .interjections import add_middle, combine, middle, valid


def build_groups(events, duplicates, enable):
    groups = [dict(e, sources=[e]) for e in events]
    byid = {g["id"]: g for g in groups}
    for z in duplicates:
        byid[z["duplicate_of"]]["sources"].append(z)
    if not enable:
        return groups
    kept = []

    def common(left_index, r):
        if not (left_index["M"] and r["M"]) or left_index["hard"] or r["hard"]:
            return False
        if set(left_index["pair"]) & set(r["pair"]):
            return False
        if left_index["both"] and r["both"] and (not set(left_index["both"]) & set(r["both"])):
            return False
        if min(max(left_index["a"], left_index["b"]), max(r["a"], r["b"])) < max(
            min(left_index["a"], left_index["b"]), min(r["a"], r["b"])
        ):
            return False

        def windows(z):
            return {x.split(".")[0] for x in z["members"] if x.startswith("moss")}

        return bool(
            set(left_index["side"] + left_index["both"]) & set(r["side"] + r["both"])
        ) and windows(left_index).isdisjoint(windows(r))

    for e in groups:
        hit = next((w for w in reversed(kept) if common(w, e)), None)
        if hit:
            hit["sources"].extend(e["sources"])
            hit.setdefault("coincident", []).append(e["id"])
        else:
            kept.append(e)
    for e in kept:
        e["members"] = list(dict.fromkeys(v for src in e["sources"] for v in src["members"]))
    return kept


def rawpairs(c, rows):
    rec = {z["id"]: z for z in rows if z["src"] == "moss"}
    out = {}
    for s in c.raw:
        id = s["id"]
        if id not in rec or not s.get("M") or s.get("detached"):
            continue
        x, y = id.rsplit(".", 1)
        rid = x + "." + str(int(y) + 1)
        if rid not in rec:
            continue
        left_index, r = (rec[id], rec[rid])
        if not (
            left_index["window"] == r["window"]
            and left_index["speaker"] != r["speaker"]
            and left_index["speaker"]
            and r["speaker"]
        ):
            continue
        out[id] = (left_index, r)
    return out


def location(c, e, raw, related, ends, moved):
    if e["hard"] or not e["M"]:
        return []
    cand = []
    for name in e["members"]:
        if name not in raw:
            continue
        left_index, r = raw[name]
        lt = left_index["indices"]
        rt = r["indices"]
        if not lt or not rt or lt[-1] >= rt[0] or left_index["ambiguous"] or r["ambiguous"]:
            continue
        if min(left_index["strength"], r["strength"]) < 2 and (not e["D"]):
            continue
        if not (left_index["exact"] or r["exact"] or e["D"]):
            continue
        lo = lt[-1] + 1
        hi = rt[0]
        a, b, h = (e["a"], e["b"], e["h"])
        for i in sorted(
            ({lo, hi} | set(e["side"]) | set(e["both"]) | {x for x in e["K"] if e["K"][x]})
            & set(e["points"])
        ):
            if i not in ends or not lo <= i <= hi or (not valid(c, i)):
                continue
            x, y, u, v, _ = ends[i]
            if x in moved and moved.get(x) == moved.get(y):
                continue
            if max(abs(u - a), abs(v - b)) > 950:
                continue
            left = x == lt[-1]
            right = y == rt[0]
            if not (left or right):
                continue
            matching = bool(e["K"].get(i))
            if e["same"] and (not (e["D"] and matching)):
                continue
            crossing = {
                z["src"]
                for z in related
                if z["exact"]
                and z["indices"]
                and (z["indices"][0] < i <= z["indices"][-1])
                and (z["a"] < h + 320)
                and (z["b"] > h - 320)
            }
            exact = left and right
            if not exact and (not (e["D"] or matching or (left_index["exact"] and r["exact"]))):
                continue
            if not exact and e["contrary"] and (not (e["D"] or matching)):
                other = [
                    z
                    for z in related
                    if z["src"] == "cohere" and z["exact"] and (z["strength"] >= 2) and z["indices"]
                ]
                extension = any(
                    right
                    and z["indices"][0] <= lt[-1] < z["indices"][-1] < i
                    and (z["b"] <= h + 360)
                    or (
                        left
                        and i <= z["indices"][0] < rt[0] <= z["indices"][-1]
                        and (z["a"] >= h - 360)
                    )
                    for z in other
                )
                if not extension:
                    continue
            cost = int(not exact) + int(e["contrary"] and (not matching))
            if crossing and (not (exact or matching or e["D"])):
                continue
            edge = [h, h] if a > b else [a, b]
            if x in moved or y in moved:
                edge = [u, v] if u <= v else [(u + v) // 2] * 2
            cand.append(
                dict(
                    i=i,
                    kind="turn",
                    edge=edge,
                    pair=e["pair"],
                    origin="acoustic",
                    source=name,
                    score=[0, cost, 2 - int(exact) - int(matching), 0, abs(a - u) + abs(b - v)],
                    reliable=bool(exact or matching),
                    same_phrase=sorted(crossing),
                    foreign=0,
                )
            )
    return cand


def enrich(c, ev, assigned, ends, holes, moved, T, pos):
    e = dict(ev)
    low, high = e["anchors"]
    e["order"] = pos[bisect_left(pos, low) : bisect_left(pos, high)]
    e["time"] = T
    p.variants(c, e, assigned, ends, moved)
    del e["time"], e["order"]
    e["unowned"] = [[a, b] for a, b in holes if a <= e["h"] <= b]
    if e["unowned"] and (not (e["hard"] or e["both"] or e["words"] or e["rest"])):
        e["alternatives"] = []
        e["skip"] = [0] * 5
        e["claim"] = "audio_only"
    return e


def make_event(c, group, assigned, ends, holes, moved, T, pos, raw, arm):
    sources = group["sources"]
    e = enrich(c, sources[0], assigned, ends, holes, moved, T, pos)
    e["origins"] = [z["id"] for z in sources]
    if "b" in arm and (not e["hard"]) and any(t["M"] or t["D"] for t in sources):
        seen = set()
        choices = []
        history = []
        for t in sources:
            if t is not sources[0] and (not (t["M"] or t["D"])):
                continue
            ev = enrich(c, t, assigned, ends, holes, moved, T, pos) if t is not sources[0] else e
            if ev["hard"]:
                raise ValueError("Unmerged hard turn")
            alt = location(c, ev, raw, assigned, ends, moved) if ev["claim"] != "audio_only" else []
            before = ev["alternatives"]
            skip = ev["skip"][1]
            if alt:
                skip = max(4, skip)
            e["skip"][1] = max(e["skip"][1], skip)
            history.append(dict(id=ev["id"], original=len(before), local=len(alt), skip=skip))
            for v in before + alt:
                if v["kind"] in ("turn", "review"):
                    q = v["i"]
                    h = ev["h"]
                    cross = sorted(
                        {
                            z["src"]
                            for z in assigned
                            if z["exact"]
                            and z["indices"]
                            and (z["indices"][0] < q <= z["indices"][-1])
                            and (z["a"] < h + 320)
                            and (z["b"] > h - 320)
                        }
                    )
                    v = dict(v, whole=cross, raw_score=list(v["score"]), score=list(v["score"]))
                    v["score"][1] += len(cross)
                key = (
                    v["i"],
                    v["kind"],
                    tuple(v["edge"]),
                    tuple(v["pair"]),
                    tuple(v["score"]),
                    v["reliable"],
                )
                if key in seen:
                    continue
                seen.add(key)
                choices.append(
                    dict(
                        v,
                        source_event=t["id"],
                        overlap_source=[t["a"], t["b"]] if t["over"] else [],
                    )
                )
        e["alternatives"] = choices
        e["readings"] = history
        e["members"] = group["members"]
    if "middle" in group:
        e["middle"] = group["middle"]
        add_middle(e, ends, moved)
    return e


__all__ = ["combine", "middle"]
