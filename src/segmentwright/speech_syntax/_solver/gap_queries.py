import collections
import math

from .activity import active


def gaps(c):
    work = []
    for x in c.raw:
        if x["src"] != "moss":
            continue
        a, b = (x["a"], x["b"])
        if b - a < 1200:
            continue
        ll, rr = x.get("original_sides", [x.get("left", []), x.get("right", [])])
        pairs = sorted(
            {
                (left_index, r)
                for left_index in ll
                for r in rr
                if left_index < r
                and left_index in c.Z
                and (r in c.Z)
                and (1 <= len(c.span(left_index, r)) <= 6)
            }
        )
        sound = active(c.vad, a + 160, b - 160)
        if not (pairs or sound >= 80 or x.get("unmapped_left") or x.get("unmapped_right")):
            continue
        work.append(
            dict(
                origin=x["id"],
                a=a,
                b=b,
                op="gap",
                pairs=pairs,
                sound=sound,
                priority=0 if pairs else 2,
            )
        )
    for e in c.o["events"]:
        i = e["selected"]
        if not i or e["kind"] != "pause" or c.L(i) > -0.85:
            continue
        v = c.Z[i]
        if v["l"] is not None:
            work.append(
                dict(origin=e["ids"][0], a=v["l"], b=v["r"], op="pause", point=i, priority=1)
            )
    grouped = []
    for x in sorted(work, key=lambda x: (x["priority"], x["a"], x["b"], x["origin"])):
        other = next(
            (g for g in grouped if abs(g["a"] - x["a"]) <= 155 and abs(g["b"] - x["b"]) <= 155),
            None,
        )
        if not other:
            other = dict(a=x["a"], b=x["b"], references=[], priority=x["priority"])
            grouped.append(other)
        other["references"].append(x)
    counts = collections.Counter()
    for g in grouped:
        a, b = (g["a"], g["b"])
        bucket = (a + b) // 360000
        if not 0 <= a < b <= c.ms or b - a > 59000:
            g["skip"] = "duration"
        elif counts[bucket] >= math.ceil(min(180000, c.ms - 180000 * bucket) / 6000):
            g["skip"] = "budget"
        else:
            counts[bucket] += 1
            g["cuts"] = [
                [max(0, left_index), min(c.ms, r)]
                for left_index, r in [
                    (a, b),
                    (a - 240, b + 240),
                    (a - 2900, a + 80),
                    (b - 80, b + 2900),
                ]
            ]
    return grouped
