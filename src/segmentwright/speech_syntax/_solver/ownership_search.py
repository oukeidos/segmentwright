from bisect import bisect_left

from .correspondence import plus
from .events import letters
from .phrases import edits


def select(c, events, T, claims, rows):
    byid = {r["id"]: r for r in rows}
    pos = letters(c)
    S = {(0, 0, ()): ((0, 0, 0, 0, 0), ())}
    examined = 0
    for j, e in enumerate(events):
        e["nstate"] = len(S)
        if not e["alternatives"] and (not any(e["skip"])):
            continue
        nxt = {key: (plus(score, e["skip"]), path) for key, (score, path) in S.items()}
        for num, v in enumerate(e["alternatives"]):
            i = v["i"]
            x, y = v["edge"]
            keys = tuple(v["pair"]) if v["kind"] == "turn" else ()
            tail = v.get("tail")
            for (p, t, prev), (score, path) in S.items():
                if p >= i or t >= x or (not c.span(p, i)):
                    continue
                examined += 1
                paired = set(keys) & set(prev)
                delta = list(v["score"])
                if paired:
                    ids = [byid["moss" + name] for name in paired if "moss" + name in byid]
                    mids = [r for r in ids if r["indices"]]
                    if mids:
                        err = min(
                            sum(not p <= q < i for q in r["indices"]) + edits(r) for r in mids
                        )
                        delta[1] += err
                        if not err:
                            delta[2] = max(0, delta[2] - 1)
                    elif not e["hard"] and (not any(claims[q] for q in range(p, i))):
                        delta[1] += 3
                if p and x - t < 100 and (not paired) and (not e["hard"]) and (not v["reliable"]):
                    continue
                left_index = pos[bisect_left(pos, p)]
                r = pos[bisect_left(pos, i) - 1]
                if (
                    (T[r][1] <= t or T[left_index][0] >= x)
                    and (not paired)
                    and (not e["hard"])
                    and (not v["reliable"])
                    and (i not in e["both"])
                ):
                    continue
                if tail:
                    assert i < tail["i"] and y < tail["edge"][0] and c.span(i, tail["i"])
                    key = (tail["i"], tail["edge"][1], tuple(tail["pair"]))
                else:
                    if (
                        e.get("paired_offer")
                        and i in (e["middle"]["i"], e["middle"]["j"])
                        and (not (i == e["middle"]["j"] and p == e["middle"]["i"]))
                    ):
                        delta[1] += 1
                    key = (i, y, keys)
                val = plus(score, delta)
                if key not in nxt or val < nxt[key][0]:
                    nxt[key] = (val, path + ((j, num),))
        S = nxt
    best, path = min(
        ((s, path) for (p, t, _), (s, path) in S.items() if t < c.ms and c.span(p, len(c.t)))
    )
    picks = dict(path)
    out = []
    for j, e in enumerate(events):
        e["selected"] = None
        if j in picks:
            z = e["alternatives"][picks[j]]
            e["selected"] = z
            e["competing"] = sorted(
                {
                    v["i"]
                    for v in e["alternatives"]
                    if v["score"][:3] == z["score"][:3] and v["kind"] == z["kind"]
                }
            )
            rendered = e
            if "overlap_source" in z:
                ov = z["overlap_source"]
                rendered = dict(e, over=bool(ov))
                if ov:
                    rendered.update(a=ov[0], b=ov[1])
            if "middle" in z:
                rendered = dict(e, over=False)
            out.append((rendered, z))
            if "tail" in z:
                tail = z["tail"]
                out.append((dict(rendered, competing=[tail["i"]], selected=tail), tail))
        if e["hard"] and e["selected"] is None:
            e["unplaced"] = "inconsistent_hard"
    return (out, best, examined)
