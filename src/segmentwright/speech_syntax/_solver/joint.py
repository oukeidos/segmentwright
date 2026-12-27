from collections import defaultdict


def acoustic_paths(x, roles):
    candidates = defaultdict(list)
    for e in x.events:
        for v in e["alternatives"]:
            p = v["i"]
            if p in x.legal and p not in x.turns and (not v["foreign"]):
                candidates[p].append((e, v))
    sites = set(roles) | set(candidates) | x.hard | x.suspect
    paths = [(0, ())]
    detail = {}
    for p in sorted(sites - x.turns):
        if p not in x.legal:
            continue
        z = x.Z[p]
        gap = min(z["q"], max(0, z["g"]))
        speaker = p in x.suspect
        obs = candidates.get(p, [])
        proof = {
            e["id"] for e, v in obs if v["reliable"] and (p in e["both"] or e["silent"] >= 450)
        }
        score = (
            3 * int(speaker)
            + 2 * int(p in roles)
            + min(4, gap // 300)
            + int(bool(proof))
            - 2 * int(bool(x.join.get(p)))
            - 2
        )
        alternatives = []
        for loss, path in paths:
            alternatives.append((loss + max(0, score), path))
            if path and (
                set(detail[path[-1]]["proof"]) & proof
                or (p - path[-1] <= 1 and (not speaker) and (gap < 450))
            ):
                continue
            alternatives.append((loss + max(0, -score), path + (p,)))
        paths = sorted(alternatives)[:4]
        detail[p] = dict(margin=score, proof=sorted(proof))
    chosen = set(paths[0][1])
    spans = []
    prev = 0
    ms = 0
    for p in sorted(chosen | x.turns | {x.N}):
        if p == x.N:
            a = b = x.D
            kind = "end"
            reason = []
        elif p in x.turns:
            a, b = x.raw["turns"][str(p)]
            kind = "turn"
            reason = ["confirmed"]
        else:
            a, b = x.bounds(p)
            kind = "review" if p in x.suspect else "pause"
            reason = detail[p]["proof"]
        if kind in ("pause", "review"):
            future = min((x.raw["turns"][str(i)][0] for i in x.turns if i > p), default=x.D)
            a = min(future, max(ms, a))
            b = min(future, max(a, b))
        assert ms <= a <= b <= x.D
        spans.append(
            dict(
                start=prev,
                end=p,
                text=x.text[prev:p],
                edge_ms=[a, b],
                right=dict(at=p, kind=kind, evidence=reason),
                relation={"turn": "switch", "end": "end"}.get(kind, "undetermined"),
            )
        )
        prev = p
        ms = b
    return (dict(pcm=x.raw["pcm"], spans=spans), dict(paths=paths, sites=detail))


def ledger(x, roles):
    _, alternatives = acoustic_paths(x, roles)
    x.alternatives = alternatives
    indexes = defaultdict(list)
    for k, (_cost, positions) in enumerate(alternatives["paths"]):
        for p in positions:
            indexes[p].append(k)
    spans = []
    left = 0
    prev = 0
    for p in sorted(set(indexes) | x.turns | {x.N}):
        if p == x.N:
            a = b = x.D
            kind = "end"
            ids = []
        elif p in x.turns:
            a, b = x.raw["turns"][str(p)]
            kind = "turn"
            ids = ["confirmed"]
        else:
            kind = (
                "review"
                if p in x.suspect or len(indexes[p]) < len(alternatives["paths"])
                else "pause"
            )
            ids = alternatives["sites"][p]["proof"]
            a, b = x.bounds(p)
            hi = min((x.raw["turns"][str(i)][0] for i in x.turns if i > p), default=x.D)
            a = min(hi, max(prev, a))
            b = min(hi, max(a, b))
        spans.append(
            dict(
                start=left,
                end=p,
                text=x.text[left:p],
                edge_ms=[a, b],
                right=dict(at=p, kind=kind, evidence=ids, options=indexes.get(p, [])),
                relation={"turn": "switch", "end": "end"}.get(kind, "undetermined"),
            )
        )
        left = p
        prev = b
    return (dict(pcm=x.raw["pcm"], spans=spans), alternatives)
