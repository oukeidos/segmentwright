def plan(x, m, diag):
    proposals = []
    for p in sorted(x.turns):
        if p not in m.legal or m.pairs[p] or (not m.one[p]):
            continue
        a, b = x.raw["turns"][str(p)]
        if a != b or m.token(p) != (a, b) or x.bounds(p) != (a, b):
            continue
        left = m._site(x, p)
        if left["n"] in ("D", "X") or left["phrase"] != "D" or left["gapped"]:
            continue
        alternatives = set()
        for u, v, rel, t1, t2 in set(m.one[p]):
            left_index, r = (m.projections[u], m.projections[v])
            if rel != "D" or not (left_index["good"] and r["good"]) or left_index["j"] >= r["i"]:
                continue
            q = r["i"] if p == left_index["j"] else left_index["j"]
            if q not in m.legal or q in x.turns or any(min(p, q) < k < max(p, q) for k in x.turns):
                continue
            if any(m.barrier[k] for k in range(min(p, q), max(p, q) + 1)):
                continue
            row = m._site(x, q)
            c, d = x.bounds(q)
            reason = "accept"
            if not (m.token(q) == (c, d) and c < d and (c <= t2) and (d >= t1)):
                reason = "no-contact"
            elif row["n"] != "D" or row["phrase"] != "D" or row["relation"] != "D":
                reason = "channels"
            elif any(
                k < p and x.raw["turns"][str(k)][1] > c or (k > p and x.raw["turns"][str(k)][0] < d)
                for k in x.turns
            ):
                reason = "order"
            diag.append(
                dict(
                    kind="alternate",
                    p=p,
                    q=q,
                    old=a,
                    interval=[c, d],
                    support=[u, v],
                    overlap=row["overlap"],
                    n_before=left["n"],
                    n_after=row["n"],
                    reason=reason,
                )
            )
            if reason == "accept":
                alternatives.add(q)
        if len(alternatives) == 1:
            proposals.append((p, alternatives.pop()))
    approved = []
    for p, q in proposals:
        if any(((p - i) * (q - j) <= 0 for i, j in proposals if i != p)):
            continue
        approved.append((p, q))
    return approved


def relocate(x, index, diag):
    """Move unambiguous turns before building the acoustic search index."""
    count = len(x.turns)
    moved = set()
    for p, q in plan(x, index, diag):
        if any(index._site(x, r)["overlap"] for r in (p, q)):
            diag.append(dict(kind="overlap-hold", p=p, q=q))
            continue
        moved.add(p)
        diag.append(dict(kind="moved", p=p, q=q))
        del x.raw["turns"][str(p)]
        x.raw["turns"][str(q)] = list(x.bounds(q))
        x.turns.remove(p)
        x.turns.add(q)
        del x.edges[p]
        x.edges[q] = "turn"
    assert set(map(int, x.raw["turns"])) == x.turns == set(x.edges) and len(x.turns) == count
    return moved
