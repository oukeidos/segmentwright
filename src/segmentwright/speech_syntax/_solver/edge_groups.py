def pack(r, cs):
    ids = tuple(r.ids[c.l, c.r, c.b] for c in cs)
    back = {len(ids): []}
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] < len(r.active) and i + 1 in back:
            back[i] = back[i + 1]
            continue
        for j in range(i + 1, min(len(ids), i + r.width) + 1):
            if j in back and ids[i:j] in r.packs:
                back[i] = [ids[i:j]] + back[j]
                break
    return back.get(0)


def edges(cs):
    return {p for c in cs for p in [c.r, c.b] if p}
