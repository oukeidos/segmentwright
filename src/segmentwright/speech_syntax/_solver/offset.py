def _project(x, k, rows, owner, sound):
    ac = x.ac[k]
    spans, alt = (ac["timeline"]["spans"], ac["alt"])
    affected = set()
    for e in rows:
        i, p = (e["head"], e["gap"])
        affected.update((i, p))
        if not owner:
            continue
        alt["paths"] = [(loss, tuple(q for q in pins if q != p)) for loss, pins in alt["paths"]]
        for n, a in enumerate(spans):
            if a["end"] == p:
                follow = spans[n + 1]
                follow["start"] = a["start"]
                follow["text"] = x.text[a["start"] : follow["end"]]
                del spans[n]
                break
        x.ls[k].pop(p, None)
        x.split21.add(i)
    if owner:
        sound.enforce(x, k)
    prev = 0
    for n, s in enumerate(spans):
        p = s["end"]
        if p in affected:
            u, v = x.bounds(p)
            limit = spans[n + 1]["edge_ms"][0]
            if spans[n + 1]["end"] in affected:
                limit = x.bounds(spans[n + 1]["end"])[0]
            assert prev <= u <= v <= limit
            s["edge_ms"] = [u, v]
        assert prev <= s["edge_ms"][0] <= s["edge_ms"][1] <= x.D
        prev = s["edge_ms"][1]
    assert "".join(t["text"] for t in spans) == x.text
    sound.s.stage(x, k)
