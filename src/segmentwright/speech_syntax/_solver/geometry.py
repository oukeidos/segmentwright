from . import signals as stack6

H = stack6.f5.hashvalue


def _require(ok, label, *detail):
    if not ok:
        raise ValueError((label, *detail))


def _ms(x, D):
    if x is None:
        return None
    value = int(x)
    _require(value == x and 0 <= value <= D, "invalid_time", x)
    return value


def _freeze(c, v):
    t, dur = (c.t, c.ms)
    tr = v["timeline"]
    _require(tr["pcm"] == c.pcm and H(tr) == v["sha"], "timeline_signature")
    src = v["times"]
    rows = {int(i): z for i, z in src.items()} if isinstance(src, dict) else dict(enumerate(src))
    _require(set(rows) == set(range(len(t))), "incomplete_time_map")
    times = [tuple(_ms(q, dur) for q in rows[i]) for i in range(len(t))]
    for i, row in enumerate(times):
        _require(len(row) == 2 and None not in row and (row[0] <= row[1]), "time_order", i, row)
    locks = {int(p): row for p, row in v.get("locks", {}).items()}
    borders, events = ({}, [])
    pos = 0
    for s in tr["spans"]:
        a, b, right = (s["start"], s["end"], s["right"])
        _require(pos == a < b <= len(t) and t[a:b] == s["text"], "text", pos, a, b)
        _require(
            right["at"] == b and (right["kind"] == "turn") == (s["relation"] == "switch"),
            "speaker_transition",
            b,
        )
        pos = b
        _require((b == len(t)) == (right["kind"] == "end"), "terminator", b)
        if b == len(t):
            continue
        edge = [_ms(x, dur) for x in s["edge_ms"]]
        if b in locks:
            edge = [_ms(x, dur) for x in locks[b]]
        _require(len(edge) == 2, "missing_edge", b)
        borders[b] = edge
        events.append(
            dict(
                kind=right["kind"],
                selected=b,
                top=b,
                ids=list(right.get("evidence", [])),
                pending=None,
                attention=False,
            )
        )
    _require(pos == len(t) and set(locks) <= set(borders), "timeline_length_or_locks", pos)
    voiced = [bool(stack6.norm(ch)) for ch in t]
    prev, nxt = ([None] * (len(t) + 1), [None] * (len(t) + 1))
    for i in range(len(t)):
        prev[i + 1] = i if voiced[i] else prev[i]
    for i in reversed(range(len(t))):
        nxt[i] = i if voiced[i] else nxt[i + 1]
    Z = {}
    for p in range(1, len(t)):
        i, j = (prev[p], nxt[p])
        x, y = borders.get(p, (None, None))
        if x is None and i is not None:
            x = times[i][1]
        if y is None and j is not None:
            y = times[j][0]
        g = max(0, y - x) if None not in (x, y) else 0
        q = max(0, g - stack6.en.active(c.vad, x, y)) if g else 0
        Z[p] = dict(l=x, r=y, g=g, q=q, J=c.Z.get(p, {}).get("J", 0))
    return (times, borders, events, Z)
