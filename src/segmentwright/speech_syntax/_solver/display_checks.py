def support(x):
    ret = []
    for i in range(x.N):
        if x.voice[i]:
            ret.append((x.voice[i][0][0], x.voice[i][-1][1]))
        else:
            ret.append(x.defend.get(i))
    return ret


def line(x, left_index, r):
    width = x.surface[r] - x.surface[left_index]
    value = 350000 + round(2500 * (width - 11) ** 2) + round(110000 * max(0, 4 - width)) + x.term[r]
    if r - left_index == 1 and (not {r, left_index} & x.turns):
        value += 850000
    if r not in x.turns and r < x.N and (r not in x.legal or x.cut(r) >= 2):
        value += 1150000
    return value


def terms(x, L, left_index, r, b, a, z, ts, charge_at=None):
    costs = dict(
        base=480000,
        length=5000 * max(0, z - a - 6700),
        row=0,
        arrangement=0,
        pause=0,
        severe=0,
        speaker=0,
    )
    if charge_at is None:
        charge_at = b
    if b:
        costs["row"] = L[left_index, b] + L[b, r]
        early = ts[b] - a
        costs["arrangement"] = (
            60000
            + 150000 * (2 * b - left_index - r > 8)
            + (1800 * max(0, early - 200) if b in x.turns else 450 * max(0, early - 1600))
        )
    else:
        costs["row"] = L[left_index, r]
    for p in range(left_index + 1, r):
        if p in x.turns:
            continue
        q = x.Z[p]["q"]
        if q >= 350 or p in x.suspect or p in x.hard:
            costs["pause"] += max(0, ts[p] - a - 1600) * 450 + min(4500, q) * 500
        if p in x.hard:
            costs["severe"] += 1800000
        if p in x.suspect and p != charge_at:
            costs["speaker"] += 3000000
    return costs


def verify_display(x, dim, stage, path):
    """Check the selected layout directly, without producing intermediate subtitles."""
    assert x.tl == x.ac[stage - 1]["timeline"]
    width, height = map(int, dim.split("x"))
    position = previous_end = 0
    for left, right, start, end, wrap in path:
        assert left == position and left < right <= len(x.text)
        assert previous_end <= start < end <= x.D
        if wrap:
            assert left < wrap < right and height >= 2
        rows = (x.text[left:wrap], x.text[wrap:right]) if wrap else (x.text[left:right],)
        for row in rows:
            extra = 2 if wrap in x.turns and not row.startswith("- ") else 0
            assert 0 < len(row) <= width - extra
        position, previous_end = right, end
    assert position == len(x.text)
