"""Center punctuation probabilities by their tied rank within the current chunk."""

import bisect


def transform(raw):
    vals = sorted(p for p in raw.values() if p is not None)

    def value(p):
        if p is None:
            return None
        if len(vals) < 2 or vals[0] == vals[-1]:
            return 0.0
        return (bisect.bisect_left(vals, p) + bisect.bisect_right(vals, p) - len(vals)) / len(vals)

    return {i: value(p) for i, p in raw.items()}


def scores(x, raw):
    assert raw["text"] == x.text
    rows = raw["scores"]
    probs = {int(i): v["p"] for i, v in rows.items()}
    assert set(probs) == set(range(1, x.N)) and all(
        v is None or i in x.legal for i, v in probs.items()
    )
    return {
        i: dict(available=True, inside=rows[str(i)]["inside"], usable=v is not None, L=v)
        for i, v in transform(probs).items()
    }
