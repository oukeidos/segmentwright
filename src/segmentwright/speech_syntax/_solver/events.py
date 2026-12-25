from collections import defaultdict
from itertools import pairwise

from . import geometry_api as en
from . import seams as speech5
from .inputs import get
from .normalize import norm
from .observations import R
from .recognition import observe


def load0(k):
    d = get(R / "input" / (k + ".json"))
    full = {tuple(w): t for w, t in d["items"]}
    base = {tuple(w): full[tuple(w)] for w in d["requests"][0]["cuts"]}
    assert d["requests"][0]["stage"] == "base"
    return (base, full)


def mid(q):
    return (q["a"] + q["b"]) // 2


def quiet(c, a, b):
    return max(0, b - a - en.active(c.vad, a, b)) if b > a else 0


def sites(c, G, base):
    en.vote(G, c.Z, c.t, c.mapping["jobs"], base)
    events = []
    for g in G:
        real = [x for x in g if not x.get("detached")]
        mm = [x for x in real if x.get("M")]
        ds = [x for x in real if x["D"]]
        candidates = [
            x for x in g if x["b"] - x["a"] >= 580 or (x["b"] - x["a"] >= 320 and x["J"] >= 2)
        ]
        if not (mm or ds or candidates):
            continue
        points = mm or candidates or ds
        x = min(
            points,
            key=lambda z: (
                -bool(z.get("both")),
                -bool(z.get("left") or z.get("right")),
                -(z["b"] - z["a"]),
                z["id"],
            ),
        )
        a, b = (x["a"], x["b"])
        if not 0 < mid(x) < c.ms:
            continue
        K = {
            int(i): max(y.get("K", {}).get(i, 0) for y in g)
            for i in {i for y in g for i in y.get("K", {})}
        }
        both = sorted({i for y in mm for i in y.get("both", [])})
        side = sorted({i for y in mm for i in y.get("left", []) + y.get("right", [])})
        pool = sorted({i for y in g for i in y["pool"]})
        if (
            not mm
            and (not candidates)
            and (max(K.values(), default=0) < 1)
            and (not any(z["J"] >= 2 for z in ds))
        ):
            continue
        events.append(
            dict(
                id=x["id"],
                members=[y["id"] for y in g],
                a=a,
                b=b,
                h=mid(x),
                M=bool(mm),
                D=bool(ds),
                both=both,
                side=side,
                K=K,
                pool=pool,
                pair=sorted({p for y in mm for p in y.get("pair", [])}),
                same=sorted({i for y in real if y.get("M") is False for i in y.get("both", [])}),
                contrary=any(y["D"] is False for y in real),
                J=max(z["J"] for z in g),
                silent=quiet(c, a, b),
                no_side=bool(mm) and all(y.get("no_side") for y in mm),
                over=a > b,
            )
        )
    for (_, a), (b, _) in pairwise(c.vad):
        if b - a < 580 or any(min(b, z["b"]) - max(a, z["a"]) >= 0.5 * (b - a) for z in events):
            continue
        id0 = "gap" + str(a)
        pool = [
            p
            for p, v in c.Z.items()
            if v["l"] is not None and v["l"] <= b + 480 and (v["r"] >= a - 480)
        ]
        events.append(
            dict(
                id=id0,
                members=[id0],
                a=a,
                b=b,
                h=(a + b) // 2,
                M=False,
                D=False,
                both=[],
                side=[],
                K={},
                pool=pool,
                pair=[],
                same=[],
                contrary=False,
                J=0,
                silent=b - a,
                no_side=False,
                over=False,
            )
        )
    return sorted(events, key=lambda z: (z["h"], z["id"]))


def total(cuts):
    return sum((b - a for a, b in cuts))


def letters(c):
    return [i for i, t in enumerate(c.t) if norm(t)]


def initial(c, G, base):
    rows = observe(c, base)
    events = sites(c, G, base)
    viable = [i for i in c.Z if speech5.legal_text(c.t, i) and i not in c.denied]
    # A mandatory turn needs a legal break with text on both sides, just as
    # endpoints() requires. Keep the raw observations for optional review.
    pos = letters(c)
    supported = {i for i in viable if pos and pos[0] < i <= pos[-1]}
    refs = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["single"] or len(r["indices"]) < 2:
            continue
        for p in r["indices"]:
            refs[p][r["src"]].append(r)
    good = {}
    for i, s in refs.items():
        spans = [
            (max(r["a"], q["a"]), min(r["b"], q["b"]))
            for r in s["cohere"]
            for q in s["moss"]
            if (r["exact"] or q["exact"]) and max(r["a"], q["a"]) < min(r["b"], q["b"])
        ]
        if spans and max((a for a, b in spans)) < min((b for a, b in spans)):
            good[i] = [max((a for a, b in spans)), min((b for a, b in spans))]
    for e in events:
        a, b = (e["a"], e["b"])
        h = e["h"]
        L = max((i + 1 for i, (left_index, r) in good.items() if r < min(a, h) - 90), default=0)
        U = min(
            (i for i, (left_index, r) in good.items() if left_index > max(b, h) + 90),
            default=len(c.t),
        )
        if L > U:
            L, U = (0, len(c.t))
        # Local time anchors can move during replay. Only static text constraints
        # determine whether a corroborated turn is mandatory.
        e["hard_points"] = (
            [i for i in e["both"] if i in supported]
            if e["M"] and e["D"] and not e["no_side"]
            else []
        )
        e["hard"] = bool(e["hard_points"])
        e["anchors"] = [L, U]
        e["points"] = [i for i in viable if L <= i <= U]
        e["local"] = [i for i in e["points"] if i in e["pool"] or i in e["side"]]
    return (rows, events, good)
