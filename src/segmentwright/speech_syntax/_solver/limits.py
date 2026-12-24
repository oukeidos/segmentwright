import hashlib
import wave
from copy import copy, deepcopy

from . import geometry as display8
from . import observations as env8
from . import signals as stack6
from .inputs import get
from .phrase_input import personal


def measure(c, v):
    times, borders, events, Z = display8._freeze(c, v)
    path = env8.spec(c.k, "R" if personal(c.k) else "S")
    tok = get(path[0])
    en = stack6.en
    pairs = [(a, b) for i, j, a, b, s in tok]
    len(pairs)
    index = {}
    for i, q in Z.items():
        pair = (q["l"], q["r"])
        if None not in pair and c.Z.get(i, {}).get("raw") and (pair not in index):
            index[pair] = len(pairs)
            pairs.extend([(t, t) for t in pair])
    with wave.open(str(c.w)) as f:
        assert hashlib.sha256(f.readframes(f.getnframes())).hexdigest() == c.pcm
    calls = {i: val.astype("f") for i, val in c.calls.items()} if path[3].exists() else None
    raw, _ = en.timeline(c.ms, c.vad, pairs, [], stack6.frames(c.k), c.act.astype("f"), calls)
    ledger = []
    clone = copy(c)
    clone.Z = deepcopy(c.Z)
    for i, q in Z.items():
        z = c.Z.get(i, {})
        src = z.get("raw")
        pair = (q["l"], q["r"])
        rec = dict(
            i=i,
            at=pair,
            border=i in borders,
            alias=c.g["aliases"].get(str(i)),
            source=src,
            g=q["g"],
            q=q["q"],
            J=q["J"],
        )
        ledger.append(rec)
        if not src or None in pair:
            rec["status"] = "no_alignment" if not src else "unmeasured"
            continue
        a = raw[int(src[5:])]
        b = raw[index[pair]]
        assert a["id"] == src and a["J"] == q["J"] and ((b["a"], b["b"]) == pair)
        prev = (a["a"], a["b"])
        if prev == pair:
            assert (a["J"], a["D"]) == (b["J"], b["D"])
        rec.update(
            old=prev,
            old_J=a["J"],
            old_D=a["D"],
            J=b["J"],
            D=b["D"],
            window=b["call"],
            status="same" if prev == pair else "moved",
        )
        clone.Z[i].update(J=b["J"], D=b["D"])
    return (clone, ledger)
