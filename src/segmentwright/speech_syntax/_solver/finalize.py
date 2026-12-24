import hashlib
import json

from . import syntax as stable58
from .profile import D, profile, read
from .syntax_graph import root


def run(w):
    d = profile(w).widths()[0]
    r = root(w, d)
    z = stable58.run(w, 0, "turn", read(D / "tokens" / (w + ".json")))
    from .syntax_graph import read as dec

    tab = dec(r / "sound/03" / w / "3.json.gz")["table"]
    assert (
        tab["text"]
        == hashlib.sha256(read(D / "scores/input" / (w + ".json"))["text"].encode()).hexdigest()
    )
    out = D / "result"
    out.mkdir(exist_ok=True)
    (out / (w + ".json")).write_text(
        json.dumps(dict(t=z, turn=sorted(map(int, tab["turn"])), split=tab["split"]))
    )
