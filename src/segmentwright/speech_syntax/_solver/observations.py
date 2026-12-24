import gzip
import json

from . import signals as stack6
from .inputs import get, put, text6, wave6
from .profile import D
from .signals import spec

R = D / "raw/bridge"


def fresh(k):
    c, G = stack6.init(k, "S")
    c.wins = get(spec(k)[2])
    assert c.t == get(text6(k))["text"] and c.pcm == get(text6(k))["pcm"]
    return (c, G)


def gz(p, z):
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt", encoding="utf-8", compresslevel=3) as f:
        json.dump(
            z,
            f,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=lambda x: x.item(),
        )


def readgz(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


__all__ = ["put", "wave6"]
