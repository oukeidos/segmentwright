import gzip
import json
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

from . import signals as stack6
from .inputs import get, put, text6, wave6
from .profile import D
from .signals import spec

R = D / "raw/bridge"
_initial = ContextVar("initial_observations", default=None)


def _load(k):
    c, G = stack6.init(k, "S")
    c.wins = get(spec(k)[2])
    assert c.t == get(text6(k))["text"] and c.pcm == get(text6(k))["pcm"]
    return (c, G)


@contextmanager
def prepared_chunk(k):
    """Compute expensive acoustic correspondences once within this derivation."""
    token = _initial.set((k, _load(k)))
    try:
        yield
    finally:
        _initial.reset(token)


def fresh(k):
    initial = _initial.get()
    if initial is None or initial[0] != k:
        return _load(k)
    # Each stage mutates its observations. Copy the pair together so groups
    # still refer to the same records as the chunk within this stage.
    return deepcopy(initial[1])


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
