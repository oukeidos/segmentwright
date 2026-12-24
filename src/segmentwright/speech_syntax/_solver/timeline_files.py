import json

from .observations import R
from .phrase_input import personal, stem


def root(k):
    return R


def out(k, a):
    return root(k) / "out" / a / stem(k)


def units(k, a):
    return root(k) / "units" / a / (k + ".json.gz")


def trace(k, a):
    return root(k) / "trace" / a / (k + ".json.gz")


def cost(k, a):
    return root(k) / "cost" / a / (k + ".json")


def clean(x):
    return json.loads(json.dumps(x, default=lambda x: x.item()))


def guard(k):
    if not str(k).isdecimal():
        raise ValueError("Invalid chunk index")


__all__ = ["personal"]
