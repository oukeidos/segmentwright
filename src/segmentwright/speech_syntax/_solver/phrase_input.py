from . import events as event8
from . import observations as env8
from . import phrases as p
from .inputs import get, put
from .observations import R, gz


def personal(k):
    return False


def root(k):
    return R


def source(k):
    return R


def orig(k):
    return env8.text6(k, "R" if personal(k) else "S")


def stem(k):
    return k if personal(k) else "S" + k


def fresh(k):
    return env8.fresh(k)


def setup(k):
    return None


def inputs(k):
    setup(k)
    origs = source(k) / "input" / (k + ".json")
    c, G = fresh(k)
    base, full = event8.load0(k)
    x = get(origs)
    assert (
        x["pcm"] == c.pcm
        and x["model"] == "C"
        and (len(full) == len(x["items"]))
        and (base.items() <= full.items())
    )
    _, events, anchors = p.initial(c, G, base)
    rows = p.observe(c, full)
    opts, claims, ambiguous, alloc = p.temporal(c, rows, events)
    free, pending, holes = p.speech_only(rows)
    for e in events:
        p.evidence(c, e, rows)
        e.update(skip=[0] * 5, alternatives=e["local"])
    return (c, G, full, rows, opts, claims, ambiguous, alloc, free, pending, holes, anchors, events)


def units(k, arm):
    return root(k) / "units" / arm / (k + ".json.gz")


def emit(k, arm, v, tr, stat):
    d = root(k)
    pass
    gz(units(k, arm), v)
    gz(d / "trace" / arm / (k + ".json.gz"), tr)
    put(d / "cost" / arm / (k + ".json"), stat)
