import gzip
import pickle

from . import dialogue as init31
from . import display as lay
from . import speech as sound
from .dialogue import decide
from .display_source import read, sha
from .profile import D as STD


def snapshot(w, k=3):
    a = STD / "16x2/sound/03" / w
    s = read(a / f"{k}.json.gz")
    q = a / f"{k}.bin.gz"
    assert sha(q) == s["snapshot"]
    x = pickle.loads(gzip.decompress(q.read_bytes()))
    assert sound.stamp(sound.table(x)) == sound.stamp(s["table"])
    return (x, s)


__all__ = ["decide", "init31", "lay"]
