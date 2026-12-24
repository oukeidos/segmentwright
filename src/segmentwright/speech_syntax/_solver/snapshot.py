import gzip
import json
import pickle

from . import witness as v


def load(path):
    return json.loads(
        gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    )


def blob(folder, k):
    path = folder / (str(k) + ".bin.gz")
    rec = load(folder / (str(k) + ".json.gz"))
    assert v.sha(path) == rec["snapshot"]
    x = pickle.loads(gzip.decompress(path.read_bytes()))
    assert v.sound.stamp(v.sound.table(x)) == v.sound.stamp(rec["table"])
    assert v.sound.stamp([rec["table"], rec["decision"]]) == rec["owner"]
    return (x, rec)
