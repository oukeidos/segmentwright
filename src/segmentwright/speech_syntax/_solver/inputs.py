import hashlib
import json
from pathlib import Path

from .profile import D


def get(p):
    return json.loads(Path(p).read_bytes())


def put(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    t.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wave6(k):
    return D / "raw/front/speech" / k / "voice.wav"


def text6(k, v="S"):
    return D / "raw/front/preset" / (k + ".json")


def meta6(k):
    return get(D / "raw/front/parts.json")[k]


def rawdir(k):
    return (D / "raw/front", k)
