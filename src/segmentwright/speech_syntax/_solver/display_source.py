import gzip
import hashlib
import json

from . import acoustic_rules as bundle28
from . import display as lay
from . import speech as sound


def read(f):
    return json.loads(gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


src = None
__all__ = ["bundle28", "lay", "sound"]
