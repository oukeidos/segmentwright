import hashlib
import json


def hashvalue(v):
    return hashlib.sha256(
        json.dumps(
            v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
