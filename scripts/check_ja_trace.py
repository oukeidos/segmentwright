"""Compare private Japanese integration snapshots without printing the dialogue."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path


def differences(expected, actual):
    for chunk in sorted(expected.keys() | actual.keys()):
        if chunk not in expected or chunk not in actual:
            yield chunk, "missing" if chunk not in actual else "extra"
            continue
        for name in sorted(expected[chunk].keys() | actual[chunk].keys()):
            a = expected[chunk].get(name)
            b = actual[chunk].get(name)
            if a == b:
                continue
            if isinstance(a, list) and isinstance(b, list):
                for index, (left, right) in enumerate(zip_longest(a, b, fillvalue=object())):
                    if left != right:
                        yield chunk, f"{name}[{index}]"
            else:
                yield chunk, name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    args = parser.parse_args()
    diff = list(differences(*(json.loads(p.read_bytes()) for p in (args.reference, args.actual))))
    for name, field in diff[:20]:
        print(name, field)
    print(len(diff), "differences")
    raise SystemExit(bool(diff))
