"""Build the Japanese v1 local bundle from an audited, offline inventory.

The input TSV (UTF-8) has a header and columns group, role, filename, size,
MiB, SHA-256, path. Include the private point-vocabulary.json and
decoder-settings.json. Relative paths are resolved against --root. Nothing is
uploaded. The exact file bytes must match the versioned product pins.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from segmentwright.models import require_model

NAMES = {
    "unit-direct.pt": "direct.safetensors",
    "unit-lang.pt": "lang.safetensors",
    "model.pt": "C5.safetensors",
    "ja-modern-plain-turn.safetensors": "speaker.safetensors",
    "softline-1216.pt": "softline.safetensors",
    "cap32-work-point-1216.joblib": "point.joblib",
    "point-vocabulary.json": "point-vocabulary.json",
    "decoder-settings.json": "decoder-settings.json",
    "cap32-work-span-1216.joblib": "span.joblib",
    "fit.joblib": "clock.joblib",
    "config.json": "config.json",
    "tokenizer.json": "tokenizer.json",
    "compact-lock.json": "compact-lock.json",
    "norm.npz": "norm.npz",
    "widths.npy": "widths.npy",
}


def convert(data: bytes, target: Path) -> None:
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if target.name == "softline.safetensors":
        state = state["state"]
    save_file({k: v.contiguous() for k, v in state.items()}, target)
    check = load_file(target)
    if state.keys() != check.keys() or not all(
        v.dtype == check[k].dtype and torch.equal(v, check[k]) for k, v in state.items()
    ):
        raise ValueError(f"Conversion mismatch in {target.name}")


def speaker_params(data: bytes) -> bytes:
    raw = json.loads(data)
    key = raw["chosen"]
    if key != "nemo+modern-plain":
        raise ValueError(f"Unexpected speaker preset {key!r}")
    kept = {"chosen": key}
    for field in ("params", "thresholds", "bands"):
        kept[field] = {key: raw[field][key]}
    return json.dumps(kept, sort_keys=True, indent=2, allow_nan=False).encode()


def build(root: Path, inventory: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, inventory.open(encoding="utf-8-sig") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        done = set()
        for _, _, name, size, _, digest, path in rows:
            if name not in NAMES:
                continue
            if name in done:
                raise ValueError(f"Duplicate file {name}")
            src = root / Path(path).expanduser()
            data = src.read_bytes()
            if len(data) != int(size) or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Inventory mismatch in {name}")
            target = Path(tmp, NAMES[name])
            if name.endswith(".pt"):
                convert(data, target)
            else:
                target.write_bytes(speaker_params(data) if name == "compact-lock.json" else data)
            print(f"{target.name} {target.stat().st_size} bytes")
            done.add(name)
            del data
        if missing := NAMES.keys() - done:
            raise ValueError(f"Missing files: {sorted(missing)}")
        require_model(Path(tmp))
        Path(tmp).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.inventory, args.output)
