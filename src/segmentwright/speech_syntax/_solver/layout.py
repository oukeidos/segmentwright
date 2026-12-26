"""Global screen selection and speech-aware timing for one frozen chunk."""

import json

import numpy as np

from ..snapshot_codec import read_worker_snapshot
from .fit_timing import fit_timing
from .profile import D, layout, manifest, read
from .screen import solve_screens
from .speaker_cost import speaker_costs, speaker_evidence, validate_evidence


def _boundaries(key, source, words):
    path = D / "speakers" / f"{key}.json"
    if "recordings" in manifest:
        return read(path)
    front = D / "raw/front"
    signals = front / "gpu" / key
    evidence = speaker_evidence(
        source,
        words,
        np.load(signals / "activity.npy", allow_pickle=False),
        read(signals / "S.align"),
        read(front / "parts.json")[key]["vad"],
    )
    validate_evidence(evidence, source.N)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence), encoding="utf-8")
    return evidence


def run(key):
    folder = D / "layout/result" / layout.widths()[0] / "sound/03" / key
    source = read_worker_snapshot(folder / "3.bin.gz")
    words = read(D / "tokens" / f"{key}.json")
    evidence = _boundaries(key, source, words)
    costs = speaker_costs(evidence, layout.ms_per_char)
    screens, rate = solve_screens(source, words, layout, costs)
    path = fit_timing(source, screens, rate, layout)
    result = dict(
        t=path,
        turn=sorted(source.turns),
        split=sorted(source.split21),
        ms_per_character=rate,
        reading_shortfalls_ms=[max(0, (b - a) * rate - (e - s)) for a, b, s, e, _ in path],
    )
    out = D / "result"
    out.mkdir(exist_ok=True)
    (out / f"{key}.json").write_text(json.dumps(result), encoding="utf-8")
