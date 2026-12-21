"""Run only the requested pairs in the existing isolated Kanaria environment."""

import json
import os
import sys
import wave
from pathlib import Path


def recognize(audio, directory, jobs, *, progress=None):
    # A script under -I, so import only the packaged, adjacent worker.
    import importlib.util

    worker = Path(__file__).resolve().parents[1] / "scribe/kanaria/worker.py"
    spec = importlib.util.spec_from_file_location("kanaria", worker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Recognizer(directory / "model", encoder_threads=2)
    answers = []
    if progress:
        print("ja-progress checks", 0, len(jobs), file=progress, flush=True)
    with wave.open(audio, "rb") as src:
        length = src.getnframes()
        for spans in jobs:
            seq = []
            for a, b in spans:
                lo = max(0, a * 16)
                hi = min(length, b * 16)
                if hi <= lo or hi - lo > module.MAX_SAMPLES:
                    seq.append(None)
                    continue
                src.setpos(lo)
                data = src.readframes(hi - lo)
                seq.append(model.transcribe(data.ljust(11200, b"\x00")))
            answers.append(seq)
            if progress:
                print("ja-progress checks", len(answers), len(jobs), file=progress, flush=True)
    return answers


if __name__ == "__main__":
    audio, root, *fds = sys.argv[1:]
    stream = os.fdopen(int(fds[0]), "w") if fds else None
    print(json.dumps(recognize(audio, Path(root), json.load(sys.stdin), progress=stream)))
