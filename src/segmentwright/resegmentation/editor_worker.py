"""CPU timeline pass after GPU workers have exited. All positions index the original text."""

import hashlib
import io
import json
import subprocess
import sys
import unicodedata
import wave
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import joblib
import numpy as np
import torch

from ..models import verified_bytes
from .integrated import correspondence, decoder, evidence, reassess
from .ja_progress import emit, progress_pipe
from .ja_runtime import display_rows


def kanaria(root, audio, jobs):
    if not jobs:
        emit("checks")
        return []
    emit("loading")
    cmd = [
        str(root / "env/bin/python"),
        "-I",
        str(Path(__file__).with_name("local_checks.py")),
        str(audio),
        str(root),
    ]
    with progress_pipe() as fds:
        run = subprocess.run(
            [*cmd, *map(str, fds)],
            input=json.dumps(jobs),
            text=True,
            stdout=subprocess.PIPE,
            pass_fds=fds,
            check=True,
            timeout=max(120, 10 * len(jobs)),
        )
    if not fds:
        emit("checks", len(jobs), len(jobs))
    return json.loads(run.stdout)


def signal_reader(paths):
    @lru_cache(2)
    def read(key):
        with np.load(paths[key], allow_pickle=False) as z:
            return dict(json.loads(z["meta"].item()), **{k: z[k] for k in z if k != "meta"})

    return read


def prepare(predictions, chunks, read, windows, clock, speaker, *, progress=None):
    data = {}
    origin = 0
    for ch in sorted(chunks, key=lambda ch: ch["offset_ms"]):
        k = ch["id"]
        out = predictions[k]
        y = [
            [*r, int(c["speaker_count"] == 2 and not c["needs_review"])]
            for r, c in zip(out["clock"], out["cues"], strict=True)
        ]
        form = [r[:3] + r[5:] for r in y]
        off = ch["offset_ms"]
        x = dict(
            y=y,
            off=off,
            origin=origin,
            limit=out["limit"],
            text=ch["text"],
            mapped=[],
            zz=[],
            tokens=[],
            vad=[],
            samples=out["limit"] * 16,
        )
        origin += len(y)
        if "signal" in ch:
            s = read(k)
            if s["text"] != x["text"]:
                raise ValueError("Mismatched source transcript")
            x.update(
                samples=s["samples"],
                tokens=[
                    [i, j, round(a * 1000), round(b * 1000), t]
                    for i, j, a, b, t in s["acoustic"]["tokens"]
                ],
                vad=[[round(a * 1000), round(b * 1000)] for a, b in s["speech"]],
            )
            if "initial_mix" in s:
                mix = s["initial_mix"]
                if mix.shape != (len(form), 5) or not np.isfinite(mix).all():
                    raise ValueError(f"Invalid initial F4 priors in {k}")
                frame = dict(draft=out["F4"], mix=mix.tolist())
            else:
                frame = clock(k, form)
        else:
            # Punctuation has no lexical target. Keep its original timing prior.
            frame = dict(
                draft=out["F4"],
                mix=[[(b - a) / 1000, a / 1000, b / 1000, 0, 0] for _, _, _, a, b in out["F4"]],
            )
        if frame["draft"] != out["F4"]:
            raise ValueError(f"Initial F4 replay mismatch in {k}")
        x["original"] = dict(frame, form=form)
        data[k] = x
    correspondence.map_windows(data, windows)
    for index, (k, x) in enumerate(data.items()):
        if progress:
            progress("speaker", index, len(data))
        if not x["tokens"] or len(x["text"]) == 1:
            continue
        args = speaker, read(k), x["y"], x["mapped"], windows, x["off"]
        x["zz"] = evidence.evidence(*args)
        seen = {(a["n"], a["u"]) for a in x["zz"]}
        want = {
            (n, r[0])
            for n, (i, j, *_) in enumerate(x["y"])
            for lft, r in pairwise(x["tokens"])
            if i < r[0] < j and lft[1] == r[0] and r[2] - lft[3] >= 900
        } - seen
        if want:
            x["extra"] = evidence.evidence(*args, want)
    if progress:
        progress("speaker", len(data), len(data))
    return data


def edit(predictions, chunks, read, windows, folder, recognize):
    settings = decoder.DecoderSettings.load(folder)
    lock = json.loads((folder / "compact-lock.json").read_bytes())
    speaker = evidence.Speaker(folder, lock)
    models = joblib.load(io.BytesIO(verified_bytes(folder, "clock.joblib")))

    def clock(k, form):
        return decoder.recalculate(read(k), form, models, settings)

    emit("mapping")
    data = prepare(predictions, chunks, read, windows, clock, speaker, progress=emit)
    result = reassess.process(data, clock, lambda k: windows, recognize, progress=emit)
    emit("validate")
    final = result["final"]
    end = 0
    outputs = {}
    inspected = list(reassess.checks(data, result["first"]["active"]))
    for key, x in data.items():

        def score(rows, key=key):
            sig = read(key)
            pairs = [(sig["text"][i:p], sig["text"][p:j]) for i, j, p, *_ in rows]
            return decoder.post(
                decoder.features(sig),
                rows,
                sig["p"].astype("f"),
                speaker.scores(pairs),
                lock,
                subset=True,
            )

        out = reassess.assemble(
            predictions[key], x["text"], final["path"][key], final["draft"][key], score
        )
        rows = display_rows(out, x["text"])
        if x["off"] + rows[0][1] < end:
            raise ValueError("Refined cues overlap across clips")
        end = x["off"] + rows[-1][2]
        out["edits"] = dict(
            # Half-open source ranges, relative milliseconds and the display vote.
            original=x["y"],
            proposed=result["first"]["path"][key],
            verified=result["verified"]["path"][key],
            reviewed=result["reviewed"]["path"][key],
            replies=[v[1:] for v in result["exchanges"] if v[0] == key],
            speech=x["vad"],
            tokens=[r[:4] for r in x["tokens"]],
            checked=[u for k, _, u, *_ in inspected if k == key],
            candidates=x["decisions"],
            expansion=x["expansion"],
            mapped=len(x["mapped"]),
            kanaria=[v[1:] for v in result["actions"] if v[0] == key],
            review=[v[1:] for v in result["changes"] if v[0] == key],
            rollback={
                stage: [a[0][1:] for a in result[stage]["rollback"] if a[0][0] == key]
                for stage in ("first", "verified", "reviewed", "final")
            },
        )
        rejected = [v[1:] for v in result["rejected"] if v[0] == key]
        if rejected:
            out["edits"]["review_rejected"] = rejected
        outputs[key] = out
    return outputs, result


def load_windows(audio, path):
    from .moss_worker import starts

    with wave.open(str(audio), "rb") as src:
        total = src.getnframes()
    windows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    for start, window in zip(starts(total), windows, strict=True):
        end = min(total, start + 24 * 16000)
        if (start, end) != (window["start_sample"], window["end_sample"]):
            raise ValueError("MOSS windows do not cover the requested audio")
        if not window["eos"]:
            window["segments"] = []
    return windows


def run(request, folder):
    paths = request["paths"]
    chunks = request["chunks"]
    sys.path.append(paths["cohere_lib"])
    predictions = json.loads((folder / "base.json").read_bytes())
    windows = load_windows(request["audio"], folder / "windows.jsonl")
    # Keep provenance for diagnostics without copying the auxiliary transcripts.
    for window in windows:
        print(
            "MOSS",
            window["start_sample"],
            window["end_sample"],
            hashlib.sha256(window["raw"].encode()).hexdigest(),
            ",".join(window["flags"]) or "ok",
            len(window["segments"]),
            file=sys.stderr,
        )
    signals = {}
    for i, ch in enumerate(chunks):
        path = folder / f"signal-{i}.npz"
        if path.exists():
            signals[ch["id"]] = ch["signal"] = path
        elif any(c.isalnum() for c in unicodedata.normalize("NFKC", ch["text"])):
            raise ValueError(f"Missing acoustic features in chunk {i}")
    torch.set_num_threads(2)

    def recognize(jobs):
        return kanaria(Path(paths["kanaria"]), request["audio"], jobs)

    outputs, result = edit(
        predictions, chunks, signal_reader(signals), windows, Path(paths["model_dir"]), recognize
    )
    print(
        "Japanese refinement",
        len(windows),
        "windows,",
        result["checks"],
        "checks,",
        len(result["actions"]),
        "actions,",
        len(result["changes"]),
        "reviews",
        file=sys.stderr,
    )
    return outputs


if __name__ == "__main__":
    request = Path(sys.argv[1])
    output = run(json.loads(request.read_bytes()), request.parent)
    Path(sys.argv[2]).write_text(
        json.dumps(output, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()),
        encoding="utf-8",
    )
