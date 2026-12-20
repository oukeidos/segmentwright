"""Audit the timing, text and display decisions of an integrated run without echoing text."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from segmentwright.resegmentation.integrated.refinement import review
from segmentwright.resegmentation.ja_runtime import display_rows
from segmentwright.srt import SrtCue, format_srt


def stages(chunk):
    edits = chunk["edits"]
    paths = {
        "O": edits["original"],
        "F": edits["proposed"],
        "K": edits["verified"],
    }
    final = [
        [*clock, int(cue["display_marker"])]
        for clock, cue in zip(chunk["clock"], chunk["cues"], strict=True)
    ]
    if "reviewed" not in edits:
        return dict(paths, H=final)
    splits = {(i, p, j) for i, p, j, result in edits["replies"] if result == "split"}
    expected = []
    for i, j, p, _, _, marked in edits["reviewed"]:
        if (i, p, j) in splits and marked and i < p < j:
            expected.extend([[i, p, 0, 0], [p, j, 0, 0]])
            splits.remove((i, p, j))
        else:
            expected.append([i, j, p, marked])
    if splits or expected != [[i, j, p, m] for i, j, p, _, _, m in final]:
        raise ValueError("Reply decisions do not match final layout")
    return dict(paths, H=edits["reviewed"], J2=final)


def warnings(chunk, paths):
    """Heuristics only. A bad alignment may itself explain a loss or a lead."""
    e = chunk["edits"]
    tokens = [r + [None] for r in e["tokens"]]
    data = {0: dict(vad=e["speech"], tokens=tokens)}

    def early(rows):
        result = set()
        for i, j, _, start, *_ in rows:
            first = next((a for lft, r, a, *_ in tokens if i <= lft and r <= j), None)
            if first is not None and first - start >= 600:
                result.add(i)
        return result

    loss = {}
    leads = {}
    for stage, rows in paths.items():
        loss[stage] = {tuple(v[1:3]) for v in review(data, {0: paths["O"]}, {0: rows})}
        leads[stage] = early(rows)
    return loss, leads


def inspect(chunks, speakers, srt, transcripts, markers=True):
    if [c["chunk_id"] for c in chunks] != [c["chunk_id"] for c in transcripts]:
        raise ValueError("Different transcript chunk order")
    counters, trace, rendered = Counter(), {}, []
    end = 0
    for chunk, src in zip(chunks, transcripts, strict=True):
        original = "".join(src["lines"])
        if original != "".join("".join(c["lines"]) for c in chunk["cues"]):
            raise ValueError("Source text mismatch")
        if not chunk["clock"] and not chunk["cues"]:
            continue
        key = chunk["chunk_id"]
        if key in trace:
            raise ValueError("Duplicate chunk")
        offset = chunk["offset_ms"]
        text = "".join("".join(c["lines"]) for c in chunk["cues"])
        rows = display_rows(chunk, text)
        paths = stages(chunk)
        trace[key] = dict(text=hashlib.sha256(text.encode()).hexdigest(), off=offset, **paths)
        loss, leads = warnings(chunk, paths)
        counters["characters"] += len(text)
        counters["checks"] += len(chunk["edits"]["checked"])
        counters["actions"] += len(chunk["edits"]["kanaria"])
        counters["reviews"] += len(chunk["edits"]["review"])
        for name, path in paths.items():
            counters[name] += len(path)
            counters[name + "_marked"] += sum(r[-1] for r in path)
            counters[name + "_loss"] += len(loss[name])
            counters[name + "_new_lead"] += len(leads[name] - leads["O"])
        counters["H_vs_K_new_lead"] += len(leads["H"] - leads["K"])
        counters["H_vs_K_new_loss"] += len(loss["H"] - loss["K"])
        if "J2" in paths:
            counters["reply_checks"] += len(chunk["edits"]["replies"])
            counters["reply_splits"] += len(paths["J2"]) - len(paths["H"])
            counters["J2_vs_H_new_lead"] += len(leads["J2"] - leads["H"])
            counters["J2_vs_H_new_loss"] += len(loss["J2"] - loss["H"])
        for (line, a, b), item in zip(rows, chunk["cues"], strict=True):
            start = offset + a
            if start < end:
                raise ValueError("Overlapping clips")
            end = offset + b
            idx = len(rendered)
            record = speakers[idx]
            if [idx + 1, key, start, end, item["lines"], item["display_marker"]] != [
                record[k]
                for k in ("index", "chunk_id", "start_ms", "end_ms", "lines", "display_marker")
            ]:
                raise ValueError(f"Sidecar differs at cue {idx + 1}")
            cue = SrtCue(start / 1000, end / 1000, line)
            if markers and item["display_marker"]:
                cue = cue.with_speaker_markers(2, False)
            rendered.append(cue)
    if len(rendered) != len(speakers) or format_srt(rendered, preserve_spaces=True) != srt:
        raise ValueError("SRT or sidecar does not match final timeline")
    return counters, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("integrated", type=Path)
    parser.add_argument("srt", type=Path)
    parser.add_argument("--no-speaker-markers", action="store_true")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    counters, trace = inspect(
        json.loads(args.integrated.read_bytes())["chunks"],
        json.loads(args.srt.with_suffix(".speakers.json").read_bytes())["cues"],
        args.srt.read_text(encoding="utf-8"),
        json.loads(args.integrated.with_name("transcripts.json").read_bytes())["chunks"],
        not args.no_speaker_markers,
    )
    if args.trace:
        with args.trace.open("x", encoding="utf-8") as f:
            json.dump(trace, f)
    print(json.dumps(counters, sort_keys=True))
