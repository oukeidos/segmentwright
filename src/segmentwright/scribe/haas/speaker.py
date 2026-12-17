"""Offline Nemotron speaker-turn planning in the pinned Haas environment."""

import json
import sys
from itertools import groupby
from pathlib import Path


def speaker_bounds(probs, samples, gaps, target, maximum):
    import numpy as np

    ordered = np.sort(probs, axis=1)
    first, second = ordered[:, -1], ordered[:, -2]
    confident = (first >= 0.75) & (second < 0.5) & (first - second >= 0.5)
    labels = np.where(confident, probs.argmax(axis=1), -1)
    cuts = [0]
    position = last_end = 0
    previous = None
    for label, frames in groupby(labels):
        length = sum(1 for _ in frames)
        if label >= 0 and length >= 16:
            if previous is not None and previous != label:
                # Midpoint between active runs, at 160 samples per 10 ms frame.
                cuts.append((last_end + position) * 80)
            previous = label
            last_end = position + length
        position += length
    cuts.append(samples)
    bounds = []
    forced = 0
    for start, end in zip(cuts, cuts[1:], strict=False):
        while end - start > maximum:
            candidates = [g for g in gaps if start + min(160000, target) < g <= start + maximum]
            if candidates:
                split = min(candidates, key=lambda g: abs(g - start - target))
            else:
                split = start + maximum
                forced += 1
            bounds.append([start, split])
            start = split
        bounds.append([start, end])
    return {"bounds": bounds, "forced_count": forced}


def plan(job):
    import soundfile as sf
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    audio, rate = sf.read(job["audio"], dtype="float32")
    processor = AutoProcessor.from_pretrained(job["model"], local_files_only=True)
    model = (
        AutoModelForAudioFrameClassification.from_pretrained(job["model"], local_files_only=True)
        .eval()
        .cuda()
    )
    with torch.inference_mode():
        features = processor(audio, sampling_rate=rate, return_tensors="pt").to("cuda")
        probs = model(**features).logits.sigmoid()[0].cpu().numpy()
    if abs(len(probs) * 160 - len(audio)) >= 1600:
        raise ValueError("Speaker activity length does not match audio")
    return speaker_bounds(probs, len(audio), job["gaps"], job["target"], job["maximum"])


if __name__ == "__main__":
    request, result = map(Path, sys.argv[1:])
    result.write_text(json.dumps(plan(json.loads(request.read_text()))))
