"""Granite context decoding and conservative speech-gap proposals."""

import difflib
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCTC, AutoProcessor
from worker_beam import decode
from worker_units import units_from_ids

# Import only the standard-library helper, then restore the isolated model path.
if __package__:
    from ...worker_progress import emit
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from worker_progress import emit
    finally:
        sys.path.pop(0)


def clean(s):
    return re.sub(r"\s+", "", s)


def retry_units(ids, decode, lang, offset):
    # Collapse equal frames before removing blanks to preserve blank-separated repeats.
    tokens = []
    for i, t in enumerate(ids):
        if i and t == ids[i - 1]:
            if t:
                tokens[-1]["end"] = i + 1
        elif t:
            tokens.append({"id": t, "start": i, "end": i + 1})
    full = decode([t["id"] for t in tokens])
    units = []
    last = 0
    pending = 0
    for j in range(1, len(tokens) + 1):
        prefix = decode([t["id"] for t in tokens[:j]])
        if "\ufffd" in prefix or not full.startswith(prefix):
            continue
        if len(prefix) > last:
            units.append(
                {
                    "text": prefix[last:],
                    "lo": last,
                    "hi": len(prefix),
                    "start": offset + tokens[pending]["start"] * 0.08,
                    "end": offset + tokens[j - 1]["end"] * 0.08,
                }
            )
            last = len(prefix)
            pending = j
    if last != len(full) or "\ufffd" in full:
        return full, [], "invalid_unicode"
    if lang == "en":
        words = []
        for m in re.finditer(r"\S+", full):
            touched = [u for u in units if u["lo"] < m.end() and u["hi"] > m.start()]
            if touched:
                words.append(
                    {
                        "text": m.group(),
                        "start": touched[0]["start"],
                        "end": touched[-1]["end"],
                    }
                )
        units = words
    return full, units, None


def decode_core(audio, sr, proc, model, a, b, context):
    left, right = max(0, a - context * sr), min(len(audio), b + context * sr)
    with torch.inference_mode():
        batch = proc(
            [audio[left:right]],
            sampling_rate=sr,
            device="cuda",
            return_tensors="pt",
        ).to("cuda", dtype=torch.float32)
        result = model.generate(**batch, return_dict_in_generate=True)
        valid = int(
            model._get_output_attention_mask(
                batch["attention_mask"], target_length=result.logits.shape[1]
            )[0].sum()
        )
        start = (a - left + 639) // 1280
        end = (b - left + 639) // 1280 if b < len(audio) else valid
        logits = result.logits[0, start:end]
        lp = logits.log_softmax(-1)
        values, indices = lp.topk(20, dim=-1)
        blank = lp[:, 0].cpu().numpy()
        ids = logits.argmax(-1).tolist()
    beam_ids, _ = decode(indices.cpu().numpy(), values.cpu().numpy(), blank)
    text = proc.tokenizer.decode(list(beam_ids), skip_special_tokens=True, group_tokens=False)
    return text, ids


def run(job):
    torch.set_num_threads(4)
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise RuntimeError("The granite preset requires CUDA.")
    audio, sr = sf.read(job["audio"], dtype="float32")
    if sr != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Expected finite, nonempty mono 16 kHz audio.")
    proc = AutoProcessor.from_pretrained(job["models"]["granite"]["path"], local_files_only=True)
    model = (
        AutoModelForCTC.from_pretrained(
            job["models"]["granite"]["path"], local_files_only=True, dtype=torch.float32
        )
        .to("cuda")
        .eval()
    )
    chunks, candidates = [], []
    started = time.monotonic()
    for i, (a, b) in enumerate(job["bounds"]):
        emit("start", i + 1, len(job["bounds"]))
        text, ids = decode_core(audio, sr, proc, model, a, b, 10)
        greedy, units, error = units_from_ids(
            ids,
            lambda ts: proc.tokenizer.decode(ts, skip_special_tokens=True, group_tokens=False),
            job["language"],
            a / sr,
        )
        chunks.append(
            {
                "id": f"chunk_{i + 1}",
                "start": a / sr,
                "end": b / sr,
                "text": text,
                "source": "local",
            }
        )
        emit("decoded", i + 1, len(job["bounds"]))
        occupied = np.zeros(len(ids), dtype=bool)
        for u in units:
            for ua, ub in u["lexical_support"]:
                lo = round((ua - a / sr) / 0.08)
                hi = round((ub - a / sr) / 0.08)
                occupied[max(0, lo - 2) : min(len(ids), hi + 2)] = True
        if error:
            continue
        blocks = difflib.SequenceMatcher(None, greedy, text, autojunk=False).get_matching_blocks()
        for va, vb in job["speech"]:
            lo = max(0, math.ceil((max(a / sr, va) - a / sr) / 0.08))
            hi = min(len(ids), math.floor((min(b / sr, vb) - a / sr) / 0.08))
            t = lo
            while t < hi:
                if occupied[t]:
                    t += 1
                    continue
                first = t
                while t < hi and not occupied[t]:
                    t += 1
                if (t - first) * 0.08 < 1:
                    continue
                prefix = proc.tokenizer.decode(ids[:first], skip_special_tokens=True)
                pos = len(prefix)
                mapped = {
                    blk.b + pos - blk.a
                    for blk in blocks
                    if blk.size and blk.a <= pos <= blk.a + blk.size
                }
                idx = next(iter(mapped)) if len(mapped) == 1 and greedy.startswith(prefix) else None
                if idx is not None:
                    anchor = text[max(0, idx - 8) : idx + 8]
                    if not anchor or text.count(anchor) != 1:
                        idx = None
                candidates.append(
                    {
                        "id": len(candidates),
                        "chunk_index": i,
                        "start_sample": a + first * 1280,
                        "end_sample": a + t * 1280,
                        "insert_at": idx,
                        "left": text[max(0, idx - 40) : idx] if idx is not None else "",
                        "right": text[idx : idx + 40] if idx is not None else "",
                    }
                )
        print(f"Granite chunk {i + 1}: {a / sr:.2f}-{b / sr:.2f}s", flush=True)
    lang = job["language"]
    edits = {}
    audit = []
    for index, c in enumerate(candidates, 1):
        emit("gap", index, len(candidates))
        reason = None
        selected = []
        full = ""
        start = c["start_sample"] / sr
        end = c["end_sample"] / sr
        if c["insert_at"] is None:
            reason = "ambiguous_anchor"
        else:
            core = max(4, end - start)
            middle = (start + end) / 2
            left = max(0, round((middle - core / 2 - 2.56) * sr))
            right = min(len(audio), round((middle + core / 2 + 2.56) * sr))
            with torch.inference_mode():
                batch = proc(
                    [audio[left:right]],
                    sampling_rate=sr,
                    device="cuda",
                    return_tensors="pt",
                ).to("cuda", dtype=torch.float32)
                result = model.generate(**batch, return_dict_in_generate=True)
                n = int(
                    model._get_output_attention_mask(
                        batch["attention_mask"], target_length=result.logits.shape[1]
                    )[0].sum()
                )
                logits = result.logits[0, :n].clone()
                times = left / sr + (torch.arange(n, device="cuda") + 0.5) * 0.08
                mask = (times >= start) & (times < end)
                logits[mask, 0] -= 1
                ids = logits.argmax(-1).tolist()
            full, units, reason = retry_units(
                ids,
                lambda t: proc.tokenizer.decode(t, skip_special_tokens=True, group_tokens=False),
                lang,
                left / sr,
            )
            selected = [u for u in units if start <= (u["start"] + u["end"]) / 2 < end]
            # Never trim inside a complete unit. Remove only whole duplicated units at borders.
            while (
                selected
                and clean(selected[0]["text"])
                and clean(c["left"]).endswith(clean(selected[0]["text"]))
            ):
                selected.pop(0)
            while (
                selected
                and clean(selected[-1]["text"])
                and clean(c["right"]).startswith(clean(selected[-1]["text"]))
            ):
                selected.pop()
            text = (" " if lang == "en" else "").join(u["text"] for u in selected).strip()
            s = clean(text)
            if not reason:
                if not any(unicodedata.category(ch)[0] in "LN" for ch in s):
                    reason = "empty"
                elif s in clean(c["left"] + c["right"]):
                    reason = "duplicate"
                elif (
                    lang == "en"
                    and c["left"]
                    and c["right"]
                    and c["left"][-1].isalnum()
                    and c["right"][0].isalnum()
                ):
                    reason = "midword_anchor"
                elif any(
                    s[:k] == clean(c["left"])[-k:] or s[-k:] == clean(c["right"])[:k]
                    for k in range(
                        2,
                        min(len(s), len(clean(c["left"])), len(clean(c["right"]))) + 1,
                    )
                ):
                    reason = "partial_boundary_overlap"
        text = (" " if lang == "en" else "").join(u["text"] for u in selected).strip()
        if not reason:
            edits.setdefault(c["chunk_index"], []).append((c["insert_at"], c["id"], text))
        audit.append(
            dict(
                kind="gap",
                id=c["id"],
                chunk_index=c["chunk_index"],
                accepted=reason is None,
                reason=reason,
                text=text,
            )
        )
    for i, chunk in enumerate(chunks):
        for pos, _idx, text in sorted(edits.get(i, []), reverse=True):
            chunk["text"] = chunk["text"][:pos] + "\n" + text + "\n" + chunk["text"][pos:]
    gap_counts = Counter(candidate["chunk_index"] for candidate in candidates)
    for i, chunk in enumerate(chunks):
        if any(ch.isalnum() for ch in chunk["text"]):
            continue
        if not any(start < chunk["end"] and end > chunk["start"] for start, end in job["speech"]):
            continue
        a, b = job["bounds"][i]
        emit("retry", i + 1, len(job["bounds"]))
        retry, _ = decode_core(audio, sr, proc, model, a, b, 0)
        accepted = gap_counts[i] >= 2 and sum(ch.isalnum() for ch in retry) >= 6
        if accepted:
            chunk["text"] = retry
        audit.append(
            dict(
                kind="empty_chunk", chunk_index=i, gaps=gap_counts[i], accepted=accepted, text=retry
            )
        )
    return {"chunks": chunks, "audit": audit, "seconds": time.monotonic() - started}


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text())
    result = run(job)
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False))
