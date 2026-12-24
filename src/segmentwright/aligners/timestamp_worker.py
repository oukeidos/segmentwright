"""Isolated inference worker for timestamp models with independent dependencies."""

import difflib
import json
import os
import sys
import traceback
import unicodedata
from pathlib import Path

import soundfile as sf
import torch
from boundary_repair import repair_boundary
from cohere_mapping import CohereMappingError, cohere_bounds

# The optional aligner interpreter need not have Segmentwright installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from segmentwright.languages import LANGUAGES
finally:
    sys.path.pop(0)


def segments(lines, lang):
    if LANGUAGES[lang].spaced:
        return [w for line in lines for w in line.split()]
    if lang != "ja":
        import regex

        return [unit for line in lines for unit in regex.findall(r"\X", line) if unit.strip()]
    import fugashi

    tag = fugashi.Tagger()
    return [t.surface for line in lines for t in tag(line)]


def norm(s):
    return "".join(x for x in unicodedata.normalize("NFKC", s).casefold() if x.isalnum())


def project(lines, words):
    """Map matched characters back to their original timed units in source order."""
    source = "".join(map(norm, lines))
    chars = []
    owners = []
    for index, (w, _, _) in enumerate(words):
        s = norm(w)
        chars.extend(s)
        owners.extend([index] * len(s))
    string = "".join(chars)
    lookup = {}
    for i, j, n in difflib.SequenceMatcher(
        None, source, string, autojunk=False
    ).get_matching_blocks():
        lookup.update((i + k, j + k) for k in range(n))
    pos = 0
    spans = []
    groups = []
    for line in lines:
        n = len(norm(line))
        indices = [lookup[k] for k in range(pos, pos + n) if k in lookup]
        coverage = len(indices) / max(1, n)
        matched = dict.fromkeys(owners[i] for i in indices)
        group = [words[i] for i in matched] if coverage >= 0.8 else []
        groups.append(group)
        spans.append([group[0][1], group[-1][2]] if group else [None, None])
        pos += n
    return spans, groups


class Cohere:
    def __init__(self, path, device):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.device = device
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                path, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32
            )
            .to(device)
            .eval()
        )

    def batch(self, x, lang):
        return self.proc.apply_transcription_request(
            x, language=lang, transcript_mode="verbatim"
        ).to(self.device, dtype=self.model.dtype)

    def decode(self, x, lang):
        return self.proc.decode(
            self.model.generate(**self.batch(x, lang), do_sample=False),
            skip_special_tokens=True,
        )[0]

    def align(self, x, lines, lang, offset):
        batch = self.batch(x, lang)
        f, mask = batch["input_features"], batch["attention_mask"]
        enc = self.model.model.encoder(f, attention_mask=mask, output_hidden_states=True)
        logits = self.model.get_alignment_logits(enc, f, mask)
        text = " ".join(lines)
        result = self.proc.align_word_timestamps(
            text,
            logits,
            mask,
            language=lang,
            audio_chunk_index=batch["audio_chunk_index"],
        )
        words = [
            (w["text"], w["timestamp"][0] + offset, w["timestamp"][1] + offset)
            for w in result["chunks"]
        ]
        bounds = cohere_bounds(self.proc, text, lang, words, spaced=LANGUAGES[lang].spaced)
        spans = []
        groups = []
        pos = 0
        for line in lines:
            group = [
                word
                for (a, b), word in zip(bounds, words, strict=True)
                if a < pos + len(line) and b > pos
            ]
            groups.append(group)
            spans.append(
                [min(w[1] for w in group), max(w[2] for w in group)] if group else [None, None]
            )
            pos += len(line) + 1
        return spans, words, groups


class Nemotron:
    def __init__(self, path, device):
        from nemotron_fa_ultra import NemotronForcedAligner

        self.tag = None
        self.model = NemotronForcedAligner.from_pretrained(
            path,
            device=device,
        )

    def decode(self, x, lang):
        logp, _ = self.model._encode(x, False)
        ids = logp.argmax(-1).unique_consecutive().tolist()
        return self.model.sp.decode([i for i in ids if i != self.model.blank])

    def align(self, x, lines, lang, offset):
        if lang == "ja" and self.tag is None:
            import fugashi

            self.tag = fugashi.Tagger()
        words = [w for w in segments(lines, lang) if norm(w)]
        inputs = [
            (
                "".join(t.feature.pron or t.surface for t in self.tag(w))
                if lang == "ja" and self.model.sp.unk_id() in self.model.sp.encode(w)
                else w
            )
            for w in words
        ]
        pred = self.model.align(x, inputs)
        units = [
            (w, r.start_time + offset, r.end_time + offset)
            for w, r in zip(words, pred, strict=True)
        ]
        spans, groups = project(lines, units)
        return spans, units, groups


def expand(records, speech, engine, audio, sr, lang, window):
    # Exclusive VAD islands between cues. No subtitle or ASR label enters this gate.
    for i in range(1, len(records) - 1):
        row = records[i]
        for side in (0, 1):
            if row["raw"][side] != row["inward"][side]:
                continue
            neighbor = records[i + 2 * side - 1]
            a, b = (
                (row["inward"][1], neighbor["inward"][0])
                if side
                else (neighbor["inward"][1], row["inward"][0])
            )
            if b - a < 1:
                continue
            islands = [(lo, hi) for lo, hi in speech if lo >= a and hi <= b and hi - lo >= 0.12]
            if not islands:
                continue
            lo, hi = islands[0 if side else -1]
            if (hi - a if side else b - lo) < 1:
                continue
            words = [norm(w) for w in segments([row["line"]], lang) if norm(w)]
            check = dict(side=side, island=[lo, hi], accepted=False)
            row["checks"].append(check)
            texts = [
                norm(
                    engine.decode(
                        audio[round(max(a, lo - pad) * sr) : round(min(b, hi + pad) * sr)],
                        lang,
                    )
                )
                for pad in (0.12, 0.35)
            ]
            check["heard"] = texts
            # Exact complete prefix/suffix on both crops; ignore text shared with the neighbor.
            edges = {"".join(words[-k:] if side else words[:k]) for k in range(1, len(words) + 1)}
            if texts[0] != texts[1] or texts[0] not in edges or texts[0] in norm(neighbor["line"]):
                continue
            pair = [row, neighbor] if side else [neighbor, row]
            left, right = window(
                pair[0]["inward"][0] - 0.5,
                pair[1]["inward"][1] + 0.5,
                [v["line"] for v in pair],
            )
            if None in left + right or left[1] > right[0] + 0.001:
                continue
            t = left[1] if side else right[0]
            adjacent = right if side else left
            if max(abs(p - q) for p, q in zip(adjacent, neighbor["inward"], strict=False)) > 0.4:
                continue
            if not (
                a <= t <= b and lo - 0.16 <= t <= hi + 0.16 and abs(t - row["inward"][side]) >= 1
            ):
                continue
            row["new"][side] = t
            check["accepted"] = True
    for left, right in zip(records, records[1:], strict=False):
        if left["new"][1] > right["new"][0]:
            left["new"][1] = left["inward"][1]
            right["new"][0] = right["inward"][0]


@torch.inference_mode()
def process(engine, request):
    lang = request["language"]
    offset = request["offset"]
    audio, sr = sf.read(request["path"], dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        raise ValueError("Expected 16 kHz mono alignment chunk")
    lines = request["lines"]
    repair = request["repair"]
    speech = request["speech"]
    pauses = [(a[1], b[0]) for a, b in zip(speech, speech[1:], strict=False)]

    def window(a, b, lines):
        start = max(0, round(a * sr))
        return engine.align(audio[start : round(b * sr)], lines, lang, start / sr)[0]

    try:
        spans, units, groups = engine.align(audio, lines, lang, 0)
    except CohereMappingError as exc:
        # A token can include the space before its word. Locate its last character.
        pos = 0
        for i, line in enumerate(lines):
            if pos < exc.end <= pos + len(line):
                return {"error": str(exc), "indices": [i]}
            pos += len(line) + 1
        raise
    missing = [i for i, span in enumerate(spans) if None in span]
    if missing:
        return {"error": "Missing alignment timestamps", "indices": missing}
    records = []
    for i, (line, raw) in enumerate(zip(lines, spans, strict=True)):
        tokens = [(a, b) for w, a, b in units if a >= raw[0] - 1e-6 and b <= raw[1] + 1e-6]
        inward = repair_boundary(lines, i, spans, tokens, pauses, window) if repair else list(raw)
        records.append(dict(line=line, raw=raw, inward=inward, new=inward.copy(), checks=[]))

    if repair:
        expand(records, speech, engine, audio, sr, lang, window)
    for r, group in zip(records, groups, strict=True):
        # Keep the primary alignment even when repair moves the subtitle edges.
        r["token_spans"] = [
            dict(token=w, start_sec=a + offset, end_sec=b + offset, score=None) for w, a, b in group
        ]
        for key in ("raw", "inward", "new"):
            r[key] = [t + offset for t in r[key]]
        for check in r["checks"]:
            check["island"] = [t + offset for t in check["island"]]
    return records


def main():
    out = sys.stdout
    sys.stdout = sys.stderr
    backend, model, device = sys.argv[1:]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.environ.get("SEGMENTWRIGHT_" + backend.upper() + "_MODEL", model)
    engine = (Cohere if backend == "cohere" else Nemotron)(path, device)
    print("ready", file=out, flush=True)
    for line in sys.stdin:
        try:
            reply = process(engine, json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            reply = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        print(json.dumps(reply, ensure_ascii=False), file=out, flush=True)


if __name__ == "__main__":
    main()
