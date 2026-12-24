"""Isolated, offline MOSS inference over one continuous 16 kHz source."""

import json
import re
import sys
import wave
from decimal import Decimal
from pathlib import Path


def starts(samples):
    if samples <= 0:
        return []
    width = 24 * 16000
    if samples <= width:
        return [0]
    positions = list(range(0, samples - width + 1, 12 * 16000))
    extra = samples - positions[-1] - width
    if extra > 0:
        if extra < 16000 and len(positions) > 1:
            positions.pop()
        positions.append(samples - width)
    return positions


def parse(raw, job):
    pat = r"\[(\d+(?:\.\d+)?)\]\[(S\d+)\]((?:(?!\[\d+(?:\.\d+)?\]\[S\d+\]).)*?)\[(\d+(?:\.\d+)?)\]"
    a = job["start_sample"] / 16
    b = job["end_sample"] / 16
    seg = []
    flags = []
    pos = 0
    for m in re.finditer(pat, raw, re.S):
        if raw[pos : m.start()].strip():
            flags.append("unparsed")
        pos = m.end()
        lhs, c, t, h = m.groups()
        lhs, h = (a + float(Decimal(v) * 1000) for v in (lhs, h))
        if not a <= lhs < h <= b or not t.strip():
            flags.append("invalid")
            continue
        seg.append(dict(start_ms=lhs, end_ms=h, channel=c, text=t.strip()))
    if raw[pos:].strip():
        flags.append("unparsed")
    if not seg:
        flags.append("empty")
    return seg, flags


class MossAnalyzer:
    """Load one checkpoint per worker and keep each chunk's context independent."""

    def __init__(self, directory, *, device="cuda", batch_size=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        if device not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported MOSS device: {device}")
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("MOSS batch size must be a positive integer")
        self.device = device
        default_size = 12 if device == "cuda" else 1
        self.batch_size = min(batch_size, default_size) if batch_size is not None else default_size
        if device == "cuda":
            torch.set_num_threads(2)
            torch.manual_seed(3001)
        else:
            torch.random.default_generator.manual_seed(3001)
        hooks = []
        opts = dict(trust_remote_code=True, local_files_only=True)
        processor = AutoProcessor.from_pretrained(str(directory.resolve()), **opts)
        task = next(
            x
            for x in (directory / "README.md").read_text(encoding="utf-8").splitlines()
            if x.startswith("请将音频转写为文本")
        )
        prompt = processor.apply_chat_template(
            [
                dict(
                    role="user",
                    content=[dict(type="audio", audio="audio.wav"), dict(type="text", text=task)],
                )
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        model = (
            AutoModelForCausalLM.from_pretrained(
                str(directory.resolve()), dtype="auto", attn_implementation="sdpa", **opts
            )
            .to(dtype=torch.bfloat16 if device == "cuda" else torch.float32)
            .to(device)
            .eval()
        )
        model.model.whisper_encoder.register_forward_hook(
            lambda m, i, o: hooks.append(i[0].shape[0])
        )
        self.processor = processor
        self.prompt = prompt
        self.model = model
        self.hooks = hooks

    def analyze(self, audio, *, progress=None):
        import numpy as np
        import torch

        with wave.open(audio, "rb") as f, torch.inference_mode():
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Invalid source PCM")
            total = f.getnframes()
            positions = starts(total)
            if progress:
                progress("windows", 0, len(positions))
            for pos in range(0, len(positions), self.batch_size):
                batch = []
                audios = []
                for a in positions[pos : pos + self.batch_size]:
                    f.setpos(a)
                    raw = f.readframes(24 * 16000)
                    arr = np.frombuffer(raw, "<i2").astype("f") / 32768
                    if not len(arr):
                        raise ValueError("Truncated source")
                    batch.append(dict(id=str(a), start_sample=a, end_sample=a + len(arr)))
                    audios.append(arr)
                self.hooks.clear()
                x = self.processor(
                    text=[self.prompt] * len(batch), audio=audios, return_tensors="pt"
                )
                width = x.input_ids.shape[1]
                for i, arr in enumerate(audios):
                    if (x.input_ids[i] == 151671).sum().item() != (len(arr) + 1279) // 1280:
                        raise ValueError("MOSS input length")
                    pad = width - int(x.attention_mask[i].sum())
                    if pad:
                        for key in ("input_ids", "attention_mask"):
                            x[key][i] = x[key][i].roll(pad)
                x = x.to(self.device)
                y = self.model.generate(
                    **x,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=512,
                    pad_token_id=151643,
                    eos_token_id=151645,
                )
                if self.hooks != [len(x.audio_feature_lengths)]:
                    raise RuntimeError("MOSS audio not consumed")
                decoded = y[:, width:].tolist()
                del x, y
                for d, ids in zip(batch, decoded, strict=True):
                    eos = 151645 in ids
                    if eos:
                        ids = ids[: ids.index(151645) + 1]
                    raw = self.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                    seg, flags = parse(raw, d)
                    if not eos:
                        flags.append("limit")
                    yield dict(**d, raw=raw, segments=seg if eos else [], flags=flags, eos=eos)
                if progress:
                    progress("windows", pos + len(batch), len(positions))


def analyze(audio, directory, *, progress=None):
    """The classic Japanese editor passes one continuous recording."""
    yield from MossAnalyzer(directory).analyze(audio, progress=progress)


if __name__ == "__main__":
    if __package__:
        from .ja_progress import emit
    else:
        from ja_progress import emit

    with Path(sys.argv[3]).open("w", encoding="utf-8") as out:
        for window in analyze(sys.argv[1], Path(sys.argv[2]), progress=emit):
            print(json.dumps(window, ensure_ascii=False), file=out, flush=True)
