"""Isolated ModernBERT worker using Transformers 4 for text and speaker scores."""

import io
import json
import math
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from transformers import AutoConfig, AutoModel


def clean(text, strip):
    t = unicodedata.normalize("NFKC", text)
    if strip:
        t = "".join(c for c in t if c.isalnum() or c in "ー々")
    return t or "あ"


def encode(tokenizer, text):
    q = tokenizer.encode(text)
    offsets = q.offsets
    out = [[] for _ in text]
    for i, (a, b) in enumerate(offsets):
        for j in range(a, b):
            out[j].append(i)
    if not all(out):
        raise ValueError("ModernBERT omitted a source character")
    p = [(s[0], s[-1], j - offsets[s[0]][0], offsets[s[-1]][1] - j - 1) for j, s in enumerate(out)]
    return q.ids, p


def windows(tokenizer, k, text):
    n = len(text)
    count = max(1, math.ceil((n - 96) / 256))
    starts = np.round(np.linspace(0, max(0, n - 352), count)).astype(int).tolist()
    ends = [min(n, x + 352) for x in starts]
    edges = [1, *[(a + b) // 2 for a, b in zip(ends, starts[1:], strict=False)], n]
    out = []
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        ids, p = encode(tokenizer, text[a:b])
        use = np.arange(edges[i], edges[i + 1])
        pairs = [
            (p[j - 1 - a][1], p[j - a][0], min(7, p[j - 1 - a][3]), min(7, p[j - a][2]))
            for j in use
        ]
        assert len(pairs) and all(left_id > 0 and r < len(ids) - 1 for left_id, r, _, _ in pairs)
        out.append((k, ids, use, np.array(pairs)))
    assert np.array_equal(np.concatenate([z[2] for z in out]), np.arange(1, n))
    return out


def pack(samples):
    maxlen = max(len(v[1]) for v in samples)
    ids = np.full((len(samples), maxlen), 3, np.int64)
    masks = np.zeros_like(ids)
    pos = []
    for i, (_, t, ix, pairs) in enumerate(samples):
        ids[i, : len(t)] = t
        masks[i, : len(t)] = 1
        pos.append(np.column_stack([np.full(len(ix), i), pairs]))
    return tuple(torch.as_tensor(v, device="cuda") for v in (ids, masks, np.concatenate(pos)))


class Model(nn.Module):
    def __init__(self, folder, task):
        super().__init__()
        self.body = AutoModel.from_config(AutoConfig.from_pretrained(folder, local_files_only=True))
        dim = self.body.config.hidden_size
        self.offset = nn.Embedding(8, 8)
        outputs = {"direct": 3, "lang": 4, "C5": 3, "speaker": 2}
        self.out = nn.Sequential(
            nn.Linear(2 * dim + 16, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, outputs[task]),
        )
        self.load_state_dict(load_file(folder / f"{task}.safetensors"))

    def forward(self, ids, mask, index):
        h = self.body(input_ids=ids, attention_mask=mask).last_hidden_state
        i, left_id, r, a, b = index.unbind(1)
        x = torch.cat([h[i, left_id], h[i, r], self.offset(a), self.offset(b)], dim=-1)
        return self.out(x).float(), x


class TextModels:
    def __init__(self, folder, progress=None):
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.models = {}
        tasks = ("speaker", "direct", "lang", "C5")
        if progress:
            print("ja-progress text", 0, len(tasks), file=progress, flush=True)
        for task in tasks:
            self.models[task] = Model(folder, task).eval().cuda()
            if progress:
                print("ja-progress text", len(self.models), len(tasks), file=progress, flush=True)

    @torch.inference_mode()
    def scores(self, text):
        if isinstance(text, list):
            return self.speaker(text)
        inputs = windows(self.tokenizer, 0, text)
        data = {}
        for task in ("direct", "lang", "C5"):
            ctx = []
            outputs = []
            for i in range(0, len(inputs), 8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z, x = self.models[task](*pack(inputs[i : i + 8]))
                    outputs.append(z.softmax(1).cpu().numpy())
                if task == "C5":
                    ctx.append(x)
            data[task] = np.pad(np.concatenate(outputs), ((1, 1), (0, 0)))
            if ctx:
                data["c5"] = np.pad(torch.cat(ctx).half().cpu().numpy(), ((1, 1), (0, 0)))
        return data

    def speaker(self, pairs):
        samples = []
        for j, row in enumerate(pairs):
            u, v = [clean(row[t], True) for t in ("u", "v")]
            k, ids, ix, indices = windows(self.tokenizer, j, u + v)[0]
            p = len(u) - 1
            samples.append((k, ids, ix[p : p + 1], indices[p : p + 1]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = [
                float(v)
                for i in range(0, len(samples), 64)
                for v in self.models["speaker"](*pack(samples[i : i + 64]))[0]
                .softmax(-1)[:, 1]
                .cpu()
                .numpy()
            ]
        return {"scores": np.array(scores)}


def main():
    torch.set_num_threads(1)
    if len(sys.argv) > 2:
        with os.fdopen(int(sys.argv[2]), "w") as progress:
            models = TextModels(Path(sys.argv[1]), progress)
    else:
        models = TextModels(Path(sys.argv[1]))
    print("ready", flush=True)
    for row in sys.stdin:
        data = models.scores(json.loads(row))
        buf = io.BytesIO()
        np.savez(buf, **data)
        sys.stdout.buffer.write(buf.tell().to_bytes(8, "little"))
        sys.stdout.buffer.write(buf.getvalue())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
