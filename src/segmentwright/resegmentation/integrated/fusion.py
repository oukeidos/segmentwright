"""Fusion model combining slot-sorted speech frames, Cohere states and ModernBERT features."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import times


def slots_order(frames, edges):
    # Total activity over the complete 2x640 ms window. Resolve exact ties by
    # the sequence, never by column id (unless the whole sequences are equal).
    p = frames[:, :8].astype("d")
    prefix = np.pad(np.pad(p, ((64, 64), (0, 0)), mode="edge").cumsum(0), ((1, 0), (0, 0)))
    left, right = edges.T.clip(0, len(p))
    score = prefix[left + 64] - prefix[left] + prefix[right + 128] - prefix[right + 64]
    rank = np.argsort(-score, axis=1)
    tied = (np.diff(np.take_along_axis(score, rank, 1), axis=1) == 0).any(1)
    tied |= (edges < 0).any(1) | (edges > len(p)).any(1)
    for j in np.flatnonzero(tied):
        left_frame, r = edges[j]
        z = p[np.r_[left_frame - 64 : left_frame, r : r + 64].clip(0, len(p) - 1)]
        rank[j] = np.lexsort(np.vstack([-z[::-1], -z.sum(0)]))
    return rank.astype("uint8")


def gather_idx(rows, off, rate, shift):
    half = 64 // rate
    left_frame, r, low, high = rows.unbind(1)
    ix = torch.cat(
        [
            ((left_frame + shift) // rate)[:, None] + off[:half],
            ((r + shift) // rate)[:, None] + off[half:],
        ],
        dim=1,
    )
    return ix.clamp(min=0).minimum(high[:, None] - low[:, None] - 1) + low[:, None]


class ClipBank:
    def __init__(self, r, s, mask, mat, mean, scale, device):
        edges = np.column_stack(times(r)).astype("i")
        wave = s["wave"]
        frames = np.column_stack(
            [
                np.column_stack([s["p"], mask])[np.arange(len(wave)).clip(max=len(mask) - 1)],
                wave,
            ]
        ).astype("f2")

        def tensor(a):
            return torch.as_tensor(a, device=device)

        self.x = tensor(((mat - mean) / scale).clip(-8, 8))
        self.frames = tensor(frames)
        self.hidden = tensor(s["co"])
        self.c5 = tensor(s["c5"])
        self.ranks = tensor(slots_order(frames, edges))
        self.index = {}
        self.offset = {}
        for rate, n in [(1, len(frames)), (8, len(self.hidden))]:
            self.index[rate] = tensor(
                np.column_stack([edges, np.broadcast_to([0, n], edges.shape)])
            )
            self.offset[rate] = torch.arange(-64 // rate, 64 // rate, device=device)

    def indices(self, ids, rate, shift):
        return gather_idx(self.index[rate][ids], self.offset[rate], rate, shift)

    def window(self, ids, shift):
        x = self.frames[self.indices(ids, 1, shift)]
        rank = self.ranks[ids].long()
        slots = x[:, :, :8].gather(2, rank[:, None].expand(-1, 128, -1))
        return slots, x[:, :, 8:]


def block(a, b, bias=True):
    return nn.Sequential(nn.Linear(a, b, bias=bias), nn.LayerNorm(b), nn.GELU())


class Softline(nn.Module):
    def __init__(self):
        super().__init__()
        self.summary = block(92, 64)
        self.c5 = block(1040, 32, bias=False)
        self.frame = block(18 * 8, 32, bias=False)
        self.audio = block(16 * 64, 64, bias=False)
        self.combine = nn.Sequential(block(160, 96), nn.Dropout(0.15))
        self.head = nn.Linear(96, 3)
        self.weak = nn.Linear(96, 5)
        self.adjust = nn.Linear(4, 6)
        self.projection = nn.Parameter(torch.empty(1280, 32))
        self.register_buffer("scales", torch.empty(10))

    def forward(self, bank, ids):
        summary = self.summary(bank.x[ids])
        ctx = self.c5(F.layer_norm(bank.c5[ids].float(), (1040,)))
        slots, wave = bank.window(ids, 0)
        raw = torch.cat([slots.float() * 2, wave.float() * self.scales], 2)
        frame = self.frame(raw.reshape(len(ids), 16, -1))
        source = bank.hidden[bank.indices(ids, 8, 0)].float()
        hidden = F.layer_norm(source, (1280,)) @ self.projection
        audio = self.audio(torch.cat([frame, hidden], 2).flatten(1))
        hid = self.combine(torch.cat([summary, ctx, audio], 1))
        logits = self.head(hid)
        aux = self.weak(hid)
        adj = self.adjust(aux[:, :4].sigmoid()).reshape(-1, 2, 3)
        z = F.log_softmax(logits[:, None, :] + adj, dim=2)
        end = aux[:, 4]
        return torch.logaddexp(
            z[:, 0] - F.softplus(end[:, None]),
            z[:, 1] - F.softplus(-end[:, None]),
        )
