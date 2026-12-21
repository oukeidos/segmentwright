"""Offline PCM16 and Japanese transcript features. No transcript generation."""

import gc
import json
import sys
from contextlib import ExitStack

import numpy as np
import torch
from scipy.fft import irfft, rfft
from scipy.signal import lfilter
from torchaudio.functional import forced_align, merge_tokens
from transformers import (
    AutoModelForAudioFrameClassification,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
)

from segmentwright.aligners.cohere_mapping import cohere_bounds
from segmentwright.vad.firered import FireRedVadBackend

from .decoder import vad_mask
from .features import digest
from .worker_io import child, request, response, text_features


def metrics(tokens, vad, p):
    # active speech in gaps (including leading and trailing) and in stretched tokens
    n = len(vad)
    start, end = (
        np.rint(np.array([[s, e] for _, _, s, e, _ in tokens]).T * 100).astype(int).clip(0, n)
    )
    mid = (start + end) // 2
    cum = np.r_[0, vad.cumsum()]
    masses = np.r_[cum[start], cum[-1]] - np.r_[0, cum[end]]
    dur = end - start
    active = cum[end] - cum[start]
    support = np.r_[0, (vad | (p >= 0.35)).cumsum()]
    weak = np.mean(support[(mid + 26).clip(max=n)] == support[(mid - 25).clip(min=0)])
    # highest text density across >=100 timed chars, shortest interval containing 80%
    chars = np.repeat(mid, [j - i for i, j, *_ in tokens])
    window = int(np.ceil(0.8 * len(chars))) - 1
    span = float((chars[window:] - chars[: len(chars) - window]).min() / n)
    burst = float((chars[99:] - chars[:-99]).min(initial=n * 10) / 100)
    signals = dict(
        gap=masses.max() >= 600,
        stretch=(dur.max() >= 1000 or active.max() >= 400),
        weak=weak >= 0.08,
        compression=(span < 0.5 or burst < 10),
    )
    return dict(
        flags=[k for k, v in signals.items() if v],
        gap_vad_ms=int(masses.max() * 10),
        token_ms=int(dur.max() * 10),
        token_vad_ms=int(active.max() * 10),
        weak=float(weak),
        span80=span,
        span100_s=burst if len(chars) >= 100 else None,
    )


def solve(logits, labels, blank):
    # Treat each consecutive run of the same label as one class. Different
    # occurrences elsewhere get distinct classes to keep their runs separate.
    run = np.r_[0, np.cumsum(np.diff(labels) != 0)]
    ids = np.r_[np.array(labels)[np.r_[True, np.diff(labels) != 0]], blank]
    z = logits[:, ids].contiguous()
    path, scores = forced_align(z[None], torch.tensor(run[None]), blank=len(ids) - 1)
    merged = merge_tokens(path[0], scores[0], blank=len(ids) - 1)
    assert [t.token for t in merged] == run.tolist()
    return [(t.start, t.end) for t in merged]


def features(x):
    z = lfilter([1, -1], [1, -0.975], x).astype("f")
    f = np.lib.stride_tricks.sliding_window_view(np.pad(z, (320, 320)), 640)[::160]
    amp = np.log(np.maximum(1e-6, (f * f).mean(1))) * 0.5
    w = f * np.hanning(640).astype("f")
    spec = rfft(w, 1280, axis=1)
    p = spec.real**2 + spec.imag**2
    ac = irfft(p, axis=1)[:, :260]
    ac /= ac[:, 0:1] + 1e-9
    local = (ac[:, 1:-1] >= ac[:, :-2]) & (ac[:, 1:-1] > ac[:, 2:])
    corr = ac[:, 39:247] * local[:, 38:246]
    val = corr.max(1)
    lag = (corr >= np.maximum(0.23, val[:, None] * 0.88)).argmax(1) + 39
    voiced = (val > 0.28) & (amp > np.percentile(amp, 85) - 3.0)
    pitch = np.log2(16000 / lag)
    center = np.median(pitch[voiced]) if np.any(voiced) else 7.0
    f0 = np.where(voiced, (pitch - center) * 12, 0)
    p /= p.sum(1, keepdims=True) + 1e-9
    bright = p[:, 240:].sum(1)
    centroid = (p * np.linspace(0, 1, p.shape[1], dtype="f")).sum(1)
    flat = np.exp(np.log(1e-9 + p).mean(1)) * p.shape[1]
    flux = np.r_[0, np.abs(np.diff(p, axis=0)).sum(1)]
    return np.column_stack(
        [f0, voiced, val, amp - np.median(amp), bright, centroid, flat, flux]
    ).astype("f")


def realign(proc, text, mask, logits, tokens):
    words, labels, _ = proc._alignment_targets(text, "ja")
    blank = proc.alignment_tokenizer.convert_tokens_to_ids(proc.word_start_token)
    lengths = mask.sum(-1).tolist()
    counts = [-(-v // proc.subsampling_factor) for v in lengths]
    classes, inv = np.unique(labels + [blank], return_inverse=True)
    z = torch.cat(
        [
            logits.word_timestamp_logits[i, :n, :][:, classes.tolist()].float()
            for i, n in enumerate(counts)
        ]
    ).cpu()
    spans = solve(z, inv[:-1], inv[-1])
    spec = proc._spectrogram_spans(spans, lengths, counts)
    timed, error = proc._time_words(words, spec, list(range(len(counts))), logits, mask)
    if error:
        raise ValueError(error)
    out = []
    for (word, s, e), (i, j, _, _, w) in zip(timed, tokens, strict=True):
        assert w == word and s < e
        out.append([i, j, round(s, 2), round(e, 2), w])
    return out


class Frontend:
    def __init__(
        self, stack: ExitStack, model_dir, cohere_dir, nemotron_dir, vad_dir, ginza_python
    ):
        torch.manual_seed(1216)
        self.vad = FireRedVadBackend(model_dir=vad_dir, device="cpu")._load()
        self.proc = AutoProcessor.from_pretrained(str(nemotron_dir), local_files_only=True)
        self.diar = (
            AutoModelForAudioFrameClassification.from_pretrained(
                str(nemotron_dir), local_files_only=True
            )
            .eval()
            .cuda()
        )
        self.cp = AutoProcessor.from_pretrained(str(cohere_dir), local_files_only=True)
        # Alignment needs the encoder and both alignment heads. The separate
        # transcription worker still uses the full model for generation.
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(cohere_dir), local_files_only=True, dtype=torch.bfloat16
        ).eval()
        self.model.model.encoder.cuda()
        self.model.alignment_head.cuda()
        self.parser = stack.enter_context(child(ginza_python, "syntax_worker.py", cpu=True))
        self.model_dir = model_dir
        self.text_worker = None

    def release_audio(self):
        # All audio results have crossed to NumPy. Drop cyclic module references
        # before returning cached CUDA blocks to the other process.
        self.model = self.diar = None
        gc.collect()
        torch.cuda.empty_cache()

    def start_text(self, stack):
        if self.text_worker is None:
            self.text_worker = stack.enter_context(
                child(sys.executable, "text_worker.py", self.model_dir, progress=True)
            )

    def speaker(self, pairs):
        return text_features(self.text_worker, pairs)["scores"].tolist()

    def parse(self, text):
        request(self.parser, text)
        line = response(self.parser, "GiNZA").readline()
        if not line:
            raise RuntimeError("GiNZA worker exited")
        return dict(sha=digest(text), tokens=json.loads(line))

    def align(self, x, text, vad, p):
        # Reuse the original alignment head for flagged chunks.
        batch = self.cp.apply_transcription_request(
            x, language="ja", transcript_mode="verbatim"
        ).to("cuda", dtype=self.model.dtype)
        f, mask = batch["input_features"], batch["attention_mask"]
        enc = self.model.model.encoder(f, attention_mask=mask, output_hidden_states=True)
        logits = self.model.get_alignment_logits(enc, f, mask)
        timing = self.cp.align_word_timestamps(
            text,
            logits,
            mask,
            language="ja",
            audio_chunk_index=batch["audio_chunk_index"],
        )
        if timing["unaligned_words"]:
            raise ValueError("unaligned words")
        words = [(v["text"], *v["timestamp"]) for v in timing["chunks"]]
        bounds = cohere_bounds(self.cp, text, "ja", words)
        tokens = [
            [i, j, float(s), float(e), w] for (i, j), (w, s, e) in zip(bounds, words, strict=True)
        ]
        if not tokens or not all(
            0 <= i < j <= len(text) and 0 <= s < e <= len(x) / 16000 + 0.2
            for i, j, s, e, _ in tokens
        ):
            raise ValueError("Invalid or empty Japanese CTC token alignment")
        flags = metrics(tokens, vad, p.astype("f").max(1))["flags"]
        if flags:
            tokens = realign(self.cp, text, mask, logits, tokens)
        return dict(sha=digest(text), tokens=tokens)

    def hidden(self, x):
        n = (len(x) + 1279) // 1280
        padded = np.pad(x, (25600, 350000))
        blocks = [padded[i * 1280 : i * 1280 + 320000] for i in range(0, n, 210)]
        a = self.cp.feature_extractor(
            blocks, sampling_rate=16000, padding=True, return_tensors="pt"
        ).to("cuda", dtype=self.model.dtype)
        encoder = self.model.model.encoder
        layers = encoder.layers
        try:
            encoder.layers = layers[:24]
            enc = encoder(
                a["input_features"],
                attention_mask=a["attention_mask"],
                output_hidden_states=True,
            )
            h = enc.hidden_states[24]
        finally:
            encoder.layers = layers
        assert h.shape == ((n + 209) // 210, 251, 1280)
        return h[:, 20:230].reshape(-1, 1280)[:n].half().cpu().numpy()

    @torch.inference_mode()
    def encode(self, pcm, text):
        data = dict(text=text, samples=len(pcm), syntax=self.parse(text))
        x = pcm.astype("f") / 32768
        result, pr = self.vad.detect(pcm)
        data["speech"] = [[float(a), float(b)] for a, b in result["timestamps"] if b > a]
        wave = features(x)
        data["wave"] = np.column_stack(
            [wave, np.pad(pr.cpu().numpy(), (1, 5), mode="edge")[: len(wave)]]
        ).astype("f2")
        p = (
            self.diar(**self.proc(x, sampling_rate=16000).to("cuda"))
            .logits[0]
            .sigmoid()
            .half()
            .cpu()
            .numpy()
        )
        assert p.shape[1] == 8 and abs(len(p) - len(x) / 160) < 3
        data["p"] = p
        data["acoustic"] = self.align(x, text, vad_mask(data["speech"], len(p)).astype(bool), p)
        if len(text) > 1:
            data["co"] = self.hidden(x)
        # Only CPU arrays escape. Different clip lengths otherwise leave large
        # unused CUDA blocks between requests.
        torch.cuda.empty_cache()
        return data

    def complete(self, data):
        data.update(text_features(self.text_worker, data["text"]))
        return data
