"""Offline Japanese cue generation. Construct only in a dedicated audio worker."""

import sys
import unicodedata
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .decoder import Decoder, cue, finish

__all__ = ["IntegratedEngine", "finish"]


class IntegratedEngine:
    """Prepare acoustic inputs and decode each draft in source order."""

    def __init__(
        self,
        model_dir: Path,
        cohere_dir: Path,
        nemotron_dir: Path,
        vad_dir: Path,
        ginza_python: Path,
        cohere_lib: Path,
    ):
        self.paths = (model_dir, cohere_dir, nemotron_dir, vad_dir, ginza_python)
        self.cohere_lib = cohere_lib
        self.stack = ExitStack()

    def __enter__(self):
        # Load the host NumPy / Numba / torch stack before prepending the isolated
        # audio dependencies. The text worker loads a different Transformers build.
        with ExitStack() as stack:
            if self.cohere_lib:
                entry = str(self.cohere_lib)
                sys.path.insert(0, entry)
                stack.callback(sys.path.remove, entry)
            from .frontend import Frontend

            self.front = Frontend(stack, *self.paths)
            self.decoder = Decoder(self.paths[0])
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        self.stack.close()
        self.decoder = self.front = None

    def predict(self, pcm, text, *, capture=None):
        """Return PCM-relative draft cues. Call finish on the ordered media before export."""
        return self.draft(self.prepare_audio(pcm, text), capture=capture)

    def prepare_audio(self, pcm, text):
        if pcm.ndim != 1 or pcm.dtype != np.int16 or len(pcm) < 8000:
            raise ValueError("Expected at least 500 ms of 16 kHz mono int16 PCM")
        if not text.strip() or "\n" in text or "\r" in text:
            raise ValueError("Expected one nonempty line")
        data = dict(text=text, samples=len(pcm))
        if any(c.isalnum() for c in unicodedata.normalize("NFKC", text)):
            data.update(self.front.encode(pcm, text))
        return data

    def start_drafts(self):
        """Finish the audio pass before opening the independent text runtime."""
        self.front.release_audio()
        self.front.start_text(self.stack)

    def draft(self, data, *, capture=None):
        text, limit = data["text"], data["samples"] // 16
        # Pure punctuation has no lexical CTC target. Preserve it without inferring
        # a speaker turn, and flag the time explicitly for review.
        if not any(c.isalnum() for c in unicodedata.normalize("NFKC", text)):
            return punctuation_only(text, limit)

        if len(text) == 1:
            if capture is not None:
                capture(data)
            # No internal character boundary. Use all timed pieces of this
            # character in case the tokenizer expanded a compatibility form.
            tokens = data["acoustic"]["tokens"]
            start, end = round(tokens[0][2] * 1000), round(tokens[-1][3] * 1000)
            rows = [[0, 1, 0, start, end]]
            return dict(
                cuts=[], lines=[], F4=rows, cues=[cue(text, *rows[0])], fallback=False, limit=limit
            )
        self.front.start_text(self.stack)
        return self.decoder.predict(self.front.complete(data), self.front.speaker, capture=capture)


def punctuation_only(text, limit):
    """Conservative display for a stand-alone non-speech mark without timed tokens."""
    rows, cues, cuts, lines = [], [], [], []
    start = 0
    for i in range(0, len(text), 32):
        j = min(i + 32, len(text))
        wrap = i + 16 if j - i > 16 else 0
        if i:
            cuts.append(i)
        if wrap:
            lines.append(wrap)
        end = start + max(500, ((j - i) * 1000 + 13) // 14)
        if end > limit:
            raise ValueError("Not enough audio for punctuation at 14 CPS and 500 ms minimum")
        row = [i, j, wrap, start, end]
        rows.append(row)
        cues.append(dict(cue(text, *row), timing_warning="no_lexical_target"))
        start = end
    return dict(cuts=cuts, lines=lines, F4=rows, cues=cues, fallback=True, limit=limit)
