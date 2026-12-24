"""Offline acoustic observations on a part-relative clock, with source text offsets."""

from __future__ import annotations

import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np

from ..aligners.cohere_mapping import cohere_bounds
from ..config import DEFAULT_MAX_CHUNK_SEC
from ..worker_progress import emit

SAMPLE_RATE = 16_000
SAMPLES_PER_MS = SAMPLE_RATE // 1000


def _pcm(path: Path, part: dict, *, verify_only: bool = False) -> np.ndarray | None:
    with wave.open(str(path), "rb") as source:
        if source.getparams()[:3] != (1, 2, SAMPLE_RATE):
            raise ValueError("Expected mono PCM16 at 16 kHz")
        raw = source.readframes(source.getnframes())
    if not raw or len(raw) != part["ms"] * SAMPLES_PER_MS * 2:
        raise ValueError("Audio duration differs from the input manifest")
    if hashlib.sha256(raw).hexdigest() != part["pcm"]:
        raise ValueError("Audio checksum differs from the input manifest")
    if verify_only:
        return None
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def _slices(part: dict, preset: dict):
    """Use known audio spans when available. Never estimate text cuts by length."""
    if preset.get("pcm", part["pcm"]) != part["pcm"]:
        raise ValueError("Transcript belongs to different audio")
    text = preset["text"]
    pieces = preset.get("texts", [text])
    cuts = preset.get("cuts", part.get("cuts"))
    if cuts is None or (pieces == [text] and len(cuts) != 1):
        cuts, pieces = [[0, part["ms"]]], [text]
    cursor = previous = 0
    for piece, (start, end) in zip(pieces, cuts, strict=True):
        if not 0 <= previous <= start < end <= part["ms"]:
            raise ValueError("Invalid transcript time bounds")
        previous = end
        if not piece:
            continue
        offset = text.find(piece, cursor)
        if offset < 0 or text[cursor:offset].strip():
            raise ValueError("Transcript slices differ from the original text")
        yield start, end, offset, piece
        cursor = offset + len(piece)
    if text[cursor:].strip():
        raise ValueError("Missing transcript slice")


def _english_bounds(processor, text, words):
    """Follow the processor's word splitter while retaining original codepoint offsets."""
    from tokenizers import PreTokenizedString, pre_tokenizers

    source = PreTokenizedString(text)
    tokenizer = processor.tokenizer
    source.normalize(tokenizer.backend_tokenizer.normalizer.normalize)
    splitter = pre_tokenizers.Metaspace(
        replacement=processor.word_start_token, prepend_scheme="never", split=True
    )
    splitter.pre_tokenize(source)
    targets = processor._alignment_targets(text, "en")[0]
    bounds = []
    for (piece, (i, j), _), (target, labels) in zip(source.get_splits(), targets, strict=True):
        if not labels:
            continue
        while i < j and text[i].isspace():
            i += 1
        if (
            i == j
            or tokenizer.convert_tokens_to_string([piece]) != target
            or len(bounds) >= len(words)
            or target != words[len(bounds)][0]
        ):
            raise ValueError(f"Cohere word mismatch at offsets {i}:{j}")
        bounds.append((i, j))
    return bounds


def _timestamps(model, processor, samples, text, language):
    """Bound GPU usage to one encoder chunk, then align the entire supplied text."""
    import torch

    batch = processor.apply_transcription_request(
        samples, language=language, transcript_mode="verbatim"
    )
    # Only the encoder and alignment heads move to CUDA. The full model's
    # device may still be CPU. Cohere exposes the two head inputs by index.
    encoder = model.model.encoder
    head = model.config.alignment_head_config
    layers = [head.word_timestamp_layer + 1, head.word_boundary_layer + 1]
    times, edges = [], []
    for row, mask in zip(batch.input_features, batch.attention_mask, strict=True):
        features = row[None].to(encoder.device, dtype=encoder.dtype)
        attention = mask[None].to(encoder.device)
        states = encoder(features, attention_mask=attention, output_hidden_states=layers)
        logits = model.get_alignment_logits(states, features, attention)
        times.append(logits.word_timestamp_logits.cpu())
        edges.append(logits.word_boundary_logits.cpu())
        del states, logits, features, attention
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    scores = CohereAsrV2AlignmentLogits(
        word_timestamp_logits=times[0] if len(times) == 1 else torch.cat(times),
        word_boundary_logits=edges[0] if len(edges) == 1 else torch.cat(edges),
    )
    del times, edges
    result = processor.align_word_timestamps(
        text,
        scores,
        batch.attention_mask,
        language=language,
        audio_chunk_index=batch.audio_chunk_index,
    )
    if result["unaligned_words"]:
        raise ValueError(f"Unaligned Cohere words: {len(result['unaligned_words'])}")
    words = [(item["text"], *item["timestamp"]) for item in result["chunks"]]
    if language == "en":
        bounds = _english_bounds(processor, text, words)
    else:
        bounds = cohere_bounds(processor, text, language, words)
    return zip(bounds, words, strict=True)


def _align(model, processor, samples, part, preset, language):
    rows = []
    for start, end, offset, text in _slices(part, preset):
        audio = samples[start * SAMPLES_PER_MS : end * SAMPLES_PER_MS]
        for (i, j), (token, a, b) in _timestamps(model, processor, audio, text, language):
            first = start + round(a * 1000)
            last = min(end, start + round(b * 1000))
            if not (0 <= i < j <= len(text) and start <= first < last):
                raise ValueError("Cohere alignment outside source bounds")
            rows.append([i + offset, j + offset, first, last, token])
    if not rows and any(c.isalnum() for c in preset["text"]):
        raise ValueError("No timestamps for transcript")
    return rows


def _speaker_frames(model, processor, samples, device="cuda"):
    if len(samples) <= DEFAULT_MAX_CHUNK_SEC * SAMPLE_RATE:
        inputs = processor(samples, sampling_rate=SAMPLE_RATE)
        yield model(**inputs.to(device)).logits
        return
    # Carry speaker identities through long, externally supplied parts. The
    # processor chooses the lookahead, stride and analysis-window overlap.
    frame = 0
    cache = None
    while True:
        start = processor.audio_chunk_start(frame) if frame else 0
        size = (
            processor.num_samples_per_audio_chunk
            if frame
            else processor.num_samples_first_audio_chunk
        )
        last = start + size >= len(samples)
        inputs = processor(
            samples[start : start + size],
            sampling_rate=SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=not frame,
            is_last_audio_chunk=last,
        )
        result = model(**inputs.to(device), speaker_cache=cache)
        yield result.logits
        if last:
            return
        cache = result.speaker_cache
        del result, inputs
        frame += processor.num_mel_frames_per_step


def _activity(model, processor, samples, device="cuda"):
    blocks = [
        scores[0].sigmoid().half().cpu().numpy()
        for scores in _speaker_frames(model, processor, samples, device)
    ]
    activity = np.concatenate(blocks)
    hop = processor.feature_extractor.hop_length
    if (
        activity.ndim != 2
        or activity.shape[1] != 8
        or not np.isfinite(activity).all()
        or abs(len(activity) * hop - len(samples)) > hop * 2
    ):
        raise ValueError("Invalid Nemotron activity dimensions or values")
    return activity


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def run(
    name: str,
    directory: Path,
    root: Path,
    language: str,
    device: str = "cuda",
    batch_size: int | None = None,
):
    import torch
    import transformers

    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported audio device: {device}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Speech analysis requires CUDA")
    if name == "moss":
        from ..resegmentation.moss_worker import MossAnalyzer

        moss = MossAnalyzer(directory, device=device, batch_size=batch_size)
    else:
        processor = transformers.AutoProcessor.from_pretrained(directory, local_files_only=True)
        if name == "cohere":
            model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
                directory,
                local_files_only=True,
                dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            ).eval()
            model.model.encoder.to(device)
            model.alignment_head.to(device)
        elif name == "nemotron":
            model = (
                transformers.AutoModelForAudioFrameClassification.from_pretrained(
                    directory, local_files_only=True, dtype=torch.float32
                )
                .eval()
                .to(device)
            )
        else:
            raise ValueError("Unknown audio worker")

    parts = json.loads((root / "parts.json").read_bytes())
    emit(name, 0, len(parts))
    for index, (key, part) in enumerate(parts.items(), 1):
        if not key.isdecimal() or part["language"] != language:
            raise ValueError("Invalid input part identifier or language")
        source = root / "speech" / key / "voice.wav"
        # MOSS streams overlapping windows from the WAV itself.
        samples = _pcm(source, part, verify_only=name == "moss")
        output = root / "gpu" / key
        output.mkdir(parents=True, exist_ok=True)
        if name == "cohere":
            preset = json.loads((root / "preset" / f"{key}.json").read_bytes())
            tokens = _align(model, processor, samples, part, preset, language)
            _save(output / "S.align", tokens)
        elif name == "nemotron":
            np.save(
                output / "activity.npy",
                _activity(model, processor, samples, device),
                allow_pickle=False,
            )
        else:
            windows = [
                dict(item, j=i, start=item["start_sample"], end=item["end_sample"])
                for i, item in enumerate(moss.analyze(str(source), progress=emit))
            ]
            _save(output / "moss.json", windows)
        emit(name, index, len(parts))


if __name__ == "__main__":
    import torch

    with torch.inference_mode():
        run(
            sys.argv[1],
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            sys.argv[4],
            sys.argv[5],
            int(sys.argv[6]) if sys.argv[6] else None,
        )
