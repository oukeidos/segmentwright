"""Cohere worker for overlapping windows, running in the Scribe environment.

One JSON request per line contains [wav_path, [[start_ms, end_ms], ...]].
Each reply contains the transcripts in request order. Keep the model resident
between requests and send all diagnostics to stderr.
"""

from __future__ import annotations

import json
import os
import sys
import wave
from contextlib import redirect_stdout
from itertools import batched
from pathlib import Path

if __package__:
    from ..languages import LANGUAGES, join_text
else:
    # The Scribe interpreter runs this script in isolated mode. Resolve only
    # the standard-library language registry from the installed editor.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from segmentwright.languages import LANGUAGES, join_text
    finally:
        sys.path.pop(0)


def _decode(worker, processor, model, audio, language, retry):
    # Use Scribe's verbatim generation and the same selective retry options.
    options = dict(repetition_penalty=1.1, no_repeat_ngram_size=4) if retry else {}
    with worker.torch.inference_mode():
        batch = processor.apply_transcription_request(
            audio, language=language, transcript_mode="verbatim"
        ).to(model.device, dtype=model.dtype)
        result = model.generate(
            **batch, do_sample=False, num_beams=1, return_alignment_logits=True, **options
        )
        texts = processor.decode(result.sequences, skip_special_tokens=True)
        timing = processor.align_word_timestamps(
            texts, result.alignment_logits, batch["attention_mask"], language=language
        )
        # The processor can split a long request into multiple sequences.
        groups = [[] for _ in audio]
        for (index, _), text, alignment, ids in zip(
            batch["audio_chunk_index"], texts, timing, result.sequences.tolist(), strict=True
        ):
            groups[index].append(
                worker.Transcript(
                    text,
                    model.generation_config.eos_token_id in ids,
                    bool(alignment["alignment_error"] or alignment["unaligned_words"]),
                )
            )
    if not all(groups):
        raise ValueError("Missing Cohere response for a re-listening window")
    return [
        worker.Transcript(
            join_text((part.text for part in group if part.text), language),
            all(part.eos for part in group),
            any(part.timing_error for part in group),
        )
        for group in groups
    ]


def _read(wav, start, end, np):
    wav.setpos(start)
    pcm = wav.readframes(end - start)
    if len(pcm) != (end - start) * 2:
        raise ValueError("Truncated PCM data in re-listening window")
    # The feature extractor needs at least 20 ms of mono PCM16.
    padded = pcm.ljust(320 * 2, b"\0")
    return np.frombuffer(padded, dtype="<i2").astype(np.float32) / 32768.0


def request(worker, processor, model, language, path, cuts, *, batch_size: int = 8) -> list[str]:
    windows = []
    with wave.open(path, "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 16_000):
            raise ValueError("Cohere re-listening requires mono PCM16 at 16 kHz")
        for index, (left, right) in enumerate(cuts):
            if type(left) is not int or type(right) is not int:
                raise ValueError("Expected integer milliseconds")
            start = max(0, left * 16)
            end = min(wav.getnframes(), right * 16)
            if start < end:
                windows.append((start, end, index))

        def decode(indices, retry=False):
            order = list(indices)
            if not retry:
                order.sort(key=lambda i: (windows[i][1] - windows[i][0], windows[i]))
            decoded = {}
            for group in batched(order, batch_size):
                audio = [_read(wav, *windows[i][:2], worker.np) for i in group]
                rows = _decode(worker, processor, model, audio, language, retry)
                decoded.update(zip(group, rows, strict=True))
            return [decoded[i] for i in indices]

        rows = decode(range(len(windows)))
        final = worker.repair(rows, language, lambda ids: decode(ids, retry=True))

    texts = [""] * len(cuts)
    for (_, _, index), text in zip(windows, final["texts"], strict=True):
        texts[index] = text
    if final["recovery"] or final["unresolved"] or len(windows) != len(cuts):
        print(
            json.dumps(
                {
                    "retried": [windows[r["chunk"] - 1][2] for r in final["recovery"]],
                    "unresolved": [windows[n - 1][2] for n in final["unresolved"]],
                    "skipped": len(cuts) - len(windows),
                }
            ),
            file=sys.stderr,
            flush=True,
        )
    return texts


def main() -> None:
    source, model_path, language, device, cap = sys.argv[1:]
    if language not in LANGUAGES:
        raise ValueError("Unsupported Cohere language")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported Cohere device: {device}")
    batch_size = 8 if device == "cuda" else 2
    if cap:
        batch_size = min(batch_size, int(cap))
        if batch_size < 1:
            raise ValueError("Cohere batch size must be a positive integer")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    with redirect_stdout(sys.stderr):
        import worker

        if Path(worker.__file__).resolve() != source / "worker.py":
            raise RuntimeError("Unexpected Scribe worker module")
        torch = worker.torch
        if device == "cuda" and (
            not torch.cuda.is_available()
            or not torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            raise RuntimeError("Cohere requires a CUDA GPU with native BF16 support")
        processor = worker.AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = (
            worker.AutoModelForSpeechSeq2Seq.from_pretrained(
                model_path,
                dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                local_files_only=True,
            )
            .eval()
            .to(device)
        )
    for line in sys.stdin.buffer:
        with redirect_stdout(sys.stderr):
            texts = request(
                worker, processor, model, language, *json.loads(line), batch_size=batch_size
            )
        print(json.dumps(texts), flush=True)


if __name__ == "__main__":
    main()
