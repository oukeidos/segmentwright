"""Offline process running inside the pinned Cohere environment."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

# -I isolates the interpreter from user paths, including the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import SAMPLE_RATE, validate_bounds  # noqa: E402
from recovery import LANGUAGES, Transcript, repair  # noqa: E402

# Import only the standard-library helper, then restore the isolated model path.
if __package__:
    from ...worker_progress import emit
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from worker_progress import emit
    finally:
        sys.path.pop(0)


@torch.inference_mode()
def run(request):
    device = request.get("device", "cuda")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported Cohere device: {device}")
    cuda = device == "cuda"
    if cuda and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError("Cohere requires a CUDA GPU with native BF16 support")
    if not cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    model_path = request["model_path"]
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(
            model_path, dtype=torch.bfloat16 if cuda else torch.float32, local_files_only=True
        )
        .eval()
        .to(device)
    )
    probe = request.get("probe", False)
    if probe:
        pcm = np.zeros(SAMPLE_RATE, dtype=np.float32)
        bounds, language, size = [[0, SAMPLE_RATE]], "en", 1
    else:
        pcm, rate = sf.read(request["audio"], dtype="float32")
        if rate != SAMPLE_RATE or pcm.ndim != 1:
            raise ValueError("Expected 16 kHz mono audio")
        bounds, language, size = request["bounds"], request["language"], request["batch_size"]
    validate_bounds(bounds, len(pcm))
    if language not in LANGUAGES or type(size) is not int or size < 1:
        raise ValueError("Invalid Cohere request")

    def decode(indices, retry=False):
        options = dict(repetition_penalty=1.1, no_repeat_ngram_size=4) if retry else {}
        for start in range(0, len(indices), size):
            selected = indices[start : start + size]
            group = [bounds[i] for i in selected]
            if retry:
                for i in selected:
                    emit("retry", i + 1, len(bounds))
            else:
                emit("batch" if len(selected) > 1 else "start", selected[-1] + 1, len(bounds))
            batch = processor.apply_transcription_request(
                [pcm[a:b] for a, b in group], language=language, transcript_mode="verbatim"
            ).to(model.device, dtype=model.dtype)
            result = model.generate(
                **batch, do_sample=False, num_beams=1, return_alignment_logits=True, **options
            )
            texts = processor.decode(result.sequences, skip_special_tokens=True)
            timing = processor.align_word_timestamps(
                texts, result.alignment_logits, batch["attention_mask"], language=language
            )
            for i, text, z, seq in zip(
                selected, texts, timing, result.sequences.tolist(), strict=True
            ):
                yield Transcript(
                    text,
                    model.generation_config.eos_token_id in seq,
                    bool(z["alignment_error"] or z["unaligned_words"]),
                )
                if not retry:
                    emit("decoded", i + 1, len(bounds))
            del result, batch

    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.monotonic()
    rows = list(decode(range(len(bounds))))
    base = time.monotonic()
    result = repair(rows, language, lambda ids: decode(ids, retry=True))
    if cuda:
        torch.cuda.synchronize()
    stats = dict(
        device=device,
        gpu=torch.cuda.get_device_name() if cuda else None,
        torch=torch.__version__,
        transformers=transformers.__version__,
        base_sec=base - start,
        recovery_sec=time.monotonic() - base,
        peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
    )
    return stats if probe else dict(**result, stats=stats)


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text())
    try:
        output = run(job)
    except torch.cuda.OutOfMemoryError:
        if job.get("device") == "cpu":
            sys.exit("Cohere ran out of CPU memory. Reduce --cohere-batch-size or free memory.")
        sys.exit("Cohere ran out of GPU memory. Reduce --cohere-batch-size or free GPU memory.")
    Path(sys.argv[2]).write_text(json.dumps(output, ensure_ascii=False))
