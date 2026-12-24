"""Kanaria v1.0 CPU inference. Only the isolated interpreter loads ML libraries."""

import json
import sys
import time
import wave
from pathlib import Path

# Import only the standard-library helper, then restore the isolated model path.
if __package__:
    from ...worker_progress import emit
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from worker_progress import emit
    finally:
        sys.path.pop(0)

SAMPLE_RATE = 16_000
MAX_SAMPLES = 60 * SAMPLE_RATE
MIN_SAMPLES = 9 * 160  # Minimum encoder input is nine 10 ms feature frames.


def validate_bounds(bounds, samples):
    if not bounds or samples <= 0:
        raise ValueError("Kanaria requires nonempty audio")
    cursor = 0
    for pair in bounds:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Invalid Kanaria sample bounds")
        start, end = pair
        if type(start) is not int or type(end) is not int:
            raise ValueError("Kanaria requires integer sample indices")
        if start != cursor or end > samples or not 0 < end - start <= MAX_SAMPLES:
            raise ValueError("Kanaria requires contiguous chunks of at most 60 seconds")
        cursor = end
    if cursor != samples:
        raise ValueError("Kanaria plan does not cover the full recording")


def read_chunks(path, bounds):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (
            SAMPLE_RATE,
            1,
            2,
        ):
            raise ValueError("Expected mono 16 kHz PCM16 audio")
        validate_bounds(bounds, source.getnframes())
        for start, end in bounds:
            pcm = source.readframes(end - start)
            if len(pcm) != 2 * (end - start):
                raise ValueError("Incomplete Kanaria audio")
            yield pcm


class Recognizer:
    def __init__(self, directory, *, encoder_threads=4):
        import onnxruntime as ort

        def session(name, threads):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            return ort.InferenceSession(
                str(directory / name), sess_options=opts, providers=["CPUExecutionProvider"]
            )

        self.encoder = session("encoder.q8.onnx", encoder_threads)
        self.decoder = session("decoder.onnx", 1)
        self.joiner = session("joiner.onnx", 1)
        self.tokens = {}
        for line in (directory / "tokens.txt").read_text(encoding="utf-8").splitlines():
            piece, index = line.rsplit(" ", 1)
            self.tokens[int(index)] = piece

    @staticmethod
    def features(pcm):
        import kaldi_native_fbank as knf
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) < MIN_SAMPLES:
            samples = np.pad(samples, (0, MIN_SAMPLES - len(samples)))
        opts = knf.FbankOptions()
        frame = opts.frame_opts
        frame.samp_freq = SAMPLE_RATE
        frame.frame_length_ms = 25
        frame.frame_shift_ms = 10
        frame.dither = 0
        frame.snip_edges = False
        frame.window_type = "povey"
        frame.preemph_coeff = 0.97
        opts.mel_opts.num_bins = 80
        opts.mel_opts.low_freq = 20
        opts.mel_opts.high_freq = 7600
        bank = knf.OnlineFbank(opts)
        bank.accept_waveform(SAMPLE_RATE, samples.tolist())
        bank.input_finished()
        return np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])

    def transcribe(self, pcm):
        import numpy as np

        features = self.features(pcm)
        frames, lengths = self.encoder.run(
            ["encoder_out", "encoder_out_lens"],
            {"x": features[None], "x_lens": np.asarray([len(features)], dtype=np.int64)},
        )
        # Each chunk starts with padding and blank. Emit at most once per frame.
        context = np.array([[-1, 0]], dtype=np.int64)
        state = self.decoder.run(["decoder_out"], {"y": context})[0]
        pieces = []
        for frame in frames[0, : int(lengths[0])]:
            scores = self.joiner.run(["logit"], {"encoder_out": frame[None], "decoder_out": state})[
                0
            ]
            symbol = int(scores.argmax())
            if symbol:
                pieces.append(self.tokens[symbol])
                context[0] = (context[0, 1], symbol)
                state = self.decoder.run(["decoder_out"], {"y": context})[0]
        return "".join(pieces).replace("▁", " ").strip()


def run(request):
    import onnxruntime as ort

    started = time.monotonic()
    model = Recognizer(Path(request["model_path"]))
    loaded = time.monotonic()
    if request.get("probe"):
        model.transcribe(bytes(2 * SAMPLE_RATE))
        return dict(provider=model.encoder.get_providers(), onnxruntime=ort.__version__)
    if request["language"] != "ja":
        raise ValueError("Kanaria only supports Japanese")
    texts = []
    bounds = request["bounds"]
    for i, pcm in enumerate(read_chunks(request["audio"], bounds), 1):
        emit("start", i, len(bounds))
        texts.append(model.transcribe(pcm))
        emit("decoded", i, len(bounds))
    return dict(
        texts=texts,
        stats=dict(
            onnxruntime=ort.__version__,
            load_sec=loaded - started,
            transcription_sec=time.monotonic() - loaded,
        ),
    )


if __name__ == "__main__":
    result = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
