from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .file_output import publish


def require_ffmpeg() -> None:
    for command in ("ffmpeg", "ffprobe"):
        if shutil.which(command) is None:
            raise RuntimeError(f"{command} is required but was not found on PATH")


def _write_wav(output_path: Path, command: list[str]) -> None:
    # FFmpeg's -y truncates the destination, including any hard-linked original.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent, prefix=".segmentwright-") as folder:
        staged = Path(folder) / "audio.wav"
        run_command([*command, str(staged)])
        publish(staged, output_path, overwrite=True)


def normalize_to_wav(input_path: Path, output_path: Path) -> None:
    _write_wav(
        output_path,
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
        ],
    )


def split_wav(input_wav: Path, split_times: list[float], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    # An existing job directory may contain other recordings or stale numbered files.
    # Validate only this invocation's segments before replacing the requested paths.
    with TemporaryDirectory(dir=output_dir, prefix=".segmentwright-") as stage:
        files = _split_wav(input_wav, split_times, Path(stage))
        return [path.replace(output_dir / path.name) for path in files]


def _split_wav(input_wav: Path, split_times: list[float], output_dir: Path) -> list[Path]:
    if not split_times:
        output = output_dir / "audio_000.wav"
        run_command(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(input_wav),
                "-c",
                "copy",
                str(output),
            ]
        )
        return [output]

    formatted = ",".join(f"{time_sec:.6f}" for time_sec in split_times)
    pattern = output_dir / "audio_%03d.wav"
    run_command(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(input_wav),
            "-f",
            "segment",
            "-segment_times",
            formatted,
            "-c",
            "copy",
            "-reset_timestamps",
            "1",
            "-segment_start_number",
            "0",
            str(pattern),
        ]
    )
    # %03d is a minimum width. Lexical sorting places 1000 before 101.
    files = set(output_dir.glob("audio_*.wav"))
    count = len(split_times) + 1
    if len(files) != count:
        raise RuntimeError(f"Chunk/audio count mismatch: chunks={count} audio={len(files)}")
    paths = [output_dir / f"audio_{index:03d}.wav" for index in range(count)]
    for path in paths:
        if path not in files:
            raise RuntimeError(f"Missing audio segment: {path}")
    return paths


def extract_wav_segment(
    input_wav: Path,
    *,
    start_sec: float,
    end_sec: float,
    output_path: Path,
) -> None:
    if end_sec <= start_sec:
        raise ValueError(f"Invalid segment range: {start_sec}..{end_sec}")
    _write_wav(
        output_path,
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{start_sec:.6f}",
            "-to",
            f"{end_sec:.6f}",
            "-i",
            str(input_wav),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
        ],
    )


def probe_duration(path: Path) -> float:
    completed = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    value = completed.stdout.strip()
    if not value or value == "N/A":
        raise RuntimeError(f"Could not probe duration for {path}")
    return float(value)


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        args,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(args)}\n{completed.stderr}"
        )
    return completed
