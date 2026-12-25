"""Build provider jobs through Segmentwright's transcription-only CLI."""

from segmentwright.asr import job_for
from segmentwright.cli import build_config, build_parser


def transcription_job(source, output, asr, *flags, language="ja"):
    args = build_parser().parse_args(
        [
            str(source),
            str(output),
            "--transcribe-only",
            "--asr",
            asr,
            "--language",
            language,
            *flags,
        ]
    )
    return job_for(build_config(args))
