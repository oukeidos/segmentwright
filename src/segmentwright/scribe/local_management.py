"""Dispatch optional runtime management without loading ML dependencies."""

import argparse
import json
import sys

from ..model_source import add_model_source, model_source, using_model_source
from .presets import PRESETS, asr_language_hint, asr_languages

LOCAL_PRESETS = sorted(k for k, v in PRESETS.items() if v.output_mode == "local")


def validate_asr_source(preset: str) -> None:
    if model_source() == "modelscope" and preset not in ("cohere", "haas-ja"):
        raise ValueError(
            f"ModelScope has no verified download for {preset}. Use --model-source huggingface."
        )


def integrated_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="segmentwright models asr")
    parser.add_argument("command", choices=("install", "doctor", "share"))
    parser.add_argument("preset", choices=LOCAL_PRESETS)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), help="Cohere runtime to manage (default: cuda)."
    )
    add_model_source(parser)
    args = parser.parse_args(argv)
    if args.device and args.preset != "cohere":
        parser.error("--device is only available for the Cohere runtime")
    if args.command == "install":
        try:
            with using_model_source(args.model_source):
                return manage(args.command, args.preset, parser.prog, device=args.device)
        except ValueError as exc:
            parser.error(str(exc))
    if args.model_source is not None:
        parser.error("--model-source is only available for install")
    return manage(args.command, args.preset, parser.prog, device=args.device)


def manage(command: str, preset: str, prog: str, *, device: str | None = None) -> int:
    if command == "install":
        validate_asr_source(preset)
    options = {"device": device} if device else {}
    try:
        if command == "share":
            from .weight_install import share_active

            result = share_active(preset, **options)
        else:
            if preset == "granite":
                from .local import runtime
            elif preset == "cohere":
                from .cohere import runtime
            elif preset == "kanaria":
                from .kanaria import runtime
            else:
                from .haas import runtime
            action = runtime.install if command == "install" else runtime.doctor
            result = action(**options) or {}
            result.update(languages=asr_languages(preset), language_hint=asr_language_hint(preset))
        print(json.dumps(result, indent=2))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"{prog}: {exc or 'Cancelled.'}", file=sys.stderr)
        return 1
