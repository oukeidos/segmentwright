"""Dispatch optional runtime management without loading ML dependencies."""

import argparse
import json
import sys

from .presets import PRESETS, asr_language_hint, asr_languages

LOCAL_PRESETS = sorted(k for k, v in PRESETS.items() if v.output_mode == "local")


def _dispatch(parser: argparse.ArgumentParser, argv: list[str]) -> int:
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), help="Cohere runtime to manage (default: cuda)."
    )
    args = parser.parse_args(argv)
    if args.device and args.preset != "cohere":
        parser.error("--device is only available for the Cohere runtime")
    return manage(args.command, args.preset, parser.prog, device=args.device)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="segmentwright-scribe local")
    parser.add_argument("command", choices=("install", "doctor", "share"))
    parser.add_argument(
        "--preset",
        choices=LOCAL_PRESETS,
        default="granite",
        help="Local preset to manage (default: granite).",
    )
    return _dispatch(parser, argv)


def manage(command: str, preset: str, prog: str, *, device: str | None = None) -> int:
    options = {"device": device} if device else {}
    try:
        if command == "share":
            from .weight_install import share_active

            result = share_active(preset, **options)
        elif preset == "granite":
            from .local.runtime import main as granite_main

            return granite_main([command])
        else:
            if preset == "cohere":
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


def integrated_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="segmentwright models asr")
    parser.add_argument("command", choices=("install", "doctor", "share"))
    parser.add_argument("preset", choices=LOCAL_PRESETS)
    return _dispatch(parser, argv)
