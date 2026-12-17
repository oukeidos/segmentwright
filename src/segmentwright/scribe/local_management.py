"""Dispatch optional runtime management without loading ML dependencies."""

import argparse
import json
import sys

from .presets import PRESETS

LOCAL_PRESETS = sorted(k for k, v in PRESETS.items() if v.output_mode == "local")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="segmentwright-scribe local")
    parser.add_argument("command", choices=("install", "doctor", "share"))
    parser.add_argument(
        "--preset",
        choices=LOCAL_PRESETS,
        default="granite",
        help="Local preset to manage (default: granite).",
    )
    args = parser.parse_args(argv)
    return manage(args.command, args.preset, parser.prog)


def manage(command: str, preset: str, prog: str) -> int:
    try:
        if command == "share":
            from .weight_install import share_active

            result = share_active(preset)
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
            result = runtime.install() if command == "install" else runtime.doctor()
        print(json.dumps(result, indent=2))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"{prog}: {exc or 'Cancelled.'}", file=sys.stderr)
        return 1


def integrated_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="segmentwright models asr")
    parser.add_argument("command", choices=("install", "doctor", "share"))
    parser.add_argument("preset", choices=LOCAL_PRESETS)
    args = parser.parse_args(argv)
    return manage(args.command, args.preset, parser.prog)
