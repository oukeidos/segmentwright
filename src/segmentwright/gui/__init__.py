"""Optional desktop entry point. CLI use and help do not load Qt."""

import argparse
import sys
from pathlib import Path


def launch(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="segmentwright gui",
        description="Open the desktop subtitle generator. Optionally preselect a media file.",
    )
    parser.add_argument("media", type=Path, nargs="?")
    args = parser.parse_args(argv)
    try:
        from .window import run
    except ImportError as exc:
        print(
            f"Cannot load the desktop app ({exc}). "
            "Install the gui extra or run uv pip install 'PySide6-Essentials>=6.8,<7'.",
            file=sys.stderr,
        )
        return 1
    return run(args.media)
