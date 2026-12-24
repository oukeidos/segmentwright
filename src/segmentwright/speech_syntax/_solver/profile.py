"""Read the single language profile of this isolated worker job."""

import json
from pathlib import Path

from ...subtitle_spec import Layout, resolve_spec

D = Path.cwd()


def read(path):
    return json.loads(path.read_bytes())


manifest = read(D / "chunks.json")
corpus = {key: dict(alias=key) for key in manifest["keys"]}
layout = (
    Layout(**manifest["layout"]) if "layout" in manifest else resolve_spec(manifest["language"])
)
primary = layout.widths()[0]
_chunk_layouts = {}


def profile(w):
    return _chunk_layouts.get(w, layout)


def set_reading_time(w, ms_per_char):
    """Only display and syntax workers may relax a chunk's reading budget."""
    if type(ms_per_char) is not int or not 0 < ms_per_char <= layout.ms_per_char:
        raise ValueError("Invalid per-character reading time")
    if layout.strict_cps and ms_per_char != layout.ms_per_char:
        raise ValueError("Strict CPS cannot be relaxed")
    _chunk_layouts[w] = layout._replace(ms_per_char=ms_per_char)
