"""Read the single language profile of this isolated worker job."""

import json
from pathlib import Path

from ...subtitle_spec import Layout, resolve_spec

D = Path.cwd()


def read(path):
    return json.loads(path.read_bytes())


manifest = read(D / "chunks.json")
layout = (
    Layout(**manifest["layout"]) if "layout" in manifest else resolve_spec(manifest["language"])
)
