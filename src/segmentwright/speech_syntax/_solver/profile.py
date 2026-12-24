"""Read the single language profile of this isolated worker job."""

import json
from pathlib import Path
from typing import NamedTuple

from .. import LAYOUTS

D = Path.cwd()


class Layout(NamedTuple):
    standard: int
    ms_per_char: int

    def widths(self):
        return (f"{self.standard}x2",)


def read(path):
    return json.loads(path.read_bytes())


manifest = read(D / "chunks.json")
corpus = {key: dict(alias=key) for key in manifest["keys"]}
layout = Layout(*LAYOUTS[manifest["language"]])
rate = layout.ms_per_char
primary = layout.widths()[0]


def profile(w):
    return layout
