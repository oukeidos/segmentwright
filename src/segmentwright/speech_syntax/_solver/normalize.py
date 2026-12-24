import unicodedata as ud

import regex as re


def surface(text):
    return [
        [m.end(), 0.5 if ud.east_asian_width(m[0][0]) in ("Na", "H", "N") else 1]
        for m in re.finditer("\\X", text)
    ]


def norm(t):
    return "".join(
        chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c
        for c in ud.normalize("NFKC", t).casefold()
        if c.isalnum()
    )
