import hashlib
from functools import lru_cache

from .profile import D, corpus, profile
from .syntax_graph import edges, read, root


@lru_cache(50)
def txt(w, d):
    z = read(D / "raw/front/preset" / f"{w}.json")["text"]
    tab = read(root(w, d) / "sound/03" / w / "3.json.gz")["table"]
    assert (
        tab["text"] == hashlib.sha256(z.encode()).hexdigest()
        and tab["pcm"] == hashlib.sha256(pcm(w)).hexdigest()
    )
    return (z, set(map(int, tab["turn"])), set(tab["split"]))


def cues(w, d, t):
    text, turn, split = txt(w, d)
    out = []
    left_index = stop = 0
    for i, r, a, e, b in t:
        assert (
            i == left_index < r
            and stop <= a < e
            and (max(500, profile(w).ms_per_char * (r - i)) <= e - a <= 7000)
            and (not b or i < b < r)
        )
        v = [text[left_index:b], text[b:r]] if b else [text[left_index:r]]
        if b in turn:
            v = [("- " if not z.startswith("- ") else "") + z for z in v]
        assert all(z.strip() and len(z) <= int(d.split("x")[0]) for z in v)
        assert not (set(range(i + 1, r)) & turn) - {b}
        out.append([a, e, v])
        left_index = r
        stop = e
    assert left_index == len(text) and turn | split <= edges(t) and (stop <= len(pcm(w)) // 32)
    return out


def pcm(w):
    import wave

    with wave.open(str(D / "raw/front/speech" / corpus[w]["alias"] / "voice.wav")) as f:
        return f.readframes(f.getnframes())
