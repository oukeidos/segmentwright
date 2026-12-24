import hashlib
from functools import lru_cache

from .profile import D, corpus, manifest, profile
from .syntax_graph import edges, read, root


@lru_cache(50)
def txt(w, d):
    z = read(D / "raw/front/preset" / f"{w}.json")["text"]
    tab = read(root(w, d) / "sound/03" / w / "3.json.gz")["table"]
    assert tab["text"] == hashlib.sha256(z.encode()).hexdigest()
    assert tab["pcm"] == recording(w)[0]
    return (z, set(map(int, tab["turn"])), set(tab["split"]))


def cues(w, d, t):
    text, turn, split = txt(w, d)
    layout = profile(w)
    out = []
    left_index = stop = 0
    for i, r, a, e, b in t:
        assert (
            i == left_index < r
            and stop <= a < e
            and (max(layout.min_ms, layout.ms_per_char * (r - i)) <= e - a <= layout.max_ms)
            and (not b or (layout.max_lines == 2 and i < b < r))
        )
        v = [text[left_index:b], text[b:r]] if b else [text[left_index:r]]
        if b in turn:
            v = [("- " if not z.startswith("- ") else "") + z for z in v]
        assert all(z.strip() and len(z) <= int(d.split("x")[0]) for z in v)
        assert not (set(range(i + 1, r)) & turn) - {b}
        out.append([a, e, v])
        left_index = r
        stop = e
    assert left_index == len(text) and turn | split <= edges(t) and (stop <= recording(w)[1])
    return out


@lru_cache(50)
def recording(w):
    if "recordings" in manifest:
        return manifest["recordings"][w]
    import wave

    with wave.open(str(D / "raw/front/speech" / corpus[w]["alias"] / "voice.wav")) as f:
        pcm = f.readframes(f.getnframes())
    return hashlib.sha256(pcm).hexdigest(), len(pcm) // 32
