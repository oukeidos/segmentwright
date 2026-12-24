from pathlib import Path as P


def wav(k):
    return P("speech") / k / "voice.wav"


def pairs(x):
    return zip(x, x[1:], strict=False)


meta = {}
