def coincide(x, q, i):
    return i is not None and any((a < q["b"] and q["a"] < b for a, b in x.voice[i]))
