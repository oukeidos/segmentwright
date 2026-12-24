def stage(x, k):
    rec = x.ac[k]
    x.tl = rec["timeline"]
    x.alternatives = rec["alt"]
    return x.ls[k]
