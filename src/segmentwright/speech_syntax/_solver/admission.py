def admit(path, active, packs):
    pos = {0}
    for j, u in enumerate(path):
        if j not in pos:
            continue
        if u in active:
            pos.add(j + 1)
        for n in range(1, min(3, len(path) - j) + 1):
            if path[j : j + n] in packs:
                pos.add(j + n)
    return len(path) in pos
