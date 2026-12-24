import shutil

from . import signals as stack6
from .inputs import get, put
from .observations import gz, readgz
from .phrase_input import orig, stem
from .timeline_files import guard, out, root, trace, units


def correct(k, a):
    guard(k)
    v = readgz(units(k, a))
    tr = readgz(trace(k, a))
    t = get(orig(k))["text"]
    T = v["times"]
    pos = [i for i, c in enumerate(t) if stack6.norm(c)]
    assert all((T[left_index][1] <= T[r][0] for left_index, r in zip(pos, pos[1:], strict=False)))
    delta = []
    for left_index, r in zip([-1] + pos, pos + [len(t)], strict=False):
        if r == left_index + 1:
            continue
        low = T[left_index][1] if left_index >= 0 else 0
        high = T[r][0] if r < len(t) else v["timeline"]["spans"][-1]["edge_ms"][1]
        for i in range(left_index + 1, r):
            x, y = T[i]
            a1 = max(low, min(high, x))
            b1 = max(a1, min(high, y))
            if [x, y] != [a1, b1]:
                assert not stack6.norm(t[i]) and x <= y
                if x != y:
                    b1 = a1
                delta.append((i, [x, y], [a1, b1]))
                T[i] = [a1, b1]
            low = b1
    assert all((u[1] <= z[0] for u, z in zip(T, T[1:], strict=False)))
    links = {}
    for q in tr["active"]:
        for i in range(*q["range"]):
            if str(i) not in tr["shift"]:
                assert not stack6.norm(t[i])
                links[str(i)] = q["id"]
    if not delta and (not links):
        return False
    backup = root(k) / "preflight-punctuation" / a
    assert not (backup / (k + ".json.gz")).exists()
    backup.mkdir(parents=True, exist_ok=True)
    for f in [units, trace]:
        src = f(k, a)
        shutil.copyfile(src, backup / (f.__name__ + "-" + src.name))
    if out(k, a).exists():
        shutil.move(str(out(k, a)), str(backup / stem(k)))
    tr["punctuation_projection"] = delta
    tr["alias_owners"] = links
    tr["shift"].update(links)
    gz(units(k, a), v)
    gz(trace(k, a), tr)
    put(backup / (k + ".json"), dict(projection=delta, links=links))
    return True
