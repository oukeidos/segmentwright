import gzip
import pickle
import time
from collections import defaultdict
from itertools import pairwise

from . import speech as sound
from .display_source import read, sha, src


def anchors(x, r):
    if r["ambiguous"] or not r["indices"]:
        return False
    points = {i for i in r["indices"] if any((a < r["b"] and b > r["a"] for a, b in x.voice[i]))}
    return any(i + 1 in points for i in points)


def locate(x, left_index, r, note):
    if not anchors(x, left_index) or not anchors(x, r):
        return "no-anchors"
    a, b = (left_index["b"], r["a"])
    i, j = (max(left_index["indices"]) + 1, min(r["indices"]))
    note.update(ms=[a, b], between=[i, j])
    if a > b or i > j:
        return "overlap"
    if any(i <= p <= j for p in x.turns | x.same20 | x.split21):
        return "protected"
    options = []
    for p in range(i, j + 1):
        if p not in x.legal:
            continue
        u, v = x.bounds(p)
        if None in (u, v) or u > v or max(abs(u - a), abs(v - b)) >= 480:
            continue
        if x.scores.get(p, {}).get("inside", 1):
            continue
        if any(
            q < p and x.raw["turns"][str(q)][1] > u or (q > p and x.raw["turns"][str(q)][0] < v)
            for q in x.turns
        ):
            continue
        if "moss" in x.join.get(p, ()):
            continue
        options.append((p, x.Z[p]["q"]))
    note.update(options=options)
    if not options:
        return "timing-or-word"
    quiet = [p for p, q in options if q > 0]
    eligible = quiet or [p for p, q in options]
    if len(eligible) != 1:
        return "tied"
    p = eligible[0]
    note.update(p=p, edge=x.bounds(p))
    return "different" if left_index["speaker"] != r["speaker"] else "same"


def decide(x):
    by = defaultdict(list)
    for r in x.obs.values():
        if r["src"] == "moss":
            by[r["window"]].append(r)
    rows = []
    for w, chain in sorted(by.items()):
        chain.sort(key=lambda r: int(r["id"].split(".")[1]))
        for left_index, r in pairwise(chain):
            assert left_index["window"] == r["window"] == w
            note = dict(pair=[left_index["id"], r["id"]])
            rows.append(note)
            if not left_index["speaker"] or not r["speaker"]:
                note["status"] = "unknown"
                continue
            if int(left_index["id"].split(".")[1]) + 1 != int(r["id"].split(".")[1]):
                note["status"] = "missing"
                continue
            note["change"] = left_index["speaker"] != r["speaker"]
            note["status"] = locate(x, left_index, r, note)
    proposed = {r["p"] for r in rows if r["status"] == "different"}
    rejected = {r["p"] for r in rows if r["status"] == "same"}
    for p, q in pairwise(sorted(proposed | x.split21)):
        if x.bounds(p)[1] > x.bounds(q)[0]:
            rejected.update((p, q))
    missing = {
        p for p in proposed - rejected if x.Z[p]["q"] <= 0 and (x.scores[p].get("L") or 0) <= 0
    }
    return (
        proposed - rejected - missing,
        dict(
            unsupported=sorted(missing),
            windows=len(by),
            segments=sum(map(len, by.values())),
            pairs=rows,
            conflict=sorted(proposed & rejected),
        ),
    )


def prepare(w, d):
    root = src(w) / "sound/03" / w
    q = read(root / "log.json.gz")
    diag = []
    for k in range(3):
        rec = read(root / f"{k + 1}.json.gz")
        f = root / f"{k + 1}.bin.gz"
        assert sha(f) == rec["snapshot"]
        x = pickle.loads(gzip.decompress(f.read_bytes()))
        assert sound.stamp(sound.table(x)) == sound.stamp(rec["table"])
        assert (
            0 <= rec["spent"] <= (x.D + 29999) // 30000 * (2 << k)
            and sound.stamp(q["logs"][: rec["spent"]]) == rec["request_hash"]
        )
        t = time.perf_counter()
        add, note = decide(x)
        note.update(scan_ms=(time.perf_counter() - t) * 1000, added=sorted(add), stage=k + 1)
        if add:
            x.split21 = x.split21 | add
            sound.enforce(x, k)
            sound.s.stage(x, k)
        table = sound.table(x)
        for key in ("text", "pcm", "positions", "T", "voice", "turn", "same", "pairs"):
            assert sound.stamp(rec["table"][key]) == sound.stamp(table[key])
        out = d / "sound/03" / w
        decision = dict(rec["decision"], unmarked31=sorted(add))
        owner = sound.stamp([table, decision])
        sound.store(
            out / f"{k + 1}.json.gz",
            dict(
                rec,
                table=table,
                owner=owner,
                decision=decision,
                snapshot=sound.save_x(out / f"{k + 1}.bin.gz", x),
            ),
        )
        diag.append(note)
    return diag
