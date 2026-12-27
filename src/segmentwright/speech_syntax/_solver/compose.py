"""Commit speaker decisions before parsing and global layout search."""

from ..snapshot_codec import read_worker_snapshot
from . import apply_moves, onsets, pauses, retime, returns, speech
from .coincidence import coincide
from .graph import sha
from .profile import D


def split(x):
    obs = returns.Evidence(x)
    reasons = list(obs.margins())
    wanted = {r["p"] for r in reasons}
    against = set()
    for left, right, before, after in obs.pairs():
        if not all(returns.known(o.get("speaker")) for o in (left, right)):
            continue
        if left["speaker"] == right["speaker"]:
            row = {}
            if obs.locate(left, right, row) == "same":
                against.add(row["p"])
            continue
        p = obs.triad(left, right, before, after)
        if (
            p is not None
            and coincide(x, left, obs.view.before(p))
            and coincide(x, right, obs.view.after(p))
        ):
            reasons.append(dict(kind="return", p=p, uid=[left["id"], right["id"]]))
            wanted.add(p)
    moves = list(returns.moves32(x, reasons))
    approved, aligned = returns.local(x, wanted - against, moves)
    if wanted - set(approved):
        reasons.append(dict(kind="blocked", splits=sorted(wanted - set(approved)), moves=[]))
    return (approved, reasons, aligned)


def _enforce(x, points):
    if points:
        x.split21.update(points)
        speech.enforce(x, 2)
        speech.stage(x, 2)


def prepare(key):
    """Commit the final acoustic state without constructing draft screens."""
    folder = D / "acoustics" / key
    record = speech.read(folder / "meta.json.gz")
    path = folder / "snapshot.bin.gz"
    assert sha(path.read_bytes()) == record["snapshot"]
    x = read_worker_snapshot(path)
    base = record["table"]
    assert speech.stamp(speech.table(x)) == speech.stamp(base)
    add, _ = returns.decide(x)
    _enforce(x, add)
    extra, _, aligned = split(x)
    for movement in aligned:
        retime.apply(x, 2, movement)
    assert not set(extra) & (x.turns | x.split21 | x.same20)
    _enforce(x, extra)
    for move in list(pauses.moves(x)):
        apply_moves.apply(x, move)
    positions = {item["p"] for item in onsets.isolated(x)}
    assert not positions & (x.split21 | x.turns | x.same20)
    _enforce(x, positions)
    table = speech.table(x)
    for field in ("text", "pcm", "positions", "T", "turn", "same", "pairs"):
        assert speech.stamp(base[field]) == speech.stamp(table[field])
    dest = D / "acoustic-state" / key
    snapshot = speech.save_x(dest / "snapshot.bin.gz", x)
    speech.store(dest / "meta.json.gz", dict(table=table, snapshot=snapshot))
