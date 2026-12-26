"""Commit speaker decisions before the display graph reads the snapshots."""

from . import acoustics as input41
from . import anchor_state as s
from . import apply as stack32
from . import apply_moves as move33
from . import capacity as display41
from . import coincidence as authority43
from . import display_inputs as engine
from . import display_state as v
from . import onsets as neutral36
from . import pauses as neutral33
from . import priorities as policy43
from . import returns as neutral32
from . import schedule as clock29
from . import snapshots as pl
from .display_inputs import dl, sd
from .profile import manifest, profile, set_reading_time


def split(x):
    obs = neutral32.Evidence(x)
    reasons = list(obs.margins())
    wanted = {r["p"] for r in reasons}
    against = set()
    for left, right, before, after in obs.pairs():
        if not all(neutral32.known(o.get("speaker")) for o in (left, right)):
            continue
        if left["speaker"] == right["speaker"]:
            row = {}
            if obs.locate(left, right, row) == "same":
                against.add(row["p"])
            continue
        p = obs.triad(left, right, before, after)
        if (
            p is not None
            and authority43.coincide(x, left, obs.view.before(p))
            and authority43.coincide(x, right, obs.view.after(p))
        ):
            reasons.append(dict(kind="return", p=p, uid=[left["id"], right["id"]]))
            wanted.add(p)
    moves = list(neutral32.moves32(x, reasons))
    approved, aligned = neutral32.local(x, wanted - against, moves)
    if wanted - set(approved):
        reasons.append(dict(kind="blocked", splits=sorted(wanted - set(approved)), moves=[]))
    return (approved, reasons, aligned)


def sound(w, anchor, d, raw):
    dl.src = lambda key: raw
    log = dl.prepare(w, anchor)
    moves = []
    for k in (1, 2, 3):
        x, rec = pl.snapshot(w, k)
        base = rec["table"]
        dec = rec["decision"]
        if k == 3:
            extra, notes, aligned = split(x)
            for movement in aligned:
                stack32.apply(x, k - 1, movement, "phrase")
            if aligned:
                dec = dict(dec, alignment32=aligned)
            log.append(dict(step=32, extra=extra, notes=notes, aligned=aligned))
            if extra:
                assert not set(extra) & (x.turns | x.split21 | x.same20)
                x.split21.update(extra)
                sd.enforce(x, k - 1)
                sd.s.stage(x, k - 1)
                dec = dict(dec, unmarked32=extra)
            for e in [o for o in move33.opportunities(x) if o["method"] == "terminal"]:
                move33.apply33(x, e)
                moves.append(e)
            if moves:
                dec = dict(dec, align33=moves[0] if len(moves) == 1 else moves)
            items = list(neutral36.isolated(x))
            pos = {r["p"] for r in items}
            log.append(dict(step=34, sites=items))
            assert not pos & (x.split21 | x.turns | x.same20)
            if pos:
                x.split21.update(pos)
                sd.enforce(x, k - 1)
                sd.s.stage(x, k - 1)
                dec = dict(dec, handoff34=sorted(pos))
        q = d / "sound/03" / w
        tbl = sd.table(x)
        for key in ("text", "pcm", "positions", "T", "turn", "same", "pairs"):
            assert sd.stamp(base[key]) == sd.stamp(tbl[key])
        snap = sd.save_x(q / f"{k}.bin.gz", x)
        rec = dict(rec, table=tbl, decision=dec, owner=sd.stamp([tbl, dec]), snapshot=snap)
        sd.store(q / f"{k}.json.gz", rec)
    return (log, moves)


def recheck(lay, diag, resync):

    def after(r, x, k, idx, prev, locks, alerts, cap, primary, w):
        if not resync and r.x.split21 == x.split21:
            if hasattr(r.x, "dead30"):
                x.dead30 = r.x.dead30
        else:
            idx = lay.risk.catalog(x)
            new = lay.Screen(x, r.dim, "A")
            tr = lay.transfers(r, new)
            new.changed20 = True
            new.prepare20(k, alerts, cap)
            diag.append(dict(kind="late", transfer=tr, kept=False))
            r = new
        info = r.finish(exact=primary)
        return (r, idx, info, lay.decide(r, k, info, idx, prev, locks))

    lay.after = after
    lay.fetch = pl.snapshot


def prepare(w, dim, root, raw):
    """Freeze speech decisions without building any draft screens."""

    # This historical snapshot key contains no display layout. All widths
    # and reading rates reuse the same acoustic decisions.
    anchor = root / "anchor/16x2"
    d = root / "result" / dim
    assert not (d / "layout/03" / w).exists()
    lay = pl.lay
    lay.W = [w]
    pl.STD = anchor.parent
    neutral32.install()
    neutral33.install()
    lexical = input41.lexical_cost
    input41.lexical_cost = lambda t, p: bool(lexical(t, p))
    input41.generic(lay.boot21.g, [])
    if "recordings" in manifest:
        # All three speaker decisions, including late realignment, are frozen.
        log, moves = [], manifest["realigned"][w]
    else:
        log, moves = sound(w, anchor, d, raw)
    return d, lay, log, moves


def render(w, dim, root, raw, primary):
    """Replay archives made by the first version of the speech editor."""
    from . import overlap_guard as clear28
    from . import reserve as reserve30
    from . import retain_groups as pack28

    d, lay, log, moves = prepare(w, dim, root, raw)
    v.src36 = d
    ledger = []
    diag = []
    clock29.install("four", lay, sd, lay.boot21, diag)
    clear28.install("clear", lay, sd, lay.boot21, diag)
    pack28.install("pack", lay, sd, lay.boot21, diag)
    reserve30.install("chain", diag)
    recheck(lay, diag, bool(moves))
    # A later round may add a mandatory split, leaving less time for its
    # neighbors. Replay only the screen search from the frozen sound tables.
    hooks = lay.after, lay.decide, lay.Screen.until
    while True:
        policy43.install(engine, w, ledger, frozenset())
        try:
            meta = lay.render(w, "03", root=d, dim=dim, dest=d)
            break
        except display41.ReadingTimeShortfall as exc:
            if exc.ms_per_char >= profile(w).ms_per_char:
                raise
            set_reading_time(w, exc.ms_per_char)
            diag.clear()
            ledger.clear()
        finally:
            lay.after, lay.decide, lay.Screen.until = hooks
    meta["ms_per_character"] = profile(w).ms_per_char
    sd.store(d / "diagnostics" / (w + ".json"), dict(meta=meta, diag=diag, moves=moves))
    sd.store(d / "audits" / (w + ".json"), dict(ledger=ledger, steps=log))


__all__ = ["s"]
