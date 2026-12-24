def install(mode, lay, sound, boot, diag):
    from . import alignment_guard as protect28
    from . import relocation as relocate28

    propose = relocate28.plan

    def safe(x, m, log):
        edits = propose(x, m, log)
        moves = []
        for p, q in edits:
            if any(m._site(x, r)["overlap"] for r in (p, q)):
                log.append(dict(kind="overlap-hold", p=p, q=q))
            else:
                moves.append((p, q))
        return moves

    relocate28.plan = safe
    protect28.install("protect", lay, sound, boot, diag)
