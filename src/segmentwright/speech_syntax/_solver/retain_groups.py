def install(mode, lay, sound, boot, diag):
    from . import alignment_index as obs22
    from . import risks as risks20

    create = obs22.build

    def observe(x):
        m = create(x)
        x.continuous28 = frozenset(
            (
                p
                for p, t in m.sites.items()
                if t["token"]
                and t["token"][0] == t["token"][1]
                and (not t["overlap"])
                and (not t["gapped"])
                and (t["relation"] in ("?", "S"))
                and ("cohere" in x.join.get(p, ()))
            )
        )
        return m

    obs22.build = observe
    dec = lay.decide

    def decide(r, k, info, idx, previous, locks):
        res = dec(r, k, info, idx, previous, locks)
        if k != 2:
            return res
        win = res[0]
        assert any(win is v for v in info["alternatives"])
        x = r.x
        cs = list(win["path"])
        hold = set(win["spans"]) | x.turns | x.split21 | x.hard
        set(n for seq in win["via"] for n in seq)
        for i, c in enumerate(cs):
            p = c.b
            if (
                not p
                or p in hold
                or p not in x.suspect
                or (p not in x.continuous28)
                or (x.bounds(p)[0] != x.bounds(p)[1])
            ):
                continue
            item = dict(kind="within", cue=list(c))
            diag.append(item)
            key = (c.l, c.r, 0)
            now = r.ids[c.l, c.r, p]
            if key not in r.ids:
                item["status"] = "absent"
                continue
            alt = r.ids[key]
            item.update(previous=now, target=alt, active=len(r.active))
            via = list(win["via"])
            match = next((seq for seq in via if now in seq), None)
            if match is not None:
                revised = tuple(alt if n == now else n for n in match)
                if revised not in r.packs:
                    item["status"] = "not_purchased"
                    continue
                via[via.index(match)] = revised
                item.update(original_ticket=r.packs[match], alternate_ticket=r.packs[revised])
            elif alt >= len(r.active):
                item["status"] = "not_open"
                continue
            assert r.arr[now][-2:] == r.arr[alt][-2:]
            delta = int(r.arr[alt][0] - r.arr[now][0])
            item.update(original_delta=delta, neutral_delta=delta - 3000000)
            if delta >= 3000000:
                item["status"] = "not_cheaper"
                continue
            trial = cs.copy()
            trial[i] = boot.C(c.l, c.r, c.s, c.e, 0)
            option = dict(
                win,
                path=tuple(trial),
                via=via,
                ids=[r.packs[t] for t in via],
                display=win["display"] + delta,
                joint=win["joint"] + delta,
                beam=None,
                exact=None,
            )
            if risks20.guard(x, idx, [win, option], 0, r.dim)[1]["veto"][1]:
                item["status"] = "risk"
                continue
            seqs = [r.ids[t.l, t.r, t.b] for t in trial]
            for seq in via:
                first = seqs.index(seq[0])
                assert tuple(seqs[first : first + len(seq)]) == seq
            item["status"] = "accepted"
            cs = trial
            win.update(option)
            info.update(path=win["path"], cost=win["joint"])
        return res

    lay.decide = decide
