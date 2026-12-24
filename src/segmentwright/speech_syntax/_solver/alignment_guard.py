def install(mode, lay, sound, boot, diag):
    from . import relocation as relocate28

    relocate28.install("relocate", lay, sound, boot, diag)
    candidates = sound.candidates

    def revised(m, x):
        pool = candidates(m, x)
        ruled_out = {v["p"] for v in diag if v.get("kind") == "moved"}

        def priority(e):
            return e["i"] in ruled_out or e["j"] in ruled_out

        diag.append(
            dict(
                kind="delay", sites=sorted(ruled_out), events=[t["id"] for t in pool if priority(t)]
            )
        )
        return sorted(pool, key=priority)

    sound.candidates = revised
