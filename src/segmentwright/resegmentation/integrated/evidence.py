"""Join local speaker scores and independently aligned channel observations."""

import torch

from . import decoder
from . import text_worker as tw
from .attribution import ENDING, REPLY, match, norm


class Speaker:
    """Adapt only device placement and precision of the installed product speaker."""

    def __init__(self, folder, lock):
        self.lock = lock
        self.tokenizer = tw.Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.model = tw.Model(folder, "speaker").eval()

    @torch.inference_mode()
    def scores(self, pairs):
        # Same clean/window/index/pad operations as text_worker.TextModels.speaker.
        out = []
        for low in range(0, len(pairs), 64):
            batch = []
            for left, right in pairs[low : low + 64]:
                a, b = tw.clean(left, True), tw.clean(right, True)
                _, ids, _, index = tw.windows(self.tokenizer, 0, a + b)[0]
                batch.append((ids, index[len(a) - 1]))
            ids = torch.full((len(batch), max(len(t) for t, _ in batch)), 3, dtype=torch.long)
            mask = torch.zeros_like(ids)
            indices = []
            for n, (tokens, index) in enumerate(batch):
                ids[n, : len(tokens)] = torch.tensor(tokens)
                mask[n, : len(tokens)] = 1
                indices.append([n, *index])
            out.extend(self.model(ids, mask, torch.tensor(indices))[0].softmax(-1)[:, 1].tolist())
        return out


def activity(p, a, b):
    x = p[max(0, round(100 * a)) : round(100 * b)]
    if b <= a or not len(x):
        return [None, 0, 0]
    v = x.mean(0)
    first, second = sorted(map(float, v), reverse=True)[:2]
    return [
        int(v.argmax()) if first >= 0.28 and first - second >= 0.12 else None,
        round(first, 4),
        round(second, 4),
    ]


def raw_pairs(windows, off, limit):
    for w in windows:
        if w["end_sample"] / 16 < off or w["start_sample"] / 16 > off + limit:
            continue
        segments = w["segments"]
        for a, b in zip(segments, segments[1:], strict=False):
            x, y = a.get("end_ms"), b.get("start_ms")
            if (
                x is None
                or y is None
                or x > y + 120
                or not a.get("channel")
                or not b.get("channel")
            ):
                continue
            yield dict(
                win=w["id"],
                text=[a["text"], b["text"]],
                channels=[a["channel"], b["channel"]],
                time=[x - off, y - off],
                turn=a["channel"] != b["channel"],
            )


def moss(s, mapped):
    out = []
    tokens = s["acoustic"]["tokens"]
    for m in mapped:
        if not 0 <= m["a"] < m["b"] <= len(tokens):
            continue
        i, j = tokens[m["a"]][0], tokens[m["b"] - 1][1]
        if s["text"][i:j] != m["phrase"]:
            raise ValueError("scanned source mismatch")
        x, y = m["new"]
        if not 0 <= x < y <= s["samples"] / 16 + 100:
            continue
        out.append(
            dict(
                i=i,
                j=j,
                a=x,
                b=y,
                win=m["win"],
                turn=m["turn"],
                bad=m["bad"],
                heard=m["heard"],
                phrase=m["phrase"],
                delta=x - m["old"][0],
            )
        )
    return out


def evidence(model, s, layout, mapped, windows, off, supplementary=None):
    text = s["text"]
    p = s["p"].astype("f")
    r = decoder.features(s)
    a, b = r["start"], r["end"]
    parsed = {x["p"]: x["pos"] for x in s["syntax"]["tokens"]}
    phrases = moss(s, mapped)
    raw = list(raw_pairs(windows, off, s["samples"] / 16))
    result = []
    for n, (i, j, q, _start, _end, _mark) in enumerate(layout):
        for u in range(i + 1, j):
            if supplementary is not None and (n, u) not in supplementary:
                continue
            left, right = text[i:u], text[u:j]
            t, v = round(b[u - 1] * 1000), round(a[u] * 1000)
            before = activity(p, max(a[i], b[u - 1] - 0.65), b[u - 1])
            after = activity(p, a[u], min(a[u] + 0.65, b[j - 1]))
            diff = None not in (before[0], after[0]) and before[0] != after[0]
            edges = [z for z in phrases if z["i"] == u or z["j"] == u]
            adjacent = []
            for pair in raw:
                if max(abs(pair["time"][0] - t), abs(pair["time"][1] - v)) > 850:
                    continue
                x, y = pair["text"]
                lhs, h = match(left, x, True), match(right, y)
                if lhs and h:
                    adjacent.append(dict(pair, match=[lhs, h]))
            lex = left in REPLY or right in REPLY
            if supplementary is None and not (
                edges or adjacent or lex or diff or q == u or right in ("は?", "は？")
            ):
                continue
            across = [z["win"] for z in phrases if not z["bad"] and z["i"] < u < z["j"]]
            result.append(
                dict(
                    n=n,
                    u=u,
                    left=left,
                    right=right,
                    pos=parsed.get(u),
                    token=bool(r["x"][u].get("time.edge")),
                    gap=v - t,
                    time=[t, v],
                    duration=round(1000 * (b[j - 1] - a[u])),
                    left_ms=round(1000 * (b[u - 1] - a[i])),
                    activity=[before, after],
                    diff=diff,
                    lex=lex,
                    edges=edges,
                    raw=adjacent,
                    across=across,
                )
            )
    for z in result:
        j = layout[z["n"]][1]
        z["aba"] = exchanges(windows, off, z, text[j : j + 16])
    scores = model.scores([(z["left"], z["right"]) for z in result]) if result else []
    for z, score in zip(result, scores, strict=True):
        i, j, _, start, end, _ = layout[z["n"]]
        row = [i, j, z["u"], start, end]
        post = decoder.post(r, [row], p, [score], model.lock, subset=True)[0]
        z.update(
            modern=score,
            nemo=post["nemo"],
            prod=post["two_speaker_score"],
            vote=post["speaker_count"],
            review=post["needs_review"],
            guess=post["best_guess"],
        )
    return result


def exchanges(windows, off, z, following):
    """A/B/A in a single window. A short ending can be missing on the MOSS side."""
    out = []
    if z["right"] not in REPLY or not following:
        return out
    for w in windows:
        if w["end_sample"] / 16 < off + z["time"][0] or w["start_sample"] / 16 > off + z["time"][1]:
            continue
        segments = w["segments"]
        for a, b, c in zip(segments, segments[1:], segments[2:], strict=False):
            if not (
                a.get("channel")
                and b.get("channel")
                and a["channel"] == c.get("channel") != b["channel"]
            ):
                continue
            x, y = b.get("start_ms"), b.get("end_ms")
            if x is None or y is None or not 300 <= y - x <= 1800:
                continue
            if (
                abs(x - off - z["time"][1]) > 350
                or abs(y - off - z["time"][1] - z["duration"]) > 400
            ):
                continue
            if norm(b["text"]).rstrip("ーっ") != z["right"].rstrip("ーっ"):
                continue
            if match(following, c["text"]) < min(3, len(norm(following))):
                continue
            for skip in range(4):
                source = z["left"][:-skip] if skip else z["left"]
                ending = z["left"][len(source) :]
                if (not ending or ENDING.fullmatch(ending)) and match(source, a["text"], True) >= 4:
                    out.append(
                        dict(
                            win=w["id"],
                            heard=[v["text"] for v in (a, b, c)],
                            channels=[v["channel"] for v in (a, b, c)],
                            time=[x - off, y - off],
                            ending=ending,
                        )
                    )
                    break
    return out
