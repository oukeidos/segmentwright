"""Persistent parser for a single string at a time, in the isolated GiNZA environment."""

import json
import sys

import ginza
import spacy


def main():
    nlp = spacy.load("ja_ginza")
    print("ready", flush=True)
    for line in sys.stdin:
        text = json.loads(line)
        doc = nlp(text)
        assert "".join(t.text_with_ws for t in doc) == text
        tokens = [
            dict(
                p=t.idx,
                head=t.head.idx,
                dep=t.dep_,
                pos=t.pos_,
                ent=t.ent_iob_,
                sent=t.is_sent_start,
                bun=ginza.bunsetu_bi_label(t) == "B",
                clause=ginza.clause_head_i(t),
            )
            for t in doc
        ]
        print(json.dumps(tokens), flush=True)


if __name__ == "__main__":
    main()
