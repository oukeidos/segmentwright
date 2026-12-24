from .queries import attach, preparebase, stage4
from .signals import windows


class Trial:
    def __init__(self, cache, c, arm, d):
        self.cache = cache
        self.c = c
        self.k = c.k
        self.seen = set()
        self.queries = []

    def ask(self, jobs, stage):
        cuts = windows(jobs)
        self.queries.append(dict(stage=stage, model="C", cuts=cuts))
        self.seen.update(("C", *cut) for cut in cuts)
        return self.cache.ask(cuts)

    def basic(self, G):
        return self.ask(self.c.mapping["jobs"], "base")

    def probe(self, jobs, stage):
        attach(jobs, self.ask(jobs, stage))
        return jobs


__all__ = ["preparebase", "stage4"]
