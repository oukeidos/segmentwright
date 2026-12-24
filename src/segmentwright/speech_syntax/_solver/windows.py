"""Enumerate display routes by their treatment of one or two text boundaries."""

from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from operator import itemgetter

INF = 1 << 57

# Each choice holds a lower bound, a screen ID and the choices for the suffix.
# An empty suffix completes a route.
type _Choices = list[tuple[int, int, _Choices]]
type _Route = tuple[int, ...]


def _kind(end, split, first, second):
    # Two bits per site (joined, line break, screen end) and one bit for
    # any additional break strictly between the sites.
    kind = 2 if end == first else int(split == first)
    if second > first:
        kind |= 8 if end == second else 4 * (split == second)
        if first < end < second or first < split < second:
            kind |= 16
    return kind


@dataclass(slots=True, order=True)
class _Cursor:
    bound: int
    negative_length: int
    route: _Route
    position: int
    prefix_cost: int = field(compare=False)
    choices: _Choices = field(compare=False)


@dataclass(slots=True)
class _Result:
    cost: int = INF
    route: _Route = ()
    trace: list[int] = field(default_factory=list)

    def consider(self, route, score):
        if (score[0], len(route), route) < (self.cost, len(self.route), self.route):
            self.cost = score[0]
            self.route = route
            self.trace = score


@dataclass(slots=True)
class _Lane:
    """One best-first search for a single boundary classification."""

    pending: list[_Cursor] = field(default_factory=list)
    overall: _Result = field(default_factory=_Result)
    novel: _Result = field(default_factory=_Result)
    tested: int = 0
    completed: int = 0
    infeasible: int = 0
    pruned: int = 0
    skipped: int = 0

    def enqueue(self, choices, index=0, cost=0, prefix=()):
        if index < len(choices):
            bound, screen, _ = choices[index]
            route = prefix + (screen,)
            heappush(self.pending, _Cursor(cost + bound, -len(route), route, index, cost, choices))

    def advance(self, plan, left, right, *, skip=False):
        cursor = heappop(self.pending)
        route = cursor.route
        _, screen, child = cursor.choices[cursor.position]
        self.enqueue(cursor.choices, cursor.position + 1, cursor.prefix_cost, route[:-1])
        if child:
            self.enqueue(child, 0, cursor.prefix_cost + plan.screens[screen][0], route)

        if skip:
            self.skipped += 1
            return
        self.tested += 1
        if child:
            return
        self.completed += 1
        origin = plan.prefixes[left]
        if (
            len(origin) > 0
            and self.novel.cost < INF
            and origin[0][0] + cursor.bound + plan.lower[right] > self.novel.cost
        ):
            self.pruned += len(self.pending) + 1
            self.pending.clear()
            return
        score = plan.score(route)
        if score[0] == INF:
            self.infeasible += 1
            return
        self.overall.consider(route, score)
        if route not in plan.registered and any(not plan.active[i] for i in route):
            self.novel.consider(route, score)

    def response(self, tag, kind, incumbent):
        return (
            tag,
            kind,
            self.tested,
            self.completed,
            self.infeasible,
            self.pruned,
            self.skipped,
            len(self.pending),
            incumbent,
            list(self.overall.route),
            self.overall.trace.copy(),
            list(self.novel.route),
            self.novel.trace.copy(),
        )


def _order_choices(choices):
    """Keep equal bounds on the same screen in the legacy GNU sort order.

    A break inside the requested pair can be present in both halves of a
    route. Distinct suffixes then share a classification and sometimes a
    bound. Their order matters when a search resumes or reaches its limit.
    """
    key = itemgetter(0, 1)
    if len(choices) <= 16 or not choices[0][2]:
        choices.sort(key=key)
        return
    keys = list(map(key, choices))
    if len(set(keys)) < len(keys):
        # Match median-of-three partitions before the stable final pass.
        stack = [(0, len(keys), 2 * (len(keys).bit_length() - 1))]
        while stack:
            lo, hi, depth = stack.pop()
            if hi - lo <= 16:
                continue
            if not depth:
                _heap_order(choices, keys, lo, hi)
                continue
            samples = (hi - 1, (lo + hi) // 2, lo + 1)
            mid = sorted(samples, key=keys.__getitem__)[1]
            pivot = keys[mid]
            keys[lo], keys[mid] = pivot, keys[lo]
            choices[lo], choices[mid] = choices[mid], choices[lo]
            i, j = lo + 1, hi - 1
            while True:
                while keys[i] < pivot:
                    i += 1
                while keys[j] > pivot:
                    j -= 1
                if i >= j:
                    break
                keys[i], keys[j] = keys[j], keys[i]
                choices[i], choices[j] = choices[j], choices[i]
                i += 1
                j -= 1
            stack.extend(((lo, i, depth - 1), (i, hi, depth - 1)))
    choices.sort(key=key)


def _heap_order(choices, keys, lo, hi):
    # Introsort switches to a max heap if too many partitions are unbalanced.
    class Index(int):
        def __lt__(self, other):
            return keys[self] > keys[other]

    pending = [Index(i) for i in range(lo, hi)]
    heapify(pending)
    choices[lo:hi] = [choices[heappop(pending)] for _ in range(hi - lo)][::-1]


def _window(plan, left, right, first, second, depth):
    """Share suffixes by start position, remaining screen count and classification."""
    lanes = {}
    generated = 0
    previous = {right: {0: []}}
    for count in range(1, depth + 1):
        layer = {}
        last = min(left, right - count) if count == depth else right - count
        for start in range(max(left, right - plan.width * count), last + 1):
            by_kind: dict[int, _Choices] = {}
            for screen in plan.candidates[start]:
                cost, _, end, split, _, _ = plan.screens[screen]
                suffixes = previous.get(end)
                if not suffixes:
                    continue
                kind = _kind(end, split, first, second)
                for suffix, child in suffixes.items():
                    bound = cost + (child[0][0] if child else 0)
                    by_kind.setdefault(kind | suffix, []).append((bound, screen, child))
            if not by_kind:
                continue
            layer[start] = dict(sorted(by_kind.items()))
            for kind, choices in layer[start].items():
                generated += len(choices)
                _order_choices(choices)
                if start == left:
                    if kind not in lanes:
                        lanes[kind] = _Lane()
                    lanes[kind].enqueue(choices)
        previous = layer
    return lanes, generated


def request(plans, tasks, limit):
    """Resume each lane, then spend the shared prefix budget in round-robin order."""
    generated = 0
    rows = []
    active = []
    for index, tag, left, right, first, second, depth, current, resume in tasks:
        if not 0 <= index < len(plans):
            raise IndexError("Display plan index out of range")
        plan = plans[index]
        if plan is None:
            raise ValueError("Missing display plan")
        if not (0 <= left < right <= plan.size and 1 <= depth <= 3):
            raise ValueError("Invalid search interval or route length")
        incumbent = plan.score(tuple(current))[0]
        span = (left, right, first, second)
        lanes, count = _window(plan, *span, depth)
        generated += count
        for kind, lane in sorted(lanes.items()):
            for _ in range(resume.get(kind, 0)):
                if not lane.pending:
                    break
                lane.advance(plan, left, right, skip=True)
            rows.append((lane, tag, kind, incumbent))
            if lane.pending:
                active.append((plan, span, lane))

    # A route prefix counts once across acoustic hypotheses. Even at the
    # limit, finish this round for other clocks with already charged prefixes.
    charged = set()
    while active and len(charged) < limit:
        for plan, span, lane in active:
            key = (span, lane.pending[0].route)
            if len(charged) >= limit and key not in charged:
                continue
            charged.add(key)
            lane.advance(plan, span[0], span[1])
        active = [item for item in active if item[2].pending]

    return [lane.response(tag, kind, cost) for lane, tag, kind, cost in rows], [
        len(charged),
        generated,
    ]
