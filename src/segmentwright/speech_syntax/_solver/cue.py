from typing import NamedTuple


class C(NamedTuple):
    l: int  # noqa: E741 - left and right source offsets are l and r.
    r: int
    s: int
    e: int
    b: int = 0

    @property
    def short(self):
        return self.e - self.s < 1000

    @property
    def rows(self):
        return ((self.l, self.b), (self.b, self.r)) if self.b else ((self.l, self.r),)
