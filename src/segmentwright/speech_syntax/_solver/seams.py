import unicodedata

from .normalize import norm


def separator(ch):
    return unicodedata.category(ch).startswith("P") and ch not in "'’-"


def legal_text(t, p):
    if not 0 < p < len(t):
        return False
    if unicodedata.category(t[p]) in ("Pe", "Pf", "Po", "Mn", "Mc", "Me") or unicodedata.category(
        t[p - 1]
    ) in ("Ps", "Pi"):
        return False

    def latin(x):
        return x.isalnum() and (x.isascii() or "LATIN" in unicodedata.name(x, ""))

    if latin(t[p - 1]) and latin(t[p]):
        return False
    if (
        t[p] in "'’-"
        and p + 1 < len(t)
        and latin(t[p - 1])
        and latin(t[p + 1])
        or (p >= 2 and t[p - 1] in "'’-" and latin(t[p - 2]) and latin(t[p]))
    ):
        return False
    return True


class Speech:
    def L(self, i):
        return self.lm.get(i, {}).get("L", 0)

    def span(self, left_index, r):
        return norm(self.t[left_index:r])
