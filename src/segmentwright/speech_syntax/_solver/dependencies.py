from bisect import bisect_right

DEPEND = {
    "aux",
    "case",
    "cop",
    "mark",
    "clf",
    "fixed",
    "flat",
    "goeswith",
    "compound",
    "det",
    "nummod",
}


def member(v, a, b):
    i = bisect_right(v, [a, float("inf")]) - 1
    j = bisect_right(v, [b, float("inf")]) - 1
    if not (0 <= i <= j < len(v) and v[i][0] <= a < v[i][1] and (v[j][0] <= b < v[j][1])):
        return (0, 0, 0, 0)
    if i == j:
        return (1, 0, 0, 0)

    def governs(k):
        return v[k][3].split(":")[0] in DEPEND

    back = governs(j) and 0 <= v[j][2] <= i
    forth = governs(i) and v[i][2] >= j

    def root(k):
        for _ in range(len(v)):
            if not governs(k) or v[k][2] < 0:
                return k
            k = v[k][2]
        raise ValueError("cycle")

    return (0, int(back), int(forth), int(root(i) == root(j)))
