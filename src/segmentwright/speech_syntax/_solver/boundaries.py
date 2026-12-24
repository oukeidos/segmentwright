def blocks(x):
    return (
        {0, x.N}
        | x.turns
        | x.split21
        | x.hard
        | {z["start"] for z in x.tl["spans"]}
        | set().union(*(k for _, k in x.alternatives["paths"]))
    )
