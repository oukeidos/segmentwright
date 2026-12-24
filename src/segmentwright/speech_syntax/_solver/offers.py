from .cue import C


def summarize(v):
    return {
        t: v.get(t) for t in ("idx", "joint", "beam", "exact", "display", "ids", "acoustic", "path")
    }


__all__ = ["C"]
