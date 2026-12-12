"""Keep the source line numbers when joining detached subtitle punctuation."""

import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class AlignmentInput:
    lines: list[str]
    source_numbers: list[list[int]]
    punctuation: list[dict]


def prepare_lines(lines: list[str]) -> AlignmentInput:
    """Attach punctuation within one chunk without changing the source transcript."""
    groups: list[list[int]] = []
    pending: list[int] = []
    marks: list[int] = []
    for number, line in enumerate(lines, 1):
        categories = [unicodedata.category(c) for c in line if not c.isspace()]
        if not categories:
            continue
        if all(category.startswith("P") for category in categories):
            marks.append(number)
            if not groups or pending or categories[0] in ("Ps", "Pi"):
                pending.append(number)
            else:
                groups[-1].append(number)
        else:
            groups.append([*pending, number])
            pending = []
    if groups:
        groups[-1].extend(pending)

    destinations = {n: i for i, group in enumerate(groups, 1) for n in group}
    return AlignmentInput(
        lines=["".join(lines[n - 1] for n in group) for group in groups],
        source_numbers=groups,
        punctuation=[
            dict(source_line=n, text=lines[n - 1], alignment_line=destinations.get(n))
            for n in marks
        ],
    )


class UnalignedLinesError(RuntimeError):
    """Indices refer to the lines sent to the backend, before source mapping."""

    def __init__(self, message: str, indices: list[int]):
        self.indices = indices
        super().__init__(message)


class ChunkAlignmentError(RuntimeError):
    def __init__(self, backend, chunk, prepared: AlignmentInput, cause: Exception):
        indices = cause.indices if isinstance(cause, UnalignedLinesError) else []
        failed = [
            {"source_lines": prepared.source_numbers[i], "text": prepared.lines[i]} for i in indices
        ]
        self.context = dict(
            backend=backend,
            chunk_id=chunk.chunk_id,
            start_sec=chunk.start_sec,
            end_sec=chunk.end_sec,
            failed_lines=failed,
            punctuation=prepared.punctuation,
        )
        message = (
            f"{backend} alignment failed in chunk {chunk.chunk_id} "
            f"({chunk.start_sec:.3f}–{chunk.end_sec:.3f}s)"
        )
        if failed:
            numbers = ", ".join(str(n) for n in failed[0]["source_lines"])
            message += f", line {numbers} {failed[0]['text'][:80]!r}"
            if len(failed) > 1:
                message += f" (+{len(failed) - 1} more)"
        super().__init__(f"{message}: {cause}")
