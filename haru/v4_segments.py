"""Keep every next-token target within its document, including the final EOS."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    start: int
    stop: int
    width: int
    overlap: int


def layout(size, length=256, multiple=64):
    """Plan rows for one document, counting text tokens before appending EOS."""
    if size < 0 or multiple < 1 or length < multiple or length % multiple:
        raise ValueError("Use a nonnegative size and a length divisible by the bucket size")
    for first in range(0, size, length):
        stop = min(first + length, size)
        width = ((stop - first + multiple - 1) // multiple) * multiple
        start = max(0, stop - width)
        yield Segment(start, stop, width, first - start)


def batches(documents, batch_size, *, eos, pad, length=256, multiple=64):
    """Yield input and target arrays. Every row comes from a single document."""
    if batch_size < 1 or pad == eos:
        raise ValueError("Use a positive batch size and different pad and EOS tokens")
    pending = defaultdict(list)

    def pack(rows):
        inputs, targets = zip(*rows, strict=True)
        return np.stack(inputs), np.stack(targets)

    for document in documents:
        ids = np.append(np.asarray(document, dtype=np.int64), eos)
        for seg in layout(len(ids) - 1, length, multiple):
            inputs = np.full(seg.width, pad, dtype=np.int64)
            targets = np.full(seg.width, -100, dtype=np.int64)
            used = seg.stop - seg.start
            inputs[:used] = ids[seg.start : seg.stop]
            # Reuse earlier context for a short tail without charging for those targets twice.
            targets[seg.overlap : used] = ids[seg.start + seg.overlap + 1 : seg.stop + 1]
            rows = pending[seg.width]
            rows.append((inputs, targets))
            if len(rows) == batch_size:
                yield pack(rows)
                rows.clear()
    for rows in pending.values():
        if rows:
            yield pack(rows)
