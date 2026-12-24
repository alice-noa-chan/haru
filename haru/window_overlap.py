"""Count exact token spans in validation windows without joining adjacent windows."""

import numpy as np


def buckets(spans):
    # Four tokens give a cheap prefilter. Every candidate still needs an exact comparison.
    keys = spans[..., 0].astype(np.uint32)
    width = spans.shape[-1]
    for offset in (width // 3, 2 * width // 3, width - 1):
        keys *= 65599
        keys += spans[..., offset]
    return keys % (1 << 22)


def overlap(train, included, panels, width):
    """Count matching validation positions and affected windows for each training subset."""
    if not 4 <= width <= train.shape[1] or any(len(mask) != len(train) for mask in included.values()):
        raise ValueError("Invalid span length or training subset")

    def spans(rows):
        return np.lib.stride_tricks.sliding_window_view(rows, width, axis=1)

    candidates = np.zeros(1 << 22, dtype=bool)
    positions = {}
    matched = {}
    for name, rows in panels.items():
        view = spans(rows)
        candidates[buckets(view)] = True
        for index in np.ndindex(view.shape[:2]):
            positions.setdefault(view[index].tobytes(), []).append((name, index))
        matched[name] = {key: np.zeros(view.shape[:2], dtype=bool) for key in included}

    for start in range(0, len(train), 1024):
        view = spans(train[start : start + 1024])
        ii, jj = np.nonzero(candidates[buckets(view)])
        for i, j in zip(ii, jj, strict=True):
            hits = positions.get(view[i, j].tobytes())
            if hits:
                for key, mask in included.items():
                    if mask[start + i]:
                        for name, index in hits:
                            matched[name][key][index] = True

    result = {key: {} for key in included}
    for name, by_subset in matched.items():
        for key, hits in by_subset.items():
            result[key][name] = dict(
                positions=int(hits.sum()), windows=int(hits.any(axis=1).sum()), total=int(hits.size)
            )
    return result
