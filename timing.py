"""Relative and absolute event durations for the context classifier."""

import numpy as np
from scipy import ndimage as ndi


def encode(durations, unit=None):
    """Seconds, shape (number of marks, 2). A zero final gap means end of file."""
    mark, gap = durations.T
    spans = durations.reshape(-1)
    spans = spans[spans > 0]
    if unit is None:
        # Estimate dot length from marks and intra-letter gaps together.
        if len(mark) > 70:
            approx = ndi.percentile_filter(
                durations.ravel(), 23, size=101, mode="reflect"
            )[::2]
            unit = approx.clip(0.009, 0.36)
        else:
            unit = max(
                0.009,
                np.partition(spans, int(len(spans) * 0.23))[int(len(spans) * 0.23)],
            )
    mg = mark / unit
    gg = gap / unit
    between = gg[gg > 1.87]
    if len(between) >= 3:
        spacing = max(2.85, np.partition(between, len(between) // 3)[len(between) // 3])
    else:
        spacing = 3.0
    return (
        np.stack(
            [
                np.ones_like(mark),
                np.log(mark / 0.055),
                np.log(np.maximum(0.003, gap) / 0.055),
                np.log(mg),
                np.log(gg.clip(0.08)),
                np.log((gg / spacing).clip(0.06)),
            ],
            axis=1,
        )
        .clip(-3, 4)
        .astype("f")
    )
