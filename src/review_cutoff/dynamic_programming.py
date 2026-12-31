"""Best real-time policy when the benefit distribution and the day's volume are known.

A real system does not know the volume in advance, so this policy is a benchmark.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def threshold_table(max_volume, B, sorted_benefits, cumulative):
    """table[r, b] = value of keeping the b-th review when r later actions remain."""
    size = len(sorted_benefits)
    ascending = sorted_benefits[::-1].copy()
    table = np.zeros((max_volume + 1, B + 1))
    value = np.zeros(B + 1)
    for r in range(1, max_volume + 1):
        new_value = value.copy()
        for b in range(1, B + 1):
            threshold = table[r - 1, b]
            above = size - np.searchsorted(ascending, threshold, side="right")
            new_value[b] = value[b] + cumulative[above] - threshold * above / size
        value = new_value
        for b in range(1, B + 1):
            table[r, b] = value[b] - value[b - 1]
    return table


@njit(cache=True)
def _review_day(x, B, table):
    reviewed = np.zeros(len(x), np.bool_)
    left, n = B, len(x)
    for i in range(n):
        if left == 0:
            break
        if x[i] > table[n - i - 1, left]:
            reviewed[i] = True
            left -= 1
    return reviewed


class DynamicProgramming:
    def __init__(self, benefits, B, max_volume):
        self.B = B
        self.table = threshold_table(max_volume, B, benefits.values, benefits.cumulative)

    def __call__(self, x):
        return _review_day(x, self.B, self.table)
