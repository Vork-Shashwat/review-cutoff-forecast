"""Tabular Q-learning for the review problem.

The state is the time of day and the number of reviews left. The gain x of a review is
known when the decision is made, so
    Q(state, review) = x + V(next state with one review fewer)
    Q(state, skip)   = V(next state)
and only V has to be learned. Learning uses artificial days: benefits come from the
estimated distribution, volumes and arrival times from training days. No forecast is used.
"""
import numpy as np
from numba import njit

from .settings import Q_LEARNING_EPISODES

TIME_BINS = 48
REVIEW_POINTS = 21


@njit(cache=True)
def _value(row, left, B):
    """Value of having `left` reviews, linear between the stored points."""
    y = left / B * (len(row) - 1)
    k = min(int(y), len(row) - 2)
    return row[k] + (y - k) * (row[k + 1] - row[k])


@njit(cache=True)
def _learn(benefits, volumes, arrival_share, B, episodes, seed):
    np.random.seed(seed)
    V = np.zeros((TIME_BINS + 1, REVIEW_POINTS))
    total = V.copy()
    x = np.empty(20 * volumes.max() // TIME_BINS + 1000)
    for episode in range(episodes):
        n = volumes[np.random.randint(len(volumes))]
        rate = max(1 / (1 + episode) ** 0.7, 0.002)
        # the last part of the day comes first, so that late rewards travel back at once
        for k in range(TIME_BINS - 1, -1, -1):
            arrivals = min(np.random.poisson(n * arrival_share[k]), len(x))
            for i in range(arrivals):
                x[i] = benefits[np.random.randint(len(benefits))]
            for j in range(1, REVIEW_POINTS):
                left, gained = B * j / (REVIEW_POINTS - 1), 0.0
                for i in range(arrivals):
                    if left < 1:
                        break
                    if x[i] > 0 and x[i] + _value(V[k + 1], left - 1, B) > _value(V[k + 1], left, B):
                        gained += x[i]
                        left -= 1
                V[k, j] += rate * (gained + _value(V[k + 1], left, B) - V[k, j])
        if episode >= episodes // 2:
            total += V
    return total / (episodes - episodes // 2)      # average over the second half of the learning


@njit(cache=True)
def _review_day(x, time, B, V):
    reviewed = np.zeros(len(x), np.bool_)
    left = B
    for i in range(len(x)):
        if left == 0:
            break
        y = time[i] * TIME_BINS
        k = min(int(y), TIME_BINS - 1)
        w = y - k
        skip = (1 - w) * _value(V[k], left, B) + w * _value(V[k + 1], left, B)
        take = (1 - w) * _value(V[k], left - 1, B) + w * _value(V[k + 1], left - 1, B)
        if x[i] > 0 and x[i] + take > skip:
            reviewed[i] = True
            left -= 1
    return reviewed


class QLearning:
    def __init__(self, benefits, B, volumes, arrival_profile, seed, episodes=Q_LEARNING_EPISODES):
        self.B = B
        arrival_share = np.diff(arrival_profile(np.linspace(0, 1, TIME_BINS + 1)))
        self.V = _learn(benefits.values, np.asarray(volumes, np.int64), arrival_share, B, episodes, seed)

    def __call__(self, x, time):
        return _review_day(x, time, self.B, self.V)
