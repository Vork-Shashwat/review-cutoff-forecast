"""Review policies.

Each policy gets the benefits x of one day in order of arrival and returns a True/False
array that says which actions are reviewed. Real-time policies decide on action i from
what has arrived so far. The end-of-day ranking sees the whole day and is a benchmark.
"""
import numpy as np
from numba import njit


def end_of_day_ranking(x, B):
    """Review the B largest positive benefits."""
    reviewed = np.zeros(len(x), bool)
    top = np.argsort(-x, kind="stable")[:B]
    reviewed[top[x[top] > 0]] = True
    return reviewed


def fixed_cutoff(x, B, cutoff):
    """Review everything above the cutoff until the reviews run out."""
    above = x > cutoff
    return above & (np.cumsum(above) <= B)


def random_review(x, B, planned_volume, rng):
    """Review each action with the same probability until the reviews run out."""
    chosen = rng.random(len(x)) < B / planned_volume
    return chosen & (np.cumsum(chosen) <= B)


@njit(cache=True)
def cutoff_from_reviews_left(x, still_to_come, B, sorted_benefits):
    """Review x[i] if it is above Q(reviews left / actions still to come)."""
    reviewed = np.zeros(len(x), np.bool_)
    left, size = B, len(sorted_benefits)
    for i in range(len(x)):
        if left == 0:
            break
        k = int(left / still_to_come[i] * size)
        cutoff = sorted_benefits[k] if k < size else 0.0
        if x[i] > cutoff:
            reviewed[i] = True
            left -= 1
    return reviewed


def revised_volume(planned_volume, weight, arrived_share, arrived):
    """Gamma-Poisson average of the forecast and the arrivals so far."""
    return planned_volume * (weight + arrived) / (weight + planned_volume * arrived_share)


def updating_cutoff(x, time, B, planned_volume, benefits, arrival_profile, weight):
    """Revise the volume after every arrival and reset the cutoff for the reviews left.

    weight says how strongly the forecast counts, measured in actions.
    """
    arrived_share = arrival_profile(time)
    arrived = np.arange(1, len(x) + 1)
    volume = revised_volume(planned_volume, weight, arrived_share, arrived)
    still_to_come = 1 + volume * (1 - arrived_share)
    return cutoff_from_reviews_left(x, still_to_come, B, benefits.values)


class ArrivalProfile:
    """Usual share of a day's actions that have arrived by each time of day."""

    def __init__(self, times, bins=288):
        counts = np.histogram(times, bins, (0, 1))[0] + 1e-9
        self.share = np.r_[0, np.cumsum(counts) / counts.sum()]
        self.time = np.linspace(0, 1, bins + 1)

    def __call__(self, time):
        return np.interp(time, self.time, self.share)
