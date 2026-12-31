"""The formulas of the paper (Theorem 1 and Proposition 3).

Notation: B reviews a day, n actions, theta = actual / forecast volume,
rho = B / forecast = planned share of actions to review.
"""
import numpy as np
from scipy import stats


class Benefits:
    """Distribution of the review benefit X, estimated from a sample.

    Q(u) is the benefit exceeded with probability u, G(r) the total benefit in the
    top share r of actions, and M(r) = G(r) / r the average benefit in it.
    Negative benefits count as zero.
    """

    def __init__(self, sample):
        self.values = np.sort(np.maximum(np.asarray(sample, float), 0))[::-1]
        self.size = len(self.values)
        self.cumulative = np.r_[0, np.cumsum(self.values)] / self.size
        self.grid = np.arange(self.size + 1) / self.size
        self.positive_share = float((self.values > 0).mean())

    def Q(self, u):
        index = np.clip(np.floor(np.asarray(u) * self.size).astype(int), 0, self.size - 1)
        return self.values[index] * (np.asarray(u) < 1)

    def G(self, r):
        return np.interp(np.minimum(r, 1), self.grid, self.cumulative)

    def M(self, r):
        return self.G(r) / r

    def share_above(self, cutoff):
        return float(np.searchsorted(-self.values, -cutoff, side="left") / self.size)


def expected_reviews(n, rho, B):
    """E[min(D, B)] for D binomial(n, rho)."""
    return n * rho * stats.binom.cdf(B - 2, n - 1, rho) + B * stats.binom.sf(B - 1, n, rho)


def predicted_values(benefits, n, B, theta, finite_day=False):
    """Predicted value of the fixed cutoff and of the end-of-day ranking on one day.

    The default is the large-day formula, Theorem 1(b). With finite_day=True the
    result is the upper bound of Theorem 1(a).
    """
    rho = B * theta / n
    used = expected_reviews(n, min(rho, 1), B) if finite_day else B * min(theta, 1)
    return used * benefits.M(min(rho, 1)), B * benefits.M(B / n)


def predicted_loss(benefits, volumes, B, theta, finite_day=False):
    """Predicted share of value lost, over several days with the given volumes."""
    values = [predicted_values(benefits, n, B, theta, finite_day) for n in volumes]
    fixed, best = np.sum(values, axis=0)
    return float(1 - fixed / best)


def best_planning_volume(benefits, volumes, B):
    """Proposition 3: the largest m that maximises G(B/m) E[min(N, m)], with B/m < P(X > 0)."""
    volumes = np.asarray(volumes, float)
    smallest = B / benefits.positive_share * 1.0001 if benefits.positive_share else B
    low = max(volumes.min() * 0.5, smallest)
    plans = np.linspace(low, max(volumes.max() * 1.1, low * 1.01), 4000)
    value = benefits.G(B / plans) * np.minimum(volumes[:, None], plans).mean(0)
    return float(plans[np.flatnonzero(value >= value.max() * (1 - 1e-12))[-1]])
