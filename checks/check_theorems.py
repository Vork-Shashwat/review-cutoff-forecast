"""Simulate Theorem 1, Theorem 2 and Proposition 3 for distributions with known formulas.

    python checks/check_theorems.py

Benefits are independent draws. The planner has B reviews and expects PLANNED actions, so
the cutoff is Q(rho) with rho = B / PLANNED. M(r) is the average benefit of the top share r.
"""
import numpy as np

B, PLANNED, DAYS = 33, 220, 20_000


class Exponential:
    name = "exponential"

    def Q(self, r):
        return -np.log(r)

    def M(self, r):
        return 1 - np.log(r)

    def draw(self, rng, shape):
        return rng.exponential(1, shape)


class Pareto:
    def __init__(self, alpha):
        self.alpha, self.name = alpha, f"Pareto with alpha = {alpha}"

    def Q(self, r):
        return r ** (-1 / self.alpha)

    def M(self, r):
        return self.alpha / (self.alpha - 1) * r ** (-1 / self.alpha)

    def draw(self, rng, shape):
        return rng.random(shape) ** (-1 / self.alpha)


def predicted_loss(law, theta):
    rho = B / PLANNED
    return 1 - min(theta, 1) * law.M(rho) / law.M(rho / theta)


def simulated_loss(law, theta, rng):
    x = law.draw(rng, (DAYS, int(PLANNED * theta)))
    above = x >= law.Q(B / PLANNED)
    reviewed = above & (np.cumsum(above, axis=1) <= B)
    best = np.partition(x, -B, axis=1)[:, -B:].sum(axis=1).mean()
    return 1 - (x * reviewed).sum(axis=1).mean() / best


def best_planning_volume(law, volumes):
    """By direct search, and from the equation in Proposition 3."""
    plans = np.arange(100, 400, 1.0)
    value, difference = [], []
    for m in plans:
        cutoff, average = law.Q(B / m), law.M(B / m)
        value.append(np.minimum(volumes, m).mean() * B / m * average)
        quiet = cutoff * (volumes * (volumes < m)).mean()
        busy = (average - cutoff) * m * (volumes > m).mean()
        difference.append(abs(quiet - busy))
    return plans[np.argmax(value)], plans[np.argmin(difference)]


def main():
    rng = np.random.default_rng(3)
    volumes = rng.choice([150, 220, 341], p=[0.3, 0.5, 0.2], size=200_000) + rng.normal(0, 15, 200_000)
    for law in (Exponential(), Pareto(3), Pareto(1.5)):
        print(f"\n{law.name}")
        for theta in (0.7, 0.8, 1.25, 1.5):
            print(f"  Theorem 1, theta = {theta:<4}  formula {predicted_loss(law, theta):.3f}"
                  f"  simulated {simulated_loss(law, theta, rng):.3f}")
        w = law.Q(B / PLANNED) / law.M(B / PLANNED)
        rule = "busy" if w < 0.5 else "quiet"
        direct = "busy" if predicted_loss(law, 1.01) > predicted_loss(law, 0.99) else "quiet"
        print(f"  Theorem 2, worse side     rule {rule}, direct {direct}")
        searched, solved = best_planning_volume(law, volumes)
        print(f"  Proposition 3, best plan  equation {solved:.0f}, direct search {searched:.0f}")


if __name__ == "__main__":
    main()
