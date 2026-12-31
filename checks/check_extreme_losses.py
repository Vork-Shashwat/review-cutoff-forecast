"""Simulate Theorems 4 and 5 on extreme daily losses.

    python checks/check_extreme_losses.py tail --alpha 1.5 --actions 220 --forecast 220 --reviews 33
    python checks/check_extreme_losses.py plan

The risk of each action is Beta(1, 9) and the severity is Pareto(alpha).
"""
import argparse

import numpy as np
from scipy import optimize, stats

CATCH_RATE, REVIEW_COST = 0.92, 0.1


def share_reviewed(n, rho, B):
    """Chance that an action above the cutoff still finds a review."""
    k = np.arange(n + 1)
    return (np.minimum(k, B) * stats.binom.pmf(k, n, rho)).sum() / (n * rho)


def pareto(rng, alpha, shape):
    return rng.random(shape) ** (-1 / alpha)


def tail(alpha, n, forecast, B, days, seed):
    """Extreme losses with review, relative to a day without review."""
    rng = np.random.default_rng(seed)
    sample = CATCH_RATE * rng.beta(1, 9, 2_000_000) * pareto(rng, alpha, 2_000_000) - REVIEW_COST
    rho = B / forecast
    cutoff = np.quantile(sample, 1 - rho)

    chunk = max(1, 2_000_000 // n)
    no_review, real_time, end_of_day = [], [], []
    for _ in range(days // chunk):
        risk, severity = rng.beta(1, 9, (chunk, n)), pareto(rng, alpha, (chunk, n))
        benefit = CATCH_RATE * risk * severity - REVIEW_COST
        harm = (rng.random(benefit.shape) < risk) * severity
        caught = rng.random(benefit.shape) < CATCH_RATE
        above = benefit > cutoff
        reviewed = above & (np.cumsum(above, axis=1) <= B)
        top = benefit >= np.partition(benefit, n - B, axis=1)[:, [n - B]]
        no_review.append(harm.sum(1))
        real_time.append((harm * ~(reviewed & caught)).sum(1))
        end_of_day.append((harm * ~(top & caught)).sum(1))
    no_review, real_time, end_of_day = map(np.concatenate, (no_review, real_time, end_of_day))

    left = 1 - CATCH_RATE * share_reviewed(n, rho, B)
    print(f"alpha = {alpha}, {n} actions, forecast {forecast}, B = {B}, {len(no_review)} days")
    print(f"formula: probability ratio {left:.3f}, loss ratio {left ** (1 / alpha):.3f}")
    for level in (1e-2, 1e-3, 1e-4):
        extreme = np.quantile(no_review, 1 - level)
        ratio = (real_time > extreme).mean() / level
        error = np.sqrt((real_time > extreme).mean() / len(real_time)) / level
        print(f"  level {1 - level}: probability ratio {ratio:.3f} (standard error {error:.3f}), "
              f"loss ratio {np.quantile(real_time, 1 - level) / extreme:.3f}, "
              f"end-of-day ranking {(end_of_day > extreme).mean() / level:.3f}")


def plan(alpha=1.5, B=33):
    """What a planning volume above m* does to the average value and to extreme losses."""
    volumes = np.random.default_rng(1).gamma(220**2 / 66**2, 66**2 / 220, 1_000_000)
    top_share = {"Pareto 1.5": lambda r: 3 * r ** (1 / 3), "exponential": lambda r: r * (1 - np.log(r))}
    for name, G in top_share.items():
        def covered(m):
            return np.minimum(volumes, m).mean()

        def value(m):
            return G(B / m) * covered(m)

        def extreme(m):
            return (1 - CATCH_RATE * covered(m) / volumes.mean()) ** (1 / alpha)

        best = optimize.minimize_scalar(lambda m: -value(m), bounds=(100, 500), method="bounded",
                                        options={"xatol": 0.01}).x
        print(f"{name}: m* = {best:.0f}, extreme loss {extreme(best):.3f} of the loss without review")
        for factor in (0.8, 1.05, 1.1, 1.2, 1.3, 1.5):
            m = factor * best
            print(f"  m = {factor:.2f} m*: average value {value(m) / value(best) - 1:+.2%}, "
                  f"extreme loss {extreme(m) / extreme(best) - 1:+.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("tail")
    p.add_argument("--alpha", type=float, default=1.5)
    p.add_argument("--actions", type=int, default=220)
    p.add_argument("--forecast", type=int, default=220)
    p.add_argument("--reviews", type=int, default=33)
    p.add_argument("--days", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=1)
    commands.add_parser("plan")
    a = parser.parse_args()
    if a.command == "plan":
        plan()
    else:
        tail(a.alpha, a.actions, a.forecast, a.reviews, a.days, a.seed)


if __name__ == "__main__":
    main()
