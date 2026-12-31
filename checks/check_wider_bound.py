"""Simulation of Corollary 4: the upper bound when benefits depend on each other.

On each artificial day the share of actions above the cutoff is drawn at random,
so the number above the cutoff varies more than independent draws would allow.
The values above the cutoff do not depend on that share, as the corollary asks.
The variance factor says how many times larger the variance is.
"""
import numpy as np

PLANNED_SHARE = 0.15
BLOCK = 1000

# name: (benefit at quantile u from the top, average benefit of the top share r)
DISTRIBUTIONS = {
    "exponential": (lambda u: -np.log(u), lambda r: 1 - np.log(r)),
    "Pareto, tail 1.5": (lambda u: u ** (-1 / 1.5), lambda r: 3 * r ** (-1 / 1.5)),
    "Pareto, tail 3": (lambda u: u ** (-1 / 3), lambda r: 1.5 * r ** (-1 / 3)),
}


def simulate(quantile, top_average, reviews, variance_factor, ratio, days, rng):
    """Return the simulated loss, the bounds (3) and (12), and the standard error of the loss."""
    actions = round(round(reviews / PLANNED_SHARE) * ratio)
    # for a beta-binomial count the variance factor is 1 + (n - 1) / (size + 1)
    size = (actions - 1) / (variance_factor - 1) - 1
    policy, ranking, used = [], [], []
    for _ in range(days // BLOCK):
        share = rng.beta(PLANNED_SHARE * size, (1 - PLANNED_SHARE) * size, (BLOCK, 1))
        above = rng.random((BLOCK, actions)) < share
        draw = rng.random((BLOCK, actions))
        position = np.where(above, draw * PLANNED_SHARE,
                            PLANNED_SHARE + draw * (1 - PLANNED_SHARE))
        benefit = quantile(np.maximum(position, 1e-300))
        reviewed = above & (np.cumsum(above, axis=1) <= reviews)
        policy.append((benefit * reviewed).sum(axis=1))
        ranking.append(np.partition(benefit, actions - reviews, axis=1)[:, -reviews:].sum(axis=1))
        used.append(np.minimum(above.sum(axis=1), reviews))
    policy, ranking, used = map(np.concatenate, (policy, ranking, used))
    kept = policy.mean() / ranking.mean()
    bound = 1 - used.mean() / reviews * top_average(PLANNED_SHARE) / top_average(PLANNED_SHARE / ratio)
    # equation (12) needs only the variance factor
    spread = np.sqrt((ratio - 1) ** 2 + variance_factor * ratio * (1 - PLANNED_SHARE) / reviews)
    simple = 1 - (1 + ratio - spread) / 2 * top_average(PLANNED_SHARE) / top_average(PLANNED_SHARE / ratio)
    error = ((policy - kept * ranking) / ranking.mean()).std() / np.sqrt(len(policy))
    return 1 - kept, bound, simple, error


def main():
    rng = np.random.default_rng(20261230)
    held = cases = 0
    print("distribution        B  factor  ratio   loss  bound   (12)   (%)")
    for name, (quantile, top_average) in DISTRIBUTIONS.items():
        for reviews in (33, 160):
            for variance_factor in (2.7, 4.0):
                for ratio in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0):
                    loss, bound, simple, error = simulate(quantile, top_average, reviews, variance_factor,
                                                  ratio, 4000 if reviews == 160 else 20000, rng)
                    cases += 1
                    held += loss <= bound + 2 * error
                    print(f"{name:18s} {reviews:3d}  {variance_factor:5.1f}  {ratio:5.2f}"
                          f"  {100 * loss:5.1f}  {100 * bound:5.1f}  {100 * simple:5.1f}")
    print(f"The bound held in {held} of {cases} cases, allowing two standard errors.")


if __name__ == "__main__":
    main()
