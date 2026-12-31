"""Compare the large-day formula with the bound of Theorem 1(a) on the real days (Appendix D).

    python checks/check_large_day_formula.py

It uses only the stored results: M is interpolated between the 13 values of rho in
results/cards_extra_checks/extra_checks.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import binom

FOLDER = Path(__file__).parents[1] / "results" / "cards_extra_checks"


def interpolated_M(ratios):
    points = sorted(ratios["estimation_days"] + [ratios["at_mean_share"]], key=lambda p: p["share"])
    share = np.array([p["share"] for p in points])
    total = share * np.array([p["average_above"] for p in points])
    log_G = PchipInterpolator(np.log(share), np.log(total))
    return lambda r: np.exp(log_G(np.log(r))) / r


def losses(volumes, plans, B, M):
    """Predicted loss from Theorem 1(b) and from the upper bound in Theorem 1(a)."""
    large_day = finite_day = best = 0
    for n, m in zip(volumes, plans):
        rho = min(B / m, 1)
        k = np.arange(n + 1)
        large_day += min(n * rho, B) * M(rho)
        finite_day += (np.minimum(k, B) * binom.pmf(k, n, rho)).sum() * M(rho)
        best += B * M(B / n)
    return 1 - large_day / best, 1 - finite_day / best


def main():
    results = json.loads((FOLDER / "extra_checks.json").read_text())
    for period in ("practice", "test"):
        r = results[period]
        days = pd.read_csv(FOLDER / f"daily_{period}.csv")
        volumes, B, M = days.actions.astype(int), r["B"], interpolated_M(r["cutoff_ratio"])
        above = days["above_cutoff|exact"]
        spread = above.var() / (above.mean() * (1 - B / volumes.mean()))
        print(f"{period}: variance of the number above the cutoff is {spread:.2f} times that of independent draws")
        for kind, plans in (("exact", volumes), ("forecast", days.forecast)):
            large_day, finite_day = losses(volumes, plans, B, M)
            measured = 1 - days[f"fixed|{kind}"].sum() / days.ranking.sum()
            print(f"  {kind:8}  measured {measured:.2%}, large-day formula {large_day:.2%}, "
                  f"bound of Theorem 1(a) {finite_day:.2%}")


if __name__ == "__main__":
    main()
