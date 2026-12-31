"""Corollary 4 on the card data, and the two causes of the loss with an exact forecast.

Everything is computed from the stored results. It was added on 31 December 2026, after
all results were known. Run from the project folder:
    python checks/check_dependent_bound.py

The benefits themselves are not stored, so the ratio M(rho) / M(rho / theta) is read back
from the stored prediction of Theorem 1(b). The first line shows how well that works.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from review_cutoff.rolling_test import reviews_used

RESULTS = Path(__file__).resolve().parents[1] / "results"
RATIOS = ("0.6", "0.8", "1.0", "1.25", "1.5", "2.0")
SHARES = ("0.05", "0.01", "0.02", "0.1")
REPORT = json.loads((RESULTS / "cards_rolling/rolling_test.json").read_text())
LOSSES = pd.read_csv(RESULTS / "cards_rolling/losses.csv")
DAILY = pd.read_csv(RESULTS / "cards_rolling/daily_values.csv")
PERIODS = [f"period {k}" for k in range(1, 6)]


def volumes(run):
    """Number of transactions on each evaluation day."""
    if run in PERIODS:
        rows = (DAILY.period == PERIODS.index(run) + 1) & np.isclose(DAILY.share, 0.05)
        return DAILY[rows].actions.to_numpy()
    name = {"practice": "practice", "main test": "test"}[run]
    return pd.read_csv(RESULTS / f"cards_extra_checks/daily_{name}.csv").actions.to_numpy()


def measured(run, share, ratio):
    forecast = "exact" if ratio == "1.0" else ratio
    rows = (LOSSES.period == run) & np.isclose(LOSSES.share, float(share))
    return float(LOSSES[rows & (LOSSES.policy == "fixed") & (LOSSES.forecast == forecast)].loss.iloc[0])


# Share of the B reviews that is used, by three methods
def used_bound(theta, B, share, factor):
    """Lower limit for E[min(D, B)] / B in equation (12)."""
    return (1 + theta - np.sqrt((theta - 1) ** 2 + factor * theta * (1 - share) / B)) / 2


def used_simple(theta, B, share, factor):
    """The simpler and wider form of the same limit."""
    return min(theta, 1) - np.sqrt(factor * theta * (1 - share) / B) / 2


def used_normal(theta, B, share, factor):
    """Approximation: D is normal. This is not a limit."""
    return reviews_used(theta * B, factor, share, B) / B


def limit(used, run, share, ratio, factor=None):
    """Loss limit (or approximation) over all days of a run."""
    record = REPORT[run][share]
    B, n, theta = record["B"], volumes(run), float(ratio)
    factor = factor or record["predictions"]["factor_before"]
    kept = (1 - record["predictions"][ratio]["large_day"]) / min(theta, 1)
    weight = (n / B) ** (1 - record["w"])           # proportional to M(B / n) for a Pareto shape
    return 1 - kept * np.average(used(theta, B, np.minimum(theta * B / n, 1), factor), weights=weight)


# Output
def percent(values):
    return "  ".join(f"{100 * v:5.1f}" for v in values)


def table_of_limits(run, factor=None):
    loss = [measured(run, "0.05", r) for r in RATIOS]
    print(f"{run}, variance factor {factor or REPORT[run]['0.05']['predictions']['factor_before']:.1f}")
    print(f"  {'measured':14s}{percent(loss)}")
    exceeded = {}
    for name, used in (("bound (12)", used_bound), ("simpler form", used_simple), ("normal", used_normal)):
        values = [limit(used, run, "0.05", r, factor) for r in RATIOS]
        exceeded[name] = sum(a > b for a, b in zip(loss, values))
        print(f"  {name:14s}{percent(values)}   exceeded {exceeded[name]} times")
    return exceeded


def two_causes(run):
    """Loss from a shifted number above the cutoff, from day-to-day changes, and from both."""
    record = REPORT[run]["0.05"]
    p, B, w, n = record["predictions"], record["B"], record["w"], volumes(run)
    s, factor = p["above_cutoff_against_plan"], p["factor_observed"]
    shift = 1 - min(s, 1) * s ** (w - 1)
    changes = 1 - np.mean(used_normal(1.0, B, B / n, factor))
    both = 1 - np.mean(used_normal(s, B, s * B / n, factor)) * s ** (w - 1)
    print(f"  {run:10s} share of plan {s:.2f}, factor {factor:.1f}: shift {100 * shift:.1f}, "
          f"day-to-day {100 * changes:.1f}, both {100 * both:.1f}, measured {100 * measured(run, '0.05', '1.0'):.1f}")


def number_and_value(name):
    """Do days with more transactions above the cutoff also have more valuable ones?"""
    d = pd.read_csv(RESULTS / f"cards_extra_checks/daily_{name}.csv")
    average = d["fixed|exact"] / np.minimum(d["above_cutoff|exact"], 174)
    print(f"  {name}: correlation {np.corrcoef(d['above_cutoff|exact'], average)[0, 1]:.2f} over {len(d)} days")


def last_period_in_main_test():
    d = pd.read_csv(RESULTS / "cards_extra_checks/daily_test.csv")
    d = d[d.day >= 162]
    print(f"Days 162 to 182 with an exact forecast in the main test: "
          f"{100 * (1 - d['fixed|exact'].sum() / d.ranking.sum()):.1f}% lost ({len(d)} days)")


def main():
    error = max(abs(limit(used_normal, run, "0.05", r) - REPORT[run]["0.05"]["predictions"][r]["wider"])
                for run in REPORT for r in RATIOS)
    print(f"Largest difference from the stored approximation: {100 * error:.4f} points\n")
    table_of_limits("practice")
    table_of_limits("main test")
    table_of_limits("main test", 2.7285)
    counts = pd.DataFrame([table_of_limits(run) for run in PERIODS]).sum()
    print(f"Exceeded in the five periods, of 30: {counts.to_dict()}")
    cases = [(s, run) for s in SHARES for run in PERIODS
             if measured(run, s, "1.0") > limit(used_bound, run, s, "1.0")]
    print(f"Exact forecast, all capacities: bound (12) exceeded in {len(cases)} of 20: {cases}")
    distance = np.mean([abs(measured(run, "0.05", "1.0") - limit(used_bound, run, "0.05", "1.0")) for run in PERIODS])
    print(f"Average distance of the bound from the loss with an exact forecast: {100 * distance:.1f} points\n")
    print("Causes of the loss with an exact forecast (%)")
    for run in REPORT:
        two_causes(run)
    print("Number above the cutoff and average benefit")
    number_and_value("practice")
    number_and_value("test")
    last_period_in_main_test()


if __name__ == "__main__":
    main()
