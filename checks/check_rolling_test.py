"""Numbers of the five-period test, recomputed from the stored daily values.

Every loss is the share of the ranking's value that a policy misses over all
days together. The intervals resample whole weeks.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results" / "cards_rolling"
IMPOSED = ["0.6", "0.8", "1.25", "1.5", "2.0"]
SHARES = ["0.05", "0.01", "0.02", "0.1"]
LIMIT = 0.03


def weekly_sums(days):
    """Add up the daily values within each week of seven days."""
    return days.groupby((days["day"] - days["day"].min()) // 7).sum()


def interval(weeks, statistic, draws=10_000, seed=20261227):
    """Return the statistic for all weeks and its 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(weeks), (draws, len(weeks)))
    values = {name: weeks[name].to_numpy() for name in weeks}
    samples = statistic({k: v[picks].sum(1) for k, v in values.items()})
    return statistic({k: v.sum() for k, v in values.items()}), *np.quantile(samples, [0.025, 0.975])


def show(name, result):
    """Print a loss or gain in percent with its interval."""
    print(f"  {name:<42}" + "{:5.1f} [{:.1f}, {:.1f}]".format(*(100 * x for x in result)))


def check_expectations(report, losses):
    """Compare the five expectations in docs/rolling_test_rules.md with the results.

    The "wider bound" of those rules treats the number above the cutoff as normal. That is an
    approximation. The bound itself is in check_dependent_bound.py.
    """
    periods = [f"period {k}" for k in range(1, 6)]
    table = losses.set_index(["period", "share", "policy", "forecast"])["loss"].sort_index()
    above_wider = above_independent = missed_elsewhere = 0
    missed, recovered, better, distances = [], [], [], []
    for share in SHARES:
        for period in periods:
            loss = table.loc[(period, float(share))]
            predicted = report[period][share]["predictions"]
            exact = loss["fixed", "exact"]
            gap = max(abs(loss["fixed", r] - predicted[r]["large_day"]) for r in IMPOSED)
            above_independent += exact > predicted["1.0"]["independent"]
            above_wider += exact > predicted["1.0"]["wider"]
            recovered.append(np.mean([1 - loss["updating", r] / loss["fixed", r] for r in IMPOSED]))
            if share == "0.05":
                missed.append(gap > LIMIT)
                better.append(loss["updating", "forecast"] < loss["fixed", "forecast"])
                distances.append([abs(exact - predicted["1.0"][b]) for b in ("independent", "wider")])
            else:
                missed_elsewhere += gap > LIMIT
    independent, wider = 100 * np.mean(distances, axis=0)
    print(f"1. Formula misses the limit in {sum(missed)} of 5 periods (expected: at least 2)")
    print(f"   and in {missed_elsewhere} of 15 cases at the other capacities")
    print(f"2. Updating recovers at least {100 * min(recovered):.0f}% in all 20 cases (expected: over 50%)")
    print(f"3. Updating loses less with a real forecast in {sum(better)} of 5 periods (expected: 5)")
    print(f"4. Exact forecast, all 20 cases: above the independent bound in {above_independent}, "
          f"above the normal approximation in {above_wider}")
    print(f"5. Average distance from the loss: normal approximation {wider:.1f} points, "
          f"independent bound {independent:.1f} (expected: the approximation is closer, so this one failed)")


def check_all_days(days):
    """Print the losses and gains over all 105 days at the main capacity."""
    weeks = weekly_sums(days)
    for title, end in (("predicted risk", ""), ("actual fraud labels", ", labels")):
        best = "ranking" + end
        loss = lambda policy, forecast: lambda v: 1 - v[f"{policy}{end}|{forecast}"] / v[best]
        gain = lambda a, b: lambda v: (v[f"{a[0]}{end}|{a[1]}"] - v[f"{b[0]}{end}|{b[1]}"]) / v[best]
        fixed, exact = ("fixed", "forecast"), ("fixed", "exact")
        updating, planned = ("updating", "forecast"), ("planned", "forecast")
        print(f"All {len(days)} days, {title}")
        show("fixed cutoff, exact forecast", interval(weeks, loss(*exact)))
        show("fixed cutoff, real forecast", interval(weeks, loss(*fixed)))
        show("planned cutoff, real forecast", interval(weeks, loss(*planned)))
        show("updating cutoff, real forecast", interval(weeks, loss(*updating)))
        show("gain of updating over fixed", interval(weeks, gain(updating, fixed)))
        show("gain of planned over fixed", interval(weeks, gain(planned, fixed)))
        better = lambda a, b, t: int((t[f"{a[0]}{end}|{a[1]}"] > t[f"{b[0]}{end}|{b[1]}"]).sum())
        print(f"  updating better in {better(updating, fixed, weeks)} of {len(weeks)} weeks and on "
              f"{better(updating, fixed, days)} days, planned better on {better(planned, fixed, days)} days")
        new = days[days["day"] < 128].sum()
        print(f"  50 new days: fixed {100 * loss(*fixed)(new):.1f}%, updating {100 * loss(*updating)(new):.1f}%")


def main():
    report = json.loads((RESULTS / "rolling_test.json").read_text())
    losses = pd.read_csv(RESULTS / "losses.csv")
    days = pd.read_csv(RESULTS / "daily_values.csv")
    check_expectations(report, losses)
    check_all_days(days[np.isclose(days["share"], 0.05)])


if __name__ == "__main__":
    main()
