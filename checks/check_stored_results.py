"""Comparisons added on 30 December 2026, computed from the stored results.

They were planned after the test, so all of them are exploratory. Run from the project folder:
    python checks/check_stored_results.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from review_cutoff import theory
from review_cutoff.agents import experiment as agents
from review_cutoff.rolling_test import reviews_used, variance_factor

CAPACITY = 174
RATIOS = ("0.6", "0.8", "1.25", "1.5", "2.0")
SAMPLES = 10_000
RESULTS = Path("results")
CHECKS = json.loads((RESULTS / "cards_extra_checks/extra_checks.json").read_text())


def percent(values):
    return ", ".join(f"{100 * float(v):.1f}" for v in np.atleast_1d(values))


def exact_forecast(run):
    """Loss that is left when the planner knows the volume, and why it is there."""
    daily = pd.read_csv(RESULTS / f"cards_{run}/daily_values.csv")
    record = CHECKS[run]["formula"]["exact"]
    counts = pd.read_csv(RESULTS / f"cards_extra_checks/daily_{run}.csv")["above_cutoff|exact"]
    chance = counts.mean() * (1 - counts.mean() / daily.actions)
    bound = np.mean([1 - theory.expected_reviews(n, CAPACITY / n, CAPACITY) / CAPACITY for n in daily.actions])
    print(f"  loss {percent(record['loss'])}, bound of Theorem 1(a) {percent(bound)}, "
          f"with each day's own count {percent(record['predicted']['same_days_own_count'])}")
    print(f"  variance of the number above the cutoff: {counts.var(ddof=1) / chance.mean():.1f} times independent draws")


def one_number_rule(run):
    """Gap of the Pareto formula that has the same w as the data."""
    w = CHECKS[run]["cutoff_ratio"]["at_mean_share"]["w"]
    gaps = [CHECKS[run]["formula"][t]["loss"] - (1 - min(float(t), 1) * float(t) ** (w - 1)) for t in RATIOS]
    print(f"  one-number rule, w = {w:.2f}: gaps {percent(gaps)}")


def normal_approximation(factor):
    """Normal approximation on the test days, with the variance factor of the practice run."""
    volumes = pd.read_csv(RESULTS / "cards_extra_checks/daily_test.csv").actions
    bounds = []
    for ratio in ("0.6", "0.8", "exact", "1.25", "1.5", "2.0"):
        theta = 1.0 if ratio == "exact" else float(ratio)
        kept = (1 - CHECKS["test"]["formula"][ratio]["predicted"]["theorem_1"]) / min(theta, 1)
        used = np.mean([reviews_used(CAPACITY * theta, factor, CAPACITY * theta / n, CAPACITY) for n in volumes])
        bounds.append(1 - used / CAPACITY * kept)
    print(f"  variance factor {factor:.1f} from the practice run, approximation on the test days: {percent(bounds)}")


def practice_factor():
    daily = pd.read_csv(RESULTS / "cards_extra_checks/daily_practice.csv")
    counts = daily["above_cutoff|exact"]
    return variance_factor(counts, counts.mean() / daily.actions)


def last_seven_days(run):
    """Measured loss when the cutoff comes from the benefits of the last seven days."""
    stored = json.loads((RESULTS / f"cards_{run}/hypotheses.json").read_text())["changed_benefits"]
    print(f"  {run}: seven days {percent([stored[t]['recent_7_measured'] for t in RATIOS])}, "
          f"all estimation days {percent([stored[t]['measured'] for t in RATIOS])}")


def shortfall_rule(run):
    """Condition (10): the busy day is worse only if the shortfall is below (1 - 2w) times the error."""
    main = json.loads((RESULTS / f"cards_{run}/hypotheses.json").read_text())
    settings = {"5%": (main["changed_benefits"], CHECKS[run]["cutoff_ratio"]["at_mean_share"]["w"], CHECKS[run]["formula"])}
    for share in (1, 2, 10):
        other = CHECKS[run]["other_settings"][f"review_share={share / 100}"]
        settings[f"{share}%"] = (other["changed_benefits"], other["w"], other["formula"])
    for name, (changed, w, formula) in settings.items():
        shortfall = 1 - np.mean([changed[t]["above_cutoff_against_plan"][0] for t in ("0.8", "1.25")])
        limit = (1 - 2 * w) * 0.2
        right = (shortfall < limit) == (formula["1.25"]["loss"] > formula["0.8"]["loss"])
        print(f"  {run} {name}: w = {w:.2f}, shortfall {percent(shortfall)}, limit {percent(limit)}, "
              f"{'right' if right else 'wrong'} order")


def whole_weeks(run, rng):
    """95% intervals when single days or whole weeks are resampled."""
    d = pd.read_csv(RESULTS / f"cards_extra_checks/daily_{run}.csv")
    quiet = pd.read_csv(RESULTS / f"cards_{run}/daily_values.csv")["fixed cutoff|0.8"]
    n = len(d)
    starts = rng.integers(n, size=(SAMPLES, -(-n // 7)))
    weeks = ((starts[:, :, None] + np.arange(7)) % n).reshape(SAMPLES, -1)[:, :n]
    days = rng.integers(n, size=(SAMPLES, n))
    rows = {
        "fixed cutoff, real forecast": (d.ranking - d["fixed|forecast"], d.ranking),
        "fixed cutoff, exact forecast": (d.ranking - d["fixed|exact"], d.ranking),
        "exact forecast against real one": (d["fixed|exact"] - d["fixed|forecast"], d.ranking),
        "day 20% below forecast against exact one": (d["fixed|exact"] - quiet, d.ranking),
        "gain from updating": (d["updating|forecast"] - d["fixed|forecast"], d.ranking),
        "gain from updating, fraud labels": (d["updating|forecast|labels"] - d["fixed|forecast|labels"],
                                             d["ranking|labels"]),
    }
    for name, (top, bottom) in rows.items():
        top, bottom = top.to_numpy(), bottom.to_numpy()
        limits = [np.quantile(top[s].sum(1) / bottom[s].sum(1), (0.025, 0.975)) for s in (days, weeks)]
        print(f"  {name}: {percent(top.sum() / bottom.sum())}, days [{percent(limits[0])}], weeks [{percent(limits[1])}]")


def directions():
    """Is a day at 1.25 times the forecast worse than one at 0.8 times, as Theorem 2 says for w < 1/2?"""
    right = 0
    for run in ("practice", "test"):
        settings = {"5%": CHECKS[run], **{f"{share}%": CHECKS[run]["other_settings"][f"review_share={share / 100}"]
                                         for share in (1, 2, 10)}}
        for name, record in settings.items():
            quiet, busy = (record["formula"][t] for t in ("0.8", "1.25"))
            right += busy["loss"] > quiet["loss"]
            print(f"  {run} {name}: quiet {percent(quiet['loss'])}, busy {percent(busy['loss'])}, same days' benefits "
                  f"{percent(quiet['predicted']['same_days'])} and {percent(busy['predicted']['same_days'])}")
    print(f"  the busy day was worse in {right} of 8 card settings")


def other_eight_agents():
    """Corollary 3 for each newer agent, with the benefits of the other eight."""
    older, newer = (pd.read_csv(f"data/agents/{name}_agents.csv") for name in ("older", "newer"))
    _, risk, predict = agents.train_risk_score(older)
    planned = theory.Benefits(agents.CATCH_RATE * risk * older.amount.to_numpy() - agents.REVIEW_COST)
    newer = newer.assign(risk=predict(newer))
    capacity = round(0.05 * len(older) / older.agent.nunique())
    benefits = {a: agents.benefit_columns(d.reset_index(drop=True))[0] for a, d in newer.groupby("agent")}
    for ratio in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0):
        value = best = 0
        for name, own in benefits.items():
            others = theory.Benefits(np.concatenate([b for a, b in benefits.items() if a != name]))
            share = float((others.values > agents.cutoff_for(planned, capacity, ratio, len(own))).mean())
            value += theory.expected_reviews(len(own), share, capacity) * others.M(share)
            best += capacity * others.M(capacity / len(own))
        print(f"  ratio {ratio}: predicted loss {percent(1 - value / best)}")


if __name__ == "__main__":
    rng = np.random.default_rng(20261227)
    for run in ("practice", "test"):
        print(f"Cards, {run}")
        exact_forecast(run)
        one_number_rule(run)
        whole_weeks(run, rng)
    print("Busy against quiet days")
    directions()
    print("Shortfall against the plan")
    for run in ("practice", "test"):
        shortfall_rule(run)
    print("Normal approximation for days that vary more than chance")
    normal_approximation(practice_factor())
    print("Cutoff from the last seven days")
    for run in ("practice", "test"):
        last_seven_days(run)
    print("Agents, 5% capacity")
    other_eight_agents()
