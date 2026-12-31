"""Exploratory checks, planned after the test results were known (marked with a dagger in the paper).

    updating_rule      which part of the updating rule does the work (practice days only)
    formula            measured loss against four versions of the prediction
    joint_uncertainty  days behind the prediction and evaluation days resampled together
    fraud_labels       the main results with actual fraud labels
    risk_scores        quality of the risk scores
    cutoff_ratio       w = cutoff / average benefit above it (Theorem 2)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import theory
from .dynamic_programming import threshold_table
from .evaluation import (Estimates, EvaluationDays, bootstrap_ratio, interval, load_scored_transactions,
                         record_test_opening)
from .experiment import FORECAST, changed_benefits
from .policies import cutoff_from_reviews_left, revised_volume
from .q_learning import QLearning
from .settings import MAX_GAP, Q_LEARNING_SEEDS, REVIEW_SHARE, SEED, VOLUME_RATIOS

EXACT = "exact"            # the planner knows the volume of the day
SHARES = (0.0025, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15)
OTHER_SETTINGS = [("review_share", 0.01), ("review_share", 0.02), ("review_share", 0.10),
                  ("review_cost", 2.0), ("review_cost", 8.0),
                  ("catch_rate", 0.80), ("catch_rate", 0.98), ("amount_cap", 0.99)]


# Parts of the updating rule
@njit(cache=True)
def _cutoff_from_share(x, share, B, sorted_benefits):
    """Cutoff Q(share[i]), whatever number of reviews is left."""
    reviewed = np.zeros(len(x), np.bool_)
    left, size = B, len(sorted_benefits)
    for i in range(len(x)):
        if left == 0:
            break
        k = int(share[i] * size)
        if x[i] > (sorted_benefits[k] if k < size else 0.0):
            reviewed[i] = True
            left -= 1
    return reviewed


@njit(cache=True)
def _best_thresholds(x, still_to_come, B, table):
    """Thresholds of dynamic programming, for an estimated number of actions still to come."""
    reviewed = np.zeros(len(x), np.bool_)
    left, last = B, table.shape[0] - 1
    for i in range(len(x)):
        if left == 0:
            break
        r = min(max(still_to_come[i], 0.0), last)
        k = min(int(r), last - 1)
        w = r - k
        if x[i] > (1 - w) * table[k, left] + w * table[k + 1, left]:
            reviewed[i] = True
            left -= 1
    return reviewed


def updating_rule(days):
    """Loss of the full updating rule and of versions with one part removed."""
    e, B, values = days.estimates, days.B, days.benefits.values
    weight = e.forecast_weight
    arrived_share = [np.maximum(e.arrival_profile(t), 1e-6) for t in days.time]
    arrived = [np.arange(1, n + 1) for n in days.volume]
    per_day = list(zip(days.x, arrived_share, arrived))
    largest = max(days.volume.max() / min(VOLUME_RATIOS), days.corrected_forecast.max())
    table = threshold_table(int(largest * 1.3) + 10, B, values, days.benefits.cumulative)

    def without_volume_update(planned):
        return [cutoff_from_reviews_left(x, 1 + m * (1 - a), B, values)
                for (x, a, _), m in zip(per_day, planned)]

    def without_reset(planned):
        return [_cutoff_from_share(x, np.minimum(B / revised_volume(m, weight, a, i), 1), B, values)
                for (x, a, i), m in zip(per_day, planned)]

    def best_thresholds_forecast(planned):
        return [_best_thresholds(x, m * (1 - a), B, table) for (x, a, _), m in zip(per_day, planned)]

    def best_thresholds_revised(planned):
        return [_best_thresholds(x, revised_volume(m, weight, a, i) * (1 - a), B, table)
                for (x, a, i), m in zip(per_day, planned)]

    rules = {
        "fixed cutoff": days.fixed,
        "full rule": days.updating,
        "without volume update": without_volume_update,
        "without reset": without_reset,
        "best thresholds, forecast only": best_thresholds_forecast,
        "best thresholds, volume revised": best_thresholds_revised,
    }
    plans = {theta: days.volume / theta for theta in VOLUME_RATIOS}
    plans[FORECAST] = days.corrected_forecast
    plans[EXACT] = days.volume.astype(float)
    rows = [{"rule": name, "theta": theta, **days.loss(rule(plan))}
            for name, rule in rules.items() for theta, plan in plans.items()]

    # rules that do not use a daily forecast
    arrivals_only = [cutoff_from_reviews_left(x, 1 + i / a * (1 - a), B, values) for x, a, i in per_day]
    past = e.volume[e.estimation_days].to_numpy(float)
    usual = past.mean()
    usual_weight = 1 / max((past / usual).var(), 1e-4)
    usual_volume = [cutoff_from_reviews_left(x, 1 + revised_volume(usual, usual_weight, a, i) * (1 - a), B, values)
                    for x, a, i in per_day]
    rows.append({"rule": "arrivals only", "theta": "none", **days.loss(arrivals_only)})
    rows.append({"rule": "usual volume in place of a forecast", "theta": "none", **days.loss(usual_volume)})
    volumes = {"training": e.training_volumes, "recent": e.volume[e.estimation_days].to_numpy()}
    for name, v in volumes.items():
        for k in range(Q_LEARNING_SEEDS):
            learned = QLearning(days.benefits, B, v, e.arrival_profile, SEED + k)
            reviewed = [learned(x, t) for x, t in zip(days.x, days.time)]
            rows.append({"rule": f"Q-learning, {name} volumes", "theta": "none", "seed": k, **days.loss(reviewed)})
    return rows


# The formula
def formula(days, planned):
    """Measured loss of the fixed cutoff and four predictions of it.

    theorem_1            Theorem 1(b)
    zero_cutoff_case     the planned share is at most P(X > 0), Corollary 3
    same_days            benefits of the evaluation days, Corollary 3
    same_days_own_count  also with each day's own number above the cutoff
    """
    old, B = days.benefits, days.B
    new = theory.Benefits(np.concatenate(days.x))
    totals = {k: np.zeros(2) for k in ("theorem_1", "zero_cutoff_case", "same_days", "same_days_own_count")}
    for x, n, m in zip(days.x, days.volume, planned):
        rho = min(B / m, 1)
        capped = min(rho, old.positive_share)
        best = B * old.M(B / n)
        cutoff = old.Q(rho)
        share = max(new.share_above(cutoff), 1 / new.size)
        count = max(int((x > cutoff).sum()), 1)
        totals["theorem_1"] += min(n * rho, B) * old.M(rho), best
        totals["zero_cutoff_case"] += min(n * capped, B) * old.M(capped), best
        totals["same_days"] += min(n * share, B) * new.M(share), B * new.M(B / n)
        totals["same_days_own_count"] += min(count, B) * new.M(share), B * new.M(min(share * B / count, 1))
    return {
        **days.loss(days.fixed(planned)),
        "predicted": {k: float(1 - fixed / best) for k, (fixed, best) in totals.items()},
        "days_with_zero_cutoff": int((B / np.asarray(planned) >= old.positive_share).sum()),
    }


def formula_all_plans(days):
    result = {str(theta): formula(days, days.volume / theta) for theta in VOLUME_RATIOS}
    result[EXACT] = formula(days, days.volume.astype(float))
    return result


def joint_uncertainty(days, draws=1000):
    """Resample the estimation days (behind the prediction) and the evaluation days together."""
    rng = np.random.default_rng(SEED + 1)
    past = [days.benefit_by_day[d] for d in days.estimates.estimation_days]
    fixed = np.array([days.value(days.fixed(days.volume / theta)) for theta in VOLUME_RATIOS])
    predictions, gaps = [], []
    for _ in range(draws):
        benefits = theory.Benefits(np.concatenate([past[i] for i in rng.integers(len(past), size=len(past))]))
        pick = rng.integers(len(days.volume), size=len(days.volume))
        predicted = np.array([theory.predicted_loss(benefits, days.volume[pick], days.B, theta)
                              for theta in VOLUME_RATIOS])
        measured = 1 - fixed[:, pick].sum(1) / days.best[pick].sum()
        predictions.append(predicted)
        gaps.append(measured - predicted)
    predictions, gaps = np.array(predictions), np.array(gaps)
    return {
        "prediction": {str(t): interval(predictions[:, i]) for i, t in enumerate(VOLUME_RATIOS)},
        "gap": {str(t): interval(gaps[:, i]) for i, t in enumerate(VOLUME_RATIOS)},
        "all_within_limit": float((np.abs(gaps) <= MAX_GAP).all(1).mean()),
    }


# Fraud labels
def fraud_labels(days):
    """Hypotheses and gains when benefits use the actual fraud labels."""
    best, s = days.best_labels, days.samples
    by_theta = {}
    for theta in VOLUME_RATIOS:
        fixed = days.value(days.fixed(days.volume / theta), labels=True)
        updating = days.value(days.updating(days.volume / theta), labels=True)
        predicted = theory.predicted_loss(days.benefits, days.volume, days.B, theta)
        by_theta[str(theta)] = {
            "predicted": predicted,
            "measured": float(1 - fixed.sum() / best.sum()),
            "gap_interval": interval(1 - bootstrap_ratio(fixed, best, s) - predicted),
            "recovered": float((updating.sum() - fixed.sum()) / (best.sum() - fixed.sum())),
        }

    def gain(better, base, total):
        difference = better - base
        return {"points": float(difference.mean() / total.mean()),
                "interval": interval(difference[s].mean(1) / total.mean())}

    reviewed = {"fixed": days.fixed(days.corrected_forecast), "planned": days.fixed(days.best_plans()),
                "updating": days.updating(days.corrected_forecast)}
    value = {k: days.value(z, labels=True) for k, z in reviewed.items()}
    value_risk = {k: days.value(z) for k, z in reviewed.items()}
    return {
        "H1": by_theta,
        "recovered_average": float(np.mean([r["recovered"] for r in by_theta.values()])),
        "planned_minus_fixed": gain(value["planned"], value["fixed"], best),
        "updating_minus_fixed": gain(value["updating"], value["fixed"], best),
        "updating_minus_fixed_predicted_risk": gain(value_risk["updating"], value_risk["fixed"], days.best),
    }


def risk_scores(estimates):
    result = {}
    for name, chosen in (("estimation_days", estimates.estimation_days),
                         ("evaluation_days", estimates.evaluation_days)):
        t = estimates.transactions
        t = t[t.day.isin(chosen)]
        top = t.risk >= t.risk.quantile(0.9)
        result[name] = {
            "rows": len(t),
            "fraud_share": float(t.fraud.mean()),
            "auc": roc_auc_score(t.fraud, t.risk),
            "average_precision": average_precision_score(t.fraud, t.risk),
            "brier_calibrated": brier_score_loss(t.fraud, t.risk),
            "brier_raw": brier_score_loss(t.fraud, t.raw_risk),
            "top_tenth": {"predicted": float(t.risk[top].mean()), "observed": float(t.fraud[top].mean())},
        }
    return result


def cutoff_ratio(days):
    """w = cutoff / average benefit above it. Busy days are worse when w is below one half."""
    def at(benefits, r):
        cutoff, average = float(benefits.Q(r)), float(benefits.M(r))
        return {"share": float(r), "cutoff": cutoff, "average_above": average, "w": cutoff / average}
    new = theory.Benefits(np.concatenate(days.x))
    return {"estimation_days": [at(days.benefits, r) for r in SHARES],
            "evaluation_days": [at(new, r) for r in SHARES],
            "at_mean_share": at(days.benefits, float((days.B / days.volume).mean()))}


# All together
def check_period(estimates, with_updating_rule):
    days = EvaluationDays(estimates)
    result = {"B": days.B, "days": len(days.volume), "positive_share": days.benefits.positive_share}
    if with_updating_rule:
        result["updating_rule"] = updating_rule(days)
    result["formula"] = {**formula_all_plans(days), FORECAST: formula(days, days.corrected_forecast)}
    result["joint_uncertainty"] = joint_uncertainty(days)
    result["fraud_labels"] = fraud_labels(days)
    result["risk_scores"] = risk_scores(estimates)
    result["cutoff_ratio"] = cutoff_ratio(days)

    result["other_settings"] = {}
    for name, value in OTHER_SETTINGS:
        other = EvaluationDays(estimates, **{name: value})
        share = value if name == "review_share" else REVIEW_SHARE
        entry = {"formula": formula_all_plans(other), "w": float(other.benefits.Q(share) / other.benefits.M(share))}
        if name == "review_share":
            entry["fraud_labels"] = fraud_labels(other)
            entry["changed_benefits"] = changed_benefits(estimates, review_share=value)
        result["other_settings"][f"{name}={value}"] = entry
    return result, daily_counts(days)


def daily_counts(days):
    """Daily values and numbers above the cutoff, with an exact and with the real forecast."""
    table = pd.DataFrame({"day": days.estimates.evaluation_days, "actions": days.volume,
                          "forecast": days.corrected_forecast, "ranking": days.best,
                          "ranking|labels": days.best_labels})
    for name, planned in ((EXACT, days.volume.astype(float)), (FORECAST, days.corrected_forecast)):
        for policy, reviewed in (("fixed", days.fixed(planned)), ("updating", days.updating(planned))):
            table[f"{policy}|{name}"] = days.value(reviewed)
            table[f"{policy}|{name}|labels"] = days.value(reviewed, labels=True)
        table[f"above_cutoff|{name}"] = [int((x > days.benefits.Q(min(days.B / m, 1))).sum())
                                         for x, m in zip(days.x, planned)]
    return table


def run(work_dir, out_dir):
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, on_test_days in (("practice", False), ("test", True)):
        if on_test_days:
            record_test_opening(work_dir, out_dir)
        estimates = Estimates(load_scored_transactions(work_dir, on_test_days), on_test_days)
        results[name], daily = check_period(estimates, with_updating_rule=not on_test_days)
        daily.to_csv(out_dir / f"daily_{name}.csv", index=False, float_format="%.4f")
        print(f"\n{name.upper()} (exploratory)")
        for plan, r in results[name]["formula"].items():
            print(f"  {plan:>8}: measured {r['loss']:.3f}, predicted {r['predicted']['theorem_1']:.3f}")
    (out_dir / "extra_checks.json").write_text(json.dumps(results, indent=1, default=float))
