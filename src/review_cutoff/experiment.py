"""Step 3: compare the review policies and test the three hypotheses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import policies, theory
from .dynamic_programming import DynamicProgramming
from .evaluation import (Estimates, EvaluationDays, interval, load_scored_transactions,
                         record_test_opening)
from .q_learning import QLearning
from .settings import (MAX_GAP, MIN_RECOVERED, OTHER_SETTINGS, Q_LEARNING_SEEDS, SEED, VOLUME_RATIOS)

FORECAST = "forecast"      # the volume model's own forecast, as opposed to an imposed error


def run_setting(estimates, with_q_learning=False, **setting):
    """All policies under one setting. Returns the table of losses, the hypotheses and daily values."""
    days = EvaluationDays(estimates, **setting)
    B, benefits = days.B, days.benefits
    rows, daily = [], {}

    def add(policy, theta, reviewed, seed=""):
        rows.append({"policy": policy, "theta": theta, "seed": seed, **days.loss(reviewed)})
        daily[policy, theta] = days.value(reviewed)

    add("end-of-day ranking", "", days.ranking)
    dynamic = DynamicProgramming(benefits, B, days.volume.max())
    add("dynamic programming", "", [dynamic(x) for x in days.x])
    if with_q_learning:
        for k in range(Q_LEARNING_SEEDS):
            learned = QLearning(benefits, B, estimates.training_volumes, estimates.arrival_profile, SEED + k)
            add("Q-learning", "", [learned(x, t) for x, t in zip(days.x, days.time)], k)

    # imposed forecast errors: the planner is told n / theta
    for theta in VOLUME_RATIOS:
        planned = days.volume / theta
        add("random review", theta, days.random(planned))
        add("fixed cutoff", theta, days.fixed(planned))
        add("updating cutoff", theta, days.updating(planned))

    # the volume model's own forecast
    plans = days.best_plans()
    add("fixed cutoff", FORECAST, days.fixed(days.corrected_forecast))
    add("planned cutoff", FORECAST, days.fixed(plans))
    add("updating cutoff", FORECAST, days.updating(days.corrected_forecast))

    hypotheses = {
        "B": B,
        "positive_share": benefits.positive_share,
        "H1": test_formula(days, daily),
        "H2": test_updating(days, daily),
        "H3": test_planned_cutoff(days, daily, plans),
    }
    return pd.DataFrame(rows), hypotheses, daily_table(days, daily)


def test_formula(days, daily):
    """H1: Theorem 1(b) predicts the loss of the fixed cutoff to within 3 points."""
    result = {}
    for theta in VOLUME_RATIOS:
        fixed = daily["fixed cutoff", theta]
        measured = 1 - fixed.sum() / days.best.sum()
        large_day = theory.predicted_loss(days.benefits, days.volume, days.B, theta)
        upper_bound = theory.predicted_loss(days.benefits, days.volume, days.B, theta, finite_day=True)
        value, best = np.array([theory.predicted_values(days.benefits, n, days.B, theta) for n in days.volume]).T
        result[theta] = {
            "measured": measured,
            "predicted": large_day,
            "gap": abs(measured - large_day),
            "predicted_finite_day": upper_bound,
            "gap_finite_day": abs(measured - upper_bound),
            "mean_absolute_daily_gap": float(np.abs((1 - value / best) - (1 - fixed / days.best)).mean()),
        }
    supported = max(r["gap"] for r in result.values()) <= MAX_GAP
    return {"supported": bool(supported), "by_theta": result}


def test_updating(days, daily):
    """H2: the updating cutoff recovers at least half of the loss, averaged over the ratios."""
    recovered, samples = {}, []
    s = days.samples
    for theta in VOLUME_RATIOS:
        fixed, updating = daily["fixed cutoff", theta], daily["updating cutoff", theta]
        recovered[theta] = (updating.sum() - fixed.sum()) / (days.best.sum() - fixed.sum())
        samples.append((updating[s].sum(1) - fixed[s].sum(1)) / (days.best[s].sum(1) - fixed[s].sum(1)))
    average = float(np.mean(list(recovered.values())))
    return {"supported": bool(average >= MIN_RECOVERED), "recovered": average,
            "interval": interval(np.mean(samples, axis=0)), "by_theta": recovered}


def test_planned_cutoff(days, daily, plans):
    """H3: the planned cutoff of Proposition 3 earns more than the fixed cutoff."""
    gain = (daily["planned cutoff", FORECAST] - daily["fixed cutoff", FORECAST]) / days.best.mean()
    low, high = interval(gain[days.samples].mean(1))
    return {"supported": bool(low > 0), "mean_difference": float(gain.mean()), "interval": [low, high],
            "plan_ratio": float((plans / days.corrected_forecast).mean())}


def daily_table(days, daily):
    columns = {f"{policy}|{theta}": value for (policy, theta), value in daily.items()
               if policy in ("fixed cutoff", "updating cutoff", "planned cutoff")}
    return pd.DataFrame({"day": days.estimates.evaluation_days, "actions": days.volume,
                         "forecast": days.forecast, "ranking": days.best, **columns})


def changed_benefits(estimates, recent_windows=(7, 14), **setting):
    """Exploratory: what if the benefits have changed since the cutoff was set (Corollary 3)?

    Predictions for the loss of the fixed cutoff:
      earlier_days         benefits of the estimation days, as in H1
      same_days            benefits of the evaluation days, which are known only afterwards
      same_days_own_count  as same_days, with each day's own number above the cutoff
      recent_k             cutoff and prediction both come from the k days before each day
    """
    days = EvaluationDays(estimates, **setting)
    B, old = days.B, days.benefits
    new = theory.Benefits(np.concatenate(days.x))
    best = days.best.sum()
    result = {}
    for theta in VOLUME_RATIOS:
        totals = {k: np.zeros(2) for k in ("earlier_days", "same_days", "same_days_own_count")}
        above_plan, value = [], 0.0
        for x in days.x:
            n = len(x)
            cutoff = old.Q(min(B * theta / n, 1))
            value += x[policies.fixed_cutoff(x, B, cutoff)].sum()
            share = max(new.share_above(cutoff), 1 / new.size)
            count = max(int((x > cutoff).sum()), 1)
            totals["earlier_days"] += theory.predicted_values(old, n, B, theta)
            totals["same_days"] += min(n * share, B) * new.M(share), B * new.M(B / n)
            totals["same_days_own_count"] += min(count, B) * new.M(share), B * new.M(min(share * B / count, 1))
            above_plan.append(count / (B * theta))
        row = {"measured": 1 - value / best}
        row.update({k: float(1 - fixed / ranking) for k, (fixed, ranking) in totals.items()})
        row["above_cutoff_against_plan"] = [float(f(above_plan)) for f in (np.mean, np.min, np.max)]
        for k in recent_windows:
            row[f"recent_{k}_measured"], row[f"recent_{k}_predicted"] = recent_days(days, theta, k, best)
        row["inside_theorem"] = bool(max(B * theta / n for n in days.volume) < old.positive_share)
        result[theta] = row
    return result


def recent_days(days, theta, window, best):
    """Measured and predicted loss if the benefits come from the last `window` days."""
    all_days = sorted(days.benefit_by_day)
    position = {d: i for i, d in enumerate(all_days)}
    value, predicted = 0.0, np.zeros(2)
    for d, x in zip(days.estimates.evaluation_days, days.x):
        past = all_days[position[d] - window:position[d]]
        benefits = theory.Benefits(np.concatenate([days.benefit_by_day[j] for j in past]))
        cutoff = benefits.Q(min(days.B * theta / len(x), 1))
        value += x[policies.fixed_cutoff(x, days.B, cutoff)].sum()
        predicted += theory.predicted_values(benefits, len(x), days.B, theta)
    return 1 - value / best, float(1 - predicted[0] / predicted[1])


def calibration_groups(estimates, groups=10):
    """Mean predicted risk and observed fraud share in groups of equal size."""
    t = estimates.transactions
    t = t[t.day.isin(estimates.evaluation_days)]
    by_group = t.groupby(pd.qcut(t.risk, groups, duplicates="drop"), observed=True)
    return [[float(p), float(h)] for p, h in zip(by_group.risk.mean(), by_group.fraud.mean())]


def run(work_dir, out_dir, on_test_days=False):
    """Main experiment, on the practice days or on the locked test days."""
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if on_test_days:
        record_test_opening(work_dir, out_dir)
    estimates = Estimates(load_scored_transactions(work_dir, on_test_days), on_test_days)

    losses, results, daily = run_setting(estimates, with_q_learning=True)
    days = EvaluationDays(estimates)
    results["curve"] = [[float(t), theory.predicted_loss(days.benefits, days.volume, days.B, t)]
                        for t in np.linspace(0.6, 2, 71)]
    results["calibration"] = calibration_groups(estimates)
    results["changed_benefits"] = changed_benefits(estimates)
    results["volume_model"] = {"chosen": estimates.volume_model, "error": estimates.volume_errors,
                               "evaluation_days": len(days.volume)}

    other_losses = []
    for name, values in OTHER_SETTINGS.items():
        for value in values:
            table, hypotheses, _ = run_setting(estimates, **{name: value})
            table.insert(0, "setting", f"{name}={value}")
            other_losses.append(table)
            results[f"{name}={value}"] = {k: hypotheses[k] for k in ("B", "H1", "H2", "H3")}

    losses.to_csv(out_dir / "losses.csv", index=False, float_format="%.6f")
    daily.to_csv(out_dir / "daily_values.csv", index=False, float_format="%.4f")
    pd.concat(other_losses).to_csv(out_dir / "losses_other_settings.csv", index=False, float_format="%.6f")
    (out_dir / "hypotheses.json").write_text(json.dumps(results, indent=1))
    print_summary(results, on_test_days)


def print_summary(results, on_test_days):
    print("TEST DAYS" if on_test_days else "PRACTICE RUN on validation days", "| B =", results["B"])
    print(f"{'theta':>6} {'measured':>9} {'predicted':>10} {'recovered':>10}")
    for theta, r in results["H1"]["by_theta"].items():
        recovered = results["H2"]["by_theta"][theta]
        print(f"{theta:>6} {r['measured']:>9.3f} {r['predicted']:>10.3f} {recovered:>10.2f}")
    for name in ("H1", "H2", "H3"):
        print(name, "met" if results[name]["supported"] else "not met")
