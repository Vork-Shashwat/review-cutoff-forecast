"""Rolling test over five periods, added after the main test (rules in docs/rolling_test_rules.md).

Each period has its own training days, estimation weeks and evaluation weeks. The models are
trained again for every period with the code and settings of the main test.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import policies, risk_model, theory
from .evaluation import Estimates, EvaluationDays, bootstrap_ratio, interval, load_scored_transactions
from .experiment import changed_benefits
from .extra_checks import joint_uncertainty, risk_scores
from .settings import BOOTSTRAP_SAMPLES, SEED, VOLUME_RATIOS

FIRST_TRAINING_WEEKS, ESTIMATION_WEEKS, EVALUATION_WEEKS, PERIODS = 7, 4, 3, 5
SHARES = (0.05, 0.01, 0.02, 0.10)
RECENT_DAYS = 7
EXACT, FORECAST = "exact", "forecast"


def period_parts(days):
    """For each period, a Series day -> train, valid or test. Later days are left out."""
    days = np.asarray(days)
    result = []
    for k in range(PERIODS):
        train = 7 * (FIRST_TRAINING_WEEKS + EVALUATION_WEEKS * k)
        valid = train + 7 * ESTIMATION_WEEKS
        test = valid + 7 * EVALUATION_WEEKS
        if test > len(days):
            raise SystemExit(f"Stopped: period {k + 1} needs {test} days, the file has {len(days)}")
        sizes = [train, valid - train, test - valid]
        result.append(pd.Series(np.repeat(["train", "valid", "test"], sizes), index=days[:test]))
    return result


# The wider bound
def variance_factor(counts, shares):
    """Variance of the number of actions above the cutoff, relative to independent draws."""
    counts, shares = np.asarray(counts, float), np.asarray(shares, float)
    return float(counts.var(ddof=1) / (counts.mean() * (1 - shares.mean())))


def reviews_used(mean, factor, share, B):
    """E[min(D, B)] for a normal D with this mean and variance factor * mean * (1 - share)."""
    spread = np.sqrt(factor * mean * (1 - share))
    z = (B - mean) / spread
    return mean * stats.norm.cdf(z) - spread * stats.norm.pdf(z) + B * stats.norm.sf(z)


def wider_bound(benefits, volumes, B, theta, factor):
    """The "wider bound" of docs/rolling_test_rules.md, for days that vary more than independent draws.

    It treats the number above the cutoff as normal, so it is an approximation. The paper
    calls it the normal approximation.
    """
    fixed = best = 0.0
    for n in volumes:
        share = min(B * theta / n, 1)
        fixed += reviews_used(n * share, factor, share, B) * benefits.M(share)
        best += B * benefits.M(B / n)
    return float(1 - fixed / best)


def factor_on_estimation_days(days):
    """The variance factor on the estimation days, with an exact forecast."""
    past = [days.benefit_by_day[d] for d in days.estimates.estimation_days]
    shares = [min(days.B / len(x), 1) for x in past]
    counts = [(x > days.benefits.Q(r)).sum() for x, r in zip(past, shares)]
    return variance_factor(counts, shares)


# Policies
def recent_benefits(days):
    """For each evaluation day, the distribution of the benefits of the 7 days before it."""
    all_days = sorted(days.benefit_by_day)
    position = {d: i for i, d in enumerate(all_days)}
    return [theory.Benefits(np.concatenate(
        [days.benefit_by_day[j] for j in all_days[position[d] - RECENT_DAYS:position[d]]]))
        for d in days.estimates.evaluation_days]


def all_policies(days):
    """Reviewed actions of every policy and forecast."""
    e, B, recent = days.estimates, days.B, recent_benefits(days)
    plans = {theta: days.volume / theta for theta in VOLUME_RATIOS}
    plans[EXACT] = days.volume.astype(float)
    plans[FORECAST] = days.corrected_forecast
    reviewed = {}
    for name, planned in plans.items():
        reviewed["fixed", name] = days.fixed(planned)
        reviewed["updating", name] = days.updating(planned)
        reviewed["fixed, last 7 days", name] = [
            policies.fixed_cutoff(x, B, b.Q(min(B / m, 1))) for x, b, m in zip(days.x, recent, planned)]
        reviewed["updating, last 7 days", name] = [
            policies.updating_cutoff(x, t, B, m, b, e.arrival_profile, e.forecast_weight)
            for x, t, b, m in zip(days.x, days.time, recent, planned)]
    reviewed["planned", FORECAST] = days.fixed(days.best_plans())
    return reviewed


def fraud_above_cutoff(days):
    """Predicted and observed fraud among the actions above the cutoff, with an exact forecast."""
    t = days.estimates.transactions
    rows = t.groupby("day").indices
    risk, fraud, amount = (t[c].to_numpy("float64") for c in ("risk", "fraud", "amount"))
    chosen = np.concatenate([rows[d][x > days.benefits.Q(min(days.B / len(x), 1))]
                             for d, x in zip(days.estimates.evaluation_days, days.x)])
    p, y, s = risk[chosen], fraud[chosen], amount[chosen]
    groups = np.array_split(np.argsort(p), 5)
    return {"actions": len(chosen), "predicted": float(p.mean()), "observed": float(y.mean()),
            "predicted_amount": float((p * s).mean()), "observed_amount": float((y * s).mean()),
            "groups": [[float(p[g].mean()), float(y[g].mean())] for g in groups]}


# One setting
def predictions(days):
    """Theorem 1(b), the bound for independent draws, and the normal approximation ("wider")."""
    factor = factor_on_estimation_days(days)
    counts = [(x > days.benefits.Q(min(days.B / len(x), 1))).sum() for x in days.x]
    result = {"factor_before": factor,
              "factor_observed": variance_factor(counts, np.minimum(days.B / days.volume, 1)),
              "above_cutoff_against_plan": float(np.mean(counts) / days.B)}
    for theta in (*VOLUME_RATIOS, 1.0):
        result[str(theta)] = {
            "large_day": theory.predicted_loss(days.benefits, days.volume, days.B, theta),
            "independent": theory.predicted_loss(days.benefits, days.volume, days.B, theta, finite_day=True),
            "wider": wider_bound(days.benefits, days.volume, days.B, theta, factor)}
    return result


def check_setting(estimates, share):
    """All losses under one capacity, with the daily values behind them."""
    days = EvaluationDays(estimates, review_share=share)
    losses, daily = [], {("ranking", ""): days.best, ("ranking, labels", ""): days.best_labels}
    for (policy, forecast), reviewed in all_policies(days).items():
        losses.append({"share": share, "policy": policy, "forecast": forecast, **days.loss(reviewed)})
        daily[policy, forecast] = days.value(reviewed)
        daily[f"{policy}, labels", forecast] = days.value(reviewed, labels=True)
    r = share
    summary = {
        "B": days.B, "days": len(days.volume), "positive_share": days.benefits.positive_share,
        "w": float(days.benefits.Q(r) / days.benefits.M(r)),
        "forecast_ratio_mean": float(estimates.forecast_ratio.mean()),
        "forecast_ratio_variance": float(estimates.forecast_ratio.var()),
        "forecast_error": float(np.abs(days.corrected_forecast / days.volume - 1).mean()),
        "predictions": predictions(days),
        "changed_benefits": changed_benefits(estimates, review_share=share),
        "fraud_above_cutoff": fraud_above_cutoff(days),
    }
    if share == SHARES[0]:
        summary["joint_uncertainty"] = joint_uncertainty(days)
    table = pd.DataFrame({f"{p}|{f}" if f != "" else p: v for (p, f), v in daily.items()})
    table.insert(0, "actions", days.volume)
    table.insert(0, "day", estimates.evaluation_days)
    table.insert(0, "share", share)
    return losses, summary, table


def check_estimates(estimates):
    losses, summary, tables = [], {"risk_scores": risk_scores(estimates),
                                   "volume_model": estimates.volume_model}, []
    for share in SHARES:
        rows, summary[str(share)], table = check_setting(estimates, share)
        losses += rows
        tables.append(table)
    return pd.DataFrame(losses), summary, pd.concat(tables, ignore_index=True)


# All periods
def pooled(daily):
    """Loss over all evaluation days, with intervals from resampled weeks."""
    rng, rows = np.random.default_rng(SEED), []
    for share, table in daily.groupby("share"):
        week = (table.day - table.day.min()) // 7
        totals = table.drop(columns=["share", "period", "day", "actions"]).groupby(week).sum()
        samples = rng.integers(len(totals), size=(BOOTSTRAP_SAMPLES, len(totals)))
        for column in totals:
            if column.startswith("ranking"):
                continue
            best = totals["ranking, labels" if ", labels|" in column else "ranking"].to_numpy()
            value = totals[column].to_numpy()
            low, high = interval(1 - bootstrap_ratio(value, best, samples))
            rows.append({"share": share, "policy": column, "weeks": len(totals),
                         "loss": 1 - value.sum() / best.sum(), "low": low, "high": high})
    return pd.DataFrame(rows)


def run(work_dir, out_dir):
    """work_dir holds the prepared data and the model of the main test."""
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, losses, daily = {}, [], []

    for name, on_test_days in (("practice", False), ("main test", True)):
        estimates = Estimates(load_scored_transactions(work_dir, on_test_days), on_test_days)
        table, results[name], _ = check_estimates(estimates)
        losses.append(table.assign(period=name))
        report(name, results[name], table)

    everything = pd.concat([pd.read_parquet(work_dir / f) for f in ("open.parquet", "test_locked.parquet")],
                           ignore_index=True)
    for k, part in enumerate(period_parts(np.sort(everything.day.unique())), start=1):
        start = time.time()
        folder = work_dir / f"period_{k}"
        folder.mkdir(exist_ok=True)
        rows = everything[everything.day.isin(part.index)].copy()
        rows["part"] = rows.day.map(part)
        is_test = rows.part == "test"
        rows[~is_test].to_parquet(folder / "open.parquet")
        rows[is_test].to_parquet(folder / "test_locked.parquet")
        del rows
        risk_model.train(folder)
        estimates = Estimates(load_scored_transactions(folder, include_test=True), on_test_days=True)
        table, results[f"period {k}"], days = check_estimates(estimates)
        results[f"period {k}"]["risk_model"] = json.loads((folder / "risk_report.json").read_text())
        losses.append(table.assign(period=f"period {k}"))
        daily.append(days.assign(period=k))
        shutil.rmtree(folder)
        report(f"period {k}", results[f"period {k}"], table)
        print(f"  {time.time() - start:.0f} s", flush=True)

    daily = pd.concat(daily, ignore_index=True)
    pd.concat(losses).to_csv(out_dir / "losses.csv", index=False, float_format="%.6f")
    daily.to_csv(out_dir / "daily_values.csv", index=False, float_format="%.4f")
    pooled(daily).to_csv(out_dir / "losses_all_periods.csv", index=False, float_format="%.6f")
    (out_dir / "rolling_test.json").write_text(json.dumps(results, indent=1, default=float))


def report(name, summary, table):
    main = table[table.share == SHARES[0]].set_index(["policy", "forecast"]).loss
    predicted = summary[str(SHARES[0])]["predictions"]
    print(f"\n{name.upper()}: B = {summary[str(SHARES[0])]['B']}")
    print(f"{'forecast':>9} {'fixed':>7} {'formula':>8} {'wider':>7} {'updating':>9} {'7 days':>7}")
    for f in (*VOLUME_RATIOS, EXACT, FORECAST):
        p = predicted.get("1.0" if f == EXACT else str(f), {"large_day": np.nan, "wider": np.nan})
        print(f"{f!s:>9} {main['fixed', f]:>7.3f} {p['large_day']:>8.3f} {p['wider']:>7.3f} "
              f"{main['updating', f]:>9.3f} {main['fixed, last 7 days', f]:>7.3f}")
    print("", flush=True)
