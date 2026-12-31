"""Everything needed to score review policies on a set of days."""
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from . import policies, theory
from .features import ridge_logistic
from .risk_model import predict_risk
from .settings import (BOOTSTRAP_SAMPLES, CATCH_RATE, REVIEW_COST, REVIEW_SHARE, SEED)
from .volume_model import forecast_volumes

PACKAGE_DIR = Path(__file__).parent
FROZEN_CODE = ["settings.py", "prepare_data.py", "features.py", "risk_model.py", "volume_model.py",
               "theory.py", "policies.py", "dynamic_programming.py", "q_learning.py",
               "evaluation.py", "experiment.py"]
FROZEN_DATA = ["open.parquet", "test_locked.parquet", "risk_model.joblib"]


def fingerprint(work_dir):
    """SHA-256 of the code, the data and the trained model."""
    digest = hashlib.sha256()
    for path in [PACKAGE_DIR / f for f in FROZEN_CODE] + [work_dir / f for f in FROZEN_DATA]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def record_test_opening(work_dir, out_dir):
    """Write down when the test days were opened. A second run needs the same code and data."""
    record_file = out_dir / "test_opened.json"
    current = fingerprint(work_dir)
    if record_file.exists():
        if json.loads(record_file.read_text())["fingerprint"] != current:
            sys.exit("Refused: the test days were already opened with different code, model or data.")
    else:
        record = {"opened": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "fingerprint": current}
        record_file.write_text(json.dumps(record, indent=1))


def load_scored_transactions(work_dir, include_test=False):
    """Transactions with the raw risk score. The test days are left out unless asked for."""
    table = pd.read_parquet(work_dir / "open.parquet")
    if include_test:
        table = pd.concat([table, pd.read_parquet(work_dir / "test_locked.parquet")], ignore_index=True)
    table["raw_risk"] = predict_risk(joblib.load(work_dir / "risk_model.joblib"), table)
    table = table.rename(columns={"TransactionAmt": "amount", "isFraud": "fraud"})
    return table[["day", "time", "part", "raw_risk", "amount", "fraud"]]


def interval(samples):
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def bootstrap_ratio(numerator, denominator, samples):
    return numerator[samples].sum(1) / denominator[samples].sum(1)


class Estimates:
    """Everything that is estimated before the evaluation days start.

    Practice: the first half of the validation days gives the estimates, the second
    half is evaluated. Test: all validation days give the estimates and the test days
    are evaluated.
    """

    def __init__(self, transactions, on_test_days):
        self.transactions = transactions
        days = np.sort(transactions.day.unique())
        part = transactions.groupby("day").part.first()[days]
        train, valid = days[part == "train"], days[part == "valid"]
        if on_test_days:
            self.estimation_days, self.evaluation_days = valid, days[part == "test"]
        else:
            half = len(valid) // 2
            self.estimation_days, self.evaluation_days = valid[:half], valid[half:]

        self.training = transactions[transactions.part == "train"]
        self.volume = transactions.groupby("day").size()
        self.training_volumes = self.volume[train].to_numpy()
        self.arrival_profile = policies.ArrivalProfile(self.training.time.to_numpy())

        self.forecast, self.volume_model, self.volume_errors = forecast_volumes(
            self.volume, len(train), len(self.estimation_days))
        ratio = self.volume[self.estimation_days] / self.forecast[self.estimation_days]
        self.forecast_ratio = ratio.to_numpy()                      # actual / forecast on past days
        self.forecast_weight = 1 / max(self.forecast_ratio.var(), 1e-4)
        self._calibrate()

    def _calibrate(self):
        """Two-parameter logistic calibration of the raw scores on the estimation days."""
        def log_odds(risk):
            return logit(np.clip(risk.to_numpy(), 1e-6, 1 - 1e-6))[:, None]
        t = self.transactions
        past = t[t.day.isin(self.estimation_days)]
        fit = ridge_logistic(1e-6).fit(log_odds(past.raw_risk), past.fraud)
        t["risk"] = fit.predict_proba(log_odds(t.raw_risk))[:, 1]


class EvaluationDays:
    """The evaluation days under one setting of capacity, catch rate, cost and amount cap."""

    def __init__(self, estimates, review_share=REVIEW_SHARE, catch_rate=CATCH_RATE,
                 review_cost=REVIEW_COST, amount_cap=None):
        self.estimates = estimates
        self.B = max(int(round(review_share * estimates.training_volumes.mean())), 1)

        t = estimates.transactions
        amount = t.amount
        if amount_cap is not None:
            amount = np.minimum(amount, estimates.training.amount.quantile(amount_cap))
        amount = amount.to_numpy("float64")
        benefit = catch_rate * t.risk.to_numpy() * amount - review_cost           # with predicted risk
        label_benefit = catch_rate * t.fraud.to_numpy() * amount - review_cost    # with the fraud labels

        rows = t.groupby("day").indices
        self.benefit_by_day = {d: benefit[rows[d]] for d in rows}
        self.benefits = theory.Benefits(benefit[t.day.isin(estimates.estimation_days)])

        days = estimates.evaluation_days
        times = t.time.to_numpy()
        self.x = [benefit[rows[d]] for d in days]
        self.x_labels = [label_benefit[rows[d]] for d in days]
        self.time = [times[rows[d]] for d in days]
        self.volume = np.array([len(x) for x in self.x])
        self.forecast = estimates.forecast[days].to_numpy()
        self.corrected_forecast = self.forecast * estimates.forecast_ratio.mean()

        self.ranking = [policies.end_of_day_ranking(x, self.B) for x in self.x]
        self.best = self.value(self.ranking)
        self.best_labels = self.value(self.ranking, labels=True)

        self.rng = np.random.default_rng(SEED)
        self.samples = self.rng.integers(len(days), size=(BOOTSTRAP_SAMPLES, len(days)))

    # Policies on all days
    def fixed(self, planned_volumes):
        return [policies.fixed_cutoff(x, self.B, self.benefits.Q(min(self.B / m, 1)))
                for x, m in zip(self.x, planned_volumes)]

    def updating(self, planned_volumes):
        e = self.estimates
        return [policies.updating_cutoff(x, t, self.B, m, self.benefits, e.arrival_profile, e.forecast_weight)
                for x, t, m in zip(self.x, self.time, planned_volumes)]

    def random(self, planned_volumes):
        return [policies.random_review(x, self.B, m, self.rng) for x, m in zip(self.x, planned_volumes)]

    def best_plans(self):
        """Planning volume of Proposition 3 for each day."""
        ratio = self.estimates.forecast_ratio
        return np.array([theory.best_planning_volume(self.benefits, f * ratio, self.B) for f in self.forecast])

    # Scores
    def value(self, reviewed, labels=False):
        """Total benefit of the reviewed actions on each day."""
        x = self.x_labels if labels else self.x
        return np.array([v[z].sum() for v, z in zip(x, reviewed)])

    def loss(self, reviewed):
        """Share of the ranking's value that is lost, with a 95% bootstrap interval."""
        assert all(z.sum() <= self.B for z in reviewed), "more reviews than the capacity"
        value, value_labels = self.value(reviewed), self.value(reviewed, labels=True)
        low, high = interval(1 - bootstrap_ratio(value, self.best, self.samples))
        return {
            "loss": 1 - value.sum() / self.best.sum(),
            "low": low,
            "high": high,
            "loss_labels": 1 - value_labels.sum() / self.best_labels.sum(),
            "reviews_used": float(np.mean([z.sum() for z in reviewed]) / self.B),
        }
