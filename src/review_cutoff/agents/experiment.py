"""The formula and the updating cutoff on records of agents.

Four older agents supply the risk score, the benefits and the cutoff. Each of the nine
newer agents counts as one "day". The rules (docs/agent_test_rules.md) were written down
before any run of the newer agents was opened.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .. import policies, theory
from ..settings import CATCH_RATE, MAX_GAP, MIN_RECOVERED, REVIEW_COST, VOLUME_RATIOS

SEED = 20261228
MAIN_SHARE, SHARES = 0.05, (0.05, 0.10, 0.20)
FORECAST_WEIGHT = 25.0          # a forecast error with a standard deviation of 20%
ORDERS = 200                    # random orders in which the runs of a day arrive
BOOTSTRAP_SAMPLES, BOOTSTRAP_ORDERS = 2000, 5
EQUAL_ERRORS = (0.8, 1.2)
NUMERIC = ["amount", "calls", "errors", "writes", "user_turns", "user_chars", "items",
           "past_case", "past_action"]


# Risk score
def add_history(past, table):
    """Share of mistakes that earlier agents made on the same case, smoothed to the average."""
    average = past.mistake.mean()
    table = table.copy()
    for name, keys in (("past_case", ["task", "tool"]), ("past_action", ["task", "tool", "amount"])):
        group = past.groupby(keys).mistake.agg(["sum", "size"])
        rate = (group["sum"] + 2 * average) / (group["size"] + 2)
        table[name] = [rate.get(k, average) for k in zip(*[table[c] for c in keys])]
    return table


def feature_table(table):
    x = table[["tool"]].copy()
    for c in NUMERIC:
        x[c] = table[c] if c.startswith("past") else np.log1p(table[c].astype(float))
    return x


def new_model(name):
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "logistic regression":
        return make_pipeline(make_column_transformer((one_hot, ["tool"]), (StandardScaler(), NUMERIC)),
                             LogisticRegression(max_iter=2000))
    boosting = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=8,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)
    return make_pipeline(make_column_transformer((one_hot, ["tool"]), ("passthrough", NUMERIC)), boosting)


def fit_model(name, past):
    """The history of an agent never contains its own runs."""
    parts = [add_history(past[past.agent != a], past[past.agent == a]) for a in past.agent.unique()]
    table = pd.concat(parts)
    return new_model(name).fit(feature_table(table), table.mistake)


def log_odds(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))[:, None]


def train_risk_score(past):
    """Choose the model by leaving out one agent at a time, then calibrate it on those predictions.

    Returns a report, the predictions for the older agents and a function for new tables.
    """
    mistake = past.mistake.to_numpy()
    scores, predictions = {}, {}
    for name in ("logistic regression", "gradient boosting"):
        p = np.zeros(len(past))
        for agent in past.agent.unique():
            left_out = (past.agent == agent).to_numpy()
            rest = past[~left_out]
            x = feature_table(add_history(rest, past[left_out]))
            p[left_out] = fit_model(name, rest).predict_proba(x)[:, 1]
        predictions[name] = p
        scores[name] = {"brier": brier_score_loss(mistake, p), "auc": roc_auc_score(mistake, p)}
    best = min(scores, key=lambda name: scores[name]["brier"])
    model = fit_model(best, past)
    calibration = LogisticRegression(C=1e6).fit(log_odds(predictions[best]), mistake)

    def calibrate(p):
        return calibration.predict_proba(log_odds(p))[:, 1]

    def predict(table):
        return calibrate(model.predict_proba(feature_table(add_history(past, table)))[:, 1])

    report = {"chosen": best, "base_rate": float(mistake.mean()), **scores}
    return report, calibrate(predictions[best]), predict


# Policies on one agent's "day"
def random_orders(runs, k, rng):
    """k random orders of the runs. Actions of one run stay together and in order."""
    code = pd.factorize(runs)[0]
    return [np.argsort(rng.random(code.max() + 1)[code], kind="stable") for _ in range(k)]


def cutoff_for(benefits, B, theta, n):
    return benefits.Q(min(B * theta / n, 1))


def day_values(x, x_actual, B, benefits, orders):
    """Mean value over the orders: array [fixed or updating, predicted or actual, theta]."""
    n = len(x)
    time = (np.arange(n) + 0.5) / n
    total = np.zeros((2, 2, len(VOLUME_RATIOS)))
    for order in orders:
        a, b = x[order], x_actual[order]
        for j, theta in enumerate(VOLUME_RATIOS):
            fixed = policies.fixed_cutoff(a, B, cutoff_for(benefits, B, theta, n))
            updating = policies.updating_cutoff(a, time, B, n / theta, benefits, lambda t: t, FORECAST_WEIGHT)
            for i, reviewed in enumerate((fixed, updating)):
                total[i, 0, j] += a[reviewed].sum()
                total[i, 1, j] += b[reviewed].sum()
    top = policies.end_of_day_ranking(x, B)
    return total / len(orders), np.array([x[top].sum(), x_actual[top].sum()])


def predicted(benefits, sizes, B, ratios=VOLUME_RATIOS, finite_day=True):
    return np.array([theory.predicted_loss(benefits, sizes, B, t, finite_day) for t in ratios])


def benefit_columns(table):
    """Benefit with the predicted risk and with the actual mistakes."""
    amount = table.amount.to_numpy()
    return (CATCH_RATE * table.risk.to_numpy() * amount - REVIEW_COST,
            CATCH_RATE * table.mistake.to_numpy() * amount - REVIEW_COST)


def equal_errors(days, benefits, B, best, sizes, rng):
    """Loss for a day exactly 20% quieter or busier than forecast."""
    result = {}
    for theta in EQUAL_ERRORS:
        value = 0.0
        for day in days.values():
            x, _ = benefit_columns(day)
            cutoff = cutoff_for(benefits, B, theta, len(x))
            value += np.mean([x[o][policies.fixed_cutoff(x[o], B, cutoff)].sum()
                              for o in random_orders(day.run, ORDERS, rng)])
        result[str(theta)] = {"measured": float(1 - value / best),
                              "predicted": float(predicted(benefits, sizes, B, (theta,))[0])}
    return result


def resample_cases(days, benefits, B, cases, rng):
    """Bootstrap over cases, because runs of the same case are alike."""
    position = {case: i for i, case in enumerate(cases)}
    runs_by_case = {}
    for agent, day in days.items():
        x, x_actual = benefit_columns(day)
        runs_by_case[agent] = {
            position[case]: [(x[g.index[i]], x_actual[g.index[i]])
                             for i in g.groupby("run", sort=False).indices.values()]
            for case, g in day.groupby("task")}

    gaps, recovered = [], []
    for _ in range(BOOTSTRAP_SAMPLES):
        pick = rng.integers(len(cases), size=len(cases))
        value, best, sizes = np.zeros((2, 2, len(VOLUME_RATIOS))), np.zeros(2), []
        for by_case in runs_by_case.values():
            runs = [run for k in pick if k in by_case for run in by_case[k]]
            x, x_actual = (np.concatenate([run[j] for run in runs]) for j in (0, 1))
            code = np.repeat(np.arange(len(runs)), [len(run[0]) for run in runs])
            shuffles = [rng.permutation(len(runs)) for _ in range(BOOTSTRAP_ORDERS)]
            orders = [np.argsort(np.argsort(s)[code], kind="stable") for s in shuffles]
            v, b = day_values(x, x_actual, B, benefits, orders)
            value, best = value + v, best + b
            sizes.append(len(x))
        loss = 1 - value / best[None, :, None]
        gaps.append(loss[0, 0] - predicted(benefits, sizes, B))
        recovered.append(np.mean(1 - loss[1, 0] / loss[0, 0]))
    return np.array(gaps), np.array(recovered)


# Corollary 3
def old_cutoff_new_benefits(days, old, B, ratios):
    """Exploratory: old cutoff, but the benefits of the newer agents (Corollary 3)."""
    x = [benefit_columns(day)[0] for day in days.values()]
    new = theory.Benefits(np.concatenate(x))
    losses, above_plan = [], []
    for theta in ratios:
        value = best = 0.0
        counts = []
        for n in map(len, x):
            share = float((new.values > cutoff_for(old, B, theta, n)).mean())
            counts.append(n * share / (B * theta))
            if share > 0:
                value += theory.expected_reviews(n, share, B) * new.M(share)
            best += B * new.M(B / n)
        losses.append(float(1 - value / best))
        above_plan.append(float(np.mean(counts)))
    return {"theta": list(ratios), "predicted": losses, "above_cutoff_against_plan": above_plan}


# The whole test
def study(older, newer, review_share, with_bootstrap):
    risk_report, older_risk, predict_risk = train_risk_score(older)
    newer = newer.assign(risk=predict_risk(newer))
    benefits = theory.Benefits(CATCH_RATE * older_risk * older.amount.to_numpy() - REVIEW_COST)
    B = max(int(round(review_share * len(older) / older.agent.nunique())), 1)
    rng = np.random.default_rng(SEED)

    days = {agent: day.reset_index(drop=True) for agent, day in newer.groupby("agent")}
    sizes = [len(day) for day in days.values()]
    by_agent = {agent: day_values(*benefit_columns(day), B, benefits, random_orders(day.run, ORDERS, rng))
                for agent, day in days.items()}
    value = sum(v for v, _ in by_agent.values())
    best = sum(b for _, b in by_agent.values())
    loss = 1 - value / best[None, :, None]
    prediction = predicted(benefits, sizes, B)
    mean_share = B / np.mean(sizes)
    w = float(benefits.Q(mean_share) / benefits.M(mean_share))
    side = equal_errors(days, benefits, B, best[0], sizes, rng)
    gaps = loss[0, 0] - prediction

    result = {
        "B": B, "days": len(days), "sizes": sizes, "cases": int(newer.task.nunique()), "actions": len(newer),
        "w": w, "positive_share": benefits.positive_share, "risk_model": risk_report,
        "risk_on_newer_agents": {
            "brier": brier_score_loss(newer.mistake, newer.risk), "auc": roc_auc_score(newer.mistake, newer.risk),
            "mean_predicted": float(newer.risk.mean()), "observed": float(newer.mistake.mean())},
        "theta": list(VOLUME_RATIOS),
        "fixed_measured": loss[0, 0].tolist(),
        "fixed_predicted": prediction.tolist(),
        "fixed_predicted_large_day": predicted(benefits, sizes, B, finite_day=False).tolist(),
        "updating_measured": loss[1, 0].tolist(),
        "fixed_measured_actual_mistakes": loss[0, 1].tolist(),
        "updating_measured_actual_mistakes": loss[1, 1].tolist(),
        "equal_errors": side,
        "recovered": float(np.mean(1 - loss[1, 0] / loss[0, 0])),
        "recovered_actual_mistakes": float(np.mean(1 - loss[1, 1] / loss[0, 1])),
        "fixed_by_agent": {a: (1 - v[0, 0] / b[0]).tolist() for a, (v, b) in by_agent.items()},
        "corollary_3": old_cutoff_new_benefits(days, benefits, B, VOLUME_RATIOS + EQUAL_ERRORS),
    }
    predicted_side = "busy" if w < 0.5 else "quiet"
    measured_side = "busy" if side["1.2"]["measured"] > side["0.8"]["measured"] else "quiet"
    result["rules"] = {
        "A1 formula within 3 points": {"met": bool((abs(gaps) <= MAX_GAP).all()), "gaps": gaps.tolist()},
        "A2 updating recovers half": {"met": bool(result["recovered"] >= MIN_RECOVERED)},
        "A3 worse side": {"met": predicted_side == measured_side, "predicted": predicted_side,
                          "measured": measured_side},
    }
    if with_bootstrap:
        gap_samples, recovered = resample_cases(days, benefits, B, sorted(newer.task.unique()), rng)
        recovered = recovered[np.isfinite(recovered)]
        a1, a2, _ = result["rules"].values()
        a1["interval"] = np.quantile(gap_samples, [0.025, 0.975], axis=0).T.tolist()
        a1["share_of_samples_met"] = float((abs(gap_samples) <= MAX_GAP).all(1).mean())
        a2["interval"] = np.quantile(recovered, [0.025, 0.975]).tolist()
    return result


def run(data_dir, out_dir, leave_out=None):
    """The test on the newer agents, or practice with one older agent left out."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    older = pd.read_csv(data_dir / "older_agents.csv")
    if leave_out:
        chosen = older.agent == leave_out
        older, newer = older[~chosen].reset_index(drop=True), older[chosen].reset_index(drop=True)
        name = f"practice_{leave_out}.json"
    else:
        newer, name = pd.read_csv(data_dir / "newer_agents.csv"), "agent_test.json"

    results = {str(s): study(older, newer, s, with_bootstrap=s == MAIN_SHARE) for s in SHARES}
    (out_dir / name).write_text(json.dumps(results, indent=1))
    for share, r in results.items():
        print(f"\ncapacity {float(share):.0%}, B = {r['B']}")
        for key in ("fixed_measured", "fixed_predicted", "updating_measured"):
            print(f"  {key:18}", np.round(100 * np.array(r[key]), 1))
        print("  corollary 3       ", np.round(100 * np.array(r["corollary_3"]["predicted"][:5]), 1))
        print("  rules met:", {rule: v["met"] for rule, v in r["rules"].items()})
