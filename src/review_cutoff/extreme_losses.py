"""Appendix C: simulation check of Theorem 4 with real amounts (validation days only)."""
import json
from pathlib import Path

import numpy as np

from .evaluation import Estimates, load_scored_transactions
from .prepare_data import hill_estimate
from .settings import CATCH_RATE, REVIEW_COST, REVIEW_SHARE, SEED
from .theory import Benefits, expected_reviews

LEVELS = (0.99, 0.999, 0.9999)


def simulate_days(risk, amount, benefit, n, cutoff, B, days, rng, chunk=2000):
    """Daily losses without and with review, on days drawn at random from the transactions."""
    without, with_review = [], []
    for start in range(0, days, chunk):
        k = min(days - start, chunk)
        pick = rng.integers(len(amount), size=(k, n), dtype=np.int32)
        above = benefit[pick] > cutoff
        harmful = rng.random((k, n), dtype=np.float32) < risk[pick]
        loss = amount[pick] * harmful
        reviewed = above & (np.cumsum(above, 1, dtype=np.int32) <= B)
        caught = reviewed & (rng.random((k, n), dtype=np.float32) < CATCH_RATE)
        without.append(loss.sum(1))
        with_review.append((loss * ~caught).sum(1))
    return np.concatenate(without), np.concatenate(with_review)


def run(work_dir, out_dir, days=100_000, ratios=(0.7, 1.0, 1.5)):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    estimates = Estimates(load_scored_transactions(Path(work_dir)), on_test_days=False)
    valid = estimates.transactions[estimates.transactions.part == "valid"]
    risk, amount = valid.risk.to_numpy(), valid.amount.to_numpy("float64")
    benefit = CATCH_RATE * risk * amount - REVIEW_COST
    forecast = int(estimates.training_volumes.mean())
    B = max(round(REVIEW_SHARE * forecast), 1)
    rho = B / forecast
    cutoff = Benefits(benefit).Q(rho)

    tail_index = {s: hill_estimate(estimates.training.amount, s) for s in (0.005, 0.01, 0.02, 0.05)}
    alpha = tail_index[0.01]
    smallest = np.quantile(amount, [0, 0.9, 0.99, 0.999])
    result = {
        "B": B,
        "tail_index": {str(s): round(a, 2) for s, a in tail_index.items()},
        "tail_index_used": round(alpha, 2),
        "mean_risk_by_amount": [float(risk[amount >= a].mean()) for a in smallest],
        "rows": [],
    }
    rng = np.random.default_rng(SEED)
    for theta in ratios:
        n = int(round(theta * forecast))
        without, with_review = simulate_days(risk, amount, benefit, n, cutoff, B, days, rng)
        kappa = 1 - CATCH_RATE * expected_reviews(n, rho, B) / (n * rho)
        row = {"theta": theta, "formula": kappa ** (1 / alpha),
               "average_loss_left": with_review.mean() / without.mean()}
        for level in LEVELS:
            row[f"share_left_{level}"] = float(np.quantile(with_review, level) / np.quantile(without, level))
        result["rows"].append(row)
    (out_dir / "extreme_losses.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
