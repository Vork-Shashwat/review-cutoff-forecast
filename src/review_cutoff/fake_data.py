"""Artificial transactions in the layout of train_transaction.csv, for trying out the code.

iid:    each day's transactions are independent draws, and volume varies by weekday and at random.
bursts: on about a third of the days a fraud campaign adds transactions in a two-hour window.
drift:  like iid, but risk and amounts fall steadily over the last 40% of the days.
"""
import numpy as np
import pandas as pd

WEEKDAY_FACTOR = np.array([1.05, 1.0, 0.95, 0.95, 1.1, 1.15, 0.8])
HOUR_WEIGHT = np.repeat([0.3, 1.0, 1.4, 1.3], 6)
PRODUCTS, PRODUCT_RISK = np.array(list("WCRHS")), np.array([0, 0.9, 0.3, 0.2, 0.1])


def arrivals(days, per_day, mode, rng):
    hour_share = HOUR_WEIGHT / HOUR_WEIGHT.sum()
    parts = []
    for day in range(1, days + 1):
        n = rng.poisson(per_day * WEEKDAY_FACTOR[day % 7] * rng.lognormal(-0.005, 0.1))
        second = (rng.choice(24, n, p=hour_share) + rng.random(n)) * 3600
        campaign, risk_shift, decline = np.zeros(n), 0.0, 0.0
        if mode == "drift":
            decline = max(day / days - 0.6, 0) / 0.4
        if mode == "bursts":
            risk_shift = rng.normal(0, 0.3)
            if rng.random() < 0.35:
                extra = rng.poisson(0.35 * n)
                start = rng.choice([10, 14, 20, 21], p=[0.2, 0.2, 0.3, 0.3]) * 3600
                second = np.r_[second, start + rng.random(extra) * 7200]
                campaign = np.r_[campaign, np.ones(extra)]
        parts.append(pd.DataFrame({"day": day, "second": second, "campaign": campaign,
                                   "risk_shift": risk_shift, "decline": decline}))
    return pd.concat(parts, ignore_index=True).sort_values(["day", "second"], ignore_index=True)


def make_transactions(days=182, per_day=3200, mode="iid", anonymous_columns=20, seed=1):
    rng = np.random.default_rng(seed)
    base = arrivals(days, per_day, mode, rng)
    n = len(base)
    z = rng.normal(size=(n, 4))
    z[:, 0] -= 1.2 * base.decline
    product = rng.choice(5, n, p=[0.74, 0.12, 0.06, 0.06, 0.02])

    # log-normal amounts, with a Pareto factor on every tenth one
    amount = np.exp(rng.normal(4.1, 0.8, n) - 0.4 * base.decline)
    amount = np.round(amount * np.where(rng.random(n) < 0.1, rng.random(n) ** (-1 / 1.8), 1), 2) + 0.01
    log_odds = (-4.9 + 1.1 * z[:, 0] + 0.9 * z[:, 1] - 0.6 * z[:, 2] + 0.5 * z[:, 3]
                + PRODUCT_RISK[product] + 1.2 * base.campaign + base.risk_shift)

    table = {
        "TransactionID": 2987000 + np.arange(n),
        "isFraud": (rng.random(n) < 1 / (1 + np.exp(-log_odds))).astype(int),
        "TransactionDT": (base.day * 86400 + base.second).astype(int),
        "TransactionAmt": amount,
        "ProductCD": PRODUCTS[product],
        "card1": rng.integers(1000, 18396, n),
        "card4": rng.choice(["visa", "mastercard", "discover", None], n, p=[0.65, 0.32, 0.01, 0.02]),
        "card6": rng.choice(["debit", "credit"], n, p=[0.75, 0.25]),
        "addr1": np.where(rng.random(n) < 0.1, np.nan, rng.integers(100, 540, n)),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "hotmail.com", None], n, p=[0.45, 0.2, 0.15, 0.2]),
        "C1": np.round(np.exp(z[:, 0])),
        "C2": np.round(3 * np.exp(z[:, 1])),
        "D1": np.where(rng.random(n) < 0.2, np.nan, 100 + 60 * z[:, 2]),
        "D2": np.where(rng.random(n) < 0.4, np.nan, 100 + 60 * z[:, 3]),
        "M4": rng.choice(["M0", "M1", "M2", None], n),
    }
    for i in range(1, anonymous_columns + 1):
        is_missing = rng.random(n) < 0.3
        table[f"V{i}"] = np.where(is_missing, np.nan, np.round(z[:, i % 4] + rng.normal(0, 1.5, n), 3))
    return pd.DataFrame(table)
