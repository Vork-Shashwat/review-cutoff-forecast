"""Step 1: check the transaction file, split it by day and lock the test days."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import SPLIT

KEY_COLUMNS = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt"]
SECONDS_PER_DAY = 86400


def hill_estimate(values, share=0.02):
    """Hill estimate of the tail index, from the largest `share` of the values."""
    ordered = np.sort(np.asarray(values))[::-1]
    k = max(int(share * len(ordered)), 10)
    return float(1 / np.mean(np.log(ordered[:k] / ordered[k])))


def read_transactions(csv_path):
    """Read the CSV file and stop if something in it looks wrong."""
    head = pd.read_csv(csv_path, nrows=1000)
    missing = [c for c in KEY_COLUMNS if c not in head]
    if missing:
        sys.exit(f"Missing columns: {missing}. Is this train_transaction.csv?")

    small_types = {c: "float32" for c in head.columns
                   if head[c].dtype.kind in "fi" and c not in KEY_COLUMNS}
    table = pd.read_csv(csv_path, dtype=small_types)

    problems = {
        "duplicate TransactionID": table.TransactionID.duplicated().any(),
        "missing values in key columns": table[KEY_COLUMNS].isna().any().any(),
        "labels other than 0 and 1": (~table.isFraud.isin([0, 1])).any(),
        "amounts of zero or less": (table.TransactionAmt <= 0).any(),
    }
    found = [name for name, is_bad in problems.items() if is_bad]
    if found:
        sys.exit("Stopped: " + "; ".join(found))
    return table


def split_by_day(table):
    """Add the day, the time of day (0 to 1) and the part each row belongs to."""
    table = table.sort_values(["TransactionDT", "TransactionID"], ignore_index=True).copy()
    table.insert(0, "day", table.TransactionDT // SECONDS_PER_DAY)
    table.insert(1, "time", (table.TransactionDT % SECONDS_PER_DAY) / SECONDS_PER_DAY)

    days = np.arange(table.day.min(), table.day.max() + 1)
    empty = np.setdiff1d(days, table.day.unique())
    if len(empty):
        sys.exit(f"Stopped: {len(empty)} days without transactions")

    end_train, end_valid = (int(round(len(days) * s)) for s in np.cumsum(SPLIT)[:2])
    sizes = [end_train, end_valid - end_train, len(days) - end_valid]
    part_of_day = pd.Series(np.repeat(["train", "valid", "test"], sizes), index=days)
    table.insert(2, "part", table.day.map(part_of_day))
    return table, part_of_day


def describe(table, part_of_day):
    """Short report. It says nothing about the test days except their size."""
    train = table[table.part == "train"]
    volume = train.groupby("day").size()
    amount = train.TransactionAmt
    return {
        "rows": len(table),
        "columns": table.shape[1] - 3,
        "days": {p: int((part_of_day == p).sum()) for p in ("train", "valid", "test")},
        "rows_by_part": table.part.value_counts().to_dict(),
        "train": {
            "fraud_share": float(train.isFraud.mean()),
            "mean_daily_volume": float(volume.mean()),
            "smallest_day": int(volume.min()),
            "largest_day": int(volume.max()),
            "amount_mean": float(amount.mean()),
            "amount_median": float(amount.median()),
            "amount_p99": float(amount.quantile(0.99)),
            "tail_index": {str(s): round(hill_estimate(amount, s), 2)
                           for s in (0.005, 0.01, 0.02, 0.05)},
            "columns_over_half_missing": int((train.isna().mean() > 0.5).sum()),
        },
    }


def prepare(csv_path, work_dir):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    table, part_of_day = split_by_day(read_transactions(csv_path))

    is_test = table.part == "test"
    table[~is_test].to_parquet(work_dir / "open.parquet")
    table[is_test].to_parquet(work_dir / "test_locked.parquet")

    report = describe(table, part_of_day)
    (work_dir / "data_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
