"""Data preparation and one full run on a small artificial file."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from review_cutoff import evaluation, experiment, prepare_data, risk_model
from review_cutoff.fake_data import make_transactions


@pytest.fixture(scope="module")
def table():
    return make_transactions(days=80, per_day=400, seed=2)


@pytest.fixture(scope="module")
def work(table, tmp_path_factory):
    folder = tmp_path_factory.mktemp("work")
    table.to_csv(folder / "transactions.csv", index=False)
    prepare_data.prepare(folder / "transactions.csv", folder)
    risk_model.train(folder)
    return folder


@pytest.mark.parametrize("column, value, message", [
    ("TransactionAmt", 0, "amounts of zero or less"),
    ("isFraud", 2, "labels other than 0 and 1"),
    ("TransactionDT", np.nan, "missing values in key columns"),
])
def test_bad_rows_stop_the_preparation(table, tmp_path, column, value, message):
    bad = table.head(50).copy()
    bad[column] = bad[column].astype(float)
    bad.loc[bad.index[3], column] = value
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit, match=re.escape(message)):
        prepare_data.read_transactions(tmp_path / "bad.csv")


def test_test_days_come_last_and_are_stored_apart(work):
    open_rows = pd.read_parquet(work / "open.parquet")
    locked = pd.read_parquet(work / "test_locked.parquet")
    assert set(open_rows.part) == {"train", "valid"} and set(locked.part) == {"test"}
    assert open_rows.day.max() < locked.day.min()
    assert "test" not in set(evaluation.load_scored_transactions(work).part)


def test_full_run(work, tmp_path):
    experiment.run(work, tmp_path, on_test_days=False)
    results = json.loads((tmp_path / "hypotheses.json").read_text())
    assert {"H1", "H2", "H3"} <= set(results)
    losses = pd.read_csv(tmp_path / "losses.csv").set_index("policy").loss
    assert losses["end-of-day ranking"] == 0
    assert losses["random review"].min() > losses["fixed cutoff"].max()


def test_test_days_cannot_be_opened_again_with_other_data(work, tmp_path):
    evaluation.record_test_opening(work, tmp_path)
    evaluation.record_test_opening(work, tmp_path)        # the same code and data are fine
    model = work / "risk_model.joblib"
    original = model.read_bytes()
    try:
        model.write_bytes(original + b"changed")
        with pytest.raises(SystemExit, match="Refused"):
            evaluation.record_test_opening(work, tmp_path)
    finally:
        model.write_bytes(original)
