"""Step 2: train two fraud models and keep the one with the lower Brier score on validation days."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .features import Encoder, ridge_logistic
from .settings import SEED

LOGISTIC, BOOSTING = "logistic regression", "gradient boosting"


def predict_risk(model, table):
    encoder = model["encoder"]
    x = encoder.for_boosting(table) if model["name"] == BOOSTING else encoder.for_logistic(table)
    return model["fit"].predict_proba(x)[:, 1]


def train(work_dir):
    work_dir = Path(work_dir)
    table = pd.read_parquet(work_dir / "open.parquet")
    train_days, valid_days = table[table.part == "train"], table[table.part == "valid"]
    encoder = Encoder().fit(train_days)

    logistic = ridge_logistic(10, max_iter=300)
    boosting = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=63, min_samples_leaf=100,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        categorical_features=list(range(len(encoder.categorical))), random_state=SEED)
    fitted = {
        LOGISTIC: logistic.fit(encoder.for_logistic(train_days), train_days.isFraud),
        BOOSTING: boosting.fit(encoder.for_boosting(train_days), train_days.isFraud),
    }

    scores = {}
    for name, fit in fitted.items():
        risk = predict_risk({"encoder": encoder, "name": name, "fit": fit}, valid_days)
        scores[name] = {
            "brier": brier_score_loss(valid_days.isFraud, risk),
            "auc": roc_auc_score(valid_days.isFraud, risk),
            "average_precision": average_precision_score(valid_days.isFraud, risk),
        }
    best = min(scores, key=lambda name: scores[name]["brier"])

    joblib.dump({"encoder": encoder, "name": best, "fit": fitted[best]}, work_dir / "risk_model.joblib")
    report = {"chosen": best, "validation": scores}
    (work_dir / "risk_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
