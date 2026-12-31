"""Turn the transaction table into numbers for the two risk models."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

NOT_FEATURES = {"day", "time", "part", "TransactionID", "isFraud", "TransactionDT"}
MAX_LEVELS = 50


def is_anonymous(column):
    """The columns V1, V2, ... have no published meaning."""
    return column[0] == "V" and column[1:].isdigit()


class Encoder:
    """Learns categories, medians and scales on the training days only."""

    def fit(self, table):
        columns = [c for c in table if c not in NOT_FEATURES]
        self.categorical = [c for c in columns if not pd.api.types.is_numeric_dtype(table[c])]
        self.numeric = [c for c in columns if c not in self.categorical]
        self.numeric_simple = [c for c in self.numeric if not is_anonymous(c)]
        self.levels = {c: list(table[c].value_counts().index[:MAX_LEVELS]) for c in self.categorical}

        raw = self._signed_log(table)
        self.medians = np.nan_to_num(np.nanmedian(raw, axis=0))
        filled = np.where(np.isnan(raw), self.medians, raw)
        self.means, self.scales = filled.mean(0), filled.std(0) + 1e-9
        return self

    def _signed_log(self, table):
        x = table[self.numeric_simple].to_numpy("float64")
        return np.sign(x) * np.log1p(np.abs(x))

    def _codes(self, table):
        """One integer per category. Unknown or missing values get -1."""
        if not self.categorical:
            return np.empty((len(table), 0), "float32")
        codes = [pd.Categorical(table[c], categories=self.levels[c]).codes for c in self.categorical]
        return np.column_stack(codes).astype("float32")

    def for_boosting(self, table):
        codes = self._codes(table)
        codes[codes < 0] = np.nan
        hour = (table.time * 24).to_numpy("float32")
        return np.column_stack([codes, table[self.numeric].to_numpy("float32"), hour])

    def for_logistic(self, table):
        raw = self._signed_log(table)
        missing = np.isnan(raw)
        scaled = (np.where(missing, self.medians, raw) - self.means) / self.scales
        codes = self._codes(table)
        one_hot = [codes[:, [j]] == np.arange(len(self.levels[c])) for j, c in enumerate(self.categorical)]
        angle = 2 * np.pi * table.time.to_numpy()[:, None]
        parts = [np.clip(scaled, -8, 8), missing, *one_hot, np.sin(angle), np.cos(angle)]
        return np.column_stack(parts).astype("float32")


def ridge_logistic(strength, **options):
    """Logistic regression with a ridge penalty, for older and newer scikit-learn versions."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=strength, **options)
    return LogisticRegression(C=1 / strength, **options)
