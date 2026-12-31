"""Forecast the number of transactions of the next day from earlier days only."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .settings import MIN_HISTORY, SEED


def weekday_average(volume, i, weeks=4):
    """Average of the last four same weekdays before day i."""
    earliest = max(i - 7 * weeks, 0)
    return float(np.mean([volume[j] for j in range(i - 7, earliest - 1, -7)]))


def feature_table(volume, days):
    return np.array([
        [days[i] % 7, volume[i - 1], volume[i - 7], volume[i - 7:i].mean(),
         volume[i - 14:i].mean(), weekday_average(volume, i)]
        for i in range(MIN_HISTORY, len(volume))
    ])


def forecast_volumes(daily_volume, n_train, n_select):
    """Fit on the first `n_train` days and choose the better model on the next `n_select` days.

    daily_volume is a Series (day -> count) in time order. Returns the forecasts,
    the name of the chosen model and the error of both models.
    """
    volume, days = daily_volume.to_numpy(float), daily_volume.index.to_numpy()
    x, actual = feature_table(volume, days), volume[MIN_HISTORY:]
    average = x[:, 5]
    fit_rows = slice(0, n_train - MIN_HISTORY)
    select_rows = slice(n_train - MIN_HISTORY, n_train - MIN_HISTORY + n_select)

    # the boosting model predicts the ratio of the volume to the weekday average
    model = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.05, max_leaf_nodes=6,
                                          min_samples_leaf=10, random_state=SEED)
    model.fit(x[fit_rows], (actual / average)[fit_rows])

    options = {"weekday average": average, "gradient boosting": average * model.predict(x)}
    errors = {name: float(np.abs(f[select_rows] / actual[select_rows] - 1).mean())
              for name, f in options.items()}
    best = min(errors, key=errors.get)
    return pd.Series(options[best], index=days[MIN_HISTORY:]), best, errors
