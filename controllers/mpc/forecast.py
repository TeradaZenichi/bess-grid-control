"""Causal forecasts of the node load without the BESS, from its own past only."""
import numpy as np


METHODS = ("persistence", "day", "week", "similar_days")


def forecast(history, weekdays, method, *, day=96, days=4):
    """Forecast one value per future step; `history` ends at the current step, `weekdays` are 0 (Mon) to 6.

    `history` may have extra axes (one series per column); they are kept in the result.
    """
    ahead = np.arange(1, len(weekdays) + 1)
    if method == "similar_days":  # mean of the last `days` days of the same type (weekday or weekend)
        lags = np.array([[k for k in range(1, 7 * days) if ((w - k) % 7 >= 5) == (w >= 5)][:days] for w in range(7)])
    else:
        lags = np.full((7, 1), {"persistence": 0, "day": 1, "week": 7}[method])
    if method == "persistence" or len(history) <= lags.max() * day:
        return np.repeat(history[-1:], len(ahead), axis=0)
    return history[len(history) - 1 + ahead[:, None] - lags[np.asarray(weekdays)] * day].mean(axis=1)
