"""Names of the agent observation features (built in torch_collection.py) and the calendar cycles."""
import numpy as np
import pandas as pd


PHASES = ("a", "b", "c")
FEATURE_NAMES = (
    *(f"v_{p}_scaled" for p in PHASES),
    *(f"angle_{p}_minus_a_{fn}" for p in ("b", "c") for fn in ("sin", "cos")),
    *(f"{power}_import_{p}_scaled" for power in ("p", "q") for p in PHASES),
    *(f"loading_{p}_frac" for p in PHASES),
    "vuf_scaled", "soc_frac",
    *(f"previous_{power}_{p}_scaled" for power in ("p", "q") for p in PHASES),
    "buy_price_scaled", "sell_price_scaled",
    *(f"{period}_{fn}" for period in ("day", "week", "year") for fn in ("sin", "cos")),
    *(f"buy_price_{hour}h_ahead_scaled" for hour in range(1, 25)),
    *(f"node_load_{hour}h_ahead_scaled" for hour in range(1, 25)),  # MPC forecast, hourly means / meter kVA
)


def calendar_features(timestamps, timezone_name):
    """Daily, weekly and yearly sin/cos cycles for a vector of UTC timestamps."""
    clock = pd.DatetimeIndex(timestamps).tz_convert(timezone_name)
    day = (clock.hour * 3600 + clock.minute * 60 + clock.second).to_numpy() / 86400
    year = np.where(clock.is_leap_year, 366, 365)
    cycles = np.stack((day, (clock.day_of_week.to_numpy() + day) / 7, (clock.day_of_year.to_numpy() - 1 + day) / year), axis=-1)
    angles = 2 * np.pi * cycles
    return np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape(len(clock), -1)
