"""Causal local measurements and bounded history for BESS neural policies."""
from calendar import isleap
from collections import deque
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..mpc.forecast import forecast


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


class LocalObservation:
    """Encode one BESS/local meter; raw phase-load profiles are not actor inputs."""

    feature_names = FEATURE_NAMES

    def __init__(self, bess, scaling, history_steps=8, timezone_name="Europe/Zurich"):
        self.id, self.bus = bess["id"], bess["bus"]
        self.scaling = scaling
        self.device_rating = bess["s_max_kva"]
        self.device_phases = len(bess["phases"])
        self.history_steps = history_steps
        self.shape = (history_steps, len(FEATURE_NAMES))
        self.flat_size = history_steps * (len(FEATURE_NAMES) + 1)
        self.timezone = ZoneInfo(timezone_name)
        self.prices = None  # buy price Series indexed by UTC timestamp; None repeats the current price
        self.node_forecast = None  # shared causal hourly forecasts in offline evaluations
        from ..base import Config
        self.forecast = vars(Config.controller("mpc"))  # node load forecast settings, as in the MPC
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.history_steps)
        self.last_timestamp = None
        self.loads = []  # node load without the BESS (kW), measured at the meter

    def encode(self, observation, *, flatten=False):
        """Add the current sample and return the padded history and validity mask."""
        timestamp = datetime.fromisoformat(str(observation["timestamp"]))
        timestamp = timestamp.replace(tzinfo=timestamp.tzinfo or timezone.utc).astimezone(timezone.utc)
        if self.last_timestamp and timestamp not in (
            self.last_timestamp, self.last_timestamp + timedelta(hours=float(observation["dt_h"]))
        ):
            self.reset()
        values = self._features(observation, timestamp)
        if timestamp == self.last_timestamp:
            self.history.pop()
        self.history.append(values)
        self.last_timestamp = timestamp
        padding = self.history_steps - len(self.history)
        history = np.pad(np.asarray(self.history), ((padding, 0), (0, 0)))
        mask = np.arange(self.history_steps) >= padding
        return np.concatenate((history.ravel(), mask)) if flatten else {"history": history, "mask": mask}

    def _features(self, observation, timestamp):
        bus, state = observation["bus"], observation["components"]["bess"][self.id]
        voltage = np.array([bus["v_before_pu"][p] for p in PHASES], dtype=float)
        angles = np.deg2rad([bus["angle_before_deg"][p] for p in PHASES])
        relative = angles[1:] - angles[0]
        meter = {row["phase"]: row for row in observation["branches"]
                 if row["bus"].lower() == self.bus.lower()
                 and row["element"].lower() == self.scaling.meter_element.lower()
                 and row["terminal"] == self.scaling.meter_terminal}
        p, q, loading = np.array([[meter[phase][key] for phase in PHASES]
                                 for key in ("p_flow_pu", "q_flow_pu", "loading_pct")])
        phasors, a = voltage * np.exp(1j * angles), np.exp(2j * np.pi / 3)
        positive, negative = phasors @ [1, a, a**2], phasors @ [1, a**2, a]
        previous = [[state[f"previous_{power}_pu"][phase] for phase in PHASES] for power in ("p", "q")]
        prices = [observation["grid"][f"{side}_price_per_kwh"] for side in ("buy", "sell")]
        imported = self.scaling.power([-p, -q], self.scaling.meter_s_kva, self.scaling.meter_phases)
        previous = self.scaling.power(previous, self.device_rating, self.device_phases)
        ahead = np.full(24, prices[0])
        if self.prices is not None:
            times = pd.Timestamp(timestamp) + pd.to_timedelta(np.arange(1, 25), unit="h")
            ahead = self.prices.to_numpy()[np.minimum(self.prices.index.searchsorted(times), len(self.prices) - 1)]
        if self.node_forecast is not None:
            loads = self.node_forecast.loc[timestamp].to_numpy()
        else:
            dt, settings = observation["dt_h"], self.forecast
            day = round(24 / dt)
            if timestamp == self.last_timestamp:
                self.loads.pop()
            measured = (-p.sum() - sum(state["previous_p_pu"].values())) * self.scaling.s_base_kva
            future = pd.Timestamp(timestamp) + pd.to_timedelta(np.arange(day) * dt, unit="h")
            weekdays = future.tz_convert(self.timezone.key).day_of_week
            loads = forecast(np.array(self.loads or [measured]), weekdays, settings["forecast"], day=day, days=settings["forecast_days"])
            self.loads = (self.loads + [measured])[-settings["history_days"] * day:]
        return np.concatenate((
            self.scaling.voltage(voltage), np.column_stack((np.sin(relative), np.cos(relative))).ravel(),
            *imported, loading / 100,
            [self.scaling.vuf(100 * abs(negative) / abs(positive)), state["soc_before_frac"]],
            *previous, self.scaling.price(prices), self._calendar(timestamp), self.scaling.price(ahead),
            loads.reshape(24, -1).mean(axis=1) / self.scaling.meter_s_kva,
        ), dtype=np.float32)

    def _calendar(self, timestamp):
        clock = timestamp.astimezone(self.timezone)
        day = (clock.hour * 3600 + clock.minute * 60 + clock.second) / 86400
        cycles = np.array([day, (clock.weekday() + day) / 7,
                           (clock.timetuple().tm_yday - 1 + day) / (366 if isleap(clock.year) else 365)])
        angles = 2 * np.pi * cycles
        return np.column_stack((np.sin(angles), np.cos(angles))).ravel()
