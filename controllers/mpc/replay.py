"""Causal T4 forecasts and offline MPC replay. Only the perfect reference sees future demand."""
from collections import deque
import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from ..base import cache_folder
from ..episodes import split_episodes
from ..sac.train import terminal_settlement
from .forecast import forecast
from .node_cost import plan


LANES = 64


def idle_run(case, record, controllers=None):
    """Run the idle battery over the whole series in LANES lanes. record(env, before, info) returns arrays of
    (lanes, ...) for one step (before: the observation at its start); each is stored at the step of its lane."""
    steps = len(case.timestamps)
    length = -(-steps // LANES)
    boundaries = [w["start_step"] for group in split_episodes(case) for w in group]
    starts = np.unique([*range(0, steps, length), *boundaries])
    counts = np.diff(np.r_[starts, steps])
    env = MicrogridEnv(case, num_envs=len(starts), device="cpu", dtype=torch.float64, controllers=controllers)
    env.reset(start_step=starts.tolist(), episode_steps=counts.tolist())
    result = {}
    for k in range(length):
        before = env.observe()
        _, _, _, _, info = env.step(TensorAction(), full_info=True)
        lanes = np.flatnonzero(k < counts)
        for name, value in record(env, before, info).items():
            if name not in result:
                result[name] = np.zeros((steps, *value.shape[1:]))
            result[name][starts[lanes] + k] = value[lanes]
    return result


def meter_series(case, bess):
    """T4 readings for offline calibration and the perfect reference only."""
    from .grid import GridView
    path = cache_folder(case.path) / f"t4_{bess['id']}.npz"
    if path.exists():
        return dict(np.load(path))
    view = GridView(case, bess)
    def record(env, before, info):
        def power(branches):
            return -branches.power_kva[:, view.meter, view.columns, 0].sum(1).numpy()
        return {"pre": power(env.sim.diagnostics.terminals(before.voltage_pu)), "post": power(info["branches"])}
    series = idle_run(case, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **series)
    return series


def node_load(case, bess):
    return meter_series(case, bess)["post"]


def measured_load(case, bess):
    return meter_series(case, bess)["pre"]


def past(values, t, length, first):
    """Values of the `length` intervals before step t; at the start of the series (t = 0) only the pre-action
    measurement `first`, never the realization of the step itself."""
    return values[max(0, t - length):t] if t > 0 else np.asarray(first)[None]


def lagged(values, lag, first):
    """values delayed by `lag` steps without wrap-around; the steps before the series take `first`."""
    return np.concatenate((np.full(min(lag, len(values)), first), values[:-lag]))


def load_features(load, measured, calendar, day):
    """Regressors of the node load over each step: the meter at the start of the step and one step before, the
    load of the past intervals (1, 2, 4 steps and one day before), the calendar and a constant."""
    return np.column_stack((measured, lagged(measured, 1, measured[0]),
                            *(lagged(load, lag, measured[0]) for lag in (1, 2, 4, day)), calendar, np.ones(len(load))))


def fit_load(load, measured, calendar, windows, day):
    """Fit on complete lag sets inside training windows only."""
    train = np.concatenate([np.arange(w["start_step"] + day, w["end_step_exclusive"]) for w in windows])
    x = load_features(load, measured, calendar, day)
    return np.linalg.lstsq(x[train], load[train], rcond=None)[0]


def current_load(case, bess, timezone_name):
    """Offline replay only. Reset lags at every split."""
    from ..sac.observation import calendar_features
    load, measured, day = node_load(case, bess), measured_load(case, bess), round(24 / case.dt_h)
    calendar = calendar_features(case.timestamps, timezone_name)
    train, validation = split_episodes(case)
    beta = fit_load(load, measured, calendar, train, day)
    bounds = sorted([w["start_step"] for w in train + validation] + [max(w["end_step_exclusive"] for w in train + validation), len(load)])
    return np.concatenate([load_features(load[a:b], measured[a:b], calendar[a:b], day) @ beta
                           for a, b in zip(bounds, bounds[1:]) if b > a])


class MeterForecast:
    """One history per trajectory. Only record completed intervals."""

    def __init__(self, case, bess, settings, count):
        from ..sac.observation import calendar_features
        self.settings, self.day = settings, round(24 / case.dt_h)
        zone = settings["observation_timezone"]
        self.calendar = calendar_features(case.timestamps, zone)
        self.weekdays = pd.DatetimeIndex(case.timestamps).tz_convert(zone).day_of_week.to_numpy()
        series = meter_series(case, bess)
        self.beta = fit_load(series["post"], series["pre"], self.calendar, split_episodes(case)[0], self.day)
        self.history = [deque(maxlen=settings["history_days"] * self.day) for _ in range(count)]
        self.previous, self.first = np.zeros(count), np.zeros(count)

    def predict(self, lanes, index, measured, clear=False):
        """Today's pre-action meter minus the previous executed battery power, in kW."""
        result = []
        for i, t, value in zip(lanes, index, measured):
            history = self.history[i]
            if clear:
                history.clear()
            if not history:
                self.first[i] = self.previous[i] = value
            lag = [history[-k] if len(history) >= k else self.first[i] for k in (1, 2, 4, self.day)]
            current = np.array([value, self.previous[i], *lag, *self.calendar[t], 1.]) @ self.beta
            self.previous[i] = value
            days = self.weekdays[np.minimum(np.arange(t, t + self.day), len(self.weekdays) - 1)]
            values = forecast(np.asarray(history) if history else np.array([value]), days,
                              self.settings["forecast"], day=self.day, days=self.settings["forecast_days"])
            values[0] = current
            result.append(values)
        return np.asarray(result)

    def record(self, lanes, meter, executed):
        for i, power in zip(lanes, meter - executed):
            self.history[i].append(power)


def meter_reward(power, rates, dt):
    """Negative cost of the net three-phase import at T4."""
    return -power * torch.where(power > 0, rates[:, 0], rates[:, 1]) * dt


def run(load, prices, weekdays, start, steps, bess, dt, settings, *, current=None, first=None, perfect=False, idle=False):
    """Replay the MPC on one window; return node cost, degradation cost and terminal SoC settlement.

    current: estimate of the load over each step (`current_load`); without it the current step is forecast
    from the past. First is the pre-action reading at the window start.
    """
    day, horizon = round(24 / dt), settings["horizon_hours"] * round(24 / dt) // 24
    if first is None:
        first = current[start] if current is not None else 0.0
    energy, cost, wear = bess["soc_init_frac"] * bess["e_cap_kwh"], 0.0, settings["degradation"]
    for t in range(start, start + steps):
        window = slice(t, min(t + horizon, len(load)))
        if perfect:
            loads = load[window]
        else:
            history = past(load[start:], t - start, settings["history_days"] * day, first)
            loads = forecast(history, weekdays[t:window.stop], settings["forecast"], day=day, days=settings["forecast_days"])
            if current is not None:
                loads[0] = current[t]
        power = 0.0 if idle else plan(loads, prices[window, 0], prices[window, 1], energy, bess, dt,
                                      settings["terminal_price"], wear)[0]
        node = load[t] + power
        cell = (bess["eta_charge"] * power if power > 0 else power / bess["eta_discharge"]) * dt
        energy += cell
        cost += (node * prices[t, 0 if node > 0 else 1] * dt + wear["cycle_cost"] / 2 * abs(cell)
                 + wear["calendar_cost"] * dt * max(energy - wear["calendar_soc"] * bess["e_cap_kwh"], 0.0))
    buy, sell = prices[start + steps - 1]
    return cost + terminal_settlement(bess, energy / bess["e_cap_kwh"], buy, sell)

