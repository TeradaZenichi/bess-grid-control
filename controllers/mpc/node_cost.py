"""Receding-horizon LP that minimizes the node energy cost with a forecast of the node load."""
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from opendss_environment import TotalAction

from ..base import BaseController, Config
from .forecast import forecast


def plan(load, buy, sell, energy, bess, dt, terminal_price):
    """BESS power in kW (+ charge) for each step, given node load (kW) and prices over the horizon."""
    n, eye = len(load), np.eye(len(load))
    charge, discharge, imported, exported, stored = (slice(k * n, (k + 1) * n) for k in range(5))
    cost = np.concatenate((np.zeros(2 * n), buy * dt, -sell * dt, np.zeros(n)))
    cost[-1] -= terminal_price  # value of the energy left at the end of the horizon
    equality, rhs = np.zeros((2 * n, 5 * n)), np.zeros(2 * n)
    # Node balance: import - export = load + charge - discharge.
    equality[:n, imported], equality[:n, exported] = eye, -eye
    equality[:n, charge], equality[:n, discharge], rhs[:n] = -eye, eye, load
    # Energy: e_k = e_(k-1) + (eta_c charge - discharge / eta_d) dt, with e_0 = energy.
    equality[n:, stored] = eye - np.eye(n, k=-1)
    equality[n:, charge], equality[n:, discharge] = -bess["eta_charge"] * dt * eye, dt / bess["eta_discharge"] * eye
    rhs[n] = energy
    capacity = bess["e_cap_kwh"]
    bounds = ([(0, bess["p_charge_max_kw"])] * n + [(0, bess["p_discharge_max_kw"])] * n + [(0, None)] * 2 * n
              + [(bess["soc_min_frac"] * capacity, bess["soc_max_frac"] * capacity)] * n)
    x = linprog(cost, A_eq=equality, b_eq=rhs, bounds=bounds, method="highs").x
    return x[charge] - x[discharge]


class NodeCostMPC(BaseController):
    """Measure the node load, forecast it, solve the LP and apply the first step."""

    def __init__(self, bess, settings=None, *, scaling=None):
        self.parameters, self.scaling = deepcopy(bess), scaling
        self.config = Config.controller("mpc", settings)
        self.id, self.bus = bess["id"], bess["bus"]
        self.extra_features = ("grid", "branches")
        self.prices = None  # DataFrame with buy and sell columns per UTC timestamp, set by the evaluator
        self.reset()

    def reset(self):
        self.history = []

    def act(self, observation, objective=None):
        c, b = self.config, self.parameters
        dt, base = observation["dt_h"], observation["base"]["s_base_kva"]
        state = observation["components"]["bess"][self.id]
        imported = -sum(row["p_flow_pu"] for row in observation["branches"]) * base
        load = imported - sum(state["previous_p_pu"].values()) * base
        day = round(24 / dt)
        self.history = (self.history + [load])[-c.history_days * day:]
        times = pd.Timestamp(observation["timestamp"]) + pd.to_timedelta(np.arange(c.horizon_hours * day // 24) * dt, unit="h")
        prices = self.prices.reindex(times, method="ffill")
        weekdays = times[1:].tz_convert(c.observation_timezone).weekday
        loads = np.concatenate(([load], forecast(np.array(self.history), weekdays, c.forecast, day=day, days=c.forecast_days)))
        power = plan(loads, prices["buy"].to_numpy(), prices["sell"].to_numpy(), state["soc_before_frac"] * b["e_cap_kwh"],
                     b, dt, c.terminal_price)
        return TotalAction(float(power[0]) / base)
