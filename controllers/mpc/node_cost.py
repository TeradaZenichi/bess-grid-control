"""Receding-horizon LP that minimizes the node energy cost with a forecast of the node load."""
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from opendss_environment import TotalAction

from ..base import BaseController, Config
from .forecast import forecast


class PowerLimits:
    """Total AC power windows, shared by the named and batched MPC."""

    windows = None

    def set_limits(self, limits, now=None):
        """Store a window and return its limits_ack; `now` (default: the window start) sets applied or scheduled."""
        if limits is None:
            self.windows = None
            return None
        start = pd.Timestamp(limits["start"])
        steps, seconds = limits["steps"], limits.get("step_s", 900)
        lo, hi = limits["p_min_kw"], limits["p_max_kw"]
        ack = {"limits_id": limits.get("id", "default"), "status": "invalid", "reason": None}
        if start.tz is None or steps <= 0 or seconds <= 0 or not lo <= 0 <= hi:
            return ack | {"reason": "expected a timezone-aware start, positive duration and p_min_kw <= 0 <= p_max_kw"}
        end, now = start + pd.Timedelta(seconds=seconds * steps), pd.Timestamp(now or start)
        if end <= now:
            return ack | {"status": "expired"}
        self.windows = {**(self.windows or {}), ack["limits_id"]: (start, end, lo, hi)}
        return ack | {"status": "applied" if start <= now else "scheduled"}

    def limits_at(self, timestamp):
        t = pd.Timestamp(timestamp)
        lo, hi, ids = -np.inf, np.inf, []
        for key, (start, end, lower, upper) in (self.windows or {}).items():
            if start <= t < end:
                lo, hi = max(lo, lower), min(hi, upper)
                ids.append(key)
        return lo, hi, ids

    def horizon_limits(self, times):
        if self.windows:
            return [self.limits_at(t)[:2] for t in times]


def plan(load, buy, sell, energy, bess, dt, terminal_price, wear, limits=None):
    """BESS power in kW (+ charge) for each step, given node load (kW) and prices over the horizon.

    wear: degradation costs as in controllers.base.wear_terms (cycle wear on cell throughput,
    calendar wear on the stored energy above calendar_soc).
    """
    n, eye = len(load), np.eye(len(load))
    charge, discharge, imported, exported, stored, excess = (slice(k * n, (k + 1) * n) for k in range(6))
    cycle = wear["cycle_cost"] / 2 * dt
    cost = np.concatenate((np.full(n, cycle * bess["eta_charge"]), np.full(n, cycle / bess["eta_discharge"]),
                           buy * dt, -sell * dt, np.zeros(n), np.full(n, wear["calendar_cost"] * dt)))
    cost[stored.stop - 1] -= terminal_price  # value of the energy left at the end of the horizon
    capacity = bess["e_cap_kwh"]
    # Calendar: excess >= stored - calendar_soc * capacity (and excess >= 0 from its bounds).
    upper = np.zeros((n, 6 * n))
    upper[:, stored], upper[:, excess] = eye, -eye
    equality, rhs = np.zeros((2 * n, 6 * n)), np.zeros(2 * n)
    # Node balance: import - export = load + charge - discharge.
    equality[:n, imported], equality[:n, exported] = eye, -eye
    equality[:n, charge], equality[:n, discharge], rhs[:n] = -eye, eye, load
    # Energy: e_k = e_(k-1) + (eta_c charge - discharge / eta_d) dt, with e_0 = energy.
    equality[n:, stored] = eye - np.eye(n, k=-1)
    equality[n:, charge], equality[n:, discharge] = -bess["eta_charge"] * dt * eye, dt / bess["eta_discharge"] * eye
    rhs[n] = energy
    bounds = ([(0, bess["p_charge_max_kw"])] * n + [(0, bess["p_discharge_max_kw"])] * n + [(0, None)] * 2 * n
              + [(bess["soc_min_frac"] * capacity, bess["soc_max_frac"] * capacity)] * n + [(0, None)] * n)
    if limits is not None:
        bounds[charge] = [(0, min(bess["p_charge_max_kw"], hi)) for lo, hi in limits]
        bounds[discharge] = [(0, min(bess["p_discharge_max_kw"], -lo)) for lo, hi in limits]
    x = linprog(cost, A_ub=upper, b_ub=np.full(n, wear["calendar_soc"] * capacity), A_eq=equality, b_eq=rhs,
                bounds=bounds, method="highs").x
    return x[charge] - x[discharge]


class NodeCostMPC(PowerLimits, BaseController):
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
        imported = -sum(row["p_flow_pu"] for row in observation["branches"]  # the meter (T4), not the feeder cables
                        if row["element"].lower() == self.scaling.meter_element.lower()
                        and row["terminal"] == self.scaling.meter_terminal) * base
        load = imported - sum(state["previous_p_pu"].values()) * base
        day = round(24 / dt)
        self.history = (self.history + [load])[-c.history_days * day:]
        times = pd.Timestamp(observation["timestamp"]) + pd.to_timedelta(np.arange(c.horizon_hours * day // 24) * dt, unit="h")
        prices = self.prices.reindex(times, method="ffill")
        weekdays = times[1:].tz_convert(c.observation_timezone).day_of_week
        loads = np.concatenate(([load], forecast(np.array(self.history), weekdays, c.forecast, day=day, days=c.forecast_days)))
        power = plan(loads, prices["buy"].to_numpy(), prices["sell"].to_numpy(), state["soc_before_frac"] * b["e_cap_kwh"],
                     b, dt, c.terminal_price, c.degradation, self.horizon_limits(times))
        return TotalAction(float(power[0]) / base)
