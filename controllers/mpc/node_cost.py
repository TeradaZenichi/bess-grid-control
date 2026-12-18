"""Receding-horizon LP that minimizes the node energy cost with a forecast of the node load."""
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from opendss_environment import TotalAction

from ..base import BaseController, Config, shared_case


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
    """The batched economic MPC (grid.EconomicMPC) on named observations: the same forecasts and current-step
    estimate as in the Torch comparisons, so both simulators run the same controller."""

    def __init__(self, bess, settings=None, *, scaling=None):
        from .grid import EconomicMPC  # late import: grid imports this module
        from .replay import MeterForecast
        from ..normalization import ObservationScaling
        self.parameters = deepcopy(bess)
        self.config = Config.controller("mpc", settings)
        self.id, self.bus, self.extra_features = bess["id"], bess["bus"], ("branches",)
        case = shared_case(self.config.case_path)
        self.scaling = scaling or ObservationScaling.from_case(case, self.bus)
        self.demand = MeterForecast(case, bess, vars(self.config), 1)
        self.mpc = EconomicMPC(case, self.parameters, {}, settings=settings)
        self.steps = pd.Series(range(len(case.timestamps)), index=pd.DatetimeIndex(case.timestamps))

    def act(self, observation, objective=None):
        self.mpc.windows = self.windows
        device = observation["components"]["bess"][self.id]
        index = [self.steps[pd.Timestamp(observation["timestamp"])]]
        previous = (sum(device["previous_p_kw"].values()) if "previous_p_kw" in device else
                    sum(device["previous_p_pu"].values()) * self.scaling.s_base_kva)
        loads = self.demand.predict([0], index, [meter_kw(observation["branches"], self.scaling) - previous])
        power = self.mpc.act(index, [device["soc_before_frac"]], loads)[0, :, 0].sum()
        return TotalAction(float(power) / observation["base"]["s_base_kva"])


def meter_kw(flows, scaling):
    """Import at the local transformer terminal."""
    return -scaling.s_base_kva * sum(row["p_flow_pu"] for row in flows
                                     if row["element"].lower() == scaling.meter_element.lower()
                                     and row["terminal"] == scaling.meter_terminal)
