"""Receding-horizon LP that minimizes the node energy cost with a forecast of the node load, and its power windows
(PowerLimits: contract C, and D commitments as firm windows)."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog


class PowerLimits:
    """Total AC power windows of the economic MPC (contract C, and D commitments as firm windows)."""

    windows = None

    def set_limits(self, limits, now=None, firm=False):
        """Store a window and return its limits_ack; `now` (default: the window start) sets applied or scheduled.

        A firm window (an accepted commitment) may exclude zero; the others must keep idle allowed.
        """
        if limits is None:
            self.windows = {key: w for key, w in (self.windows or {}).items() if w[-1]} or None
            return None
        start = pd.Timestamp(limits["start"])
        steps, seconds = limits["steps"], limits.get("step_s", 900)
        lo, hi = limits["p_min_kw"], limits["p_max_kw"]
        ack = {"limits_id": limits.get("id", "default"), "status": "invalid", "reason": None}
        if start.tz is None or steps <= 0 or seconds <= 0 or not (lo <= hi if firm else lo <= 0 <= hi):
            return ack | {"reason": "expected a timezone-aware start, positive duration and p_min_kw <= 0 <= p_max_kw"}
        end, now = start + pd.Timedelta(seconds=seconds * steps), pd.Timestamp(now or start)
        if end <= now:
            return ack | {"status": "expired"}
        self.windows = {**(self.windows or {}), ack["limits_id"]: (start, end, lo, hi, firm)}
        return ack | {"status": "applied" if start <= now else "scheduled"}

    def limits_at(self, timestamp, firm=True):
        """Intersection of the windows at a time; firm=False leaves out the commitments."""
        t = pd.Timestamp(timestamp)
        lo, hi, ids = -np.inf, np.inf, []
        for key, (start, end, lower, upper, hard) in (self.windows or {}).items():
            if start <= t < end and (firm or not hard):
                lo, hi = max(lo, lower), min(hi, upper)
                ids.append(key)
        return lo, hi, ids

    def horizon_limits(self, times, firm=True):
        if self.windows:
            return [self.limits_at(t, firm)[:2] for t in times]


def plan(load, buy, sell, energy, bess, dt, terminal_price, wear, limits=None):
    """BESS power in kW (+ charge) for each step, given node load (kW) and prices over the horizon."""
    return solve(load, buy, sell, energy, bess, dt, terminal_price, wear, limits)["power"]


def solve(load, buy, sell, energy, bess, dt, terminal_price, wear, limits=None):
    """LP solution: power (kW, + charge), stored energy after each step (kWh) and cost by part (CHF); None if infeasible.

    wear: degradation costs as in controllers.objectives.Objectives.wear (cycle wear on cell throughput,
    calendar wear on the stored energy above calendar_soc). limits: (p_min_kw, p_max_kw) of the net power per step.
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
    limit = np.full(n, wear["calendar_soc"] * capacity)
    if limits is not None:  # p_min <= charge - discharge <= p_max, also for bands without zero
        lo, hi = np.array(limits, dtype=float).T
        net = np.zeros((n, 6 * n))
        net[:, charge], net[:, discharge] = eye, -eye
        upper = np.vstack((upper, net, -net))
        limit = np.concatenate((limit, np.minimum(hi, bess["p_charge_max_kw"]),
                                np.minimum(-lo, bess["p_discharge_max_kw"])))
    result = linprog(cost, A_ub=upper, b_ub=limit, A_eq=equality, b_eq=rhs, bounds=bounds, method="highs")
    if result.status != 0:
        return None
    x, part = result.x, lambda *s: sum(cost[k] @ result.x[k] for k in s)
    return {"power": x[charge] - x[discharge], "energy": x[stored],
            "cost": {"energy": part(imported, exported), "cycle": part(charge, discharge), "calendar": part(excess),
                     "terminal": -terminal_price * x[stored.stop - 1]}}
