"""The economic MPC on named observations (Torch NamedEnvironment or OpenDSS), one step at a time, and the contract C
messages of a device controller (status before acting, report after). Training and tools.compare_grid do not use it:
tools.verification.evaluate_controller (closed loop in OpenDSS), the message tests and, later, the node and network
coordinators (J3, J4) do."""
from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np
import pandas as pd
from opendss_environment import PhaseAction, TotalAction

from ...base import Config, shared_case
from ...normalization import ObservationScaling
from ..economic import EconomicMPC
from ...common.demand import MeterForecast


class BaseController(ABC):
    def reset(self) -> None:
        """Clear policy memory at episode start without changing device state."""

    def status(self, observation):
        """One-step AC flexibility at Q=0 with balanced dispatch."""
        b, dt = self.parameters, observation["dt_h"]
        soc = observation["components"]["bess"][self.id]["soc_before_frac"]
        energy = max(0., soc - b["soc_min_frac"]) * b["e_cap_kwh"]
        space = max(0., b["soc_max_frac"] - soc) * b["e_cap_kwh"]
        lo, hi, ids = self.limits_at(observation["timestamp"])
        return {"sender": self.id, "start": observation["timestamp"], "step_s": round(dt * 3600),
                "soc_frac": soc, "available_cell_kwh": energy, "limits_ids": ids,
                "feasible_p_min_kw": -min(-lo, b["p_discharge_max_kw"], b["s_max_kva"], energy * b["eta_discharge"] / dt),
                "feasible_p_max_kw": min(hi, b["p_charge_max_kw"], b["s_max_kva"], space / (dt * b["eta_charge"]))}

    def limits_at(self, timestamp):
        return -float("inf"), float("inf"), []

    def set_limits(self, limits):
        raise NotImplementedError("External BESS limits require the economic MPC")

    def report(self, info, *, base_p_kw=None):
        """Read a completed step from the named environment's full info."""
        before = info["observation_before"]
        scale = before["base"]["s_base_kva"]
        actual = info["executed_action"]["bess"][self.id]
        request = info["requested_action"]["bess"][self.id]
        saturated = False
        powers = []
        for field in ("p_net_pu", "q_injection_pu"):
            measured, target = actual[field], request.get(field, 0.)
            if not isinstance(target, dict):
                target = dict.fromkeys(measured, target / len(measured))
            saturated |= any(abs(value - target[phase]) * scale > 1e-6 for phase, value in measured.items())
            powers.append({phase: value * scale for phase, value in measured.items()})
        lo, hi, ids = self.limits_at(before["timestamp"])
        net = sum(powers[0].values())
        violation = max(lo - net, net - hi, 0.)
        return {"sender": self.id, "start": before["timestamp"], "limits_ids": ids, "base_p_kw": base_p_kw,
                "executed_p_kw": powers[0], "executed_q_inj_kvar": powers[1], "soc_end_frac": actual["soc_after_frac"],
                "inverter_loss_kw": actual["inverter_loss_pu"] * scale, "saturated": saturated,
                "violation_kw": violation, "reason": "power_limit" if violation > 1e-6 else "saturation" if saturated else None}

    @abstractmethod
    def act(self, observation: dict, objective: dict) -> TotalAction | PhaseAction:
        """Return one BESS command from its filtered pre-action observation."""
        raise NotImplementedError


class NodeCostMPC(BaseController):
    """The economic MPC (economic.EconomicMPC, self.mpc) on named observations of the Torch or OpenDSS environment:
    reads the T4 meter, keeps the load forecast history (record() after each step) and returns a TotalAction.
    C windows and D offers live in self.mpc."""

    cached = (None,)

    def __init__(self, bess, settings=None, *, scaling=None):
        self.parameters = deepcopy(bess)
        self.config = Config.controller("mpc", settings)
        self.id, self.bus, self.extra_features = bess["id"], bess["bus"], ("branches",)
        case = shared_case(self.config.case_path)
        self.scaling = scaling or ObservationScaling.from_case(case, self.bus)
        self.demand = MeterForecast(case, bess, vars(self.config), 1)
        self.mpc = EconomicMPC(case, self.parameters, {}, settings=settings)
        self.steps = pd.Series(range(len(case.timestamps)), index=pd.DatetimeIndex(case.timestamps))

    def reset(self):
        self.cached = (None,)

    def state(self, observation):
        """(t, soc, load) of self.mpc, computed once per step: the forecast keeps a history."""
        if self.cached[0] != observation["timestamp"]:
            device = observation["components"]["bess"][self.id]
            t = self.steps[pd.Timestamp(observation["timestamp"])]
            previous = (sum(device["previous_p_kw"].values()) if "previous_p_kw" in device else
                        sum(device["previous_p_pu"].values()) * self.scaling.s_base_kva)
            load = self.demand.predict([0], [t], [meter_kw(observation["branches"], self.scaling) - previous])[0]
            self.cached = (observation["timestamp"], t, device["soc_before_frac"], load)
        return self.cached[1:]

    def record(self, info):
        """Add the completed step (named environment's full info) to the forecast history."""
        executed = sum(info["executed_action"]["bess"][self.id]["p_net_pu"].values()) * self.scaling.s_base_kva
        self.demand.record([0], np.array([meter_kw(info["branch_measurements"], self.scaling)]), executed)

    def set_limits(self, limits, now=None):
        return self.mpc.set_limits(limits, now)

    def limits_at(self, timestamp):
        return self.mpc.limits_at(timestamp)

    def act(self, observation, objective=None):
        t, soc, load = self.state(observation)
        power = self.mpc.act([t], [soc], [load])[0, :, 0].sum()
        return TotalAction(float(power) / observation["base"]["s_base_kva"])


def meter_kw(flows, scaling):
    """Import at the local transformer terminal."""
    return -scaling.s_base_kva * sum(row["p_flow_pu"] for row in flows
                                     if row["element"].lower() == scaling.meter_element.lower()
                                     and row["terminal"] == scaling.meter_terminal)
