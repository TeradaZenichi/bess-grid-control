"""Shared inference contract; training belongs to each implementation."""
from abc import ABC, abstractmethod
from copy import deepcopy
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace

from opendss_environment import PhaseAction, TotalAction


ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path(__file__).parent


def case_folder(case_path, root=None):
    """results/<case>, with the case named after its data folder (data/switzerland/5bus -> switzerland_5bus)."""
    case = Path(case_path).resolve().parent
    case = case.relative_to(ROOT) if case.is_relative_to(ROOT) else case
    name = "_".join(case.parts[1:]) if case.parts[:1] == ("data",) else case.name
    return (Path(root) if root is not None else ROOT / "results") / name


def shared_case(case_path):
    """The Torch case at case_path, read once per process (a frozen object shared by every caller)."""
    return _case(str(Path(case_path).resolve()))


@cache
def _case(path):
    from powerflow_torch_environment import load_case
    return load_case(path)


CACHE_VERSION = "v2"  # causal forecasts and edge estimator (2026-12-15); earlier caches stay in cache/


def cache_folder(case_path):
    """results/<case>/cache/<CACHE_VERSION>: readers and writers of one code version (older caches are kept)."""
    return case_folder(case_path) / "cache" / CACHE_VERSION


def node_scope(bess_bus, buses):
    """Node cost at the BESS transformer meter: its busbar and the feeder nodes behind it, settled as one meter.

    Buses of a node share the prefix of the busbar (bus_004_lv, bus_004_f1n1, ...).
    """
    prefix = bess_bus.removesuffix("_lv") + "_"
    feeders = sorted(bus for bus in set(buses) if bus != bess_bus and bus.startswith(prefix))
    return {"buses": [bess_bus, *feeders], "weights": {"node_cost": 1.0},
            "parameters": {"node_cost": {"aggregate": True}}}


def wear_terms(degradation, bess, dt):
    """Reward weights and parameters of the battery degradation cost (both terms linear).

    Cycle wear: cycle_cost per kWh discharged from the cells, charged as cycle_cost / 2 per kWh
    of cell throughput (charge + discharge). Calendar wear: calendar_cost per kWh of capacity and
    hour, per unit of SoC above calendar_soc (environment term soc_reserve with that maximum).
    """
    weights = {"throughput": degradation["cycle_cost"] / 2,
               "soc_reserve": degradation["calendar_cost"] * bess["e_cap_kwh"] * dt}
    return weights, {"soc_reserve": {"maximum": degradation["calendar_soc"]}}


class Config(SimpleNamespace):
    """JSON values with shared controller settings and reproducible run paths."""

    def __init__(self, path, settings=None):
        super().__init__(**(json.loads(Path(path).read_text(encoding="utf-8")) | deepcopy(settings or {})))
        if hasattr(self, "case_path"):
            self.case_path = str((ROOT / self.case_path).resolve())

    @classmethod
    def controller(cls, controller_type=None, settings=None):
        common = cls(FOLDER / "config.json")
        kind = controller_type or common.controller_type
        return cls(FOLDER / kind / "config.json",
                   vars(common) | (settings or {}) | {"controller_type": kind})

    def bess(self, data):
        return next(device for device in data["devices"]["bess"] if device["id"] == self.bess_id)

    def output_path(self, trial, root=None):
        """results/<case>/<objective>/<controller>/<run>[/<architecture>]/seed_<seed>."""
        folder = case_folder(self.case_path, root) / self.reward_term / self.controller_type / trial
        if self.controller_type == "sac":
            folder /= self.architecture
        return folder / f"seed_{self.seed}"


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
