"""Normalized BESS actions of the Torch trainers: per-phase P/Q, total active power with Q=0, or radial."""
from types import SimpleNamespace

import numpy as np
from gymnasium.spaces import Box

from .observation import FEATURE_NAMES


def bess_actions(bess, base_kva, config):
    if config.action_mode in ("radial", "structured"):
        size = 5 if config.action_mode == "radial" else 6
        space = Box(-1., 1., shape=(size,), seed=config.seed)
        return SimpleNamespace(action_space=space, low=space.low, high=space.high)
    if config.action_mode == "per_phase":
        return PhaseActions(bess, base_kva, config)
    return ActivePowerActions(bess, base_kva, config)


class PhaseActions:
    """All P coordinates followed by all Q, mapped linearly from [-1, 1] to pu bounds."""

    def __init__(self, bess, base_kva, config):
        count = len(bess.get("phases") or "abc") if bess.get("dispatch_mode") == "per_phase" else 1
        charge = min(bess["p_charge_max_kw"], bess["s_max_kva"]) / count
        discharge = min(bess["p_discharge_max_kw"], bess["s_max_kva"]) / count
        reactive = (bess["s_max_kva"] if bess["reactive_control"] else 0.0) / count
        self.low = np.array([-discharge] * count + [-reactive] * count) / base_kva
        self.high = np.array([charge] * count + [reactive] * count) / base_kva
        self.action_space = Box(-1., 1., shape=self.low.shape, dtype=np.float32, seed=config.seed)


class ActivePowerActions:
    def __init__(self, bess, base_kva, config):
        self.bess = SimpleNamespace(**bess)
        self.history_steps = config.history_steps
        self.zero_centered = getattr(config, "zero_centered", False)
        self.dt = getattr(config, "dt_h", None)
        self.charge = min(self.bess.p_charge_max_kw, self.bess.s_max_kva)
        self.discharge = min(self.bess.p_discharge_max_kw, self.bess.s_max_kva)
        self.rating = max(self.charge, self.discharge)
        self.low, self.high = np.array([-self.discharge / base_kva]), np.array([self.charge / base_kva])
        self.action_space = Box(-1., 1., shape=(1,), dtype=np.float32, seed=config.seed)

    def project(self, state, action):
        idx = FEATURE_NAMES.index("soc_frac")
        if isinstance(state, dict):
            soc = state["history"][..., -1, idx:idx + 1]
        else:
            idx -= self.history_steps + len(FEATURE_NAMES)
            soc = state[..., idx:idx + 1]
        b = self.bess
        lo = -((soc - b.soc_min_frac) * b.e_cap_kwh * b.eta_discharge / self.dt).clip(0, self.discharge)
        hi = ((b.soc_max_frac - soc) * b.e_cap_kwh / (self.dt * b.eta_charge)).clip(0, self.charge)
        if self.zero_centered:
            return action * hi.where(action >= 0, -lo) / self.rating
        return (lo + (action + 1) * (hi - lo) / 2) / self.rating
