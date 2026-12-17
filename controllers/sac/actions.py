"""Normalized BESS actions: per-phase P/Q or total active power with Q=0."""
from types import SimpleNamespace

import numpy as np
from gymnasium.spaces import Box

from .observation import FEATURE_NAMES


PHASE_NAMES = {"1": "a", "2": "b", "3": "c"}


def bess_actions(bess, base_kva, config):
    if config.action_mode == "radial":
        space = Box(-1., 1., shape=(5,), seed=config.seed)
        return SimpleNamespace(action_space=space, low=space.low, high=space.high)
    if config.action_mode == "per_phase":
        return PhaseActions(bess, base_kva, config)
    return ActivePowerActions(bess, base_kva, config)


class PhaseActions:
    """All P coordinates followed by all Q, mapped linearly from [-1, 1] to pu bounds."""

    def __init__(self, bess, base_kva, config):
        self.id = bess["id"]
        self.phases = tuple(PHASE_NAMES.get(str(phase).lower(), str(phase).lower())
                            for phase in bess.get("phases") or "abc")
        count = len(self.phases) if bess.get("dispatch_mode") == "per_phase" else 1
        charge = min(bess["p_charge_max_kw"], bess["s_max_kva"]) / count
        discharge = min(bess["p_discharge_max_kw"], bess["s_max_kva"]) / count
        reactive = (bess["s_max_kva"] if bess["reactive_control"] else 0.0) / count
        self.low = np.array([-discharge] * count + [-reactive] * count) / base_kva
        self.high = np.array([charge] * count + [reactive] * count) / base_kva
        self.action_space = Box(-1., 1., shape=self.low.shape, dtype=np.float32, seed=config.seed)

    def command(self, action):
        from opendss_environment import Action, PhaseAction, TotalAction

        p, q = np.split(self.low + (np.asarray(action) + 1) * (self.high - self.low) / 2, 2)
        if len(p) == 1:
            return Action(bess={self.id: TotalAction(float(p[0]), float(q[0]))})
        return Action(bess={self.id: PhaseAction(dict(zip(self.phases, p.tolist())), dict(zip(self.phases, q.tolist())))})


class ActivePowerActions:
    def __init__(self, bess, base_kva, config):
        if config.action_mode not in ("p_fixed", "p_soc"):
            raise ValueError(f"Unknown SAC action mode: {config.action_mode}")
        self.bess = SimpleNamespace(**bess)
        self.mode, self.history_steps = config.action_mode, config.history_steps
        self.dt = getattr(config, "dt_h", None)
        self.charge = min(self.bess.p_charge_max_kw, self.bess.s_max_kva)
        self.discharge = min(self.bess.p_discharge_max_kw, self.bess.s_max_kva)
        self.rating = max(self.charge, self.discharge)
        self.base_kva = base_kva
        self.low, self.high = np.array([-self.discharge / base_kva]), np.array([self.charge / base_kva])
        self.action_space = Box(-1., 1., shape=(1,), dtype=np.float32, seed=config.seed)

    def project(self, state, action):
        lo, hi = -self.discharge, self.charge
        if self.mode == "p_soc":
            idx = FEATURE_NAMES.index("soc_frac")
            if isinstance(state, dict):
                soc = state["history"][..., -1, idx:idx + 1]
            else:
                idx -= self.history_steps + len(FEATURE_NAMES)
                soc = state[..., idx:idx + 1]
            b = self.bess
            lo = -((soc - b.soc_min_frac) * b.e_cap_kwh * b.eta_discharge / self.dt).clip(0, self.discharge)
            hi = ((b.soc_max_frac - soc) * b.e_cap_kwh / (self.dt * b.eta_charge)).clip(0, self.charge)
        return (lo + (action + 1) * (hi - lo) / 2) / self.rating

    def command(self, action):
        from opendss_environment import Action, TotalAction

        return Action(bess={self.bess.id: TotalAction(float(action[0]) * self.rating / self.base_kva)})
