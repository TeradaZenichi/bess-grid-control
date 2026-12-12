"""Residual SAC with the node voltage excess as a constraint (Lagrangian CMDP).

The multiplier rises while the training lanes exceed the voltage budget and falls to zero below it (dual
ascent); validation keeps the fixed grid MPC weight, so checkpoints are chosen on the combined edge MPC objective.
"""
from ..base import Config as ControllerConfig
from .residual_live import LiveResidualSAC


class ConstrainedResidualSAC(LiveResidualSAC):
    """Training reward: ResidualSAC plus multiplier x voltage excess (pu.h at the node buses)."""

    BUDGET = 4.31 / 8064  # pu.h per step: the economic MPC alone on the validation weeks
    MULTIPLIER_LR = 2500.0  # CHF per pu.h, per (pu.h per step) above the budget, per step

    def prepare(self):
        sizes = super().prepare()
        self.weight = ControllerConfig.controller("mpc").grid["weights"]["voltage"]
        self.multiplier = self.weight  # starts at the grid MPC weight (CHF per pu.h)
        return sizes

    def scopes(self):
        scopes = super().scopes()
        scope, limits = scopes[self.config.bess_id], self.case.config["voltage_limits"]
        scope["weights"] |= {"voltage": ControllerConfig.controller("mpc").grid["weights"]["voltage"] * self.case.dt_h}
        scope["parameters"] |= {"voltage": {"v_min": limits["v_min_pu"], "v_max": limits["v_max_pu"]}}
        return scopes

    def reward(self, collector, rewards, before, after, ended):
        excess = -collector.terms["voltage"] * self.case.dt_h  # pu.h of each lane over this step
        self.multiplier = max(0.0, self.multiplier + self.MULTIPLIER_LR * (float(excess[before.active].mean()) - self.BUDGET))
        if ended.any():
            print(f"voltage multiplier {self.multiplier:.0f} CHF/pu.h")
        rewards = rewards - (self.multiplier - self.weight) * excess  # the scope already charges the fixed weight
        return super().reward(collector, rewards, before, after, ended)
