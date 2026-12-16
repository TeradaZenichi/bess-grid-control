"""Residual SAC with the node voltage excess as a constraint (Lagrangian CMDP).

The multiplier rises while the training lanes exceed the voltage budget and falls to zero below it (dual
ascent); validation keeps the fixed grid MPC weight, so checkpoints are chosen on the combined edge MPC objective.

Budget (config.json `voltage_budget`): voltage excess of the economic MPC alone, pu.h per active step, summed over
the phase nodes of the BESS node (busbar and feeders, as tools.compare_grid), on the validation weeks of the case it
names; `case` must match the case name, so a budget is never applied to another case silently.
"""
from ..base import Config as ControllerConfig
from .residual import ResidualSAC


def case_budget(budget, case_name):
    """The calibrated budget (pu.h per step) of this case; an error for another case or a pending calibration."""
    if budget["case"] != case_name or budget["pu_h_per_step"] is None:
        raise ValueError(f"voltage_budget is for {budget['case']} ({budget['pu_h_per_step']}), the case is {case_name}: "
                         "calibrate it with tools.compare_grid mpc")
    return budget["pu_h_per_step"]


class ConstrainedResidualSAC(ResidualSAC):
    """Training reward: ResidualSAC plus multiplier x voltage excess (pu.h at the node buses)."""

    def prepare(self):
        sizes = super().prepare()
        self.budget = case_budget(self.config.voltage_budget, self.case.config["name"])
        self.weight = ControllerConfig.controller("mpc").grid["weights"]["voltage"]
        self.multiplier, self.updates = self.config.initial_multiplier, 0  # CHF per pu.h
        self.excess_sum, self.excess_steps = 0.0, 0
        return sizes

    def scopes(self):
        scopes = super().scopes()
        scope, limits = scopes[self.config.bess_id], self.case.config["voltage_limits"]
        scope["weights"] |= {"voltage": ControllerConfig.controller("mpc").grid["weights"]["voltage"] * self.case.dt_h}
        scope["parameters"] |= {"voltage": {"v_min": limits["v_min_pu"], "v_max": limits["v_max_pu"]}}
        return scopes

    def update_multiplier(self, excess, active):
        """Dual ascent on the mean excess of the active lanes (pu.h per step); never below zero."""
        mean = float(excess[active].mean())
        self.multiplier = max(0.0, self.multiplier + self.config.multiplier_lr * (mean - self.budget))
        self.excess_sum, self.excess_steps = self.excess_sum + mean, self.excess_steps + 1
        return self.multiplier

    def episode_log(self):
        """Multiplier and mean excess of the steps since the last training episode row."""
        mean = self.excess_sum / max(self.excess_steps, 1)
        self.excess_sum, self.excess_steps = 0.0, 0
        return {"voltage_multiplier": self.multiplier, "voltage_budget": self.budget, "voltage_excess_mean": mean,
                "voltage_budget_gap": mean - self.budget}

    def reward(self, collector, rewards, before, after, ended):
        excess = -collector.terms["voltage"] * self.case.dt_h  # pu.h of each lane over this step
        self.update_multiplier(excess, before.active)
        self.updates += 1
        if self.updates % 672 == 0:  # once a week of steps
            print(f"voltage multiplier {self.multiplier:.0f} CHF/pu.h")
        rewards = rewards - (self.multiplier - self.weight) * excess  # the scope already charges the fixed weight
        return super().reward(collector, rewards, before, after, ended)
