"""Residual SAC with the node voltage excess as a constraint (Lagrangian CMDP).

The multiplier rises while the training lanes exceed the voltage budget and falls to zero below it (dual
ascent). Feasible checkpoints rank by specialist cost, infeasible ones by excess above budget.

Budget (config.json `voltage_budget`): voltage excess of the economic MPC alone, pu.h per active step, summed over
the phase nodes of the BESS node (busbar and feeders, as tools.compare_grid), on the training blocks of the case it
names; `case` must match the case name, so a budget is never applied to another case silently.
"""
from math import atan, pi

import torch

from ..base import Config as ControllerConfig
from .residual import ResidualSAC


def case_budget(budget, case_name):
    """The calibrated budget (pu.h per step) of this case; an error for another case or a pending calibration."""
    if budget["case"] != case_name or budget["pu_h_per_step"] is None:
        raise ValueError(f"voltage_budget is for {budget['case']} ({budget['pu_h_per_step']}), the case is {case_name}: "
                         "calibrate it with tools.compare_grid mpc on training blocks")
    return budget["pu_h_per_step"]


class FixedResidualSAC(ResidualSAC):
    """Fixed voltage penalty from the grid MPC."""

    def scopes(self):
        scopes = super().scopes()
        scope, limits = scopes[self.config.bess_id], self.case.config["voltage_limits"]
        self.weight = ControllerConfig.controller("mpc").grid["weights"]["voltage"]
        scope["weights"]["voltage"] = self.weight * self.case.dt_h
        scope["parameters"]["voltage"] = {"v_min": limits["v_min_pu"], "v_max": limits["v_max_pu"]}
        return scopes


def feasible_score(cost, gap):
    """Positive and decreasing in cost when feasible, negative by violation otherwise."""
    return pi / 2 - atan(cost) if gap <= 0 else -gap


class ConstrainedResidualSAC(FixedResidualSAC):
    """Training reward: ResidualSAC plus multiplier x voltage excess (pu.h at the node buses)."""

    REWARD_SIZE = 2  # scaled base reward and voltage excess in pu.h

    def prepare(self):
        sizes = super().prepare()
        self.budget = case_budget(self.config.voltage_budget, self.case.config["name"])
        self.multiplier, self.updates = self.config.initial_multiplier, 0  # CHF per pu.h
        self.excess_sum = torch.zeros(self.config.num_envs, device=self.device, dtype=torch.float64)
        return sizes

    def update_multiplier(self, excess, active):
        """Dual ascent on the mean excess of the active lanes (pu.h per step); never below zero."""
        mean = float(excess[active].mean())
        self.multiplier = max(0.0, self.multiplier + self.config.multiplier_lr * (mean - self.budget))
        self.excess_sum[:len(active)] += excess * active
        return self.multiplier

    def episode_log(self, lane, steps):
        mean = float(self.excess_sum[lane]) / steps
        self.excess_sum[lane] = 0
        return {"voltage_multiplier": self.multiplier, "voltage_budget": self.budget, "voltage_excess_mean": mean,
                "voltage_budget_gap": mean - self.budget}

    def validation_reward(self, collector, rewards, before, after):
        excess = -collector.terms["voltage"] * self.case.dt_h
        self.validation_excess += excess * before.active
        return rewards + self.weight * excess - self.loss_cost(collector, before, after)

    def evaluate(self, *, actor=None):
        self.validation_excess = 0.0
        result = super().evaluate(actor=actor)
        rows = result["monthly"]
        for row, excess in zip(rows, self.validation_excess.tolist()):
            row["voltage_excess_pu_h"] = excess
        mean = float(self.validation_excess.sum()) / sum(row["steps"] for row in rows)
        cost = sum(row["raw_cost"] for row in rows)
        gap = mean - self.budget
        return result | {"score": feasible_score(cost, gap), "specialist_cost": cost,
                         "voltage_excess_mean": mean, "voltage_budget_gap": gap, "feasible": gap <= 0}

    def reward(self, collector, rewards, before, after, ended):
        excess = -collector.terms["voltage"] * self.case.dt_h  # pu.h of each lane over this step
        self.update_multiplier(excess, before.active)
        self.updates += 1
        if self.updates % 672 == 0:  # once a week of steps
            print(f"voltage multiplier {self.multiplier:.0f} CHF/pu.h")
        base = super().reward(collector, rewards + self.weight * excess, before, after, ended)
        self.replay_rewards = torch.stack((base, excess), dim=1)
        return base - self.multiplier * excess * self.REWARD_SCALE  # log at collection time

    def update(self, batch):
        base, excess = batch["reward"].split(1, dim=1)
        return super().update(batch | {"reward": base - self.multiplier * excess * self.REWARD_SCALE})
