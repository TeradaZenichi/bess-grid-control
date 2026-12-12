"""Residual SAC that corrects the economic MPC to keep the node unbalance below its limit.

The MPC sets the net power (energy arbitrage over the day); the actor only moves power between the phases
(zero sum) and sets Q, at most RESIDUAL of the phase range, from the observation plus the MPC power
(residual RL: Bouchkati et al. 2025, arXiv 2506.19353; Liu et al. 2024, arXiv 2408.06790).
"""
import torch

from ..base import Config as ControllerConfig
from ..mpc.replay import base_schedule
from .train import SACTrainer, terminal_settlement


class ResidualSAC(SACTrainer):
    """Reward: VUF above vuf_max_pct at the node buses (grid MPC weight, CHF per %.h), battery wear, and the stored
    energy the correction loses (transfer and reactive losses) at the mean buy price. The correction acts within
    the step, so the critic sees the immediate reward only (GAMMA = 0)."""

    ACTION_MODE = "per_phase"
    RESIDUAL = 1.0  # residual_v1 used 0.5
    GAMMA = 0.0
    REWARD_SCALE = 1 / 25  # 1 %.step of VUF excess, as in UnbalanceSAC
    INITIAL_WEIGHT = 1e-3  # last actor layer: the actor starts at a zero correction (the MPC alone)

    def prepare(self):
        self.config.gamma = self.GAMMA
        settings = ControllerConfig.controller("mpc")
        self.bess = next(item.config for item in self.case.bess if item.id == self.config.bess_id)
        self.power, self.soc = base_schedule(self.case, self.bess, vars(settings), self.config.observation_timezone)
        sizes = super().prepare()
        last, half = self.actor.network[-1], sizes[1]
        with torch.no_grad():
            last.weight[:half].uniform_(-self.INITIAL_WEIGHT, self.INITIAL_WEIGHT)
            last.bias[:half].zero_()
        steps = [step for window in self.episodes for step in range(window["start_step"], window["end_step_exclusive"])]
        self.energy_price = float(self.case.prices[steps, 0].mean())
        return sizes

    def scopes(self):
        grid = ControllerConfig.controller("mpc").grid
        scopes = super().scopes()
        scope = scopes[self.config.bess_id]
        scope["weights"] |= {"unbalance": grid["weights"]["unbalance"] * self.case.dt_h}
        scope["parameters"] |= {"unbalance": {"maximum_pct": grid["vuf_max_pct"]}}
        return scopes

    def base(self):
        return self.power

    def initial_soc(self, lanes):
        return {lane: float(self.soc[window["start_step"]]) for lane, window in lanes.items()}

    def reward(self, collector, rewards, before, after, ended):
        bess, target = self.bess, collector.target
        power = collector.base[before.index]
        cell = torch.where(power > 0, power * bess["eta_charge"], power / bess["eta_discharge"]) * self.case.dt_h
        expected = (before.bess_soc[:, target] + cell / bess["e_cap_kwh"]).clamp(bess["soc_min_frac"], bess["soc_max_frac"])
        lost = (expected - after.bess_soc[:, target]) * bess["e_cap_kwh"]
        return (rewards - self.energy_price * lost) * self.REWARD_SCALE

    def settlement(self, soc, buy, sell):
        return terminal_settlement(self.bess, soc, buy, sell)
