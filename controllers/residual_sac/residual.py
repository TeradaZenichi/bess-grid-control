"""Residual SAC trainer for the node unbalance, on top of the economic MPC run live (ResidualCollector)."""
import torch

from ..base import Config as ControllerConfig
from ..mpc.grid import EconomicMPC
from ..sac.train import SACTrainer, terminal_settlement
from .collector import FEATURE_NAMES, ResidualCollector


class ResidualSAC(SACTrainer):
    """Reward: VUF above vuf_max_pct at the node buses (grid MPC weight, CHF per %.h), battery wear, and the stored
    energy the correction loses (transfer and reactive losses) at the mean buy price. The correction acts within
    the step, so the critic sees the immediate reward only (gamma 0 in config.json). The correction reaches at most
    `residual` (config.json) of the phase range (residual_v1 used 0.5)."""

    ACTION_MODE = "per_phase"
    FEATURES = FEATURE_NAMES
    COLLECTOR = ResidualCollector
    REWARD_SCALE = 1 / 25  # 1 %.step of VUF excess, as in UnbalanceSAC
    INITIAL_WEIGHT = 1e-3  # last actor layer: the actor starts at a zero correction (the MPC alone)

    def prepare(self):
        sizes = super().prepare()
        self.mpc = EconomicMPC(self.case, self.bess, {})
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

    def reward(self, collector, rewards, before, after, ended):
        return (rewards - self.loss_cost(collector, before, after)) * self.REWARD_SCALE

    def loss_cost(self, collector, before, after):
        bess, target = self.bess, collector.target
        power = collector.base[before.index]
        cell = torch.where(power > 0, power * bess["eta_charge"], power / bess["eta_discharge"]) * self.case.dt_h
        expected = (before.bess_soc[:, target] + cell / bess["e_cap_kwh"]).clamp(bess["soc_min_frac"], bess["soc_max_frac"])
        lost = (expected - after.bess_soc[:, target]) * bess["e_cap_kwh"]
        return self.energy_price * lost

    def hpo(self, trial):
        c = self.config
        c.actor_lr = trial.suggest_float("actor_lr", 1e-4, 1e-3, log=True)
        c.critic_lr = trial.suggest_float("critic_lr", 1e-4, 1e-3, log=True)
        c.residual = trial.suggest_float("residual", 0.25, 1.0)
        if c.variant == "cmdp":
            c.multiplier_lr = trial.suggest_float("multiplier_lr", 500, 10000, log=True)
        self.optuna_trial = trial
        return self.train(trial=f"{trial.study.study_name}_trial_{trial.number:03d}")["score"]

    def settlement(self, soc, buy, sell):
        return terminal_settlement(self.bess, soc, buy, sell)
