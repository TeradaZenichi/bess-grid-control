"""Residual SAC trainer for the selected grid services, on top of the economic MPC run live (ResidualCollector)."""
import torch

from ..mpc.economic import EconomicMPC
from ..sac.train import SACTrainer
from .collector import FEATURE_NAMES, ResidualCollector


def loss_margin(bess, dt):
    """Largest inverter loss of one step (kWh): moving m kW between three phases limited to r kVA loses
    k m + q (3 - sum(p^2) / r^2) / 3 with all the remaining kVA as Q; one side of the move is a single phase, so
    m <= r and sum(p^2) >= 1.5 m^2 for any net power. The maximum over a = m / r is at min(1, k r / q)."""
    k, q, r = 2 * (1 - bess["inverter_efficiency"]), bess["q_loss_rated_kw"], bess["s_max_kva"] / 3
    a = min(1., k * r / q)
    return (k * r * a + q * (1 - a**2 / 2)) * dt


class ResidualSAC(SACTrainer):
    """Minimize grid penalties, wear and energy lost to phase transfers and reactive power."""

    ACTION_MODE = "radial"
    FEATURES = FEATURE_NAMES
    COLLECTOR = ResidualCollector
    REWARD_SCALE = 1 / 25  # 1 %.step of VUF excess, as in UnbalanceSAC
    INITIAL_WEIGHT = 1e-3  # last actor layer: the actor starts at a zero correction (the MPC alone)

    def prepare(self):
        sizes = super().prepare()
        self.mpc = EconomicMPC(self.case, self.bess, {})
        self.mpc.margin = loss_margin(self.bess, self.case.dt_h)  # energy for any correction, restored at each step
        last, actions = [*self.actor.network.modules()][-1], sizes[1]
        torch.nn.init.uniform_(last.weight[:actions], -self.INITIAL_WEIGHT, self.INITIAL_WEIGHT)
        torch.nn.init.zeros_(last.bias[:actions])
        if hasattr(self, "target_actor"):
            self.target_actor.load_state_dict(self.actor.state_dict())
        steps = [step for window in self.episodes for step in range(window["start_step"], window["end_step_exclusive"])]
        self.energy_price = float(self.case.prices[steps, 0].mean())
        return sizes

    def run_name(self):
        """The variant leads the default trial name: both variants share one results folder."""
        return f"{self.config.variant}_{super().run_name()}"

    def objective(self):
        return self.objectives.select([k for k in self.config.objectives if k != "economic"]) | self.objectives.wear()

    def reward(self, collector, rewards, before, after, ended):
        return (rewards - self.loss_cost(collector, before, after)) * self.REWARD_SCALE

    def loss_cost(self, collector, before, after):
        bess, target = self.bess, collector.target
        power = collector.base
        cell = torch.where(power > 0, power * bess["eta_charge"], power / bess["eta_discharge"]) * self.case.dt_h
        expected = (before.bess_soc[:, target] + cell / bess["e_cap_kwh"]).clamp(bess["soc_min_frac"], bess["soc_max_frac"])
        lost = (expected - after.bess_soc[:, target]) * bess["e_cap_kwh"]
        return self.energy_price * lost

    def hpo(self, trial):
        c = self.config
        c.actor_lr = trial.suggest_float("actor_lr", 1e-4, 3e-3, log=True)
        c.critic_lr = trial.suggest_float("critic_lr", 1e-4, 3e-3, log=True)
        if c.variant == "cmdp":
            c.multiplier_lr = trial.suggest_float("multiplier_lr", 500, 10000, log=True)
        vars(c).update(c.network.hpo(trial))
        self.optuna_trial = trial
        return self.train(trial=f"{trial.study.study_name}_trial_{trial.number:03d}")["score"]

    def validation_reward(self, collector, rewards, before, after):
        """Price incremental losses once, without settling the MPC's terminal energy."""
        return rewards - self.loss_cost(collector, before, after)
