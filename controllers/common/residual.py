import torch

from ..mpc.economic import EconomicMPC
from .radial import loss_margin
from .radial_training import RadialTraining


class Residual(RadialTraining):
    """Minimize grid penalties, wear and energy lost to phase transfers and reactive power."""

    def prepare(self):
        sizes = super().prepare()
        self.mpc = EconomicMPC(self.case, self.bess, {})
        self.mpc.margin = loss_margin(self.bess, self.case.dt_h)  # energy for any correction, restored at each step
        steps = [step for window in self.episodes for step in range(window["start_step"], window["end_step_exclusive"])]
        self.energy_price = float(self.case.prices[steps, 0].mean())
        return sizes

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

    def validation_reward(self, collector, rewards, before, after):
        """Price incremental losses once, without settling the MPC's terminal energy."""
        return rewards - self.loss_cost(collector, before, after)
