"""SAC specialist that minimizes the node energy cost."""
import torch

from .train import SACTrainer, terminal_settlement


class NodeCostSAC(SACTrainer):
    """Meter cost relative to an idle battery, shaped by the value of the stored energy."""

    ACTION_MODE = "p_soc"

    def prepare(self):
        sizes = super().prepare()
        self.economic = "node_cost" in self.objective()
        if not self.economic:
            return sizes
        # Stored energy valued at the mean buy price of the training windows (shaping potential).
        prices = torch.as_tensor(self.case.prices[:, 0], device=self.device)
        steps = [step for window in self.episodes for step in range(window["start_step"], window["end_step_exclusive"])]
        self.energy_value = float(prices[steps].mean()) * self.bess["e_cap_kwh"]
        return sizes

    def objective(self):
        return self.objectives.economic()

    def initial_soc(self, lanes):
        low, high = self.bess["soc_min_frac"], self.bess["soc_max_frac"]
        return {lane: low + float(torch.rand(())) * (high - low) for lane in lanes}

    def reward(self, collector, rewards, before, after, ended):
        if not self.economic:
            return rewards
        # Bill relative to the idle battery: removes the load and PV variance, keeps the optimum.
        env, (buy, sell), cost = collector.env, before.rates.unbind(dim=-1), collector.terms["node_cost"]
        node = -cost / env.dt / torch.where(cost < 0, buy, sell)
        idle = node - after.previous_bess_pu[:, collector.target, :, 0].sum(dim=-1) * env.base_kva
        rewards = rewards + idle * torch.where(idle > 0, buy, sell) * env.dt
        target = collector.target
        # Window ends are truncations of continuous operation, so the potential is kept there.
        soc = before.bess_soc[:, target], after.bess_soc[:, target]
        kept = torch.where(ended, 0.0, self.config.gamma * soc[1])
        return (rewards + self.energy_value * (kept - soc[0])) * getattr(self.config, "reward_scale", 1.)

    def settlement(self, soc, buy, sell):
        return terminal_settlement(self.bess, soc, buy, sell) if self.economic else 0.
