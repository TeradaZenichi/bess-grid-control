"""SAC specialist that minimizes the node energy cost."""
import torch

from .train import SACTrainer, terminal_settlement


class NodeCostSAC(SACTrainer):
    """Meter cost shaped by the value of stored energy."""

    ACTION_MODE = "p_soc"

    def prepare(self):
        sizes = super().prepare()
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
        target = collector.target
        # Window ends are truncations of continuous operation, so the potential is kept there.
        soc = before.bess_soc[:, target], after.bess_soc[:, target]
        kept = torch.where(ended, 0.0, self.config.gamma * soc[1])
        return rewards + self.energy_value * (kept - soc[0])

    def settlement(self, soc, buy, sell):
        return terminal_settlement(self.bess, soc, buy, sell)
