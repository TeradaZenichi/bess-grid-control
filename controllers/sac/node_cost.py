"""SAC specialist that minimizes the node energy cost."""
import torch

from .train import SACTrainer, terminal_settlement


class NodeCostSAC(SACTrainer):
    """Node cost relative to an idle battery, shaped by the value of the stored energy."""

    ACTION_MODE = "p_soc"

    def prepare(self):
        sizes = super().prepare()
        # Stored energy valued at the mean buy price of the training windows (shaping potential).
        prices = torch.as_tensor(self.case.prices[:, 0], device=self.device)
        steps = [step for window in self.episodes for step in range(window["start_step"], window["end_step_exclusive"])]
        self.energy_value = float(prices[steps].mean()) * self.bess["e_cap_kwh"]
        return sizes

    def initial_soc(self, lanes):
        low, high = self.bess["soc_min_frac"], self.bess["soc_max_frac"]
        return {lane: low + float(torch.rand(())) * (high - low) for lane in lanes}

    def reward(self, collector, rewards, before, after, ended):
        env, target = collector.env, collector.target
        # The node cost term -C(L + p) gives the node import P = L + p; add back C(L), the idle-battery
        # cost. Degradation terms stay in the reward as they are (both are zero for an idle battery at
        # or below the calendar SoC).
        dt, (buy, sell), cost = env.case.dt_h, before.rates.unbind(dim=-1), collector.terms["node_cost"]
        node = -cost / dt / torch.where(cost < 0, buy, sell)
        idle = node - after.previous_bess_pu[:, target, :, 0].sum(dim=-1) * env.base_kva
        rewards = rewards + idle * torch.where(idle > 0, buy, sell) * dt
        # Window ends are truncations of continuous operation, so the potential is kept there.
        soc = before.bess_soc[:, target], after.bess_soc[:, target]
        kept = torch.where(ended, 0.0, self.config.gamma * soc[1])
        return rewards + self.energy_value * (kept - soc[0])

    def settlement(self, soc, buy, sell):
        return terminal_settlement(self.bess, soc, buy, sell)
