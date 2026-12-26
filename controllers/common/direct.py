"""Reward hooks shared by the direct agents."""
import torch

from .settlement import terminal_settlement
from .structured import StructuredCollector


class NodeCost:
    """Meter cost relative to an idle battery, shaped by the value of the stored energy."""

    ACTION_MODE = "p_soc"

    def prepare(self):
        if self.ACTION_MODE == "structured" or self.config.action_mode == "structured":
            self.ACTION_MODE, self.COLLECTOR = "structured", StructuredCollector
        sizes = super().prepare()
        if self.ACTION_MODE == "structured":
            last = [*self.actor.network.modules()][-1]
            torch.nn.init.uniform_(last.weight[:6], -1e-3, 1e-3)
            torch.nn.init.zeros_(last.bias[:6])
            if hasattr(self, "target_actor"):
                self.target_actor.load_state_dict(self.actor.state_dict())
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


class Unbalance(NodeCost):
    """Per-phase P and Q for any objective with a grid penalty."""

    ACTION_MODE = "per_phase"
    # The training reward is divided by the penalty of 1 %.step of VUF excess, so returns stay near unity
    # (SAC is sensitive to the reward scale); a common factor keeps the optimum. Validation uses the real cost.
    REWARD_SCALE = 1 / 25

    def objective(self):
        return self.objectives.select(self.config.objectives)

    def reward(self, collector, rewards, before, after, ended):
        return super().reward(collector, rewards, before, after, ended) * self.REWARD_SCALE
