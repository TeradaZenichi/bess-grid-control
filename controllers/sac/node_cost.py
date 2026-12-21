"""SAC specialist that minimizes the node energy cost."""
import pandas as pd
import torch

from .train import SACTrainer, terminal_settlement


def past_bill(case, bess, steps, objectives, zone):
    """Fixed training baseline by local time slot, excluding the current day and held-out weeks."""
    from ..mpc.replay import node_load
    clock = pd.DatetimeIndex(case.timestamps).tz_convert(zone)
    bills = pd.Series(float("nan"), index=clock)
    bills.iloc[steps] = objectives.bill(node_load(case, bess)[steps], *case.prices[steps].T)
    daily = bills.groupby([clock.date, clock.time]).mean().unstack()
    previous = daily.expanding().mean().shift().fillna(0.)
    return previous.to_numpy()[previous.index.get_indexer(clock.date), previous.columns.get_indexer(clock.time)]


class NodeCostSAC(SACTrainer):
    """Meter cost shaped by the value of stored energy."""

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
        self.baseline = None
        if getattr(self.config, "past_bill", False):
            values = past_bill(self.case, self.bess, steps, self.objectives, self.config.observation_timezone)
            self.baseline = torch.as_tensor(values, device=self.device)
        return sizes

    def objective(self):
        return self.objectives.economic()

    def initial_soc(self, lanes):
        low, high = self.bess["soc_min_frac"], self.bess["soc_max_frac"]
        return {lane: low + float(torch.rand(())) * (high - low) for lane in lanes}

    def reward(self, collector, rewards, before, after, ended):
        if not self.economic:
            return rewards
        target = collector.target
        # Window ends are truncations of continuous operation, so the potential is kept there.
        soc = before.bess_soc[:, target], after.bess_soc[:, target]
        kept = torch.where(ended, 0.0, self.config.gamma * soc[1])
        if self.baseline is not None:
            rewards = rewards + self.baseline[before.index]
        return (rewards + self.energy_value * (kept - soc[0])) * getattr(self.config, "reward_scale", 1.)

    def settlement(self, soc, buy, sell):
        return terminal_settlement(self.bess, soc, buy, sell) if self.economic else 0.
