"""TD3 with the charge held near 50 %: the objective of HoldSAC with the TD3 update."""
from ..hold_sac.hold import HoldSAC
from ..td3.train import TD3Trainer


class HoldTD3(HoldSAC, TD3Trainer):
    """Only the terms of config.objectives in the reward: no bill, wear or losses."""

    def search(self, trial):
        self.config.exploration_noise = trial.suggest_float("exploration_noise", .05, .3)
