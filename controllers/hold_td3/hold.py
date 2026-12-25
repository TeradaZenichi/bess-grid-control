from ..common.hold import HoldObjective
from ..td3.train import TD3Trainer


class HoldTD3(HoldObjective, TD3Trainer):
    """Only grid penalties with the charge held near 50 %."""

    def search(self, trial):
        self.config.exploration_noise = trial.suggest_float("exploration_noise", .05, .3)
