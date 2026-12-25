from ..common.hold import HoldObjective
from ..ppo.train import PPOTrainer


class HoldPPO(HoldObjective, PPOTrainer):
    """Only grid penalties with the charge held near 50 %."""

    def search(self, trial):
        self.config.initial_log_std = trial.suggest_float("initial_log_std", -2., 0.)
