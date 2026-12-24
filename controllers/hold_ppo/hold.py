"""PPO with the charge held near 50 %: the objective of HoldSAC with the PPO update."""
from ..hold_sac.hold import HoldSAC
from ..ppo.train import PPOTrainer


class HoldPPO(HoldSAC, PPOTrainer):
    """Only the terms of config.objectives in the reward: no bill, wear or losses."""

    def search(self, trial):
        self.config.initial_log_std = trial.suggest_float("initial_log_std", -2., 0.)
