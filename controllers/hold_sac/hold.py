from ..common.hold import HoldObjective
from ..sac.train import SACTrainer


class HoldSAC(HoldObjective, SACTrainer):
    """Only grid penalties with the charge held near 50 %."""

    def search(self, trial):
        """The parameter only this algorithm has."""
        self.config.batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])
