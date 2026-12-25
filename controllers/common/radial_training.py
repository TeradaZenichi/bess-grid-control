import torch

from .radial_collection import FEATURE_NAMES, ResidualCollector


class RadialTraining:
    """Five-action correction of a balanced base command."""

    ACTION_MODE = "radial"
    FEATURES = FEATURE_NAMES
    COLLECTOR = ResidualCollector
    REWARD_SCALE = 1 / 25  # 1 %.step of VUF excess, as in Unbalance
    INITIAL_WEIGHT = 1e-3  # last actor layer: the actor starts at a zero correction

    def prepare(self):
        sizes = super().prepare()
        last, actions = [*self.actor.network.modules()][-1], sizes[1]
        torch.nn.init.uniform_(last.weight[:actions], -self.INITIAL_WEIGHT, self.INITIAL_WEIGHT)
        torch.nn.init.zeros_(last.bias[:actions])
        if hasattr(self, "target_actor"):
            self.target_actor.load_state_dict(self.actor.state_dict())
        return sizes

    def run_name(self):
        """The variant leads the default trial name: both variants share one results folder."""
        return f"{self.config.variant}_{super().run_name()}"

    def hpo(self, trial):
        c = self.config
        c.actor_lr = trial.suggest_float("actor_lr", 1e-4, 3e-3, log=True)
        c.critic_lr = trial.suggest_float("critic_lr", 1e-4, 3e-3, log=True)
        if c.variant == "cmdp":
            c.multiplier_lr = trial.suggest_float("multiplier_lr", 500, 10000, log=True)
        vars(c).update(c.network.hpo(trial))
        self.optuna_trial = trial
        return self.train(trial=f"{trial.study.study_name}_trial_{trial.number:03d}")["score"]
