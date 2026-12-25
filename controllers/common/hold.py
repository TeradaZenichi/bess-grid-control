"""Direct grid agent with the charge held near 50 %: a rule sets the net power, the actor moves power between phases and sets Q."""
import numpy as np

from .radial_training import RadialTraining
from ..rules import hold_power


class Hold:
    """Stands in for the MPC of ResidualCollector: the net power of rules.phase_balance."""

    def __init__(self, bess):
        self.bess = bess

    def act(self, index, soc, loads):
        return hold_power(np.asarray(soc), self.bess)[:, None, None]


class HoldObjective(RadialTraining):
    """Only the terms of config.objectives in the reward: no bill, wear or losses."""

    def prepare(self):
        sizes = super().prepare()
        self.mpc = Hold(self.bess)
        return sizes

    def objective(self):
        return self.objectives.select(self.config.objectives)

    def reward(self, collector, rewards, before, after, ended):
        return rewards * self.REWARD_SCALE

    def validation_reward(self, collector, rewards, before, after):
        return rewards

    def hpo(self, trial):
        self.config.history_steps = trial.suggest_categorical("history_steps", [1, 4, 8])
        self.search(trial)
        return super().hpo(trial)
