"""Train and load ValueAnalytic policies."""
from ..common.config import AgentConfig
from ..common.policy import policy as load_policy
from ..objectives import TERMS


class Config(AgentConfig):
    KIND = "analytic"
    DEFAULTS = {"objectives": TERMS}


def trainer(settings=None):
    from .train import ValueAnalytic
    return ValueAnalytic(Config(settings))


def main(optuna=False, study="analytic_v1", settings=None):
    if optuna:
        from ..common.hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path):
    return load_policy(path, trainer)
