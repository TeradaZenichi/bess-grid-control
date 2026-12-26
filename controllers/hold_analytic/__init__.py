"""Train and load HoldAnalytic policies."""
from ..common.config import AgentConfig
from ..common.policy import policy as load_policy
from ..objectives import TERMS


class Config(AgentConfig):
    KIND = "hold_analytic"
    DEFAULTS = {"objectives": TERMS[1:]}


def trainer(settings=None):
    from .train import HoldAnalytic
    return HoldAnalytic(Config(settings))


def main(optuna=False, study="hold_analytic_v1", settings=None):
    if optuna:
        from ..common.hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path):
    return load_policy(path, trainer)
