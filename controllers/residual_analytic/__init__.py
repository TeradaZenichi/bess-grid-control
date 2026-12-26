"""Train and load ResidualAnalytic policies."""
from ..common.config import AgentConfig
from ..common.policy import policy as load_policy
from ..objectives import TERMS


class Config(AgentConfig):
    KIND = "residual_analytic"
    DEFAULTS = {"objectives": TERMS}


def trainer(settings=None):
    from .train import ResidualAnalytic
    return ResidualAnalytic(Config(settings))


def main(optuna=False, study="residual_analytic_v1", settings=None):
    if optuna:
        from ..common.hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path):
    agent = load_policy(path, trainer)

    def act(m):
        command = agent(m)
        act.base = agent.collector.base.numpy()
        return command
    act.set_limits = agent.specialist.mpc.set_limits
    return act
