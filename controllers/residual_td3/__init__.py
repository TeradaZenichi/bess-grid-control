"""Residual TD3: corrects the economic MPC per phase like controllers.residual_sac, with the TD3 update
of controllers.td3.

Same collector, objectives and variants as the residual SAC; only the actor and the update change.
API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/residual_td3/<run>/seed_<n>.
Train or Optuna: python -c "from controllers import residual_td3; residual_td3.main()"
"""
from ..common.config import ResidualConfig
from ..common.policy import policy as load_policy


class Config(ResidualConfig):
    KIND = "residual_td3"


def trainer(settings=None):
    """Fixed grid weights or a learned voltage multiplier."""
    from .cmdp import ConstrainedResidualTD3
    from .residual import ResidualTD3
    config = Config(settings)
    return {"fixed": ResidualTD3, "cmdp": ConstrainedResidualTD3}[config.variant](config)


def main(optuna=False, study=None, settings=None):
    """One training run of config.variant, or a worker of its Optuna study (default name <variant>_td3_v1)."""
    if optuna:
        from ..common.hpo import optimize
        config = Config(settings)
        return optimize(config, lambda: trainer(settings), study or f"{config.variant}_td3_v1")
    return trainer(settings).train()


def policy(path):
    """The TD3 policy of a residual run; act.base is the MPC net power of the step and act.set_limits its C windows."""
    td3 = load_policy(path, trainer)

    def act(m):
        command = td3(m)
        act.base = td3.collector.base.numpy()
        return command
    act.set_limits = td3.specialist.mpc.set_limits
    return act
