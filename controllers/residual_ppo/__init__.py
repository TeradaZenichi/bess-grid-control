"""Residual PPO: corrects the economic MPC per phase like controllers.residual_sac, with the PPO update
of controllers.ppo.

Same collector, objectives and variants as the residual SAC; cmdp is a PPO-Lagrangian (reward minus multiplier x
voltage excess, the multiplier by dual ascent).
API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/residual_ppo/<run>/seed_<n>.
Train or Optuna: python -c "from controllers import residual_ppo; residual_ppo.main()"
"""
from ..common.config import ResidualConfig
from ..common.policy import policy as load_policy


class Config(ResidualConfig):
    KIND = "residual_ppo"


def trainer(settings=None):
    """Fixed grid weights or a learned voltage multiplier."""
    from .cmdp import ConstrainedResidualPPO
    from .residual import ResidualPPO
    config = Config(settings)
    return {"fixed": ResidualPPO, "cmdp": ConstrainedResidualPPO}[config.variant](config)


def main(optuna=False, study=None, settings=None):
    """One training run of config.variant, or a worker of its Optuna study (default name <variant>_ppo_v1)."""
    if optuna:
        from ..common.hpo import optimize
        config = Config(settings)
        return optimize(config, lambda: trainer(settings), study or f"{config.variant}_ppo_v1")
    return trainer(settings).train()


def policy(path):
    """The PPO policy of a residual run; act.base is the MPC net power of the step and act.set_limits its C windows."""
    ppo = load_policy(path, trainer)

    def act(m):
        command = ppo(m)
        act.base = ppo.collector.base.numpy()
        return command
    act.set_limits = ppo.specialist.mpc.set_limits
    return act
