"""Residual SAC: corrects the economic MPC per phase; its own controller, built on the SAC of controllers.sac.

The MPC runs live on the SoC of each lane and sets the net power; the actor moves power between the phases
(zero sum) and sets Q (residual RL: Bouchkati et al. 2025, arXiv 2506.19353; Liu et al. 2024, arXiv 2408.06790).
API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/residual_sac/<run>/seed_<n>.
Train or Optuna: python -c "from controllers import residual_sac; residual_sac.main()"
"""
from ..common.config import ResidualConfig
from ..common.policy import policy as load_policy


class Config(ResidualConfig):
    KIND = "residual_sac"


def trainer(settings=None):
    """Fixed grid weights or a learned voltage multiplier."""
    from .cmdp import ConstrainedResidualSAC
    from .residual import ResidualSAC
    config = Config(settings)
    return {"fixed": ResidualSAC, "cmdp": ConstrainedResidualSAC}[config.variant](config)


def main(optuna=False, study=None, settings=None):
    """One training run of config.variant, or a worker of its Optuna study (default name <variant>_radial_v1)."""
    if optuna:
        from ..common.hpo import optimize
        config = Config(settings)
        return optimize(config, lambda: trainer(settings), study or f"{config.variant}_radial_v1")
    return trainer(settings).train()


def policy(path):
    """The SAC policy of a residual run; act.base is the MPC net power of the step and act.set_limits its C windows."""
    sac = load_policy(path, trainer)

    def act(m):
        command = sac(m)
        act.base = sac.collector.base.numpy()
        return command
    act.set_limits = sac.specialist.mpc.set_limits
    return act
