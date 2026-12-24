"""Residual PPO: corrects the economic MPC per phase like controllers.residual_sac, with the PPO update
of controllers.ppo.

Same collector, objectives and variants as the residual SAC; cmdp is a PPO-Lagrangian (reward minus multiplier x
voltage excess, the multiplier by dual ascent).
API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/unbalance/residual_ppo/<run>/seed_<n>.
Train or Optuna: python -c "from controllers import residual_ppo; residual_ppo.main()"
"""
from ..base import Config as ControllerConfig
from ..sac import FOLDER as SAC_FOLDER, Config as SACConfig, policy as sac_policy


class Config(SACConfig):
    def __init__(self, settings=None, architecture_settings=None):
        common = ControllerConfig.controller("residual_ppo", {"objectives": ("unbalance",)} | (settings or {}))
        ControllerConfig.__init__(self, SAC_FOLDER / "architectures" / common.architecture / "config.json",
                                  vars(common) | (architecture_settings or {}))


def trainer(settings=None):
    """Residual with no voltage penalty, a fixed weight or a learned multiplier."""
    from .cmdp import ConstrainedResidualPPO, FixedResidualPPO
    from .residual import ResidualPPO
    config = Config(settings)
    return {"residual": ResidualPPO, "fixed": FixedResidualPPO, "cmdp": ConstrainedResidualPPO}[config.variant](config)


def main(optuna=False, study=None, settings=None):
    """One training run of config.variant, or a worker of its Optuna study (default name <variant>_ppo_v1)."""
    if optuna:
        from ..sac.hpo import optimize
        config = Config(settings)
        return optimize(config, lambda: trainer(settings), study or f"{config.variant}_ppo_v1")
    return trainer(settings).train()


def policy(path):
    """The PPO policy of a residual run; act.base is the MPC net power of the step and act.set_limits its C windows."""
    ppo = sac_policy(path, trainer)

    def act(m):
        command = ppo(m)
        act.base = ppo.collector.base.numpy()
        return command
    act.set_limits = ppo.specialist.mpc.set_limits
    return act
