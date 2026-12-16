"""Residual SAC: corrects the economic MPC per phase; its own controller, built on the SAC of controllers.sac.

The MPC runs live on the SoC of each lane and sets the net power; the actor moves power between the phases
(zero sum) and sets Q (residual RL: Bouchkati et al. 2025, arXiv 2506.19353; Liu et al. 2024, arXiv 2408.06790).
Results: results/<case>/unbalance/residual_sac/<run>/seed_<n>. Train: python -m controllers.residual_sac
"""
from ..base import Config as ControllerConfig
from ..sac import FOLDER as SAC_FOLDER, Config as SACConfig


class Config(SACConfig):
    def __init__(self, settings=None, architecture_settings=None):
        common = ControllerConfig.controller("residual_sac", {"reward_term": "unbalance"} | (settings or {}))
        ControllerConfig.__init__(self, SAC_FOLDER / "architectures" / common.architecture / "config.json",
                                  vars(common) | (architecture_settings or {}))


def trainer(settings=None):
    """Residual with no voltage penalty, a fixed weight or a learned multiplier."""
    from .cmdp import ConstrainedResidualSAC, FixedResidualSAC
    from .residual import ResidualSAC
    config = Config(settings)
    return {"residual": ResidualSAC, "fixed": FixedResidualSAC, "cmdp": ConstrainedResidualSAC}[config.variant](config)
