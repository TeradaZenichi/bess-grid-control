"""Residual TD3 with a fixed voltage penalty or the voltage excess as a constraint (objectives of residual_sac.cmdp)."""
from ..residual_sac.cmdp import ConstrainedResidualSAC, FixedResidualSAC
from ..td3.train import TD3Trainer


class FixedResidualTD3(FixedResidualSAC, TD3Trainer):
    """Fixed voltage penalty with the weight of controllers.objectives."""


class ConstrainedResidualTD3(ConstrainedResidualSAC, TD3Trainer):
    """Learned voltage multiplier (dual ascent); the replay keeps base reward and excess apart."""
