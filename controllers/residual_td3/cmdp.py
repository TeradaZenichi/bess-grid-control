"""Residual TD3 with voltage excess as a constraint (objectives of residual_sac.cmdp)."""
from ..residual_sac.cmdp import ConstrainedResidualSAC
from ..td3.train import TD3Trainer


class ConstrainedResidualTD3(ConstrainedResidualSAC, TD3Trainer):
    """Learned voltage multiplier (dual ascent); the replay keeps base reward and excess apart."""
