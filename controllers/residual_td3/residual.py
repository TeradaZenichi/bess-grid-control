"""Residual TD3 trainer for the selected grid services: the objective of ResidualSAC with the TD3 update."""
from ..residual_sac.residual import ResidualSAC
from ..td3.train import TD3Trainer


class ResidualTD3(ResidualSAC, TD3Trainer):
    """Minimize grid penalties, wear and energy lost to phase transfers and reactive power."""
