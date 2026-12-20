"""Residual TD3 trainer for the node unbalance: the objective of ResidualSAC with the TD3 update."""
from ..residual_sac.residual import ResidualSAC
from ..td3.train import TD3Trainer


class ResidualTD3(ResidualSAC, TD3Trainer):
    """Minimize excess VUF, wear and energy lost to phase transfers and reactive power."""
