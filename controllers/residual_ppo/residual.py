"""Residual PPO trainer for the node unbalance: the objective of ResidualSAC with the PPO update."""
from ..ppo.train import PPOTrainer
from ..residual_sac.residual import ResidualSAC


class ResidualPPO(ResidualSAC, PPOTrainer):
    """Minimize excess VUF, wear and energy lost to phase transfers and reactive power."""
