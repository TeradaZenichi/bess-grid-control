"""Residual PPO trainer for the selected grid services: the objective of ResidualSAC with the PPO update."""
from ..ppo.train import PPOTrainer
from ..residual_sac.residual import ResidualSAC


class ResidualPPO(ResidualSAC, PPOTrainer):
    """Minimize grid penalties, wear and energy lost to phase transfers and reactive power."""
