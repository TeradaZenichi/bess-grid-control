"""Residual PPO with a fixed voltage penalty or the voltage excess as a constraint (objectives of residual_sac.cmdp)."""
from ..ppo.train import PPOTrainer
from ..residual_sac.cmdp import ConstrainedResidualSAC, FixedResidualSAC


class FixedResidualPPO(FixedResidualSAC, PPOTrainer):
    """Fixed voltage penalty with the weight of controllers.objectives."""


class ConstrainedResidualPPO(ConstrainedResidualSAC, PPOTrainer):
    """PPO-Lagrangian: the rollout keeps base reward and excess apart; each update prices the excess at the
    current multiplier."""
