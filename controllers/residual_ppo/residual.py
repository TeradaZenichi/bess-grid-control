from ..common.residual import Residual
from ..ppo.train import PPOTrainer


class ResidualPPO(Residual, PPOTrainer):
    """PPO correction of the economic MPC."""
