"""PPO for any objective with a grid penalty (hooks of UnbalanceSAC)."""
from .train import PPOTrainer
from ..sac.unbalance import UnbalanceSAC


class UnbalancePPO(UnbalanceSAC, PPOTrainer):
    """Terms of config.objectives (controllers.objectives); per-phase P and Q."""
