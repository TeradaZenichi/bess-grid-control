"""PPO specialist for all objectives at once (objective of AllSAC)."""
from .train import PPOTrainer
from ..sac.all import AllSAC


class AllPPO(AllSAC, PPOTrainer):
    """E + V + U + O of controllers.objectives; per-phase P and Q."""
