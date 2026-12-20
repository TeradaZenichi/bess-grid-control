"""TD3 specialist for all objectives at once (objective of AllSAC)."""
from .train import TD3Trainer
from ..sac.all import AllSAC


class AllTD3(AllSAC, TD3Trainer):
    """E + V + U + O of controllers.objectives; per-phase P and Q."""
