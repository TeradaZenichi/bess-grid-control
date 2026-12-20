"""TD3 specialist that keeps the node unbalance below its limit at the lowest node cost (objective of UnbalanceSAC)."""
from .train import TD3Trainer
from ..sac.unbalance import UnbalanceSAC


class UnbalanceTD3(UnbalanceSAC, TD3Trainer):
    """Node cost plus the VUF penalty of controllers.objectives; per-phase P and Q."""
