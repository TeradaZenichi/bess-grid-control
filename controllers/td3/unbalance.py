"""TD3 for any objective with a grid penalty (hooks of UnbalanceSAC)."""
from .train import TD3Trainer
from ..sac.unbalance import UnbalanceSAC


class UnbalanceTD3(UnbalanceSAC, TD3Trainer):
    """Terms of config.objectives (controllers.objectives); per-phase P and Q."""
