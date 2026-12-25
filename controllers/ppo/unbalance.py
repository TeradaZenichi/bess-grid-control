from .train import PPOTrainer
from ..common.direct import Unbalance


class UnbalancePPO(Unbalance, PPOTrainer):
    """PPO with the shared unbalance objective hooks."""
