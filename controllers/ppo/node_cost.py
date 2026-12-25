from .train import PPOTrainer
from ..common.direct import NodeCost


class NodeCostPPO(NodeCost, PPOTrainer):
    """PPO with the shared node cost objective hooks."""
