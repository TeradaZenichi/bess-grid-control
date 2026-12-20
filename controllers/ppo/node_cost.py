"""PPO specialist that minimizes the node energy cost (objective of NodeCostSAC)."""
from .train import PPOTrainer
from ..sac.node_cost import NodeCostSAC


class NodeCostPPO(NodeCostSAC, PPOTrainer):
    """Meter cost shaped by the value of stored energy, random initial SoC, terminal settlement."""
