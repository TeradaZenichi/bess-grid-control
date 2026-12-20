"""TD3 specialist that minimizes the node energy cost (objective of NodeCostSAC)."""
from .train import TD3Trainer
from ..sac.node_cost import NodeCostSAC


class NodeCostTD3(NodeCostSAC, TD3Trainer):
    """Meter cost shaped by the value of stored energy, random initial SoC, terminal settlement."""
