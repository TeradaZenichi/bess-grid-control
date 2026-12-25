from .train import SACTrainer
from ..common.direct import NodeCost


class NodeCostSAC(NodeCost, SACTrainer):
    """SAC with the shared node cost objective hooks."""
