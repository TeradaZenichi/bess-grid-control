from .train import TD3Trainer
from ..common.direct import NodeCost


class NodeCostTD3(NodeCost, TD3Trainer):
    """TD3 with the shared node cost objective hooks."""
