from .train import SACTrainer
from ..common.direct import Unbalance


class UnbalanceSAC(Unbalance, SACTrainer):
    """SAC with the shared unbalance objective hooks."""
