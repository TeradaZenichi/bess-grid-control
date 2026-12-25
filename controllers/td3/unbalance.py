from .train import TD3Trainer
from ..common.direct import Unbalance


class UnbalanceTD3(Unbalance, TD3Trainer):
    """TD3 with the shared unbalance objective hooks."""
