from ..common.cmdp import VoltageConstraint
from .residual import ResidualPPO


class ConstrainedResidualPPO(VoltageConstraint, ResidualPPO):
    """Residual PPO with a voltage budget."""
