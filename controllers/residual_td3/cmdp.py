from ..common.cmdp import VoltageConstraint
from .residual import ResidualTD3


class ConstrainedResidualTD3(VoltageConstraint, ResidualTD3):
    """Residual TD3 with a voltage budget."""
