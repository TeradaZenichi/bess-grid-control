from ..common.cmdp import VoltageConstraint
from .residual import ResidualSAC


class ConstrainedResidualSAC(VoltageConstraint, ResidualSAC):
    """Residual SAC with a voltage budget."""
