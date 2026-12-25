from ..common.residual import Residual
from ..sac.train import SACTrainer


class ResidualSAC(Residual, SACTrainer):
    """SAC correction of the economic MPC."""
