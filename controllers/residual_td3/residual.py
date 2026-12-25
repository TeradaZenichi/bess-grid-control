from ..common.residual import Residual
from ..td3.train import TD3Trainer


class ResidualTD3(Residual, TD3Trainer):
    """TD3 correction of the economic MPC."""
