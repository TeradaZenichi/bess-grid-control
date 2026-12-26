from ..common.analytic import Analytic, AnalyticTrainer
from ..common.residual import Residual


class ResidualAnalytic(Analytic, Residual, AnalyticTrainer):
    """One-step analytic correction of the economic MPC."""
