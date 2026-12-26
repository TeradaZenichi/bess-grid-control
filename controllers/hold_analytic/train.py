from ..common.analytic import Analytic, AnalyticTrainer
from ..common.hold import HoldObjective


class HoldAnalytic(Analytic, HoldObjective, AnalyticTrainer):
    """One-step analytic correction of the SoC rule."""
