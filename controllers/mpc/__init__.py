"""MPC controllers (nothing to train): the economic MPC (24 h LP of the node bill, C windows and D offers) and the edge
MPC (per-phase LP with linearized grid terms, measuring only the node edge).

API: Config(settings) and policy(case, bess, objectives, perfect) -> act(measurements) -> (lanes, 3, 2) kW/kvar per phase.
Results: results/<case>/<objective>/comparisons/ (tools.compare_grid). Files: economic.py, grid.py, balance.py, node_cost.py,
flexibility.py, forecast.py, replay.py; tools/ holds the named-observation adapter and the forecast selection.
"""
from pathlib import Path

from ..base import Config as ControllerConfig


FOLDER = Path(__file__).parent


class Config(ControllerConfig):
    def __init__(self, settings=None):
        super().__init__(FOLDER / "config.json", vars(ControllerConfig.controller("mpc", settings)))


def policy(case, bess, objectives=("economic",), perfect=False):
    """Use the economic MPC for the bill alone and the edge MPC for grid objectives."""
    from ..objectives import Objectives
    from .economic import EconomicMPC
    from .grid import EdgeMPC
    terms = [term for term in objectives if term != "economic"]
    if not terms:
        controller = EconomicMPC(case, bess, {}, perfect=perfect)

        def act(m):
            return controller.act(m["index"], m["soc"], m["forecast"])

        act.set_limits = controller.set_limits
        return act
    weights = Objectives(Config(), case, bess).weights
    controller = EdgeMPC(case, bess, {"economic": "economic" in objectives} | {term: weights[term] for term in terms})

    def act(m):
        signals = controller.view.signals(m["obs"].voltage_pu, m["obs"].branches, local=True)
        return controller.act(m["index"], m["soc"], m["forecast"], signals, m["previous"])
    return act
