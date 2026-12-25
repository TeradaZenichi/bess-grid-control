"""Edge MPC estimates feeder conditions from busbar and transformer measurements."""
from pathlib import Path

from ..base import Config as ControllerConfig


FOLDER = Path(__file__).parent


class Config(ControllerConfig):
    def __init__(self, settings=None):
        super().__init__(FOLDER / "config.json", vars(ControllerConfig.controller("edge_mpc", settings)))


def policy(case, bess, objectives=("economic",), perfect=False):
    """Use the economic MPC for the bill alone and the edge MPC for grid objectives."""
    from ..objectives import Objectives
    from ..mpc import policy as economic_policy
    from .grid import EdgeMPC
    terms = [term for term in objectives if term != "economic"]
    if not terms:
        return economic_policy(case, bess, objectives, perfect)
    weights = Objectives(Config(), case, bess).weights
    controller = EdgeMPC(case, bess, {"economic": "economic" in objectives} | {term: weights[term] for term in terms})

    def act(m):
        signals = controller.view.signals(m["obs"].voltage_pu, m["obs"].branches, local=True)
        return controller.act(m["index"], m["soc"], m["forecast"], signals, m["previous"])
    return act
