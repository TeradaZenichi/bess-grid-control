"""Archived MPCs with interior telemetry. Shared LP and forecasts live in controllers.mpc.grid."""
from controllers.base import Config
from controllers.mpc.grid import _MPC


CONTROLLERS = tuple(f"grid_{name}{suffix}" for name in ("voltage", "unbalance", "overload", "all")
                    for suffix in ("", "_perfect"))


class GridMPC(_MPC):
    """Use actual interior history, or all future signals for the perfect reference."""

    def __init__(self, case, bess, weights, *, perfect=False, settings=None):
        super().__init__(case, bess, weights, perfect=perfect, settings=settings)
        self.first.update({name: value[0] for name, value in self.measured.items()})


def policy(name, case, bess):
    objective = name.removeprefix("grid_").removesuffix("_perfect")
    weights = Config.controller("mpc").grid["weights"]
    controller = GridMPC(case, bess, weights if objective == "all" else {objective: weights[objective]},
                         perfect=name.endswith("_perfect"))
    return lambda m: controller.act(m["index"], m["soc"], m["forecast"])
