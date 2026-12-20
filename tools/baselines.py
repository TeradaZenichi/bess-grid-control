"""Comparison controllers of tools.compare_grid (nothing to train): one builder per name in BASELINES.

A builder (case, bess, scaling) returns a callable (measurements) -> (lanes, 3, 2) per-phase BESS power
(kW, kvar); compare_grid.evaluate supplies the measurements and does all the accounting, the same for
every controller. A new comparison model is one entry here.
"""
import numpy as np

from controllers import mpc, rules


# Grid terms of each edge MPC (weights of controllers.objectives); the node cost always stays in.
EDGE = {"voltage": ("voltage",), "unbalance": ("unbalance",), "overload": ("overload",),
        "uv": ("voltage", "unbalance"), "all": ("voltage", "unbalance", "overload")}


BASELINES = {
    "idle": lambda case, bess, scaling: lambda m: np.zeros((len(m["index"]), 3, 2)),
    "mpc": lambda case, bess, scaling: mpc.policy(case, bess),
    "mpc_perfect": lambda case, bess, scaling: mpc.policy(case, bess, perfect=True),
    "volt_var_watt": lambda case, bess, scaling: lambda m: rules.volt_var_watt(m["voltage"], bess),
    "phase_balance": lambda case, bess, scaling: lambda m: rules.phase_balance(m["load"], m["soc"], bess),
    "peak_shaving": lambda case, bess, scaling: lambda m: rules.peak_shaving(
        m["load"][..., 0].sum(axis=1), scaling.meter_s_kva, bess),
    **{f"edge_{name}": lambda case, bess, scaling, terms=terms: mpc.policy(case, bess, terms) for name, terms in EDGE.items()},
}
