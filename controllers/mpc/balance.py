"""Economic MPC plus phase balancing: the MPC sets the net power, the rule splits it between the phases.

API: policy(case, bess) -> act(measurements) -> (lanes, 3, 2) kW/kvar per phase.
"""
from .economic import EconomicMPC
from ..residual_sac.residual import loss_margin
from ..rules import phase_balance


def policy(case, bess):
    """Zero-sum power and Q of rules.phase_balance on top of the balanced power of the economic MPC."""
    controller = EconomicMPC(case, bess, {})
    controller.margin = loss_margin(bess, case.dt_h)  # energy kept for the losses of the balancing

    def act(m):
        command = controller.act(m["index"], m["soc"], m["forecast"])
        rule = phase_balance(m["load"], m["soc"], bess)
        rule[..., 0] -= rule[..., 0].mean(axis=1, keepdims=True)  # the net power is the MPC's
        return command + rule
    act.set_limits = controller.set_limits
    return act
