"""Public BESS controller, inheriting only the configured implementation."""
from .base import Config

CONTROLLER_TYPE = Config.controller().controller_type

if CONTROLLER_TYPE == "rule_based":
    from .rule_based.controller import RuleBasedController as _SelectedController
elif CONTROLLER_TYPE == "sac":
    from .sac.controller import SACController as _SelectedController
elif CONTROLLER_TYPE == "mpc":
    from .mpc.node_cost import NodeCostMPC as _SelectedController
else:
    raise ValueError(
        f"Unknown CONTROLLER_TYPE {CONTROLLER_TYPE!r}; expected 'rule_based', 'sac' or 'mpc'"
    )


class Controller(_SelectedController):
    """Expose the selected controller through a stable public import."""


__all__ = ["Controller"]
