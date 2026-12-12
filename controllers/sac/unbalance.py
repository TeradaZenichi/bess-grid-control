"""SAC specialist that keeps the node unbalance below its limit at the lowest node cost."""
from ..base import Config as ControllerConfig
from .node_cost import NodeCostSAC


class UnbalanceSAC(NodeCostSAC):
    """Node cost (as NodeCostSAC) plus a penalty on the VUF above vuf_max_pct at the node buses, with the
    weight of the grid MPC (`grid` in controllers/mpc/config.json, CHF per %.h); per-phase P and Q."""

    ACTION_MODE = "per_phase"
    # The training reward is divided by the penalty of 1 %.step of VUF excess, so returns stay near unity
    # (SAC is sensitive to the reward scale); a common factor keeps the optimum. Validation uses the real cost.
    REWARD_SCALE = 1 / 25

    def scopes(self):
        grid = ControllerConfig.controller("mpc").grid
        scopes = super().scopes()
        scope = scopes[self.config.bess_id]
        scope["weights"] |= {"node_cost": 1.0, "unbalance": grid["weights"]["unbalance"] * self.case.dt_h}
        scope["parameters"] |= {"unbalance": {"maximum_pct": grid["vuf_max_pct"]}}
        return scopes

    def reward(self, collector, rewards, before, after, ended):
        return super().reward(collector, rewards, before, after, ended) * self.REWARD_SCALE
