"""SAC specialist that keeps the node unbalance below its limit at the lowest node cost."""
from .node_cost import NodeCostSAC


class UnbalanceSAC(NodeCostSAC):
    """Node cost (as NodeCostSAC) plus a penalty on the VUF above vuf_max_pct at the node buses, with the
    weight of controllers.objectives (CHF per %.h); per-phase P and Q."""

    ACTION_MODE = "per_phase"
    # The training reward is divided by the penalty of 1 %.step of VUF excess, so returns stay near unity
    # (SAC is sensitive to the reward scale); a common factor keeps the optimum. Validation uses the real cost.
    REWARD_SCALE = 1 / 25

    def objective(self):
        return self.objectives.unbalance()

    def reward(self, collector, rewards, before, after, ended):
        return super().reward(collector, rewards, before, after, ended) * self.REWARD_SCALE
