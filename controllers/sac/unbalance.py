"""Per-phase objectives, including the original economic plus unbalance run."""
from .node_cost import NodeCostSAC


class UnbalanceSAC(NodeCostSAC):
    """Per-phase P and Q for any objective with a grid penalty."""

    ACTION_MODE = "per_phase"
    # The training reward is divided by the penalty of 1 %.step of VUF excess, so returns stay near unity
    # (SAC is sensitive to the reward scale); a common factor keeps the optimum. Validation uses the real cost.
    REWARD_SCALE = 1 / 25

    def objective(self):
        return self.objectives.select(self.config.objectives)

    def reward(self, collector, rewards, before, after, ended):
        return super().reward(collector, rewards, before, after, ended) * self.REWARD_SCALE
