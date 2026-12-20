"""SAC specialist for all objectives at once: node cost plus the voltage, unbalance and overload penalties."""
from .unbalance import UnbalanceSAC


class AllSAC(UnbalanceSAC):
    """E + V + U + O of controllers.objectives (the combined score of tools.compare_grid); per-phase P and Q.
    Same reward scale as UnbalanceSAC (not tuned for the added terms)."""

    def objective(self):
        return self.objectives.grid()
