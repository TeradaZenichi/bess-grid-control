"""The economic MPC: node_cost.solve over the forecast horizon, balanced over the phases, with C windows and D offers."""
import numpy as np

from .flexibility import Flexibility
from .grid import _MPC
from .node_cost import PowerLimits, solve


class EconomicMPC(Flexibility, PowerLimits, _MPC):
    """Batched node-cost MPC; a state is (t, soc, load): step index, SoC fraction and node load forecast (kW)."""

    def problem(self, t, soc, load):
        """Arguments of node_cost.solve at step t, without limits, and the horizon timestamps."""
        idle = self.forecasts(int(t), load)
        window = slice(int(t), int(t) + len(idle["load"]))
        return dict(load=idle["load"], buy=self.prices[window, 0], sell=self.prices[window, 1],
                    energy=soc * self.bess["e_cap_kwh"], bess=self.bess, dt=self.case.dt_h,
                    terminal_price=self.settings["terminal_price"], wear=self.settings["degradation"]), \
            self.case.timestamps[window]

    def act(self, index, soc, loads):
        """First step of the plan; if the commitments cannot be met, the plan with the other windows only."""
        result = []
        for t, value, load in zip(index, soc, loads):
            problem, times = self.problem(t, value, load)
            solution = solve(**problem, limits=self.horizon_limits(times)) or \
                solve(**problem, limits=self.horizon_limits(times, firm=False))
            result.append([[solution["power"][0] / 3, 0.0]] * 3)
        return np.array(result)
