"""Residual SAC on the economic MPC run live on the SoC of each lane, so the MPC follows the corrections.

ResidualSAC replays a cached MPC schedule from the initial SoC; here the MPC re-plans every step from the
actual SoC, as in the evaluation (tools.compare_grid).
"""
import torch

from .residual import ResidualSAC
from .torch_collection import TorchCollector


class LiveCollector(TorchCollector):
    """Writes the MPC power of each selected lane's step, from its SoC, before the observation is encoded."""

    def __init__(self, trainer, count, scopes, training=False):
        super().__init__(trainer, count, scopes, training)
        self.mpc = trainer.mpc

    def encode(self, obs, selected, *, clear=False):
        lanes = selected.nonzero().flatten()
        if len(lanes):  # no lane left at the end of the validation windows
            index, soc = obs.index[lanes], obs.bess_soc[lanes, self.target]
            power = self.mpc.act(index.tolist(), soc.tolist())[..., 0].sum(axis=1)
            self.base[index] = torch.as_tensor(power, device=self.env.device, dtype=self.env.dtype)
        super().encode(obs, selected, clear=clear)


class LiveResidualSAC(ResidualSAC):
    """Same reward as ResidualSAC; every lane starts at the case SoC and the MPC power comes from LiveCollector."""

    COLLECTOR = LiveCollector

    def prepare(self):
        from tools.compare_grid import EconomicMPC  # late import: tools.compare_grid imports controllers.sac
        sizes = super().prepare()
        self.mpc, self.power = EconomicMPC(self.case, self.bess, {}), self.power * 0  # power filled live
        return sizes

    def initial_soc(self, lanes):
        return {}
