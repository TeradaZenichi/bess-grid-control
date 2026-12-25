"""Collect phase corrections around a given total power."""
import torch

from .observation import FEATURE_NAMES as BASE_FEATURES
from .radial import radial, single
from .torch_collection import TorchCollector


FEATURE_NAMES = (*BASE_FEATURES, "base_p_scaled")  # MPC power of the step / BESS kVA


class ResidualCollector(TorchCollector):
    """Compute the base dispatch for each active lane."""

    def __init__(self, trainer, count, scopes, training=False):
        super().__init__(trainer, count, scopes, training)
        self.mpc = trainer.mpc
        self.rating = trainer.bess["s_max_kva"]
        self.base = self.env.zero_bess.new_zeros(count)  # kW
        self.battery = single(self.env.bess, self.target)

    def update_forecast(self, obs, selected, loads):
        super().update_forecast(obs, selected, loads)
        index, soc = obs.index[selected], obs.bess_soc[selected, self.target]
        power = self.mpc.act(index.tolist(), soc.tolist(), loads)[..., 0].sum(axis=1)
        self.base[selected] = self.base.new_tensor(power)

    def features(self, obs):
        return torch.cat((super().features(obs), (self.base[:, None] / self.rating).float()), dim=-1)

    def dispatch(self, lanes, actions, before):
        env = self.env
        command = radial(actions, self.base[lanes], before.bess_soc[lanes, self.target, None], self.battery, env.dt)
        dispatch = env.zero_bess.clone()
        dispatch[lanes[:, None], self.target, self.phases] = command / env.base_kva
        return dispatch
