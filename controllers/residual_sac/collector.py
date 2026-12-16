"""Torch lanes of the residual SAC: the MPC power of each step is observed and corrected per phase."""
import torch

from ..sac.observation import FEATURE_NAMES as SAC_FEATURES
from ..sac.torch_collection import TorchCollector


FEATURE_NAMES = (*SAC_FEATURES, "base_p_scaled")  # MPC power of the step / BESS kVA


class ResidualCollector(TorchCollector):
    """Before each observation, the economic MPC re-plans from the SoC of every selected lane (trainer.mpc)."""

    def __init__(self, trainer, count, scopes, training=False):
        super().__init__(trainer, count, scopes, training)
        self.mpc, self.residual = trainer.mpc, trainer.config.residual
        self.rating = self.env.case.bess[self.target].config["s_max_kva"]
        self.base = torch.zeros(len(self.env.case.timestamps), device=self.env.device, dtype=self.env.dtype)  # kW

    def encode(self, obs, selected, *, clear=False):
        lanes = selected.nonzero().flatten()
        if len(lanes):  # no lane left at the end of the validation windows
            index, soc = obs.index[lanes], obs.bess_soc[lanes, self.target]
            power = self.mpc.act(index.tolist(), soc.tolist())[..., 0].sum(axis=1)
            self.base[index] = torch.as_tensor(power, device=self.env.device, dtype=self.env.dtype)
        super().encode(obs, selected, clear=clear)

    def features(self, obs):
        return torch.cat((super().features(obs), (self.base[obs.index, None] / self.rating).float()), dim=-1)

    def correct(self, actions, index):
        """(lanes, 3, 2) in pu of the network base: the MPC power split over the phases plus the actor's P moved
        between phases (zero sum) and its Q, each at most `residual` (config) of the phase range."""
        p, q = (self.residual * actions.to(self.env.dtype) * (self.high - self.low) / 2).reshape(len(actions), 2, 3).unbind(1)
        p = p - p.mean(dim=1, keepdim=True) + self.base[index][:, None] / 3 / self.env.base_kva
        return torch.stack((p, q), dim=-1)

    def command(self, actions, index, soc):
        """Fall back to balanced MPC if physical clipping would violate the AC window."""
        command = self.correct(actions, index)
        if self.mpc.windows:
            limits = [self.mpc.limits_at(self.env.case.timestamps[t])[:2] for t in index.tolist()]
            lo, hi = command.new_tensor(limits).unbind(1)
            p, q = (command * self.env.base_kva).unbind(-1)
            point = self.env.bess.operate(soc, p[:, None], q[:, None], self.env.dt)
            net = point.active_kw[:, self.target].sum(-1)
            fallback = (net < lo - 1e-6) | (net > hi + 1e-6)
            base = self.base[index].clamp(lo, hi) / (3 * self.env.base_kva)
            command[fallback, :, 0] = base[fallback, None]
            command[fallback, :, 1] = 0
        return command

    def dispatch(self, lanes, actions, before):
        dispatch = self.env.zero_bess.clone()
        dispatch[lanes[:, None], self.target, self.phases, :] = self.command(actions, before.index[lanes], before.bess_soc[lanes])
        return dispatch
