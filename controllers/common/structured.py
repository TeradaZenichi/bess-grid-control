"""Direct dispatch with one net power and five radial coordinates."""
import torch

from .radial import loss_margin, radial, single
from .torch_collection import TorchCollector


def structured(actions, soc, b, dt, margin):
    """Phase kW and kvar of six actions: net power inside the SoC limits, then the radial correction around it."""
    high = ((b.max_soc - soc) * b.capacity / dt / b.eta_charge).clamp_min(0).minimum(b.charge_limit)
    low = ((soc - b.min_soc) * b.capacity / dt * b.eta_discharge).clamp_min(0).minimum(b.discharge_limit)
    net = actions[:, :1].to(soc.dtype)
    power = net * torch.where(net > 0, high, low)
    # Reserve one step of inverter losses before the radial correction.
    missing = (margin - (soc - b.min_soc) * b.capacity) / dt
    floor = torch.where(missing > 0, missing / b.eta_charge, missing * b.eta_discharge)
    return radial(actions[:, 1:], power.maximum(floor).minimum(high)[:, 0], soc, b, dt)


class StructuredCollector(TorchCollector):
    """Action 0 sets the net power inside the SoC limits; actions 1 to 5 are the radial correction around it."""

    def __init__(self, trainer, count, scopes, training=False):
        super().__init__(trainer, count, scopes, training)
        self.battery = single(self.env.bess, self.target)
        self.margin = loss_margin(trainer.bess, self.env.dt) if self.config.loss_reserve else 0.

    def dispatch(self, lanes, actions, before):
        env = self.env
        command = structured(actions, before.bess_soc[lanes, self.target, None], self.battery, env.dt, self.margin)
        dispatch = env.zero_bess.clone()
        dispatch[lanes[:, None], self.target, self.phases] = command / env.base_kva
        return dispatch
