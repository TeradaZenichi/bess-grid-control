"""Torch lanes of the residual SAC: the MPC power of each step is observed and corrected per phase."""
from copy import copy

import torch

from ..sac.observation import FEATURE_NAMES as SAC_FEATURES
from ..sac.torch_collection import TorchCollector


FEATURE_NAMES = (*SAC_FEATURES, "base_p_scaled")  # MPC power of the step / BESS kVA


def single(bess, index):
    """One device of a BESS element: the radial map handles one battery."""
    one = copy(bess)
    vars(one).update((name, value[[index]]) for name, value in vars(bess).items())
    return one


def radial(actions, base, soc, bess, dt):
    """Map two active and three reactive coordinates to feasible phase kW and kvar."""
    u, v = actions.to(base.dtype).split((2, 3), dim=1)
    x, y = u[:, 0] / 2**0.5, u[:, 1] / 6**0.5
    direction = torch.stack((x + y, y - x, -2 * y), dim=1)
    return radial_dispatch(direction, v, base, soc, bess, dt, u.abs().amax(1, keepdim=True))


def radial_dispatch(direction, v, base, soc, bess, dt, fraction=None):
    """Without an actor fraction, limit the rule's zero-sum kW and kvar without amplifying them."""
    balanced = base[:, None] / 3
    charge, discharge = base[:, None].relu(), (-base[:, None]).relu()
    budget = (soc - bess.min_soc) * bess.capacity / dt + charge * bess.eta_charge - discharge / bess.eta_discharge
    budget = budget.masked_fill(budget < 1e-10, 0.)  # rounding at the minimum SoC
    transfer = torch.minimum(bess.charge_limit - charge, bess.discharge_limit - discharge)
    loss_limit = torch.where(bess.transfer_loss > 0, budget / bess.transfer_loss, torch.inf)
    transfer = transfer.minimum(loss_limit).relu()

    # A zero-sum direction from the balanced MPC point to the first phase limit.
    lo = -(discharge + transfer).clamp_max(bess.rating)
    hi = (charge + transfer).clamp_max(bess.rating)
    distance = torch.where(direction > 0, hi - balanced, balanced - lo)
    radius = (distance / direction.abs().clamp_min(1e-30)).amin(1, keepdim=True)
    p = balanced + direction * (radius.clamp_max(1.) if fraction is None else radius * fraction)

    # Remaining inverter capacity and loss budget after active transfers.
    moved = torch.minimum(p.relu().sum(1, keepdim=True), (-p).relu().sum(1, keepdim=True))
    remaining = (budget - bess.transfer_loss * moved).relu()
    room = (bess.rating.square() - p.square()).relu().sqrt()
    if fraction is None:
        room = torch.where(v != 0, room / v.abs(), torch.inf).amin(1, keepdim=True).clamp_max(1.)
    q = v * room * bess.reactive
    loss = bess.q_loss * (q / bess.rating).square().sum(1, keepdim=True)
    available = remaining if fraction is None else remaining * v.abs().amax(1, keepdim=True).square()
    scale = torch.where(loss > available, (available / loss).sqrt(), 1.)
    return torch.stack((p, q * scale), dim=-1)


class ResidualCollector(TorchCollector):
    """Replan the MPC from each active lane's SoC."""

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
