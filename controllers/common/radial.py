from copy import copy

import torch


def loss_margin(bess, dt):
    """Largest inverter loss of one step (kWh): moving m kW between three phases limited to r kVA loses
    k m + q (3 - sum(p^2) / r^2) / 3 with all the remaining kVA as Q; one side of the move is a single phase, so
    m <= r and sum(p^2) >= 1.5 m^2 for any net power. The maximum over a = m / r is at min(1, k r / q)."""
    k, q, r = 2 * (1 - bess["inverter_efficiency"]), bess["q_loss_rated_kw"], bess["s_max_kva"] / 3
    a = min(1., k * r / q) if q else 1.
    return (k * r * a + q * (1 - a**2 / 2)) * dt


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


def _sqrt(x):
    """Zero derivative at exhausted inverter capacity."""
    return x.clamp_min(1e-30).sqrt().masked_fill(x <= 0, 0.)


def radial_dispatch(direction, v, base, soc, bess, dt, fraction=None):
    """Without an actor fraction, limit the rule's zero-sum kW and kvar without amplifying them."""
    balanced = base[:, None] / 3
    charge, discharge = base[:, None].relu(), (-base[:, None]).relu()
    budget = (soc - bess.min_soc) * bess.capacity / dt + charge * bess.eta_charge - discharge / bess.eta_discharge
    budget = budget.masked_fill(budget < 1e-10, 0.)  # rounding at the minimum SoC
    transfer = torch.minimum(bess.charge_limit - charge, bess.discharge_limit - discharge)
    loss_limit = torch.where(bess.transfer_loss > 0, budget / bess.transfer_loss.clamp_min(1e-30), torch.inf)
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
    room = _sqrt(bess.rating.square() - p.square())
    if fraction is None:
        room = torch.where(v != 0, room / v.abs(), torch.inf).amin(1, keepdim=True).clamp_max(1.)
    q = v * room * bess.reactive
    loss = bess.q_loss * (q / bess.rating).square().sum(1, keepdim=True)
    available = remaining if fraction is None else remaining * v.abs().amax(1, keepdim=True).square()
    scale = _sqrt(torch.where(loss > available, available / loss.clamp_min(1e-30), 1.))
    return torch.stack((p, q * scale), dim=-1)
