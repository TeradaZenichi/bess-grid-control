"""Dykstra reference for validating three-phase BESS commands in kW and kvar."""
import torch


TOL = 1e-6


def _loss(p, q, direction, transfer, weight, budget):
    """Project onto the loss budget by Newton steps on its scalar multiplier."""
    reverse = -direction * p
    reactive = weight * q.square().sum(1, keepdim=True)
    mu = ((reactive / budget).sqrt() - 1).clamp_min(0) / (2 * weight).clamp_min(1e-30)
    for _ in range(40):
        moved = (reverse - mu * transfer).clamp_min(0)
        scale = 1 + 2 * mu * weight
        excess = transfer * moved.sum(1, keepdim=True) + reactive / scale.square() - budget
        if excess.max() < 1e-12:
            break
        slope = transfer.square() * (moved > 0).sum(1, keepdim=True) + 4 * weight * reactive / scale.pow(3)
        mu = mu + excess.clamp_min(0) / slope.clamp_min(1e-30)
    return p + direction * (reverse.clamp_min(0) - moved), q / scale


def project(command, base, soc, bess, dt):
    """Batched Dykstra projection at fixed MPC power for one three-phase BESS."""
    total = base[:, None]
    radius = bess.rating
    budget = ((soc - bess.min_soc) * bess.capacity / dt + total.clamp_min(0) * bess.eta_charge
              + total.clamp_max(0) / bess.eta_discharge)
    weight = bess.q_loss / radius.square()
    transfer = bess.transfer_loss
    # At fixed total every two-phase sum is the complement of the third phase.
    margin = torch.minimum(bess.charge_limit - total.clamp_min(0), bess.discharge_limit + total.clamp_max(0))
    empty = budget <= 1e-10
    margin = margin.masked_fill(empty & (transfer > 0), 0)
    lo, hi = total.clamp_max(0) - margin, total.clamp_min(0) + margin
    direction = torch.where(total < 0, -1., 1.)
    limited = (~empty) & (budget < transfer * margin + 3 * bess.q_loss)
    p, q = command.unbind(-1)
    q = q.masked_fill((empty & (weight > 0)) | ~bess.reactive, 0)
    budget = budget.masked_fill(~limited, torch.inf)
    check_loss = bool(limited.any())
    dp = dq = lp = lq = 0.
    for _ in range(200):
        # Phase disks intersected with the aggregate bounds.
        x, y = p + dp, q + dq
        scale = (radius / torch.hypot(x, y).clamp_min(1e-30)).clamp_max(1)
        a = (x * scale).clamp(lo, hi)
        cap = (radius.square() - a.square()).clamp_min(0).sqrt()
        b = y.clamp(-cap, cap)
        dp, dq = x - a, y - b
        if check_loss:
            x, y = a + lp, b + lq
            a, b = _loss(x, y, direction, transfer, weight, budget)
            lp, lq = x - a, y - b
        # The affine projection cancels its own Dykstra correction.
        correction = (a.sum(1, keepdim=True) - total) / 3
        done = correction.abs().max() < 1e-10
        if check_loss:
            done &= ((a - p).abs() + (b - q).abs()).max() < 1e-10
        p, q = a - correction, b
        if done:
            break
    point = bess.operate(soc, p[:, None], q[:, None], dt)
    active, reactive = point.active_kw[:, 0], point.reactive_kvar[:, 0]
    fallback = (active.sum(1) - base).abs() > TOL
    fallback |= ((active - p).abs() > TOL).any(1) | ((reactive - q).abs() > TOL).any(1)
    if fallback.any():
        p[fallback], q[fallback] = total[fallback] / 3, 0.
        point = bess.operate(soc[fallback], p[fallback, None], q[fallback, None], dt)
        if (point.active_kw[:, 0].sum(1) - base[fallback]).abs().max() > TOL:
            raise ValueError("Infeasible economic MPC dispatch")
    return torch.stack((p, q), -1)
