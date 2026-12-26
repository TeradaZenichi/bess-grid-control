"""Independent SLSQP reference for the residual BESS projection."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from powerflow_torch_environment.elements import BESS
from scipy.optimize import minimize
import torch

from controllers.base import shared_case
from controllers.common.radial import radial
from controllers.common.radial import loss_margin
from controllers.common.structured import structured
from tests.dykstra import project
from tests.test_controller_messages import BESS as CONFIG, CASE
from tools.compare_grid import policy


def battery(**changes):
    return BESS([CONFIG | changes], [[True] * 3], device="cpu", dtype=torch.float64)


def check_dispatch(bess, soc, base, command):
    point = bess.operate(soc, *command[:, None].unbind(-1), .25)
    executed = torch.stack((point.active_kw, point.reactive_kvar), -1)[:, 0]
    torch.testing.assert_close(executed, command, rtol=0, atol=1e-6)
    torch.testing.assert_close(executed[..., 0].sum(1), base, rtol=0, atol=1e-6)


def reference(command, base, soc):
    # All subset sums bound the sum of positive (or negative) phase powers.
    subsets = np.array(list(product([0., 1.], repeat=3)))
    radius = 50 / 3
    available = (soc - .1) * 400 + .95 * max(base, 0) + min(base, 0) / .95
    initial = np.r_[np.full(3, base / 3), np.zeros(3)]
    if available < 1e-10:
        bounds = [(min(0, base), max(0, base))] * 3 + [(0, 0)] * 3
    else:
        bounds = None

    def feasible(x):
        p, q = x[:3], x[3:]
        powers = subsets @ p
        limits = np.r_[radius - np.hypot(p, q), 40 - powers, 40 + powers]
        if bounds is None:
            loss = .05 * (powers - max(base, 0)) + .5 / 3 * (q @ q) / radius**2
            limits = np.r_[limits, available - loss]
        return limits

    target = command.T.ravel()
    result = minimize(lambda x: .5 * np.sum((x - target)**2), initial, jac=lambda x: x - target,
                      method="SLSQP", bounds=bounds, options={"ftol": 1e-9},
                      constraints=[dict(type="eq", fun=lambda x: x[:3].sum() - base),
                                   dict(type="ineq", fun=feasible)])
    if not result.success:
        raise AssertionError(result.message)
    return result.x.reshape(2, 3).T


class ProjectionTest(unittest.TestCase):
    def test_structured_reserve(self):
        b, margin = battery(), loss_margin(CONFIG, .25)
        soc = torch.tensor([[.1], [.101], [.11], [.5], [1.]], dtype=torch.float64)
        actions = torch.ones((5, 6), dtype=soc.dtype)
        actions[:, 0] = -1
        command = structured(actions, soc, b, .25, margin)
        base = [margin / .95, (margin - .1) / .95, -(1 - margin) * .95, -10., -10.]
        check_dispatch(b, soc, torch.tensor(base, dtype=soc.dtype) / .25, command)
        self.assertGreater(command[0, :, 1].abs().sum(), 0.)
        check_dispatch(b, soc, torch.tensor([0., -.38, -3.8, -40., -40.], dtype=soc.dtype),
                       structured(actions, soc, b, .25, 0.))

    def test_structured_gradients_at_idle_and_phase_limits(self):
        actions = torch.tensor([[0.] * 6, [1.] * 6, [-1.] * 6], dtype=torch.float64, requires_grad=True)
        soc = torch.tensor([[.5], [.1], [.11]], dtype=actions.dtype)
        power = structured(actions, soc, battery(), .25, loss_margin(CONFIG, .25))
        power.sum().backward()
        self.assertTrue(torch.isfinite(actions.grad).all())

    def test_mpc_phase_balance_preserves_dispatch(self):
        base = torch.tensor([-20., 20., 0., 0.], dtype=torch.float64)
        soc = torch.tensor([[.5], [.5], [.1], [1.]], dtype=torch.float64)
        load = np.array([[[30., 0], [0, 0], [0, 0]], [[0, 20], [30, 0], [30, 0]],
                         [[30, 20], [0, 0], [0, 0]], [[10, 2], [4, 1], [1, 0]]])
        with patch("controllers.mpc.economic.EconomicMPC.act") as act:
            act.return_value = base.numpy()[:, None, None] * np.array([[1/3, 0]] * 3)
            balance = policy("mpc+phase_balance", shared_case(CASE), CONFIG, None)
            command = torch.from_numpy(balance(dict(index=None, forecast=None, soc=soc[:, 0].numpy(), load=load)))
        check_dispatch(battery(), soc, base, command)
        np.testing.assert_allclose(command[0, :, 0], [-50/3, -5/3, -5/3])
        np.testing.assert_allclose(command[3], [[-5, 1], [1, 0], [4, -1]], atol=1e-9)

    def test_radial_dispatch_is_already_feasible(self):
        rng = np.random.default_rng(0)
        soc = torch.tensor(rng.uniform(.1, 1., (10000, 1)))
        soc[:1000], soc[1000:2000], soc[2000:3000] = .1, 1., .11
        base = torch.tensor(rng.uniform(-40, 40, len(soc))).clamp(-380 * (soc[:, 0] - .1), 400 * (1 - soc[:, 0]) / .95)
        actions = torch.tensor(rng.uniform(-1, 1, (len(soc), 5)))
        actions[:3000] = actions[:3000].sign()
        bess = battery()
        command = radial(actions, base, soc, bess, .25)
        check_dispatch(bess, soc, base, command)
        torch.testing.assert_close(project(command, base, soc, bess, .25), command, rtol=0, atol=1e-6)

    def test_margin_covers_any_correction(self):
        """With the margin above the minimum SoC no action is limited by energy, and one action needs all of it."""
        rng, count = np.random.default_rng(0), 100000
        actions = torch.tensor(rng.uniform(-1, 1, (count, 5)))
        actions[::2] = actions[::2].sign()
        actions[0] = torch.tensor([0., -1, 1, 1, 1])
        for changes in ({}, {"inverter_efficiency": .995}):  # the largest loss at a = 1 and below it
            bess, margin = battery(**changes), loss_margin(CONFIG | changes, .25)
            base = torch.tensor(rng.uniform(-40, 40, count))
            base[:count // 2] = 0
            energy = margin - .25 * (base.relu() * .95 - (-base).relu() / .95)  # stored energy so the plan ends at the margin
            command = radial(actions, base, (.1 + energy / CONFIG["e_cap_kwh"])[:, None], bess, .25)
            free = radial(actions, base, torch.ones(count, 1, dtype=torch.float64), bess, .25)
            torch.testing.assert_close(command, free, rtol=0, atol=1e-9)
            p, q = free.unbind(-1)
            loss = bess.transfer_loss * torch.minimum(p.relu().sum(1), (-p).relu().sum(1)) + bess._q_loss(q, bess.rating[:, None])
            self.assertLessEqual(loss.max().item() * .25, margin + 1e-9)
            self.assertGreater(loss.max().item() * .25, .97 * margin)

    def test_redistribute_and_preserve_feasible_command(self):
        command = torch.tensor([[[-14., 0], [-4, 0], [-2, 0]], [[3., 2], [-3, 1], [0, -4]]], dtype=torch.float64)
        safe = project(command, command[:, :, 0].sum(1), torch.full((2, 1), .5), battery(s_max_kva=36.), .25)
        np.testing.assert_allclose(safe[0, :, 0], [-12, -5, -3], atol=1e-6)
        torch.testing.assert_close(safe[1], command[1])

    def test_aggregate_limit_and_infeasible_base(self):
        bess = battery(p_charge_max_kw=10.)
        soc = torch.tensor([[.5]], dtype=torch.float64)
        command = torch.tensor([[[8., 0], [8, 0], [-16, 0]]], dtype=torch.float64)
        safe = project(command, torch.zeros(1), soc, bess, .25)
        np.testing.assert_allclose(safe[0, :, 0], [5, 5, -10], atol=1e-6)
        with self.assertRaises(ValueError):
            project(command, torch.tensor([12.]), soc, bess, .25)

    def test_random_against_slsqp(self):
        rng = np.random.default_rng(0)
        soc = rng.uniform(.1, 1., 200)
        soc[:30], soc[30:60] = .1, 1.
        base = rng.uniform(-40, 40, len(soc)).clip(-380 * (soc - .1), 400 * (1 - soc) / .95)
        soc[60:70] = .11
        base[60:70] = -3.8 + np.linspace(0, .45, 10)
        command = rng.uniform(-1, 1, (len(soc), 3, 2)) * [40 / 3, 50 / 3]
        command[:, :, 0] += (base - command[:, :, 0].sum(1))[:, None] / 3
        bess, state = battery(), torch.tensor(soc[:, None])
        safe = project(torch.tensor(command), torch.tensor(base), state, bess, .25)
        check_dispatch(bess, state, torch.tensor(base), safe)
        for i, (x, p, s) in enumerate(zip(command, base, soc)):
            with self.subTest(lane=i):
                np.testing.assert_allclose(safe[i], reference(x, p, s), rtol=0, atol=1e-4)
